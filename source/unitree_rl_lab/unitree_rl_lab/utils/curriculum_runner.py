"""OnPolicyRunner extension that persists and restores curriculum and training state."""

from __future__ import annotations

import functools
import torch
from rsl_rl.runners import OnPolicyRunner


def _is_range_pair(value: object) -> bool:
    """Return True if value is a 2-element numeric sequence (excluding bool)."""
    if not isinstance(value, (tuple, list)) or len(value) != 2:
        return False
    return all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value)


class CurriculumAwareOnPolicyRunner(OnPolicyRunner):
    """OnPolicyRunner subclass that saves/restores Isaac Lab curriculum state, step counters, and LR."""

    TRAINING_STATE_KEY = "training_state"
    SCHEMA_VERSION = 1
    DEFAULT_CLIP_FRAC_THRESHOLD = 10.0

    def __init__(self, env, train_cfg: dict, log_dir: str | None = None, device: str = "cpu") -> None:
        super().__init__(env, train_cfg, log_dir=log_dir, device=device)
        self._last_action_stats: dict[str, float] = {}
        self._install_action_telemetry_hook()

    def _install_action_telemetry_hook(self) -> None:
        """Wrap self.alg.update so raw rollout actions are inspected before PPO updates/clears storage."""
        alg = getattr(self, "alg", None)
        orig_update = getattr(alg, "update", None)
        if alg is None or not callable(orig_update):
            return

        @functools.wraps(orig_update)
        def _wrapped_update(*args, **kwargs):
            if self.log_dir is not None and not self.disable_logs:
                self._capture_action_telemetry()
            return orig_update(*args, **kwargs)

        alg.update = _wrapped_update

    def _resolve_clip_threshold(self) -> float:
        """Return active clip_actions threshold if positive, otherwise DEFAULT_CLIP_FRAC_THRESHOLD."""
        clip_actions = getattr(self.env, "clip_actions", None)
        if clip_actions is None and isinstance(self.cfg, dict):
            clip_actions = self.cfg.get("clip_actions")
        if isinstance(clip_actions, (int, float)) and not isinstance(clip_actions, bool) and clip_actions > 0:
            return float(clip_actions)
        return self.DEFAULT_CLIP_FRAC_THRESHOLD

    def _capture_action_telemetry(self) -> None:
        """Compute lightweight raw-action metrics from RolloutStorage before alg.update()."""
        storage = getattr(self.alg, "storage", None)
        actions = getattr(storage, "actions", None)
        if actions is None or actions.numel() == 0:
            self._last_action_stats = {}
            return

        with torch.no_grad():
            act = actions.detach().float()
            abs_act = act.abs()
            abs_max = float(abs_act.max().item())

            flat_abs = abs_act.reshape(-1)
            if flat_abs.numel() <= 16_000_000:
                abs_p99 = float(torch.quantile(flat_abs, 0.99).item())
            else:
                k = max(1, min(flat_abs.numel(), int(round(0.99 * (flat_abs.numel() - 1))) + 1))
                abs_p99 = float(torch.kthvalue(flat_abs, k).values.item())

            delta_max = 0.0
            if act.ndim >= 2 and act.shape[0] > 1:
                deltas = (act[1:] - act[:-1]).abs()
                dones = getattr(storage, "dones", None)
                if dones is not None and dones.shape[:2] == act.shape[:2]:
                    same_ep = dones[:-1] == 0
                    if same_ep.ndim == 3 and same_ep.shape[2] == 1:
                        same_ep = same_ep.squeeze(-1)
                    valid_deltas = deltas[same_ep] if same_ep.ndim == 2 else deltas
                else:
                    valid_deltas = deltas
                if valid_deltas.numel() > 0:
                    delta_max = float(valid_deltas.max().item())

            threshold = self._resolve_clip_threshold()
            clip_frac = float((abs_act > threshold).float().mean().item())

        self._last_action_stats = {
            "Action/abs_max": abs_max,
            "Action/abs_p99": abs_p99,
            "Action/delta_max": delta_max,
            "Action/clip_frac": clip_frac,
        }

    def log(self, locs: dict, width: int = 80, pad: int = 35) -> None:
        super().log(locs, width=width, pad=pad)
        writer = getattr(self, "writer", None)
        if writer is not None and self._last_action_stats:
            step = locs["it"]
            for tag, value in self._last_action_stats.items():
                writer.add_scalar(tag, value, step)

    def _get_unwrapped_env(self):
        return getattr(self.env, "unwrapped", self.env)

    def _collect_training_state(self) -> dict:
        """Collect curriculum state, step counters, and algorithm learning rate."""
        unwrapped = self._get_unwrapped_env()

        learning_rate = None
        if hasattr(self.alg, "learning_rate") and self.alg.learning_rate is not None:
            learning_rate = float(self.alg.learning_rate)

        common_step_counter = (
            int(unwrapped.common_step_counter) if hasattr(unwrapped, "common_step_counter") else None
        )
        num_envs = int(unwrapped.num_envs) if hasattr(unwrapped, "num_envs") else None

        command_ranges: dict[str, dict[str, tuple[float, float]]] = {}
        command_manager = getattr(unwrapped, "command_manager", None)
        if command_manager is not None:
            for term_name in getattr(command_manager, "active_terms", []):
                term = command_manager.get_term(term_name)
                ranges_cfg = getattr(getattr(term, "cfg", None), "ranges", None)
                if ranges_cfg is None:
                    continue
                term_ranges = {
                    field: (float(val[0]), float(val[1]))
                    for field, val in vars(ranges_cfg).items()
                    if not field.startswith("_") and _is_range_pair(val)
                }
                if term_ranges:
                    command_ranges[term_name] = term_ranges

        state: dict = {
            "schema_version": self.SCHEMA_VERSION,
            "learning_rate": learning_rate,
            "tot_timesteps": int(getattr(self, "tot_timesteps", 0)),
            "common_step_counter": common_step_counter,
            "num_envs": num_envs,
            "command_ranges": command_ranges,
        }

        scene = getattr(unwrapped, "scene", None)
        terrain = getattr(scene, "terrain", None) if scene is not None else None
        if (
            terrain is not None
            and getattr(terrain, "terrain_origins", None) is not None
            and hasattr(terrain, "terrain_levels")
        ):
            levels_cpu = terrain.terrain_levels.detach().to(device="cpu", dtype=torch.long).clone()
            state["terrain_levels"] = levels_cpu
            state["terrain_levels_mean"] = float(levels_cpu.float().mean().item())
            state["max_terrain_level"] = int(getattr(terrain, "max_terrain_level", terrain.terrain_origins.shape[0]))

        return state

    def save(self, path: str, infos: dict | None = None) -> None:
        merged_infos = dict(infos) if isinstance(infos, dict) else ({} if infos is None else {"user_infos": infos})
        merged_infos[self.TRAINING_STATE_KEY] = self._collect_training_state()
        super().save(path, infos=merged_infos)

    def _sync_algorithm_learning_rate(self) -> float | None:
        """Keep self.alg.learning_rate aligned with optimizer_state_dict so adaptive LR does not reset."""
        optimizer = getattr(self.alg, "optimizer", None)
        if optimizer is not None and getattr(optimizer, "param_groups", None):
            opt_lr = float(optimizer.param_groups[0]["lr"])
            if hasattr(self.alg, "learning_rate"):
                self.alg.learning_rate = opt_lr
            return opt_lr
        return None

    def _reset_env_without_curriculum(self, unwrapped) -> None:
        """Reposition robots on restored origins and resample commands without triggering curriculum_manager.compute."""
        env_ids = torch.arange(unwrapped.num_envs, dtype=torch.int64, device=unwrapped.device)

        if hasattr(unwrapped, "scene"):
            unwrapped.scene.reset(env_ids)

        if hasattr(unwrapped, "event_manager") and "reset" in unwrapped.event_manager.available_modes:
            env_step_count = getattr(unwrapped, "_sim_step_counter", 0) // unwrapped.cfg.decimation
            unwrapped.event_manager.apply(mode="reset", env_ids=env_ids, global_env_step_count=env_step_count)

        if not hasattr(unwrapped, "extras") or not isinstance(unwrapped.extras, dict):
            unwrapped.extras = {}
        unwrapped.extras["log"] = {}

        for mgr_name in (
            "observation_manager",
            "action_manager",
            "reward_manager",
            "curriculum_manager",
            "command_manager",
            "event_manager",
            "termination_manager",
            "recorder_manager",
        ):
            mgr = getattr(unwrapped, mgr_name, None)
            if mgr is not None:
                info = mgr.reset(env_ids)
                if isinstance(info, dict):
                    unwrapped.extras["log"].update(info)

        if hasattr(unwrapped, "episode_length_buf"):
            unwrapped.episode_length_buf[env_ids] = 0

        if hasattr(unwrapped, "scene"):
            unwrapped.scene.write_data_to_sim()

        if hasattr(unwrapped, "sim") and unwrapped.sim is not None:
            unwrapped.sim.forward()
            if unwrapped.sim.has_rtx_sensors() and getattr(unwrapped.cfg, "num_rerenders_on_reset", 0) > 0:
                for _ in range(unwrapped.cfg.num_rerenders_on_reset):
                    unwrapped.sim.render()

        if hasattr(unwrapped, "observation_manager"):
            unwrapped.obs_buf = unwrapped.observation_manager.compute(update_history=True)

    def _sync_curriculum_manager_log_state(self, unwrapped) -> None:
        """Refresh cached CurriculumManager log values so the first resumed iteration logs restored values."""
        curriculum_manager = getattr(unwrapped, "curriculum_manager", None)
        curr_state = getattr(curriculum_manager, "_curriculum_state", None)
        if not isinstance(curr_state, dict):
            return

        terrain = getattr(getattr(unwrapped, "scene", None), "terrain", None)
        if "terrain_levels" in curr_state and terrain is not None and hasattr(terrain, "terrain_levels"):
            curr_state["terrain_levels"] = terrain.terrain_levels.float().mean().detach()

        command_manager = getattr(unwrapped, "command_manager", None)
        if command_manager is not None and "base_velocity" in getattr(command_manager, "active_terms", []):
            bv_ranges = getattr(getattr(command_manager.get_term("base_velocity"), "cfg", None), "ranges", None)
            if bv_ranges is not None:
                if "lin_vel_cmd_levels" in curr_state and hasattr(bv_ranges, "lin_vel_x"):
                    curr_state["lin_vel_cmd_levels"] = torch.tensor(
                        float(bv_ranges.lin_vel_x[1]), device=unwrapped.device
                    )
                if "ang_vel_cmd_levels" in curr_state and hasattr(bv_ranges, "ang_vel_z"):
                    curr_state["ang_vel_cmd_levels"] = torch.tensor(
                        float(bv_ranges.ang_vel_z[1]), device=unwrapped.device
                    )

    def _restore_training_state(self, state: dict) -> None:
        """Restore saved curriculum ranges, terrain levels, and step counters into the live environment."""
        unwrapped = self._get_unwrapped_env()
        needs_env_reset = False

        if state.get("tot_timesteps") is not None:
            self.tot_timesteps = int(state["tot_timesteps"])

        if state.get("common_step_counter") is not None and hasattr(unwrapped, "common_step_counter"):
            unwrapped.common_step_counter = int(state["common_step_counter"])

        command_manager = getattr(unwrapped, "command_manager", None)
        saved_command_ranges = state.get("command_ranges")
        if command_manager is not None and isinstance(saved_command_ranges, dict):
            active_terms = set(getattr(command_manager, "active_terms", []))
            for term_name, term_ranges in saved_command_ranges.items():
                if term_name not in active_terms or not isinstance(term_ranges, dict):
                    continue
                term = command_manager.get_term(term_name)
                ranges_cfg = getattr(getattr(term, "cfg", None), "ranges", None)
                if ranges_cfg is None:
                    continue
                for field, bounds in term_ranges.items():
                    if hasattr(ranges_cfg, field) and _is_range_pair(bounds):
                        setattr(ranges_cfg, field, (float(bounds[0]), float(bounds[1])))
                        needs_env_reset = True

        scene = getattr(unwrapped, "scene", None)
        terrain = getattr(scene, "terrain", None) if scene is not None else None
        terrain_mean_str = "N/A"
        if (
            state.get("terrain_levels") is not None
            and terrain is not None
            and getattr(terrain, "terrain_origins", None) is not None
            and hasattr(terrain, "terrain_levels")
            and hasattr(terrain, "terrain_types")
        ):
            max_level = int(getattr(terrain, "max_terrain_level", terrain.terrain_origins.shape[0]))
            saved_levels = torch.as_tensor(
                state["terrain_levels"], dtype=torch.long, device=terrain.terrain_levels.device
            ).flatten()
            saved_levels = torch.clamp(saved_levels, 0, max_level - 1)

            if saved_levels.numel() == unwrapped.num_envs:
                terrain.terrain_levels.copy_(saved_levels)
            else:
                print(
                    f"[INFO] Resampling terrain_levels from {saved_levels.numel()} saved envs "
                    f"to {unwrapped.num_envs} current envs."
                )
                idx = torch.randint(0, saved_levels.numel(), (unwrapped.num_envs,), device=saved_levels.device)
                terrain.terrain_levels.copy_(saved_levels[idx])

            terrain.env_origins[:] = terrain.terrain_origins[terrain.terrain_levels, terrain.terrain_types]
            terrain_mean_str = f"{terrain.terrain_levels.float().mean().item():.4f}"
            needs_env_reset = True

        if needs_env_reset:
            self._sync_curriculum_manager_log_state(unwrapped)
            self._reset_env_without_curriculum(unwrapped)

        lr_str = f"{self.alg.learning_rate:.6g}" if hasattr(self.alg, "learning_rate") else "N/A"
        step_str = str(getattr(unwrapped, "common_step_counter", "N/A"))
        print(
            f"[INFO] Restored training state from checkpoint: "
            f"command_ranges={saved_command_ranges}, terrain_levels_mean={terrain_mean_str}, "
            f"common_step_counter={step_str}, tot_timesteps={getattr(self, 'tot_timesteps', 'N/A')}, "
            f"learning_rate={lr_str}"
        )

    def load(
        self,
        path: str,
        load_optimizer: bool = True,
        map_location: str | None = None,
        restore_curriculum: bool = True,
    ) -> dict | None:
        infos = super().load(path, load_optimizer=load_optimizer, map_location=map_location)

        if load_optimizer:
            restored_lr = self._sync_algorithm_learning_rate()
            if restored_lr is not None:
                print(f"[INFO] Synced algorithm learning_rate from optimizer_state_dict: {restored_lr:.6g}")

        if not restore_curriculum:
            print("[INFO] Skipping curriculum/training state restoration (--reset_curriculum).")
            return infos

        if isinstance(infos, dict) and isinstance(infos.get(self.TRAINING_STATE_KEY), dict):
            self._restore_training_state(infos[self.TRAINING_STATE_KEY])
        else:
            print("[INFO] Checkpoint has no saved 'training_state' (legacy checkpoint); keeping default initial curriculum.")

        return infos
