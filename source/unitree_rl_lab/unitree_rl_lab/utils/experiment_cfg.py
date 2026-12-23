"""YAML experiment loader (with extends inheritance) and Isaac Lab config overrides."""

from __future__ import annotations

import copy
import importlib
from pathlib import Path
from typing import Any

import yaml


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge two dictionaries; override scalars and lists replace base values."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = copy.deepcopy(value)
    return merged


def load_experiment_yaml(yaml_path: str | Path, _visited: set[Path] | None = None) -> dict[str, Any]:
    """Load an experiment YAML file, resolving recursive ``extends:`` base files."""
    resolved_path = Path(yaml_path).expanduser().resolve()
    if not resolved_path.is_file():
        raise FileNotFoundError(f"Experiment YAML not found: {resolved_path}")

    visited = set() if _visited is None else set(_visited)
    if resolved_path in visited:
        raise ValueError(f"Cyclic 'extends' detected while loading {resolved_path}")
    visited.add(resolved_path)

    with resolved_path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Experiment YAML must be a mapping at top level: {resolved_path}")

    parent_ref = data.pop("extends", None)
    if parent_ref is None:
        return data

    parent_refs = [parent_ref] if isinstance(parent_ref, (str, Path)) else list(parent_ref)
    merged_parent: dict[str, Any] = {}
    for ref in parent_refs:
        ref_path = Path(ref)
        if not ref_path.is_absolute():
            ref_path = resolved_path.parent / ref_path
        parent_cfg = load_experiment_yaml(ref_path, _visited=visited)
        merged_parent = deep_merge(merged_parent, parent_cfg)

    return deep_merge(merged_parent, data)


def resolve_task_from_experiment(yaml_path: str | Path, cli_task: str | None = None) -> str:
    """Return cli_task if provided, otherwise read base_task from the resolved YAML."""
    if cli_task:
        return cli_task
    exp_cfg = load_experiment_yaml(yaml_path)
    base_task = exp_cfg.get("base_task")
    if not base_task:
        raise ValueError(f"Neither --task was provided nor 'base_task' is set in {yaml_path}")
    return str(base_task)


def _apply_attributes(target: Any, overrides: dict[str, Any], allow_new: bool = False) -> None:
    """Apply key-value overrides onto a config object or dict."""
    for key, value in overrides.items():
        if isinstance(target, dict):
            if key not in target and not allow_new:
                raise KeyError(f"Unknown config key '{key}' in dict target")
            target[key] = value
            continue
        if not hasattr(target, key) and not allow_new:
            raise AttributeError(f"Config object '{type(target).__name__}' has no attribute '{key}'")
        existing = getattr(target, key, None)
        if isinstance(existing, tuple) and isinstance(value, list):
            value = tuple(value)
        setattr(target, key, value)


def apply_experiment_to_agent_cfg(agent_cfg: Any, exp_cfg: dict[str, Any]) -> None:
    """Apply runner, algorithm, and policy sections of an experiment dict onto agent_cfg."""
    runner_overrides = exp_cfg.get("runner")
    if isinstance(runner_overrides, dict):
        _apply_attributes(agent_cfg, runner_overrides, allow_new=False)

    algo_overrides = exp_cfg.get("algorithm")
    if isinstance(algo_overrides, dict) and hasattr(agent_cfg, "algorithm"):
        _apply_attributes(agent_cfg.algorithm, algo_overrides, allow_new=False)

    policy_overrides = exp_cfg.get("policy")
    if isinstance(policy_overrides, dict) and hasattr(agent_cfg, "policy"):
        # allow_new=True so arbitrary architecture hyperparameters (e.g. d_model, nhead) pass through kwargs
        _apply_attributes(agent_cfg.policy, policy_overrides, allow_new=True)


def _resolve_mdp_callable(func_ref: str) -> Any:
    """Resolve an MDP callable from 'module:attr' or a short name in locomotion.mdp."""
    if ":" in func_ref:
        mod_name, attr_name = func_ref.split(":", 1)
        mod = importlib.import_module(mod_name)
        if not hasattr(mod, attr_name):
            raise AttributeError(f"Module '{mod_name}' has no attribute '{attr_name}'")
        return getattr(mod, attr_name)

    search_modules = (
        "unitree_rl_lab.tasks.locomotion.mdp.curriculums",
        "unitree_rl_lab.tasks.locomotion.mdp",
    )
    for mod_name in search_modules:
        try:
            mod = importlib.import_module(mod_name)
        except ImportError:
            continue
        if hasattr(mod, func_ref):
            return getattr(mod, func_ref)
    raise AttributeError(f"Could not resolve MDP callable '{func_ref}' in {search_modules}")


def _set_proprio_history_length(policy_obs_cfg: Any, history_length: int) -> None:
    """Update history_length on proprioceptive policy observation terms (skipping height_scanner)."""
    for term_name, term_cfg in vars(policy_obs_cfg).items():
        if term_name.startswith("_") or term_name == "height_scanner":
            continue
        if hasattr(term_cfg, "history_length"):
            term_cfg.history_length = int(history_length)


def apply_experiment_to_env_cfg(env_cfg: Any, exp_cfg: dict[str, Any]) -> None:
    """Apply optional environment overrides (num_envs, history_length, rewards, commands, terrain)."""
    env_overrides = exp_cfg.get("env")
    if not isinstance(env_overrides, dict):
        return

    if "num_envs" in env_overrides and hasattr(env_cfg, "scene"):
        env_cfg.scene.num_envs = int(env_overrides["num_envs"])

    if "episode_length_s" in env_overrides:
        env_cfg.episode_length_s = float(env_overrides["episode_length_s"])

    if "history_length" in env_overrides and hasattr(env_cfg, "observations"):
        policy_obs = getattr(env_cfg.observations, "policy", None)
        if policy_obs is not None:
            _set_proprio_history_length(policy_obs, int(env_overrides["history_length"]))

    if "lidar_history_length" in env_overrides and hasattr(env_cfg, "observations"):
        policy_obs = getattr(env_cfg.observations, "policy", None)
        scanner_term = getattr(policy_obs, "height_scanner", None) if policy_obs is not None else None
        if scanner_term is not None and hasattr(scanner_term, "history_length"):
            scanner_term.history_length = int(env_overrides["lidar_history_length"])

    rewards_overrides = env_overrides.get("rewards")
    if isinstance(rewards_overrides, dict) and hasattr(env_cfg, "rewards"):
        for rew_name, spec in rewards_overrides.items():
            term_cfg = getattr(env_cfg.rewards, rew_name, None)
            if term_cfg is None:
                raise AttributeError(f"Reward term '{rew_name}' not found in env_cfg.rewards")
            if isinstance(spec, (int, float)) and not isinstance(spec, bool):
                term_cfg.weight = float(spec)
            elif isinstance(spec, dict):
                if "weight" in spec:
                    term_cfg.weight = float(spec["weight"])
                if isinstance(spec.get("params"), dict) and hasattr(term_cfg, "params"):
                    term_cfg.params.update(spec["params"])

    commands_overrides = env_overrides.get("commands")
    if isinstance(commands_overrides, dict) and hasattr(env_cfg, "commands"):
        for cmd_name, cmd_fields in commands_overrides.items():
            cmd_cfg = getattr(env_cfg.commands, cmd_name, None)
            if cmd_cfg is None:
                raise AttributeError(f"Command term '{cmd_name}' not found in env_cfg.commands")
            if isinstance(cmd_fields, dict):
                for field, val in cmd_fields.items():
                    if field in {"ranges", "limit_ranges"} and isinstance(val, dict) and hasattr(cmd_cfg, field):
                        normalized_val = {k: (tuple(v) if isinstance(v, list) else v) for k, v in val.items()}
                        _apply_attributes(getattr(cmd_cfg, field), normalized_val, allow_new=False)
                    else:
                        _apply_attributes(cmd_cfg, {field: val}, allow_new=False)

    terrain_overrides = env_overrides.get("terrain")
    if isinstance(terrain_overrides, dict) and hasattr(env_cfg, "scene"):
        terrain_cfg = getattr(env_cfg.scene, "terrain", None)
        if terrain_cfg is not None:
            for field, val in terrain_overrides.items():
                if hasattr(terrain_cfg, field):
                    _apply_attributes(terrain_cfg, {field: val}, allow_new=False)
                elif getattr(terrain_cfg, "terrain_generator", None) is not None and hasattr(
                    terrain_cfg.terrain_generator, field
                ):
                    _apply_attributes(terrain_cfg.terrain_generator, {field: val}, allow_new=False)
                else:
                    raise AttributeError(f"Terrain field '{field}' not found on terrain or terrain_generator")

    curriculum_overrides = env_overrides.get("curriculum")
    if isinstance(curriculum_overrides, dict) and hasattr(env_cfg, "curriculum"):
        for curr_name, spec in curriculum_overrides.items():
            term_cfg = getattr(env_cfg.curriculum, curr_name, None)
            if term_cfg is None:
                raise AttributeError(f"Curriculum term '{curr_name}' not found in env_cfg.curriculum")
            if isinstance(spec, dict):
                if "func" in spec:
                    func_ref = spec["func"]
                    term_cfg.func = _resolve_mdp_callable(func_ref) if isinstance(func_ref, str) else func_ref
                if isinstance(spec.get("params"), dict) and hasattr(term_cfg, "params"):
                    if term_cfg.params is None:
                        term_cfg.params = {}
                    term_cfg.params.update(spec["params"])


def apply_experiment_yaml(
    env_cfg: Any | None,
    agent_cfg: Any | None,
    exp_cfg: dict[str, Any] | str | Path,
) -> dict[str, Any]:
    """Load (if path) and apply an experiment configuration onto env_cfg and agent_cfg."""
    resolved = load_experiment_yaml(exp_cfg) if isinstance(exp_cfg, (str, Path)) else copy.deepcopy(exp_cfg)
    if agent_cfg is not None:
        apply_experiment_to_agent_cfg(agent_cfg, resolved)
    if env_cfg is not None:
        apply_experiment_to_env_cfg(env_cfg, resolved)
    return resolved


def save_resolved_experiment_yaml(exp_cfg: dict[str, Any], dst_path: str | Path) -> None:
    """Write the resolved (merged) experiment YAML dictionary to disk."""
    path = Path(dst_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(exp_cfg, f, sort_keys=False)


_DYNAMIC_RUNNER_CFG_CLS = None


def get_dynamic_runner_cfg_cls():
    """Lazily build DynamicRunnerCfg after Isaac Sim / AppLauncher has initialized."""
    global _DYNAMIC_RUNNER_CFG_CLS
    if _DYNAMIC_RUNNER_CFG_CLS is not None:
        return _DYNAMIC_RUNNER_CFG_CLS
    try:
        from isaaclab.utils import configclass
        from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg
    except ImportError:
        return None

    @configclass
    class DynamicRunnerCfg(RslRlOnPolicyRunnerCfg):
        """RslRlOnPolicyRunnerCfg subclass that hydrates runner, PPO, and policy settings from a YAML file."""

        config_path: str = ""
        policy: RslRlPpoActorCriticCfg = RslRlPpoActorCriticCfg(
            class_name="ActorCritic",
            init_noise_std=1.0,
            actor_hidden_dims=[512, 256, 128],
            critic_hidden_dims=[512, 256, 128],
            activation="elu",
        )
        algorithm: RslRlPpoAlgorithmCfg = RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.01,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        )

        def __post_init__(self) -> None:
            if self.config_path:
                resolved = load_experiment_yaml(self.config_path)
                apply_experiment_to_agent_cfg(self, resolved)

    _DYNAMIC_RUNNER_CFG_CLS = DynamicRunnerCfg
    return _DYNAMIC_RUNNER_CFG_CLS


def __getattr__(name: str) -> Any:
    if name == "DynamicRunnerCfg":
        return get_dynamic_runner_cfg_cls()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
