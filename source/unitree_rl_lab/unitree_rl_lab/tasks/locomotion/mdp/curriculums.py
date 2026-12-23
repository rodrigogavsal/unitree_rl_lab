from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def lin_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_lin_vel_xy",
) -> torch.Tensor:
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    if env.common_step_counter % env.max_episode_length == 0:
        if reward > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.lin_vel_x = torch.clamp(
                torch.tensor(ranges.lin_vel_x, device=env.device) + delta_command,
                limit_ranges.lin_vel_x[0],
                limit_ranges.lin_vel_x[1],
            ).tolist()
            ranges.lin_vel_y = torch.clamp(
                torch.tensor(ranges.lin_vel_y, device=env.device) + delta_command,
                limit_ranges.lin_vel_y[0],
                limit_ranges.lin_vel_y[1],
            ).tolist()

    return torch.tensor(ranges.lin_vel_x[1], device=env.device)


def ang_vel_cmd_levels(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_term_name: str = "track_ang_vel_z",
) -> torch.Tensor:
    command_term = env.command_manager.get_term("base_velocity")
    ranges = command_term.cfg.ranges
    limit_ranges = command_term.cfg.limit_ranges

    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    reward = torch.mean(env.reward_manager._episode_sums[reward_term_name][env_ids]) / env.max_episode_length_s

    if env.common_step_counter % env.max_episode_length == 0:
        if reward > reward_term.weight * 0.8:
            delta_command = torch.tensor([-0.1, 0.1], device=env.device)
            ranges.ang_vel_z = torch.clamp(
                torch.tensor(ranges.ang_vel_z, device=env.device) + delta_command,
                limit_ranges.ang_vel_z[0],
                limit_ranges.ang_vel_z[1],
            ).tolist()

    return torch.tensor(ranges.ang_vel_z[1], device=env.device)


def terrain_levels_vel_perf(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    asset_cfg: Any = None,
    reward_term_name: str = "track_lin_vel_xy",
    up_threshold: float = 0.80,
    down_threshold: float = 0.50,
    min_distance: float = 2.0,
) -> torch.Tensor:
    """Performance- and survival-based terrain curriculum immune to t=0 jump and 10s resampling."""
    asset_name = asset_cfg.name if asset_cfg is not None else "robot"
    asset = env.scene[asset_name]
    terrain = env.scene.terrain

    # 1. Guarda t = 0: evita el salto espurio +1 antes del primer reset_base (2.1.5)
    if env.common_step_counter == 0:
        return torch.mean(terrain.terrain_levels.float())

    # 2. Distancia neta al origen de la parcela (exige salir de la plataforma plana central de 1,5 m)
    distance = torch.norm(asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1)

    # 3. Seguimiento normalizado [0..1] de velocidad lineal acumulado durante el episodio
    reward_term = env.reward_manager.get_term_cfg(reward_term_name)
    lin_score = env.reward_manager._episode_sums[reward_term_name][env_ids] / (
        env.max_episode_length_s * reward_term.weight
    )

    # 4. Criterios de ascenso y descenso (100 % en GPU, sin sincronizaciones CPU<->GPU)
    timed_out = env.reset_time_outs[env_ids]
    terminated = env.reset_terminated[env_ids]

    move_up = timed_out & (lin_score > up_threshold) & (distance > min_distance)
    move_down = (terminated | (lin_score < down_threshold)) & (~move_up)

    # 5. Guarda por robot para el caso borde de 0 pasos vividos (ej. doble reset manual)
    valid = env.episode_length_buf[env_ids] > 0
    move_up = move_up & valid
    move_down = move_down & valid

    terrain.update_env_origins(env_ids, move_up, move_down)
    return torch.mean(terrain.terrain_levels.float())
