"""Modular gated-attention LiDAR actor-critic architecture based on CustomActorCriticLidar."""

from __future__ import annotations

from typing import Any, Sequence

import torch
import torch.nn as nn
from rsl_rl.networks import MLP

from .base import BaseActorCritic, resolve_activation
from . import register_architecture


def _build_mlp_block(in_dim: int, hidden_dims: Sequence[int], activation_name: str) -> nn.Sequential:
    layers: list[nn.Module] = []
    curr_in = in_dim
    for h_dim in hidden_dims:
        layers.append(nn.Linear(curr_in, int(h_dim)))
        layers.append(resolve_activation(activation_name))
        curr_in = int(h_dim)
    return nn.Sequential(*layers)


@register_architecture
class GatedLidarActorCritic(BaseActorCritic):
    """Three-branch gated-attention actor-critic for proprioceptive history + 187-ray LiDAR height scan."""

    def build_actor(
        self,
        num_actor_obs: int,
        num_actions: int,
        actor_hidden_dims: Sequence[int] = (512, 256, 128),
        encoder_hidden_dims: Sequence[int] = (256, 128, 64),
        extero_hidden_dims: Sequence[int] = (128, 64),
        activation: str = "elu",
        proprio_dim: int = 45,
        extero_dim: int = 187,
        base_dims: Sequence[int] = (3, 3, 3, 12, 12, 12),
        exclude_current_from_history: bool = False,
        **kwargs: Any,
    ) -> None:
        self.proprio_dim = int(proprio_dim)
        self.extero_dim = int(extero_dim)
        self.exclude_current_from_history = bool(exclude_current_from_history)

        proprio_total = num_actor_obs - self.extero_dim
        if proprio_total <= 0 or proprio_total % self.proprio_dim != 0:
            raise ValueError(
                f"Expected num_actor_obs - extero_dim ({proprio_total}) to be a positive multiple of "
                f"proprio_dim ({self.proprio_dim})."
            )
        if sum(base_dims) != self.proprio_dim:
            raise ValueError(f"sum(base_dims)={sum(base_dims)} must equal proprio_dim={self.proprio_dim}.")

        self.history_len = proprio_total // self.proprio_dim

        current_idx: list[int] = []
        history_idx: list[int] = []
        offset = 0
        for dim in base_dims:
            current_idx.extend(range(offset, offset + dim))
            history_idx.extend(range(offset + dim, offset + dim * self.history_len))
            offset += dim * self.history_len

        self.register_buffer("current_indices", torch.tensor(current_idx, dtype=torch.long))
        if self.exclude_current_from_history:
            self.register_buffer("history_indices", torch.tensor(history_idx, dtype=torch.long))
            self.num_history_obs = self.proprio_dim * (self.history_len - 1)
        else:
            self.num_history_obs = self.proprio_dim * self.history_len

        self.latent_hist_dim = int(encoder_hidden_dims[-1])
        self.latent_extero_dim = int(extero_hidden_dims[-1])

        self.history_encoder = _build_mlp_block(self.num_history_obs, encoder_hidden_dims, activation)
        self.extero_encoder = _build_mlp_block(self.extero_dim, extero_hidden_dims, activation)
        self.attention_gate = nn.Sequential(
            nn.Linear(self.latent_hist_dim, self.latent_hist_dim),
            resolve_activation(activation),
            nn.Linear(self.latent_hist_dim, self.latent_extero_dim),
            nn.Sigmoid(),
        )

        mlp_input_dim = self.proprio_dim + self.latent_hist_dim + self.latent_extero_dim
        self.actor = MLP(mlp_input_dim, num_actions, list(actor_hidden_dims), activation)

        print(
            f"[{type(self).__name__}] Frames: {self.history_len} | "
            f"Input: {num_actor_obs} (proprio={self.num_history_obs}, extero={self.extero_dim}) | "
            f"MLP input: {mlp_input_dim}"
        )

    def forward_actor(self, obs_tensor: torch.Tensor) -> torch.Tensor:
        obs_current = obs_tensor[:, self.current_indices]
        if self.exclude_current_from_history:
            obs_history = obs_tensor[:, self.history_indices]
        else:
            obs_history = obs_tensor[:, : self.num_history_obs]
        obs_extero = obs_tensor[:, -self.extero_dim :]

        hist_latent = self.history_encoder(obs_history)
        extero_latent = self.extero_encoder(obs_extero)
        confidence = self.attention_gate(hist_latent)
        gated_extero = extero_latent * confidence

        actor_input = torch.cat([obs_current, hist_latent, gated_extero], dim=-1)
        return self.actor(actor_input)
