"""Base actor-critic classes with unified RSL-RL training and ONNX export."""

from __future__ import annotations

import inspect
import os
import warnings
from typing import Any

import torch
import torch.nn as nn
from tensordict import TensorDict
from torch.distributions import Normal

from rsl_rl.modules.actor_critic import ActorCritic
from rsl_rl.modules.actor_critic_recurrent import ActorCriticRecurrent
from rsl_rl.utils import unpad_trajectories

# Backward compatibility for older rsl_rl versions where update_distribution was public
if not hasattr(ActorCritic, "update_distribution") and hasattr(ActorCritic, "_update_distribution"):
    ActorCritic.update_distribution = ActorCritic._update_distribution
if not hasattr(ActorCriticRecurrent, "update_distribution") and hasattr(ActorCriticRecurrent, "_update_distribution"):
    ActorCriticRecurrent.update_distribution = ActorCriticRecurrent._update_distribution

_STANDARD_AC_KWARGS = frozenset(
    {
        "actor_obs_normalization",
        "critic_obs_normalization",
        "actor_hidden_dims",
        "critic_hidden_dims",
        "activation",
        "init_noise_std",
        "noise_std_type",
        "state_dependent_std",
    }
)

_STANDARD_RECURRENT_KWARGS = _STANDARD_AC_KWARGS | frozenset({"rnn_type", "rnn_hidden_dim", "rnn_num_layers"})

_EXCLUDED_EXPORT_MODULES = frozenset({"critic", "critic_obs_normalizer", "memory_c"})
_EXCLUDED_EXPORT_PARAMS = frozenset({"std", "log_std"})
_EXCLUDED_STATE_PREFIXES = ("critic.", "critic_obs_normalizer.", "memory_c.")
_EXCLUDED_STATE_KEYS = frozenset({"std", "log_std"})


def resolve_activation(name: str) -> nn.Module:
    """Return a PyTorch activation module from its string name."""
    activations: dict[str, type[nn.Module]] = {
        "elu": nn.ELU,
        "relu": nn.ReLU,
        "lrelu": nn.LeakyReLU,
        "leaky_relu": nn.LeakyReLU,
        "selu": nn.SELU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
        "silu": nn.SiLU,
        "gelu": nn.GELU,
    }
    key = (name or "elu").lower()
    if key not in activations:
        raise ValueError(f"Unsupported activation '{name}'. Available: {sorted(activations)}")
    return activations[key]()


def _filter_actor_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Strip critic, critic normalizer, and exploration std weights from a checkpoint state_dict."""
    return {
        k: v
        for k, v in state_dict.items()
        if k not in _EXCLUDED_STATE_KEYS and not k.startswith(_EXCLUDED_STATE_PREFIXES)
    }


def _copy_actor_components(target: nn.Module, policy: nn.Module, skip_modules: frozenset[str]) -> None:
    """Attach actor submodules, direct parameters, and direct buffers to an export wrapper."""
    for name, mod in policy.named_children():
        if name not in skip_modules:
            target.add_module(name, mod)
    for name, param in policy.named_parameters(recurse=False):
        if name not in _EXCLUDED_EXPORT_PARAMS:
            target.register_parameter(name, param)
    for name, buf in policy.named_buffers(recurse=False):
        target.register_buffer(name, buf)


def _export_onnx_and_jit(
    export_module: nn.Module,
    num_obs: int,
    onnx_path: str,
    jit_path: str | None = None,
    opset_version: int = 18,
) -> None:
    """Export an actor-only wrapper module to ONNX and optionally TorchScript JIT."""
    export_module.eval()
    dummy_input, input_names, output_names = export_module.get_export_args(num_obs)
    os.makedirs(os.path.dirname(os.path.abspath(onnx_path)), exist_ok=True)
    export_kwargs: dict[str, Any] = {}
    if isinstance(export_module, _RecurrentOnnxExportWrapper) and "dynamo" in inspect.signature(torch.onnx.export).parameters:
        # PyTorch 2.9+ Dynamo ONNX exporter miscompiles nn.GRU hidden-state updates; TorchScript exporter is exact.
        export_kwargs["dynamo"] = False
    torch.onnx.export(
        export_module,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=opset_version,
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        **export_kwargs,
    )
    if jit_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(jit_path)), exist_ok=True)
        traced = torch.jit.trace(export_module, dummy_input)
        traced.save(jit_path)


class _FeedForwardOnnxExportWrapper(nn.Module):
    """Actor-only ONNX export wrapper satisfying OrtRunner's ['obs'] -> ['actions'] contract."""

    def __init__(self, policy: BaseActorCritic) -> None:
        super().__init__()
        self._policy_ref = (policy,)
        _copy_actor_components(self, policy, _EXCLUDED_EXPORT_MODULES)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        policy = self._policy_ref[0]
        norm_obs = self.actor_obs_normalizer(obs)
        return policy.forward_actor(norm_obs)

    def get_export_args(self, num_obs: int):
        return (torch.randn(1, num_obs), ["obs"], ["actions"])


class _RecurrentOnnxExportWrapper(nn.Module):
    """Actor-only ONNX export wrapper for GRU/LSTM satisfying OrtRunner's recurrent contract."""

    def __init__(self, policy: BaseRecurrentActorCritic) -> None:
        super().__init__()
        self._policy_ref = (policy,)
        self.rnn_type = policy.rnn_type
        self.rnn = policy.memory_a.rnn
        _copy_actor_components(self, policy, _EXCLUDED_EXPORT_MODULES | {"memory_a"})

    def forward(
        self,
        obs: torch.Tensor,
        h_in: torch.Tensor,
        c_in: torch.Tensor | None = None,
    ):
        policy = self._policy_ref[0]
        norm_obs = self.actor_obs_normalizer(obs)
        obs_seq = norm_obs.unsqueeze(0)
        if self.rnn_type == "lstm":
            assert c_in is not None, "LSTM export wrapper requires c_in."
            rnn_out, (h_out, c_out) = self.rnn(obs_seq, (h_in, c_in))
            actions = policy.forward_actor_head(norm_obs, rnn_out.squeeze(0))
            return actions, h_out, c_out
        rnn_out, h_out = self.rnn(obs_seq, h_in)
        actions = policy.forward_actor_head(norm_obs, rnn_out.squeeze(0))
        return actions, h_out

    def get_export_args(self, num_obs: int):
        dummy_obs = torch.randn(1, num_obs)
        dummy_h_in = torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
        if self.rnn_type == "lstm":
            dummy_c_in = torch.zeros(self.rnn.num_layers, 1, self.rnn.hidden_size)
            return (
                (dummy_obs, dummy_h_in, dummy_c_in),
                ["obs", "h_in", "c_in"],
                ["actions", "h_out", "c_out"],
            )
        return ((dummy_obs, dummy_h_in), ["obs", "h_in"], ["actions", "h_out"])


class BaseActorCritic(ActorCritic):
    """Base class for feed-forward architectures (MLP, Gated-LiDAR, CNN, Transformer, MoE).

    Subclasses implement :meth:`build_actor` and :meth:`forward_actor` once, and automatically
    inherit RSL-RL PPO training, checkpoint weight filtering, and C++ OrtRunner ONNX export.
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        **kwargs: Any,
    ) -> None:
        standard_kwargs = {k: kwargs[k] for k in _STANDARD_AC_KWARGS if k in kwargs}
        extra_kwargs = {k: v for k, v in kwargs.items() if k not in _STANDARD_AC_KWARGS}
        super().__init__(obs, obs_groups, num_actions, **standard_kwargs)

        self.num_actor_obs = sum(obs[group].shape[-1] for group in obs_groups["policy"])
        self.num_critic_obs = sum(obs[group].shape[-1] for group in obs_groups["critic"])
        self.num_actions = int(num_actions)
        self.activation_name = str(standard_kwargs.get("activation", "elu"))

        self.build_actor(
            self.num_actor_obs,
            self.num_actions,
            actor_hidden_dims=standard_kwargs.get("actor_hidden_dims", [256, 256, 256]),
            activation=self.activation_name,
            **extra_kwargs,
        )

    def build_actor(self, num_actor_obs: int, num_actions: int, **kwargs: Any) -> None:
        """Build or customize actor submodules. Defaults to the MLP constructed by ActorCritic."""
        pass

    def forward_actor(self, obs_tensor: torch.Tensor) -> torch.Tensor:
        """Compute deterministic action mean from normalized flat actor observation tensor."""
        if self.state_dependent_std:
            return self.actor(obs_tensor)[..., 0, :]
        return self.actor(obs_tensor)

    def _update_distribution_from_mean(self, mean: torch.Tensor) -> None:
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            std = torch.exp(self.log_std).expand_as(mean)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        self.distribution = Normal(mean, std)

    def act(self, obs: TensorDict, **kwargs: Any) -> torch.Tensor:
        obs_tensor = self.actor_obs_normalizer(self.get_actor_obs(obs))
        mean = self.forward_actor(obs_tensor)
        self._update_distribution_from_mean(mean)
        return self.distribution.sample()

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        obs_tensor = self.actor_obs_normalizer(self.get_actor_obs(obs))
        return self.forward_actor(obs_tensor)

    @classmethod
    def from_export_cfg(cls, num_obs: int, num_actions: int, policy_cfg: dict[str, Any]) -> BaseActorCritic:
        """Instantiate the architecture on CPU for ONNX export without requiring Isaac Sim."""
        cfg = {k: v for k, v in policy_cfg.items() if k != "class_name"}
        cfg["critic_hidden_dims"] = [16]
        cfg["critic_obs_normalization"] = False
        dummy_obs = TensorDict(
            {"policy": torch.zeros(1, num_obs), "critic": torch.zeros(1, 1)},
            batch_size=[1],
        )
        obs_groups = {"policy": ["policy"], "critic": ["critic"]}
        return cls(dummy_obs, obs_groups, num_actions, **cfg)

    def load_actor_weights(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load actor and normalizer weights while ignoring critic and exploration noise keys."""
        actor_sd = _filter_actor_state_dict(state_dict)
        missing, unexpected = super(ActorCritic, self).load_state_dict(actor_sd, strict=False)
        actor_missing = [
            k for k in missing if k not in _EXCLUDED_STATE_KEYS and not k.startswith(_EXCLUDED_STATE_PREFIXES)
        ]
        if actor_missing:
            raise RuntimeError(
                f"Missing actor weights when loading '{type(self).__name__}': {actor_missing}"
            )
        if unexpected:
            warnings.warn(f"Unexpected keys ignored when loading '{type(self).__name__}': {unexpected}")

    def build_export_module(self) -> nn.Module:
        """Return an actor-only nn.Module with forward(obs) and get_export_args(num_obs)."""
        return _FeedForwardOnnxExportWrapper(self)

    def export_onnx(
        self,
        onnx_path: str,
        num_obs: int | None = None,
        jit_path: str | None = None,
        opset_version: int = 18,
    ) -> None:
        """Export this actor to ONNX (and optionally TorchScript JIT)."""
        obs_dim = self.num_actor_obs if num_obs is None else int(num_obs)
        _export_onnx_and_jit(
            self.build_export_module(),
            num_obs=obs_dim,
            onnx_path=onnx_path,
            jit_path=jit_path,
            opset_version=opset_version,
        )


class BaseRecurrentActorCritic(ActorCriticRecurrent):
    """Base class for recurrent architectures (GRU / LSTM) compatible with C++ OrtRunner.

    Subclasses optionally override :meth:`build_actor_head` and :meth:`forward_actor_head`
    (e.g., to add a proprioceptive skip connection alongside ``rnn_out``).
    """

    def __init__(
        self,
        obs: TensorDict,
        obs_groups: dict[str, list[str]],
        num_actions: int,
        **kwargs: Any,
    ) -> None:
        standard_kwargs = {k: kwargs[k] for k in _STANDARD_RECURRENT_KWARGS if k in kwargs}
        extra_kwargs = {k: v for k, v in kwargs.items() if k not in _STANDARD_RECURRENT_KWARGS}
        if "rnn_hidden_size" in extra_kwargs and "rnn_hidden_dim" not in standard_kwargs:
            standard_kwargs["rnn_hidden_dim"] = extra_kwargs.pop("rnn_hidden_size")

        super().__init__(obs, obs_groups, num_actions, **standard_kwargs)

        self.num_actor_obs = sum(obs[group].shape[-1] for group in obs_groups["policy"])
        self.num_critic_obs = sum(obs[group].shape[-1] for group in obs_groups["critic"])
        self.num_actions = int(num_actions)
        self.activation_name = str(standard_kwargs.get("activation", "elu"))
        self.rnn_type = str(standard_kwargs.get("rnn_type", "lstm")).lower()
        self.rnn_hidden_dim = int(self.memory_a.rnn.hidden_size)
        self.rnn_num_layers = int(self.memory_a.rnn.num_layers)

        self.build_actor_head(
            self.rnn_hidden_dim,
            self.num_actor_obs,
            self.num_actions,
            actor_hidden_dims=standard_kwargs.get("actor_hidden_dims", [256, 256, 256]),
            activation=self.activation_name,
            **extra_kwargs,
        )

    def build_actor_head(
        self,
        rnn_hidden_dim: int,
        num_actor_obs: int,
        num_actions: int,
        **kwargs: Any,
    ) -> None:
        """Build or customize the actor head after self.memory_a. Defaults to ActorCriticRecurrent.actor."""
        pass

    def forward_actor_head(self, obs_tensor: torch.Tensor, rnn_out: torch.Tensor) -> torch.Tensor:
        """Compute deterministic action mean from normalized obs and RNN output."""
        if self.state_dependent_std:
            return self.actor(rnn_out)[..., 0, :]
        return self.actor(rnn_out)

    def _update_distribution_from_mean(self, mean: torch.Tensor) -> None:
        if self.noise_std_type == "scalar":
            std = self.std.expand_as(mean)
        elif self.noise_std_type == "log":
            std = torch.exp(self.log_std).expand_as(mean)
        else:
            raise ValueError(f"Unknown standard deviation type: {self.noise_std_type}. Should be 'scalar' or 'log'")
        self.distribution = Normal(mean, std)

    def act(self, obs: TensorDict, masks: torch.Tensor | None = None, hidden_state: Any = None) -> torch.Tensor:
        obs_tensor = self.actor_obs_normalizer(self.get_actor_obs(obs))
        rnn_out = self.memory_a(obs_tensor, masks, hidden_state).squeeze(0)
        obs_for_head = unpad_trajectories(obs_tensor, masks) if masks is not None else obs_tensor
        mean = self.forward_actor_head(obs_for_head, rnn_out)
        self._update_distribution_from_mean(mean)
        return self.distribution.sample()

    def act_inference(self, obs: TensorDict) -> torch.Tensor:
        obs_tensor = self.actor_obs_normalizer(self.get_actor_obs(obs))
        rnn_out = self.memory_a(obs_tensor).squeeze(0)
        return self.forward_actor_head(obs_tensor, rnn_out)

    @classmethod
    def from_export_cfg(cls, num_obs: int, num_actions: int, policy_cfg: dict[str, Any]) -> BaseRecurrentActorCritic:
        """Instantiate the recurrent architecture on CPU for ONNX export without requiring Isaac Sim."""
        cfg = {k: v for k, v in policy_cfg.items() if k != "class_name"}
        cfg["critic_hidden_dims"] = [16]
        cfg["critic_obs_normalization"] = False
        dummy_obs = TensorDict(
            {"policy": torch.zeros(1, num_obs), "critic": torch.zeros(1, 1)},
            batch_size=[1],
        )
        obs_groups = {"policy": ["policy"], "critic": ["critic"]}
        return cls(dummy_obs, obs_groups, num_actions, **cfg)

    def load_actor_weights(self, state_dict: dict[str, torch.Tensor]) -> None:
        """Load actor, RNN memory_a, and normalizer weights while ignoring critic and std keys."""
        actor_sd = _filter_actor_state_dict(state_dict)
        missing, unexpected = super(ActorCriticRecurrent, self).load_state_dict(actor_sd, strict=False)
        actor_missing = [
            k for k in missing if k not in _EXCLUDED_STATE_KEYS and not k.startswith(_EXCLUDED_STATE_PREFIXES)
        ]
        if actor_missing:
            raise RuntimeError(
                f"Missing actor weights when loading '{type(self).__name__}': {actor_missing}"
            )
        if unexpected:
            warnings.warn(f"Unexpected keys ignored when loading '{type(self).__name__}': {unexpected}")

    def build_export_module(self) -> nn.Module:
        """Return an actor-only nn.Module satisfying OrtRunner's GRU/LSTM contract."""
        return _RecurrentOnnxExportWrapper(self)

    def export_onnx(
        self,
        onnx_path: str,
        num_obs: int | None = None,
        jit_path: str | None = None,
        opset_version: int = 18,
    ) -> None:
        """Export this recurrent actor to ONNX (and optionally TorchScript JIT)."""
        obs_dim = self.num_actor_obs if num_obs is None else int(num_obs)
        _export_onnx_and_jit(
            self.build_export_module(),
            num_obs=obs_dim,
            onnx_path=onnx_path,
            jit_path=jit_path,
            opset_version=opset_version,
        )
