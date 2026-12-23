"""Auto-discovery registry for modular actor-critic architectures."""

from __future__ import annotations

import importlib
import pkgutil
from typing import Callable, TypeVar

from .base import BaseActorCritic, BaseRecurrentActorCritic

T = TypeVar("T", bound=type)

ARCHITECTURE_REGISTRY: dict[str, type] = {}
_DISCOVERED = False


def register_architecture(cls_or_name: T | str | None = None) -> T | Callable[[T], T]:
    """Class decorator that registers an architecture by class name (or explicit alias)."""

    def _decorator(cls: T, name: str | None = None) -> T:
        reg_name = name or cls.__name__
        ARCHITECTURE_REGISTRY[reg_name] = cls
        return cls

    if isinstance(cls_or_name, type):
        return _decorator(cls_or_name)
    if isinstance(cls_or_name, str) or cls_or_name is None:
        return lambda cls: _decorator(cls, name=cls_or_name)
    raise TypeError(f"Unsupported argument to @register_architecture: {cls_or_name!r}")


def discover_architectures() -> dict[str, type]:
    """Import all public modules in unitree_rl_lab.architectures so decorators run once."""
    global _DISCOVERED
    if not _DISCOVERED:
        for module_info in pkgutil.iter_modules(__path__):
            mod_name = module_info.name
            if mod_name == "base" or mod_name.startswith("_"):
                continue
            importlib.import_module(f"{__name__}.{mod_name}")
        _DISCOVERED = True
    return ARCHITECTURE_REGISTRY


def get_architecture(name: str) -> type | None:
    """Look up a registered modular architecture class by name."""
    discover_architectures()
    return ARCHITECTURE_REGISTRY.get(name)


def list_architectures() -> list[str]:
    """Return sorted names of all registered modular architectures."""
    discover_architectures()
    return sorted(ARCHITECTURE_REGISTRY.keys())


def register_all_architectures(include_legacy: bool = True) -> dict[str, type]:
    """Inject modular (and optionally legacy) policy classes into rsl_rl.runners.on_policy_runner."""
    import rsl_rl.runners.on_policy_runner as _rsl_runner_module

    discover_architectures()
    registered: dict[str, type] = {}

    for name, cls in ARCHITECTURE_REGISTRY.items():
        setattr(_rsl_runner_module, name, cls)
        registered[name] = cls

    if include_legacy:
        try:
            from unitree_rl_lab.tasks.locomotion.agents.custom_actor_critic_go2 import (
                CustomActorCriticBlind,
                CustomActorCriticLidar,
                CustomActorCriticRNNLidar,
            )

            for cls in (CustomActorCriticBlind, CustomActorCriticLidar, CustomActorCriticRNNLidar):
                setattr(_rsl_runner_module, cls.__name__, cls)
                registered.setdefault(cls.__name__, cls)
        except ImportError:
            pass

    return registered


__all__ = [
    "ARCHITECTURE_REGISTRY",
    "BaseActorCritic",
    "BaseRecurrentActorCritic",
    "discover_architectures",
    "get_architecture",
    "list_architectures",
    "register_all_architectures",
    "register_architecture",
]
