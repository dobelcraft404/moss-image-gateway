"""Backend contract + tiny registry.

A backend is any object implementing :class:`Backend`.  Inference engines are
registered by name so a new engine (for example a ComfyUI or diffusers backend)
only needs a new module and a ``register_backend("name")`` decorator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any, Callable

from ..types import BackendResult, GenerationRequest

if TYPE_CHECKING:  # pragma: no cover
    from ..config import GatewayConfig

ProgressFn = Callable[[str, int, "int | None"], None]

REGISTRY: dict[str, type["Backend"]] = {}


class Backend(ABC):
    """One inference engine.  Instances must be safe to share across threads."""

    name: str = "base"

    def __init__(self, config: "GatewayConfig") -> None:
        self.config = config

    def load(self) -> None:
        """Load weights / connect to the engine (idempotent)."""

    def warmup(self) -> None:
        """Optional warm-up after load."""

    @abstractmethod
    def generate(self, request: GenerationRequest, progress: ProgressFn | None = None) -> BackendResult:
        """Generate ``request.n`` images for one resolved request."""

    def info(self) -> dict[str, Any]:
        return {"backend": self.name, "loaded": True}

    def close(self) -> None:  # pragma: no cover - optional cleanup hook
        pass


def register_backend(name: str):
    """Class decorator registering a backend under ``name``."""

    def decorate(cls: type[Backend]) -> type[Backend]:
        if not issubclass(cls, Backend):
            raise TypeError("register_backend expects a Backend subclass")
        cls.name = name
        REGISTRY[name] = cls
        return cls

    return decorate


def create_backend(config: "GatewayConfig") -> Backend:
    """Instantiate the configured backend, importing built-ins lazily."""
    from . import mock as _mock  # noqa: F401  (registers "mock")
    from . import moss as _moss  # noqa: F401  (registers "moss")

    key = (config.backend or "moss").strip().lower()
    if key not in REGISTRY:
        raise ValueError(f"未知后端 {key!r}；可用：{', '.join(sorted(REGISTRY))}")
    return REGISTRY[key](config)
