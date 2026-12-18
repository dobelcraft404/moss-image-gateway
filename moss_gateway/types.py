"""Shared, torch-free data types used by every backend and the HTTP layer."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

# Progress callback: (stage, current_step, total_steps_or_None)
ProgressCallback = Callable[[str, int, "int | None"], None]


@dataclass
class ImageInput:
    """One uploaded reference image (raw bytes as received over HTTP)."""

    data: bytes
    filename: str = ""
    mime_type: str = ""


@dataclass
class GenerationRequest:
    """A fully resolved generation request.

    The HTTP layer resolves ``profile`` / ``size`` / ``strength`` into concrete
    pixel dimensions and step counts, so backends only deal with one shape.
    """

    prompt: str
    mode: str = "txt2img"  # "txt2img" | "img2img"
    negative_prompt: str = ""
    width: int = 512
    height: int = 512
    steps: int = 8
    guidance_scale: float = 3.0
    shift: float = 5.0
    seed: int | None = None
    strength: float | None = None
    n: int = 1
    uncond_skip_layers: list[int] = field(default_factory=lambda: [22])
    source: ImageInput | None = None
    profile: str = "fast"
    extra: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        """JSON-safe description stored with jobs and output metadata."""
        summary: dict[str, Any] = {
            "mode": self.mode,
            "prompt": self.prompt,
            "negative_prompt": self.negative_prompt,
            "width": self.width,
            "height": self.height,
            "steps": self.steps,
            "guidance_scale": self.guidance_scale,
            "shift": self.shift,
            "seed": self.seed,
            "strength": self.strength,
            "n": self.n,
            "profile": self.profile,
        }
        if self.source is not None:
            # Never embed the raw reference bytes in job snapshots / metadata.
            summary["source"] = {
                "filename": self.source.filename,
                "mime_type": self.source.mime_type,
                "bytes": len(self.source.data),
            }
        return summary


@dataclass
class BackendResult:
    """What a backend returns for one requested image."""

    images: list[bytes]
    seed: int
    width: int
    height: int
    info: dict[str, Any] = field(default_factory=dict)


class GatewayError(Exception):
    """An error that should be shown to the caller with an HTTP status."""

    def __init__(
        self,
        message: str,
        *,
        code: str = "bad_request",
        status: int = 400,
        error_type: str | None = None,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.message = message
        self.code = code
        self.status = status
        self.error_type = error_type or error_type_for_status(status)
        self.retryable = retryable

    def to_dict(self) -> dict[str, Any]:
        error: dict[str, Any] = {"message": self.message, "type": self.error_type, "code": self.code}
        if self.retryable:
            error["retryable"] = True
        return {"error": error}


def error_type_for_status(status: int) -> str:
    """Map an HTTP status to an OpenAI-style error ``type`` string."""
    mapping = {
        400: "invalid_request_error",
        401: "authentication_error",
        403: "permission_error",
        404: "not_found_error",
        409: "conflict_error",
        413: "payload_too_large",
        422: "invalid_request_error",
        429: "rate_limit_error",
        500: "server_error",
        503: "service_unavailable",
        504: "timeout",
        507: "insufficient_storage",
    }
    return mapping.get(status, "api_error" if status >= 500 else "invalid_request_error")
