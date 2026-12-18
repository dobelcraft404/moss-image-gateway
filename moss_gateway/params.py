"""Translate loosely-typed HTTP / UI parameters into a GenerationRequest.

Both the OpenAI-compatible HTTP API and the Gradio UI go through
:func:`build_request`, so size caps, validation and defaults are identical
regardless of the entry point.
"""

from __future__ import annotations

import re
from typing import Any

from .config import GatewayConfig
from .types import GatewayError, GenerationRequest, ImageInput

#: Hard safety ceiling for explicit width / height.  MOSS-Image is a
#: 1024px-native model; larger canvases are slow and may exhaust VRAM.
MAX_SIDE = 2048
MIN_SIDE = 64
SIZE_QUANTUM = 16

_QUALITY_TO_PROFILE = {
    "auto": "fast",
    "low": "fast",
    "standard": "balanced",
    "medium": "balanced",
    "high": "quality",
    "hd": "quality",
    "1k": "quality",
    "2k": "native",
    "ultra": "native",
}

_RATIO_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(?::|/|x|×|\*)\s*(\d+(?:\.\d+)?)\s*$", re.IGNORECASE)


def _fail(message: str, code: str = "invalid_request") -> GatewayError:
    return GatewayError(message, code=code, status=400)


def _to_float(value: Any, name: str) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        raise _fail(f"{name} 必须是数字，收到：{value!r}") from None


def _to_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise _fail(f"{name} 必须是整数")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise _fail(f"{name} 必须是整数，收到：{value!r}") from None
    if number != int(number):
        raise _fail(f"{name} 必须是整数，收到：{value!r}")
    return int(number)


def _quantize(value: float) -> int:
    return max(MIN_SIDE, min(MAX_SIDE, int(round(value / SIZE_QUANTUM)) * SIZE_QUANTUM))


def _ratio_dimensions(ratio: str | None, profile: dict[str, Any]) -> tuple[int, int]:
    ratio = (ratio or "1:1").strip().lower()
    if ratio in {"auto", "default", ""}:
        ratio = "1:1"
    match = _RATIO_RE.match(ratio)
    if not match:
        raise _fail(f"无法识别尺寸 {ratio!r}；请使用 1:1、16:9、9:16、4:3 等比例，或用 width/height 指定像素")
    rw, rh = float(match.group(1)), float(match.group(2))
    if rw <= 0 or rh <= 0:
        raise _fail("尺寸比例的宽高必须大于 0")
    max_side = min(int(profile.get("max_side", 512)), MAX_SIDE)
    max_pixels = min(int(profile.get("max_pixels", max_side * max_side)), MAX_SIDE * MAX_SIDE)
    long_side = max_side
    if rw >= rh:
        width = long_side
        height = long_side * rh / rw
    else:
        height = long_side
        width = long_side * rw / rh
    if width * height > max_pixels:
        factor = (max_pixels / (width * height)) ** 0.5
        width *= factor
        height *= factor
    return _quantize(width), _quantize(height)


def resolve_profile(config: GatewayConfig, profile: str | None = None, quality: str | None = None) -> tuple[str, dict[str, Any]]:
    """Pick a profile: explicit ``profile`` > ``quality`` alias > default."""
    name = profile
    if not name and quality:
        mapped = _QUALITY_TO_PROFILE.get(str(quality).strip().lower())
        if mapped is None:
            raise _fail(f"无法识别 quality={quality!r}；请改用 profile=fast/balanced/quality/native 之一")
        name = mapped
    try:
        return config.profile(name)
    except ValueError as exc:
        raise _fail(str(exc)) from None


def build_request(
    config: GatewayConfig,
    prompt: Any,
    *,
    mode: str = "txt2img",
    profile: str | None = None,
    quality: str | None = None,
    size: str | None = None,
    width: Any = None,
    height: Any = None,
    steps: Any = None,
    guidance_scale: Any = None,
    shift: Any = None,
    seed: Any = None,
    strength: Any = None,
    n: Any = None,
    negative_prompt: Any = None,
    source: ImageInput | None = None,
) -> GenerationRequest:
    prompt_text = "" if prompt is None else str(prompt)
    prompt_text = prompt_text.strip()
    if mode == "txt2img" and not prompt_text:
        raise _fail("prompt 不能为空")
    if mode == "img2img" and source is None:
        raise _fail("图生图需要参考图片", code="edit-image-missing")

    profile_name, profile_cfg = resolve_profile(config, profile, quality)

    explicit_w = width not in (None, "")
    explicit_h = height not in (None, "")
    if explicit_w != explicit_h:
        raise _fail("width 和 height 必须同时提供")
    if explicit_w and config.allow_exact_sizes:
        w = _quantize(_to_float(width, "width"))
        h = _quantize(_to_float(height, "height"))
    else:
        w, h = _ratio_dimensions(size, profile_cfg)

    resolved_steps = steps if steps not in (None, "") else profile_cfg.get("steps", 8)
    resolved_steps = _to_int(resolved_steps, "steps")
    if not 1 <= resolved_steps <= 80:
        raise _fail("steps 必须在 1–80 之间")

    resolved_n = 1 if n in (None, "") else _to_int(n, "n")
    if not 1 <= resolved_n <= 8:
        raise _fail("n 必须在 1–8 之间")

    negative = "" if negative_prompt is None else str(negative_prompt)

    gs = 3.0 if guidance_scale in (None, "") else _to_float(guidance_scale, "guidance_scale")
    if not 0.0 <= gs <= 20.0:
        raise _fail("guidance_scale 必须在 0–20 之间")

    shift_value = 5.0 if shift in (None, "") else _to_float(shift, "shift")
    if not 0.1 <= shift_value <= 20.0:
        raise _fail("shift 必须在 0.1–20 之间")

    resolved_seed: int | None
    if seed in (None, "") or str(seed).strip() == "-1":
        resolved_seed = None
    else:
        resolved_seed = _to_int(seed, "seed")
        if not 0 <= resolved_seed <= 2**31 - 1:
            raise _fail("seed 必须在 0–2147483647 之间（-1 或留空表示随机）")

    resolved_strength: float | None = None
    if mode == "img2img":
        resolved_strength = 0.8 if strength in (None, "") else _to_float(strength, "strength")
        if not 0.0 <= resolved_strength <= 1.0:
            raise _fail("strength 必须在 0–1 之间（建议 0.35–0.75）")

    return GenerationRequest(
        prompt=prompt_text,
        mode=mode,
        negative_prompt=negative,
        width=w,
        height=h,
        steps=resolved_steps,
        guidance_scale=gs,
        shift=shift_value,
        seed=resolved_seed,
        strength=resolved_strength,
        n=resolved_n,
        source=source,
        profile=profile_name,
    )
