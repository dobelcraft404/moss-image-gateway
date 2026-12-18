"""Deterministic, dependency-light backend used by tests and UI previews.

It produces real PNG files (gradient + geometric motif, optionally blended
with the reference image for img2img) without touching a GPU or model weights.
Enable with ``MOSS_GATEWAY_BACKEND=mock`` / ``--backend mock``.
"""

from __future__ import annotations

import hashlib
import io
import random
import time

from ..types import BackendResult, GatewayError, GenerationRequest
from .base import Backend, ProgressFn, register_backend


@register_backend("mock")
class MockBackend(Backend):
    def load(self) -> None:
        return None

    @staticmethod
    def _seed(request: GenerationRequest) -> int:
        if request.seed is not None and request.seed >= 0:
            return int(request.seed)
        return random.SystemRandom().randrange(0, 2**31 - 1)

    def _render(self, request: GenerationRequest, seed: int, index: int) -> bytes:
        from PIL import Image, ImageDraw

        digest = hashlib.sha256(f"{request.prompt}|{seed}|{index}".encode("utf-8")).digest()
        width, height = request.width, request.height
        c1 = (60 + digest[0] % 160, 40 + digest[1] % 150, 90 + digest[2] % 150)
        c2 = (60 + digest[3] % 160, 80 + digest[4] % 150, 50 + digest[5] % 160)
        base = Image.new("RGB", (width, height), c1)
        draw = ImageDraw.Draw(base, "RGBA")
        for y in range(height):
            t = y / max(1, height - 1)
            draw.line([(0, y), (width, y)], fill=tuple(int(c1[k] * (1 - t) + c2[k] * t) for k in range(3)))
        # A playful motif whose placement depends on the seed.
        rx = digest[6] / 255.0
        cx = int(width * (0.25 + 0.5 * rx))
        cy = int(height * (0.3 + 0.4 * digest[7] / 255.0))
        radius = int(min(width, height) * (0.18 + 0.12 * digest[8] / 255.0))
        accent = (230, 190 + digest[9] % 60, 120 + digest[10] % 120, 210)
        draw.ellipse([cx - radius, cy - radius, cx + radius, cy + radius], fill=accent)
        draw.rectangle(
            [int(width * 0.08), int(height * 0.82), int(width * 0.92), int(height * 0.92)],
            fill=(20, 20, 30, 150),
        )
        # ASCII-only label: default PIL font has no CJK glyphs.
        label = f"MOCK | {request.mode} | seed {seed} | {width}x{height}"
        if request.mode == "img2img" and request.strength is not None:
            label += f" | strength {request.strength:.2f}"
        draw.text((int(width * 0.10), int(height * 0.855)), label[:72], fill=(245, 245, 245, 255))

        if request.mode == "img2img":
            if request.source is None:
                raise GatewayError("图生图需要参考图", code="edit-image-missing")
            try:
                src = Image.open(io.BytesIO(request.source.data)).convert("RGB")
            except Exception as exc:
                raise GatewayError(f"参考图无法解码：{exc}", code="edit-image-invalid") from exc
            src = src.resize((width, height), Image.Resampling.LANCZOS)
            strength = float(request.strength if request.strength is not None else 0.8)
            base = Image.blend(src, base, max(0.0, min(1.0, strength)))
        buf = io.BytesIO()
        base.save(buf, format="PNG")
        return buf.getvalue()

    def generate(self, request: GenerationRequest, progress: ProgressFn | None = None) -> BackendResult:
        seed = self._seed(request)
        images: list[bytes] = []
        total = max(1, request.steps * max(1, request.n))
        done = 0
        for index in range(max(1, request.n)):
            if progress:
                progress("denoise", done, total)
            if self.config.mock_delay > 0:
                remaining = float(self.config.mock_delay)
                while remaining > 0:
                    time.sleep(min(0.1, remaining))
                    remaining -= 0.1
                    done += 1
                    if progress:
                        progress("denoise", min(total, done), total)
            images.append(self._render(request, seed + index, index))
            done += max(1, request.steps)
        if progress:
            progress("done", total, total)
        info: dict[str, object] = {"mock": True, "profile": request.profile, "mode": request.mode}
        if request.mode == "img2img":
            strength = float(request.strength if request.strength is not None else 0.8)
            applied = int(round(request.steps * strength))
            info.update(
                {
                    "strength": strength,
                    "total_steps": request.steps,
                    "applied_steps": applied,
                    "start_sigma": round(1.0 - applied / max(1, request.steps), 4),
                }
            )
        return BackendResult(
            images=images,
            seed=seed,
            width=request.width,
            height=request.height,
            info=info,
        )
