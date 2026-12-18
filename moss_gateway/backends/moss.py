"""MOSS-Image backend: text-to-image + SDEdit image-to-image on the same model.

Text-to-image calls the upstream ``MOSSImagePipeline.__call__`` unchanged.

Image-to-image is implemented locally with SDEdit on the flow-matching
trajectory, which needs no extra checkpoint or LoRA:

1. Encode the reference image with the FLUX.2 VAE (posterior mode) and repack
   the 32-channel VAE latent into MOSS's 128-channel patchified latent space,
   inverting the BatchNorm-style affine used by MOSS's decode path.
2. Forward-noising: ``x_t = (1 - sigma_k) * x_0 + sigma_k * noise`` where
   ``sigma_k`` is taken from MOSS's own shifted, nearest-grid schedule.
3. Run the unmodified upstream denoising loop from step ``k`` to the end
   (CFG + skip-layer guidance are preserved) and decode as usual.

The public pipeline is reused as-is; only the scheduler instance handed to it
is a fresh object whose ``set_timesteps`` drops the already-noised prefix.
"""

from __future__ import annotations

import io
import random
import threading
import time
from typing import Any

from ..types import BackendResult, GatewayError, GenerationRequest
from .base import Backend, ProgressFn, register_backend


@register_backend("moss")
class MossBackend(Backend):
    def __init__(self, config) -> None:
        super().__init__(config)
        self.pipe: Any = None
        self._load_lock = threading.Lock()
        self._gen_lock = threading.Lock()
        self._state = "unloaded"
        self._load_error = ""
        self._load_started = 0.0
        self._load_seconds = 0.0
        self._torch: Any = None
        self._torch_device: Any = None
        self._info: dict[str, Any] = {}

    # ------------------------------------------------------------------ load
    def load(self) -> None:
        if self._state == "ready":
            return
        with self._load_lock:
            if self._state == "ready":
                return
            self._state = "loading"
            self._load_started = time.time()
            self._load_error = ""
            try:
                self._load_impl()
            except Exception as exc:
                self._state = "error"
                self._load_error = f"{type(exc).__name__}: {exc}"
                raise
            self._state = "ready"
            self._load_seconds = time.time() - self._load_started

    def _load_impl(self) -> None:
        import torch

        self._torch = torch
        model_dir = self.config.resolved_model_dir()
        if model_dir is None:
            raise ValueError("未配置 model_dir：请复制 config.example.json 为 config.local.json 并填写本地 MOSS 模型目录")
        if not model_dir.is_dir():
            raise FileNotFoundError(f"模型目录不存在：{model_dir}")
        if not (model_dir / "model_index.json").is_file():
            raise FileNotFoundError(
                f"{model_dir} 不是 MOSS diffusers 模型目录（缺少 model_index.json）"
            )

        requested_device = (self.config.device or "auto").strip().lower()
        if requested_device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            device = self.config.device
        if device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("配置要求 CUDA，但当前 PyTorch 报告 CUDA 不可用")
        self._torch_device = torch.device(device)

        from diffusers import DiffusionPipeline

        print(f"[moss] loading pipeline from {model_dir} ...", flush=True)
        pipe = DiffusionPipeline.from_pretrained(
            str(model_dir),
            custom_pipeline="pipeline_moss_image",
            trust_remote_code=True,
            local_files_only=True,
            torch_dtype={"default": torch.bfloat16, "vae": torch.float32},
        )

        offload = (self.config.offload or "auto").strip().lower()
        if offload == "auto":
            if not device.startswith("cuda"):
                offload = "none"
            else:
                total_gib = torch.cuda.get_device_properties(self._torch_device).total_memory / 1024**3
                offload = "hybrid" if total_gib < 12 else ("model" if total_gib < 40 else "none")
        if not device.startswith("cuda") and offload in {"hybrid", "model", "sequential"}:
            print(f"[moss] CPU device: ignoring offload={offload!r}", flush=True)
            offload = "none"
        if offload == "hybrid":
            from .offload import enable_hybrid_offload

            enable_hybrid_offload(pipe, self._torch_device)
        elif offload == "model":
            pipe.enable_model_cpu_offload(device=str(self._torch_device))
        elif offload == "sequential":
            pipe.enable_sequential_cpu_offload(device=str(self._torch_device))
        elif offload == "none":
            pipe.to(self._torch_device)
        else:
            raise ValueError(f"未知 offload 模式：{offload!r}（可用 auto/hybrid/model/sequential/none）")

        self._info = {
            "device": str(self._torch_device),
            "offload": offload,
            "model_dir": str(model_dir),
            "torch": torch.__version__,
            "cuda": torch.version.cuda if torch.cuda.is_available() else None,
        }
        if device.startswith("cuda"):
            props = torch.cuda.get_device_properties(self._torch_device)
            self._info["gpu"] = props.name
            self._info["vram_total_mib"] = round(props.total_memory / 1024**2)
        # MOSSImagePipeline is a DiffusionPipeline (not an nn.Module): the
        # upstream runtime never calls .eval() on it; its submodules are put in
        # eval mode by from_pretrained / the offload hooks.
        self.pipe = pipe
        print(
            f"[moss] pipeline ready in {time.time() - self._load_started:.1f}s device={device} offload={offload}",
            flush=True,
        )

    # ------------------------------------------------------------------ info
    def info(self) -> dict[str, Any]:
        data: dict[str, Any] = {
            "backend": self.name,
            "state": self._state,
            "loaded": self._state == "ready",
            "load_seconds": round(self._load_seconds, 2) if self._load_seconds else None,
        }
        if self._load_error:
            data["load_error"] = self._load_error
        data.update(self._info)
        torch = self._torch
        if torch is not None and self._state == "ready" and torch.cuda.is_available():
            try:
                free, total = torch.cuda.mem_get_info(self._torch_device)
                data["vram_free_mib"] = round(free / 1024**2)
                data["vram_used_mib"] = round((total - free) / 1024**2)
            except Exception:  # pragma: no cover - telemetry only
                pass
        return data

    # -------------------------------------------------------------- generate
    def generate(self, request: GenerationRequest, progress: ProgressFn | None = None) -> BackendResult:
        if self._state != "ready":
            self.load()
        assert self.pipe is not None
        with self._gen_lock:
            seed = request.seed
            if seed is None or seed < 0:
                seed = random.SystemRandom().randrange(0, 2**31 - 1)
            images: list[bytes] = []
            info: dict[str, Any] = {}
            count = max(1, int(request.n))
            for index in range(count):
                image_bytes, item_info = self._generate_one(request, seed + index, progress, index, count)
                images.append(image_bytes)
                info = item_info
            info["profile"] = request.profile
            return BackendResult(
                images=images,
                seed=seed,
                width=request.width,
                height=request.height,
                info=info,
            )

    def _new_scheduler(self, shift: float):
        cls = type(self.pipe.scheduler)
        return cls.from_config(self.pipe.scheduler.config, shift=float(shift))

    def _generate_one(
        self,
        request: GenerationRequest,
        seed: int,
        progress: ProgressFn | None,
        index: int,
        count: int,
    ):
        torch = self._torch
        pipe = self.pipe
        device = self._torch_device
        width, height = int(request.width), int(request.height)
        steps = int(request.steps)
        report = progress or (lambda *_args, **_kwargs: None)
        generator = torch.Generator("cpu").manual_seed(int(seed) & 0x7FFFFFFF)
        is_edit = request.mode == "img2img"
        offset = index * steps
        grand_total = steps * count

        started = time.time()
        if is_edit:
            scheduler, latents, meta = self._prepare_img2img(request, generator, device, torch)
            if scheduler is None:
                # Strength so low that no denoising step would run: return the
                # resized reference untouched (identity edit).
                elapsed = round(time.time() - started, 2)
                if progress:
                    progress("done", grand_total, grand_total)
                return latents, {
                    "mode": "img2img",
                    **meta,
                    "elapsed_seconds": elapsed,
                    "seed": seed,
                    "width": width,
                    "height": height,
                    "steps_requested": steps,
                }
            # ``latents`` now holds the SDEdit starting point (clean reference
            # mixed with noise at the chosen schedule level).  ``prepared`` is
            # the flag the denoising branch below checks for img2img.
            prepared = latents
        else:
            prepared = None
            latents = None

        orig_progress_bar = pipe.progress_bar
        counter = {"done": 0}

        def progress_bar(items):
            items = list(items)
            for i, timestep in enumerate(items):
                report("denoise", offset + i, grand_total)
                yield timestep
                counter["done"] = i + 1

        pipe.progress_bar = progress_bar
        try:
            report("encode", offset, grand_total)
            common = dict(
                prompt=request.prompt,
                height=height,
                width=width,
                num_inference_steps=steps,
                guidance_scale=float(request.guidance_scale),
                negative_prompt=request.negative_prompt or "",
                generator=generator,
                uncond_skip_layers=tuple(request.uncond_skip_layers),
                max_sequence_length=4096,
                output_type="pil",
            )
            with torch.no_grad():
                if prepared is None:
                    pipe.scheduler = self._new_scheduler(request.shift)
                    out = pipe(**common)
                    item_info = {"scheduler_steps": steps, "start_sigma": 1.0, "mode": "txt2img"}
                else:
                    pipe.scheduler = scheduler
                    report("denoise", offset, grand_total)
                    out = pipe(**common, latents=latents)
                    item_info = {"mode": "img2img", **meta}
            report("decode", offset + counter["done"], grand_total)
            images = out.images if hasattr(out, "images") else out
            image = images[0] if isinstance(images, (list, tuple)) else images
        finally:
            pipe.progress_bar = orig_progress_bar
        buf = io.BytesIO()
        image.save(buf, format="PNG")
        item_info.update(
            {
                "elapsed_seconds": round(time.time() - started, 2),
                "seed": seed,
                "width": width,
                "height": height,
                "steps_requested": steps,
            }
        )
        if count == 1 and progress:
            report("done", grand_total, grand_total)
        return buf.getvalue(), item_info

    # ----------------------------------------------------------- img2img prep
    def _prepare_img2img(self, request: GenerationRequest, generator, device, torch):
        """Return (sliced_scheduler, initial_latents, meta).

        For an identity edit (strength rounds to zero denoising steps) the
        scheduler is ``None`` and the second item is the PNG bytes of the
        (resized) reference image.
        """
        from PIL import Image

        if request.source is None:
            raise GatewayError("图生图需要上传参考图片", code="edit-image-missing")
        try:
            source = Image.open(io.BytesIO(request.source.data))
            source.load()
            source = source.convert("RGB")
        except Exception as exc:
            raise GatewayError(f"参考图片无法解码：{exc}", code="edit-image-invalid") from exc

        width, height = int(request.width), int(request.height)
        if source.size != (width, height):
            source = source.resize((width, height), Image.Resampling.LANCZOS)

        steps = int(request.steps)
        strength = float(request.strength if request.strength is not None else 0.8)
        strength = max(0.0, min(1.0, strength))

        scheduler = self._new_scheduler(request.shift)
        scheduler.set_timesteps(steps, device=device)
        full_timesteps = scheduler.timesteps.clone()
        full_sigmas = scheduler.sigmas.clone()
        total = int(full_timesteps.shape[0])
        init_steps = int(round(total * strength))

        if init_steps <= 0 or strength <= 0.0:
            # Identity edit: no model call.
            buf = io.BytesIO()
            source.save(buf, format="PNG")
            meta = {
                "strength": strength,
                "applied_steps": 0,
                "total_steps": total,
                "start_sigma": 0.0,
            }
            return None, buf.getvalue(), meta
        init_steps = min(init_steps, total)
        skip = total - init_steps
        start_sigma = float(full_sigmas[skip].item())

        pipe = self.pipe
        import numpy as np

        arr = np.asarray(source, dtype=np.float32) / 127.5 - 1.0
        x = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device=device, dtype=torch.float32)
        vae = pipe.vae
        with torch.no_grad():
            z32 = vae.encode(x).latent_dist.mode().float()
            bn = vae.bn
            eps = float(vae.config.batch_norm_eps)
            b, c, hh, ww = z32.shape
            if hh % 2 or ww % 2:
                raise RuntimeError(f"VAE latent spatial size must be even, got {(hh, ww)}")
            # Invert the decode-time 2x2 patch shuffle (32ch @ 2h,2w -> 128ch @ h,w).
            z128 = (
                z32.reshape(b, c, hh // 2, 2, ww // 2, 2)
                .permute(0, 1, 3, 5, 2, 4)
                .reshape(b, c * 4, hh // 2, ww // 2)
                .contiguous()
            )
            denom = (bn.running_var.float() + eps).sqrt().to(device=z128.device).view(1, -1, 1, 1)
            mean = bn.running_mean.float().to(device=z128.device).view(1, -1, 1, 1)
            clean = (z128 - mean) / denom

        from diffusers.utils.torch_utils import randn_tensor

        noise = randn_tensor(clean.shape, generator=generator, device=device, dtype=torch.float32)
        init_latents = ((1.0 - start_sigma) * clean + start_sigma * noise).to(device=device, dtype=torch.float32)

        # Hand the unmodified pipeline a scheduler that starts at step ``skip``.
        # The upstream MOSSImagePipeline.__call__ always invokes
        # ``self.scheduler.set_timesteps(num_inference_steps, device=device)``
        # again, so the tail slice has to happen inside that call.  We therefore
        # use a fresh scheduler instance whose bound set_timesteps computes the
        # full schedule and then keeps only the last ``init_steps`` entries.
        # Everything else (CFG, skip-layer guidance, Euler step, decode) stays
        # upstream code, untouched.
        run_scheduler = self._new_scheduler(request.shift)
        original_set_timesteps = type(run_scheduler).set_timesteps

        def _tail_set_timesteps(num_inference_steps: int = 50, device=None) -> None:
            original_set_timesteps(run_scheduler, num_inference_steps, device=device)
            run_scheduler.timesteps = run_scheduler.timesteps[skip:].clone()
            run_scheduler.sigmas = run_scheduler.sigmas[skip:].clone()
            run_scheduler._step_index = None
            run_scheduler._begin_index = None

        run_scheduler.set_timesteps = _tail_set_timesteps  # type: ignore[method-assign]
        scheduler = run_scheduler

        meta = {
            "strength": strength,
            "total_steps": total,
            "applied_steps": init_steps,
            "skipped_steps": skip,
            "start_sigma": round(start_sigma, 4),
        }
        return scheduler, init_latents, meta
