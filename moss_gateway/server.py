"""HTTP layer: OpenAI-compatible image API + task polling + mounted Web UI."""

from __future__ import annotations

import asyncio
import logging
import os
import secrets
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles

from . import __version__
from .config import GatewayConfig, load_config
from .jobs import JobManager
from .params import build_request
from .types import GatewayError, ImageInput

log = logging.getLogger("moss_gateway.server")

MAX_UPLOAD_BYTES = 30 * 1024 * 1024


def _public_error(err: dict[str, Any]) -> dict[str, Any]:
    return {key: err.get(key) for key in ("message", "type", "code", "retryable") if key in err}


def create_app(
    config: GatewayConfig | None = None,
    *,
    manager: JobManager | None = None,
    mount_ui: bool = True,
) -> FastAPI:
    cfg = config or load_config()
    jobs = manager or JobManager(cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        jobs.start()
        try:
            yield
        finally:
            jobs.stop()

    app = FastAPI(
        title="MOSS Image Gateway",
        description="把本地 MOSS-Image 变成 OpenAI 兼容的文生图 / 图生图服务，并提供简洁 Web UI。",
        version=__version__,
        lifespan=lifespan,
    )
    app.state.config = cfg
    app.state.jobs = jobs

    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ------------------------------------------------------------ errors
    @app.exception_handler(GatewayError)
    async def _gateway_error(_request: Request, exc: GatewayError) -> JSONResponse:
        return JSONResponse(status_code=exc.status, content=exc.to_dict())

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_request: Request, exc: RequestValidationError) -> JSONResponse:
        return JSONResponse(
            status_code=400,
            content={"error": {"message": f"请求参数无效：{exc.errors()}", "type": "invalid_request_error", "code": "invalid_request"}},
        )

    # -------------------------------------------------------------- auth
    def check_auth(request: Request) -> None:
        if not cfg.api_key:
            return
        header = request.headers.get("authorization", "")
        token = ""
        if header.lower().startswith("bearer "):
            token = header[7:].strip()
        if not token:
            token = request.headers.get("x-api-key", "").strip()
        if not token or not secrets.compare_digest(token, cfg.api_key):
            raise GatewayError(
                "API Key 无效或缺失。请在 Authorization: Bearer <key> 中提供网关配置的 api_key。",
                code="invalid_api_key",
                status=401,
            )

    # ------------------------------------------------------------ helpers
    async def submit_and_respond(request: Request, gen_request, *, response_format: str, async_mode: bool) -> JSONResponse:
        try:
            job = jobs.submit(gen_request)
        except GatewayError as exc:
            return JSONResponse(status_code=exc.status, content=exc.to_dict())
        status_url = f"/v1/tasks/{job.id}"
        if async_mode:
            return JSONResponse(
                status_code=202,
                content={
                    "task_id": job.id,
                    "id": job.id,
                    "object": "image.generation.task",
                    "status": "queued",
                    "status_url": status_url,
                    "poll_interval_ms": 500,
                },
            )
        finished = await asyncio.to_thread(job.done.wait, cfg.sync_timeout_seconds)
        if not finished:
            return JSONResponse(
                status_code=504,
                content={
                    "error": {
                        "message": f"同步等待超过 {cfg.sync_timeout_seconds:.0f} 秒，任务仍在后台运行（状态：{job.stage}）。任务 ID：{job.id}，可轮询 GET {status_url}",
                        "type": "timeout",
                        "code": "timeout",
                    },
                    "task_id": job.id,
                    "status_url": status_url,
                },
            )
        if job.status in {"failed", "cancelled"}:
            err = job.error or {"message": "生成失败", "type": "internal_error", "code": "internal_error", "status": 500}
            code = int(err.get("status") or 500)
            if code >= 500 or code == 499:
                code = 500
            return JSONResponse(status_code=code, content={"error": _public_error(err), "task_id": job.id})
        origin = str(request.base_url)
        snap = jobs.snapshot(job, include_b64=(response_format != "url"), origin=origin)
        result = snap["result"]
        return JSONResponse(
            status_code=200,
            content={
                "created": result["created"],
                "data": result["data"],
                "seed": result["seed"],
                "width": result["width"],
                "height": result["height"],
                "task_id": job.id,
                "model": cfg.model_name,
            },
        )

    def parse_response_format(value: Any) -> str:
        fmt = str(value or "b64_json").strip().lower()
        if fmt not in {"b64_json", "url"}:
            raise GatewayError(f"response_format 仅支持 b64_json 或 url，收到：{value!r}", code="invalid_request", status=400)
        return fmt

    # ------------------------------------------------------------ routes
    @app.get("/", include_in_schema=False)
    async def root() -> RedirectResponse:
        return RedirectResponse(url="/ui", status_code=307)

    @app.get("/health")
    async def health() -> JSONResponse:
        stats = jobs.stats()
        info = jobs.backend_info()
        state = str(info.get("state", "ready"))
        ok = bool(stats["worker_alive"]) and not stats["preload_error"] and state != "error"
        return JSONResponse(
            status_code=200 if ok else 503,
            content={
                "ok": ok,
                "service": "moss-image-gateway",
                "version": __version__,
                "model": cfg.model_name,
                "backend": info,
                "queue": stats,
                "ui": "/ui",
                "docs": "/docs",
            },
        )

    @app.get("/v1/models")
    async def list_models(request: Request) -> dict[str, Any]:
        check_auth(request)
        return {
            "object": "list",
            "data": [
                {
                    "id": cfg.model_name,
                    "object": "model",
                    "created": 0,
                    "owned_by": "local-moss-image",
                    "capabilities": ["txt2img", "img2img"],
                }
            ],
        }

    @app.post("/v1/images/generations")
    async def generations(request: Request, wait: str | None = None) -> JSONResponse:
        check_auth(request)
        try:
            body = await request.json()
        except Exception:
            raise GatewayError("请求体必须是 JSON 对象", code="invalid_json", status=400) from None
        if not isinstance(body, dict):
            raise GatewayError("请求体必须是 JSON 对象", code="invalid_json", status=400)
        if body.get("strength") is not None:
            raise GatewayError("strength 仅用于图生图（/v1/images/edits）；文生图请移除该字段", code="invalid_request", status=400)
        response_format = parse_response_format(body.get("response_format"))
        gen_request = build_request(
            cfg,
            body.get("prompt"),
            mode="txt2img",
            profile=body.get("profile"),
            quality=body.get("quality"),
            size=body.get("size"),
            width=body.get("width"),
            height=body.get("height"),
            steps=body.get("steps"),
            guidance_scale=body.get("guidance_scale"),
            shift=body.get("shift"),
            seed=body.get("seed"),
            n=body.get("n"),
            negative_prompt=body.get("negative_prompt"),
        )
        async_mode = bool(body.get("async") is True or body.get("wait") is False or str(wait).lower() in {"false", "0"})
        return await submit_and_respond(request, gen_request, response_format=response_format, async_mode=async_mode)

    @app.post("/v1/images/edits")
    async def edits(request: Request, wait: str | None = None) -> JSONResponse:
        check_auth(request)
        try:
            form = await request.form()
        except Exception:
            raise GatewayError("图生图请求必须是 multipart/form-data", code="invalid_request", status=400) from None
        if form.get("mask") is not None:
            raise GatewayError("当前本地图生图（SDEdit）不支持 mask 局部重绘，请只上传参考图 image。", code="mask_not_supported", status=400)
        # The OpenAI SDK / DSH send the field as ``image`` (or ``image[]`` when
        # several references are attached). Accept both spellings; more than one
        # upload is still rejected explicitly below instead of being truncated.
        uploads = [
            item
            for key in ("image", "image[]")
            for item in form.getlist(key)
            if hasattr(item, "read")
        ]
        if not uploads:
            raise GatewayError("图生图需要上传参考图片（表单字段名 image）", code="edit-image-missing", status=400)
        if len(uploads) > 1:
            raise GatewayError(
                f"当前仅支持 1 张参考图，收到 {len(uploads)} 张。请只保留一张参考图后重试。",
                code="too_many_references",
                status=400,
            )
        upload = uploads[0]
        data = await upload.read()
        if not data:
            raise GatewayError("上传的参考图片是空文件", code="edit-image-invalid", status=400)
        if len(data) > MAX_UPLOAD_BYTES:
            raise GatewayError("参考图片超过 30MB 限制", code="edit-image-too-large", status=413)
        source = ImageInput(
            data=data,
            filename=os.path.basename(str(getattr(upload, "filename", "") or "reference.png")),
            mime_type=str(getattr(upload, "content_type", "") or ""),
        )
        response_format = parse_response_format(form.get("response_format"))
        gen_request = build_request(
            cfg,
            form.get("prompt"),
            mode="img2img",
            profile=form.get("profile"),
            quality=form.get("quality"),
            size=form.get("size"),
            width=form.get("width"),
            height=form.get("height"),
            steps=form.get("steps"),
            guidance_scale=form.get("guidance_scale"),
            shift=form.get("shift"),
            seed=form.get("seed"),
            strength=form.get("strength"),
            n=form.get("n"),
            negative_prompt=form.get("negative_prompt"),
            source=source,
        )
        async_mode = bool(str(form.get("wait", "")).lower() in {"false", "0"} or str(form.get("async", "")).lower() in {"true", "1"} or str(wait).lower() in {"false", "0"})
        return await submit_and_respond(request, gen_request, response_format=response_format, async_mode=async_mode)

    @app.get("/v1/tasks/{job_id}")
    async def task_status(job_id: str, request: Request, format: str | None = None) -> JSONResponse:
        check_auth(request)
        job = jobs.get(job_id)
        if job is None:
            raise GatewayError(f"任务不存在或已过期：{job_id}", code="task_not_found", status=404)
        payload = jobs.snapshot(job, include_b64=(str(format).lower() != "url"), origin=str(request.base_url))
        return JSONResponse(status_code=200, content=payload)

    @app.delete("/v1/tasks/{job_id}")
    async def task_cancel(job_id: str, request: Request) -> JSONResponse:
        check_auth(request)
        job = jobs.cancel(job_id)
        if job is None:
            raise GatewayError(f"任务不存在或已过期：{job_id}", code="task_not_found", status=404)
        if job.status == "running":
            raise GatewayError(
                "任务正在 GPU 上执行，本地推理无法安全地中途停止，请等待它完成。",
                code="task_running_not_cancellable",
                status=409,
            )
        if job.status != "cancelled":
            raise GatewayError(f"任务已结束（状态：{job.status}），无法取消。", code="task_already_finished", status=409)
        return JSONResponse(status_code=200, content=jobs.snapshot(job, include_b64=False, origin=str(request.base_url)))

    # ------------------------------------------------------------- outputs
    output_dir = cfg.resolved_output_dir()
    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        app.mount("/outputs", StaticFiles(directory=str(output_dir)), name="outputs")

    # ----------------------------------------------------------------- UI
    if mount_ui:
        from .ui import mount_ui as _mount_ui

        _mount_ui(app, jobs, cfg)

    return app


def main() -> None:  # pragma: no cover - thin wrapper
    import uvicorn

    cfg = load_config()
    app = create_app(cfg)
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level="info")
