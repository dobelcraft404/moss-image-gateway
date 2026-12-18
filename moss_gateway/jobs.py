"""Asynchronous job queue with a single worker thread.

One GPU should serve one image at a time, so every request (sync HTTP, DSH
tool calls, or clicks in the Web UI) is funnelled through one FIFO queue.  The
HTTP layer can wait on the job's event for OpenAI-style synchronous calls or
return immediately with a task id for polling.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import time
import uuid
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from typing import Any

from .backends.base import Backend, create_backend
from .config import GatewayConfig
from .types import BackendResult, GatewayError, GenerationRequest

log = logging.getLogger("moss_gateway.jobs")

_TERMINAL = {"succeeded", "failed", "cancelled"}
_STAGE_PROGRESS = {
    "queued": 0.0,
    "loading": 0.02,
    "encode": 0.04,
    "denoise": 0.10,
    "decode": 0.92,
    "saving": 0.97,
    "done": 1.0,
}


def _friendly_error(exc: BaseException) -> dict[str, Any]:
    if isinstance(exc, GatewayError):
        error: dict[str, Any] = {
            "message": exc.message,
            "type": exc.error_type,
            "code": exc.code,
            "status": exc.status,
        }
        if exc.retryable:
            error["retryable"] = True
        return error
    text = f"{type(exc).__name__}: {exc}"
    lowered = text.lower()
    if "outofmemory" in lowered or "out of memory" in lowered:
        return {
            "message": "显存不足（OOM）。请降低分辨率或档位（fast → 512px / 8 步）、减少步数，保持 offload=auto/hybrid 后重试。",
            "type": "gpu_oom",
            "code": "gpu_oom",
            "status": 507,
            "detail": text[:500],
        }
    if isinstance(exc, (FileNotFoundError, ValueError)) and "moss" in (type(exc).__module__ or "").lower():
        return {"message": f"模型加载失败：{exc}", "type": "model_error", "code": "model_error", "status": 500}
    return {
        "message": f"生成失败：{type(exc).__name__}: {str(exc)[:500]}",
        "type": "internal_error",
        "code": "internal_error",
        "status": 500,
    }


@dataclass
class Job:
    id: str
    request: GenerationRequest
    status: str = "queued"
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    progress: float = 0.0
    stage: str = "queued"
    step: int = 0
    total_steps: int | None = None
    error: dict[str, Any] | None = None
    result: BackendResult | None = None
    outputs: list[dict[str, Any]] = field(default_factory=list)
    done: threading.Event = field(default_factory=threading.Event, repr=False)


class JobManager:
    def __init__(self, config: GatewayConfig, backend: Backend | None = None) -> None:
        self.config = config
        self.backend: Backend = backend or create_backend(config)
        self._lock = threading.RLock()
        self._cv = threading.Condition(self._lock)
        self._jobs: "OrderedDict[str, Job]" = OrderedDict()
        self._queue: deque[str] = deque()
        self._active: str | None = None
        self._stop = False
        self._thread: threading.Thread | None = None
        self._preload_started = False
        self._preload_finished = False
        self._preload_error = ""

    # ----------------------------------------------------------- lifecycle
    def start(self) -> None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return
            self._stop = False
            self._thread = threading.Thread(target=self._run, name="moss-gateway-worker", daemon=True)
            self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=timeout)

    # -------------------------------------------------------------- queue
    def submit(self, request: GenerationRequest) -> Job:
        self.prune()
        with self._cv:
            if self._stop:
                raise GatewayError("服务正在关闭，无法接受新任务", code="shutting_down", status=503)
            if len(self._queue) >= self.config.max_queue:
                raise GatewayError(
                    f"任务队列已满（{self.config.max_queue} 个等待中），请稍后再试",
                    code="queue_full",
                    status=429,
                    retryable=True,
                )
            job = Job(id="task_" + uuid.uuid4().hex[:24], request=request)
            self._jobs[job.id] = job
            self._queue.append(job.id)
            self._cv.notify_all()
            return job

    def get(self, job_id: str) -> Job | None:
        self.prune()
        with self._lock:
            return self._jobs.get(job_id)

    def wait(self, job_id: str, timeout: float | None = None) -> Job | None:
        job = self.get(job_id)
        if job is None:
            return None
        job.done.wait(timeout)
        return job

    def cancel(self, job_id: str) -> Job | None:
        """Cancel a job that is still queued (running jobs cannot be stopped)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status == "queued":
                try:
                    self._queue.remove(job_id)
                except ValueError:
                    pass
                job.status = "cancelled"
                job.stage = "cancelled"
                job.finished_at = time.time()
                job.error = {"message": "任务已取消", "type": "cancelled", "code": "cancelled", "status": 499}
                job.done.set()
            return job

    def prune(self) -> None:
        ttl = max(0.0, float(self.config.task_ttl_seconds))
        now = time.time()
        with self._lock:
            stale = [
                job_id
                for job_id, job in self._jobs.items()
                if job.status in _TERMINAL and job.finished_at is not None and now - job.finished_at > ttl
            ]
            for job_id in stale:
                self._jobs.pop(job_id, None)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "queued": len(self._queue),
                "running": 1 if self._active else 0,
                "capacity": self.config.max_queue,
                "retained_jobs": len(self._jobs),
                "active_job": self._active,
                "worker_alive": bool(self._thread is not None and self._thread.is_alive()),
                "preload_finished": self._preload_finished,
                "preload_error": self._preload_error or None,
            }

    def backend_info(self) -> dict[str, Any]:
        try:
            info = dict(self.backend.info())
        except Exception as exc:  # pragma: no cover - telemetry must not fail health
            info = {"backend": self.backend.name, "error": str(exc)}
        return info

    # ------------------------------------------------------------- worker
    def _run(self) -> None:
        if self.config.preload:
            try:
                log.info("preloading backend %s ...", self.backend.name)
                self.backend.load()
                with self._lock:
                    self._preload_finished = True
                log.info("backend %s ready", self.backend.name)
            except Exception as exc:  # keep serving; load errors surface per job
                with self._lock:
                    self._preload_error = f"{type(exc).__name__}: {exc}"
                log.exception("backend preload failed")
        else:
            with self._lock:
                self._preload_finished = True
        while True:
            with self._cv:
                while not self._queue and not self._stop:
                    self._cv.wait(0.5)
                if not self._queue:
                    if self._stop:
                        return
                    continue
                job_id = self._queue.popleft()
                job = self._jobs.get(job_id)
                if job is None or job.status != "queued":
                    continue
                self._active = job_id
                job.status = "running"
                job.started_at = time.time()
                job.stage = "loading"
                job.progress = 0.02
            try:
                self._process(job)
            finally:
                with self._cv:
                    self._active = None
                    self._cv.notify_all()

    def _process(self, job: Job) -> None:
        request = job.request
        started = time.time()

        def on_progress(stage: str, current: int, total: int | None) -> None:
            with self._lock:
                job.stage = "done" if stage == "done" else ("denoising" if stage == "denoise" else stage)
                job.step = int(current)
                job.total_steps = total
                if stage == "done":
                    job.progress = 0.97
                elif total:
                    fraction = max(0.0, min(1.0, current / float(total)))
                    if stage == "encode":
                        job.progress = 0.04 + 0.05 * fraction
                    elif stage == "denoise":
                        job.progress = 0.10 + 0.80 * fraction
                    else:
                        job.progress = 0.90 + 0.06 * fraction

        try:
            if not isinstance(self.backend.name, str):
                raise RuntimeError("invalid backend")
            if job.stage == "loading":
                # MossBackend.load() is idempotent; mock is a no-op.
                if getattr(self.backend, "_state", "ready") != "ready":
                    try:
                        self.backend.load()
                    except Exception as exc:
                        self.backend._state = "error"
                        self.backend._load_error = f"{type(exc).__name__}: {exc}"
                        raise
            result = self.backend.generate(request, progress=on_progress)
            result.info.setdefault("backend", self.backend.name)
            with self._lock:
                job.stage = "saving"
                job.progress = 0.97
            outputs = self._save_outputs(job, result)
            with self._lock:
                job.result = result
                job.outputs = outputs
                job.status = "succeeded"
                job.stage = "done"
                job.progress = 1.0
                job.finished_at = time.time()
                log.info(
                    "job %s succeeded in %.1fs (%s)",
                    job.id,
                    job.finished_at - started,
                    f"{result.width}x{result.height}",
                )
        except Exception as exc:
            log.exception("job %s failed", job.id)
            with self._lock:
                job.status = "failed"
                job.stage = "failed"
                job.error = _friendly_error(exc)
                job.finished_at = time.time()
        finally:
            job.done.set()

    def _save_outputs(self, job: Job, result: BackendResult) -> list[dict[str, Any]]:
        folder = self.config.resolved_output_dir()
        if folder is None:
            return []
        folder.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime(job.finished_at or time.time()))
        outputs: list[dict[str, Any]] = []
        for index, data in enumerate(result.images):
            stem = f"{stamp}_{job.id[-6:]}_{index + 1}"
            filename = stem + ".png"
            path = folder / filename
            path.write_bytes(data)
            outputs.append(
                {
                    "index": index,
                    "filename": filename,
                    "path": str(path),
                    "url": f"/outputs/{filename}",
                    "bytes": len(data),
                }
            )
        meta_name = f"{stamp}_{job.id[-6:]}.json"
        try:
            metadata = {
                "task_id": job.id,
                "created": int(job.finished_at or time.time()),
                "request": job.request.summary(),
                "seed": result.seed,
                "width": result.width,
                "height": result.height,
                "info": result.info,
                "outputs": outputs,
            }
            (folder / meta_name).write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:  # metadata is best-effort
            log.exception("failed to write metadata for %s", job.id)
        return outputs

    # ----------------------------------------------------------- snapshots
    def snapshot(self, job: Job, include_b64: bool = True, origin: str = "") -> dict[str, Any]:
        """OpenAI-ish task representation.  Never call while holding the lock."""
        with self._lock:
            status = job.status
            data: dict[str, Any] = {
                "id": job.id,
                "task_id": job.id,
                "object": "image.generation.task",
                "model": self.config.model_name,
                "status": status,
                "progress": round(float(job.progress), 4),
                "stage": job.stage,
                "step": job.step,
                "total_steps": job.total_steps,
                "created_at": int(job.created_at),
                "created": int(job.created_at),
                "started_at": job.started_at,
                "finished_at": job.finished_at,
                "elapsed_seconds": round((job.finished_at or time.time()) - job.created_at, 2),
                "request": job.request.summary(),
                "outputs": [dict(item) for item in job.outputs],
                "error": dict(job.error) if job.error else None,
                "result": None,
            }
            result = job.result
        if status == "succeeded" and result is not None:
            payload: list[dict[str, Any]] = []
            for index, image in enumerate(result.images):
                out = job.outputs[index] if index < len(job.outputs) else None
                item: dict[str, Any] = {
                    "width": result.width,
                    "height": result.height,
                    "seed": result.seed + index,
                }
                if out is not None:
                    item["filename"] = out["filename"]
                    item["url"] = (origin.rstrip("/") + out["url"]) if origin else out["url"]
                if include_b64:
                    item["b64_json"] = base64.b64encode(image).decode("ascii")
                payload.append(item)
            data["result"] = {
                "created": int(job.finished_at or time.time()),
                "data": payload,
                "seed": result.seed,
                "width": result.width,
                "height": result.height,
                "info": dict(result.info),
            }
        return data
