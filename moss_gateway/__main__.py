"""CLI entry point: ``python -m moss_gateway`` or ``moss-image-gateway``."""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import time
import urllib.request
import webbrowser

from . import __version__
from .config import load_config


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="moss-image-gateway",
        description="本地 MOSS-Image 的 OpenAI 兼容文生图 / 图生图网关 + Web UI",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--config", help="JSON 配置文件路径（默认依次查找 config.local.json / config.json）")
    parser.add_argument("--backend", help="推理后端：moss（本地模型）或 mock（无 GPU 演示/测试）")
    parser.add_argument("--mock", action="store_true", help="等价于 --backend mock，用合成图快速预览界面")
    parser.add_argument("--model-dir", help="MOSS diffusers 模型目录（覆盖配置/环境变量）")
    parser.add_argument("--model-name", help="对外暴露的模型名（DSH 渠道里填这个）")
    parser.add_argument("--host", help="监听地址，默认 127.0.0.1（只允许本机访问）")
    parser.add_argument("--port", type=int, help="监听端口，默认 8765")
    parser.add_argument("--device", help="推理设备：auto / cuda / cuda:0 / cpu")
    parser.add_argument("--offload", help="显存卸载策略：auto / hybrid / model / sequential / none")
    parser.add_argument("--profile", dest="default_profile", help="默认速度/质量档位：fast / balanced / quality / native")
    parser.add_argument("--output-dir", help="生成结果保存目录（覆盖配置）")
    parser.add_argument("--preload", action=argparse.BooleanOptionalAction, default=None, help="启动时是否预加载模型（默认开启）")
    parser.add_argument("--open-ui", action="store_true", help="启动后在默认浏览器打开 Web UI")
    parser.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return parser


def _open_when_ready(url_health: str, url_ui: str) -> None:
    deadline = time.time() + 120
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url_health, timeout=2) as response:
                if response.status == 200:
                    webbrowser.open(url_ui)
                    return
        except Exception:
            time.sleep(0.8)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
        except Exception:
            pass
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level), format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    overrides = {
        "backend": "mock" if args.mock else args.backend,
        "model_dir": args.model_dir,
        "model_name": args.model_name,
        "host": args.host,
        "port": args.port,
        "device": args.device,
        "offload": args.offload,
        "default_profile": args.default_profile,
        "output_dir": args.output_dir,
        "preload": args.preload,
    }
    try:
        cfg = load_config(args.config, {k: v for k, v in overrides.items() if v is not None})
    except Exception as exc:
        print(f"配置错误：{exc}", file=sys.stderr)
        return 2

    # Import after config so --help/--version stay instant.
    import uvicorn

    from .server import create_app

    try:
        app = create_app(cfg)
    except Exception as exc:
        print(f"启动失败：{type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    display_host = "127.0.0.1" if cfg.host in {"0.0.0.0", "::"} else cfg.host
    base = f"http://{display_host}:{cfg.port}"
    print("=" * 64)
    print(f"  MOSS Image Gateway {__version__}  ·  backend={cfg.backend}  ·  model={cfg.model_name}")
    print(f"  Web UI : {base}/ui")
    print(f"  API    : {base}/v1  (OpenAI-compatible: /images/generations, /images/edits)")
    print(f"  健康检查: {base}/health   接口文档: {base}/docs")
    print(f"  模型目录: {cfg.model_dir or '(未配置，仅 mock 可用)'}")
    if cfg.used_file:
        print(f"  配置文件: {cfg.used_file}")
    print("=" * 64, flush=True)
    if args.open_ui:
        threading.Thread(target=_open_when_ready, args=(base + "/health", base + "/ui"), daemon=True).start()
    uvicorn.run(app, host=cfg.host, port=cfg.port, log_level=args.log_level.lower(), access_log=False)
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
