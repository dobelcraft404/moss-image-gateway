"""Configuration: defaults <- JSON file <- environment <- CLI flags.

Nothing here is machine-specific.  Point ``model_dir`` at any local
MOSS-Image-Base / MOSS-Image-SFT bundle (or any directory accepted by the
selected backend) through ``config.local.json``, environment variables or CLI.
"""

from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any, get_type_hints

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: Built-in speed/quality profiles.  ``max_side`` and ``max_pixels`` cap the
#: *compute* canvas; a client's requested ``size`` only selects the aspect
#: ratio unless it fits inside the cap or explicit width/height are supplied.
DEFAULT_PROFILES: dict[str, dict[str, Any]] = {
    "fast": {
        "label": "快速 · 512px / 8 步",
        "max_side": 512,
        "max_pixels": 512 * 512,
        "steps": 8,
    },
    "balanced": {
        "label": "均衡 · 768px / 16 步",
        "max_side": 768,
        "max_pixels": 768 * 768,
        "steps": 16,
    },
    "quality": {
        "label": "精细 · 1024px / 28 步",
        "max_side": 1024,
        "max_pixels": 1024 * 1024,
        "steps": 28,
    },
    "native": {
        "label": "原生 · 1024px / 50 步",
        "max_side": 1024,
        "max_pixels": 1024 * 1024,
        "steps": 50,
    },
}

#: Maps config keys / environment suffixes to the dataclass field.
_ENV_PREFIX = "MOSS_GATEWAY_"

_ENV_MAP: dict[str, str] = {
    "BACKEND": "backend",
    "MODEL_DIR": "model_dir",
    "REPO_DIR": "repo_dir",
    "MODEL_NAME": "model_name",
    "HOST": "host",
    "PORT": "port",
    "API_KEY": "api_key",
    "PRELOAD": "preload",
    "DEVICE": "device",
    "OFFLOAD": "offload",
    "DEFAULT_PROFILE": "default_profile",
    "OUTPUT_DIR": "output_dir",
    "MAX_QUEUE": "max_queue",
    "TASK_TTL_SECONDS": "task_ttl_seconds",
    "MOCK_DELAY": "mock_delay",
    "ALLOW_EXACT_SIZES": "allow_exact_sizes",
    "SYNC_TIMEOUT_SECONDS": "sync_timeout_seconds",
}


def _coerce(field_type: Any, value: Any) -> Any:
    """Tiny coercion for values arriving from environment variables."""
    if not isinstance(field_type, type):
        return value
    if field_type is bool:
        if isinstance(value, bool):
            return value
        return str(value).strip().lower() in {"1", "true", "yes", "on"}
    if field_type is int and isinstance(value, str):
        return int(value)
    if field_type is float and isinstance(value, (str, int)):
        return float(value)
    return value


@dataclass
class GatewayConfig:
    backend: str = "moss"
    model_dir: str = ""
    repo_dir: str = ""
    model_name: str = "moss-image"
    host: str = "127.0.0.1"
    port: int = 8765
    api_key: str = ""  # optional; when empty the gateway accepts any/no key
    preload: bool = True
    device: str = "auto"  # auto | cuda | cuda:0 | cpu
    offload: str = "auto"  # auto | hybrid | model | sequential | none
    default_profile: str = "fast"
    allow_exact_sizes: bool = True
    output_dir: str = "outputs"
    max_queue: int = 16
    task_ttl_seconds: int = 3600
    mock_delay: float = 0.0
    #: Upper bound for one synchronous OpenAI-style request.  DSH's image
    #: client aborts a single request at 240 s, so stay just below it; when the
    #: limit is hit the job keeps running and its id is returned for polling.
    sync_timeout_seconds: float = 232.0
    profiles: dict[str, dict[str, Any]] = field(
        default_factory=lambda: copy.deepcopy(DEFAULT_PROFILES)
    )

    # ------------------------------------------------------------------ helpers
    def resolved_model_dir(self) -> Path | None:
        if not self.model_dir:
            return None
        path = Path(os.path.expandvars(os.path.expanduser(self.model_dir)))
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    def resolved_output_dir(self) -> Path | None:
        if not self.output_dir:
            return None
        path = Path(os.path.expandvars(os.path.expanduser(self.output_dir)))
        return path if path.is_absolute() else (PROJECT_ROOT / path).resolve()

    def profile(self, name: str | None) -> tuple[str, dict[str, Any]]:
        key = (name or self.default_profile or "fast").strip().lower()
        if key not in self.profiles:
            available = ", ".join(sorted(self.profiles))
            raise ValueError(f"未知 profile：{name!r}；可用：{available}")
        return key, self.profiles[key]

    def public_dict(self) -> dict[str, Any]:
        data = {f.name: getattr(self, f.name) for f in fields(self)}
        data["api_key"] = "***" if self.api_key else ""
        data["model_dir"] = str(self.resolved_model_dir()) if self.model_dir else ""
        return data


def _load_json_file(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:  # pragma: no cover - error path
        raise ValueError(f"无法读取配置文件 {path}：{exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"配置文件 {path} 顶层必须是 JSON 对象")
    return data


def load_config(
    config_path: str | os.PathLike[str] | None = None,
    cli_overrides: dict[str, Any] | None = None,
    *,
    environ: dict[str, str] | None = None,
    root: Path | None = None,
) -> GatewayConfig:
    """Build a config with precedence CLI > env > file > defaults."""
    root = root or PROJECT_ROOT
    env = dict(os.environ if environ is None else environ)
    valid_names = {f.name for f in fields(GatewayConfig)}

    # 1. Locate a JSON config file.  ``--config`` wins; otherwise accept
    #    config.local.json (gitignored, machine-specific) then config.json.
    explicit = config_path or env.get(_ENV_PREFIX + "CONFIG")
    candidates: list[Path]
    if explicit:
        candidates = [Path(explicit)]
    else:
        candidates = [root / "config.local.json", root / "config.json"]
    data: dict[str, Any] = {}
    used_file: Path | None = None
    for candidate in candidates:
        path = candidate if candidate.is_absolute() else (Path.cwd() / candidate)
        if path.is_file():
            used_file = path.resolve()
            data.update(_load_json_file(used_file))
            break
        if explicit:
            raise FileNotFoundError(f"配置文件不存在：{path}")

    # 2. Environment variables.
    for suffix, name in _ENV_MAP.items():
        key = _ENV_PREFIX + suffix
        if key in env and str(env[key]).strip() != "":
            data[name] = env[key]

    # 3. Explicit CLI overrides (None means "not supplied").
    for key, value in (cli_overrides or {}).items():
        if value is not None:
            data[key] = value

    unknown = sorted(set(data) - valid_names - {"profiles"})
    if unknown:
        raise ValueError(f"未知配置项：{', '.join(unknown)}")

    if "profiles" in data:
        merged = copy.deepcopy(DEFAULT_PROFILES)
        if not isinstance(data["profiles"], dict):
            raise ValueError("profiles 必须是对象")
        merged.update(copy.deepcopy(data["profiles"]))
        cfg_profiles = merged
    else:
        cfg_profiles = copy.deepcopy(DEFAULT_PROFILES)

    init: dict[str, Any] = {}
    type_map = get_type_hints(GatewayConfig)
    for key, value in data.items():
        if key == "profiles":
            continue
        if isinstance(value, str):
            value = os.path.expandvars(value)
        init[key] = _coerce(type_map[key], value)
    init["profiles"] = cfg_profiles
    cfg = GatewayConfig(**init)

    # Resolve relative model/repo paths against the project root for
    # portability (a config.local.json lives beside the code).
    if cfg.model_dir:
        cfg.model_dir = str(cfg.resolved_model_dir())
    if cfg.repo_dir:
        repo = Path(os.path.expanduser(cfg.repo_dir))
        cfg.repo_dir = str(repo if repo.is_absolute() else (root / repo).resolve())
    if cfg.output_dir:
        cfg.output_dir = str(cfg.resolved_output_dir())
    # Validate early so a typo fails at startup, not on first request.
    cfg.profile(cfg.default_profile)
    if int(cfg.port) <= 0 or int(cfg.port) > 65535:
        raise ValueError(f"端口无效：{cfg.port}")
    cfg.port = int(cfg.port)
    cfg.max_queue = max(1, int(cfg.max_queue))
    cfg.used_file = str(used_file) if used_file else ""  # type: ignore[attr-defined]
    return cfg
