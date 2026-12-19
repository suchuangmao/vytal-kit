"""Runtime configuration, safe BYOK environment inspection, and cost guardrails."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

BYOK_ENV_KEYS: tuple[str, ...] = (
    "ACRCLOUD_HOST",
    "ACRCLOUD_ACCESS_KEY",
    "ACRCLOUD_ACCESS_SECRET",
    "AUDD_API_KEY",
    "VYTAL_API_KEY",
)

ALLOWED_DOTENV_KEYS: frozenset[str] = frozenset(BYOK_ENV_KEYS)


@dataclass(frozen=True)
class CostGuardrails:
    """Hard spending and request limits for opt-in official BYOK adapters."""

    max_clip_sec_per_request: float = 20.0
    max_clip_bytes_per_request: int = 8 * 1024 * 1024
    max_requests_per_run: int = 6
    default_speed_factors: tuple[float, ...] = (1.0, 0.95, 0.90)
    http_timeout_sec: float = 15.0


@dataclass(frozen=True)
class BreakdownConfig:
    """Top-level configuration for the local breakdown pipeline."""

    vocal_target_sec: float = 15.0
    vocal_min_sec: float | None = None
    vocal_max_sec: float | None = None
    vocal_candidates: int = 3
    vocal_target_lufs: float = -16.0
    vocal_true_peak_dbtp: float = -1.5
    fade_in_ms: float = 15.0
    fade_out_ms: float = 25.0
    bgm_target_lufs: float = -14.0
    bgm_window_sec: float = 14.0
    bgm_window_count: int = 3
    keyframes: int = 0
    separator_engine: str = "auto"
    external_separator_cmd: str | None = None
    model_path: str | None = None
    skip_separate: bool = False
    skip_visual: bool = False
    enable_byok_recognize: bool = False
    byok_engines: tuple[str, ...] = ("acrcloud", "audd")
    speed_factors: tuple[float, ...] = (1.0, 0.95, 0.90)
    local_bgm_dir: str | None = None
    reuse: bool = False
    ephemeral: bool = False
    guardrails: CostGuardrails = field(default_factory=CostGuardrails)


MAX_DOTENV_BYTES = 256 * 1024
MAX_DOTENV_VALUE_BYTES = 2048


def _parse_dotenv_value(raw_val: str) -> str | None:
    """Parse .env value with paired-quote stripping, inline-comment removal, and safety limits."""
    text = raw_val.strip()
    if not text:
        return None
    if text[0] in {'"', "'"}:
        quote = text[0]
        end_idx = -1
        i = 1
        while i < len(text):
            if text[i] == "\\" and quote == '"' and i + 1 < len(text):
                i += 2
                continue
            if text[i] == quote:
                end_idx = i
                break
            i += 1
        if end_idx == -1:
            return None
        trailing = text[end_idx + 1 :].strip()
        if trailing and not trailing.startswith("#"):
            return None
        value = text[1:end_idx]
    else:
        for sep in (" #", "\t#"):
            if sep in text:
                text = text.split(sep, 1)[0].strip()
        value = text.strip()

    if not value:
        return None
    if any(ch in value for ch in ("\x00", "\r", "\n")):
        return None
    if len(value.encode("utf-8")) > MAX_DOTENV_VALUE_BYTES:
        return None
    return value


def load_dotenv_file(dotenv_path: Path | None = None) -> dict[str, str]:
    """Load strictly allowlisted BYOK KEY=VALUE pairs from local .env without overriding os.environ.

    Security invariant: never allows .env to inject compliance flags, state paths,
    PATH, PYTHONPATH, or any non-BYOK environment variable; rejects symlinks,
    NUL bytes, non-UTF-8 files, and oversized values (E2BIG DoS defense).
    """
    loaded: dict[str, str] = {}
    path = dotenv_path if dotenv_path is not None else Path.cwd() / ".env"
    if path.is_symlink() or not path.is_file():
        return loaded
    try:
        if path.stat().st_size > MAX_DOTENV_BYTES:
            return loaded
        raw_bytes = path.read_bytes()
        if b"\x00" in raw_bytes:
            return loaded
        lines = raw_bytes.decode("utf-8-sig").splitlines()
    except (OSError, UnicodeDecodeError):
        return loaded

    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw_val = line.split("=", 1)
        key = key.strip()
        if re.match(r"^export\s+", key):
            key = re.sub(r"^export\s+", "", key, count=1).strip()
        if not key or key not in ALLOWED_DOTENV_KEYS:
            continue
        value = _parse_dotenv_value(raw_val)
        if not value:
            continue
        if key not in os.environ:
            os.environ[key] = value
            loaded[key] = "SET"
    return loaded


def inspect_byok_env_status(env: dict[str, str] | None = None) -> dict[str, Any]:
    """Return strictly redacted SET/missing status for BYOK variables (never prints secret values)."""
    source = os.environ if env is None else env
    key_status = {
        key: ("SET" if bool(source.get(key, "").strip()) else "missing")
        for key in BYOK_ENV_KEYS
    }
    acrcloud_ready = all(
        key_status[k] == "SET"
        for k in ("ACRCLOUD_HOST", "ACRCLOUD_ACCESS_KEY", "ACRCLOUD_ACCESS_SECRET")
    )
    audd_ready = key_status["AUDD_API_KEY"] == "SET"
    vytal_ready = key_status["VYTAL_API_KEY"] == "SET"
    return {
        "variables": key_status,
        "providers_configured": {
            "acrcloud": acrcloud_ready,
            "audd": audd_ready,
            "vytal_api": vytal_ready,
        },
        "byok_opt_in_required": True,
        "secrets_redacted": True,
    }
