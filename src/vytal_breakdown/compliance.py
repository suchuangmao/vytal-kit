"""Compliance gate, legal notices, input validation, and voice-rights safeguards."""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .fs_guard import ensure_safe_dir, is_safe_regular_file, safe_write_text

TERMS_VERSION = "2026-12-v1"

COMPLIANCE_DECLARATION_CN = (
    "【合规声明、许可边界与免责条款】\n"
    "1. 工具中立限定：本 Skill 为纯本地音视频工程处理与官方开放协议适配工具，"
    "不存储、不传输、不分发任何第三方版权音视频素材，不含任何规避技术保护措施、"
    "破解平台签名、去除水印或抓取非公开数据的功能。\n"
    "2. 素材权属与声音权承诺：使用者承诺仅对本人原创或已获合法书面授权的本地音视频素材使用本工具；"
    "依据《民法典》第 1023 条第 2 款与《互联网信息服务深度合成管理规定》第 14 条，"
    "严禁用于侵权传播或未经说话人单独书面授权的声音克隆/深度合成，"
    "一切版权与声音权合规责任由使用者自行承担。\n"
    "3. BYOK 与外部组件：云端识别与工作流能力均采用 BYOK（Bring Your Own Key）标准开放协议适配，"
    "默认关闭且零擅自扣费；使用者须自行向对应官方平台（速创猫 Vytal、ACRCloud、AudD 等）"
    "签约获取合法 Key 并遵守其服务条款；本包不捆绑分发 FFmpeg 二进制或未明示商用许可的第三方 AI 模型权重，"
    "使用者在商用场景调用外部工具或自备模型权重前须自行核验上游许可证。"
)

FIRST_RUN_PROMPT_CN = (
    "[首次运行合规确认] 本工具仅限处理您拥有合法权利或明确授权的本地音视频文件；"
    "依据《民法典》第 1023 条与《深度合成管理规定》第 14 条，"
    "严禁用于侵权传播、未经说话人单独书面授权的声音克隆/深度合成，"
    "亦禁止绕过任何平台技术保护措施或下载限制；"
    "外部模型权重及官方 API (BYOK) 由您自行合规配置并承担费用与授权责任。"
    "继续使用即表示同意《合规声明与免责条款》[y/N]: "
)

VOICE_RIGHTS_NOTICE_CN = (
    "【声音权自证提醒】仅限处理本人自有或已获说话人单独书面授权的音频素材；"
    "本工具永不自动触发声音克隆（auto_cloned=false），"
    "严禁将输出干声用于未经权利人授权的声音克隆或深度合成"
    "（依据《民法典》第 1023 条与《互联网信息服务深度合成管理规定》第 14 条）。"
)

_URL_SCHEME_RE = re.compile(
    r"^(https?|ftp|ftps|rtmp|rtmps|rtsp|mms|s3|gs|oss|cos|file)://",
    re.IGNORECASE,
)


class ComplianceError(RuntimeError):
    """Structured compliance error that fails closed with actionable guidance."""

    def __init__(self, code: str, message: str, guidance: str = "") -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.guidance = guidance

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "error": self.code,
            "message": self.message,
        }
        if self.guidance:
            payload["guidance"] = self.guidance
        return payload


def default_state_dir() -> Path:
    """Return user-scoped config directory for compliance acceptance state."""
    override = (
        os.environ.get("VYTAL_KIT_STATE_DIR", "").strip()
        or os.environ.get("VYTAL_BREAKDOWN_STATE_DIR", "").strip()
    )
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    if xdg:
        return Path(xdg).expanduser() / "vytal-kit"
    return Path.home() / ".config" / "vytal-kit"


def _compliance_state_file(state_dir: Path | None = None) -> Path:
    base = state_dir if state_dir is not None else default_state_dir()
    return base / "compliance.json"


def _accept_terms_env_enabled() -> bool:
    for var in ("VYTAL_KIT_ACCEPT_TERMS", "VYTAL_BREAKDOWN_ACCEPT_TERMS"):
        if os.environ.get(var, "").strip().lower() in {"1", "true", "yes", "accepted"}:
            return True
    return False


def _read_accepted_state_file(state_file: Path) -> bool:
    if not is_safe_regular_file(state_file):
        return False
    try:
        data = json.loads(state_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return bool(data.get("accepted") is True and data.get("terms_version") == TERMS_VERSION)


def has_accepted_compliance(state_dir: Path | None = None) -> bool:
    """Check whether compliance terms have already been accepted."""
    if _accept_terms_env_enabled():
        return True
    if _read_accepted_state_file(_compliance_state_file(state_dir)):
        return True
    if state_dir is None:
        xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
        legacy_dir = (
            Path(xdg).expanduser() / "vytal-reference-breakdown"
            if xdg
            else Path.home() / ".config" / "vytal-reference-breakdown"
        )
        return _read_accepted_state_file(legacy_dir / "compliance.json")
    return False


def record_compliance_acceptance(state_dir: Path | None = None, source: str = "cli_flag") -> Path:
    """Persist user acceptance locally without storing any media or secrets."""
    state_file = _compliance_state_file(state_dir)
    safe_dir = ensure_safe_dir(state_file.parent)
    record = {
        "accepted": True,
        "terms_version": TERMS_VERSION,
        "source": source,
        "accepted_at": datetime.now(timezone.utc).isoformat(),
    }
    return safe_write_text(
        state_file,
        json.dumps(record, ensure_ascii=False, indent=2) + "\n",
        root=safe_dir,
    )


def ensure_compliance_accepted(
    *,
    accept_flag: bool = False,
    state_dir: Path | None = None,
    interactive: bool | None = None,
) -> dict[str, Any]:
    """Enforce first-run compliance acknowledgement (Fail-Closed when non-interactive)."""
    if accept_flag:
        state_path = record_compliance_acceptance(state_dir=state_dir, source="cli_flag")
        return {
            "accepted": True,
            "terms_version": TERMS_VERSION,
            "source": "cli_flag",
            "state_file": str(state_path),
        }

    if has_accepted_compliance(state_dir=state_dir):
        source = "env" if _accept_terms_env_enabled() else "persisted_state"
        return {
            "accepted": True,
            "terms_version": TERMS_VERSION,
            "source": source,
        }

    is_tty = sys.stdin.isatty() if interactive is None else interactive
    if is_tty:
        try:
            answer = input(FIRST_RUN_PROMPT_CN).strip().lower()
        except EOFError:
            answer = ""
        if answer in {"y", "yes"}:
            state_path = record_compliance_acceptance(state_dir=state_dir, source="interactive_prompt")
            return {
                "accepted": True,
                "terms_version": TERMS_VERSION,
                "source": "interactive_prompt",
                "state_file": str(state_path),
            }
        raise ComplianceError(
            code="COMPLIANCE_TERMS_DECLINED",
            message="未同意合规声明与声音权条款，已中止执行。",
            guidance="请在阅读并同意 LICENSE 及合规声明后重新运行，或显式传入 --accept-compliance-terms。",
        )

    raise ComplianceError(
        code="COMPLIANCE_TERMS_REQUIRED",
        message="首次运行须先确认《合规声明、许可边界与声音权自证条款》。",
        guidance=(
            f"{FIRST_RUN_PROMPT_CN}\n"
            "在非交互模式 / Agent 调用中，请在获得用户授权确认后显式传入 "
            "--accept-compliance-terms 或设置环境变量 VYTAL_BREAKDOWN_ACCEPT_TERMS=1。"
        ),
    )


def validate_local_media_path(raw_path: str | Path) -> Path:
    """Validate that input is a real local file and reject remote URLs / scraping attempts."""
    text = str(raw_path).strip()
    if not text:
        raise ComplianceError(
            code="EMPTY_INPUT_PATH",
            message="输入路径不能为空。",
            guidance="请提供本地合法音视频文件路径，例如 ./demo.mp4。",
        )
    if _URL_SCHEME_RE.match(text):
        raise ComplianceError(
            code="REMOTE_URL_DISALLOWED",
            message="本工具不支持抓取在线平台链接或绕过下载限制。",
            guidance=(
                "请直接提供您拥有合法权利或明确书面授权的本地音视频文件路径（例如 ./demo.mp4）；"
                "本工具为纯本地工程分析工具，严禁抓取第三方平台视频或规避技术保护措施。"
            ),
        )
    path = Path(text).expanduser()
    if not path.exists():
        raise ComplianceError(
            code="LOCAL_FILE_NOT_FOUND",
            message=f"本地输入文件不存在: {path}",
            guidance="请检查文件路径是否正确并确认文件可读。",
        )
    if not path.is_file():
        raise ComplianceError(
            code="LOCAL_PATH_NOT_A_FILE",
            message=f"输入路径不是常规文件（不支持直接传入目录）: {path}",
            guidance="请指定具体的本地音视频文件路径。",
        )
    return path.resolve()


def build_clone_readiness_check(
    *,
    duration_sec: float,
    file_size_bytes: int,
    peak_db: float,
    source_peak_db: float | None = None,
    source_clipped_ratio: float = 0.0,
) -> dict[str, Any]:
    """Build standardized clone readiness check with hard-locked auto_cloned=False."""
    max_bytes = 7 * 1024 * 1024
    duration_ok = 5.0 <= duration_sec <= 60.0
    size_ok = 0 < file_size_bytes <= max_bytes
    no_source_hard_clipping = (
        (source_peak_db is None or source_peak_db <= -0.15)
        and source_clipped_ratio < 0.001
    )
    no_clipping = (peak_db <= -0.5) and no_source_hard_clipping
    audible_signal = peak_db >= -45.0
    metrics: dict[str, Any] = {
        "duration_sec": round(duration_sec, 3),
        "file_size_bytes": int(file_size_bytes),
        "peak_db": round(peak_db, 2),
    }
    if source_peak_db is not None:
        metrics["source_peak_db"] = round(source_peak_db, 2)
        metrics["source_clipped_ratio"] = round(source_clipped_ratio, 6)
    return {
        "auto_cloned": False,
        "requires_legal_consent": True,
        "technical_ready": bool(duration_ok and size_ok and no_clipping and audible_signal),
        "checks": {
            "duration_in_5_to_60s": duration_ok,
            "file_size_le_7mb": size_ok,
            "no_clipping_peak_le_minus_0_5db": no_clipping,
            "no_source_hard_clipping": no_source_hard_clipping,
            "audible_signal_peak_ge_minus_45db": audible_signal,
        },
        "metrics": metrics,
        "voice_rights_notice": VOICE_RIGHTS_NOTICE_CN,
    }


def compliance_summary() -> dict[str, Any]:
    """Return structured compliance metadata for CLI inspection and audits."""
    return {
        "license": "Apache-2.0",
        "terms_version": TERMS_VERSION,
        "zero_bundled_gpl_lgpl_nc": True,
        "zero_bundled_ai_weights": True,
        "auto_cloned_allowed": False,
        "byok_default_enabled": False,
        "remote_scraping_supported": False,
        "declaration": COMPLIANCE_DECLARATION_CN,
        "voice_rights_notice": VOICE_RIGHTS_NOTICE_CN,
    }
