"""Commercially permissible vocal/BGM separation and speech enhancement adapters.

Zero non-commercial packages, zero copyleft bindings, and zero bundled weights.
Always ships with a zero-model L0/L1 ffmpeg DSP fallback channel and opt-in
adapters for commercially permissible open-source engines (ClearerVoice-Studio
Apache-2.0, DeepFilterNet MIT/Apache-2.0, Spleeter MIT) plus a tool-neutral
external CLI hook.
"""

from __future__ import annotations

import importlib.util
import os
import re
import shlex
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .compliance import validate_local_media_path
from .fs_guard import (
    assert_no_unsafe_symlink_chain,
    ensure_safe_dir,
    is_safe_regular_file,
)
from .media import (
    MediaToolError,
    assert_safe_output_path,
    extract_audio_wav,
    measure_peak_and_rms_db,
    probe_media,
    run_ffmpeg,
    safe_media_arg,
)

_DISALLOWED_SHELL_AND_EXEC_WRAPPERS = frozenset(
    {
        "sh",
        "bash",
        "zsh",
        "dash",
        "fish",
        "ksh",
        "csh",
        "tcsh",
        "cmd",
        "powershell",
        "pwsh",
        "env",
        "time",
        "caffeinate",
        "arch",
        "find",
        "nice",
        "nohup",
        "timeout",
        "stdbuf",
        "sudo",
        "su",
        "doas",
        "xargs",
        "osascript",
        "open",
        "script",
        "expect",
        "watch",
        "ssh",
        "docker",
        "podman",
        "awk",
        "gawk",
        "nawk",
        "mawk",
        "sed",
        "exec",
        "eval",
        "touch",
        "cp",
        "mv",
        "rm",
        "dd",
        "curl",
        "wget",
        "nc",
    }
)

_INTERPRETER_EXACT = frozenset(
    {
        "node",
        "deno",
        "bun",
        "perl",
        "ruby",
        "php",
        "lua",
        "rscript",
        "tclsh",
        "wish",
    }
)

_ALLOWED_EXTERNAL_EXE_EXACT = frozenset(
    {
        "deepfilter",
        "spleeter",
        "clearvoice",
        "open-unmix",
        "umx",
        "uvr-cli",
        "vytal-separator",
    }
)

_ALLOWED_EXTERNAL_EXE_PREFIXES = (
    "vytal-sep",
    "vytal_sep",
    "stem-sep",
    "vocal-sep",
)

_SHELL_METACHAR_SET = frozenset({";", "|", "&", "$", "`", ">", "<", "\n", "\r", "\x00"})
_INLINE_EXEC_FLAGS = frozenset(
    {
        "-c",
        "/c",
        "-command",
        "-e",
        "--eval",
        "-r",
        "--exec",
        "--command",
        "-exec",
        "-execdir",
        "-ok",
        "-okdir",
        "-m",
    }
)
_COMBINED_INLINE_SHORT_FLAG_RE = re.compile(r"^-[A-Za-z]*[cCeE][A-Za-z]*$")
_INTERPRETER_COMBINED_FLAG_RE = re.compile(r"^-[A-Za-z]*[cCeEmMpPrRnN][A-Za-z]*$")


def _normalize_exe_name(name: str) -> str:
    low = name.strip().lower()
    if low.endswith(".exe"):
        low = low[:-4]
    return low


def _is_script_interpreter(exe_name: str) -> bool:
    low = _normalize_exe_name(exe_name)
    if low in _INTERPRETER_EXACT:
        return True
    if low.startswith(("python", "pypy")):
        return True
    return False


def _is_allowed_external_exe(exe_name: str) -> bool:
    low = _normalize_exe_name(exe_name)
    if not low or low in _DISALLOWED_SHELL_AND_EXEC_WRAPPERS or _is_script_interpreter(low):
        return False
    if low in _ALLOWED_EXTERNAL_EXE_EXACT:
        return True
    return any(low.startswith(prefix) for prefix in _ALLOWED_EXTERNAL_EXE_PREFIXES)


@dataclass
class SeparationResult:
    """Structured outcome of stem separation and optional neural denoising."""

    vocals_path: str
    bgm_path: str
    engine: str
    quality_tier: str
    is_ai_separation: bool
    enhancer_applied: str | None = None
    reused: bool = False
    license_note: str = ""
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_available_engines() -> dict[str, dict[str, Any]]:
    """Inspect which commercially permissible separation/enhancement engines are installed."""
    has_clearvoice = importlib.util.find_spec("clearvoice") is not None
    has_deepfilter = shutil.which("deepFilter") is not None
    has_spleeter = shutil.which("spleeter") is not None
    has_ffmpeg = shutil.which("ffmpeg") is not None
    return {
        "ffmpeg_dsp": {
            "available": has_ffmpeg,
            "license": "System CLI subprocess only (zero bundled binary)",
            "quality_tier": "fallback_dsp",
            "role": "L0/L1 zero-model Mid/Side + band-shaping separation",
            "install_hint": "Install system ffmpeg via OS package manager.",
        },
        "clearervoice": {
            "available": has_clearvoice,
            "license": "Apache-2.0 code & MossFormer2_SE_48K weights (upstream PyPI package has LGPL-2.1 transitive audio deps; install in isolated env)",
            "quality_tier": "ai_commercial_permissive",
            "role": "Speech enhancement / vocal dereverberation",
            "install_hint": "Install `clearvoice` in an isolated user-managed environment after verifying upstream LGPL-2.1 transitive compliance.",
        },
        "deepfilternet": {
            "available": has_deepfilter,
            "license": "MIT / Apache-2.0 dual-licensed (code & weights)",
            "quality_tier": "ai_commercial_permissive",
            "role": "Lightweight CPU speech noise suppression",
            "install_hint": "Prefer installing the standalone Rust `deepFilter` CLI binary from upstream MIT/Apache-2.0 release.",
        },
        "spleeter": {
            "available": has_spleeter,
            "license": "MIT source code (verify upstream pretrained weight terms for commercial redistribution; Python 3.8-3.11)",
            "quality_tier": "ai_commercial_permissive",
            "role": "Optional 2-stem vocal/accompaniment separation",
            "install_hint": "Install `spleeter` CLI in an isolated environment if 2-stem ML separation is needed.",
        },
        "external_cli": {
            "available": True,
            "license": "User-verified (BYOM / external CLI plugin hook)",
            "quality_tier": "external_plugin",
            "role": "Run any user-authorized local separator via --external-separator-cmd",
            "install_hint": "Pass --external-separator-cmd 'vytal-separator --in {input} --vocals {vocals_out} --bgm {bgm_out}'",
        },
    }


def _extract_band_fallback_bgm(source_wav: Path, bgm_out: Path) -> None:
    """Band-attenuated BGM extraction for mono or dual-mono (L≈R) sources."""
    safe_bgm = assert_safe_output_path(bgm_out)
    run_ffmpeg(
        [
            "-y",
            "-i",
            safe_media_arg(source_wav),
            "-af",
            "equalizer=f=1200:width_type=o:width=2.0:g=-12,highpass=f=30",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "44100",
            "-ac",
            "2",
            str(safe_bgm),
        ]
    )


def _separate_ffmpeg_dsp(source_wav: Path, vocals_out: Path, bgm_out: Path) -> list[str]:
    """Zero-model L0/L1 Mid/Side + speech band separation via system ffmpeg."""
    safe_in = safe_media_arg(source_wav)
    ensure_safe_dir(vocals_out.parent)
    ensure_safe_dir(bgm_out.parent)
    safe_vocals = assert_safe_output_path(vocals_out)
    safe_bgm = assert_safe_output_path(bgm_out)
    info = probe_media(source_wav)
    channels = info.channels or 2
    notes: list[str] = []

    if channels >= 2:
        # Mid = 0.5*(L+R) biased toward center voice; Side = 0.5*(L-R) captures stereo BGM without >0 dBFS gain clip.
        run_ffmpeg(
            [
                "-y",
                "-i",
                safe_in,
                "-af",
                "pan=mono|c0=0.5*c0+0.5*c1,highpass=f=85,lowpass=f=12000",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "1",
                str(safe_vocals),
            ]
        )
        # Keep both channels in-phase for the extracted side signal so downstream
        # mono downmixing (loudnorm/chroma/recognition) never phase-cancels to silence,
        # and use 0.5 gain so full-scale anti-phase signals never hard-clip.
        run_ffmpeg(
            [
                "-y",
                "-i",
                safe_in,
                "-af",
                "pan=stereo|c0=0.5*c0-0.5*c1|c1=0.5*c0-0.5*c1,highpass=f=30",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "2",
                str(safe_bgm),
            ]
        )
        _, src_peak_db, _ = measure_peak_and_rms_db(source_wav)
        _, side_peak_db, _ = measure_peak_and_rms_db(safe_bgm)
        if src_peak_db > -50.0 and side_peak_db < -55.0:
            _extract_band_fallback_bgm(source_wav, safe_bgm)
            notes.append(
                "检测到输入立体声左右声道高度同相（L≈R / 伪双声道），Mid/Side 侧置信号接近静音，"
                "已自动切换为语音频段抑制兜底提取 BGM 轨（非 AI 分离）。"
            )
        else:
            notes.append(
                "当前运行于 L0/L1 纯 FFmpeg Mid/Side + 频段粗分降级通道（非 AI 分离）；"
                "若需更高口播纯净度，可在独立环境按需自装 DeepFilterNet（MIT/Apache-2.0 Rust CLI）或 ClearerVoice-Studio。"
            )
    else:
        run_ffmpeg(
            [
                "-y",
                "-i",
                safe_in,
                "-af",
                "highpass=f=90,lowpass=f=9000",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "1",
                str(safe_vocals),
            ]
        )
        _extract_band_fallback_bgm(source_wav, safe_bgm)
        notes.append("单声道源已采用 L0/L1 语音频段粗分降级通道（非 AI 分离）。")
    return notes


def _enhance_with_clearervoice(input_wav: Path, output_wav: Path) -> bool:
    """Invoke user-installed ClearerVoice-Studio (Apache-2.0, MossFormer2_SE_48K)."""
    if importlib.util.find_spec("clearvoice") is None:
        return False
    from clearvoice import ClearVoice  # type: ignore[import-not-found]

    cv = ClearVoice(task="speech_enhancement", model_names=["MossFormer2_SE_48K"])
    with tempfile.TemporaryDirectory(prefix="vytal_cv_") as tmpdir:
        tmp_in = Path(tmpdir) / "in_48k.wav"
        tmp_out = Path(tmpdir) / "out_48k.wav"
        extract_audio_wav(input_wav, tmp_in, sample_rate=48000, channels=1)
        enhanced = cv(input_path=str(tmp_in), online_write=False)
        cv.write(enhanced, output_path=str(tmp_out))
        extract_audio_wav(tmp_out, output_wav, sample_rate=44100, channels=1)
    return output_wav.is_file()


def _enhance_with_deepfilternet(input_wav: Path, output_wav: Path) -> bool:
    """Invoke user-installed DeepFilterNet CLI (MIT / Apache-2.0)."""
    exe = shutil.which("deepFilter")
    if not exe:
        return False
    with tempfile.TemporaryDirectory(prefix="vytal_df_") as tmpdir:
        tmp_in = Path(tmpdir) / "vocals_48k.wav"
        out_dir = Path(tmpdir) / "enhanced"
        out_dir.mkdir(parents=True, exist_ok=True)
        extract_audio_wav(input_wav, tmp_in, sample_rate=48000, channels=1)
        proc = subprocess.run(
            [exe, str(tmp_in), "-o", str(out_dir)],
            capture_output=True,
            text=True,
            check=False,
            timeout=300,
        )
        if proc.returncode != 0:
            raise MediaToolError(f"DeepFilterNet 执行失败: {(proc.stderr or '').strip()}")
        produced = sorted(out_dir.glob("*.wav"))
        if not produced:
            raise MediaToolError("DeepFilterNet 未生成输出 WAV 文件。")
        extract_audio_wav(produced[0], output_wav, sample_rate=44100, channels=1)
    return True


def _separate_with_spleeter(source_wav: Path, vocals_out: Path, bgm_out: Path) -> None:
    """Invoke user-installed Spleeter CLI (MIT, 2stems)."""
    exe = shutil.which("spleeter")
    if not exe:
        raise MediaToolError("未检测到已安装的 spleeter CLI。")
    with tempfile.TemporaryDirectory(prefix="vytal_spleeter_") as tmpdir:
        safe_src = safe_media_arg(source_wav)
        proc = subprocess.run(
            [exe, "separate", "-p", "spleeter:2stems", "-o", tmpdir, safe_src],
            capture_output=True,
            text=True,
            check=False,
            timeout=600,
        )
        if proc.returncode != 0:
            raise MediaToolError(f"Spleeter 分离失败: {(proc.stderr or '').strip()}")
        stem_dir = Path(tmpdir) / Path(safe_src).stem
        v_src = stem_dir / "vocals.wav"
        b_src = stem_dir / "accompaniment.wav"
        if not v_src.is_file() or not b_src.is_file():
            raise MediaToolError("Spleeter 输出缺少 vocals.wav 或 accompaniment.wav。")
        extract_audio_wav(v_src, vocals_out, sample_rate=44100, channels=1)
        extract_audio_wav(b_src, bgm_out, sample_rate=44100, channels=2)


def _validate_external_separator_command(cmd_template: str) -> tuple[str, list[str]]:
    """Parse and strictly validate --external-separator-cmd with allowlist + anti-symlink + anti-RCE guards."""
    if not cmd_template or not cmd_template.strip():
        raise MediaToolError("--external-separator-cmd 不能为空。")
    if any(ch in cmd_template for ch in ("\x00", "\r", "\n")):
        raise MediaToolError("出于安全防注入考虑，--external-separator-cmd 禁止包含换行或空字节控制符。")

    try:
        tokens = shlex.split(cmd_template)
    except ValueError as exc:
        raise MediaToolError(f"--external-separator-cmd 参数语法非法: {exc}") from exc
    if not tokens:
        raise MediaToolError("--external-separator-cmd 不能为空。")

    for tok in tokens:
        if any(ch in _SHELL_METACHAR_SET for ch in tok):
            raise MediaToolError(
                f"出于安全防注入考虑，--external-separator-cmd 禁止包含 Shell 元字符/重定向/控制符 ({tok!r})。"
            )

    exe_raw = tokens[0]
    raw_name = _normalize_exe_name(Path(exe_raw).name)

    # Check arguments for inline-execution / wrapper-exec flags before path resolution as defense in depth.
    for tok in tokens[1:]:
        low_tok = tok.lower()
        if (
            low_tok in _INLINE_EXEC_FLAGS
            or low_tok.startswith(("--eval=", "--exec=", "--command="))
            or _COMBINED_INLINE_SHORT_FLAG_RE.fullmatch(tok) is not None
            or (_is_script_interpreter(raw_name) and _INTERPRETER_COMBINED_FLAG_RE.fullmatch(tok) is not None)
        ):
            raise MediaToolError(
                f"出于安全防注入考虑，禁止在 --external-separator-cmd 中使用内联/命令执行参数 ({tok})。"
            )

    if raw_name in _DISALLOWED_SHELL_AND_EXEC_WRAPPERS or _is_script_interpreter(raw_name):
        raise MediaToolError(
            f"出于安全防注入考虑，禁止在 --external-separator-cmd 中使用 Shell、脚本解释器或系统包装器 ({raw_name})，"
            "仅允许受信任的音频分离可执行白名单程序。"
        )
    if not _is_allowed_external_exe(raw_name):
        allowed_desc = ", ".join(sorted(_ALLOWED_EXTERNAL_EXE_EXACT)) + ", " + ", ".join(
            f"{p}*" for p in _ALLOWED_EXTERNAL_EXE_PREFIXES
        )
        raise MediaToolError(
            f"出于安全防注入考虑，外部插件可执行文件名 '{Path(exe_raw).name}' 不在允许白名单内。"
            f"仅允许音频分离可执行程序: {allowed_desc}。"
        )

    # Resolve executable path and unconditionally reject symlinks & symlink ancestors.
    if "/" in exe_raw or "\\" in exe_raw:
        exe_path = Path(exe_raw).expanduser()
        if not exe_path.is_absolute():
            raise MediaToolError(
                f"出于安全限制，--external-separator-cmd 指定路径时必须使用绝对路径或 PATH 命令名: {exe_raw}"
            )
    else:
        found_exe = shutil.which(exe_raw)
        if not found_exe:
            raise MediaToolError(f"未在 PATH 中找到外部插件可执行文件: {exe_raw}")
        exe_path = Path(found_exe)

    if exe_path.is_symlink():
        raise MediaToolError(
            f"出于安全防注入考虑，拒绝通过符号链接调用外部插件可执行文件: {exe_path}"
        )
    assert_no_unsafe_symlink_chain(exe_path, context="外部插件可执行路径")

    resolved_path = exe_path.resolve()
    resolved_name = _normalize_exe_name(resolved_path.name)
    if not _is_allowed_external_exe(resolved_name):
        raise MediaToolError(
            f"出于安全防注入考虑，外部插件真实目标 '{resolved_path.name}' 不在允许白名单内，已拦截。"
        )
    if not resolved_path.is_file() or not os.access(str(resolved_path), os.X_OK):
        raise MediaToolError(f"外部插件可执行文件不存在或无执行权限: {resolved_path}")

    return str(resolved_path), tokens[1:]


def _separate_with_external_cli(
    cmd_template: str,
    source_wav: Path,
    vocals_out: Path,
    bgm_out: Path,
    model_path: str | None = None,
) -> None:
    """Invoke a user-supplied external separator command safely without shell=True."""
    validated_model = ""
    if model_path is not None and str(model_path).strip():
        validated_model = str(validate_local_media_path(model_path))

    resolved_exe, arg_tokens = _validate_external_separator_command(cmd_template)

    ensure_safe_dir(vocals_out.parent)
    ensure_safe_dir(bgm_out.parent)
    safe_vocals = assert_safe_output_path(vocals_out)
    safe_bgm = assert_safe_output_path(bgm_out)
    mapping = {
        "{input}": safe_media_arg(source_wav),
        "{vocals_out}": str(safe_vocals),
        "{bgm_out}": str(safe_bgm),
        "{model_path}": validated_model,
    }
    argv: list[str] = [resolved_exe]
    for token in arg_tokens:
        replaced = token
        for placeholder, value in mapping.items():
            replaced = replaced.replace(placeholder, value)
        argv.append(replaced)

    proc = subprocess.run(argv, capture_output=True, text=True, check=False, timeout=600)
    if proc.returncode != 0:
        raise MediaToolError(
            f"外部插件分离失败 (exit={proc.returncode}): {(proc.stderr or proc.stdout or '').strip()}"
        )
    if not is_safe_regular_file(safe_vocals) or not is_safe_regular_file(safe_bgm):
        raise MediaToolError("外部插件未在目标路径产出合法 vocals_out 与 bgm_out 文件。")


def separate_stems(
    source_wav: Path,
    stems_dir: Path,
    *,
    engine: str = "auto",
    external_cmd: str | None = None,
    model_path: str | None = None,
    reuse: bool = False,
) -> SeparationResult:
    """Separate source WAV into vocals.wav and bgm.wav using commercially safe channels."""
    safe_stems_dir = ensure_safe_dir(stems_dir)
    vocals_out = assert_safe_output_path(safe_stems_dir / "vocals.wav", root=safe_stems_dir)
    bgm_out = assert_safe_output_path(safe_stems_dir / "bgm.wav", root=safe_stems_dir)

    if reuse and is_safe_regular_file(vocals_out) and is_safe_regular_file(bgm_out):
        return SeparationResult(
            vocals_path=str(vocals_out),
            bgm_path=str(bgm_out),
            engine="reused_existing_stems",
            quality_tier="reused",
            is_ai_separation=False,
            reused=True,
            license_note="Reused existing local stems without re-running separation.",
            notes=["已复用现有 02_stems/vocals.wav 与 bgm.wav，跳过重复分离。"],
        )

    avail = detect_available_engines()
    chosen = engine.strip().lower()
    notes: list[str] = []
    enhancer: str | None = None
    dsp_already_ran = False

    if chosen == "external_cli":
        if not external_cmd:
            raise MediaToolError("选择 external_cli 引擎时必须提供 --external-separator-cmd。")
        _separate_with_external_cli(external_cmd, source_wav, vocals_out, bgm_out, model_path)
        return SeparationResult(
            vocals_path=str(vocals_out),
            bgm_path=str(bgm_out),
            engine="external_cli",
            quality_tier="external_plugin",
            is_ai_separation=True,
            license_note="User-supplied external CLI plugin (license verified by user).",
            notes=["已通过用户指定的外部本地 CLI 插件完成分离。"],
        )

    if chosen == "auto":
        if avail["spleeter"]["available"]:
            chosen = "spleeter"
        elif avail["clearervoice"]["available"]:
            chosen = "clearervoice"
        elif avail["deepfilternet"]["available"]:
            chosen = "deepfilternet"
        else:
            chosen = "ffmpeg_dsp"

    if chosen == "spleeter":
        _separate_with_spleeter(source_wav, vocals_out, bgm_out)
        if avail["clearervoice"]["available"] and _enhance_with_clearervoice(vocals_out, vocals_out):
            enhancer = "clearervoice"
        if enhancer is None and avail["deepfilternet"]["available"] and _enhance_with_deepfilternet(vocals_out, vocals_out):
            enhancer = "deepfilternet"
        return SeparationResult(
            vocals_path=str(vocals_out),
            bgm_path=str(bgm_out),
            engine="spleeter",
            quality_tier="ai_commercial_permissive",
            is_ai_separation=True,
            enhancer_applied=enhancer,
            license_note="Spleeter (MIT) + optional commercial-permissive speech enhancer.",
            notes=notes,
        )

    if chosen == "clearervoice":
        notes.extend(_separate_ffmpeg_dsp(source_wav, vocals_out, bgm_out))
        dsp_already_ran = True
        if avail["clearervoice"]["available"] and _enhance_with_clearervoice(vocals_out, vocals_out):
            return SeparationResult(
                vocals_path=str(vocals_out),
                bgm_path=str(bgm_out),
                engine="clearervoice",
                quality_tier="dsp_split_with_ai_speech_enhancement",
                is_ai_separation=False,
                enhancer_applied="clearervoice",
                license_note="FFmpeg DSP split + ClearerVoice-Studio MossFormer2_SE_48K speech enhancement (Apache-2.0).",
                notes=[
                    "当前采用 FFmpeg DSP 粗分 + Apache-2.0 许可 ClearerVoice-Studio 人声语音净化（非 AI 音乐源分离）。"
                ],
            )
        notes.append("ClearerVoice 语音净化不可用或未产出增强结果，已优雅降级至 L0/L1 ffmpeg_dsp 通道。")
        chosen = "ffmpeg_dsp"

    if chosen == "deepfilternet":
        notes.extend(_separate_ffmpeg_dsp(source_wav, vocals_out, bgm_out))
        dsp_already_ran = True
        if avail["deepfilternet"]["available"] and _enhance_with_deepfilternet(vocals_out, vocals_out):
            return SeparationResult(
                vocals_path=str(vocals_out),
                bgm_path=str(bgm_out),
                engine="deepfilternet",
                quality_tier="dsp_split_with_ai_speech_enhancement",
                is_ai_separation=False,
                enhancer_applied="deepfilternet",
                license_note="FFmpeg DSP split + DeepFilterNet speech noise suppression (MIT / Apache-2.0 dual-licensed).",
                notes=[
                    "当前采用 FFmpeg DSP 粗分 + MIT/Apache-2.0 许可 DeepFilterNet 人声降噪净化（非 AI 音乐源分离）。"
                ],
            )
        notes.append("DeepFilterNet CLI 不可用或未产出增强结果，已优雅降级至 L0/L1 ffmpeg_dsp 通道。")
        chosen = "ffmpeg_dsp"

    if chosen == "ffmpeg_dsp":
        if not dsp_already_ran:
            notes.extend(_separate_ffmpeg_dsp(source_wav, vocals_out, bgm_out))
        return SeparationResult(
            vocals_path=str(vocals_out),
            bgm_path=str(bgm_out),
            engine="ffmpeg_dsp",
            quality_tier="fallback_dsp",
            is_ai_separation=False,
            license_note="System FFmpeg CLI subprocess only (zero GPL/LGPL/NC package dependency).",
            notes=notes,
        )

    raise MediaToolError(
        f"不支持的分离引擎 '{engine}'。可选值: auto, ffmpeg_dsp, clearervoice, deepfilternet, spleeter, external_cli。"
    )
