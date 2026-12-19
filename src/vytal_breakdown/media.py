"""System ffmpeg/ffprobe subprocess wrappers, WAV PCM I/O, and media probing.

Zero bundled binaries and zero GPL/LGPL Python bindings: all calls invoke
user-installed system ffmpeg/ffprobe via subprocess.run(shell=False).
"""

from __future__ import annotations

import array
import hashlib
import json
import math
import re
import shutil
import subprocess
import wave
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - exercised in pure-stdlib L0 runs
    np = None  # type: ignore[assignment]


from .fs_guard import (
    MediaToolError as MediaToolError,
    assert_safe_output_path as assert_safe_output_path,
    ensure_safe_dir as ensure_safe_dir,
    safe_copy_file as safe_copy_file,
    safe_write_text as safe_write_text,
    validate_output_dir as validate_output_dir,
)

INCOMPATIBLE_CODECS = {"bvc2"}


@dataclass
class MediaInfo:
    """Structured metadata probed from a local audio or video file."""

    path: str
    artifact_sha256: str
    size_bytes: int
    format_name: str
    duration_sec: float
    has_video: bool
    has_audio: bool
    video_codec: str | None = None
    width: int | None = None
    height: int | None = None
    fps: float | None = None
    audio_codec: str | None = None
    sample_rate: int | None = None
    channels: int | None = None
    bit_rate: int | None = None
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def has_numpy() -> bool:
    """Return True if NumPy acceleration backend is available."""
    return np is not None


def compute_backend_name() -> str:
    """Return active numerical backend name."""
    return "numpy" if np is not None else "stdlib_l0"


def find_executable(name: str) -> str | None:
    """Locate a user-installed executable on PATH."""
    return shutil.which(name)


def require_executable(name: str) -> str:
    """Return executable path or raise MediaToolError with install instructions."""
    found = find_executable(name)
    if not found:
        raise MediaToolError(
            f"未在 PATH 中找到系统命令 '{name}'。请通过系统包管理器自行安装 FFmpeg "
            "(macOS: brew install ffmpeg / Ubuntu: sudo apt install ffmpeg / "
            "Windows: winget install Gyan.FFmpeg)。"
        )
    return found


def get_tool_version(name: str) -> str | None:
    """Read the first version line of ffmpeg or ffprobe."""
    exe = find_executable(name)
    if not exe:
        return None
    proc = subprocess.run(
        [exe, "-version"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if proc.returncode != 0:
        return None
    first_line = (proc.stdout or "").splitlines()
    return first_line[0].strip() if first_line else None


def run_ffmpeg(args: list[str], *, timeout: float = 300.0) -> subprocess.CompletedProcess[str]:
    """Run system ffmpeg with shell=False and return CompletedProcess."""
    ffmpeg = require_executable("ffmpeg")
    cmd = [ffmpeg, "-hide_banner", "-nostdin", *args]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        check=False,
        timeout=timeout,
    )
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or "").splitlines()[-12:])
        raise MediaToolError(f"ffmpeg 执行失败 (exit={proc.returncode}): {tail}")
    return proc


def sha256_file(path: Path, chunk_size: int = 65536) -> str:
    """Compute SHA-256 hex digest using streaming chunks to avoid OOM on large videos."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _parse_fps(raw_rate: str | None) -> float | None:
    if not raw_rate or raw_rate in {"0/0", "N/A"}:
        return None
    if "/" in raw_rate:
        num_s, den_s = raw_rate.split("/", 1)
        try:
            num, den = float(num_s), float(den_s)
            return round(num / den, 3) if den > 0 else None
        except ValueError:
            return None
    try:
        return round(float(raw_rate), 3)
    except ValueError:
        return None


def safe_media_arg(path: Path) -> str:
    """Resolve a filesystem path so leading '-' filenames can never inject ffmpeg/ffprobe flags."""
    return str(path.resolve())


def probe_media(path: Path) -> MediaInfo:
    """Probe local audio/video metadata via system ffprobe."""
    ffprobe = require_executable("ffprobe")
    resolved = path.resolve()
    if not resolved.is_file():
        raise MediaToolError(f"媒体文件不存在或不是常规文件: {resolved}")
    cmd = [
        ffprobe,
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(resolved),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
    if proc.returncode != 0:
        raise MediaToolError(f"ffprobe 解析失败: {(proc.stderr or '').strip()}")
    try:
        data = json.loads(proc.stdout or "{}")
    except ValueError as exc:
        raise MediaToolError(f"ffprobe 输出非合法 JSON: {exc}") from exc

    fmt = data.get("format") or {}
    streams = data.get("streams") or []
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    a_stream = next((s for s in streams if s.get("codec_type") == "audio"), None)

    duration = 0.0
    for candidate in (
        fmt.get("duration"),
        a_stream.get("duration") if a_stream else None,
        v_stream.get("duration") if v_stream else None,
    ):
        if candidate is not None:
            try:
                val = float(candidate)
                if math.isfinite(val) and val > 0.0:
                    duration = val
                    break
            except (TypeError, ValueError):
                pass

    warnings: list[str] = []
    v_codec = v_stream.get("codec_name") if v_stream else None
    v_tag = (v_stream.get("codec_tag_string") or "").lower() if v_stream else ""
    if (v_codec and v_codec.lower() in INCOMPATIBLE_CODECS) or v_tag in INCOMPATIBLE_CODECS:
        warnings.append(
            "检测到不兼容的专有视频编码标签 (bvc2)，建议先转码为标准 H.264/MP4 后再处理。"
        )
    if not a_stream:
        warnings.append("源文件未检测到音轨，仅可执行视觉物理探针分析。")

    def _to_int(val: Any) -> int | None:
        try:
            return int(val) if val is not None else None
        except (TypeError, ValueError):
            return None

    return MediaInfo(
        path=str(resolved),
        artifact_sha256=sha256_file(resolved),
        size_bytes=resolved.stat().st_size,
        format_name=str(fmt.get("format_name") or "unknown"),
        duration_sec=round(duration, 4),
        has_video=v_stream is not None,
        has_audio=a_stream is not None,
        video_codec=v_codec,
        width=_to_int(v_stream.get("width")) if v_stream else None,
        height=_to_int(v_stream.get("height")) if v_stream else None,
        fps=_parse_fps(v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate"))
        if v_stream
        else None,
        audio_codec=a_stream.get("codec_name") if a_stream else None,
        sample_rate=_to_int(a_stream.get("sample_rate")) if a_stream else None,
        channels=_to_int(a_stream.get("channels")) if a_stream else None,
        bit_rate=_to_int(fmt.get("bit_rate")),
        warnings=warnings,
    )


def extract_audio_wav(
    input_path: Path,
    output_wav: Path,
    *,
    sample_rate: int = 44100,
    channels: int = 2,
) -> Path:
    """Extract lossless 16-bit PCM WAV via system ffmpeg."""
    assert_safe_output_path(output_wav)
    ensure_safe_dir(output_wav.parent)
    safe_out = assert_safe_output_path(output_wav)
    run_ffmpeg(
        [
            "-y",
            "-i",
            safe_media_arg(input_path),
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            str(safe_out),
        ]
    )
    return safe_out


def _stereo_s16le_to_mono_safe(raw: bytes) -> Any:
    """Downmix 2-channel s16le PCM to mono without anti-phase (L=-R) cancellation."""
    if np is not None:
        usable_bytes = len(raw) - (len(raw) % 4)
        if usable_bytes == 0:
            return np.empty(0, dtype=np.float32)
        pairs = (
            np.frombuffer(raw[:usable_bytes], dtype="<i2").astype(np.float32).reshape(-1, 2)
            / 32768.0
        )
        left = pairs[:, 0]
        right = pairs[:, 1]
        mid = 0.5 * (left + right)
        rms_l = float(np.sqrt(np.mean(left * left)))
        rms_r = float(np.sqrt(np.mean(right * right)))
        rms_mid = float(np.sqrt(np.mean(mid * mid)))
        ch_rms = max(rms_l, rms_r)
        if ch_rms > 1e-4 and rms_mid < 0.05 * ch_rms:
            return 0.5 * (left - right)
        return mid

    usable_bytes = len(raw) - (len(raw) % 4)
    if usable_bytes == 0:
        return array.array("f")
    pcm_arr = array.array("h")
    pcm_arr.frombytes(raw[:usable_bytes])
    n_frames = len(pcm_arr) // 2
    inv = 1.0 / 32768.0
    mono = array.array("f")
    sum_l2 = 0.0
    sum_r2 = 0.0
    sum_m2 = 0.0
    for idx in range(0, n_frames * 2, 2):
        lv = pcm_arr[idx] * inv
        rv = pcm_arr[idx + 1] * inv
        mv = 0.5 * (lv + rv)
        mono.append(mv)
        sum_l2 += lv * lv
        sum_r2 += rv * rv
        sum_m2 += mv * mv
    ch_rms = math.sqrt(max(sum_l2, sum_r2) / n_frames)
    mid_rms = math.sqrt(sum_m2 / n_frames)
    if ch_rms > 1e-4 and mid_rms < 0.05 * ch_rms:
        side = array.array("f")
        for idx in range(0, n_frames * 2, 2):
            side.append(0.5 * (pcm_arr[idx] - pcm_arr[idx + 1]) * inv)
        return side
    return mono


def decode_audio_mono_float(
    input_path: Path,
    *,
    sample_rate: int = 22050,
    max_duration_sec: float | None = None,
) -> tuple[int, Any]:
    """Decode any ffmpeg-supported media into mono float samples in [-1.0, 1.0].

    Decodes as stereo first and guards against L=-R anti-phase cancellation.
    Returns a NumPy 1-D float32 array when NumPy is available, or a Python
    array('f') in pure-stdlib L0 mode.
    """
    ffmpeg = require_executable("ffmpeg")
    cmd = [ffmpeg, "-hide_banner", "-nostdin", "-v", "error", "-i", safe_media_arg(input_path)]
    if max_duration_sec is not None and max_duration_sec > 0:
        cmd.extend(["-t", f"{max_duration_sec:.3f}"])
    cmd.extend(["-vn", "-ac", "2", "-ar", str(sample_rate), "-f", "s16le", "-acodec", "pcm_s16le", "pipe:1"])
    proc = subprocess.run(cmd, capture_output=True, check=False, timeout=120)
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise MediaToolError(f"解码单声道音频失败: {err}")
    return sample_rate, _stereo_s16le_to_mono_safe(proc.stdout)


def read_wav_mono(wav_path: Path) -> tuple[int, Any]:
    """Read a WAV file into normalized mono samples in [-1.0, 1.0].

    Automatically falls back to system ffmpeg decoding for 24-bit EXTENSIBLE,
    32-bit IEEE float, or non-standard WAV containers, guards against stereo
    anti-phase cancellation, and raises structured MediaToolError on corrupt files.
    """
    resolved = wav_path.resolve()
    try:
        with wave.open(str(resolved), "rb") as wf:
            sr = wf.getframerate()
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            n_frames = wf.getnframes()
            raw = wf.readframes(n_frames)
    except (wave.Error, EOFError, OSError):
        return decode_audio_mono_float(resolved, sample_rate=44100)

    if sampwidth != 2:
        return decode_audio_mono_float(resolved, sample_rate=sr or 44100)
    if n_channels == 2:
        return sr, _stereo_s16le_to_mono_safe(raw)
    if np is not None:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
        if n_channels > 1:
            usable = len(data) - (len(data) % n_channels)
            data = data[:usable].reshape(-1, n_channels).mean(axis=1)
        return sr, data
    pcm_arr = array.array("h")
    pcm_arr.frombytes(raw[: len(raw) - (len(raw) % 2)])
    if n_channels == 1:
        return sr, array.array("f", (v / 32768.0 for v in pcm_arr))
    inv_scale = 1.0 / (32768.0 * n_channels)
    mono = array.array("f")
    total = len(pcm_arr)
    for idx in range(0, total - (total % n_channels), n_channels):
        acc = 0
        for ch in range(n_channels):
            acc += pcm_arr[idx + ch]
        mono.append(acc * inv_scale)
    return sr, mono


def compute_frame_rms_db(
    samples: Any,
    sample_rate: int,
    *,
    frame_ms: float = 20.0,
    floor_db: float = -90.0,
) -> list[float]:
    """Compute per-frame RMS in dBFS for mono samples (NumPy fast path + stdlib L0)."""
    frame_len = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    n_samples = len(samples)
    if n_samples == 0:
        return []
    n_frames = n_samples // frame_len
    if n_frames == 0:
        n_frames = 1
        frame_len = n_samples

    if np is not None and isinstance(samples, np.ndarray):
        usable = samples[: n_frames * frame_len].reshape(n_frames, frame_len)
        rms = np.sqrt(np.mean(usable * usable, axis=1) + 1e-12)
        db = 20.0 * np.log10(np.maximum(rms, 10.0 ** (floor_db / 20.0)))
        return [float(x) for x in db]

    result: list[float] = []
    min_lin = 10.0 ** (floor_db / 20.0)
    for idx in range(n_frames):
        start = idx * frame_len
        end = start + frame_len
        acc = 0.0
        for val in samples[start:end]:
            acc += val * val
        rms = math.sqrt(acc / frame_len + 1e-12)
        result.append(20.0 * math.log10(max(rms, min_lin)))
    return result


def measure_peak_and_rms_db(wav_path: Path, floor_db: float = -90.0) -> tuple[float, float, float]:
    """Return (duration_sec, peak_db, rms_db) from a WAV file."""
    sr, samples = read_wav_mono(wav_path)
    n_samples = len(samples)
    if n_samples == 0 or sr <= 0:
        return 0.0, floor_db, floor_db
    duration = n_samples / float(sr)
    min_lin = 10.0 ** (floor_db / 20.0)
    if np is not None and isinstance(samples, np.ndarray):
        peak = float(np.max(np.abs(samples)))
        rms = float(np.sqrt(np.mean(samples * samples)))
    else:
        peak = max((abs(v) for v in samples), default=0.0)
        rms = math.sqrt(sum(v * v for v in samples) / n_samples)
    peak_db = 20.0 * math.log10(max(peak, min_lin))
    rms_db = 20.0 * math.log10(max(rms, min_lin))
    return duration, peak_db, rms_db


def read_wav_max_abs_per_sample(wav_path: Path) -> tuple[int, Any]:
    """Read per-frame max(|channel|) across all channels so single-channel clipping is never masked."""
    resolved = wav_path.resolve()
    raw: bytes
    sr: int
    n_channels: int
    try:
        with wave.open(str(resolved), "rb") as wf:
            sr = wf.getframerate()
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            n_frames = wf.getnframes()
            if sampwidth == 2:
                raw = wf.readframes(n_frames)
            else:
                raise wave.Error("fallback_non_16bit")
    except (wave.Error, EOFError, OSError):
        meta = probe_media(resolved)
        sr = meta.sample_rate or 44100
        n_channels = max(1, meta.channels or 1)
        ffmpeg = require_executable("ffmpeg")
        proc = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-nostdin",
                "-v",
                "error",
                "-i",
                safe_media_arg(resolved),
                "-vn",
                "-ac",
                str(n_channels),
                "-ar",
                str(sr),
                "-f",
                "s16le",
                "-acodec",
                "pcm_s16le",
                "pipe:1",
            ],
            capture_output=True,
            check=False,
            timeout=120,
        )
        if proc.returncode != 0:
            err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
            raise MediaToolError(f"解码多声道源音频失败: {err}")
        raw = proc.stdout

    frame_bytes = 2 * max(1, n_channels)
    usable_bytes = len(raw) - (len(raw) % frame_bytes)
    if usable_bytes == 0:
        return sr, (np.empty(0, dtype=np.float32) if np is not None else array.array("f"))

    if np is not None:
        data = np.frombuffer(raw[:usable_bytes], dtype="<i2").astype(np.float32) / 32768.0
        if n_channels > 1:
            return sr, np.max(np.abs(data.reshape(-1, n_channels)), axis=1)
        return sr, np.abs(data)

    pcm_arr = array.array("h")
    pcm_arr.frombytes(raw[:usable_bytes])
    inv = 1.0 / 32768.0
    if n_channels == 1:
        return sr, array.array("f", (abs(v) * inv for v in pcm_arr))
    out = array.array("f")
    total = len(pcm_arr)
    for idx in range(0, total, n_channels):
        m = 0
        for ch in range(n_channels):
            av = abs(pcm_arr[idx + ch])
            if av > m:
                m = av
        out.append(m * inv)
    return sr, out


def measure_source_clipping(
    samples: Any,
    sample_rate: int,
    *,
    start_sec: float | None = None,
    end_sec: float | None = None,
    clip_threshold: float = 0.995,
    floor_db: float = -90.0,
) -> tuple[float, float]:
    """Return (source_peak_db, clipped_sample_ratio) for a sample slice before loudnorm."""
    total = len(samples)
    if total == 0 or sample_rate <= 0:
        return floor_db, 0.0
    s_i = 0 if start_sec is None else max(0, min(total, int(round(start_sec * sample_rate))))
    e_i = total if end_sec is None else max(s_i, min(total, int(round(end_sec * sample_rate))))
    seg = samples[s_i:e_i]
    n = len(seg)
    if n == 0:
        return floor_db, 0.0
    min_lin = 10.0 ** (floor_db / 20.0)
    if np is not None and isinstance(seg, np.ndarray):
        abs_seg = np.abs(seg)
        peak = float(np.max(abs_seg))
        clipped = int(np.sum(abs_seg >= clip_threshold))
    else:
        peak = 0.0
        clipped = 0
        for v in seg:
            av = abs(v)
            if av > peak:
                peak = av
            if av >= clip_threshold:
                clipped += 1
    peak_db = 20.0 * math.log10(max(peak, min_lin))
    return round(peak_db, 2), round(clipped / float(n), 6)


_JSON_BLOCK_RE = re.compile(r"\{[^{}]*\"input_i\"[^{}]*\}", re.DOTALL)


def measure_loudness_ebur128(
    audio_path: Path,
    *,
    target_i: float = -16.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
) -> dict[str, Any]:
    """Measure EBU R128 integrated loudness and true peak via ffmpeg loudnorm."""
    ffmpeg = require_executable("ffmpeg")
    af = f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json"
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-i",
            safe_media_arg(audio_path),
            "-vn",
            "-af",
            af,
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    matches = _JSON_BLOCK_RE.findall(proc.stderr or "")
    if not matches:
        return {"measured": False}
    try:
        raw = json.loads(matches[-1])
    except ValueError:
        return {"measured": False}

    def _safe_float(key: str) -> float | None:
        val = raw.get(key)
        if val is None or str(val).lower() in {"-inf", "inf", "nan"}:
            return None
        try:
            return float(val)
        except (TypeError, ValueError):
            return None

    return {
        "measured": True,
        "input_i": _safe_float("input_i"),
        "input_tp": _safe_float("input_tp"),
        "input_lra": _safe_float("input_lra"),
        "input_thresh": _safe_float("input_thresh"),
        "target_offset": _safe_float("target_offset"),
        "raw": raw,
    }


def apply_loudnorm(
    input_path: Path,
    output_wav: Path,
    *,
    target_i: float = -16.0,
    target_tp: float = -1.5,
    target_lra: float = 11.0,
    pre_filters: list[str] | None = None,
    post_filters: list[str] | None = None,
    sample_rate: int = 44100,
    channels: int = 2,
) -> dict[str, Any]:
    """Apply two-pass linear EBU R128 loudnorm with safe single-pass fallback."""
    assert_safe_output_path(output_wav)
    ensure_safe_dir(output_wav.parent)
    safe_out = assert_safe_output_path(output_wav)
    safe_in = safe_media_arg(input_path)
    pre = list(pre_filters or [])
    post = list(post_filters or [])

    # Pass 1: measure after pre-filters when possible
    measure_af = ",".join(
        [*pre, f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}:print_format=json"]
    )
    ffmpeg = require_executable("ffmpeg")
    p1 = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostdin",
            "-i",
            safe_in,
            "-vn",
            "-af",
            measure_af,
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    matches = _JSON_BLOCK_RE.findall(p1.stderr or "")
    measured: dict[str, Any] = {}
    if matches:
        try:
            measured = json.loads(matches[-1])
        except ValueError:
            measured = {}

    def _valid_num(key: str) -> bool:
        val = measured.get(key)
        if val is None or str(val).lower() in {"-inf", "inf", "nan"}:
            return False
        try:
            num = float(val)
            return math.isfinite(num)
        except (TypeError, ValueError):
            return False

    two_pass = all(
        _valid_num(k)
        for k in ("input_i", "input_tp", "input_lra", "input_thresh", "target_offset")
    ) and float(measured["input_i"]) > -70.0

    if two_pass:
        ln_filter = (
            f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}"
            f":measured_I={measured['input_i']}"
            f":measured_TP={measured['input_tp']}"
            f":measured_LRA={measured['input_lra']}"
            f":measured_thresh={measured['input_thresh']}"
            f":offset={measured['target_offset']}"
            ":linear=true:print_format=summary"
        )
    else:
        ln_filter = f"loudnorm=I={target_i}:TP={target_tp}:LRA={target_lra}"

    chain = ",".join([*pre, ln_filter, *post])
    run_ffmpeg(
        [
            "-y",
            "-i",
            safe_in,
            "-vn",
            "-af",
            chain,
            "-acodec",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            str(channels),
            str(safe_out),
        ]
    )
    post_measure = measure_loudness_ebur128(safe_out, target_i=target_i, target_tp=target_tp)
    return {
        "mode": "two_pass_linear" if two_pass else "single_pass",
        "target_lufs": target_i,
        "target_true_peak_dbtp": target_tp,
        "measured_lufs": post_measure.get("input_i"),
        "measured_true_peak_dbtp": post_measure.get("input_tp"),
    }


def quantile(values: list[float], q: float) -> float:
    """Compute linear-interpolated quantile in [0, 1] without external dependencies."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = max(0.0, min(1.0, q)) * (len(ordered) - 1)
    lo = int(math.floor(pos))
    hi = min(len(ordered) - 1, lo + 1)
    frac = pos - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac
