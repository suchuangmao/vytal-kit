"""Standalone visual physics probe powered solely by system ffmpeg/ffprobe subprocesses.

Zero bundled codec libraries or copyleft bindings: extracts keyframes, detects
scene cuts and transitions via 5fps RGB24 MAD, computes luma distribution,
dominant color palette, letterbox borders, and audio-visual timeline alignment.
"""

from __future__ import annotations

import re
import subprocess
from collections import Counter
from pathlib import Path
from typing import Any

from .fs_guard import ensure_safe_dir, validate_output_dir
from .media import (
    MediaToolError,
    assert_safe_output_path,
    compute_backend_name,
    probe_media,
    quantile,
    require_executable,
    run_ffmpeg,
    safe_media_arg,
)

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - exercised in pure-stdlib L0 runs
    np = None  # type: ignore[assignment]

PROBE_W = 96
PROBE_H = 54
PROBE_FPS = 5.0
_OWNED_KEYFRAME_RE = re.compile(r"^frame_\d{2,}_\d{4,}ds\.png$")


def _decode_rgb_frames(video_path: Path, *, max_duration_sec: float = 180.0) -> tuple[bytes, int]:
    """Decode video into lightweight 96x54@5fps raw RGB24 bytes via system ffmpeg."""
    ffmpeg = require_executable("ffmpeg")
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-v",
        "error",
        "-i",
        safe_media_arg(video_path),
        "-t",
        f"{max_duration_sec:.2f}",
        "-an",
        "-vf",
        f"fps={PROBE_FPS},scale={PROBE_W}:{PROBE_H}:flags=area",
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False, timeout=120)
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise MediaToolError(f"视觉流解码失败: {err}")
    frame_bytes = PROBE_W * PROBE_H * 3
    n_frames = len(proc.stdout) // frame_bytes
    return proc.stdout[: n_frames * frame_bytes], n_frames


def _classify_color_temp(palette: list[dict[str, Any]]) -> str:
    if not palette:
        return "neutral"
    weighted_r = sum(item["rgb"][0] * item["ratio"] for item in palette)
    weighted_b = sum(item["rgb"][2] * item["ratio"] for item in palette)
    total_w = sum(item["ratio"] for item in palette) or 1.0
    diff = (weighted_r - weighted_b) / total_w
    if diff >= 18.0:
        return "warm"
    if diff <= -18.0:
        return "cool"
    return "neutral"


def _analyze_frames_numpy(raw: bytes, n_frames: int) -> dict[str, Any]:
    frames = np.frombuffer(raw, dtype=np.uint8).reshape(n_frames, PROBE_H, PROBE_W, 3)
    f_float = frames.astype(np.float32)

    # Frame-to-frame 5fps MAD
    if n_frames >= 2:
        diffs = np.abs(f_float[1:] - f_float[:-1])
        mad_list = [float(x) for x in np.mean(diffs, axis=(1, 2, 3))]
    else:
        mad_list = []

    # Luma distribution
    luma_frames = (
        0.299 * f_float[:, :, :, 0]
        + 0.587 * f_float[:, :, :, 1]
        + 0.114 * f_float[:, :, :, 2]
    )
    frame_luma_means = [float(x) for x in np.mean(luma_frames, axis=(1, 2))]

    # Letterbox / pillarbox border check
    top_luma = float(np.mean(luma_frames[:, :4, :]))
    bottom_luma = float(np.mean(luma_frames[:, -4:, :]))
    left_luma = float(np.mean(luma_frames[:, :, :4]))
    right_luma = float(np.mean(luma_frames[:, :, -4:]))
    center_luma = float(np.mean(luma_frames[:, 8:-8, 12:-12]))

    # Dominant palette via 4-bit quantization (16 bins per channel)
    sampled = frames[:: max(1, n_frames // 40), ::2, ::2, :].reshape(-1, 3)
    q = (sampled // 16).astype(np.int32)
    keys = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    uniq, counts = np.unique(keys, return_counts=True)
    order = np.argsort(counts)[::-1][:5]
    total_px = float(sampled.shape[0]) or 1.0
    palette: list[dict[str, Any]] = []
    for idx in order:
        k = int(uniq[idx])
        r = ((k >> 8) & 0xF) * 16 + 8
        g = ((k >> 4) & 0xF) * 16 + 8
        b = (k & 0xF) * 16 + 8
        palette.append(
            {
                "hex": f"#{r:02X}{g:02X}{b:02X}",
                "rgb": [r, g, b],
                "ratio": round(float(counts[idx]) / total_px, 4),
            }
        )

    return {
        "mad_list": mad_list,
        "frame_luma_means": frame_luma_means,
        "border_luma": {
            "top": round(top_luma, 2),
            "bottom": round(bottom_luma, 2),
            "left": round(left_luma, 2),
            "right": round(right_luma, 2),
            "center": round(center_luma, 2),
        },
        "palette": palette,
    }


def _analyze_frames_stdlib(raw: bytes, n_frames: int) -> dict[str, Any]:
    frame_size = PROBE_W * PROBE_H * 3
    mv = memoryview(raw)
    mad_list: list[float] = []
    frame_luma_means: list[float] = []
    palette_counts: Counter[tuple[int, int, int]] = Counter()

    top_acc = bottom_acc = left_acc = right_acc = center_acc = 0.0
    top_n = bottom_n = left_n = right_n = center_n = 0

    prev_frame: memoryview | None = None
    palette_stride = max(1, n_frames // 30)

    for f_idx in range(n_frames):
        frame = mv[f_idx * frame_size : (f_idx + 1) * frame_size]
        # Compute MAD against previous frame (subsampled every 6 bytes = every 2nd pixel)
        if prev_frame is not None:
            diff_sum = 0
            samples_n = 0
            for off in range(0, frame_size, 6):
                diff_sum += (
                    abs(frame[off] - prev_frame[off])
                    + abs(frame[off + 1] - prev_frame[off + 1])
                    + abs(frame[off + 2] - prev_frame[off + 2])
                )
                samples_n += 3
            mad_list.append(diff_sum / float(max(1, samples_n)))
        prev_frame = frame

        luma_sum = 0.0
        luma_cnt = 0
        collect_palette = (f_idx % palette_stride) == 0
        for y in range(0, PROBE_H, 2):
            row_base = y * PROBE_W * 3
            for x in range(0, PROBE_W, 2):
                off = row_base + x * 3
                r, g, b = frame[off], frame[off + 1], frame[off + 2]
                luma = 0.299 * r + 0.587 * g + 0.114 * b
                luma_sum += luma
                luma_cnt += 1
                if y < 4:
                    top_acc += luma
                    top_n += 1
                if y >= PROBE_H - 4:
                    bottom_acc += luma
                    bottom_n += 1
                if x < 4:
                    left_acc += luma
                    left_n += 1
                if x >= PROBE_W - 4:
                    right_acc += luma
                    right_n += 1
                if 8 <= y < PROBE_H - 8 and 12 <= x < PROBE_W - 12:
                    center_acc += luma
                    center_n += 1
                if collect_palette:
                    palette_counts[(r // 16, g // 16, b // 16)] += 1
        frame_luma_means.append(luma_sum / float(max(1, luma_cnt)))

    total_px = float(sum(palette_counts.values())) or 1.0
    palette: list[dict[str, Any]] = []
    for (qr, qg, qb), cnt in palette_counts.most_common(5):
        r, g, b = qr * 16 + 8, qg * 16 + 8, qb * 16 + 8
        palette.append(
            {
                "hex": f"#{r:02X}{g:02X}{b:02X}",
                "rgb": [r, g, b],
                "ratio": round(cnt / total_px, 4),
            }
        )

    return {
        "mad_list": mad_list,
        "frame_luma_means": frame_luma_means,
        "border_luma": {
            "top": round(top_acc / max(1, top_n), 2),
            "bottom": round(bottom_acc / max(1, bottom_n), 2),
            "left": round(left_acc / max(1, left_n), 2),
            "right": round(right_acc / max(1, right_n), 2),
            "center": round(center_acc / max(1, center_n), 2),
        },
        "palette": palette,
    }


def _detect_scene_cuts(mad_list: list[float]) -> list[dict[str, Any]]:
    if not mad_list:
        return []
    median_mad = quantile(mad_list, 0.5)
    hard_thresh = max(24.0, median_mad * 3.0 + 12.0)
    soft_thresh = max(14.0, median_mad * 2.2 + 7.0)

    cuts: list[dict[str, Any]] = []
    last_cut_sec = -10.0
    for idx, mad in enumerate(mad_list):
        ts_sec = round((idx + 1) / PROBE_FPS, 3)
        if ts_sec - last_cut_sec < 0.4:
            continue
        if mad >= hard_thresh:
            cuts.append({"timestamp_sec": ts_sec, "mad_delta": round(mad, 2), "kind": "hard_cut"})
            last_cut_sec = ts_sec
        elif mad >= soft_thresh and (idx + 1 < len(mad_list) and mad_list[idx + 1] >= soft_thresh * 0.7):
            cuts.append({"timestamp_sec": ts_sec, "mad_delta": round(mad, 2), "kind": "transition"})
            last_cut_sec = ts_sec
    return cuts


def extract_keyframes(
    video_path: Path,
    frames_dir: Path,
    *,
    count: int = 8,
    duration_sec: float | None = None,
) -> list[dict[str, Any]]:
    """Extract evenly spaced PNG keyframes using system ffmpeg."""
    if count <= 0:
        return []
    safe_frames_dir = ensure_safe_dir(frames_dir)
    dur = duration_sec if duration_sec and duration_sec > 0 else probe_media(video_path).duration_sec
    if dur <= 0:
        return []
    # Clean ONLY tool-generated keyframe files matching our exact pattern (never user images).
    for old_png in safe_frames_dir.iterdir():
        if not old_png.is_symlink() and old_png.is_file() and _OWNED_KEYFRAME_RE.fullmatch(old_png.name):
            old_png.unlink()

    safe_video = safe_media_arg(video_path)
    extracted: list[dict[str, Any]] = []
    for idx in range(count):
        ts = round((idx + 0.5) * dur / float(count), 3)
        ts = min(max(0.0, ts), max(0.0, dur - 0.05))
        out_png = assert_safe_output_path(
            safe_frames_dir / f"frame_{idx + 1:02d}_{int(round(ts * 10)):04d}ds.png",
            root=safe_frames_dir,
        )
        run_ffmpeg(
            [
                "-y",
                "-ss",
                f"{ts:.3f}",
                "-i",
                safe_video,
                "-frames:v",
                "1",
                "-update",
                "1",
                "-q:v",
                "2",
                str(out_png),
            ]
        )
        if out_png.is_file():
            extracted.append({"index": idx + 1, "timestamp_sec": ts, "path": str(out_png)})
    return extracted


def probe_visual_physics(
    video_path: Path,
    *,
    frames_dir: Path | None = None,
    keyframes: int = 0,
    max_duration_sec: float = 180.0,
) -> dict[str, Any]:
    """Run full local visual physics probe on a local video file."""
    if keyframes > 0 and frames_dir is not None:
        validate_output_dir(frames_dir)
    info = probe_media(video_path)
    if not info.has_video:
        return {
            "has_video": False,
            "skipped_reason": "输入文件不包含视频轨。",
            "keyframes": [],
            "scene_cuts": [],
        }

    raw, n_frames = _decode_rgb_frames(video_path, max_duration_sec=max_duration_sec)
    if n_frames == 0:
        return {
            "has_video": True,
            "frames_analyzed": 0,
            "keyframes": [],
            "scene_cuts": [],
        }

    stats = _analyze_frames_numpy(raw, n_frames) if np is not None else _analyze_frames_stdlib(raw, n_frames)
    mad_list: list[float] = stats["mad_list"]
    luma_means: list[float] = stats["frame_luma_means"]
    border = stats["border_luma"]
    palette = stats["palette"]

    mad_mean = round(sum(mad_list) / len(mad_list), 2) if mad_list else 0.0
    mad_p90 = round(quantile(mad_list, 0.90), 2) if mad_list else 0.0
    luma_mean = round(sum(luma_means) / len(luma_means), 2) if luma_means else 0.0
    luma_p10 = round(quantile(luma_means, 0.10), 2) if luma_means else 0.0
    luma_p50 = round(quantile(luma_means, 0.50), 2) if luma_means else 0.0
    luma_p90 = round(quantile(luma_means, 0.90), 2) if luma_means else 0.0

    brightness_bucket = "dark" if luma_mean < 65.0 else ("bright" if luma_mean > 180.0 else "balanced")
    letterbox_tb = border["top"] <= 12.0 and border["bottom"] <= 12.0 and border["center"] >= 28.0
    pillarbox_lr = border["left"] <= 12.0 and border["right"] <= 12.0 and border["center"] >= 28.0
    scene_cuts = _detect_scene_cuts(mad_list)

    extracted_frames: list[dict[str, Any]] = []
    if keyframes > 0 and frames_dir is not None:
        extracted_frames = extract_keyframes(
            video_path, frames_dir, count=keyframes, duration_sec=info.duration_sec
        )

    return {
        "has_video": True,
        "backend": compute_backend_name(),
        "video_meta": {
            "codec": info.video_codec,
            "width": info.width,
            "height": info.height,
            "fps": info.fps,
            "duration_sec": info.duration_sec,
        },
        "frames_analyzed": n_frames,
        "probe_fps": PROBE_FPS,
        "motion": {
            "mad5_mean": mad_mean,
            "mad5_p90": mad_p90,
            "is_static_ppt_risk": bool(mad_mean < 3.0),
        },
        "scene_cuts": scene_cuts,
        "scene_cut_count": len(scene_cuts),
        "brightness_distribution": {
            "luma_mean": luma_mean,
            "luma_p10": luma_p10,
            "luma_p50": luma_p50,
            "luma_p90": luma_p90,
            "bucket": brightness_bucket,
        },
        "dominant_colors": palette,
        "color_temperature": _classify_color_temp(palette),
        "border_probe": {
            **border,
            "letterbox_detected": letterbox_tb,
            "pillarbox_detected": pillarbox_lr,
        },
        "keyframes": extracted_frames,
    }


def build_av_timeline_summary(
    *,
    duration_sec: float,
    scene_cuts: list[dict[str, Any]],
    speech_segments: list[dict[str, Any]],
    music_breaks: list[dict[str, Any]],
    sync_tolerance_sec: float = 0.35,
) -> dict[str, Any]:
    """Align visual cuts, vocal speech boundaries, and BGM breaks on a shared timeline."""
    audio_anchors: list[tuple[float, str]] = []
    for seg in speech_segments:
        audio_anchors.append((float(seg["start_sec"]), "speech_start"))
        audio_anchors.append((float(seg["end_sec"]), "speech_end"))
    for brk in music_breaks:
        audio_anchors.append((float(brk["start_sec"]), f"bgm_{brk['kind']}"))

    aligned_cuts: list[dict[str, Any]] = []
    synced_count = 0
    for cut in scene_cuts:
        ts = float(cut["timestamp_sec"])
        if audio_anchors:
            nearest_ts, nearest_kind = min(audio_anchors, key=lambda pair: abs(pair[0] - ts))
            offset = round(ts - nearest_ts, 3)
            is_synced = abs(offset) <= sync_tolerance_sec
        else:
            nearest_ts, nearest_kind, offset, is_synced = None, None, None, False
        if is_synced:
            synced_count += 1
        aligned_cuts.append(
            {
                "cut_sec": ts,
                "cut_kind": cut.get("kind", "hard_cut"),
                "nearest_audio_event": nearest_kind,
                "nearest_audio_sec": nearest_ts,
                "offset_sec": offset,
                "aligned_within_tolerance": is_synced,
            }
        )

    hit_rate = round(synced_count / float(len(scene_cuts)), 3) if scene_cuts else None
    avg_shot_sec = round(duration_sec / float(len(scene_cuts) + 1), 2) if duration_sec > 0 else 0.0
    return {
        "duration_sec": round(duration_sec, 3),
        "speech_segment_count": len(speech_segments),
        "music_break_count": len(music_breaks),
        "scene_cut_count": len(scene_cuts),
        "average_shot_duration_sec": avg_shot_sec,
        "sync_tolerance_sec": sync_tolerance_sec,
        "av_sync_hit_rate": hit_rate,
        "aligned_cuts": aligned_cuts,
    }
