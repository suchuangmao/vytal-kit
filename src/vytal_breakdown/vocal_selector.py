"""Adaptive vocal cleanup, EBU R128 -16 LUFS loudnorm, 20ms pause snapping, and 6-D Top-3 scoring."""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .compliance import build_clone_readiness_check
from .fs_guard import ensure_safe_dir, safe_copy_file
from .media import (
    MediaToolError,
    apply_loudnorm,
    assert_safe_output_path,
    compute_frame_rms_db,
    measure_loudness_ebur128,
    measure_peak_and_rms_db,
    measure_source_clipping,
    quantile,
    read_wav_max_abs_per_sample,
    read_wav_mono,
    run_ffmpeg,
    safe_media_arg,
)

FRAME_MS = 20.0
MIN_PAUSE_FRAMES = 5  # 100ms
ISOLATED_FRAGMENT_SEC = 0.75
_OWNED_CANDIDATE_RE = re.compile(r"^cand_\d{2,}_\d{4,}ds_\d{4,}ds\.wav$")


@dataclass
class VocalCandidate:
    """Scored candidate vocal clip with full auditable metrics."""

    rank: int
    path: str
    start_sec: float
    end_sec: float
    duration_sec: float
    boundary_snapped: bool
    total_score: float
    scores: dict[str, float]
    head_pause_ms: float
    tail_pause_ms: float
    edge_start_db: float
    edge_end_db: float
    snr_db: float
    p10_snr_db: float
    opening_snr_db: float
    pause_floor_db: float
    speech_ratio: float
    isolated_fragment_count: int
    fade_in_ms: float
    fade_out_ms: float
    measured_lufs: float | None = None
    measured_true_peak_dbtp: float | None = None
    fade_head_rms_db: float | None = None
    fade_tail_rms_db: float | None = None
    clone_readiness_check: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def choose_adaptive_afftdn_filter(vocals_wav: Path, *, already_ai_enhanced: bool = False) -> dict[str, Any]:
    """Select adaptive afftdn profile from the p5 noise floor to protect speech onsets."""
    sr, samples = read_wav_mono(vocals_wav)
    if len(samples) == 0 or sr <= 0:
        raise MediaToolError(f"输入人声音轨为空（0 采样点）: {vocals_wav}")
    rms_db = compute_frame_rms_db(samples, sr, frame_ms=FRAME_MS)
    p5_db = quantile(rms_db, 0.05) if rms_db else -60.0

    if already_ai_enhanced:
        return {
            "profile": "ai_pre_enhanced_light_highpass",
            "p5_noise_floor_db": round(p5_db, 2),
            "filters": ["highpass=f=80"],
        }

    if p5_db <= -54.0:
        profile = "clean_source_fixed_floor"
        afftdn = "afftdn=nf=-46.0:tn=0"
    elif p5_db <= -44.0:
        profile = "moderate_noise_fixed_floor"
        afftdn = "afftdn=nf=-38.0:tn=0"
    else:
        profile = "noisy_source_tracked_floor"
        afftdn = "afftdn=nf=-28.0:tn=1"

    return {
        "profile": profile,
        "p5_noise_floor_db": round(p5_db, 2),
        "filters": ["highpass=f=80", afftdn],
    }


def _detect_pause_intervals(rms_db: list[float], pause_thresh_db: float) -> list[tuple[int, int]]:
    """Return contiguous pause intervals [start_idx, end_idx) lasting >= MIN_PAUSE_FRAMES."""
    intervals: list[tuple[int, int]] = []
    n = len(rms_db)
    idx = 0
    while idx < n:
        if rms_db[idx] <= pause_thresh_db:
            start = idx
            while idx < n and rms_db[idx] <= pause_thresh_db:
                idx += 1
            if idx - start >= MIN_PAUSE_FRAMES:
                intervals.append((start, idx))
        else:
            idx += 1
    return intervals


def _detect_speech_segments(rms_db: list[float], pause_thresh_db: float) -> list[tuple[int, int]]:
    """Return contiguous speech-active intervals [start_idx, end_idx)."""
    segments: list[tuple[int, int]] = []
    n = len(rms_db)
    idx = 0
    while idx < n:
        if rms_db[idx] > pause_thresh_db:
            start = idx
            while idx < n and rms_db[idx] > pause_thresh_db:
                idx += 1
            segments.append((start, idx))
        else:
            idx += 1
    return segments


def _clamp_score(value: float) -> float:
    return round(max(0.0, min(100.0, value)), 2)


def _score_window(
    start_idx: int,
    end_idx: int,
    vocal_db: list[float],
    bgm_db: list[float] | None,
    pause_thresh_db: float,
    global_floor_db: float,
    boundary_snapped: bool,
) -> dict[str, Any]:
    """Compute transparent 6-dimensional vocal quality scores for [start_idx, end_idx)."""
    seg = vocal_db[start_idx:end_idx]
    n_frames = len(seg)
    if n_frames == 0:
        return {
            "total_score": 0.0,
            "scores": {
                "boundary_score": 0.0,
                "continuity_score": 0.0,
                "snr_and_spike_score": 0.0,
                "opening_purity_score": 0.0,
                "pause_floor_score": 0.0,
                "prosody_stability_score": 0.0,
            },
            "head_pause_ms": 0.0,
            "tail_pause_ms": 0.0,
            "edge_start_db": -90.0,
            "edge_end_db": -90.0,
            "snr_db": 0.0,
            "p10_snr_db": 0.0,
            "opening_snr_db": 0.0,
            "pause_floor_db": -90.0,
            "speech_ratio": 0.0,
            "isolated_fragment_count": 0,
        }

    # Head & tail pause duration inside/adjacent to boundary
    head_pause = 0
    while head_pause < n_frames and seg[head_pause] <= pause_thresh_db:
        head_pause += 1
    back = start_idx - 1
    while back >= 0 and vocal_db[back] <= pause_thresh_db and head_pause < 50:
        head_pause += 1
        back -= 1

    tail_pause = 0
    while tail_pause < n_frames and seg[n_frames - 1 - tail_pause] <= pause_thresh_db:
        tail_pause += 1
    fwd = end_idx
    while fwd < len(vocal_db) and vocal_db[fwd] <= pause_thresh_db and tail_pause < 50:
        tail_pause += 1
        fwd += 1

    head_pause_ms = head_pause * FRAME_MS
    tail_pause_ms = tail_pause * FRAME_MS
    edge_start_db = vocal_db[start_idx]
    edge_end_db = vocal_db[end_idx - 1]

    # 1. Boundary pause & cut depth score (weight 0.22)
    pause_len_score = min(100.0, (min(head_pause_ms, 220.0) + min(tail_pause_ms, 220.0)) / 4.4)
    edge_depth_start = max(0.0, min(100.0, (-22.0 - edge_start_db) * (100.0 / 32.0)))
    edge_depth_end = max(0.0, min(100.0, (-22.0 - edge_end_db) * (100.0 / 32.0)))
    edge_depth_score = 0.5 * (edge_depth_start + edge_depth_end)
    snap_bonus = 10.0 if boundary_snapped else -18.0
    boundary_score = _clamp_score(0.45 * pause_len_score + 0.55 * edge_depth_score + snap_bonus)

    # 2. Continuity & isolated <0.75s fragment penalty (weight 0.16)
    speech_segs = _detect_speech_segments(seg, pause_thresh_db)
    active_frames = sum(e - s for s, e in speech_segs)
    speech_ratio = active_frames / float(n_frames)
    min_frag_frames = int(round(ISOLATED_FRAGMENT_SEC * 1000.0 / FRAME_MS))
    isolated_count = 0
    for idx_s, (s, e) in enumerate(speech_segs):
        dur_f = e - s
        if dur_f < min_frag_frames:
            is_edge_frag = idx_s == 0 or idx_s == len(speech_segs) - 1
            if is_edge_frag or dur_f < int(round(0.35 * 1000.0 / FRAME_MS)):
                isolated_count += 1
    if 0.45 <= speech_ratio <= 0.90:
        ratio_score = 100.0
    elif speech_ratio < 0.45:
        ratio_score = max(0.0, 100.0 * (speech_ratio / 0.45))
    else:
        ratio_score = max(40.0, 100.0 - (speech_ratio - 0.90) * 400.0)
    continuity_score = _clamp_score(ratio_score - isolated_count * 26.0)

    # 3. Global + p10 local SNR & SFX spike suppression (weight 0.24)
    active_vals = [v for v in seg if v > pause_thresh_db]
    pause_vals = [v for v in seg if v <= pause_thresh_db]
    local_floor = quantile(pause_vals, 0.5) if pause_vals else global_floor_db

    frame_snrs: list[float] = []
    spike_count = 0
    for rel_i, v_db in enumerate(seg):
        if v_db <= pause_thresh_db:
            continue
        noise_ref = local_floor
        if bgm_db is not None and (start_idx + rel_i) < len(bgm_db):
            bgm_lvl = bgm_db[start_idx + rel_i]
            noise_ref = max(local_floor, bgm_lvl - 6.0)
        frame_snrs.append(v_db - noise_ref)
        if rel_i > 0 and (v_db - seg[rel_i - 1]) > 18.0 and v_db > -6.0:
            spike_count += 1

    if frame_snrs:
        snr_db = sum(frame_snrs) / len(frame_snrs)
        p10_snr_db = quantile(frame_snrs, 0.10)
    else:
        snr_db = 0.0
        p10_snr_db = 0.0
    global_snr_part = max(0.0, min(100.0, snr_db * 3.2))
    p10_snr_part = max(0.0, min(100.0, (p10_snr_db + 4.0) * 3.6))
    snr_and_spike_score = _clamp_score(0.55 * global_snr_part + 0.45 * p10_snr_part - spike_count * 12.0)

    # 4. First 2.0s opening purity (weight 0.16)
    opening_frames = min(n_frames, int(round(2000.0 / FRAME_MS)))
    opening_snrs: list[float] = []
    opening_spikes = 0
    for rel_i in range(opening_frames):
        v_db = seg[rel_i]
        if v_db > pause_thresh_db:
            noise_ref = local_floor
            if bgm_db is not None and (start_idx + rel_i) < len(bgm_db):
                noise_ref = max(local_floor, bgm_db[start_idx + rel_i] - 6.0)
            opening_snrs.append(v_db - noise_ref)
        if rel_i > 0 and (v_db - seg[rel_i - 1]) > 18.0 and v_db > -6.0:
            opening_spikes += 1
    opening_snr_db = sum(opening_snrs) / len(opening_snrs) if opening_snrs else snr_db
    opening_purity_score = _clamp_score(max(0.0, min(100.0, opening_snr_db * 3.5)) - opening_spikes * 18.0)

    # 5. Internal pause residual noise floor (weight 0.12)
    pause_floor_db = sum(pause_vals) / len(pause_vals) if pause_vals else global_floor_db
    pause_floor_score = _clamp_score((-28.0 - pause_floor_db) * (100.0 / 34.0))

    # 6. Prosody RMS stability (weight 0.10)
    if len(active_vals) >= 4:
        mean_v = sum(active_vals) / len(active_vals)
        var_v = sum((v - mean_v) ** 2 for v in active_vals) / len(active_vals)
        std_v = math.sqrt(var_v)
        # Ideal lively narration std is around 2.5–6.5 dB; penalize wild jumps >12 dB.
        if std_v <= 7.0:
            prosody_score = _clamp_score(100.0 - abs(std_v - 4.0) * 4.5)
        else:
            prosody_score = _clamp_score(86.5 - (std_v - 7.0) * 9.0)
    else:
        prosody_score = 40.0

    total_score = round(
        0.22 * boundary_score
        + 0.16 * continuity_score
        + 0.24 * snr_and_spike_score
        + 0.16 * opening_purity_score
        + 0.12 * pause_floor_score
        + 0.10 * prosody_score,
        2,
    )
    return {
        "total_score": total_score,
        "scores": {
            "boundary_score": boundary_score,
            "continuity_score": continuity_score,
            "snr_and_spike_score": snr_and_spike_score,
            "opening_purity_score": opening_purity_score,
            "pause_floor_score": pause_floor_score,
            "prosody_stability_score": prosody_score,
        },
        "head_pause_ms": round(head_pause_ms, 1),
        "tail_pause_ms": round(tail_pause_ms, 1),
        "edge_start_db": round(edge_start_db, 2),
        "edge_end_db": round(edge_end_db, 2),
        "snr_db": round(snr_db, 2),
        "p10_snr_db": round(p10_snr_db, 2),
        "opening_snr_db": round(opening_snr_db, 2),
        "pause_floor_db": round(pause_floor_db, 2),
        "speech_ratio": round(speech_ratio, 3),
        "isolated_fragment_count": isolated_count,
    }


def _overlap_ratio(a_start: int, a_end: int, b_start: int, b_end: int) -> float:
    inter = max(0, min(a_end, b_end) - max(a_start, b_start))
    denom = max(1, min(a_end - a_start, b_end - b_start))
    return inter / float(denom)


def _export_candidate_clip(
    clean_wav: Path,
    dest_wav: Path,
    *,
    start_sec: float,
    end_sec: float,
    fade_in_ms: float,
    fade_out_ms: float,
    target_lufs: float,
    target_tp: float,
) -> dict[str, Any]:
    """Slice candidate clip, apply 15/25ms micro-fades, normalize to -16 LUFS, and verify edges."""
    assert_safe_output_path(dest_wav)
    ensure_safe_dir(dest_wav.parent)
    safe_dest = assert_safe_output_path(dest_wav)
    dur = max(0.1, end_sec - start_sec)
    fade_in_s = min(fade_in_ms / 1000.0, dur * 0.25)
    fade_out_s = min(fade_out_ms / 1000.0, dur * 0.25)
    fade_out_start = max(0.0, dur - fade_out_s)

    raw_slice = safe_dest.with_suffix(".tmp_slice.wav")
    assert_safe_output_path(raw_slice)
    try:
        run_ffmpeg(
            [
                "-y",
                "-ss",
                f"{start_sec:.4f}",
                "-t",
                f"{dur:.4f}",
                "-i",
                safe_media_arg(clean_wav),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "1",
                str(raw_slice),
            ]
        )
        post_fades = [
            f"afade=t=in:st=0:d={fade_in_s:.4f}",
            f"afade=t=out:st={fade_out_start:.4f}:d={fade_out_s:.4f}",
        ]
        ln_info = apply_loudnorm(
            raw_slice,
            safe_dest,
            target_i=target_lufs,
            target_tp=target_tp,
            post_filters=post_fades,
            sample_rate=44100,
            channels=1,
        )
    finally:
        if raw_slice.exists() and not raw_slice.is_symlink():
            raw_slice.unlink()

    actual_dur, peak_db, _ = measure_peak_and_rms_db(safe_dest)
    sr, samples = read_wav_mono(safe_dest)
    edge_frames = compute_frame_rms_db(samples, sr, frame_ms=10.0)
    head_10ms = round(edge_frames[0], 2) if edge_frames else -90.0
    tail_10ms = round(edge_frames[-1], 2) if edge_frames else -90.0
    return {
        "duration_sec": round(actual_dur, 4),
        "file_size_bytes": safe_dest.stat().st_size,
        "peak_db": round(peak_db, 2),
        "measured_lufs": ln_info.get("measured_lufs"),
        "measured_true_peak_dbtp": ln_info.get("measured_true_peak_dbtp"),
        "fade_head_rms_db": head_10ms,
        "fade_tail_rms_db": tail_10ms,
    }


def process_and_select_vocals(
    vocals_wav: Path,
    vocals_dir: Path,
    *,
    bgm_wav: Path | None = None,
    already_ai_enhanced: bool = False,
    target_sec: float = 15.0,
    min_sec: float | None = None,
    max_sec: float | None = None,
    max_candidates: int = 3,
    target_lufs: float = -16.0,
    target_tp: float = -1.5,
    fade_in_ms: float = 15.0,
    fade_out_ms: float = 25.0,
) -> dict[str, Any]:
    """Run full local vocal cleanup, -16 LUFS loudnorm, pause snapping, and Top-N export."""
    safe_vocals_dir = ensure_safe_dir(vocals_dir)
    candidates_dir = ensure_safe_dir(safe_vocals_dir / "candidates")

    # Clean ONLY tool-generated candidate files matching our exact naming pattern (never user files).
    for old_cand in candidates_dir.iterdir():
        if not old_cand.is_symlink() and old_cand.is_file() and _OWNED_CANDIDATE_RE.fullmatch(old_cand.name):
            old_cand.unlink()

    # Measure per-channel max(|sample|) pre-loudnorm so full-scale or single-channel stereo
    # hard clipping cannot hide behind mono downmix or loudnorm attenuation.
    raw_src_sr, raw_src_max_abs = read_wav_max_abs_per_sample(vocals_wav)
    if len(raw_src_max_abs) == 0 or raw_src_sr <= 0:
        raise MediaToolError(f"输入人声音轨为空（0 采样点）: {vocals_wav}")

    clean_wav = assert_safe_output_path(safe_vocals_dir / "vocals_clean.wav", root=safe_vocals_dir)
    denoise_meta = choose_adaptive_afftdn_filter(vocals_wav, already_ai_enhanced=already_ai_enhanced)
    loudnorm_meta = apply_loudnorm(
        vocals_wav,
        clean_wav,
        target_i=target_lufs,
        target_tp=target_tp,
        pre_filters=denoise_meta["filters"],
        sample_rate=44100,
        channels=1,
    )

    sr, v_samples = read_wav_mono(clean_wav)
    vocal_db = compute_frame_rms_db(v_samples, sr, frame_ms=FRAME_MS)
    n_frames = len(vocal_db)
    if n_frames == 0 or len(v_samples) == 0:
        raise MediaToolError(f"提纯后人声音轨为空（0 采样点），无法执行干声精选: {clean_wav}")
    total_sec = n_frames * FRAME_MS / 1000.0

    bgm_db: list[float] | None = None
    if bgm_wav is not None and bgm_wav.is_file():
        b_sr, b_samples = read_wav_mono(bgm_wav)
        bgm_db = compute_frame_rms_db(b_samples, b_sr, frame_ms=FRAME_MS)

    p10_db = quantile(vocal_db, 0.10) if vocal_db else -70.0
    pause_thresh_db = max(-52.0, min(-34.0, p10_db + 6.0))
    pauses = _detect_pause_intervals(vocal_db, pause_thresh_db)

    # Determine elastic sentence bounds: default [target_sec, target_sec + 6.0] (15-21s)
    eff_min = float(min_sec) if min_sec is not None else float(target_sec)
    eff_max = float(max_sec) if max_sec is not None else max(eff_min + 2.0, float(target_sec) + 6.0)
    if total_sec < eff_min:
        eff_min = max(1.0, total_sec * 0.75)
        eff_max = max(eff_min, total_sec)

    min_frames = max(1, int(round(eff_min * 1000.0 / FRAME_MS)))
    max_frames = max(min_frames, int(round(eff_max * 1000.0 / FRAME_MS)))

    # Cut points are quietest frames inside each >=100ms pause plus track start/end.
    cut_points: list[int] = [0]
    for p_start, p_end in pauses:
        quietest = min(range(p_start, p_end), key=lambda idx: vocal_db[idx])
        if quietest not in cut_points:
            cut_points.append(quietest)
    if n_frames not in cut_points:
        cut_points.append(n_frames)
    cut_points.sort()

    scored_raw: list[tuple[int, int, bool, dict[str, Any]]] = []
    for i, s_idx in enumerate(cut_points):
        for e_idx in cut_points[i + 1 :]:
            span = e_idx - s_idx
            if span < min_frames:
                continue
            if span > max_frames:
                break
            metrics = _score_window(
                s_idx, e_idx, vocal_db, bgm_db, pause_thresh_db, p10_db, boundary_snapped=True
            )
            scored_raw.append((s_idx, e_idx, True, metrics))

    snap_fallback_reason: str | None = None
    if not scored_raw:
        snap_fallback_reason = (
            "原片在目标时长区间内缺少足够 >=100ms 内部气口停顿，已回退至滑动窗评分。"
        )
        win_frames = min(n_frames, max(min_frames, int(round(target_sec * 1000.0 / FRAME_MS))))
        step_frames = max(1, int(round(500.0 / FRAME_MS)))
        starts = list(range(0, max(1, n_frames - win_frames + 1), step_frames))
        if not starts:
            starts = [0]
        for s_idx in starts:
            e_idx = min(n_frames, s_idx + win_frames)
            metrics = _score_window(
                s_idx, e_idx, vocal_db, bgm_db, pause_thresh_db, p10_db, boundary_snapped=False
            )
            scored_raw.append((s_idx, e_idx, False, metrics))

    scored_raw.sort(key=lambda item: item[3]["total_score"], reverse=True)

    # Greedy non-overlapping Top-N selection (<15% overlap).
    chosen: list[tuple[int, int, bool, dict[str, Any]]] = []
    for item in scored_raw:
        s_idx, e_idx, _, _ = item
        if all(_overlap_ratio(s_idx, e_idx, cs, ce) < 0.15 for cs, ce, _, _ in chosen):
            chosen.append(item)
            if len(chosen) >= max(1, max_candidates):
                break

    candidates: list[VocalCandidate] = []
    best_15s_path = assert_safe_output_path(safe_vocals_dir / "vocals_best_15s.wav", root=safe_vocals_dir)

    for rank, (s_idx, e_idx, snapped, metrics) in enumerate(chosen, start=1):
        start_sec = round(s_idx * FRAME_MS / 1000.0, 3)
        end_sec = round(e_idx * FRAME_MS / 1000.0, 3)
        cand_name = f"cand_{rank:02d}_{int(round(start_sec * 10)):04d}ds_{int(round(end_sec * 10)):04d}ds.wav"
        cand_path = assert_safe_output_path(candidates_dir / cand_name, root=safe_vocals_dir)
        exported = _export_candidate_clip(
            clean_wav,
            cand_path,
            start_sec=start_sec,
            end_sec=end_sec,
            fade_in_ms=fade_in_ms,
            fade_out_ms=fade_out_ms,
            target_lufs=target_lufs,
            target_tp=target_tp,
        )
        src_peak_db, src_clipped_ratio = measure_source_clipping(
            raw_src_max_abs,
            raw_src_sr,
            start_sec=start_sec,
            end_sec=end_sec,
        )
        readiness = build_clone_readiness_check(
            duration_sec=exported["duration_sec"],
            file_size_bytes=exported["file_size_bytes"],
            peak_db=exported["peak_db"],
            source_peak_db=src_peak_db,
            source_clipped_ratio=src_clipped_ratio,
        )
        candidate = VocalCandidate(
            rank=rank,
            path=str(cand_path),
            start_sec=start_sec,
            end_sec=end_sec,
            duration_sec=exported["duration_sec"],
            boundary_snapped=snapped,
            total_score=metrics["total_score"],
            scores=metrics["scores"],
            head_pause_ms=metrics["head_pause_ms"],
            tail_pause_ms=metrics["tail_pause_ms"],
            edge_start_db=metrics["edge_start_db"],
            edge_end_db=metrics["edge_end_db"],
            snr_db=metrics["snr_db"],
            p10_snr_db=metrics["p10_snr_db"],
            opening_snr_db=metrics["opening_snr_db"],
            pause_floor_db=metrics["pause_floor_db"],
            speech_ratio=metrics["speech_ratio"],
            isolated_fragment_count=metrics["isolated_fragment_count"],
            fade_in_ms=fade_in_ms,
            fade_out_ms=fade_out_ms,
            measured_lufs=exported["measured_lufs"],
            measured_true_peak_dbtp=exported["measured_true_peak_dbtp"],
            fade_head_rms_db=exported["fade_head_rms_db"],
            fade_tail_rms_db=exported["fade_tail_rms_db"],
            clone_readiness_check=readiness,
        )
        candidates.append(candidate)
        if rank == 1:
            safe_copy_file(cand_path, best_15s_path, root=safe_vocals_dir)

    clean_lufs = measure_loudness_ebur128(clean_wav, target_i=target_lufs, target_tp=target_tp)
    speech_segments_sec = [
        {
            "start_sec": round(s * FRAME_MS / 1000.0, 3),
            "end_sec": round(e * FRAME_MS / 1000.0, 3),
        }
        for s, e in _detect_speech_segments(vocal_db, pause_thresh_db)
    ]

    return {
        "vocals_clean_path": str(clean_wav),
        "vocals_best_15s_path": str(best_15s_path) if candidates else None,
        "denoise": denoise_meta,
        "loudnorm": {
            **loudnorm_meta,
            "verified_lufs": clean_lufs.get("input_i"),
            "verified_true_peak_dbtp": clean_lufs.get("input_tp"),
        },
        "pause_detection": {
            "frame_ms": FRAME_MS,
            "pause_threshold_db": round(pause_thresh_db, 2),
            "pause_count": len(pauses),
            "snap_fallback_reason": snap_fallback_reason,
            "target_range_sec": [round(eff_min, 2), round(eff_max, 2)],
        },
        "speech_segments": speech_segments_sec,
        "candidates": [c.to_dict() for c in candidates],
        "clone_readiness_check": (
            candidates[0].clone_readiness_check
            if candidates
            else build_clone_readiness_check(duration_sec=0.0, file_size_bytes=0, peak_db=-90.0)
        ),
    }
