"""Pure-NumPy (with L0 stdlib fallback) 12-bin Chroma FFT verification, BPM, and music breaks."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from .media import (
    MediaToolError,
    compute_backend_name,
    compute_frame_rms_db,
    decode_audio_mono_float,
    quantile,
)

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - exercised in pure-stdlib L0 runs
    np = None  # type: ignore[assignment]

AUDIO_EXTENSIONS = {".wav", ".mp3", ".m4a", ".flac", ".aac", ".ogg", ".opus", ".mp4"}
PITCH_CLASSES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def _extract_chroma_numpy(
    samples: Any,
    sr: int,
    *,
    n_fft: int = 2048,
    hop: int = 1024,
) -> tuple[Any, list[float], float]:
    """Compute (12 x T) L2-normalized Chroma matrix, onset envelope, and spectral centroid."""
    n = len(samples)
    if n < n_fft:
        padded = np.zeros(n_fft, dtype=np.float32)
        padded[:n] = samples
        samples = padded
        n = n_fft
    n_frames = 1 + (n - n_fft) // hop
    indices = np.arange(n_fft)[None, :] + (np.arange(n_frames) * hop)[:, None]
    frames = samples[indices]
    window = np.hanning(n_fft).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * window[None, :], axis=1))
    power = spec * spec

    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)
    valid = (freqs >= 65.0) & (freqs <= 4186.0)
    proj = np.zeros((freqs.shape[0], 12), dtype=np.float32)
    valid_freqs = freqs[valid]
    midi = 69.0 + 12.0 * np.log2(valid_freqs / 440.0)
    bins = np.rint(midi).astype(np.int32) % 12
    valid_idx = np.nonzero(valid)[0]
    for f_i, p_cls in zip(valid_idx, bins):
        proj[f_i, p_cls] = 1.0

    chroma_t = power @ proj  # (T, 12)
    norms = np.linalg.norm(chroma_t, axis=1, keepdims=True)
    chroma_norm = np.where(norms > 1e-9, chroma_t / np.maximum(norms, 1e-9), 0.0).T  # (12, T)

    # Onset flux from positive spectral magnitude differences
    mag_diff = np.maximum(0.0, np.diff(spec, axis=0, prepend=spec[:1]))
    onset_env = np.mean(mag_diff, axis=1)
    max_o = float(np.max(onset_env)) if onset_env.size else 0.0
    if max_o > 1e-9:
        onset_env = onset_env / max_o

    spec_sum = np.sum(spec, axis=1)
    centroid_frames = np.where(spec_sum > 1e-9, (spec @ freqs) / np.maximum(spec_sum, 1e-9), 0.0)
    active_c = centroid_frames[spec_sum > 1e-4]
    centroid_hz = float(np.mean(active_c)) if active_c.size else 0.0

    return chroma_norm.astype(np.float32), [float(x) for x in onset_env], centroid_hz


def _goertzel_power(frame: list[float], coeff: float) -> float:
    s0 = 0.0
    s1 = 0.0
    s2 = 0.0
    for x in frame:
        s0 = x + coeff * s1 - s2
        s2 = s1
        s1 = s0
    return max(0.0, s1 * s1 + s2 * s2 - coeff * s1 * s2)


def _extract_chroma_stdlib(
    samples: Any,
    sr: int,
    *,
    n_fft: int = 1024,
    hop: int = 1024,
) -> tuple[list[list[float]], list[float], float]:
    """Pure-stdlib L0 Goertzel chroma filterbank across C2..C8 (65Hz..4186Hz)."""
    n = len(samples)
    if n < n_fft:
        buf = list(samples) + [0.0] * (n_fft - n)
    else:
        buf = list(samples)
        n = len(buf)

    # Precompute Goertzel coefficients for MIDI 36 (C2 ~65.4Hz) to MIDI 108 (C8 ~4186.0Hz)
    nyquist = float(sr) * 0.49
    note_specs: list[tuple[int, float, float]] = []
    for midi in range(36, 109):
        freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        if freq >= nyquist:
            continue
        omega = 2.0 * math.pi * freq / float(sr)
        note_specs.append((midi % 12, 2.0 * math.cos(omega), freq))

    window = [0.5 - 0.5 * math.cos(2.0 * math.pi * i / (n_fft - 1)) for i in range(n_fft)]
    n_frames = max(1, 1 + (len(buf) - n_fft) // hop)
    chroma_cols: list[list[float]] = []
    energies: list[float] = []
    weighted_freq_sum = 0.0
    total_power_sum = 0.0

    for f_idx in range(n_frames):
        offset = f_idx * hop
        frame = [buf[offset + i] * window[i] for i in range(n_fft)]
        bins = [0.0] * 12
        frame_energy = 0.0
        for p_cls, coeff, freq in note_specs:
            pw = _goertzel_power(frame, coeff)
            bins[p_cls] += pw
            frame_energy += pw
            weighted_freq_sum += pw * freq
            total_power_sum += pw
        norm = math.sqrt(sum(v * v for v in bins))
        if norm > 1e-9:
            bins = [v / norm for v in bins]
        chroma_cols.append(bins)
        energies.append(math.sqrt(frame_energy))

    onset_env: list[float] = []
    prev = 0.0
    for e in energies:
        onset_env.append(max(0.0, e - prev))
        prev = e
    max_o = max(onset_env, default=0.0)
    if max_o > 1e-9:
        onset_env = [v / max_o for v in onset_env]

    centroid_hz = weighted_freq_sum / total_power_sum if total_power_sum > 1e-9 else 0.0
    # Transpose to 12 x T
    chroma_mat = [[chroma_cols[t][c] for t in range(n_frames)] for c in range(12)]
    return chroma_mat, onset_env, centroid_hz


def _estimate_bpm(onset_env: list[float], frame_rate_hz: float) -> float:
    """Estimate tempo in [60, 180] BPM via autocorrelation of onset envelope."""
    n = len(onset_env)
    if n < 16 or frame_rate_hz <= 0:
        return 0.0
    mean_v = sum(onset_env) / n
    centered = [v - mean_v for v in onset_env]
    denom = sum(v * v for v in centered)
    if denom <= 1e-9:
        return 0.0

    min_lag = max(1, int(math.ceil(frame_rate_hz * 60.0 / 180.0)))
    max_lag = min(n - 1, int(math.floor(frame_rate_hz * 60.0 / 60.0)))
    if min_lag >= max_lag:
        return 0.0

    best_lag = min_lag
    best_corr = -1.0
    for lag in range(min_lag, max_lag + 1):
        corr = sum(centered[i] * centered[i + lag] for i in range(n - lag)) / denom
        if corr > best_corr:
            best_corr = corr
            best_lag = lag
    return round(60.0 * frame_rate_hz / best_lag, 1) if best_corr > 0.08 else 0.0


def detect_music_breaks(
    samples: Any,
    sample_rate: int,
    *,
    frame_ms: float = 50.0,
) -> list[dict[str, Any]]:
    """Detect >=0.3s silence breaks (-50 dB) and 0.5-1.5s >=12 dB energy dips."""
    rms_db = compute_frame_rms_db(samples, sample_rate, frame_ms=frame_ms)
    n = len(rms_db)
    if n < 10:
        return []
    breaks: list[dict[str, Any]] = []
    min_silence_frames = max(1, int(round(300.0 / frame_ms)))

    # 1. Silence breaks (<= -50 dB for >= 0.3s)
    idx = 0
    while idx < n:
        if rms_db[idx] <= -50.0:
            start = idx
            while idx < n and rms_db[idx] <= -50.0:
                idx += 1
            if idx - start >= min_silence_frames:
                breaks.append(
                    {
                        "kind": "silence_break",
                        "start_sec": round(start * frame_ms / 1000.0, 3),
                        "end_sec": round(idx * frame_ms / 1000.0, 3),
                        "duration_sec": round((idx - start) * frame_ms / 1000.0, 3),
                        "min_db": round(min(rms_db[start:idx]), 2),
                    }
                )
        else:
            idx += 1

    # 2. Dynamic dips (0.5-1.5s >= 12 dB below surrounding 2s baseline)
    baseline_win = max(4, int(round(2000.0 / frame_ms)))
    min_dip_frames = max(2, int(round(500.0 / frame_ms)))
    max_dip_frames = max(min_dip_frames, int(round(1500.0 / frame_ms)))
    active_p75 = quantile([v for v in rms_db if v > -50.0], 0.75) if any(v > -50.0 for v in rms_db) else -30.0

    idx = 0
    while idx < n:
        left_ref = rms_db[max(0, idx - baseline_win) : idx]
        local_ref = quantile(left_ref, 0.75) if len(left_ref) >= 4 else active_p75
        if -50.0 < rms_db[idx] <= (local_ref - 12.0):
            start = idx
            while idx < n and -50.0 < rms_db[idx] <= (local_ref - 10.0):
                idx += 1
            span = idx - start
            if min_dip_frames <= span <= max_dip_frames:
                dip_min = min(rms_db[start:idx])
                breaks.append(
                    {
                        "kind": "dynamic_dip",
                        "start_sec": round(start * frame_ms / 1000.0, 3),
                        "end_sec": round(idx * frame_ms / 1000.0, 3),
                        "duration_sec": round(span * frame_ms / 1000.0, 3),
                        "drop_db": round(local_ref - dip_min, 2),
                    }
                )
        else:
            idx += 1

    breaks.sort(key=lambda item: item["start_sec"])
    return breaks


def extract_acoustic_profile(audio_path: Path, *, max_duration_sec: float = 90.0) -> dict[str, Any]:
    """Extract irreversible chroma summary, BPM, spectral centroid, and music breaks."""
    sr, samples = decode_audio_mono_float(audio_path, sample_rate=22050, max_duration_sec=max_duration_sec)
    hop = 1024
    if np is not None and isinstance(samples, np.ndarray):
        chroma, onset_env, centroid_hz = _extract_chroma_numpy(samples, sr, n_fft=2048, hop=hop)
        mean_chroma = [round(float(x), 4) for x in np.mean(chroma, axis=1)]
        frame_count = int(chroma.shape[1])
    else:
        chroma, onset_env, centroid_hz = _extract_chroma_stdlib(samples, sr, n_fft=1024, hop=hop)
        frame_count = len(chroma[0]) if chroma else 0
        mean_chroma = [
            round(sum(row) / max(1, frame_count), 4) for row in chroma
        ]

    frame_rate = sr / float(hop)
    bpm = _estimate_bpm(onset_env, frame_rate)
    rms_frames = compute_frame_rms_db(samples, sr, frame_ms=50.0)
    energy_db = round(quantile(rms_frames, 0.75), 2) if rms_frames else -90.0
    breaks = detect_music_breaks(samples, sr, frame_ms=50.0)
    dominant_pitch = PITCH_CLASSES[max(range(12), key=lambda i: mean_chroma[i])] if mean_chroma else "C"

    return {
        "backend": compute_backend_name(),
        "duration_analyzed_sec": round(len(samples) / float(sr), 3) if sr > 0 else 0.0,
        "chroma_frames": frame_count,
        "estimated_bpm": bpm,
        "spectral_centroid_hz": round(centroid_hz, 1),
        "energy_p75_db": energy_db,
        "dominant_pitch_class": dominant_pitch,
        "mean_chroma_12bin": mean_chroma,
        "music_breaks": breaks,
        "_chroma": chroma,
        "_onset_env": onset_env,
        "_frame_rate_hz": frame_rate,
    }


def _pearson_corr(a: list[float], b: list[float]) -> float:
    n = min(len(a), len(b))
    if n < 4:
        return 0.0
    a_s = a[:n]
    b_s = b[:n]
    ma = sum(a_s) / n
    mb = sum(b_s) / n
    num = sum((x - ma) * (y - mb) for x, y in zip(a_s, b_s))
    da = math.sqrt(sum((x - ma) ** 2 for x in a_s))
    db = math.sqrt(sum((y - mb) ** 2 for y in b_s))
    if da <= 1e-9 or db <= 1e-9:
        return 0.0
    return num / (da * db)


def _chroma_cross_match(
    ref_chroma: Any,
    cand_chroma: Any,
    ref_onset: list[float],
    cand_onset: list[float],
    frame_rate_hz: float,
) -> dict[str, Any]:
    """Compute best-offset Chroma cosine similarity, background z-score, and onset correlation."""
    use_np = np is not None and isinstance(ref_chroma, np.ndarray) and isinstance(cand_chroma, np.ndarray)
    if use_np:
        t_ref = ref_chroma.shape[1]
        t_cand = cand_chroma.shape[1]
    else:
        t_ref = len(ref_chroma[0]) if ref_chroma else 0
        t_cand = len(cand_chroma[0]) if cand_chroma else 0

    if t_ref < 4 or t_cand < 4:
        return {
            "chroma_similarity": 0.0,
            "z_score": 0.0,
            "onset_corr": 0.0,
            "best_offset_sec": 0.0,
            "verdict": "mismatch",
        }

    # Slide the shorter sequence across the longer sequence.
    swapped = False
    short_c, long_c = ref_chroma, cand_chroma
    short_o, long_o = ref_onset, cand_onset
    t_short, t_long = t_ref, t_cand
    if t_ref > t_cand:
        swapped = True
        short_c, long_c = cand_chroma, ref_chroma
        short_o, long_o = cand_onset, ref_onset
        t_short, t_long = t_cand, t_ref

    sims: list[tuple[int, float]] = []
    max_shift = t_long - t_short
    for shift in range(0, max_shift + 1):
        if use_np:
            seg = long_c[:, shift : shift + t_short]
            dot = np.sum(short_c * seg, axis=0)
            sim = float(np.mean(dot))
        else:
            acc = 0.0
            for t in range(t_short):
                col_dot = 0.0
                for c in range(12):
                    col_dot += short_c[c][t] * long_c[c][shift + t]
                acc += col_dot
            sim = acc / float(t_short)
        sims.append((shift, sim))

    best_shift, best_sim = max(sims, key=lambda pair: pair[1])

    # Build a robust background null distribution across offsets + circular pitch/time shifts
    # so equal-length tracks still produce meaningful z-scores.
    bg_scores: list[float] = [s for sh, s in sims if abs(sh - best_shift) >= 4]
    if len(bg_scores) < 12:
        step = max(2, t_short // 16)
        for roll in range(step, t_short, step):
            if use_np:
                rolled = np.roll(long_c[:, best_shift : best_shift + t_short], shift=roll, axis=1)
                bg_scores.append(float(np.mean(np.sum(short_c * rolled, axis=0))))
            else:
                acc = 0.0
                for t in range(t_short):
                    rt = (t + roll) % t_short
                    acc += sum(short_c[c][t] * long_c[c][best_shift + rt] for c in range(12))
                bg_scores.append(acc / float(t_short))
        # Add circular pitch transpositions (1..11 semitones) to penalize flat/constant tones
        for p_shift in range(1, 12):
            if use_np:
                rolled_p = np.roll(long_c[:, best_shift : best_shift + t_short], shift=p_shift, axis=0)
                bg_scores.append(float(np.mean(np.sum(short_c * rolled_p, axis=0))))
            else:
                acc = 0.0
                for t in range(t_short):
                    acc += sum(short_c[c][t] * long_c[(c + p_shift) % 12][best_shift + t] for c in range(12))
                bg_scores.append(acc / float(t_short))

    mean_bg = sum(bg_scores) / len(bg_scores) if bg_scores else 0.0
    var_bg = sum((v - mean_bg) ** 2 for v in bg_scores) / max(1, len(bg_scores))
    std_bg = math.sqrt(var_bg)
    z_score = (best_sim - mean_bg) / max(std_bg, 0.015)

    onset_corr = _pearson_corr(short_o, long_o[best_shift : best_shift + t_short])
    offset_sec = (best_shift / frame_rate_hz) * (-1.0 if swapped else 1.0)

    if (best_sim >= 0.72 and z_score >= 2.2) or (best_sim >= 0.85 and onset_corr >= 0.45 and z_score >= 1.5):
        verdict = "verified"
    elif best_sim >= 0.55 and z_score >= 1.3:
        verdict = "likely"
    else:
        verdict = "mismatch"

    return {
        "chroma_similarity": round(best_sim, 4),
        "z_score": round(z_score, 2),
        "onset_corr": round(onset_corr, 4),
        "best_offset_sec": round(offset_sec, 3),
        "verdict": verdict,
    }


def verify_audio_match(
    reference_path: Path,
    candidate_path: Path,
    *,
    max_duration_sec: float = 90.0,
) -> dict[str, Any]:
    """Compare two local audio tracks via 12-bin Chroma FFT cross-correlation."""
    ref = extract_acoustic_profile(reference_path, max_duration_sec=max_duration_sec)
    cand = extract_acoustic_profile(candidate_path, max_duration_sec=max_duration_sec)
    metrics = _chroma_cross_match(
        ref["_chroma"],
        cand["_chroma"],
        ref["_onset_env"],
        cand["_onset_env"],
        ref["_frame_rate_hz"],
    )
    return {
        "reference": str(reference_path),
        "candidate": str(candidate_path),
        "backend": ref["backend"],
        "reference_bpm": ref["estimated_bpm"],
        "candidate_bpm": cand["estimated_bpm"],
        **metrics,
    }


def match_local_library(
    reference_path: Path,
    library_dir: Path,
    *,
    top_k: int = 5,
    max_duration_sec: float = 90.0,
) -> dict[str, Any]:
    """Offline acoustic matching against a user-owned local royalty-free / licensed BGM directory."""
    if not library_dir.is_dir():
        raise MediaToolError(f"本地曲库目录不存在或不是目录: {library_dir}")
    ref = extract_acoustic_profile(reference_path, max_duration_sec=max_duration_sec)
    files = sorted(
        p for p in library_dir.rglob("*") if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )
    matches: list[dict[str, Any]] = []
    for audio_file in files:
        if audio_file.resolve() == reference_path.resolve():
            continue
        try:
            cand = extract_acoustic_profile(audio_file, max_duration_sec=max_duration_sec)
            m = _chroma_cross_match(
                ref["_chroma"],
                cand["_chroma"],
                ref["_onset_env"],
                cand["_onset_env"],
                ref["_frame_rate_hz"],
            )
            matches.append(
                {
                    "file": str(audio_file),
                    "filename": audio_file.name,
                    "candidate_bpm": cand["estimated_bpm"],
                    **m,
                }
            )
        except Exception as exc:  # pragma: no cover - defensive skip of corrupt files
            matches.append({"file": str(audio_file), "filename": audio_file.name, "error": str(exc)})

    valid_matches = [m for m in matches if "chroma_similarity" in m]
    valid_matches.sort(
        key=lambda item: (item["verdict"] == "verified", item["chroma_similarity"], item["z_score"]),
        reverse=True,
    )
    return {
        "library_dir": str(library_dir),
        "backend": ref["backend"],
        "scanned_count": len(files),
        "matches": valid_matches[: max(1, top_k)],
    }
