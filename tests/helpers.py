"""Synthetic FFmpeg & pure-math audio/video fixtures (zero copyrighted media)."""

from __future__ import annotations

import array
import math
import subprocess
import wave
from pathlib import Path

from vytal_breakdown.media import require_executable


def write_stereo_wav(
    dest: Path,
    left: list[float],
    right: list[float],
    *,
    sample_rate: int = 44100,
) -> Path:
    """Write normalized [-1, 1] stereo PCM samples to a 16-bit WAV file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = min(len(left), len(right))
    interleaved = array.array("h")
    for i in range(n):
        lv = max(-1.0, min(1.0, left[i]))
        rv = max(-1.0, min(1.0, right[i]))
        interleaved.append(int(lv * 32767.0))
        interleaved.append(int(rv * 32767.0))
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(interleaved.tobytes())
    return dest


def write_mono_wav(dest: Path, samples: list[float], *, sample_rate: int = 44100) -> Path:
    """Write normalized [-1, 1] mono PCM samples to a 16-bit WAV file."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    pcm = array.array("h", (int(max(-1.0, min(1.0, v)) * 32767.0) for v in samples))
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return dest


def make_synthetic_narration_with_bgm_wav(
    dest: Path,
    *,
    num_sentences: int = 12,
    sentence_sec: float = 2.0,
    pause_sec: float = 0.35,
    sample_rate: int = 22050,
    include_bgm_side: bool = True,
) -> Path:
    """Synthesize center-panned speech phrases separated by clean pauses + stereo-side BGM."""
    sent_n = int(round(sentence_sec * sample_rate))
    pause_n = int(round(pause_sec * sample_rate))
    left: list[float] = []
    right: list[float] = []
    two_pi = 2.0 * math.pi

    # Leading quiet pause
    for _ in range(pause_n):
        left.append(0.0)
        right.append(0.0)

    t_idx = pause_n
    for s_i in range(num_sentences):
        base_f = 185.0 + (s_i % 4) * 22.0
        for i in range(sent_n):
            t = t_idx / float(sample_rate)
            # Smooth speech envelope (syllable-like amplitude modulation)
            env = 0.72 + 0.25 * math.sin(two_pi * 3.2 * (i / float(sample_rate)))
            if i < 400:
                env *= i / 400.0
            elif i > sent_n - 400:
                env *= (sent_n - i) / 400.0
            voice = 0.32 * env * (
                0.65 * math.sin(two_pi * base_f * t)
                + 0.25 * math.sin(two_pi * base_f * 2.0 * t)
                + 0.10 * math.sin(two_pi * base_f * 3.0 * t)
            )
            bgm = 0.0
            if include_bgm_side:
                chord_f = 329.63 if (s_i % 2 == 0) else 392.00
                bgm = 0.05 * math.sin(two_pi * chord_f * t)
            left.append(voice + bgm)
            right.append(voice - bgm)
            t_idx += 1

        for _ in range(pause_n):
            t = t_idx / float(sample_rate)
            bgm = 0.015 * math.sin(two_pi * 261.63 * t) if include_bgm_side else 0.0
            left.append(bgm)
            right.append(-bgm)
            t_idx += 1

    return write_stereo_wav(dest, left, right, sample_rate=sample_rate)


def make_melody_wav(
    dest: Path,
    midi_notes: list[int],
    *,
    note_sec: float = 0.5,
    lead_silence_sec: float = 0.0,
    noise_level: float = 0.0,
    sample_rate: int = 22050,
    add_mid_silence_break: bool = False,
) -> Path:
    """Synthesize a clean multi-note pitched melody for Chroma/z-score/break tests."""
    two_pi = 2.0 * math.pi
    samples: list[float] = [0.0] * int(round(lead_silence_sec * sample_rate))
    note_n = int(round(note_sec * sample_rate))

    for n_idx, midi in enumerate(midi_notes):
        if add_mid_silence_break and n_idx == len(midi_notes) // 2:
            samples.extend([0.0] * int(round(0.45 * sample_rate)))
        freq = 440.0 * (2.0 ** ((midi - 69) / 12.0))
        for i in range(note_n):
            t = i / float(sample_rate)
            # Percussive envelope to produce clear rhythmic onsets
            env = math.exp(-3.5 * t / max(0.1, note_sec))
            if i < 150:
                env *= i / 150.0
            val = 0.45 * env * (
                0.7 * math.sin(two_pi * freq * t)
                + 0.2 * math.sin(two_pi * freq * 2.0 * t)
                + 0.1 * math.sin(two_pi * freq * 3.0 * t)
            )
            if noise_level > 0.0:
                # Deterministic pseudo-noise (zero RNG flakiness)
                pseudo = math.sin((len(samples) + 1) * 12.9898) * 43758.5453
                val += noise_level * ((pseudo - math.floor(pseudo)) * 2.0 - 1.0)
            samples.append(val)

    return write_mono_wav(dest, samples, sample_rate=sample_rate)


def _choose_test_video_encoder(ffmpeg: str) -> str:
    """Prefer libx264 when available, falling back to LGPL built-in mpeg4."""
    proc = subprocess.run(
        [ffmpeg, "-hide_banner", "-encoders"],
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    if proc.returncode == 0 and "libx264" in (proc.stdout or ""):
        return "libx264"
    return "mpeg4"


def make_multiscene_test_video(dest_mp4: Path, audio_wav: Path) -> Path:
    """Create a 3-scene color-coded MP4 with clear hard cuts via system ffmpeg (GPL/LGPL compatible)."""
    ffmpeg = require_executable("ffmpeg")
    video_encoder = _choose_test_video_encoder(ffmpeg)
    dest_mp4.parent.mkdir(parents=True, exist_ok=True)
    # 3 distinct 3-second scenes (0-3s cool blue, 3-6s warm orange, 6-9s forest green)
    # with subtle hue/scroll motion so motion MAD > 0 while cuts produce large spikes.
    filter_complex = (
        "color=c=0x183888:s=320x180:d=3:r=25,"
        "hue=h='t*12',drawbox=x=40:y=50:w=50:h=50:color=0x88CCFF:t=fill[v0];"
        "color=c=0xE87A24:s=320x180:d=3:r=25,"
        "hue=h='t*12',drawbox=x=140:y=80:w=55:h=55:color=0xFFF0B0:t=fill[v1];"
        "color=c=0x206838:s=320x180:d=3:r=25,"
        "hue=h='t*12',drawbox=x=210:y=40:w=60:h=60:color=0xA0F0B0:t=fill[v2];"
        "[v0][v1][v2]concat=n=3:v=1:a=0[vout]"
    )
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-nostdin",
        "-y",
        "-filter_complex",
        filter_complex,
        "-i",
        str(audio_wav),
        "-map",
        "[vout]",
        "-map",
        "0:a:0",
        "-shortest",
        "-c:v",
        video_encoder,
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "128k",
        str(dest_mp4),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"合成测试 MP4 失败: {proc.stderr}")
    return dest_mp4
