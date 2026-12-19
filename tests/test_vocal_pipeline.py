"""End-to-end synthetic vocal separation, adaptive afftdn, -16 LUFS, 20ms snapping, and Top-3 scoring tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from tests.helpers import make_synthetic_narration_with_bgm_wav
from vytal_breakdown.media import compute_frame_rms_db, read_wav_mono
from vytal_breakdown.separation import separate_stems
from vytal_breakdown.vocal_selector import process_and_select_vocals


class TestVocalPipeline(unittest.TestCase):
    def test_end_to_end_separation_loudnorm_snapping_top3_and_microfades(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # ~38 seconds total (16 sentences x 2.0s + pauses) -> plenty of room for 3 non-overlapping 9-12s clips
            src_wav = make_synthetic_narration_with_bgm_wav(
                tmp_dir / "source.wav",
                num_sentences=16,
                sentence_sec=2.0,
                pause_sec=0.35,
                include_bgm_side=True,
            )
            sep = separate_stems(src_wav, tmp_dir / "02_stems", engine="ffmpeg_dsp")
            self.assertEqual(sep.engine, "ffmpeg_dsp")
            self.assertEqual(sep.quality_tier, "fallback_dsp")
            self.assertFalse(sep.is_ai_separation)
            self.assertTrue(Path(sep.vocals_path).is_file())
            self.assertTrue(Path(sep.bgm_path).is_file())

            result = process_and_select_vocals(
                Path(sep.vocals_path),
                tmp_dir / "03_vocals",
                bgm_wav=Path(sep.bgm_path),
                target_sec=9.0,
                min_sec=8.0,
                max_sec=11.5,
                max_candidates=3,
                fade_in_ms=15.0,
                fade_out_ms=25.0,
            )

            # Adaptive denoise & -16 LUFS loudnorm verification
            self.assertIn("profile", result["denoise"])
            verified_lufs = result["loudnorm"]["verified_lufs"]
            self.assertIsNotNone(verified_lufs)
            self.assertAlmostEqual(float(verified_lufs), -16.0, delta=2.2)

            # Top-3 non-overlapping candidates + fixed vocals_best_15s.wav
            cands = result["candidates"]
            self.assertEqual(len(cands), 3, f"Expected 3 non-overlapping clips, got {len(cands)}")
            best_path = Path(result["vocals_best_15s_path"])
            self.assertTrue(best_path.is_file())
            self.assertEqual(best_path.name, "vocals_best_15s.wav")

            for idx, cand in enumerate(cands, start=1):
                self.assertEqual(cand["rank"], idx)
                self.assertTrue(Path(cand["path"]).is_file())
                self.assertTrue(cand["boundary_snapped"], f"Candidate #{idx} should snap to pauses")
                self.assertGreaterEqual(cand["duration_sec"], 7.9)
                self.assertLessEqual(cand["duration_sec"], 11.7)
                self.assertGreaterEqual(cand["head_pause_ms"], 100.0)
                self.assertGreaterEqual(cand["tail_pause_ms"], 100.0)
                self.assertLessEqual(cand["edge_start_db"], -35.0)
                self.assertLessEqual(cand["edge_end_db"], -35.0)
                # All 6 scoring dimensions present
                self.assertEqual(
                    set(cand["scores"].keys()),
                    {
                        "boundary_score",
                        "continuity_score",
                        "snr_and_spike_score",
                        "opening_purity_score",
                        "pause_floor_score",
                        "prosody_stability_score",
                    },
                )
                # Measured clip LUFS near -16 LUFS
                self.assertIsNotNone(cand["measured_lufs"])
                self.assertAlmostEqual(float(cand["measured_lufs"]), -16.0, delta=2.2)
                # 15ms/25ms fade-in/out produces quiet head & tail 10ms frames compared to active body
                sr, clip_samples = read_wav_mono(Path(cand["path"]))
                body_frames = compute_frame_rms_db(clip_samples, sr, frame_ms=20.0)
                mid_peak_db = max(body_frames)
                self.assertLess(cand["fade_head_rms_db"], mid_peak_db - 12.0)
                self.assertLess(cand["fade_tail_rms_db"], mid_peak_db - 12.0)
                # Compliance hard lock
                self.assertFalse(cand["clone_readiness_check"]["auto_cloned"])
                self.assertTrue(cand["clone_readiness_check"]["requires_legal_consent"])
                self.assertTrue(cand["clone_readiness_check"]["technical_ready"])

            # Verify pairwise non-overlap (<15%)
            for i in range(len(cands)):
                for j in range(i + 1, len(cands)):
                    a, b = cands[i], cands[j]
                    inter = max(0.0, min(a["end_sec"], b["end_sec"]) - max(a["start_sec"], b["start_sec"]))
                    denom = min(a["duration_sec"], b["duration_sec"])
                    self.assertLess(inter / denom, 0.15)


if __name__ == "__main__":
    unittest.main()
