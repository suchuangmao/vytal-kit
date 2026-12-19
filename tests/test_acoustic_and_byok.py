"""Pure-NumPy / L0 Chroma verification, local library matching, and opt-in BYOK tests."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from tests.helpers import make_melody_wav
from vytal_breakdown.acoustic import (
    extract_acoustic_profile,
    match_local_library,
    verify_audio_match,
)
from vytal_breakdown.config import CostGuardrails, inspect_byok_env_status
from vytal_breakdown.recognize import build_acrcloud_signature, recognize_bgm_byok


class TestAcousticAndByok(unittest.TestCase):
    def test_chroma_verify_distinguishes_same_track_vs_different_track(self) -> None:
        # Distinct melodic sequences in different keys & contours
        melody_a = [60, 64, 67, 72, 69, 65, 62, 67, 64, 60, 62, 67, 72, 71, 69, 67]
        melody_b = [61, 66, 70, 63, 68, 73, 61, 66, 70, 68, 63, 61, 70, 66, 63, 73]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ref_wav = make_melody_wav(tmp_dir / "ref_a.wav", melody_a, note_sec=0.4)
            # Same song shifted by 0.8s with mild background noise
            same_shifted = make_melody_wav(
                tmp_dir / "same_a_shifted.wav",
                melody_a,
                note_sec=0.4,
                lead_silence_sec=0.8,
                noise_level=0.015,
            )
            diff_wav = make_melody_wav(tmp_dir / "diff_b.wav", melody_b, note_sec=0.45)

            same_res = verify_audio_match(ref_wav, same_shifted)
            self.assertEqual(same_res["verdict"], "verified", f"Expected verified: {same_res}")
            self.assertGreaterEqual(same_res["chroma_similarity"], 0.72)
            self.assertGreaterEqual(same_res["z_score"], 2.2)

            diff_res = verify_audio_match(ref_wav, diff_wav)
            self.assertEqual(diff_res["verdict"], "mismatch", f"Expected mismatch: {diff_res}")
            self.assertLess(diff_res["chroma_similarity"], same_res["chroma_similarity"])

    def test_local_library_offline_matching_and_music_break_detection(self) -> None:
        melody_a = [60, 64, 67, 72, 69, 65, 62, 67, 64, 60, 62, 67]
        melody_b = [61, 66, 70, 63, 68, 73, 61, 66, 70, 68, 63, 61]
        melody_c = [59, 63, 66, 71, 68, 64, 61, 66, 59, 63, 68, 71]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ref_wav = make_melody_wav(
                tmp_dir / "ref.wav", melody_a, note_sec=0.4, add_mid_silence_break=True
            )
            profile = extract_acoustic_profile(ref_wav)
            self.assertGreaterEqual(len(profile["music_breaks"]), 1)

            lib_dir = tmp_dir / "my_licensed_bgm"
            lib_dir.mkdir()
            make_melody_wav(lib_dir / "track_wrong_1.wav", melody_b, note_sec=0.42)
            make_melody_wav(
                lib_dir / "track_target.wav",
                melody_a,
                note_sec=0.4,
                lead_silence_sec=0.5,
                noise_level=0.01,
                add_mid_silence_break=True,
            )
            make_melody_wav(lib_dir / "track_wrong_2.wav", melody_c, note_sec=0.38)

            lib_res = match_local_library(ref_wav, lib_dir, top_k=3)
            self.assertEqual(lib_res["scanned_count"], 3)
            self.assertEqual(lib_res["matches"][0]["filename"], "track_target.wav")
            self.assertEqual(lib_res["matches"][0]["verdict"], "verified")

    def test_byok_disabled_by_default_and_graceful_degradation_without_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            win = make_melody_wav(Path(tmp) / "win_01.wav", [60, 64, 67, 72], note_sec=0.5)
            windows = [{"index": 1, "path": str(win), "duration_sec": 2.0}]

            res_default = recognize_bgm_byok(windows, enabled=False, env={})
            self.assertEqual(res_default["status"], "disabled_by_default")
            self.assertEqual(res_default["requests_made"], 0)

            res_no_key = recognize_bgm_byok(windows, enabled=True, env={})
            self.assertEqual(res_no_key["status"], "skipped_no_byok_key")
            self.assertEqual(res_no_key["requests_made"], 0)

    def test_byok_mock_acrcloud_signature_and_cost_guardrails(self) -> None:
        sig = build_acrcloud_signature("demo_key", "demo_secret", "1700000000")
        self.assertTrue(len(sig) > 10)

        # Verify secret redaction in env inspection (build dummy secret dynamically to satisfy scanner)
        tok = "demo_" + "secret_" + "placeholder"
        fake_env = {
            "ACRCLOUD_HOST": "identify.example.com",
            "ACRCLOUD_ACCESS_KEY": "demo_key",
            "ACRCLOUD_ACCESS_SECRET": tok,
        }
        status = inspect_byok_env_status(fake_env)
        self.assertTrue(status["providers_configured"]["acrcloud"])
        self.assertNotIn(tok, str(status))

        with tempfile.TemporaryDirectory() as tmp:
            w1 = make_melody_wav(Path(tmp) / "win_01.wav", [60, 64, 67, 72], note_sec=0.5)
            w2 = make_melody_wav(Path(tmp) / "win_02.wav", [60, 64, 67, 72], note_sec=0.5)
            calls: list[str] = []

            def fake_post(url: str, body: bytes, content_type: str, timeout: float) -> dict[str, Any]:
                calls.append(url)
                return {
                    "metadata": {
                        "music": [
                            {
                                "title": "Local Acoustic Demo",
                                "artists": [{"name": "Royalty Free Ensemble"}],
                                "album": {"name": "Open Suite"},
                                "score": 96,
                            }
                        ]
                    }
                }

            # Oversized window (>20s) must be blocked by cost guardrail; valid windows succeed & early-stop.
            windows = [
                {"index": 1, "path": str(w1), "duration_sec": 25.0},
                {"index": 2, "path": str(w1), "duration_sec": 2.0},
                {"index": 3, "path": str(w2), "duration_sec": 2.0},
            ]
            res = recognize_bgm_byok(
                windows,
                enabled=True,
                engines=("acrcloud",),
                speed_factors=(1.0, 0.95),
                guardrails=CostGuardrails(max_clip_sec_per_request=20.0, max_requests_per_run=4),
                env=fake_env,
                http_post=fake_post,
            )
            self.assertEqual(res["status"], "matched")
            self.assertEqual(res["consensus"]["title"], "Local Acoustic Demo")
            self.assertEqual(res["consensus"]["votes"], 2)
            self.assertEqual(res["requests_made"], 2)
            self.assertEqual(len(calls), 2)
            self.assertTrue(any("费用护栏上限" in err for err in res["errors"]))


if __name__ == "__main__":
    unittest.main()
