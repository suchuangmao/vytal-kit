"""Visual physics probe, --ephemeral zero-retention, --reuse, and CLI E2E tests."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from tests.helpers import (
    make_melody_wav,
    make_multiscene_test_video,
    make_synthetic_narration_with_bgm_wav,
)
from vytal_breakdown.cli import main as cli_main
from vytal_breakdown.config import BreakdownConfig
from vytal_breakdown.pipeline import run_breakdown, run_doctor
from vytal_breakdown.visual_probe import probe_visual_physics


class TestVisualAndE2E(unittest.TestCase):
    def test_doctor_reports_tools_engines_and_compliance(self) -> None:
        info = run_doctor()
        self.assertEqual(info["package"], "vytal-kit")
        self.assertEqual(info["schema_version"], "1.0.0")
        self.assertIn("vytal-kit", info["cli_commands"])
        self.assertTrue(info["system_tools"]["ffmpeg"]["available"])
        self.assertTrue(info["system_tools"]["ffprobe"]["available"])
        self.assertTrue(info["separation_engines"]["ffmpeg_dsp"]["available"])
        self.assertTrue(info["byok_status"]["secrets_redacted"])
        self.assertFalse(info["compliance"]["auto_cloned_allowed"])
        self.assertTrue(info["compliance"]["zero_bundled_gpl_lgpl_nc"])

    def test_visual_probe_detects_cuts_palette_brightness_and_keyframes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            audio = make_synthetic_narration_with_bgm_wav(
                tmp_dir / "audio.wav", num_sentences=4, sentence_sec=2.0, pause_sec=0.3
            )
            video = make_multiscene_test_video(tmp_dir / "scenes.mp4", audio)

            vis = probe_visual_physics(video, frames_dir=tmp_dir / "frames", keyframes=3)
            self.assertTrue(vis["has_video"])
            self.assertGreaterEqual(vis["scene_cut_count"], 2, f"Expected >=2 cuts: {vis['scene_cuts']}")
            self.assertEqual(len(vis["keyframes"]), 3)
            for kf in vis["keyframes"]:
                self.assertTrue(Path(kf["path"]).is_file())
            self.assertGreaterEqual(len(vis["dominant_colors"]), 3)
            self.assertIn(vis["brightness_distribution"]["bucket"], {"dark", "balanced", "bright"})
            self.assertGreater(vis["motion"]["mad5_mean"], 0.0)

    def test_full_breakdown_reuse_and_ephemeral_zero_retention(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            audio = make_synthetic_narration_with_bgm_wav(
                tmp_dir / "audio.wav", num_sentences=4, sentence_sec=2.0, pause_sec=0.3
            )
            video = make_multiscene_test_video(tmp_dir / "demo.mp4", audio)
            state_dir = tmp_dir / "state"

            # 1) Full breakdown with persisted outputs
            out_persist = tmp_dir / "out_persist"
            rep = run_breakdown(
                video,
                out_persist,
                config=BreakdownConfig(
                    vocal_target_sec=5.5,
                    vocal_min_sec=5.0,
                    vocal_max_sec=7.5,
                    vocal_candidates=2,
                    keyframes=3,
                ),
                accept_compliance_terms=True,
                state_dir=state_dir,
            )
            self.assertTrue(Path(rep["report_json_path"]).is_file())
            self.assertTrue(Path(rep["report_md_path"]).is_file())
            self.assertTrue(Path(rep["vocals"]["vocals_best_15s_path"]).is_file())
            self.assertEqual(rep["bgm"]["audio_downloads_performed"], 0)
            self.assertEqual(rep["bgm"]["byok_recognition"]["status"], "disabled_by_default")
            # Verify side-channel BGM did not phase-cancel to silence on mono downmix
            self.assertGreater(rep["bgm"]["acoustic_profile"]["energy_p75_db"], -35.0)
            self.assertGreaterEqual(rep["visual"]["scene_cut_count"], 2)
            self.assertIn("av_sync_hit_rate", rep["av_timeline"])

            # 2) --reuse skips separation and reuses existing stems
            rep_reuse = run_breakdown(
                video,
                out_persist,
                config=BreakdownConfig(
                    vocal_target_sec=5.5,
                    vocal_min_sec=5.0,
                    vocal_max_sec=7.5,
                    vocal_candidates=2,
                    reuse=True,
                ),
                accept_compliance_terms=True,
                state_dir=state_dir,
            )
            self.assertTrue(rep_reuse["separation"]["reused"])

            # 3) --ephemeral mode leaves ONLY report.json and report.md (zero retained media)
            out_eph = tmp_dir / "out_ephemeral"
            rc = cli_main(
                [
                    "breakdown",
                    str(video),
                    "-o",
                    str(out_eph),
                    "--vocal-clip-sec",
                    "5.5",
                    "--vocal-min-sec",
                    "5.0",
                    "--vocal-max-sec",
                    "7.5",
                    "--ephemeral",
                    "--accept-compliance-terms",
                    "--state-dir",
                    str(state_dir),
                    "--json",
                ]
            )
            self.assertEqual(rc, 0)
            retained = sorted(p.name for p in out_eph.rglob("*") if p.is_file())
            self.assertEqual(retained, ["report.json", "report.md"])
            loaded = json.loads((out_eph / "report.json").read_text(encoding="utf-8"))
            self.assertTrue(loaded["ephemeral"])
            self.assertEqual(loaded["vocals"]["vocals_best_15s_path"], "<ephemeral_purged>")

    def test_all_cli_subcommands_smoke(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            state_dir = tmp_dir / "state"
            audio = make_synthetic_narration_with_bgm_wav(
                tmp_dir / "audio.wav", num_sentences=4, sentence_sec=2.0, pause_sec=0.3
            )
            video = make_multiscene_test_video(tmp_dir / "demo.mp4", audio)
            mel = make_melody_wav(tmp_dir / "mel_ref.wav", [60, 64, 67, 72, 69, 65, 62, 67], note_sec=0.35)
            lib_dir = tmp_dir / "lib"
            lib_dir.mkdir()
            mel_cand = make_melody_wav(lib_dir / "mel_cand.wav", [60, 64, 67, 72, 69, 65, 62, 67], note_sec=0.35)

            self.assertEqual(cli_main(["doctor", "--json"]), 0)
            self.assertEqual(cli_main(["compliance-info", "--json"]), 0)
            sep_out = tmp_dir / "sep"
            self.assertEqual(
                cli_main(
                    [
                        "separate",
                        str(video),
                        "-o",
                        str(sep_out),
                        "--engine",
                        "ffmpeg_dsp",
                        "--accept-compliance-terms",
                        "--state-dir",
                        str(state_dir),
                        "--json",
                    ]
                ),
                0,
            )
            self.assertEqual(
                cli_main(
                    [
                        "select-vocals",
                        str(sep_out / "02_stems" / "vocals.wav"),
                        "-b",
                        str(sep_out / "02_stems" / "bgm.wav"),
                        "-o",
                        str(tmp_dir / "voc"),
                        "--vocal-clip-sec",
                        "5.5",
                        "--vocal-min-sec",
                        "5.0",
                        "--vocal-max-sec",
                        "7.5",
                        "--state-dir",
                        str(state_dir),
                        "--json",
                    ]
                ),
                0,
            )
            self.assertEqual(
                cli_main(
                    [
                        "verify-match",
                        str(mel),
                        str(mel_cand),
                        "--state-dir",
                        str(state_dir),
                        "--json",
                    ]
                ),
                0,
            )
            self.assertEqual(
                cli_main(
                    [
                        "match-library",
                        str(mel),
                        "--library-dir",
                        str(lib_dir),
                        "--state-dir",
                        str(state_dir),
                        "--json",
                    ]
                ),
                0,
            )
            self.assertEqual(
                cli_main(
                    [
                        "probe-visual",
                        str(video),
                        "--keyframes",
                        "2",
                        "-o",
                        str(tmp_dir / "kf"),
                        "--state-dir",
                        str(state_dir),
                        "--json",
                    ]
                ),
                0,
            )


if __name__ == "__main__":
    unittest.main()
