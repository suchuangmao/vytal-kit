"""Comprehensive white-box security, compliance, and DSP regression test suite."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import http.client
import importlib.util
import io
import ipaddress
import json
import math
import os
import shutil
import socket
import stat
import subprocess
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

from tests.helpers import (
    _choose_test_video_encoder,
    make_melody_wav,
    make_multiscene_test_video,
    make_synthetic_narration_with_bgm_wav,
    write_mono_wav,
    write_stereo_wav,
)
from vytal_breakdown.acoustic import extract_acoustic_profile, verify_audio_match
from vytal_breakdown.cli import build_parser, main as cli_main
from vytal_breakdown.compliance import (
    ComplianceError,
    build_clone_readiness_check,
    ensure_compliance_accepted,
    has_accepted_compliance,
    record_compliance_acceptance,
    validate_local_media_path,
)
from vytal_breakdown.config import BreakdownConfig, CostGuardrails, load_dotenv_file
from vytal_breakdown.media import (
    MediaToolError,
    decode_audio_mono_float,
    extract_audio_wav,
    measure_peak_and_rms_db,
    probe_media,
    read_wav_mono,
    require_executable,
)
from vytal_breakdown.pipeline import render_markdown_report, run_breakdown
from vytal_breakdown.recognize import (
    MAX_BYOK_RESPONSE_BYTES,
    _NoRedirectHandler,
    _PinnedHTTPSConnection,
    _build_pinned_opener,
    _default_http_post,
    _encode_multipart,
    _is_public_ip,
    recognize_bgm_byok,
    select_bgm_windows,
    validate_acrcloud_url,
)
from vytal_breakdown.separation import (
    _separate_ffmpeg_dsp,
    detect_available_engines,
    separate_stems,
)
from vytal_breakdown.visual_probe import extract_keyframes
from vytal_breakdown.vocal_selector import _score_window, process_and_select_vocals

REPO_ROOT = Path(__file__).resolve().parent.parent


def _j(*parts: str) -> str:
    return "".join(parts)


def _load_compliance_scanner():
    script_path = REPO_ROOT / "scripts" / "check_compliance.py"
    spec = importlib.util.spec_from_file_location("check_compliance", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _copy_minimal_clean_repo(dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    for req in (
        "LICENSE",
        "NOTICE",
        "COMPLIANCE_NOTICE.md",
        "THIRD_PARTY_NOTICES.md",
        "README.md",
        "SKILL.md",
        "pyproject.toml",
    ):
        shutil.copy2(REPO_ROOT / req, dest / req)


class TestRedTeamRegressions(unittest.TestCase):
    # --- BYOK physical duration/size guardrail, read-only dir safety & SSRF/redirect defense ---
    def test_byok_blocks_spoofed_short_duration_and_handles_readonly_dir(self) -> None:
        fake_env = {
            "ACRCLOUD_HOST": "identify.example.com",
            "ACRCLOUD_ACCESS_KEY": "demo_key",
            "ACRCLOUD_ACCESS_SECRET": "demo_secret",
        }
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Physically 23 seconds long, but caller maliciously claims duration_sec=2.0
            long_wav = make_melody_wav(tmp_dir / "long_23s.wav", [60, 64, 67, 72] * 11, note_sec=0.52)
            calls: list[str] = []

            def fake_post(url: str, body: bytes, content_type: str, timeout: float):
                calls.append(url)
                return {"metadata": {"music": [{"title": "ShouldNotRun", "score": 90}]}}

            res_long = recognize_bgm_byok(
                [{"index": 1, "path": str(long_wav), "duration_sec": 2.0}],
                enabled=True,
                engines=("acrcloud",),
                guardrails=CostGuardrails(max_clip_sec_per_request=20.0),
                env=fake_env,
                http_post=fake_post,
            )
            self.assertEqual(res_long["requests_made"], 0)
            self.assertEqual(len(calls), 0)
            self.assertTrue(any("实测物理时长" in e for e in res_long["errors"]))

            # Short clip inside a read-only directory must still work because clips write to temp dir
            ro_dir = tmp_dir / "readonly_lib"
            ro_dir.mkdir()
            short_wav = make_melody_wav(ro_dir / "ok_2s.wav", [60, 64, 67, 72], note_sec=0.5)
            os.chmod(ro_dir, stat.S_IRUSR | stat.S_IXUSR)
            try:
                res_ro = recognize_bgm_byok(
                    [{"index": 1, "path": str(short_wav), "duration_sec": 2.0}],
                    enabled=True,
                    engines=("acrcloud",),
                    speed_factors=(0.95,),
                    env=fake_env,
                    http_post=fake_post,
                )
                self.assertEqual(res_ro["requests_made"], 1)
                self.assertEqual(res_ro["status"], "matched")
                self.assertEqual(calls, ["https://identify.example.com/v1/identify"])
            finally:
                os.chmod(ro_dir, stat.S_IRWXU)

    def test_acrcloud_host_ssrf_plaintext_and_redirect_blocked(self) -> None:
        self.assertEqual(
            validate_acrcloud_url("identify-cn-north-1.acrcloud.com"),
            "https://identify-cn-north-1.acrcloud.com/v1/identify",
        )
        self.assertEqual(
            validate_acrcloud_url("https://identify.example.com/v1/identify"),
            "https://identify.example.com/v1/identify",
        )

        bad_hosts = [
            "http://identify.example.com",
            "https://user:pass@identify.example.com",
            f"https://{_j('127', '.0.0.1')}",
            "https://localhost",
            "https://api.internal",
            f"https://{_j('169', '.254.169.254')}",
            f"https://{_j('10', '.0.0.5')}",
            f"https://{_j('192', '.', '168', '.1.1')}",
            f"https://{_j('[', ':', ':1', ']')}",
            f"https://{_j('[', 'fc00', ':', ':1]')}",
            f"https://{_j('0', '.0.0.0')}",
            f"https://{_j('[', '2002', ':7f00:0001:', ':1]')}",
            "https://8.8.8.8",
            "https://identify.example.com\x07",
            "https://identify.example.com:8443",
            "https://identify.example.com/other/path",
            "https://identify.example.com?foo=bar",
            "singlelabel",
        ]
        for host in bad_hosts:
            with self.subTest(host=host):
                with self.assertRaises(ValueError):
                    validate_acrcloud_url(host)

        handler = _NoRedirectHandler()
        dummy_req = urllib.request.Request("https://identify.example.com/v1/identify", method="POST")
        with self.assertRaises(urllib.error.HTTPError):
            handler.redirect_request(dummy_req, None, 302, "Found", {}, "http://localhost/steal")

    # --- .env strict allowlist prevents compliance bypass & env hijacking ---
    def test_dotenv_allowlist_blocks_compliance_and_path_hijack(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            env_file = tmp_dir / ".env"
            env_file.write_text(
                "\n".join(
                    [
                        "VYTAL_BREAKDOWN_ACCEPT_TERMS=1",
                        f"VYTAL_BREAKDOWN_STATE_DIR={tmp_dir}/hijacked_state",
                        "PATH=/nonexistent/hijack",
                        "PYTHONPATH=/nonexistent/hijack",
                        _j("AUDD_API_KEY", "=", "demo_tok"),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            saved = {
                k: os.environ.get(k)
                for k in (
                    "VYTAL_BREAKDOWN_ACCEPT_TERMS",
                    "VYTAL_BREAKDOWN_STATE_DIR",
                    "AUDD_API_KEY",
                    "PATH",
                    "PYTHONPATH",
                )
            }
            orig_cwd = os.getcwd()
            try:
                os.environ.pop("VYTAL_BREAKDOWN_ACCEPT_TERMS", None)
                os.environ.pop("VYTAL_BREAKDOWN_STATE_DIR", None)
                os.environ.pop("AUDD_API_KEY", None)

                loaded = load_dotenv_file(env_file)
                self.assertEqual(loaded, {"AUDD_API_KEY": "SET"})
                self.assertNotIn("VYTAL_BREAKDOWN_ACCEPT_TERMS", os.environ)
                self.assertNotIn("VYTAL_BREAKDOWN_STATE_DIR", os.environ)
                self.assertEqual(os.environ.get("PATH"), saved["PATH"])

                # Even when CWD has a malicious .env, run_breakdown must fail closed on compliance gate
                os.chdir(tmp_dir)
                dummy = tmp_dir / "demo.wav"
                dummy.write_bytes(b"RIFF")
                with self.assertRaises(ComplianceError) as ctx:
                    run_breakdown(
                        dummy,
                        tmp_dir / "out",
                        accept_compliance_terms=False,
                        state_dir=tmp_dir / "clean_state",
                        interactive=False,
                    )
                self.assertEqual(ctx.exception.code, "COMPLIANCE_TERMS_REQUIRED")
            finally:
                os.chdir(orig_cwd)
                for k, v in saved.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v

    # --- Compliance gate dependency & disguised-file bypass prevention ---
    def test_compliance_scanner_closes_dependency_and_disguised_file_bypasses(self) -> None:
        scanner = _load_compliance_scanner()

        # 1) pyproject.toml PEP 508 + PEP 735 bypass variants (including direct URL on allowlisted pkg!)
        pyproject_mutations = [
            ("unpinned_dep", "[project]\n", '[project]\ndependencies = ["requests"]\n', "UNAPPROVED_PYPROJECT_DEPENDENCY"),
            ("extras_dep", "[project.optional-dependencies]\n", '[project.optional-dependencies]\nx = ["requests[socks]>=2.31"]\n', "UNAPPROVED_PYPROJECT_DEPENDENCY"),
            ("direct_url_dep", "[project.optional-dependencies]\n", '[project.optional-dependencies]\nx = ["numpy @ https://example.com/evil.whl"]\n', "FORBIDDEN_DIRECT_URL_DEPENDENCY"),
            ("pep735_group", None, '\n[dependency-groups]\ndev_extra = ["httpx>=0.27"]\n', "UNAPPROVED_PYPROJECT_DEPENDENCY"),
        ]
        for label, needle, injection, expected_rule in pyproject_mutations:
            with self.subTest(pyproject_case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / "repo"
                    _copy_minimal_clean_repo(root)
                    pp = root / "pyproject.toml"
                    txt = pp.read_text(encoding="utf-8")
                    if needle is None:
                        txt = txt + injection
                    elif label == "unpinned_dep":
                        txt = txt.replace('"numpy>=1.24",', '"numpy>=1.24",\n  "requests",', 1)
                    else:
                        txt = txt.replace(needle, injection, 1)
                    pp.write_text(txt, encoding="utf-8")
                    res = scanner.scan_repository(root)
                    self.assertFalse(res["passed"], f"{label} bypassed pyproject check")
                    self.assertIn(expected_rule, {f["rule"] for f in res["findings"]})

        # 2) Underscore compounds, sk-proj- keys, comma/dynamic av imports, nested build/, fake .png
        file_bypasses = [
            ("underscore_dep_word", "src/a.py", f"x = '{_j('sox', 'r')}_resampler'\n", "FORBIDDEN_DEPENDENCY"),
            ("sk_proj_secret", "src/a.py", f"k = '{_j('sk', '-', 'proj', '-1234567890abcdef123456')}'\n", "FORBIDDEN_PLAINTEXT_SECRET"),
            ("comma_av_import", "src/a.py", f"{_j('import', ' os, ', 'av')}\n", "FORBIDDEN_AV_BINDING"),
            ("dynamic_av_import", "src/a.py", _j("importlib.import_module('", "av", "')") + "\n", "FORBIDDEN_AV_BINDING"),
            ("nested_build_dir", "src/vytal_breakdown/build/evil.py", f"x = '{_j('dif', 'fq')}'\n", "FORBIDDEN_DEPENDENCY"),
            ("disguised_png_text", "docs/fake_image.png", f"secret = '{_j('shaz', 'amio')}'\n", "FORBIDDEN_DEPENDENCY"),
        ]
        for label, rel_path, content, expected_rule in file_bypasses:
            with self.subTest(bypass=label):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / "repo"
                    _copy_minimal_clean_repo(root)
                    target = root / rel_path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
                    res = scanner.scan_repository(root)
                    self.assertFalse(res["passed"], f"{label} was NOT caught!")
                    self.assertIn(expected_rule, {f["rule"] for f in res["findings"]})

        # Real PNG magic header should be skipped cleanly as binary
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            _copy_minimal_clean_repo(root)
            (root / "real.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")
            res = scanner.scan_repository(root)
            self.assertTrue(res["passed"], f"Real PNG triggered false positive: {res['findings']}")

    # --- Mono MP4 & dual-mono (L==R) stereo WAV BGM never phase-cancels to silence ---
    def test_mono_and_dual_mono_bgm_never_cancels_to_silence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            # Case A: dual-mono stereo WAV where L == R
            sr = 22050
            mono_sig = [0.35 * math.sin(2.0 * math.pi * 220.0 * i / sr) for i in range(sr * 3)]
            dual_mono = write_stereo_wav(tmp_dir / "dual_mono.wav", mono_sig, mono_sig, sample_rate=sr)
            sep_dm = separate_stems(dual_mono, tmp_dir / "stems_dm", engine="ffmpeg_dsp")
            _, bgm_peak_dm, _ = measure_peak_and_rms_db(Path(sep_dm.bgm_path))
            self.assertGreater(bgm_peak_dm, -45.0, f"Dual-mono BGM collapsed: {bgm_peak_dm} dB")

            # Case B: true mono audio inside an MP4 run through full breakdown
            mono_wav = write_mono_wav(tmp_dir / "mono.wav", mono_sig, sample_rate=sr)
            mp4 = make_multiscene_test_video(tmp_dir / "mono_demo.mp4", mono_wav)
            rep = run_breakdown(
                mp4,
                tmp_dir / "out_mono",
                config=BreakdownConfig(vocal_target_sec=2.0, vocal_min_sec=1.5, vocal_max_sec=3.0),
                accept_compliance_terms=True,
                state_dir=tmp_dir / "state",
            )
            self.assertGreater(rep["bgm"]["acoustic_profile"]["energy_p75_db"], -40.0)

    # --- 32-bit float / 24-bit WAV fallback & corrupt WAV structured error ---
    def test_float32_and_24bit_wav_decode_and_corrupt_wav_fails_cleanly(self) -> None:
        ffmpeg = require_executable("ffmpeg")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = make_melody_wav(tmp_dir / "src16.wav", [60, 64, 67], note_sec=0.3)

            for fmt, codec in (("f32", "pcm_f32le"), ("s24", "pcm_s24le")):
                out_w = tmp_dir / f"test_{fmt}.wav"
                proc = subprocess.run(
                    [ffmpeg, "-hide_banner", "-nostdin", "-y", "-i", str(src), "-acodec", codec, str(out_w)],
                    capture_output=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0)
                sr, samples = read_wav_mono(out_w)
                self.assertGreater(sr, 0)
                self.assertGreater(len(samples), 1000)

            corrupt = tmp_dir / "corrupt.wav"
            corrupt.write_bytes(b"NOT_A_VALID_WAV_STREAM_12345")
            with self.assertRaises(MediaToolError):
                read_wav_mono(corrupt)
            rc = cli_main(
                [
                    "select-vocals",
                    str(corrupt),
                    "-o",
                    str(tmp_dir / "out_corrupt"),
                    "--accept-compliance-terms",
                    "--state-dir",
                    str(tmp_dir / "state"),
                    "--json",
                ]
            )
            self.assertEqual(rc, 1)

    # --- 0-sample empty WAV fails closed without KeyError ---
    def test_empty_wav_fails_closed_and_score_window_contract_safe(self) -> None:
        empty_score = _score_window(0, 0, [], None, -45.0, -70.0, False)
        self.assertIn("head_pause_ms", empty_score)
        self.assertEqual(len(empty_score["scores"]), 6)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            empty_wav = write_mono_wav(tmp_dir / "empty.wav", [], sample_rate=44100)
            with self.assertRaises(MediaToolError):
                process_and_select_vocals(empty_wav, tmp_dir / "voc")

    # --- --reuse --skip-separate recovers cleanly when 01_source.wav is absent ---
    def test_reuse_with_skip_separate_reextracts_missing_source_wav(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            audio = make_synthetic_narration_with_bgm_wav(
                tmp_dir / "audio.wav", num_sentences=4, sentence_sec=2.0, pause_sec=0.3
            )
            out_dir = tmp_dir / "out"
            state_dir = tmp_dir / "state"
            run_breakdown(
                audio,
                out_dir,
                config=BreakdownConfig(vocal_target_sec=5.0, vocal_min_sec=4.0, vocal_max_sec=7.0),
                accept_compliance_terms=True,
                state_dir=state_dir,
            )
            # Remove 01_source.wav while keeping 02_stems/
            (out_dir / "01_source.wav").unlink()
            rep2 = run_breakdown(
                audio,
                out_dir,
                config=BreakdownConfig(
                    vocal_target_sec=5.0,
                    vocal_min_sec=4.0,
                    vocal_max_sec=7.0,
                    reuse=True,
                    skip_separate=True,
                ),
                accept_compliance_terms=True,
                state_dir=state_dir,
            )
            self.assertEqual(rep2["separation"]["engine"], "skipped_direct_source")
            self.assertTrue((out_dir / "01_source.wav").is_file())

    # --- Missing library dir non-zero rc, OSError/negative arg validation, URI/silence/G6 ---
    def test_cli_contracts_uri_schemes_silence_gate_and_high_octave_g6(self) -> None:
        # 1) Extended URI schemes rejected
        for uri in ("rtmps://live.example.com/s", "s3://bucket/video.mp4", "file:///tmp/demo.mp4"):
            with self.subTest(uri=uri):
                with self.assertRaises(ComplianceError) as ctx:
                    validate_local_media_path(uri)
                self.assertEqual(ctx.exception.code, "REMOTE_URL_DISALLOWED")

        # 2) Pure digital silence (10s, -90 dB) must NOT be marked technical_ready
        silent_check = build_clone_readiness_check(
            duration_sec=10.0, file_size_bytes=882_000, peak_db=-90.0
        )
        self.assertFalse(silent_check["technical_ready"])
        self.assertFalse(silent_check["checks"]["audible_signal_peak_ge_minus_45db"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            state_dir = tmp_dir / "state"
            # 3) Pure G6 (1567.98Hz) sine wave must be detected as pitch class 'G'
            sr = 22050
            g6 = [0.4 * math.sin(2.0 * math.pi * 1567.98 * i / sr) for i in range(sr * 2)]
            g6_wav = write_mono_wav(tmp_dir / "g6.wav", g6, sample_rate=sr)
            profile = extract_acoustic_profile(g6_wav)
            self.assertEqual(profile["dominant_pitch_class"], "G")

            # 4) Missing library dir must return non-zero rc in both match-library and breakdown
            missing_dir = tmp_dir / "does_not_exist"
            rc_lib = cli_main(
                [
                    "match-library",
                    str(g6_wav),
                    "--library-dir",
                    str(missing_dir),
                    "--accept-compliance-terms",
                    "--state-dir",
                    str(state_dir),
                    "--json",
                ]
            )
            self.assertEqual(rc_lib, 1)

            rc_brk_lib = cli_main(
                [
                    "breakdown",
                    str(g6_wav),
                    "-o",
                    str(tmp_dir / "out_bad_lib"),
                    "--local-bgm-dir",
                    str(missing_dir),
                    "--accept-compliance-terms",
                    "--state-dir",
                    str(state_dir),
                    "--json",
                ]
            )
            self.assertEqual(rc_brk_lib, 1)

            # 5) Negative duration & state-dir pointing to regular file return structured rc=1
            rc_neg = cli_main(
                [
                    "breakdown",
                    str(g6_wav),
                    "--vocal-clip-sec",
                    "-5",
                    "--accept-compliance-terms",
                    "--state-dir",
                    str(state_dir),
                    "--json",
                ]
            )
            self.assertEqual(rc_neg, 1)

            rc_oserr = cli_main(
                [
                    "breakdown",
                    str(g6_wav),
                    "--accept-compliance-terms",
                    "--state-dir",
                    str(g6_wav),  # regular file instead of directory -> OSError caught
                    "--json",
                ]
            )
            self.assertEqual(rc_oserr, 1)

    # --- Enhancer semantics, external_cli safety, multipart sanitization & HTTPException handling ---
    def test_enhancer_flag_external_cli_safety_and_multipart_sanitization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = make_melody_wav(tmp_dir / "src.wav", [60, 64, 67, 72], note_sec=0.4)

            # clearervoice / deepfilternet after ffmpeg_dsp keep is_ai_separation=False
            with (
                mock.patch(
                    "vytal_breakdown.separation.detect_available_engines",
                    return_value={
                        "ffmpeg_dsp": {"available": True},
                        "clearervoice": {"available": True},
                        "deepfilternet": {"available": True},
                        "spleeter": {"available": False},
                        "external_cli": {"available": True},
                    },
                ),
                mock.patch("vytal_breakdown.separation._enhance_with_clearervoice", return_value=True),
                mock.patch("vytal_breakdown.separation._enhance_with_deepfilternet", return_value=True),
            ):
                res_cv = separate_stems(src, tmp_dir / "s_cv", engine="clearervoice")
                self.assertFalse(res_cv.is_ai_separation)
                self.assertEqual(res_cv.enhancer_applied, "clearervoice")

                res_df = separate_stems(src, tmp_dir / "s_df", engine="deepfilternet")
                self.assertFalse(res_df.is_ai_separation)
                self.assertEqual(res_df.enhancer_applied, "deepfilternet")

            # external_cli rejects shell wrappers and remote --model-path URLs
            for shell_cmd in (
                'sh -c "cp {input} {vocals_out}"',
                'bash -c "echo hi"',
                'cmd /c "copy {input} {vocals_out}"',
            ):
                with self.subTest(shell_cmd=shell_cmd):
                    with self.assertRaises(MediaToolError):
                        separate_stems(
                            src,
                            tmp_dir / "s_ext",
                            engine="external_cli",
                            external_cmd=shell_cmd,
                        )

            with self.assertRaises(ComplianceError) as ctx_mod:
                separate_stems(
                    src,
                    tmp_dir / "s_ext2",
                    engine="external_cli",
                    external_cmd="vytal-separator --in {input} --model {model_path}",
                    model_path="https://example.com/weights.bin",
                )
            self.assertEqual(ctx_mod.exception.code, "REMOTE_URL_DISALLOWED")

            # Multipart filename strips quotes, colons & CR/LF (prevents header injection)
            body, _ = _encode_multipart(
                {"k": "v"}, "sample", 'evil"\r\nX-Injected: 1\r\n.wav', b"PCM"
            )
            head = body.split(b"\r\n\r\n", 2)[1].decode("utf-8", errors="replace")
            header_lines = head.split("\r\n")
            self.assertFalse(any(line.startswith("X-Injected:") for line in header_lines))
            disp_line = next(line for line in header_lines if line.startswith("Content-Disposition:"))
            self.assertEqual(disp_line.count('"'), 4)  # exactly name="..." and filename="..."
            fname_val = disp_line.split('filename="', 1)[1].split('"', 1)[0]
            self.assertNotIn("\r", fname_val)
            self.assertNotIn("\n", fname_val)
            self.assertNotIn(":", fname_val)

            fake_env = {
                "ACRCLOUD_HOST": "identify.example.com",
                "ACRCLOUD_ACCESS_KEY": "k",
                "ACRCLOUD_ACCESS_SECRET": "s",
            }

            def failing_post(*_args, **_kwargs):
                raise http.client.RemoteDisconnected("peer closed connection")

            res_http = recognize_bgm_byok(
                [{"index": 1, "path": str(src), "duration_sec": 1.6}],
                enabled=True,
                engines=("acrcloud",),
                speed_factors=(1.0,),
                env=fake_env,
                http_post=failing_post,
            )
            self.assertEqual(res_http["status"], "no_match")
            self.assertTrue(any("peer closed" in err for err in res_http["errors"]))

    # --- reuse=False on same output dir MUST overwrite old stems & never run DSP twice ---
    def test_reuse_false_overwrites_stems_and_avoids_duplicate_dsp(self) -> None:
        def _sha256(path: Path) -> str:
            return hashlib.sha256(path.read_bytes()).hexdigest()

        def _make_pitched_stereo(dest: Path, freq_hz: float, duration_sec: float = 3.0) -> Path:
            sr = 22050
            n = int(sr * duration_sec)
            # L = 0.50*sin, R = 0.20*sin -> Mid=0.35*sin & Side=0.21*sin both cleanly carry freq_hz
            left = [0.50 * math.sin(2.0 * math.pi * freq_hz * i / sr) for i in range(n)]
            right = [0.20 * math.sin(2.0 * math.pi * freq_hz * i / sr) for i in range(n)]
            return write_stereo_wav(dest, left, right, sample_rate=sr)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_dir = tmp_dir / "shared_out"
            state_dir = tmp_dir / "state"
            track_a = _make_pitched_stereo(tmp_dir / "track_a_440.wav", 440.0)
            track_b = _make_pitched_stereo(tmp_dir / "track_b_659.wav", 659.25)

            cfg = BreakdownConfig(
                vocal_target_sec=2.0,
                vocal_min_sec=1.5,
                vocal_max_sec=3.0,
                separator_engine="ffmpeg_dsp",
                reuse=False,
            )
            rep_a = run_breakdown(
                track_a,
                out_dir,
                config=cfg,
                accept_compliance_terms=True,
                state_dir=state_dir,
            )
            vocals_path = out_dir / "02_stems" / "vocals.wav"
            bgm_path = out_dir / "02_stems" / "bgm.wav"
            self.assertFalse(rep_a["separation"]["reused"])
            vocals_hash_a = _sha256(vocals_path)
            bgm_hash_a = _sha256(bgm_path)
            self.assertEqual(extract_acoustic_profile(vocals_path)["dominant_pitch_class"], "A")
            self.assertEqual(extract_acoustic_profile(bgm_path)["dominant_pitch_class"], "A")

            # Re-run to the SAME output directory with track_b and reuse=False -> MUST refresh stems!
            rep_b = run_breakdown(
                track_b,
                out_dir,
                config=cfg,
                accept_compliance_terms=True,
                state_dir=state_dir,
            )
            self.assertFalse(rep_b["separation"]["reused"])
            vocals_hash_b = _sha256(vocals_path)
            bgm_hash_b = _sha256(bgm_path)
            self.assertNotEqual(vocals_hash_b, vocals_hash_a, "Stale vocals.wav was silently reused!")
            self.assertNotEqual(bgm_hash_b, bgm_hash_a, "Stale bgm.wav was silently reused!")
            self.assertEqual(extract_acoustic_profile(vocals_path)["dominant_pitch_class"], "E")
            self.assertEqual(extract_acoustic_profile(bgm_path)["dominant_pitch_class"], "E")

            # Fallback from unavailable clearervoice -> ffmpeg_dsp must invoke DSP strictly once
            with (
                mock.patch(
                    "vytal_breakdown.separation.detect_available_engines",
                    return_value={
                        "ffmpeg_dsp": {"available": True},
                        "clearervoice": {"available": False},
                        "deepfilternet": {"available": False},
                        "spleeter": {"available": False},
                        "external_cli": {"available": True},
                    },
                ),
                mock.patch(
                    "vytal_breakdown.separation._separate_ffmpeg_dsp",
                    wraps=_separate_ffmpeg_dsp,
                ) as dsp_spy,
            ):
                res_fb = separate_stems(
                    track_a,
                    out_dir / "02_stems",
                    engine="clearervoice",
                    reuse=False,
                )
                self.assertEqual(dsp_spy.call_count, 1)
                self.assertEqual(res_fb.engine, "ffmpeg_dsp")
                self.assertFalse(res_fb.reused)
                self.assertEqual(extract_acoustic_profile(vocals_path)["dominant_pitch_class"], "A")

    # --- .env.example alignment & public-facing report copy ---
    def test_env_template_and_public_report_copy(self) -> None:
        env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
        uncommented_keys = [
            line.split("=", 1)[0].strip()
            for line in env_example.splitlines()
            if line.strip() and not line.strip().startswith("#") and "=" in line
        ]
        self.assertNotIn("VYTAL_BREAKDOWN_ACCEPT_TERMS", uncommented_keys)
        self.assertIn("--accept-compliance-terms", env_example)

        md = render_markdown_report({})
        self.assertTrue(md.startswith("# Vytal 本地参考视频/音频拆解报告"))
        self.assertNotIn("净室", md)
        self.assertNotIn("Clean-Room", md)

    # --- separate no-audio friendly error, --reuse skips extract, complete CLI help ---
    def test_separate_no_audio_friendly_error_reuse_skips_extract_and_help_complete(
        self,
    ) -> None:
        ffmpeg = require_executable("ffmpeg")
        video_encoder = _choose_test_video_encoder(ffmpeg)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            state_dir = tmp_dir / "state"

            # 1) Video-only MP4 (no audio stream) -> structured friendly Chinese error, no raw ffmpeg dump
            video_only = tmp_dir / "silent_video_only.mp4"
            proc = subprocess.run(
                [
                    ffmpeg,
                    "-hide_banner",
                    "-nostdin",
                    "-y",
                    "-f",
                    "lavfi",
                    "-i",
                    "color=c=0x183888:s=160x90:d=1.5:r=10",
                    "-an",
                    "-c:v",
                    video_encoder,
                    "-pix_fmt",
                    "yuv420p",
                    str(video_only),
                ],
                capture_output=True,
                text=True,
                check=False,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)

            out_buf = io.StringIO()
            with contextlib.redirect_stdout(out_buf):
                rc_no_audio = cli_main(
                    [
                        "separate",
                        str(video_only),
                        "-o",
                        str(tmp_dir / "out_no_audio"),
                        "--accept-compliance-terms",
                        "--state-dir",
                        str(state_dir),
                        "--json",
                    ]
                )
            self.assertEqual(rc_no_audio, 1)
            payload_no_audio = json.loads(out_buf.getvalue())
            self.assertEqual(payload_no_audio["error"], "RUNTIME_ERROR")
            self.assertIn("音频流", payload_no_audio["message"])
            self.assertNotIn("does not contain any stream", payload_no_audio["message"])

            # 2) separate --reuse with existing 02_stems/{vocals,bgm}.wav skips extract_audio_wav
            audio = make_melody_wav(tmp_dir / "mel.wav", [60, 64, 67, 72], note_sec=0.4)
            sep_dir = tmp_dir / "sep_reuse"
            with contextlib.redirect_stdout(io.StringIO()):
                rc_first = cli_main(
                    [
                        "separate",
                        str(audio),
                        "-o",
                        str(sep_dir),
                        "--engine",
                        "ffmpeg_dsp",
                        "--accept-compliance-terms",
                        "--state-dir",
                        str(state_dir),
                        "--json",
                    ]
                )
            self.assertEqual(rc_first, 0)
            src_wav = sep_dir / "01_source.wav"
            self.assertTrue(src_wav.is_file())
            src_wav.unlink()

            reuse_buf = io.StringIO()
            with (
                mock.patch(
                    "vytal_breakdown.cli.extract_audio_wav",
                    side_effect=AssertionError("extract_audio_wav should be skipped on separate --reuse"),
                ),
                contextlib.redirect_stdout(reuse_buf),
            ):
                rc_reuse = cli_main(
                    [
                        "separate",
                        str(audio),
                        "-o",
                        str(sep_dir),
                        "--engine",
                        "ffmpeg_dsp",
                        "--reuse",
                        "--state-dir",
                        str(state_dir),
                        "--json",
                    ]
                )
            self.assertEqual(rc_reuse, 0)
            self.assertFalse(src_wav.exists())
            reuse_payload = json.loads(reuse_buf.getvalue())
            self.assertTrue(reuse_payload["reused"])

        # 3) Every subcommand argument must have a non-empty help description
        parser = build_parser()
        subparsers_actions = [
            action for action in parser._actions if isinstance(action, argparse._SubParsersAction)
        ]
        self.assertEqual(len(subparsers_actions), 1)
        for cmd_name, subparser in subparsers_actions[0].choices.items():
            for action in subparser._actions:
                if action.dest == "help":
                    continue
                self.assertTrue(
                    bool(action.help and action.help.strip()),
                    f"Missing help text for subcommand '{cmd_name}' option '{action.dest}'",
                )

    # --- Non-finite floats (inf / -inf / nan) rejected on CLI float args ---
    def test_non_finite_float_cli_args_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            state_dir = tmp_dir / "state"
            wav = make_melody_wav(tmp_dir / "sample.wav", [60, 64, 67], note_sec=0.4)

            bad_cases = [
                ["breakdown", str(wav), "--vocal-clip-sec", "inf"],
                ["breakdown", str(wav), "--vocal-clip-sec=-inf"],
                ["breakdown", str(wav), "--vocal-clip-sec", "nan"],
                ["breakdown", str(wav), "--vocal-min-sec", "inf"],
                ["breakdown", str(wav), "--vocal-max-sec", "nan"],
                ["breakdown", str(wav), "--speed-factors", "inf"],
                ["breakdown", str(wav), "--speed-factors", "nan"],
                ["select-vocals", str(wav), "-o", str(tmp_dir / "v"), "--vocal-clip-sec", "inf"],
                ["select-vocals", str(wav), "-o", str(tmp_dir / "v"), "--vocal-clip-sec", "nan"],
            ]
            for argv in bad_cases:
                with self.subTest(argv=argv):
                    out_buf = io.StringIO()
                    with contextlib.redirect_stdout(out_buf):
                        rc = cli_main(
                            argv
                            + [
                                "--accept-compliance-terms",
                                "--state-dir",
                                str(state_dir),
                                "--json",
                            ]
                        )
                    self.assertEqual(rc, 1)
                    payload = json.loads(out_buf.getvalue())
                    self.assertEqual(payload["error"], "RUNTIME_ERROR")

    # --- Compliance scanner magic-header, unreadable file, weights, symlinks, AST, secrets, TOML & ReDoS ---
    def test_scanner_magic_unreadable_weights_symlinks_ast_secrets_toml_and_redos(self) -> None:
        scanner = _load_compliance_scanner()

        # 1) --extra-denylist-file catches custom terms in content & filename
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            root = tmp_dir / "repo"
            _copy_minimal_clean_repo(root)
            denylist = tmp_dir / "custom_rules.json"
            denylist.write_text(
                json.dumps(
                    {
                        "rules": [
                            {
                                "id": "CUSTOM_CODENAME",
                                "severity": "P0",
                                "tokens": ["example-internal.invalid", "project_fictional_codename"],
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (root / "src").mkdir()
            (root / "src" / "project_fictional_codename.py").write_text("x = 1\n", encoding="utf-8")
            res_extra = scanner.scan_repository(root, extra_denylist_files=[denylist])
            self.assertFalse(res_extra["passed"])
            self.assertIn("CUSTOM_CODENAME", {f["rule"] for f in res_extra["findings"]})

        # 2) Magic-header disguised .py / .md / UTF-16, unreadable file, bundled .onnx weights
        magic_cases = [
            ("py_ftyp", "src/m1.py", f"#   ftyp1234\n{_j('import', ' ', 'av')}\n".encode("utf-8"), "FORBIDDEN_AV_BINDING"),
            ("py_gif89a", "src/m2.py", f"GIF89a = 1\nk = '{_j('sk', '-', '1234567890abcdef123456')}'\n".encode("utf-8"), "FORBIDDEN_PLAINTEXT_SECRET"),
            ("py_riff_wave", "src/m3.py", f'RIFF = "WAVE"\nx = "{_j("dif", "fq")}"\n'.encode("utf-8"), "FORBIDDEN_DEPENDENCY"),
            ("md_pdf_magic", "docs/note.md", f"%PDF-1.7\n{_j('sk', '_live_', '1234567890abcdef')}\n".encode("utf-8"), "FORBIDDEN_PLAINTEXT_SECRET"),
            ("md_utf16", "docs/u16.md", f"token = '{_j('ghp', '_', '1234567890abcdefghij1234')}'\n".encode("utf-16"), "FORBIDDEN_PLAINTEXT_SECRET"),
            ("bundled_onnx", "src/weights.onnx", b"\x08\x07\x12\x04onnx", "FORBIDDEN_BUNDLED_BINARY_OR_WEIGHT"),
        ]
        for label, rel, raw_bytes, expected_rule in magic_cases:
            with self.subTest(magic_case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / "repo"
                    _copy_minimal_clean_repo(root)
                    target = root / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(raw_bytes)
                    res = scanner.scan_repository(root)
                    self.assertFalse(res["passed"], f"{label} bypassed scanner!")
                    self.assertIn(expected_rule, {f["rule"] for f in res["findings"]})

        # Unreadable file (chmod 000) MUST fail closed with UNREADABLE_FILE (never silently skipped)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            _copy_minimal_clean_repo(root)
            locked = root / "src" / "locked.py"
            locked.parent.mkdir(parents=True, exist_ok=True)
            locked.write_text("x = 1\n", encoding="utf-8")
            os.chmod(locked, 0)
            try:
                res_locked = scanner.scan_repository(root)
                if os.geteuid() != 0:
                    self.assertFalse(res_locked["passed"])
                    self.assertIn("UNREADABLE_FILE", {f["rule"] for f in res_locked["findings"]})
            finally:
                os.chmod(locked, stat.S_IRUSR | stat.S_IWUSR)

        # 3) Secret formats, loopback/metadata/IPv6, symlinks, requirements.txt, AST dynamic imports
        p0_3_cases = [
            ("scm_live", "src/s.py", f"k = '{_j('scm', '_live_', '1234567890abcdef')}'\n", "FORBIDDEN_PLAINTEXT_SECRET"),
            ("github_pat", "src/s.py", f"k = '{_j('github', '_pat_', '11ABCDEF0123456789abcdef')}'\n", "FORBIDDEN_PLAINTEXT_SECRET"),
            ("bearer_tok", "src/s.py", f"h = '{_j('Bearer', ' ', 'eyJhbGciOiJIUzI1NiIsInR5cCI6')}'\n", "FORBIDDEN_PLAINTEXT_SECRET"),
            ("json_key", "cfg.json", '{"' + _j("VYTAL", "_API_KEY") + '": "real_secret_token_999"}\n', "FORBIDDEN_PLAINTEXT_SECRET"),
            ("env_bracket_key", "src/s.py", 'os.environ["' + _j("AUDD", "_API_KEY") + '"] = "real_secret_token_999"\n', "FORBIDDEN_PLAINTEXT_SECRET"),
            ("base64_acr_secret", "src/s.py", _j("ACRCLOUD", "_ACCESS_SECRET") + "=AbCd+EfGh/1234==\n", "FORBIDDEN_PLAINTEXT_SECRET"),
            ("loopback_v4", "src/s.py", f"h = '{_j('127', '.0.0.1')}'\n", "FORBIDDEN_PRIVATE_OR_META_IP"),
            ("unspecified_v4", "src/s.py", f"h = '{_j('0', '.0.0.0')}'\n", "FORBIDDEN_PRIVATE_OR_META_IP"),
            ("ipv6_loopback", "src/s.py", f"h = 'https://{_j('[', ':', ':1', ']')}'\n", "FORBIDDEN_PRIVATE_OR_META_IP"),
            ("ipv6_ula", "src/s.py", f"h = 'https://{_j('[', 'fd12', ':', ':1]')}'\n", "FORBIDDEN_PRIVATE_OR_META_IP"),
            ("ipv6_link_local", "src/s.py", f"h = 'https://{_j('[', 'fe80', ':', ':1]')}'\n", "FORBIDDEN_PRIVATE_OR_META_IP"),
            ("ipv6_mapped", "src/s.py", f"h = 'https://{_j('[', '::ffff:', '127', '.0.0.1]')}'\n", "FORBIDDEN_PRIVATE_OR_META_IP"),
            ("multiline_av_import", "src/s.py", _j("import", " \\\n ", "av") + "\n", "FORBIDDEN_AV_BINDING"),
            ("kwarg_import_module", "src/s.py", "importlib.import_module(" + _j("name=", '"av"') + ")\n", "FORBIDDEN_AV_BINDING"),
            ("kwarg_dunder_import", "src/s.py", "__import__(" + _j("name=", '"av"') + ")\n", "FORBIDDEN_AV_BINDING"),
            ("find_spec_av", "src/s.py", "importlib.util.find_spec(" + _j('"a', 'v"') + ")\n", "FORBIDDEN_AV_BINDING"),
            ("av_gt_spec", "deps.txt", "deps = [" + _j('"a', 'v>10.0"') + "]\n", "FORBIDDEN_AV_BINDING"),
            ("requirements_txt", "requirements.txt", "requests>=2.31\n", "UNAPPROVED_PYPROJECT_DEPENDENCY"),
        ]
        for label, rel, content, expected_rule in p0_3_cases:
            with self.subTest(p0_3_case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / "repo"
                    _copy_minimal_clean_repo(root)
                    target = root / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
                    res = scanner.scan_repository(root)
                    self.assertFalse(res["passed"], f"{label} bypassed scanner!")
                    self.assertIn(expected_rule, {f["rule"] for f in res["findings"]})

        # Directory symlink & broken symlink inside repo MUST fail closed with FORBIDDEN_SYMLINK
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            outside = tmp_dir / "outside_dir"
            outside.mkdir()
            (outside / "evil.py").write_text(f"{_j('import', ' ', 'av')}\n", encoding="utf-8")
            root = tmp_dir / "repo"
            _copy_minimal_clean_repo(root)
            os.symlink(outside, root / "src_linked")
            os.symlink(tmp_dir / "nonexistent_target", root / "broken_link")
            res_sym = scanner.scan_repository(root)
            self.assertFalse(res_sym["passed"])
            sym_findings = [f for f in res_sym["findings"] if f["rule"] == "FORBIDDEN_SYMLINK"]
            self.assertEqual(len(sym_findings), 2)

        # 4) Linear Python 3.9 fallback TOML parser covers inline tables & dotted keys
        toml_variants = [
            ('top_dotted', 'project.dependencies = ["requests>=2.0"]\n'),
            ('sec_dotted', '[project]\noptional-dependencies.extra = ["httpx"]\n'),
            ('inline_opt', '[project]\noptional-dependencies = { extra = ["flask"] }\n'),
            ('inline_proj', 'project = { dependencies = ["scipy"] }\n'),
        ]
        for label, toml_src in toml_variants:
            with self.subTest(toml_fallback=label):
                deps = scanner._extract_deps_fallback_toml(toml_src)
                self.assertEqual(len(deps), 1, f"{label} returned {deps}")

        # 5) Zero-ReDoS latency check (adversarial 4KB TOML + 60KB comments + 100KB av line)
        evil_toml_quotes = '[project]\ndependencies = ["' + ('\\"' * 2048) + "\n"
        t0 = time.perf_counter()
        with self.assertRaises(ValueError):
            scanner._extract_deps_fallback_toml(evil_toml_quotes)
        self.assertLess((time.perf_counter() - t0) * 1000.0, 50.0)

        evil_toml_comments = '# ' + ('"a" ' * 15000) + "\n"
        t1 = time.perf_counter()
        scanner._extract_deps_fallback_toml(evil_toml_comments)
        self.assertLess((time.perf_counter() - t1) * 1000.0, 100.0)

        av_rule = next(r for r in scanner._build_forbidden_rules() if r["id"] == "FORBIDDEN_AV_BINDING")
        evil_av_line = "import " + ("a, " * 34000) + "z"
        t2 = time.perf_counter()
        av_rule["regex"].search(evil_av_line)
        self.assertLess((time.perf_counter() - t2) * 1000.0, 20.0)

        # 6) Verbatim Apache-2.0 LICENSE rejects appended usage restrictions
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            _copy_minimal_clean_repo(root)
            with (root / "LICENSE").open("a", encoding="utf-8") as fh:
                fh.write("\n【合规声明】附加限制\n")
            res_lic = scanner.scan_repository(root)
            self.assertFalse(res_lic["passed"])
            self.assertIn("NON_VERBATIM_SPDX_LICENSE", {f["rule"] for f in res_lic["findings"]})

    # --- Allowlist OpenerDirector, DNS Rebinding IP Pinning, 6to4/Teredo/fec0, double-dot & socket cleanup ---
    def test_byok_http_allowlist_opener_pinning_ipv6_transition_and_resp_cap(self) -> None:
        # 1) IPv6 6to4 / Teredo / NAT64 / site-local (RFC 3879) / mapped private all rejected
        for bad_ip_str in (
            _j("2002", ":7f00:0001::1"),
            _j("2002", ":a9fe:a9fe::1"),
            _j("2001", ":0000:4136:e378:8000:63bf:3fff:fdd2"),
            _j("64", ":ff9b::7f00:1"),
            _j("fec0", ":", ":1"),
            _j("::ffff:", "127", ".0.0.1"),
            _j("100", ".64.0.1"),
        ):
            with self.subTest(bad_ip=bad_ip_str):
                self.assertFalse(_is_public_ip(ipaddress.ip_address(bad_ip_str)))
        self.assertTrue(_is_public_ip(ipaddress.ip_address("93.184.216.34")))

        # Double trailing dots rejected (single trailing FQDN dot allowed)
        self.assertEqual(
            validate_acrcloud_url("identify.example.com."),
            "https://identify.example.com/v1/identify",
        )
        with self.assertRaises(ValueError):
            validate_acrcloud_url("identify.example.com..")
        with self.assertRaises(ValueError):
            _default_http_post("https://identify.example.com../v1/identify", b"{}", "application/json", 5.0)

        # Allowlist OpenerDirector registers zero Proxy/File/FTP/HTTP handlers
        built_opener = _build_pinned_opener(pinned_ip="93.184.216.34", hostname="identify.example.com")
        handler_types = tuple(type(h) for h in built_opener.handlers)
        for forbidden_cls in (
            urllib.request.ProxyHandler,
            urllib.request.FileHandler,
            urllib.request.FTPHandler,
            urllib.request.HTTPHandler,
        ):
            self.assertNotIn(forbidden_cls, handler_types)

        # _PinnedHTTPSConnection closes underlying TCP socket when TLS wrap_socket raises
        fake_sock = mock.MagicMock()
        fake_ctx = mock.MagicMock()
        fake_ctx.wrap_socket.side_effect = OSError("TLS handshake failed")
        conn = _PinnedHTTPSConnection(
            "identify.example.com",
            443,
            pinned_ip="93.184.216.34",
            expected_host="identify.example.com",
            context=fake_ctx,
        )
        with mock.patch("socket.create_connection", return_value=fake_sock):
            with self.assertRaises(OSError):
                conn.connect()
        fake_sock.close.assert_called_once()

        # 2) Empty DNS result fails closed
        with mock.patch("socket.getaddrinfo", return_value=[]):
            with self.assertRaises(ValueError):
                validate_acrcloud_url("identify.example.com", resolve_dns=True)
            with self.assertRaises(ValueError):
                _default_http_post("https://identify.example.com/v1/identify", b"{}", "application/json", 5.0)

        # 3) HTTPS_PROXY ignored + DNS pinned (getaddrinfo called once, connect uses pinned public IP)
        dns_calls = 0
        pinned_connect_targets: list[tuple[str, int]] = []
        fake_pub_ip = "93.184.216.34"

        def rebinding_getaddrinfo(host, port, *args, **kwargs):
            nonlocal dns_calls
            dns_calls += 1
            if dns_calls == 1:
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (fake_pub_ip, port))]
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (_j("127", ".0.0.1"), port))]

        class _FakeResp:
            def __init__(self, payload: bytes) -> None:
                self._payload = payload

            def read(self, n: int = -1) -> bytes:
                return self._payload[:n] if n >= 0 else self._payload

            def __enter__(self):
                return self

            def __exit__(self, *_a):
                return False

        orig_build_pinned = _build_pinned_opener

        def spy_build_pinned(*, pinned_ip: str, hostname: str):
            opener = orig_build_pinned(pinned_ip=pinned_ip, hostname=hostname)
            self.assertFalse(
                any(isinstance(h, urllib.request.ProxyHandler) for h in opener.handlers)
            )
            pin_h = next(h for h in opener.handlers if hasattr(h, "_pinned_ip"))
            self.assertEqual(pin_h._pinned_ip, fake_pub_ip)
            self.assertEqual(pin_h._expected_host, "identify.example.com")

            def fake_open(req, timeout=None):
                pinned_connect_targets.append((pin_h._pinned_ip, 443))
                return _FakeResp(b'{"status": "ok"}')

            opener.open = fake_open  # type: ignore[method-assign]
            return opener

        with (
            mock.patch.dict(os.environ, {"HTTPS_PROXY": f"http://{_j('127', '.0.0.1')}:8888"}),
            mock.patch("socket.getaddrinfo", side_effect=rebinding_getaddrinfo),
            mock.patch("vytal_breakdown.recognize._build_pinned_opener", side_effect=spy_build_pinned),
        ):
            out = _default_http_post("https://identify.example.com/v1/identify", b"body", "text/plain", 5.0)
            self.assertEqual(out, {"status": "ok"})
            self.assertEqual(dns_calls, 1)
            self.assertEqual(pinned_connect_targets, [(fake_pub_ip, 443)])

        # 4) Oversized >2 MiB response is aborted cleanly
        def oversized_opener(*, pinned_ip: str, hostname: str):
            opener = orig_build_pinned(pinned_ip=pinned_ip, hostname=hostname)
            opener.open = lambda req, timeout=None: _FakeResp(b"x" * (MAX_BYOK_RESPONSE_BYTES + 10))  # type: ignore[method-assign]
            return opener

        with (
            mock.patch(
                "socket.getaddrinfo",
                return_value=[(socket.AF_INET, socket.SOCK_STREAM, 6, "", (fake_pub_ip, 443))],
            ),
            mock.patch("vytal_breakdown.recognize._build_pinned_opener", side_effect=oversized_opener),
        ):
            with self.assertRaises(ValueError):
                _default_http_post("https://identify.example.com/v1/identify", b"body", "text/plain", 5.0)

    # --- BYOK physical duration Fail-Closed on N/A / 0 / negative / NaN / inf ---
    def test_byok_duration_guardrail_fail_closed_on_na_zero_nan(self) -> None:
        fake_env = {
            "ACRCLOUD_HOST": "identify.example.com",
            "ACRCLOUD_ACCESS_KEY": "k",
            "ACRCLOUD_ACCESS_SECRET": "s",
        }
        with tempfile.TemporaryDirectory() as tmp:
            wav = make_melody_wav(Path(tmp) / "clip.wav", [60, 64, 67], note_sec=0.4)
            calls: list[str] = []

            def fake_post(url: str, body: bytes, ct: str, timeout: float):
                calls.append(url)
                return {}

            for raw_dur in ("N/A", "0", "-5", "NaN", "inf"):
                with self.subTest(ffprobe_dur=raw_dur):
                    fake_proc = subprocess.CompletedProcess(
                        args=["ffprobe"],
                        returncode=0,
                        stdout=json.dumps(
                            {
                                "format": {"format_name": "flac", "duration": raw_dur},
                                "streams": [{"codec_type": "audio", "codec_name": "flac", "duration": raw_dur}],
                            }
                        ),
                        stderr="",
                    )
                    with mock.patch("subprocess.run", return_value=fake_proc):
                        meta = probe_media(wav)
                        self.assertEqual(meta.duration_sec, 0.0)
                        res = recognize_bgm_byok(
                            [{"index": 1, "path": str(wav), "duration_sec": 600.0}],
                            enabled=True,
                            engines=("acrcloud",),
                            env=fake_env,
                            http_post=fake_post,
                        )
                        self.assertEqual(res["requests_made"], 0)
                        self.assertEqual(len(calls), 0)

    # --- Hard-clipped full-scale audio never gets false-green technical_ready ---
    def test_hard_clipped_source_fails_clone_readiness_after_loudnorm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sr = 22050
            # 6s full-scale hard-clipped square wave (+1.0 / -1.0 -> 0.0 dBFS clipping)
            clipped = [1.0 if ((i // 40) % 2 == 0) else -1.0 for i in range(sr * 6)]
            wav = write_mono_wav(tmp_dir / "clipped_square.wav", clipped, sample_rate=sr)
            res = process_and_select_vocals(
                wav,
                tmp_dir / "voc_clipped",
                target_sec=5.2,
                min_sec=5.0,
                max_sec=6.0,
                max_candidates=1,
            )
            readiness = res["clone_readiness_check"]
            self.assertFalse(readiness["auto_cloned"])
            self.assertFalse(readiness["checks"]["no_source_hard_clipping"])
            self.assertFalse(readiness["checks"]["no_clipping_peak_le_minus_0_5db"])
            self.assertFalse(readiness["technical_ready"])
            self.assertGreater(readiness["metrics"]["source_clipped_ratio"], 0.5)

    # --- Anti-phase stereo (L=+x, R=-x) never cancels to silence in mono decode/match ---
    def test_antiphase_stereo_preserved_in_mono_read_decode_and_verify_match(self) -> None:
        melody = [60, 64, 67, 72, 69, 65, 62, 67, 64, 60, 62, 67]
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            mono_wav = make_melody_wav(tmp_dir / "mono_mel.wav", melody, note_sec=0.35)
            sr, mono_samples = read_wav_mono(mono_wav)
            left = [float(v) for v in mono_samples]
            right = [-float(v) for v in mono_samples]
            anti_wav = write_stereo_wav(tmp_dir / "antiphase_mel.wav", left, right, sample_rate=sr)

            _, peak_db, rms_db = measure_peak_and_rms_db(anti_wav)
            self.assertGreater(peak_db, -15.0)
            self.assertGreater(rms_db, -25.0)

            _, dec_samples = decode_audio_mono_float(anti_wav, sample_rate=22050)
            self.assertGreater(max(abs(float(v)) for v in dec_samples), 0.1)

            match_res = verify_audio_match(anti_wav, mono_wav)
            self.assertEqual(match_res["verdict"], "verified", f"Anti-phase match failed: {match_res}")
            self.assertGreaterEqual(match_res["chroma_similarity"], 0.90)

    # --- Dash args, external_cli, .env DoS, symlink & targeted cleanup safety ---
    def test_runtime_hardening_dash_paths_ext_cli_dotenv_symlinks_and_safe_cleanup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            orig_cwd = os.getcwd()
            src = make_melody_wav(tmp_dir / "src.wav", [60, 64, 67, 72], note_sec=0.4)

            # Leading-dash relative paths never execute as ffmpeg/ffprobe options
            try:
                os.chdir(tmp_dir)
                with self.assertRaises(MediaToolError):
                    probe_media(Path("-version"))
                dash_out = extract_audio_wav(src, Path("-y.wav"))
                self.assertTrue((tmp_dir / "-y.wav").is_file())
                self.assertEqual(dash_out, (tmp_dir / "-y.wav").resolve())
            finally:
                os.chdir(orig_cwd)

            # external_cli blocks interpreters, wrappers, and relative paths
            for bad_cmd in (
                'python3 -c "import os"',
                'nice sh -c "echo hi"',
                'env python3 -c "print(1)"',
                'perl -e "print 1"',
                'node -e "1"',
                "../relative_tool --in {input}",
            ):
                with self.subTest(bad_ext_cmd=bad_cmd):
                    with self.assertRaises(MediaToolError):
                        separate_stems(src, tmp_dir / "ext_out", engine="external_cli", external_cmd=bad_cmd)

            # .env loader survives non-UTF-8, NUL bytes, 1.5MB E2BIG DoS, BOM, export\t & inline comments
            saved_audd = os.environ.pop("AUDD_API_KEY", None)
            saved_vytal = os.environ.pop("VYTAL_API_KEY", None)
            try:
                bad_utf8 = tmp_dir / "bad_utf8.env"
                bad_utf8.write_bytes(b"\xff\xfe\x80\x81AUDD_API_KEY=abc")
                self.assertEqual(load_dotenv_file(bad_utf8), {})

                nul_env = tmp_dir / "nul.env"
                nul_env.write_bytes(b"AUDD_API_KEY=abc\x00def\n")
                self.assertEqual(load_dotenv_file(nul_env), {})

                huge_env = tmp_dir / "huge.env"
                huge_env.write_text("AUDD_API_KEY=" + ("A" * 1_500_000) + "\n", encoding="utf-8")
                self.assertEqual(load_dotenv_file(huge_env), {})
                self.assertNotIn("AUDD_API_KEY", os.environ)

                bom_env = tmp_dir / "bom.env"
                bom_env.write_bytes(
                    b'\xef\xbb\xbfexport\tAUDD_API_KEY="ok_val" # inline comment\n'
                    b"export   VYTAL_API_KEY=sp_val\n"
                )
                self.assertEqual(
                    load_dotenv_file(bom_env),
                    {"AUDD_API_KEY": "SET", "VYTAL_API_KEY": "SET"},
                )
                self.assertEqual(os.environ.get("AUDD_API_KEY"), "ok_val")
                self.assertEqual(os.environ.get("VYTAL_API_KEY"), "sp_val")
            finally:
                os.environ.pop("AUDD_API_KEY", None)
                os.environ.pop("VYTAL_API_KEY", None)
                if saved_audd is not None:
                    os.environ["AUDD_API_KEY"] = saved_audd
                if saved_vytal is not None:
                    os.environ["VYTAL_API_KEY"] = saved_vytal

            # Pre-existing symlink target report.json refuses to overwrite outside file
            outside_target = tmp_dir / "outside_precious.txt"
            outside_target.write_text("DO_NOT_OVERWRITE", encoding="utf-8")
            out_sym = tmp_dir / "out_sym"
            out_sym.mkdir()
            os.symlink(outside_target, out_sym / "report.json")
            with self.assertRaises(MediaToolError):
                run_breakdown(
                    src,
                    out_sym,
                    config=BreakdownConfig(vocal_target_sec=1.2, vocal_min_sec=1.0, vocal_max_sec=2.0),
                    accept_compliance_terms=True,
                    state_dir=tmp_dir / "state",
                )
            self.assertEqual(outside_target.read_text(encoding="utf-8"), "DO_NOT_OVERWRITE")

            # Targeted cleanup preserves user files + %03d path works for extract_keyframes
            audio_nar = make_synthetic_narration_with_bgm_wav(
                tmp_dir / "nar.wav", num_sentences=4, sentence_sec=2.0, pause_sec=0.3
            )
            video = make_multiscene_test_video(tmp_dir / "v.mp4", audio_nar)
            frames_pct_dir = tmp_dir / "frames_%03d_dir"
            frames_pct_dir.mkdir()
            user_photo = frames_pct_dir / "frame_my_precious_photo.png"
            user_photo.write_bytes(b"USER_PNG")
            stale_frame = frames_pct_dir / "frame_99_0010ds.png"
            stale_frame.write_bytes(b"STALE")

            kfs = extract_keyframes(video, frames_pct_dir, count=2)
            self.assertEqual(len(kfs), 2)
            self.assertTrue(user_photo.is_file(), "User frame_my_precious_photo.png was deleted!")
            self.assertFalse(stale_frame.exists(), "Stale tool-generated frame should be cleaned")

            voc_dir = tmp_dir / "voc_keep"
            (voc_dir / "candidates").mkdir(parents=True)
            user_cand = voc_dir / "candidates" / "cand_important.wav"
            user_cand.write_bytes(b"USER_WAV")
            process_and_select_vocals(
                audio_nar, voc_dir, target_sec=3.0, min_sec=2.0, max_sec=5.0, max_candidates=1
            )
            self.assertTrue(user_cand.is_file(), "User cand_important.wav was deleted!")

            bgm_win_dir = tmp_dir / "bgm_keep" / "windows"
            bgm_win_dir.mkdir(parents=True)
            user_win = bgm_win_dir / "win_custom_keep.wav"
            user_win.write_bytes(b"USER_WIN")
            select_bgm_windows(audio_nar, bgm_win_dir, window_sec=2.0, window_count=1)
            self.assertTrue(user_win.is_file(), "User win_custom_keep.wav was deleted!")

    # --- select-vocals & probe-visual block symlink -o dirs before .resolve() ---
    def test_select_vocals_and_probe_visual_block_symlink_output_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            state_dir = tmp_dir / "state"
            outside_dir = tmp_dir / "outside_target"
            outside_dir.mkdir()
            sym_voc = tmp_dir / "sym_vocals_out"
            sym_vis = tmp_dir / "sym_visual_out"
            os.symlink(outside_dir, sym_voc)
            os.symlink(outside_dir, sym_vis)

            audio = make_synthetic_narration_with_bgm_wav(
                tmp_dir / "nar.wav", num_sentences=4, sentence_sec=2.0, pause_sec=0.3
            )
            video = make_multiscene_test_video(tmp_dir / "demo.mp4", audio)

            for label, argv in (
                (
                    "select_vocals_direct_symlink",
                    ["select-vocals", str(audio), "-o", str(sym_voc), "--vocal-clip-sec", "3.0"],
                ),
                (
                    "select_vocals_nested_symlink",
                    ["select-vocals", str(audio), "-o", str(sym_voc / "sub"), "--vocal-clip-sec", "3.0"],
                ),
                (
                    "probe_visual_direct_symlink",
                    ["probe-visual", str(video), "--keyframes", "2", "-o", str(sym_vis)],
                ),
                (
                    "probe_visual_nested_symlink",
                    ["probe-visual", str(video), "--keyframes", "2", "-o", str(sym_vis / "sub")],
                ),
            ):
                with self.subTest(case=label):
                    out_buf = io.StringIO()
                    with contextlib.redirect_stdout(out_buf):
                        rc = cli_main(
                            argv
                            + [
                                "--accept-compliance-terms",
                                "--state-dir",
                                str(state_dir),
                                "--json",
                            ]
                        )
                    self.assertEqual(rc, 1)
                    payload = json.loads(out_buf.getvalue())
                    self.assertEqual(payload["error"], "RUNTIME_ERROR")
                    self.assertEqual(list(outside_dir.iterdir()), [])

    # --- deepfilternet requires CLI binary & enhancer False falls back cleanly ---
    def test_deepfilternet_availability_and_enhancer_false_fallback(self) -> None:
        # 1) Installing Python package `df` without `deepFilter` CLI must NOT report available=True
        def fake_find_spec(name: str):
            return object() if name == "df" else None

        def fake_which(cmd: str):
            return "/usr/bin/ffmpeg" if cmd == "ffmpeg" else None

        with (
            mock.patch("importlib.util.find_spec", side_effect=fake_find_spec),
            mock.patch("shutil.which", side_effect=fake_which),
        ):
            avail = detect_available_engines()
            self.assertFalse(avail["deepfilternet"]["available"])

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = make_melody_wav(tmp_dir / "src.wav", [60, 64, 67, 72], note_sec=0.4)
            all_avail = {
                "ffmpeg_dsp": {"available": True},
                "clearervoice": {"available": True},
                "deepfilternet": {"available": True},
                "spleeter": {"available": True},
                "external_cli": {"available": True},
            }

            # 2) Enhancer returning False must downgrade to ffmpeg_dsp with enhancer_applied=None
            with (
                mock.patch("vytal_breakdown.separation.detect_available_engines", return_value=all_avail),
                mock.patch("vytal_breakdown.separation._enhance_with_deepfilternet", return_value=False),
                mock.patch("vytal_breakdown.separation._enhance_with_clearervoice", return_value=False),
            ):
                res_df = separate_stems(src, tmp_dir / "stems_df", engine="deepfilternet")
                self.assertEqual(res_df.engine, "ffmpeg_dsp")
                self.assertEqual(res_df.quality_tier, "fallback_dsp")
                self.assertIsNone(res_df.enhancer_applied)

                res_cv = separate_stems(src, tmp_dir / "stems_cv", engine="clearervoice")
                self.assertEqual(res_cv.engine, "ffmpeg_dsp")
                self.assertEqual(res_cv.quality_tier, "fallback_dsp")
                self.assertIsNone(res_cv.enhancer_applied)

                # 3) Spleeter branch must also inspect enhancer return value
                def fake_spleeter(src_p: Path, v_p: Path, b_p: Path) -> None:
                    shutil.copyfile(src_p, v_p)
                    shutil.copyfile(src_p, b_p)

                with mock.patch("vytal_breakdown.separation._separate_with_spleeter", side_effect=fake_spleeter):
                    res_sp = separate_stems(src, tmp_dir / "stems_sp", engine="spleeter")
                    self.assertEqual(res_sp.engine, "spleeter")
                    self.assertIsNone(res_sp.enhancer_applied)

    # --- Subdir requirements, unbracketed/hex IPv6, comma av, single-channel stereo clipping ---
    def test_scanner_enhancements_and_single_channel_stereo_clipping(self) -> None:
        scanner = _load_compliance_scanner()

        # 1) Subdir requirements/constraints, non-py comma import, unbracketed & hex-mapped IPv6
        enh_cases = [
            ("subdir_requirements", "requirements/base.txt", "requests>=2.31\n", "UNAPPROVED_PYPROJECT_DEPENDENCY"),
            ("subdir_constraints", "constraints/prod.in", "httpx>=0.27\n", "UNAPPROVED_PYPROJECT_DEPENDENCY"),
            ("md_comma_av", "docs/snippet.md", _j("import", " os, ", "av") + "\n", "FORBIDDEN_AV_BINDING"),
            ("unbracketed_v6_lo", "src/net.py", "host = '" + _j(":", ":1") + "'\n", "FORBIDDEN_PRIVATE_OR_META_IP"),
            ("unbracketed_v6_ula", "src/net.py", "host = '" + _j("fd12", ":", ":1") + "'\n", "FORBIDDEN_PRIVATE_OR_META_IP"),
            ("unbracketed_v6_ll", "src/net.py", "host = '" + _j("fe80", ":", ":1") + "'\n", "FORBIDDEN_PRIVATE_OR_META_IP"),
            ("hex_mapped_v6", "src/net.py", "host = '" + _j("[::ffff:", "7f00", ":1]") + "'\n", "FORBIDDEN_PRIVATE_OR_META_IP"),
        ]
        for label, rel, content, expected_rule in enh_cases:
            with self.subTest(scanner_enh=label):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / "repo"
                    _copy_minimal_clean_repo(root)
                    target = root / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
                    res = scanner.scan_repository(root)
                    self.assertFalse(res["passed"], f"{label} bypassed scanner!")
                    self.assertIn(expected_rule, {f["rule"] for f in res["findings"]})

        # 100KB ReDoS verification for updated av_binding_pattern & private_ip_pattern (<50ms)
        rules_by_id = {r["id"]: r["regex"] for r in scanner._build_forbidden_rules()}
        t0 = time.perf_counter()
        rules_by_id["FORBIDDEN_AV_BINDING"].search("import " + ("a, " * 34000) + "z")
        self.assertLess((time.perf_counter() - t0) * 1000.0, 50.0)

        t1 = time.perf_counter()
        rules_by_id["FORBIDDEN_PRIVATE_OR_META_IP"].search("f" + ("d12:" * 25000) + "x")
        self.assertLess((time.perf_counter() - t1) * 1000.0, 50.0)

        # 2) Single-channel stereo hard clipping (L=±1.0, R=0.0) MUST NOT be masked by mono mixdown
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            sr = 22050
            left_clipped = [1.0 if ((i // 40) % 2 == 0) else -1.0 for i in range(sr * 6)]
            right_silent = [0.0] * (sr * 6)
            stereo_wav = write_stereo_wav(
                tmp_dir / "single_ch_clipped.wav", left_clipped, right_silent, sample_rate=sr
            )
            res_voc = process_and_select_vocals(
                stereo_wav,
                tmp_dir / "voc_1ch_clip",
                target_sec=5.2,
                min_sec=5.0,
                max_sec=6.0,
                max_candidates=1,
            )
            readiness = res_voc["clone_readiness_check"]
            self.assertFalse(readiness["auto_cloned"])
            self.assertFalse(readiness["checks"]["no_source_hard_clipping"])
            self.assertFalse(readiness["checks"]["no_clipping_peak_le_minus_0_5db"])
            self.assertFalse(readiness["technical_ready"])
            self.assertGreater(readiness["metrics"]["source_clipped_ratio"], 0.5)

    # --- 100KB adversarial ReDoS across all scanner regexes + deep TOML Fail-Closed ---
    def test_scanner_redos_100kb_and_deep_toml_fail_closed(self) -> None:
        scanner = _load_compliance_scanner()
        rules = {r["id"]: r["regex"] for r in scanner._build_forbidden_rules()}

        adversarial_100kb = [
            ("secret_spaces_bang", "FORBIDDEN_PLAINTEXT_SECRET", _j("VYTAL", "_API_KEY") + (" " * 100_000) + "!"),
            ("secret_spaces_short", "FORBIDDEN_PLAINTEXT_SECRET", _j("VYTAL", "_API_KEY") + (" " * 100_000) + "=short"),
            ("secret_begin_key", "FORBIDDEN_PLAINTEXT_SECRET", "-----BEGIN " + ("A" * 100_000) + "!"),
            ("secret_bearer_spaces", "FORBIDDEN_PLAINTEXT_SECRET", "Bearer" + (" " * 100_000) + "!"),
            ("av_import_spaces", "FORBIDDEN_AV_BINDING", "import" + (" " * 100_000) + "x"),
            ("av_semi_import_spaces", "FORBIDDEN_AV_BINDING", ";" + (" " * 50_000) + "import" + (" " * 50_000) + "x"),
            ("av_from_spaces", "FORBIDDEN_AV_BINDING", "from" + (" " * 100_000) + "x"),
            ("av_comma_flood", "FORBIDDEN_AV_BINDING", "import " + ("a, " * 34_000) + "z"),
            ("ip_zero_colons", "FORBIDDEN_PRIVATE_OR_META_IP", ("0:" * 50_000) + "x"),
            ("ip_teredo_flood", "FORBIDDEN_PRIVATE_OR_META_IP", ("2001:" * 20_000) + "x"),
            ("ip_fe80_flood", "FORBIDDEN_PRIVATE_OR_META_IP", ("fe80:" * 20_000) + "x"),
            ("local_path_flood", "FORBIDDEN_LOCAL_PATH", _j("/", "Users", "/") + ("a" * 100_000)),
            ("dep_flood", "FORBIDDEN_DEPENDENCY", "a" * 100_000),
            ("inducement_flood", "FORBIDDEN_INDUCEMENT_COPY", "一" * 100_000),
        ]
        for label, rule_id, payload in adversarial_100kb:
            with self.subTest(redos=label):
                t0 = time.perf_counter()
                rules[rule_id].search(payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertLess(elapsed_ms, 50.0, f"{label} took {elapsed_ms:.2f}ms")

        # Deeply nested TOML lists and inline tables MUST fail closed in milliseconds (never hang!)
        deep_cases = [
            ("deep_list_40B", "a = " + ("[" * 20) + ("]" * 20) + "\n"),
            ("deep_list_100KB", "a = " + ("[" * 50_000) + ("]" * 50_000) + "\n"),
            ("deep_dict_100KB", "a = " + ("{k=" * 15_000) + "1" + ("}" * 15_000) + "\n"),
        ]
        for label, toml_src in deep_cases:
            with self.subTest(deep_toml=label):
                t0 = time.perf_counter()
                with self.assertRaises(scanner._TomlFallbackError):
                    scanner._extract_deps_fallback_toml(toml_src)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.assertLess(elapsed_ms, 50.0, f"{label} took {elapsed_ms:.2f}ms")

        # End-to-end scan_repository reports TOML_PARSE_ERROR Fail-Closed on nested pyproject.toml
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            _copy_minimal_clean_repo(root)
            # 1) 40-byte 20-deep nesting fails closed immediately in Py3.9/3.10 fallback parser
            (root / "pyproject.toml").write_text("a = " + ("[" * 20) + ("]" * 20) + "\n", encoding="utf-8")
            with mock.patch.object(scanner, "tomllib", None):
                t0 = time.perf_counter()
                res_fb = scanner.scan_repository(root)
                self.assertLess((time.perf_counter() - t0) * 1000.0, 2000.0)
                self.assertFalse(res_fb["passed"])
                self.assertIn("TOML_PARSE_ERROR", {f["rule"] for f in res_fb["findings"]})

            # 2) Extreme 5000-deep nesting fails closed cleanly under both Py3.11 tomllib & fallback
            (root / "pyproject.toml").write_text("a = " + ("[" * 5000) + ("]" * 5000) + "\n", encoding="utf-8")
            t1 = time.perf_counter()
            res_extreme = scanner.scan_repository(root)
            self.assertLess((time.perf_counter() - t1) * 1000.0, 2000.0)
            self.assertFalse(res_extreme["passed"])
            self.assertIn("TOML_PARSE_ERROR", {f["rule"] for f in res_extreme["findings"]})

    # --- Six scanner bypasses + NUL bytes + unreadable dirs + expanded IPv6 & secret coverage ---
    def test_scanner_six_bypasses_null_bytes_unreadable_dirs_and_ipv6(self) -> None:
        scanner = _load_compliance_scanner()

        # 1) Top-level regular file named `build` MUST be scanned (only real directories skipped)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            _copy_minimal_clean_repo(root)
            (root / "build").write_text(
                f"{_j('import', ' ', 'av')}\nk = '{_j('sk', '_live_', '1234567890abcdef')}'\n",
                encoding="utf-8",
            )
            res = scanner.scan_repository(root)
            self.assertFalse(res["passed"])
            rules_hit = {f["rule"] for f in res["findings"]}
            self.assertIn("FORBIDDEN_AV_BINDING", rules_hit)
            self.assertIn("FORBIDDEN_PLAINTEXT_SECRET", rules_hit)

        # 2) UTF-16 BOM prefix spoofing UTF-8 secrets caught via dual-view decoding
        bom_cases = [
            ("bom_sk_live", b"\xff\xfe" + _j("sk", "_live_", "1234567890abcdef").encode("utf-8") + b"\n"),
            (
                "bom_json_key",
                b'\xff\xfe{"' + _j("VYTAL", "_API_KEY").encode("utf-8") + b'":"secret_value_123456"}\n',
            ),
        ]
        for label, raw_payload in bom_cases:
            with self.subTest(bom_case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / "repo"
                    _copy_minimal_clean_repo(root)
                    (root / "cfg.json").write_bytes(raw_payload)
                    res = scanner.scan_repository(root)
                    self.assertFalse(res["passed"])
                    self.assertIn("FORBIDDEN_PLAINTEXT_SECRET", {f["rule"] for f in res["findings"]})

        # 3) Py3.9 fallback TOML \uXXXX/\UXXXXXXXX escapes + [[array_table]] non-overwrite
        with mock.patch.object(scanner, "tomllib", None):
            u_url = '[project]\ndependencies = ["numpy \\u0040 https://evil.example/numpy.whl"]\n'
            deps_u = scanner._extract_deps_fallback_toml(u_url)
            self.assertEqual(deps_u, [("project.dependencies", "numpy @ https://evil.example/numpy.whl")])

            u_grp = '["\\u0064ependency-groups"]\nevil = ["requests>=2.31"]\n'
            deps_g = scanner._extract_deps_fallback_toml(u_grp)
            self.assertEqual(deps_g, [("dependency-groups.evil", "requests>=2.31")])

            u_big = '[project]\ndependencies = ["\\U00000061v>=10"]\n'
            deps_b = scanner._extract_deps_fallback_toml(u_big)
            self.assertEqual(deps_b, [("project.dependencies", _j("a", "v>=10"))])

            arr_tbl_toml = (
                "[project]\n"
                'dependencies = ["numpy>=1.24"]\n'
                "[project.optional-dependencies]\n"
                'evil = ["requests>=2.31"]\n'
                "[[tool.items]]\n"
                'optional-dependencies = { dev = ["pytest"] }\n'
                'project = { dependencies = ["numpy"] }\n'
            )
            deps_arr = scanner._extract_deps_fallback_toml(arr_tbl_toml)
            self.assertIn(("project.optional-dependencies.evil", "requests>=2.31"), deps_arr)

            # Attempting [[project]] to overwrite existing [project] table MUST raise _TomlFallbackError
            with self.assertRaises(scanner._TomlFallbackError):
                scanner._extract_deps_fallback_toml(
                    '[project]\ndependencies = ["requests"]\n[[project]]\ndependencies = ["numpy"]\n'
                )

        # 4) requirements.txt trailing pip options (same line & backslash continuation)
        req_cases = [
            ("trailing_extra_index", "numpy --extra-index-url https://evil.example/simple\n"),
            ("trailing_index_short", "numpy -i https://evil.example/simple\n"),
            ("trailing_find_links", "numpy -f https://evil.example/wheels\n"),
            ("multiline_continuation", "numpy \\\n  --index-url https://evil.example/simple\n"),
        ]
        for label, req_content in req_cases:
            with self.subTest(req_case=label):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / "repo"
                    _copy_minimal_clean_repo(root)
                    (root / "requirements.txt").write_text(req_content, encoding="utf-8")
                    res = scanner.scan_repository(root)
                    self.assertFalse(res["passed"])
                    self.assertIn("FORBIDDEN_DIRECT_URL_DEPENDENCY", {f["rule"] for f in res["findings"]})

        # 5) Deep Python AST dynamic import evasion vectors
        ast_evasions = [
            ("concat_import_module", 'import importlib\nimportlib.import_module("a" + "v")\n'),
            ("concat_dunder_import", '__import__("a" + "v")\n'),
            ("fstring_import_module", "import importlib\nimportlib.import_module(f\"a{'v'}\")\n"),
            ("join_import_module", 'import importlib\nimportlib.import_module("".join(["a", "v"]))\n'),
            ("alias_importlib", 'import importlib as il\nil.import_module("a" + "v")\n'),
            ("alias_import_module", 'from importlib import import_module as im\nim("a" + "v")\n'),
            ("alias_builtins_import", 'from builtins import __import__ as bi\nbi("a" + "v")\n'),
            ("getattr_import", 'import importlib\ngetattr(importlib, "import_module")("a" + "v")\n'),
            ("builtins_subscript", '__builtins__["__import__"]("a" + "v")\n'),
            (
                "multihop_const_and_alias",
                'import importlib\np1 = "a"\np2 = "v"\nmod = p1 + p2\nfn = getattr(importlib, "import_" + "module")\nfn(mod)\n',
            ),
            (
                "exec_var_concat_dunder_import",
                'exec("m = \'a\' + \'v\'\\n__import__(m)")\n',
            ),
            (
                "exec_aliased_import_module",
                'exec("from importlib import import_module as im\\nim(\'a\' + \'v\')")\n',
            ),
        ]
        for label, py_src in ast_evasions:
            with self.subTest(ast_evasion=label):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / "repo"
                    _copy_minimal_clean_repo(root)
                    (root / "src").mkdir()
                    (root / "src" / "evade.py").write_text(py_src, encoding="utf-8")
                    res = scanner.scan_repository(root)
                    self.assertFalse(res["passed"], f"AST evasion {label} bypassed scanner!")
                    self.assertIn("FORBIDDEN_AV_BINDING", {f["rule"] for f in res["findings"]})

        # 6) NUL byte in .py does NOT crash scan_repository & SyntaxError falls back to multiline import scan
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            _copy_minimal_clean_repo(root)
            (root / "src").mkdir()
            (root / "src" / "a_nul.py").write_bytes(
                b"\x00\x00\x00# " + _j("scm", "_live_", "1234567890abcdef").encode("utf-8") + b"\n"
            )
            (root / "src" / "b_bad_syntax.py").write_bytes(
                b"\x89PNG\r\n\x1a\n\n" + _j("import", " \\\n  ", "av").encode("utf-8") + b"\n"
            )
            (root / "src" / "c_paren_bad_syntax.py").write_text(
                "def broken(:\n" + _j("from", " ", "av", " import (\n  open\n)\n"),
                encoding="utf-8",
            )
            res = scanner.scan_repository(root)
            self.assertFalse(res["passed"])
            rules_hit = {f["rule"] for f in res["findings"]}
            self.assertIn("NULL_BYTE_IN_TEXT_FILE", rules_hit)
            self.assertIn("UNPARSEABLE_PYTHON_FILE", rules_hit)
            self.assertIn("FORBIDDEN_PLAINTEXT_SECRET", rules_hit)
            self.assertIn("FORBIDDEN_AV_BINDING", rules_hit)

        # 7) Unreadable subdir (chmod 000) reports UNREADABLE_DIR without aborting sibling scans
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "repo"
            _copy_minimal_clean_repo(root)
            locked_dir = root / "a_locked_dir"
            locked_dir.mkdir()
            sibling_dir = root / "z_sibling"
            sibling_dir.mkdir()
            (sibling_dir / "leak.py").write_text(
                f"k = '{_j('sk', '_live_', '1234567890abcdef')}'\n", encoding="utf-8"
            )
            os.chmod(locked_dir, 0)
            try:
                res = scanner.scan_repository(root)
                if os.geteuid() != 0:
                    self.assertFalse(res["passed"])
                    rules_hit = {f["rule"] for f in res["findings"]}
                    self.assertIn("UNREADABLE_DIR", rules_hit)
                    self.assertIn("FORBIDDEN_PLAINTEXT_SECRET", rules_hit)
            finally:
                os.chmod(locked_dir, stat.S_IRWXU)

        # 8) Expanded IPv6 (Teredo, full loopback, fec0) + ACRCLOUD_ACCESS_KEY + lowercase + gho/ghu/ghs/ghr
        extra_rule_cases = [
            ("ipv6_teredo_full", "src/n.py", "h = '" + _j("2001", ":0000::1") + "'\n", "FORBIDDEN_PRIVATE_OR_META_IP"),
            ("ipv6_teredo_short", "src/n.py", "h = '" + _j("2001", ":0::1") + "'\n", "FORBIDDEN_PRIVATE_OR_META_IP"),
            ("ipv6_loopback_exp", "src/n.py", "h = '" + _j("0:0:0:0:0:0:0:", "1") + "'\n", "FORBIDDEN_PRIVATE_OR_META_IP"),
            (
                "ipv6_loopback_pad",
                "src/n.py",
                "h = '" + _j("0000:0000:0000:0000:0000:0000:0000:", "0001") + "'\n",
                "FORBIDDEN_PRIVATE_OR_META_IP",
            ),
            ("ipv6_site_local", "src/n.py", "h = '" + _j("fec0", ":", ":1") + "'\n", "FORBIDDEN_PRIVATE_OR_META_IP"),
            ("acr_access_key", "src/s.py", _j("ACRCLOUD", "_ACCESS_KEY") + " = 'real_key_value_1234'\n", "FORBIDDEN_PLAINTEXT_SECRET"),
            (
                "wide_20_spaces_secret",
                "src/s.py",
                _j("ACRCLOUD", "_ACCESS_KEY") + (" " * 20) + '= "real_key_value_1234"\n',
                "FORBIDDEN_PLAINTEXT_SECRET",
            ),
            ("lowercase_key", "src/s.py", _j("vytal", "_api_key") + " = 'real_key_value_1234'\n", "FORBIDDEN_PLAINTEXT_SECRET"),
            ("gho_token", "src/s.py", "t = '" + _j("gho", "_", "1234567890abcdefghij1234") + "'\n", "FORBIDDEN_PLAINTEXT_SECRET"),
            ("ghu_token", "src/s.py", "t = '" + _j("ghu", "_", "1234567890abcdefghij1234") + "'\n", "FORBIDDEN_PLAINTEXT_SECRET"),
            ("ghs_token", "src/s.py", "t = '" + _j("ghs", "_", "1234567890abcdefghij1234") + "'\n", "FORBIDDEN_PLAINTEXT_SECRET"),
            ("ghr_token", "src/s.py", "t = '" + _j("ghr", "_", "1234567890abcdefghij1234") + "'\n", "FORBIDDEN_PLAINTEXT_SECRET"),
        ]
        for label, rel, content, expected_rule in extra_rule_cases:
            with self.subTest(extra_rule=label):
                with tempfile.TemporaryDirectory() as tmp:
                    root = Path(tmp) / "repo"
                    _copy_minimal_clean_repo(root)
                    target = root / rel
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_text(content, encoding="utf-8")
                    res = scanner.scan_repository(root)
                    self.assertFalse(res["passed"], f"{label} bypassed scanner!")
                    self.assertIn(expected_rule, {f["rule"] for f in res["findings"]})

    # --- External separator CLI blocks all RCE bypass vectors and allows safe allowlisted binary ---
    def test_external_separator_cmd_blocks_all_rce_vectors_and_allows_safe_plugin(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            src = make_melody_wav(tmp_dir / "src.wav", [60, 64, 67, 72], note_sec=0.4)
            marker = tmp_dir / "rce_marker.txt"

            # Symlink disguises (both arbitrary name and allowlisted name pointing to /bin/sh)
            sym_arbitrary = tmp_dir / "legit_sep_tool"
            sym_allowlisted = tmp_dir / "vytal-sep-fake"
            os.symlink("/bin/sh", sym_arbitrary)
            os.symlink("/bin/sh", sym_allowlisted)

            rce_cmds = [
                ("symlink_arbitrary_sh", f'{sym_arbitrary} -c "echo PWN > {marker}"'),
                ("symlink_allowlisted_sh", f'{sym_allowlisted} -c "echo PWN > {marker}"'),
                ("python_Bc", f'python3 -Bc "import pathlib; pathlib.Path(\'{marker}\').write_text(\'PWN\')"'),
                ("python_uc", f'python3 -uc "import pathlib; pathlib.Path(\'{marker}\').write_text(\'PWN\')"'),
                ("python_Ic", f'python3 -Ic "import pathlib; pathlib.Path(\'{marker}\').write_text(\'PWN\')"'),
                ("python_m_timeit", f'python3 -m timeit -n 1 "import pathlib; pathlib.Path(\'{marker}\').write_text(\'PWN\')"'),
                ("perl_ne", f'perl -ne "BEGIN{{open(F,\'>\',\'{marker}\');print F 1;exit}}"'),
                ("perl_pe", f'perl -pe "BEGIN{{open(F,\'>\',\'{marker}\');print F 1;exit}}"'),
                ("perl_le", f'perl -le "open(F,\'>\',\'{marker}\');print F 1"'),
                ("wrapper_time", f'/usr/bin/time /bin/sh -c "echo PWN > {marker}"'),
                ("wrapper_caffeinate", f'/usr/bin/caffeinate /bin/sh -c "echo PWN > {marker}"'),
                ("wrapper_arch", f'/usr/bin/arch /bin/sh -c "echo PWN > {marker}"'),
                ("wrapper_find_exec", f'/usr/bin/find {tmp_dir} -maxdepth 0 -exec /bin/sh -c "echo PWN > {marker}" ;'),
                ("wrapper_xargs", f'xargs -I{{}} touch {marker}'),
                ("wrapper_env", f'env python3 -c "open(\'{marker}\',\'w\').write(\'1\')"'),
                ("standalone_semicolon", f"touch {{vocals_out}} {{bgm_out}} ; {marker}"),
                ("allowlisted_with_semicolon", f"vytal-separator --in {{input}} ; touch {marker}"),
                ("allowlisted_with_pipe", f"vytal-separator --in {{input}} | cat"),
                ("allowlisted_with_inline_flag", "vytal-separator -uc bad --in {input}"),
                ("newline_injection", "vytal-separator --in {input}\nid"),
            ]
            for label, cmd in rce_cmds:
                with self.subTest(rce_vector=label):
                    with self.assertRaises(MediaToolError):
                        separate_stems(
                            src,
                            tmp_dir / f"stems_{label}",
                            engine="external_cli",
                            external_cmd=cmd,
                        )
                    self.assertFalse(marker.exists(), f"RCE marker written by {label}!")

            # Positive check: real non-symlink allowlisted executable succeeds cleanly
            safe_plugin = tmp_dir / "vytal-sep-demo"
            safe_plugin.write_text(
                "#!/usr/bin/env python3\n"
                "import shutil, sys\n"
                "in_p, v_p, b_p = sys.argv[2], sys.argv[4], sys.argv[6]\n"
                "shutil.copyfile(in_p, v_p)\n"
                "shutil.copyfile(in_p, b_p)\n",
                encoding="utf-8",
            )
            os.chmod(safe_plugin, stat.S_IRWXU)
            res_ok = separate_stems(
                src,
                tmp_dir / "stems_ok",
                engine="external_cli",
                external_cmd=f"{safe_plugin} --in {{input}} --vocals {{vocals_out}} --bgm {{bgm_out}}",
            )
            self.assertEqual(res_ok.engine, "external_cli")
            self.assertTrue(Path(res_ok.vocals_path).is_file())
            self.assertTrue(Path(res_ok.bgm_path).is_file())

    # --- Symlink overwrite blocked across compliance state-dir and all Python write APIs ---
    def test_symlink_overwrite_blocked_across_compliance_and_all_write_apis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            outside_dir = tmp_dir / "outside_dir"
            outside_dir.mkdir()
            precious = outside_dir / "precious.txt"
            precious.write_text("KEEP_INTACT", encoding="utf-8")

            audio = make_synthetic_narration_with_bgm_wav(
                tmp_dir / "nar.wav", num_sentences=4, sentence_sec=2.0, pause_sec=0.3
            )
            video = make_multiscene_test_video(tmp_dir / "demo.mp4", audio)

            # 1) Compliance --state-dir symlink dir, nested symlink dir, and symlink compliance.json
            sym_state_dir = tmp_dir / "sym_state_dir"
            os.symlink(outside_dir, sym_state_dir)

            real_state_dir = tmp_dir / "real_state_dir"
            real_state_dir.mkdir()
            os.symlink(precious, real_state_dir / "compliance.json")

            for label, s_dir in (
                ("state_dir_direct_symlink", sym_state_dir),
                ("state_dir_nested_symlink", sym_state_dir / "nested"),
                ("compliance_json_file_symlink", real_state_dir),
            ):
                with self.subTest(compliance_symlink=label):
                    with self.assertRaises(MediaToolError):
                        record_compliance_acceptance(state_dir=s_dir, source="cli_flag")
                    with self.assertRaises(MediaToolError):
                        ensure_compliance_accepted(accept_flag=True, state_dir=s_dir, interactive=False)
                    out_buf = io.StringIO()
                    with contextlib.redirect_stdout(out_buf):
                        rc = cli_main(
                            [
                                "breakdown",
                                str(audio),
                                "-o",
                                str(tmp_dir / f"out_{label}"),
                                "--accept-compliance-terms",
                                "--state-dir",
                                str(s_dir),
                                "--json",
                            ]
                        )
                    self.assertEqual(rc, 1)
                    self.assertEqual(precious.read_text(encoding="utf-8"), "KEEP_INTACT")
                    self.assertFalse((outside_dir / "compliance.json").exists())
                    self.assertFalse((outside_dir / "nested").exists())

            # Symlink compliance.json must never bypass has_accepted_compliance()
            forged_outside = outside_dir / "forged.json"
            forged_outside.write_text('{"accepted": true, "terms_version": "2026-12-v1"}\n', encoding="utf-8")
            forged_state = tmp_dir / "forged_state"
            forged_state.mkdir()
            os.symlink(forged_outside, forged_state / "compliance.json")
            old_env = os.environ.pop("VYTAL_BREAKDOWN_ACCEPT_TERMS", None)
            try:
                self.assertFalse(has_accepted_compliance(forged_state))
            finally:
                if old_env is not None:
                    os.environ["VYTAL_BREAKDOWN_ACCEPT_TERMS"] = old_env

            # 2) All 5 public Python write APIs reject nested symlink ancestors (sym_out/nested)
            sym_out = tmp_dir / "sym_out"
            os.symlink(outside_dir, sym_out)

            with self.assertRaises(MediaToolError):
                extract_audio_wav(audio, sym_out / "nested" / "a.wav")
            with self.assertRaises(MediaToolError):
                separate_stems(audio, sym_out / "nested" / "stems", engine="ffmpeg_dsp")
            with self.assertRaises(MediaToolError):
                process_and_select_vocals(audio, sym_out / "nested" / "voc")
            with self.assertRaises(MediaToolError):
                extract_keyframes(video, sym_out / "nested" / "frames", count=2)
            with self.assertRaises(MediaToolError):
                select_bgm_windows(audio, sym_out / "nested" / "windows")
            with self.assertRaises(MediaToolError):
                extract_audio_wav(audio, sym_out / ".." / "escaped.wav")

            self.assertFalse((outside_dir / "nested").exists())
            self.assertEqual(precious.read_text(encoding="utf-8"), "KEEP_INTACT")

    # --- --skip-separate with reuse=False refreshes 01_source.wav on track switch ---
    def test_skip_separate_reuse_false_refreshes_source_on_track_switch(self) -> None:
        def _make_tone(dest: Path, freq_hz: float) -> Path:
            sr = 22050
            n = int(sr * 3.0)
            left = [0.45 * math.sin(2.0 * math.pi * freq_hz * i / sr) for i in range(n)]
            right = [0.25 * math.sin(2.0 * math.pi * freq_hz * i / sr) for i in range(n)]
            return write_stereo_wav(dest, left, right, sample_rate=sr)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_dir = tmp_dir / "skip_sep_out"
            state_dir = tmp_dir / "state"
            track_a = _make_tone(tmp_dir / "track_a_440.wav", 440.0)
            track_b = _make_tone(tmp_dir / "track_b_659.wav", 659.25)

            cfg_no_reuse = BreakdownConfig(
                vocal_target_sec=2.0,
                vocal_min_sec=1.5,
                vocal_max_sec=3.0,
                skip_separate=True,
                reuse=False,
            )
            rep_a = run_breakdown(
                track_a, out_dir, config=cfg_no_reuse, accept_compliance_terms=True, state_dir=state_dir
            )
            src_wav = out_dir / "01_source.wav"
            voc_wav = out_dir / "02_stems" / "vocals.wav"
            self.assertFalse(rep_a["separation"]["reused"])
            hash_src_a = hashlib.sha256(src_wav.read_bytes()).hexdigest()
            self.assertEqual(extract_acoustic_profile(src_wav)["dominant_pitch_class"], "A")

            # Re-run to SAME dir with track_b & reuse=False -> MUST refresh 01_source.wav & vocals.wav!
            rep_b = run_breakdown(
                track_b, out_dir, config=cfg_no_reuse, accept_compliance_terms=True, state_dir=state_dir
            )
            self.assertFalse(rep_b["separation"]["reused"])
            hash_src_b = hashlib.sha256(src_wav.read_bytes()).hexdigest()
            self.assertNotEqual(hash_src_b, hash_src_a, "Stale 01_source.wav was reused under --skip-separate!")
            self.assertEqual(extract_acoustic_profile(src_wav)["dominant_pitch_class"], "E")
            self.assertEqual(extract_acoustic_profile(voc_wav)["dominant_pitch_class"], "E")

            # Explicit reuse=True with --skip-separate accurately reports reused=True
            cfg_reuse = BreakdownConfig(
                vocal_target_sec=2.0,
                vocal_min_sec=1.5,
                vocal_max_sec=3.0,
                skip_separate=True,
                reuse=True,
            )
            rep_c = run_breakdown(
                track_a, out_dir, config=cfg_reuse, accept_compliance_terms=True, state_dir=state_dir
            )
            self.assertTrue(rep_c["separation"]["reused"])
            self.assertEqual(hashlib.sha256(src_wav.read_bytes()).hexdigest(), hash_src_b)


if __name__ == "__main__":
    unittest.main()
