"""Compliance gate, voice-rights lock, URL rejection, and red-team PoC scanner tests."""

from __future__ import annotations

import importlib.util
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from vytal_breakdown.cli import main as cli_main
from vytal_breakdown.compliance import (
    TERMS_VERSION,
    ComplianceError,
    build_clone_readiness_check,
    ensure_compliance_accepted,
    validate_local_media_path,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_compliance_scanner():
    script_path = REPO_ROOT / "scripts" / "check_compliance.py"
    spec = importlib.util.spec_from_file_location("check_compliance", script_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _j(*parts: str) -> str:
    return "".join(parts)


class TestComplianceGate(unittest.TestCase):
    def test_first_run_gate_blocks_non_interactive_without_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            old_env = os.environ.pop("VYTAL_BREAKDOWN_ACCEPT_TERMS", None)
            old_kit_env = os.environ.pop("VYTAL_KIT_ACCEPT_TERMS", None)
            try:
                with self.assertRaises(ComplianceError) as ctx:
                    ensure_compliance_accepted(
                        accept_flag=False,
                        state_dir=Path(tmp),
                        interactive=False,
                    )
                self.assertEqual(ctx.exception.code, "COMPLIANCE_TERMS_REQUIRED")
                self.assertIn("民法典", ctx.exception.guidance)
            finally:
                if old_env is not None:
                    os.environ["VYTAL_BREAKDOWN_ACCEPT_TERMS"] = old_env
                if old_kit_env is not None:
                    os.environ["VYTAL_KIT_ACCEPT_TERMS"] = old_kit_env

    def test_accept_flag_persists_and_unblocks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ack = ensure_compliance_accepted(
                accept_flag=True,
                state_dir=Path(tmp),
                interactive=False,
            )
            self.assertTrue(ack["accepted"])
            self.assertEqual(ack["source"], "cli_flag")

            ack2 = ensure_compliance_accepted(
                accept_flag=False,
                state_dir=Path(tmp),
                interactive=False,
            )
            self.assertTrue(ack2["accepted"])
            self.assertEqual(ack2["source"], "persisted_state")

    def test_remote_url_and_directory_are_rejected(self) -> None:
        with self.assertRaises(ComplianceError) as ctx_url:
            validate_local_media_path("https://example.com/clip.mp4")
        self.assertEqual(ctx_url.exception.code, "REMOTE_URL_DISALLOWED")

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ComplianceError) as ctx_dir:
                validate_local_media_path(tmp)
            self.assertEqual(ctx_dir.exception.code, "LOCAL_PATH_NOT_A_FILE")

    def test_clone_readiness_always_locks_auto_cloned_false(self) -> None:
        ready = build_clone_readiness_check(
            duration_sec=16.5,
            file_size_bytes=1_200_000,
            peak_db=-1.5,
        )
        self.assertFalse(ready["auto_cloned"])
        self.assertTrue(ready["requires_legal_consent"])
        self.assertTrue(ready["technical_ready"])
        self.assertIn("1023", ready["voice_rights_notice"])
        self.assertIn("深度合成", ready["voice_rights_notice"])

        clipped = build_clone_readiness_check(
            duration_sec=16.5,
            file_size_bytes=1_200_000,
            peak_db=-0.1,
        )
        self.assertFalse(clipped["auto_cloned"])
        self.assertFalse(clipped["technical_ready"])

    def test_cli_returns_exit_2_without_compliance_flag(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dummy = Path(tmp) / "fake.wav"
            dummy.write_bytes(b"RIFF")
            old_env = os.environ.pop("VYTAL_BREAKDOWN_ACCEPT_TERMS", None)
            old_kit_env = os.environ.pop("VYTAL_KIT_ACCEPT_TERMS", None)
            try:
                rc = cli_main(
                    ["breakdown", str(dummy), "--state-dir", str(Path(tmp) / "state"), "--json"]
                )
                self.assertEqual(rc, 2)
            finally:
                if old_env is not None:
                    os.environ["VYTAL_BREAKDOWN_ACCEPT_TERMS"] = old_env
                if old_kit_env is not None:
                    os.environ["VYTAL_KIT_ACCEPT_TERMS"] = old_kit_env

    def test_repo_itself_passes_compliance_scanner(self) -> None:
        import hashlib

        scanner = _load_compliance_scanner()
        result = scanner.scan_repository(REPO_ROOT)
        self.assertTrue(result["passed"], f"Unexpected findings: {result['findings']}")
        self.assertGreaterEqual(result["scanned_file_count"], 15)

        # Verify LICENSE is byte-exact canonical Apache-2.0 and TERMS_VERSION is public-facing.
        lic_bytes = (REPO_ROOT / "LICENSE").read_bytes()
        self.assertEqual(
            hashlib.sha256(lic_bytes).hexdigest(),
            scanner.OFFICIAL_APACHE_2_0_SHA256,
        )
        self.assertEqual(len(lic_bytes), 11357)
        self.assertEqual(len(lic_bytes.splitlines()), 201)
        self.assertEqual(TERMS_VERSION, "2026-12-v1")

    def test_single_char_license_mutation_is_rejected(self) -> None:
        scanner = _load_compliance_scanner()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp) / "repo"
            tmp_root.mkdir()
            for req in (
                "LICENSE",
                "NOTICE",
                "COMPLIANCE_NOTICE.md",
                "THIRD_PARTY_NOTICES.md",
                "README.md",
                "SKILL.md",
                "pyproject.toml",
            ):
                shutil.copy2(REPO_ROOT / req, tmp_root / req)
            lic_path = tmp_root / "LICENSE"
            lic_text = lic_path.read_text(encoding="utf-8")
            # Alter a single word ("based on" -> "based upon")
            mutated = lic_text.replace("based on (or derived from)", "based upon (or derived from)", 1)
            self.assertNotEqual(mutated, lic_text)
            lic_path.write_text(mutated, encoding="utf-8")

            audit = scanner.scan_repository(tmp_root)
            self.assertFalse(audit["passed"])
            self.assertIn("NON_VERBATIM_SPDX_LICENSE", {f["rule"] for f in audit["findings"]})

    def test_red_team_negative_pocs_are_blocked_by_scanner(self) -> None:
        scanner = _load_compliance_scanner()
        poc_cases = [
            ("forbidden_dep_nc", "src/leak.py", f"pkg = '{_j('dif', 'fq')}'\n", "FORBIDDEN_DEPENDENCY"),
            ("forbidden_dep_shaz", "src/leak.py", f"pkg = '{_j('shaz', 'amio')}'\n", "FORBIDDEN_DEPENDENCY"),
            ("forbidden_dep_gpl", "src/leak.py", f"pkg = '{_j('muta', 'gen')}'\n", "FORBIDDEN_DEPENDENCY"),
            ("forbidden_av_binding", "src/leak.py", f"{_j('import', ' ', 'av')}\n", "FORBIDDEN_AV_BINDING"),
            ("forbidden_local_path_mac", "README.md", f"path = '{_j('/', 'Users', '/', 'alice', '/demo.mp4')}'\n", "FORBIDDEN_LOCAL_PATH"),
            ("forbidden_local_path_win", "README.md", "path = '" + _j("D:\\", "Users", "\\", "alice", "\\demo.mp4") + "'\n", "FORBIDDEN_LOCAL_PATH"),
            ("forbidden_local_path_ssh", "README.md", f"path = '{_j('/', 'root', '/', '.ssh', '/id_rsa')}'\n", "FORBIDDEN_LOCAL_PATH"),
            ("forbidden_private_ip", "src/leak.py", f"HOST = '{_j('192', '.', '168', '.10.25')}'\n", "FORBIDDEN_PRIVATE_OR_META_IP"),
            ("forbidden_meta_ip", "src/leak.py", f"HOST = '{_j('169', '.', '254', '.169.254')}'\n", "FORBIDDEN_PRIVATE_OR_META_IP"),
            ("forbidden_secret", "src/leak.py", f"KEY = '{_j('sk', '-', '1234567890abcdef123456')}'\n", "FORBIDDEN_PLAINTEXT_SECRET"),
            ("forbidden_inducement", "README.md", f"tip = '{_j('一键', '去水印', '下载')}'\n", "FORBIDDEN_INDUCEMENT_COPY"),
        ]

        for label, rel_target, injected_line, expected_rule in poc_cases:
            with self.subTest(poc=label):
                with tempfile.TemporaryDirectory() as tmp:
                    tmp_root = Path(tmp) / "repo"
                    tmp_root.mkdir()
                    for req in (
                        "LICENSE",
                        "NOTICE",
                        "COMPLIANCE_NOTICE.md",
                        "THIRD_PARTY_NOTICES.md",
                        "README.md",
                        "SKILL.md",
                        "pyproject.toml",
                    ):
                        shutil.copy2(REPO_ROOT / req, tmp_root / req)
                    target = tmp_root / rel_target
                    target.parent.mkdir(parents=True, exist_ok=True)
                    with target.open("a", encoding="utf-8") as fh:
                        fh.write("\n" + injected_line)

                    audit = scanner.scan_repository(tmp_root)
                    self.assertFalse(audit["passed"], f"Red-team PoC {label} was NOT blocked!")
                    rules_hit = {f["rule"] for f in audit["findings"]}
                    self.assertIn(expected_rule, rules_hit, f"PoC {label} hit {rules_hit}")

    def test_red_team_unapproved_pyproject_dependency_and_missing_license(self) -> None:
        scanner = _load_compliance_scanner()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_root = Path(tmp) / "repo"
            tmp_root.mkdir()
            for req in (
                "NOTICE",
                "COMPLIANCE_NOTICE.md",
                "THIRD_PARTY_NOTICES.md",
                "README.md",
                "SKILL.md",
                "pyproject.toml",
            ):
                shutil.copy2(REPO_ROOT / req, tmp_root / req)
            # Inject an unapproved dependency under [project.optional-dependencies] + omit LICENSE
            pyproject_path = tmp_root / "pyproject.toml"
            text = pyproject_path.read_text(encoding="utf-8")
            text = text.replace(
                "[project.optional-dependencies]\n",
                '[project.optional-dependencies]\nextra_bad = ["requests>=2.31"]\n',
                1,
            )
            pyproject_path.write_text(text, encoding="utf-8")

            audit = scanner.scan_repository(tmp_root)
            self.assertFalse(audit["passed"])
            rules_hit = {f["rule"] for f in audit["findings"]}
            self.assertIn("MISSING_REQUIRED_FILE", rules_hit)
            self.assertIn("UNAPPROVED_PYPROJECT_DEPENDENCY", rules_hit)


if __name__ == "__main__":
    unittest.main()
