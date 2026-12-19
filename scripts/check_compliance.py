#!/usr/bin/env python3
"""Fail-Closed open-source compliance, license, and secret-hygiene scanner.

Recursively walks every entry in the repository (never following symlinks) for:
1. Forbidden symlinks, bundled AI weights, and unapproved binary artifacts;
2. Forbidden non-commercial / GPL / LGPL / scraping dependencies (text + deep Python AST);
3. Hardcoded user home paths, RFC1918 / loopback / metadata / IPv6 internal addresses;
4. Plaintext API keys, private keys, and Bearer tokens;
5. Inducing-infringement copywriting;
6. Strict PEP 508 / PEP 735 allowlist verification of pyproject.toml & requirements*.txt
   (using tomllib on Python 3.11+ and a linear O(N) zero-ReDoS fallback parser on 3.9/3.10);
7. Cryptographic SHA-256 verification of verbatim official Apache-2.0 LICENSE plus positive
   clause checks for NOTICE, COMPLIANCE_NOTICE.md, THIRD_PARTY_NOTICES.md, README.md, and SKILL.md;
8. Optional external denylist injection via `--extra-denylist-file <path>` for custom
   organization / CI policy checks without embedding custom vocabularies in a public repo.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

try:
    import tomllib  # type: ignore[import-not-found]
except ImportError:  # Python 3.9/3.10 linear O(N) fallback parser below
    tomllib = None  # type: ignore[assignment]

# Canonical SHA-256 of the verbatim Apache License 2.0 text (LF normalized, single trailing newline).
OFFICIAL_APACHE_2_0_SHA256 = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"

# Only skip real directories matching these names at the REPOSITORY TOP LEVEL so
# regular files named `build` or nested paths like `src/pkg/build/evil.py` are NEVER skipped.
TOP_LEVEL_SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "outputs",
    "dist",
    "build",
    ".pytest_cache",
    ".ruff_cache",
}

ALLOWED_DECLARED_PACKAGES = {
    "numpy",
    "pytest",
    "ruff",
    "setuptools",
}

TEXT_FORCE_SCAN_EXTS = {
    ".py",
    ".pyi",
    ".md",
    ".rst",
    ".txt",
    ".toml",
    ".json",
    ".yaml",
    ".yml",
    ".ini",
    ".cfg",
    ".sh",
    ".bash",
    ".zsh",
    ".env",
    ".example",
    ".gitignore",
    ".gitattributes",
    ".csv",
    ".tsv",
    ".xml",
    ".html",
    ".css",
    ".js",
    ".ts",
    ".svg",
}

TEXT_FORCE_SCAN_NAMES = {
    "LICENSE",
    "NOTICE",
    "Makefile",
    "Dockerfile",
    ".gitignore",
    ".gitattributes",
    ".env",
    ".env.example",
}

FORBIDDEN_BINARY_EXTS = {
    ".onnx",
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".bin",
    ".gguf",
    ".tflite",
    ".pb",
    ".h5",
    ".hdf5",
    ".pkl",
    ".joblib",
    ".so",
    ".dylib",
    ".dll",
    ".exe",
    ".whl",
    ".tar",
    ".gz",
    ".zip",
    ".7z",
    ".rar",
    ".mp3",
    ".mp4",
    ".wav",
    ".flac",
    ".m4a",
    ".ogg",
    ".mov",
    ".mkv",
    ".avi",
}

ALLOWED_STATIC_ASSET_MAGICS: dict[str, tuple[bytes, ...]] = {
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".gif": (b"GIF87a", b"GIF89a"),
    ".ico": (b"\x00\x00\x01\x00",),
}

_PEP508_NAME_RE = re.compile(r"^\s*([A-Za-z0-9](?:[A-Za-z0-9._-]*[A-Za-z0-9])?)")
_REQUIREMENTS_FILE_RE = re.compile(r"^(?:requirements|constraints).*\.(?:txt|in)$", re.IGNORECASE)
_FORBIDDEN_DEP_OPT_RE = re.compile(
    r"(?:^|\s)(?:--|-r|-c|-e|-i|-f|-[A-Za-z]|https?://|ftp://|git\+|hg\+|svn\+|bzr\+|file://)",
    re.IGNORECASE,
)
_DYNAMIC_IMPORT_TARGETS = frozenset({"import_module", "__import__", "find_spec"})
_MAX_TOML_DEPTH = 16


class _TomlFallbackError(ValueError):
    """Controlled Fail-Closed error raised by the Python 3.9/3.10 linear TOML fallback parser."""


def _is_requirements_file(rel_path: Path) -> bool:
    """Return True for root or subdirectory requirements/constraints files."""
    if _REQUIREMENTS_FILE_RE.match(rel_path.name):
        return True
    if rel_path.suffix.lower() in {".txt", ".in"}:
        if any(part.lower() in {"requirements", "constraints"} for part in rel_path.parts[:-1]):
            return True
    return False


def _j(*parts: str) -> str:
    """Assemble generic public package token strings dynamically to keep raw scans noise-free."""
    return "".join(parts)


def _forbidden_import_modules() -> frozenset[str]:
    return frozenset(
        {
            "av",
            _j("dif", "fq"),
            _j("shaz", "amio"),
            _j("audio", "_", "separator"),
            _j("dem", "ucs"),
            _j("muta", "gen"),
            _j("yt", "_", "dlp"),
            _j("sound", "file"),
            _j("lib", "rosa"),
            _j("sox", "r"),
        }
    )


def _build_forbidden_rules() -> list[dict[str, Any]]:
    """Build generic open-source compliance, security, and secret-hygiene regex rules."""
    dep_substring_tokens = [
        _j("dif", "fq"),
        _j("py", "av"),
        _j("shaz", "amio"),
        _j("audio", "-", "separator"),
        _j("audio", "_", "separator"),
        _j("dem", "ucs"),
        _j("htdem", "ucs"),
        _j("muta", "gen"),
        _j("yt", "-", "dlp"),
        _j("yt", "_", "dlp"),
        _j("sound", "file"),
        _j("lib", "rosa"),
    ]
    dep_word_tokens = [
        _j("sox", "r"),
    ]
    dep_pattern = re.compile(
        "(?:"
        + "|".join(re.escape(t) for t in dep_substring_tokens)
        + "|"
        + "|".join(r"(?<![A-Za-z0-9])" + re.escape(t) + r"(?![A-Za-z0-9])" for t in dep_word_tokens)
        + ")",
        re.IGNORECASE,
    )

    # Strictly linear O(N) non-backtracking regex (Python .py files are also audited via AST).
    # Disjoint whitespace (`[ \t]{1,16}` / `[ \t]{0,32}`) vs non-whitespace (`[^\s#\r\n;]`) eliminates ReDoS.
    av_binding_pattern = re.compile(
        r"(?:"
        r"\bfrom[ \t]+av(?:\.[A-Za-z0-9_]+)*[ \t]+import\b"
        r"|\bimport[ \t]+av(?:\.[A-Za-z0-9_]+)*(?:[ \t]+as[ \t]+[A-Za-z0-9_]+)?(?![A-Za-z0-9_])"
        r"|(?:^|;)[ \t]{0,32}import[ \t]{1,16}[^\s#\r\n;][^#\r\n;]{0,511},[ \t]{0,16}av(?:\.[A-Za-z0-9_]+)*(?:[ \t]{1,16}as[ \t]{1,16}[A-Za-z0-9_]+)?(?![A-Za-z0-9_])"
        r"|(?:import_module|__import__|find_spec)[ \t]{0,16}\([ \t]{0,16}(?:(?:name|fullname)[ \t]{0,8}=[ \t]{0,8})?['\"]av(?:\.[A-Za-z0-9_]+)*['\"]"
        r"|'av(?:\[[A-Za-z0-9_,.-]{1,64}\])?[ \t]{0,8}(?:==|>=|<=|~=|!=|>|<|@)"
        r'|\"av(?:\[[A-Za-z0-9_,.-]{1,64}\])?[ \t]{0,8}(?:==|>=|<=|~=|!=|>|<|@)'
        r")",
        re.IGNORECASE,
    )

    # Generic hardcoded user/system paths only (zero personal names or internal org identifiers).
    local_path_pattern = re.compile(
        r"(?:"
        r"(?<![A-Za-z0-9_])/(?:Users|home)/[A-Za-z0-9._-]+/"
        r"|(?<![A-Za-z0-9_])[A-Za-z]:\\Users\\[A-Za-z0-9._-]+\\"
        r"|(?<![A-Za-z0-9_])/root/\.ssh/"
        r")",
        re.IGNORECASE,
    )

    # RFC1918, CGNAT, cloud metadata, loopback, unspecified, and IPv6 internal/transition ranges
    # (supports bracketed/unbracketed IPv6, Teredo, 6to4, NAT64, site-local, and expanded loopbacks).
    private_ip_pattern = re.compile(
        r"(?:"
        r"(?<![0-9.])(?:"
        r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}"
        r"|192\.168\.\d{1,3}\.\d{1,3}"
        r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
        r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}"
        r"|169\.254\.\d{1,3}\.\d{1,3}"
        r"|127\.\d{1,3}\.\d{1,3}\.\d{1,3}"
        r"|0\.0\.0\.0"
        r")(?![0-9.])"
        r"|(?:\[::0{0,3}\x31\]|(?<![A-Za-z0-9_:.])::0{0,3}\x31(?![A-Za-z0-9_:.]))"
        r"|(?<![A-Za-z0-9_:.])(?:0{1,4}:){7}0{0,3}\x31(?![A-Za-z0-9_:.])"
        r"|(?<![A-Za-z0-9_:.])(?:0{1,4}:){1,6}:0{0,3}\x31(?![A-Za-z0-9_:.])"
        r"|(?<![A-Za-z0-9_:.])f[cd][0-9a-f]{2}:(?:[0-9a-f]{0,4}:){1,6}[0-9a-f]{0,4}(?![A-Za-z0-9_:.])"
        r"|(?<![A-Za-z0-9_:.])fe[89abcdef][0-9a-f]:(?:[0-9a-f]{0,4}:){1,6}[0-9a-f]{0,4}(?![A-Za-z0-9_:.])"
        r"|(?<![A-Za-z0-9_:.])::ffff:(?:"
        r"(?:127|10|0)\.\d{1,3}\.\d{1,3}\.\d{1,3}"
        r"|192\.168\.\d{1,3}\.\d{1,3}"
        r"|169\.254\.\d{1,3}\.\d{1,3}"
        r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
        r"|(?:7f[0-9a-f]{2}|0?a[0-9a-f]{2}|a9fe|c0a8|ac1[0-9a-f]|64[4-7][0-9a-f]|0{1,4}):[0-9a-f]{1,4}"
        r")(?![A-Za-z0-9_:.])"
        r"|(?<![A-Za-z0-9_:.])2002:(?:[0-9a-f]{0,4}:){1,6}[0-9a-f]{0,4}(?![A-Za-z0-9_:.])"
        r"|(?<![A-Za-z0-9_:.])2001:(?:0{1,4}:|:)(?:[0-9a-f]{0,4}:){0,5}[0-9a-f]{0,4}(?![A-Za-z0-9_:.])"
        r"|(?<![A-Za-z0-9_:.])64:ff9\x62:(?:[0-9a-f]{0,4}:){1,5}[0-9a-f]{0,4}(?![A-Za-z0-9_:.])"
        r")",
        re.IGNORECASE,
    )

    # Strictly non-overlapping linear quantifiers + case-insensitive matching (zero O(N^2) ReDoS).
    secret_pattern = re.compile(
        r"(?:"
        r"(?<![A-Za-z0-9_])sk-[A-Za-z0-9_-]{16,}"
        r"|(?<![A-Za-z0-9_])(?:sk|pk|rk|api|tok|scm)_(?:live|test|prod)_[A-Za-z0-9_-]{12,}"
        r"|(?<![A-Za-z0-9_])AKIA[0-9A-Z]{16}(?![A-Za-z0-9_])"
        r"|(?<![A-Za-z0-9_])gh[pousr]_[A-Za-z0-9]{20,}"
        r"|(?<![A-Za-z0-9_])github_pat_[A-Za-z0-9_]{20,}"
        r"|(?<![A-Za-z0-9_])AIza[0-9A-Za-z\-_]{20,}"
        r"|-----BEGIN [A-Z ]{1,32}PRIVATE KEY-----"
        r"|\bBearer[ \t]{1,8}[A-Za-z0-9._+/=-]{20,}"
        r"|['\"]?(?:ACRCLOUD_ACCESS_KEY|ACRCLOUD_ACCESS_SECRET|AUDD_API_KEY|VYTAL_API_KEY|API_SECRET|PRIVATE_TOKEN)['\"]?(?:[ \t]*\])?[ \t]*[:=][ \t]*['\"]?[A-Za-z0-9_+/=-]{12,}"
        r")",
        re.IGNORECASE,
    )

    # Generic inducement-to-infringe phrases (zero brand/platform names).
    inducement_tokens = [
        _j("一键", "扒取", "视频"),
        _j("白嫖", "热歌"),
        _j("一键", "去水印", "下载"),
        _j("克隆", "大V", "音色"),
        _j("克隆", "博主", "声音"),
        _j("免费", "破解", "会员"),
    ]
    inducement_pattern = re.compile("(?:" + "|".join(re.escape(t) for t in inducement_tokens) + ")")

    return [
        {"id": "FORBIDDEN_DEPENDENCY", "severity": "P0", "regex": dep_pattern},
        {"id": "FORBIDDEN_AV_BINDING", "severity": "P0", "regex": av_binding_pattern},
        {"id": "FORBIDDEN_LOCAL_PATH", "severity": "P0", "regex": local_path_pattern},
        {"id": "FORBIDDEN_PRIVATE_OR_META_IP", "severity": "P0", "regex": private_ip_pattern},
        {"id": "FORBIDDEN_PLAINTEXT_SECRET", "severity": "P0", "regex": secret_pattern},
        {"id": "FORBIDDEN_INDUCEMENT_COPY", "severity": "P0", "regex": inducement_pattern},
    ]


def load_extra_denylist_rules(denylist_paths: list[Path]) -> list[dict[str, Any]]:
    """Load external JSON denylist files for custom CI or organization policy checks."""
    extra_rules: list[dict[str, Any]] = []
    for path in denylist_paths:
        resolved = path.expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"外部黑名单文件不存在: {resolved}")
        raw = json.loads(resolved.read_text(encoding="utf-8"))
        rule_items = raw.get("rules") if isinstance(raw, dict) else raw
        if not isinstance(rule_items, list):
            raise ValueError(f"外部黑名单 JSON 格式错误（需包含 rules 列表）: {resolved}")
        for idx, item in enumerate(rule_items):
            if not isinstance(item, dict):
                raise ValueError(f"外部黑名单规则 #{idx} 必须为对象: {resolved}")
            rule_id = str(item.get("id") or f"EXTRA_DENYLIST_{idx}").strip()
            severity = str(item.get("severity") or "P0").strip()
            flags = re.IGNORECASE if item.get("ignore_case", True) else 0
            parts: list[str] = []
            for tok in item.get("tokens") or []:
                if str(tok):
                    parts.append(re.escape(str(tok)))
            for wtok in item.get("word_tokens") or []:
                if str(wtok):
                    parts.append(r"(?<![A-Za-z0-9])" + re.escape(str(wtok)) + r"(?![A-Za-z0-9])")
            for pat in item.get("regexes") or []:
                if str(pat):
                    parts.append(f"(?:{pat})")
            if not parts:
                continue
            extra_rules.append(
                {
                    "id": rule_id,
                    "severity": severity,
                    "regex": re.compile("(?:" + "|".join(parts) + ")", flags),
                }
            )
    return extra_rules


def _is_valid_static_asset(path: Path, raw: bytes) -> bool:
    """Return True ONLY when path has an allowed static image extension AND matching magic header."""
    ext = path.suffix.lower()
    magics = ALLOWED_STATIC_ASSET_MAGICS.get(ext)
    if magics is None:
        if ext == ".webp":
            return len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP"
        return False
    return any(raw.startswith(m) for m in magics)


def _is_force_text_file(path: Path) -> bool:
    name = path.name
    if name in TEXT_FORCE_SCAN_NAMES or name.startswith(".env"):
        return True
    return path.suffix.lower() in TEXT_FORCE_SCAN_EXTS


def _decode_text_views(raw: bytes) -> list[str]:
    """Return all relevant decoded text views so UTF-16 BOM prefixes can NEVER hide UTF-8 payloads."""
    views: list[str] = []
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        try:
            u16 = raw.decode("utf-16", errors="replace")
            views.append(u16)
        except UnicodeError:
            pass
        # Also scan raw bytes stripped of the 2-byte BOM as UTF-8 so BOM-spoofed UTF-8 secrets are caught.
        u8_after_bom = raw[2:].decode("utf-8", errors="replace")
        if u8_after_bom not in views:
            views.append(u8_after_bom)
        u8_full = raw.decode("utf-8", errors="replace")
        if u8_full not in views:
            views.append(u8_full)
        return views
    return [raw.decode("utf-8", errors="replace")]


def _has_forbidden_null_byte(raw: bytes, ext: str) -> bool:
    """Return True if raw contains NUL bytes that are invalid for a text/source file."""
    if b"\x00" not in raw:
        return False
    if ext in {".py", ".pyi"}:
        # Python source files must never contain raw NUL bytes (also crashes Py3.9 ast.parse).
        return True
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        # Legitimate UTF-16 encodes ASCII with 0x00 bytes; accept ONLY if strict UTF-16 decodes cleanly
        # with zero decoded NUL code points AND even byte length.
        if len(raw) % 2 != 0:
            return True
        try:
            decoded = raw.decode("utf-16", errors="strict")
        except UnicodeError:
            return True
        return "\x00" in decoded
    return True


def _eval_static_str(node: ast.AST, const_env: dict[str, str], depth: int = 0) -> str | None:
    """Safely fold constant Python string expressions (concat, f-string, join, format, slice, vars)."""
    if depth > 12:
        return None
    if isinstance(node, ast.Constant):
        if isinstance(node.value, str):
            return node.value
        return None
    if isinstance(node, ast.Name):
        return const_env.get(node.id)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _eval_static_str(node.left, const_env, depth + 1)
        right = _eval_static_str(node.right, const_env, depth + 1)
        if left is not None and right is not None:
            return left + right
        return None
    if isinstance(node, ast.JoinedStr):
        pieces: list[str] = []
        for val in node.values:
            if isinstance(val, ast.FormattedValue):
                part = _eval_static_str(val.value, const_env, depth + 1)
            else:
                part = _eval_static_str(val, const_env, depth + 1)
            if part is None:
                return None
            pieces.append(part)
        return "".join(pieces)
    if isinstance(node, ast.Subscript):
        base = _eval_static_str(node.value, const_env, depth + 1)
        if base is not None and isinstance(node.slice, ast.Slice):
            def _opt_int(sub_node: ast.AST | None) -> int | None:
                if sub_node is None:
                    return None
                if isinstance(sub_node, ast.Constant) and isinstance(sub_node.value, int):
                    return sub_node.value
                if (
                    isinstance(sub_node, ast.UnaryOp)
                    and isinstance(sub_node.op, ast.USub)
                    and isinstance(sub_node.operand, ast.Constant)
                    and isinstance(sub_node.operand.value, int)
                ):
                    return -sub_node.operand.value
                return None

            lo = _opt_int(node.slice.lower)
            hi = _opt_int(node.slice.upper)
            step = _opt_int(node.slice.step)
            if (node.slice.lower is None or lo is not None) and (
                node.slice.upper is None or hi is not None
            ) and (node.slice.step is None or (step is not None and step != 0)):
                return base[lo:hi:step]
        return None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        attr = node.func.attr
        if attr == "join" and len(node.args) == 1 and not node.keywords:
            sep = _eval_static_str(node.func.value, const_env, depth + 1)
            seq = node.args[0]
            if sep is not None and isinstance(seq, (ast.List, ast.Tuple)):
                items: list[str] = []
                for elt in seq.elts:
                    v = _eval_static_str(elt, const_env, depth + 1)
                    if v is None:
                        return None
                    items.append(v)
                return sep.join(items)
        if attr == "format" and not node.keywords:
            tmpl = _eval_static_str(node.func.value, const_env, depth + 1)
            if tmpl is not None:
                f_args: list[str] = []
                for arg in node.args:
                    v = _eval_static_str(arg, const_env, depth + 1)
                    if v is None:
                        return None
                    f_args.append(v)
                try:
                    return tmpl.format(*f_args)
                except (ValueError, IndexError, KeyError):
                    return None
        if attr == "decode" and isinstance(node.func.value, ast.Constant) and isinstance(node.func.value.value, bytes):
            try:
                return node.func.value.value.decode("utf-8", errors="ignore")
            except Exception:
                return None
    return None


def _is_dynamic_import_callable(
    func_node: ast.AST,
    import_func_aliases: set[str],
    const_env: dict[str, str],
) -> bool:
    """Detect direct, aliased, getattr(), and __builtins__[...] dynamic import callables."""
    if isinstance(func_node, ast.Name):
        return func_node.id in _DYNAMIC_IMPORT_TARGETS or func_node.id in import_func_aliases
    if isinstance(func_node, ast.Attribute):
        return func_node.attr in _DYNAMIC_IMPORT_TARGETS
    if isinstance(func_node, ast.Call):
        # e.g. getattr(importlib, "import_module")("av")
        if isinstance(func_node.func, ast.Name) and func_node.func.id == "getattr" and len(func_node.args) >= 2:
            attr_name = _eval_static_str(func_node.args[1], const_env)
            if attr_name in _DYNAMIC_IMPORT_TARGETS:
                return True
        # e.g. __builtins__.get("__import__")("av")
        if isinstance(func_node.func, ast.Attribute) and func_node.func.attr == "get" and func_node.args:
            key_name = _eval_static_str(func_node.args[0], const_env)
            if key_name in _DYNAMIC_IMPORT_TARGETS:
                return True
    if isinstance(func_node, ast.Subscript):
        # e.g. __builtins__["__import__"]("av") or builtins.__dict__["__import__"]("av")
        key_name = _eval_static_str(func_node.slice, const_env)
        if key_name in _DYNAMIC_IMPORT_TARGETS:
            return True
    return False


def _fallback_scan_python_imports(text: str, rel_str: str) -> list[dict[str, Any]]:
    """Fallback text scanner for unparseable Python files (handles line continuations & paren imports)."""
    findings: list[dict[str, Any]] = []
    forbidden = _forbidden_import_modules()
    mod_alt = "|".join(re.escape(m) for m in sorted(forbidden))

    # Normalize backslash continuations and parenthesized import blocks into inspectable lines.
    collapsed = re.sub(r"\\\r?\n", " ", text)
    collapsed = re.sub(
        r"\b((?:from\s+[A-Za-z0-9_.]+\s+)?import)\s*\(([^)]{0,1024})\)",
        lambda m: f"{m.group(1)} " + re.sub(r"\s+", " ", m.group(2)),
        collapsed,
    )
    import_re = re.compile(
        rf"(?:\bfrom[ \t]+({mod_alt})(?:\.[A-Za-z0-9_]+)*[ \t]+import\b"
        rf"|\bimport[ \t]+[^#\r\n;]{{0,256}}\b({mod_alt})\b)",
        re.IGNORECASE,
    )
    for lineno, line in enumerate(collapsed.splitlines(), start=1):
        match = import_re.search(line)
        if match:
            mod = (match.group(1) or match.group(2) or "").lower()
            rule_id = "FORBIDDEN_AV_BINDING" if mod == "av" else "FORBIDDEN_DEPENDENCY"
            findings.append(
                {
                    "rule": rule_id,
                    "severity": "P0",
                    "file": rel_str,
                    "line": lineno,
                    "matched_snippet": match.group(0)[:48],
                }
            )
    return findings


def _audit_python_ast_imports(
    text: str,
    rel_str: str,
    *,
    _depth: int = 0,
    _seed_consts: dict[str, str] | None = None,
    _seed_aliases: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Audit Python AST for static, aliased, and dynamically constructed forbidden module imports."""
    findings: list[dict[str, Any]] = []
    forbidden = _forbidden_import_modules()
    try:
        tree = ast.parse(text, filename=rel_str)
    except (SyntaxError, ValueError) as exc:
        if _depth == 0:
            findings.append(
                {
                    "rule": "UNPARSEABLE_PYTHON_FILE",
                    "severity": "P0",
                    "file": rel_str,
                    "line": getattr(exc, "lineno", 1) or 1,
                    "detail": f"Python 文件无法通过 AST 解析（已 Fail-Closed 阻断）: {exc}",
                }
            )
        findings.extend(_fallback_scan_python_imports(text, rel_str))
        return findings

    def _record(mod_name: str, lineno: int) -> None:
        root_mod = mod_name.split(".", 1)[0].strip().lower()
        if root_mod in forbidden:
            rule_id = "FORBIDDEN_AV_BINDING" if root_mod == "av" else "FORBIDDEN_DEPENDENCY"
            findings.append(
                {
                    "rule": rule_id,
                    "severity": "P0",
                    "file": rel_str,
                    "line": lineno,
                    "matched_snippet": f"ast_import:{mod_name}"[:48],
                }
            )

    # Pass 1: fixed-point collection (up to 4 passes) of constant strings and import callable aliases.
    const_env: dict[str, str] = dict(_seed_consts or {})
    import_func_aliases: set[str] = set(_seed_aliases or set())
    all_nodes = list(ast.walk(tree))

    for node in all_nodes:
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                if alias.name in _DYNAMIC_IMPORT_TARGETS:
                    import_func_aliases.add(alias.asname or alias.name)

    for _ in range(4):
        changed = False
        for node in all_nodes:
            if isinstance(node, ast.Assign):
                val_str = _eval_static_str(node.value, const_env)
                if val_str is not None:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and const_env.get(tgt.id) != val_str:
                            const_env[tgt.id] = val_str
                            changed = True
                if _is_dynamic_import_callable(node.value, import_func_aliases, const_env):
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and tgt.id not in import_func_aliases:
                            import_func_aliases.add(tgt.id)
                            changed = True
            elif isinstance(node, ast.AnnAssign) and node.value is not None and isinstance(node.target, ast.Name):
                val_str = _eval_static_str(node.value, const_env)
                if val_str is not None and const_env.get(node.target.id) != val_str:
                    const_env[node.target.id] = val_str
                    changed = True
                if (
                    _is_dynamic_import_callable(node.value, import_func_aliases, const_env)
                    and node.target.id not in import_func_aliases
                ):
                    import_func_aliases.add(node.target.id)
                    changed = True
        if not changed:
            break

    # Pass 2: audit all imports and dynamic import calls.
    for node in all_nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                _record(alias.name, getattr(node, "lineno", 1))
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                _record(node.module, getattr(node, "lineno", 1))
        elif isinstance(node, ast.Call):
            lineno = getattr(node, "lineno", 1)
            if _is_dynamic_import_callable(node.func, import_func_aliases, const_env):
                if node.args:
                    arg0 = _eval_static_str(node.args[0], const_env)
                    if arg0 is not None:
                        _record(arg0, lineno)
                for kw in node.keywords:
                    if kw.arg in {"name", "fullname"}:
                        kw_val = _eval_static_str(kw.value, const_env)
                        if kw_val is not None:
                            _record(kw_val, lineno)
            elif isinstance(node.func, ast.Name) and node.func.id in {"exec", "eval"} and node.args:
                code_str = _eval_static_str(node.args[0], const_env)
                if code_str is not None:
                    if _depth < 4:
                        nested_findings = _audit_python_ast_imports(
                            code_str,
                            rel_str,
                            _depth=_depth + 1,
                            _seed_consts=const_env,
                            _seed_aliases=import_func_aliases,
                        )
                        for sub in nested_findings:
                            sub["line"] = lineno
                            findings.append(sub)
                    else:
                        for sub in _fallback_scan_python_imports(code_str, rel_str):
                            sub["line"] = lineno
                            findings.append(sub)
    return findings


def _normalize_pep503(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def _extract_pep508_name(spec: str) -> str | None:
    match = _PEP508_NAME_RE.match(spec)
    if not match:
        return None
    return _normalize_pep503(match.group(1))


_TOML_SIMPLE_ESCAPES = {
    "b": "\b",
    "t": "\t",
    "n": "\n",
    "f": "\f",
    "r": "\r",
    '"': '"',
    "\\": "\\",
}


def _decode_toml_escape(text: str, i: int, *, multiline: bool) -> tuple[str, int]:
    """Decode a TOML 1.0 basic-string escape starting at `text[i] == '\\\\'`. Returns (decoded, next_i)."""
    n = len(text)
    if i + 1 >= n:
        raise _TomlFallbackError("TOML 字符串尾部存在未完成的转义反斜杠")
    esc = text[i + 1]
    if esc in _TOML_SIMPLE_ESCAPES:
        return _TOML_SIMPLE_ESCAPES[esc], i + 2
    if multiline and esc in " \t\r\n":
        # TOML 1.0 line-ending backslash trims trailing horizontal whitespace + newline + leading whitespace.
        j = i + 1
        while j < n and text[j] in " \t":
            j += 1
        if j < n and text[j] == "\r":
            j += 1
        if j < n and text[j] == "\n":
            j += 1
            while j < n and text[j] in " \t\r\n":
                j += 1
            return "", j
        raise _TomlFallbackError("TOML 多行字符串反斜杠续行语法非法")
    if esc == "u":
        hex_str = text[i + 2 : i + 6]
        if len(hex_str) != 4 or not all(c in "0123456789abcdefABCDEF" for c in hex_str):
            raise _TomlFallbackError(f"TOML 非法 \\uXXXX 转义: \\u{hex_str}")
        code = int(hex_str, 16)
        if 0xD800 <= code <= 0xDFFF:
            raise _TomlFallbackError(f"TOML 禁止代理项码点: \\u{hex_str}")
        return chr(code), i + 6
    if esc == "U":
        hex_str = text[i + 2 : i + 10]
        if len(hex_str) != 8 or not all(c in "0123456789abcdefABCDEF" for c in hex_str):
            raise _TomlFallbackError(f"TOML 非法 \\UXXXXXXXX 转义: \\U{hex_str}")
        code = int(hex_str, 16)
        if code > 0x10FFFF or (0xD800 <= code <= 0xDFFF):
            raise _TomlFallbackError(f"TOML 超界或代理项码点: \\U{hex_str}")
        return chr(code), i + 10
    raise _TomlFallbackError(f"TOML 不支持的转义序列: \\{esc}")


def _tokenize_toml_linear(text: str) -> list[tuple[str, str]]:
    """Single-pass O(N) TOML 1.0 tokenizer with full Unicode escape decoding and zero backtracking."""
    tokens: list[tuple[str, str]] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in " \t\r":
            i += 1
            continue
        if ch == "\n":
            tokens.append(("NL", "\n"))
            i += 1
            continue
        if ch == "#":
            while i < n and text[i] != "\n":
                i += 1
            continue
        if ch in "[]{},.=":
            tokens.append((ch, ch))
            i += 1
            continue
        if ch in ('"', "'"):
            quote = ch
            # Triple-quoted multiline string
            if i + 2 < n and text[i + 1] == quote and text[i + 2] == quote:
                i += 3
                if i < n and text[i] == "\r":
                    i += 1
                if i < n and text[i] == "\n":
                    i += 1
                buf: list[str] = []
                closed = False
                while i < n:
                    if quote == '"' and text[i] == "\\":
                        decoded, i = _decode_toml_escape(text, i, multiline=True)
                        buf.append(decoded)
                        continue
                    if i + 2 < n and text[i] == quote and text[i + 1] == quote and text[i + 2] == quote:
                        i += 3
                        closed = True
                        break
                    buf.append(text[i])
                    i += 1
                if not closed:
                    raise _TomlFallbackError("TOML 多行字符串未闭合")
                tokens.append(("STR", "".join(buf)))
                continue
            # Single-line string
            i += 1
            buf = []
            closed = False
            while i < n and text[i] != "\n":
                if quote == '"' and text[i] == "\\":
                    decoded, i = _decode_toml_escape(text, i, multiline=False)
                    buf.append(decoded)
                    continue
                if text[i] == quote:
                    i += 1
                    closed = True
                    break
                buf.append(text[i])
                i += 1
            if not closed:
                raise _TomlFallbackError("TOML 单行字符串未闭合")
            tokens.append(("STR", "".join(buf)))
            continue
        if ch.isalnum() or ch in "_-":
            start = i
            while i < n and (text[i].isalnum() or text[i] in "_-"):
                i += 1
            tokens.append(("BARE", text[start:i]))
            continue
        tokens.append(("OTHER", ch))
        i += 1
    return tokens


def _extract_deps_fallback_toml(text: str) -> list[tuple[str, str]]:
    """Linear O(N) TOML 1.0 dependency extractor for Python 3.9/3.10 covering PEP 621 & PEP 735.

    Supports standard sections, [[array_tables]], dotted keys, nested inline tables,
    multiline arrays, and Unicode escapes with strict Fail-Closed nesting depth limits.
    """
    tokens = _tokenize_toml_linear(text)
    n = len(tokens)
    pos = 0
    root: dict[str, Any] = {}
    current_target: dict[str, Any] = root

    def _skip_nl() -> None:
        nonlocal pos
        while pos < n and tokens[pos][0] == "NL":
            pos += 1

    def _parse_key() -> list[str]:
        nonlocal pos
        parts: list[str] = []
        while pos < n:
            kind, val = tokens[pos]
            if kind in {"BARE", "STR"}:
                parts.append(val)
                pos += 1
                if pos < n and tokens[pos][0] == ".":
                    pos += 1
                    continue
                break
            break
        return parts

    def _navigate_table(
        base: dict[str, Any],
        path_parts: list[str],
        *,
        allow_leaf_list: bool = False,
    ) -> dict[str, Any]:
        cur: dict[str, Any] = base
        last_idx = len(path_parts) - 1
        for idx, seg in enumerate(path_parts):
            nxt = cur.get(seg)
            if nxt is None:
                nxt = {}
                cur[seg] = nxt
            elif isinstance(nxt, list):
                if idx == last_idx and not allow_leaf_list:
                    raise _TomlFallbackError(f"TOML 标准表头不能与已有数组表同名: {'.'.join(path_parts)}")
                if not nxt or not isinstance(nxt[-1], dict):
                    raise _TomlFallbackError(f"TOML 表路径冲突（非表数组）: {'.'.join(path_parts)}")
                nxt = nxt[-1]
            elif not isinstance(nxt, dict):
                raise _TomlFallbackError(f"TOML 表路径冲突（已存在非表值）: {'.'.join(path_parts)}")
            cur = nxt
        return cur

    def _open_array_table(base: dict[str, Any], path_parts: list[str]) -> dict[str, Any]:
        if not path_parts:
            raise _TomlFallbackError("TOML 存在空的 [[array_table]] 表头")
        parent = _navigate_table(base, path_parts[:-1], allow_leaf_list=True)
        leaf = path_parts[-1]
        existing = parent.get(leaf)
        if existing is None:
            existing = []
            parent[leaf] = existing
        elif not isinstance(existing, list):
            raise _TomlFallbackError(
                f"TOML [[{'.'.join(path_parts)}]] 试图覆写已有非数组表"
            )
        new_elem: dict[str, Any] = {}
        existing.append(new_elem)
        return new_elem

    def _set_nested(target: dict[str, Any], path_parts: list[str], value: Any) -> None:
        if not path_parts:
            return
        cur = _navigate_table(target, path_parts[:-1])
        leaf = path_parts[-1]
        if leaf in cur:
            raise _TomlFallbackError(f"TOML 存在重复键定义: {'.'.join(path_parts)}")
        cur[leaf] = value

    def _parse_value(depth: int = 0) -> Any:
        nonlocal pos
        if depth > _MAX_TOML_DEPTH:
            raise _TomlFallbackError(f"TOML 嵌套深度超出安全上限 (>{_MAX_TOML_DEPTH})")
        if pos >= n:
            raise _TomlFallbackError("TOML 键值缺少值表达式")
        kind, val = tokens[pos]
        if kind == "STR":
            pos += 1
            return val
        if kind == "[":
            pos += 1
            items: list[Any] = []
            while pos < n:
                before = pos
                _skip_nl()
                if pos >= n:
                    raise _TomlFallbackError("TOML 数组未闭合")
                if tokens[pos][0] == "]":
                    pos += 1
                    return items
                if tokens[pos][0] == ",":
                    pos += 1
                    continue
                item = _parse_value(depth + 1)
                if item is not None:
                    items.append(item)
                _skip_nl()
                if pos < n and tokens[pos][0] == ",":
                    pos += 1
                if pos <= before:
                    raise _TomlFallbackError("TOML 数组解析未推进位置")
            raise _TomlFallbackError("TOML 数组未闭合")
        if kind == "{":
            pos += 1
            tbl: dict[str, Any] = {}
            while pos < n:
                before = pos
                _skip_nl()
                if pos >= n:
                    raise _TomlFallbackError("TOML 内联表未闭合")
                if tokens[pos][0] == "}":
                    pos += 1
                    return tbl
                if tokens[pos][0] == ",":
                    pos += 1
                    continue
                kparts = _parse_key()
                if not kparts or pos >= n or tokens[pos][0] != "=":
                    raise _TomlFallbackError("TOML 内联表键值语法非法")
                pos += 1
                v = _parse_value(depth + 1)
                _set_nested(tbl, kparts, v)
                _skip_nl()
                if pos < n and tokens[pos][0] == ",":
                    pos += 1
                if pos <= before:
                    raise _TomlFallbackError("TOML 内联表解析未推进位置")
            raise _TomlFallbackError("TOML 内联表未闭合")
        # Scalar token: consume until delimiter
        start_val = val
        pos += 1
        while pos < n and tokens[pos][0] not in {"NL", ",", "]", "}"}:
            pos += 1
        return start_val

    while pos < n:
        before = pos
        _skip_nl()
        if pos >= n:
            break
        kind, _ = tokens[pos]
        if kind == "[":
            pos += 1
            is_array_tbl = pos < n and tokens[pos][0] == "["
            if is_array_tbl:
                pos += 1
            hdr = _parse_key()
            if not hdr:
                raise _TomlFallbackError("TOML 表头缺少表名")
            close_needed = 2 if is_array_tbl else 1
            for _ in range(close_needed):
                if pos >= n or tokens[pos][0] != "]":
                    raise _TomlFallbackError("TOML 表头括号未正确闭合")
                pos += 1
            if is_array_tbl:
                current_target = _open_array_table(root, hdr)
            else:
                current_target = _navigate_table(root, hdr)
            continue
        kparts = _parse_key()
        if kparts and pos < n and tokens[pos][0] == "=":
            pos += 1
            val = _parse_value(0)
            _set_nested(current_target, kparts, val)
        else:
            pos += 1
        if pos <= before:
            raise _TomlFallbackError("TOML 顶层解析未推进位置")

    return _collect_deps_from_toml_dict(root)


def _collect_deps_from_toml_dict(data: dict[str, Any]) -> list[tuple[str, str]]:
    extracted: list[tuple[str, str]] = []

    build_sys = data.get("build-system")
    if build_sys is not None:
        if not isinstance(build_sys, dict):
            raise _TomlFallbackError("pyproject.toml 中 [build-system] 必须为表结构")
        reqs = build_sys.get("requires")
        if reqs is not None:
            if not isinstance(reqs, list):
                raise _TomlFallbackError("pyproject.toml 中 build-system.requires 必须为数组")
            for item in reqs:
                if not isinstance(item, str):
                    raise _TomlFallbackError("build-system.requires 包含非字符串依赖项")
                extracted.append(("build-system.requires", item))

    project = data.get("project")
    if project is not None:
        if not isinstance(project, dict):
            raise _TomlFallbackError("pyproject.toml 中 [project] 必须为表结构")
        deps = project.get("dependencies")
        if deps is not None:
            if not isinstance(deps, list):
                raise _TomlFallbackError("pyproject.toml 中 project.dependencies 必须为数组")
            for item in deps:
                if not isinstance(item, str):
                    raise _TomlFallbackError("project.dependencies 包含非字符串依赖项")
                extracted.append(("project.dependencies", item))

        opt_deps = project.get("optional-dependencies")
        if opt_deps is not None:
            if not isinstance(opt_deps, dict):
                raise _TomlFallbackError("pyproject.toml 中 project.optional-dependencies 必须为表结构")
            for group, items in opt_deps.items():
                if not isinstance(items, list):
                    raise _TomlFallbackError(f"project.optional-dependencies.{group} 必须为数组")
                for item in items:
                    if not isinstance(item, str):
                        raise _TomlFallbackError(f"project.optional-dependencies.{group} 包含非字符串项")
                    extracted.append((f"project.optional-dependencies.{group}", item))

    dep_groups = data.get("dependency-groups")
    if dep_groups is not None:
        if not isinstance(dep_groups, dict):
            raise _TomlFallbackError("pyproject.toml 中 [dependency-groups] 必须为表结构")
        for group, items in dep_groups.items():
            if not isinstance(items, list):
                raise _TomlFallbackError(f"dependency-groups.{group} 必须为数组")
            for item in items:
                if isinstance(item, str):
                    extracted.append((f"dependency-groups.{group}", item))
                elif isinstance(item, dict) and set(item.keys()) == {"include-group"}:
                    continue
                else:
                    raise _TomlFallbackError(f"dependency-groups.{group} 包含未获批准的项类型")

    return extracted


def _extract_pyproject_dependencies(text: str) -> list[tuple[str, str]]:
    """Return list of (section_label, raw_pep508_spec) across PEP 621 & PEP 735."""
    if tomllib is None:
        return _extract_deps_fallback_toml(text)
    data = tomllib.loads(text)
    return _collect_deps_from_toml_dict(data)


def _validate_dependency_spec(
    file_label: str,
    section_label: str,
    raw_spec: str,
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    spec = raw_spec.strip()
    if not spec:
        return findings
    # Forbid PEP 508 direct URL / VCS / file references AND pip index/option flags anywhere on the line.
    if "@" in spec or _FORBIDDEN_DEP_OPT_RE.search(spec):
        findings.append(
            {
                "rule": "FORBIDDEN_DIRECT_URL_DEPENDENCY",
                "severity": "P0",
                "file": file_label,
                "detail": f"[{section_label}] 禁止直接 URL / VCS / 外部索引或 pip 选项依赖声明: {spec}",
            }
        )
        return findings
    pkg = _extract_pep508_name(spec)
    if not pkg or pkg not in ALLOWED_DECLARED_PACKAGES:
        findings.append(
            {
                "rule": "UNAPPROVED_PYPROJECT_DEPENDENCY",
                "severity": "P0",
                "file": file_label,
                "detail": f"[{section_label}] 声明了未在商用白名单中的依赖包: {spec}",
            }
        )
    return findings


def _check_pyproject_allowlist(repo_root: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    pyproject = repo_root / "pyproject.toml"
    if not pyproject.is_file() or pyproject.is_symlink():
        findings.append(
            {
                "rule": "MISSING_REQUIRED_FILE",
                "severity": "P0",
                "file": "pyproject.toml",
                "detail": "缺少合法的 pyproject.toml 文件。",
            }
        )
        return findings

    try:
        text = pyproject.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        findings.append(
            {
                "rule": "UNREADABLE_FILE",
                "severity": "P0",
                "file": "pyproject.toml",
                "detail": f"无法读取 pyproject.toml: {exc}",
            }
        )
        return findings

    try:
        declared = _extract_pyproject_dependencies(text)
    except Exception as exc:
        findings.append(
            {
                "rule": "TOML_PARSE_ERROR",
                "severity": "P0",
                "file": "pyproject.toml",
                "detail": f"无法安全解析 pyproject.toml（已 Fail-Closed 阻断）: {exc}",
            }
        )
        return findings

    for section_label, raw_spec in declared:
        findings.extend(_validate_dependency_spec("pyproject.toml", section_label, raw_spec))
    return findings


def _check_requirements_file(rel_str: str, text: str) -> list[dict[str, Any]]:
    """Validate requirements/constraints files, joining backslash continuations and blocking inline flags."""
    findings: list[dict[str, Any]] = []
    logical_lines: list[tuple[int, str]] = []
    buf = ""
    start_line = 1
    for lineno, raw in enumerate(text.splitlines(), start=1):
        stripped_comment = raw.split("#", 1)[0].rstrip()
        if not buf:
            start_line = lineno
        if stripped_comment.endswith("\\"):
            buf += stripped_comment[:-1] + " "
            continue
        combined = (buf + stripped_comment).strip()
        buf = ""
        if combined:
            logical_lines.append((start_line, combined))
    if buf.strip():
        logical_lines.append((start_line, buf.strip()))

    for lineno, line in logical_lines:
        spec_findings = _validate_dependency_spec(rel_str, f"line:{lineno}", line)
        for item in spec_findings:
            item["line"] = lineno
            findings.append(item)
    return findings


def _check_required_docs_and_clauses(repo_root: Path) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    required_files: dict[str, list[str]] = {
        "LICENSE": [],
        "NOTICE": ["Apache License", "Copyright"],
        "COMPLIANCE_NOTICE.md": ["合规声明", "民法典", "深度合成管理规定", "BYOK", "auto_cloned"],
        "THIRD_PARTY_NOTICES.md": ["Apache-2.0", "subprocess", "zero GPL", "LGPL-2.1"],
        "README.md": ["合规声明", "民法典", "BYOK", "auto_cloned", "Apache-2.0", "COMPLIANCE_NOTICE.md"],
        "SKILL.md": [
            "合法",
            "验证码",
            "auto_cloned: false",
            "民法典",
            "深度合成管理规定",
            "BYOK",
            "--accept-compliance-terms",
            "版权",
        ],
    }
    for rel_name, required_tokens in required_files.items():
        path = repo_root / rel_name
        if not path.is_file() or path.is_symlink():
            findings.append(
                {
                    "rule": "MISSING_REQUIRED_FILE",
                    "severity": "P0",
                    "file": rel_name,
                    "detail": f"缺少必需合规文件: {rel_name}",
                }
            )
            continue

        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            findings.append(
                {
                    "rule": "UNREADABLE_FILE",
                    "severity": "P0",
                    "file": rel_name,
                    "detail": f"无法读取必需合规文件 {rel_name}: {exc}",
                }
            )
            continue

        if rel_name == "LICENSE":
            try:
                lic_text = raw_bytes.decode("utf-8", errors="strict")
            except UnicodeDecodeError:
                findings.append(
                    {
                        "rule": "NON_VERBATIM_SPDX_LICENSE",
                        "severity": "P0",
                        "file": "LICENSE",
                        "detail": "LICENSE 非合法 UTF-8 官方 Apache-2.0 逐字原文。",
                    }
                )
                continue
            normalized_lic = lic_text.replace("\r\n", "\n").replace("\r", "\n").rstrip("\n") + "\n"
            actual_sha = hashlib.sha256(normalized_lic.encode("utf-8")).hexdigest()
            if actual_sha != OFFICIAL_APACHE_2_0_SHA256:
                findings.append(
                    {
                        "rule": "NON_VERBATIM_SPDX_LICENSE",
                        "severity": "P0",
                        "file": "LICENSE",
                        "detail": (
                            f"LICENSE 规范化 SHA-256 ({actual_sha}) 与官方逐字 Apache-2.0 正本 "
                            f"({OFFICIAL_APACHE_2_0_SHA256}) 不一致；严禁增删改任何条款或追加自定义限制。"
                        ),
                    }
                )
            continue

        content = raw_bytes.decode("utf-8", errors="replace")
        normalized_content = re.sub(r"\s+", " ", content).lower()
        for token in required_tokens:
            if token.lower() not in content.lower() and token.lower() not in normalized_content:
                findings.append(
                    {
                        "rule": "MISSING_REQUIRED_COMPLIANCE_CLAUSE",
                        "severity": "P0",
                        "file": rel_name,
                        "detail": f"{rel_name} 缺少必含合规关键词/条款: {token}",
                    }
                )
    return findings


def _iter_repo_entries(root: Path) -> tuple[list[tuple[Path, str, bool]], list[tuple[str, str]]]:
    """Walk repo without ever following symlinks.

    Returns (entries, unreadable_dirs) where entries are (path, rel_str, is_symlink)
    and unreadable_dirs are (rel_dir_str, error_detail).
    """
    collected: list[tuple[Path, str, bool]] = []
    unreadable_dirs: list[tuple[str, str]] = []

    def _walk(cur_dir: Path, depth: int) -> None:
        try:
            with os.scandir(cur_dir) as it:
                entries = sorted(it, key=lambda e: e.name)
        except OSError as exc:
            rel = str(cur_dir.relative_to(root)) if cur_dir != root else "."
            unreadable_dirs.append((rel, str(exc)))
            return
        for entry in entries:
            entry_path = Path(entry.path)
            rel_path = entry_path.relative_to(root)
            rel_str = str(rel_path)
            # Only skip TOP_LEVEL_SKIP_DIRS when the entry is a REAL non-symlink directory.
            if (
                depth == 0
                and entry.name in TOP_LEVEL_SKIP_DIRS
                and entry.is_dir(follow_symlinks=False)
            ):
                continue
            if entry.is_symlink():
                collected.append((entry_path, rel_str, True))
                continue
            if entry.is_dir(follow_symlinks=False):
                _walk(entry_path, depth + 1)
                continue
            collected.append((entry_path, rel_str, False))

    _walk(root, 0)
    return collected, unreadable_dirs


def scan_repository(
    repo_root: Path,
    *,
    extra_denylist_files: list[Path] | None = None,
) -> dict[str, Any]:
    """Run full compliance, license, and secret-hygiene audit across repo_root."""
    root = repo_root.resolve()
    rules = _build_forbidden_rules()
    if extra_denylist_files:
        rules.extend(load_extra_denylist_rules(extra_denylist_files))

    findings: list[dict[str, Any]] = []
    scanned_files: list[str] = []

    entries, unreadable_dirs = _iter_repo_entries(root)
    for rel_dir, err_detail in unreadable_dirs:
        findings.append(
            {
                "rule": "UNREADABLE_DIR",
                "severity": "P0",
                "file": rel_dir,
                "detail": f"无法遍历仓库子目录（已 Fail-Closed 阻断）: {err_detail}",
            }
        )

    for path, rel_str, is_link in entries:
        rel_parts = Path(rel_str).parts
        if is_link:
            findings.append(
                {
                    "rule": "FORBIDDEN_SYMLINK",
                    "severity": "P0",
                    "file": rel_str,
                    "detail": f"仓库内严禁包含符号链接: {rel_str}",
                }
            )
            continue

        # Skip only compiled bytecode inside __pycache__; text files placed there are still audited.
        if "__pycache__" in rel_parts and path.suffix.lower() in {".pyc", ".pyo"}:
            continue

        # Audit relative path / filename itself against all rules.
        for rule in rules:
            m_name = rule["regex"].search(rel_str)
            if m_name:
                findings.append(
                    {
                        "rule": rule["id"],
                        "severity": rule["severity"],
                        "file": rel_str,
                        "detail": f"文件名/路径命中禁用规则: {m_name.group(0)[:48]}",
                    }
                )

        # Forbid bundled AI weights, shared libs, media, and archives.
        ext = path.suffix.lower()
        if ext in FORBIDDEN_BINARY_EXTS:
            findings.append(
                {
                    "rule": "FORBIDDEN_BUNDLED_BINARY_OR_WEIGHT",
                    "severity": "P0",
                    "file": rel_str,
                    "detail": f"仓库严禁捆绑二进制权重、编译库、归档或媒体文件: {rel_str}",
                }
            )
            continue

        # Read raw bytes Fail-Closed (NEVER swallow OSError as binary!).
        try:
            raw_bytes = path.read_bytes()
        except OSError as exc:
            findings.append(
                {
                    "rule": "UNREADABLE_FILE",
                    "severity": "P0",
                    "file": rel_str,
                    "detail": str(exc),
                }
            )
            continue

        force_text = _is_force_text_file(path)
        if not force_text:
            if _is_valid_static_asset(path, raw_bytes):
                continue
            if b"\x00" in raw_bytes[:8192] and not raw_bytes.startswith((b"\xff\xfe", b"\xfe\xff")):
                findings.append(
                    {
                        "rule": "UNAPPROVED_BINARY_FILE",
                        "severity": "P0",
                        "file": rel_str,
                        "detail": f"检测到未获批准的二进制文件: {rel_str}",
                    }
                )
                continue

        scanned_files.append(rel_str)
        if _has_forbidden_null_byte(raw_bytes, ext):
            findings.append(
                {
                    "rule": "NULL_BYTE_IN_TEXT_FILE",
                    "severity": "P0",
                    "file": rel_str,
                    "detail": f"文本或代码文件包含非法空字节 (\\x00): {rel_str}",
                }
            )

        views = _decode_text_views(raw_bytes)
        seen_matches: set[tuple[str, int, str]] = set()
        for view_text in views:
            for lineno, line in enumerate(view_text.splitlines(), start=1):
                for rule in rules:
                    match = rule["regex"].search(line)
                    if match:
                        snippet = match.group(0)[:48]
                        dedup_key = (rule["id"], lineno, snippet)
                        if dedup_key in seen_matches:
                            continue
                        seen_matches.add(dedup_key)
                        findings.append(
                            {
                                "rule": rule["id"],
                                "severity": rule["severity"],
                                "file": rel_str,
                                "line": lineno,
                                "matched_snippet": snippet,
                            }
                        )

        if ext == ".py":
            # Audit primary view (and UTF-8 stripped view if BOM-prefixed) via AST.
            ast_seen: set[tuple[str, int, str]] = set()
            for view_text in views:
                for item in _audit_python_ast_imports(view_text, rel_str):
                    key = (
                        item["rule"],
                        int(item.get("line", 0)),
                        str(item.get("matched_snippet") or item.get("detail") or ""),
                    )
                    if key not in ast_seen:
                        ast_seen.add(key)
                        findings.append(item)
        if _is_requirements_file(Path(rel_str)):
            req_seen: set[tuple[str, int, str]] = set()
            for view_text in views:
                for item in _check_requirements_file(rel_str, view_text):
                    key = (item["rule"], int(item.get("line", 0)), str(item.get("detail") or ""))
                    if key not in req_seen:
                        req_seen.add(key)
                        findings.append(item)

    findings.extend(_check_pyproject_allowlist(root))
    findings.extend(_check_required_docs_and_clauses(root))

    return {
        "repo_root": str(root),
        "scanned_file_count": len(scanned_files),
        "scanned_files": scanned_files,
        "finding_count": len(findings),
        "passed": len(findings) == 0,
        "findings": findings,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Fail-Closed open-source compliance, license, and secret-hygiene gate"
    )
    parser.add_argument(
        "--root",
        default=str(Path(__file__).resolve().parent.parent),
        help="Repository root directory to audit",
    )
    parser.add_argument(
        "--extra-denylist-file",
        action="append",
        default=[],
        help="Optional external JSON denylist file(s) for custom CI policy checks",
    )
    parser.add_argument("--json", action="store_true", help="Output structured JSON report")
    args = parser.parse_args(argv)

    extra_paths = [Path(p) for p in (args.extra_denylist_file or [])]
    try:
        result = scan_repository(Path(args.root), extra_denylist_files=extra_paths)
    except (OSError, ValueError, re.error) as exc:
        err_payload = {"passed": False, "error": str(exc)}
        if args.json:
            print(json.dumps(err_payload, ensure_ascii=False, indent=2))
        else:
            print(f"[compliance-gate] ERROR: {exc}", file=sys.stderr)
        return 1

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        status = "PASS" if result["passed"] else "FAIL"
        print(
            f"[compliance-gate] {status} | scanned={result['scanned_file_count']} "
            f"| findings={result['finding_count']}"
        )
        for item in result["findings"]:
            loc = f"{item['file']}:{item['line']}" if "line" in item else item["file"]
            detail = item.get("detail") or f"matched={item.get('matched_snippet')}"
            print(f"  - [{item['severity']}] {item['rule']} @ {loc} ({detail})")
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
