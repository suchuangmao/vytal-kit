"""Shared symlink-safe filesystem write guards (zero TOCTOU symlink overwrite)."""

from __future__ import annotations

import errno
import os
from pathlib import Path

_MACOS_SYSTEM_ROOT_SYMLINKS = frozenset({Path("/tmp"), Path("/var"), Path("/etc")})


class MediaToolError(RuntimeError):
    """Raised when ffmpeg/ffprobe fails or a filesystem/command safety invariant is violated."""


def is_unsafe_symlink(path: Path) -> bool:
    """Return True if path is a symlink other than macOS root compatibility links (/tmp, /var, /etc)."""
    return path.is_symlink() and path not in _MACOS_SYSTEM_ROOT_SYMLINKS


def _to_absolute_unnormalized(raw_path: str | Path) -> Path:
    raw = Path(raw_path).expanduser()
    if not raw.is_absolute():
        return Path.cwd() / raw
    return raw


def assert_no_unsafe_symlink_chain(raw_path: str | Path, *, context: str = "输出路径") -> Path:
    """Verify neither raw_path nor any non-system ancestor (before or after '..' collapse) is a symlink."""
    unnorm = _to_absolute_unnormalized(raw_path)

    # 1. Walk raw components top-down BEFORE normalizing '..' so `sym_dir/../outside` cannot slip past.
    parts = unnorm.parts
    if parts:
        cur = Path(parts[0])
        for seg in parts[1:]:
            if seg in {"", "."}:
                continue
            if seg == "..":
                cur = cur.parent
                continue
            cur = cur / seg
            if is_unsafe_symlink(cur):
                raise MediaToolError(f"出于安全防护，{context}包含符号链接组件，已拒绝操作: {cur}")

    # 2. Walk logically normalized absolute path bottom-up to root as a second layer of defense.
    norm_abs = Path(os.path.abspath(str(unnorm)))
    cur = norm_abs
    while True:
        if is_unsafe_symlink(cur):
            raise MediaToolError(f"出于安全防护，{context}包含符号链接祖先目录，已拒绝操作: {cur}")
        if cur == cur.parent:
            break
        cur = cur.parent

    return norm_abs


def validate_output_dir(raw_output: str | Path) -> Path:
    """Validate an output directory path before resolving so symlinks cannot bypass write guards."""
    norm_abs = assert_no_unsafe_symlink_chain(raw_output, context="输出目录")
    if norm_abs.exists() and not norm_abs.is_dir():
        raise MediaToolError(f"输出目录路径已存在且不是目录: {norm_abs}")
    return norm_abs.resolve()


def ensure_safe_dir(raw_dir: str | Path) -> Path:
    """Validate full ancestor chain and create missing directory segments without following symlinks."""
    norm_abs = assert_no_unsafe_symlink_chain(raw_dir, context="输出目录")
    parts = norm_abs.parts
    if not parts:
        raise MediaToolError(f"无效的输出目录路径: {raw_dir}")

    cur = Path(parts[0])
    for seg in parts[1:]:
        cur = cur / seg
        if is_unsafe_symlink(cur):
            raise MediaToolError(f"出于安全防护，拒绝穿过符号链接创建目录: {cur}")
        if cur.exists():
            if not cur.is_dir():
                raise MediaToolError(f"输出目录路径已存在非目录文件: {cur}")
            continue
        try:
            cur.mkdir(mode=0o755, exist_ok=False)
        except FileExistsError:
            if is_unsafe_symlink(cur) or not cur.is_dir():
                raise MediaToolError(f"输出目录路径不是合法目录: {cur}") from None

    if is_unsafe_symlink(norm_abs) or not norm_abs.is_dir():
        raise MediaToolError(f"出于安全防护，目标目录校验失败: {norm_abs}")
    return norm_abs.resolve()


def assert_safe_output_path(target: Path, *, root: Path | None = None) -> Path:
    """Reject writing through symlinks anywhere along target (or root) and its full ancestor chain."""
    if root is not None:
        assert_no_unsafe_symlink_chain(root, context="输出根目录")
    norm_abs = assert_no_unsafe_symlink_chain(target, context="输出文件")
    if norm_abs.exists() and norm_abs.is_dir():
        raise MediaToolError(f"输出文件路径不能指向已有目录: {norm_abs}")
    return norm_abs.resolve()


def is_safe_regular_file(path: Path) -> bool:
    """Return True only when path is a regular file with zero unsafe symlinks along its full chain."""
    try:
        norm_abs = assert_no_unsafe_symlink_chain(path, context="文件路径")
    except MediaToolError:
        return False
    return not norm_abs.is_symlink() and norm_abs.is_file()


def _open_nofollow_write_fd(safe_target: Path, mode: int = 0o644) -> int:
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
    try:
        return os.open(str(safe_target), flags, mode)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise MediaToolError(f"出于安全防护（O_NOFOLLOW），拒绝写入符号链接目标: {safe_target}") from exc
        if exc.errno == errno.EISDIR:
            raise MediaToolError(f"输出文件路径指向目录，无法写入: {safe_target}") from exc
        raise


def safe_write_bytes(
    target: Path,
    data: bytes,
    *,
    root: Path | None = None,
    mode: int = 0o644,
) -> Path:
    """Safely write bytes to target using full ancestor symlink checks + O_NOFOLLOW."""
    if root is not None:
        assert_no_unsafe_symlink_chain(root, context="输出根目录")
    assert_no_unsafe_symlink_chain(target, context="输出文件")
    ensure_safe_dir(target.parent)
    safe_target = assert_safe_output_path(target, root=root)
    fd = _open_nofollow_write_fd(safe_target, mode=mode)
    with os.fdopen(fd, "wb") as fh:
        fh.write(data)
    return safe_target


def safe_write_text(
    target: Path,
    text: str,
    *,
    encoding: str = "utf-8",
    root: Path | None = None,
    mode: int = 0o644,
) -> Path:
    """Safely write UTF-8 text to target using full ancestor symlink checks + O_NOFOLLOW."""
    return safe_write_bytes(target, text.encode(encoding), root=root, mode=mode)


def safe_copy_file(
    src: Path,
    dst: Path,
    *,
    root: Path | None = None,
    chunk_size: int = 65536,
) -> Path:
    """Stream-copy src to dst using full ancestor symlink checks + O_NOFOLLOW."""
    if root is not None:
        assert_no_unsafe_symlink_chain(root, context="输出根目录")
    assert_no_unsafe_symlink_chain(dst, context="输出文件")
    ensure_safe_dir(dst.parent)
    safe_dst = assert_safe_output_path(dst, root=root)
    resolved_src = src.resolve()
    if resolved_src == safe_dst:
        return safe_dst
    fd = _open_nofollow_write_fd(safe_dst, mode=0o644)
    with resolved_src.open("rb") as rf, os.fdopen(fd, "wb") as wf:
        while True:
            chunk = rf.read(chunk_size)
            if not chunk:
                break
            wf.write(chunk)
    return safe_dst
