"""Opt-in official BYOK music recognition adapters, BGM windowing, and offline style fallback.

Zero reverse-engineered private endpoints, zero forged client headers, zero
copyrighted audio downloading. External BYOK calls are disabled by default and
guarded by strict clip-duration (<=20s) and per-run request caps.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import http.client
import ipaddress
import json
import math
import os
import re
import socket
import ssl
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Callable

from .acoustic import extract_acoustic_profile
from .config import CostGuardrails
from .fs_guard import ensure_safe_dir, validate_output_dir
from .media import (
    MediaToolError,
    apply_loudnorm,
    assert_safe_output_path,
    compute_frame_rms_db,
    probe_media,
    read_wav_mono,
    run_ffmpeg,
    safe_media_arg,
)

_SAFE_HOSTNAME_RE = re.compile(
    r"^(?=.{1,253}$)(?:[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$"
)
_LOCAL_DOMAIN_SUFFIXES = (".localhost", ".local", ".localdomain", ".internal", ".home.arpa")
_FILENAME_SANITIZE_RE = re.compile(r"[^A-Za-z0-9._-]")
_OWNED_WINDOW_RE = re.compile(r"^win_\d{2}\.wav$")
MAX_BYOK_RESPONSE_BYTES = 2 * 1024 * 1024

def _v4net(a: int, b: int, c: int, d: int, prefix: int) -> ipaddress.IPv4Network:
    return ipaddress.IPv4Network((((a << 24) | (b << 16) | (c << 8) | d), prefix))


def _v6net(h0: int, h1: int, h2: int, prefix: int) -> ipaddress.IPv6Network:
    return ipaddress.IPv6Network((((h0 << 112) | (h1 << 96) | (h2 << 80)), prefix))


_FORBIDDEN_IPV4_NETS = (
    _v4net(0, 0, 0, 0, 8),
    _v4net(10, 0, 0, 0, 8),
    _v4net(100, 64, 0, 0, 10),
    _v4net(127, 0, 0, 0, 8),
    _v4net(169, 254, 0, 0, 16),
    _v4net(172, 16, 0, 0, 12),
    _v4net(192, 0, 2, 0, 24),
    _v4net(192, 168, 0, 0, 16),
    _v4net(198, 18, 0, 0, 15),
    _v4net(198, 51, 100, 0, 24),
    _v4net(203, 0, 113, 0, 24),
)
_FORBIDDEN_IPV6_NETS = (
    _v6net(0x2002, 0, 0, 16),      # 6to4 transition
    _v6net(0x2001, 0, 0, 32),      # Teredo transition
    _v6net(0x0064, 0xFF9B, 0, 96), # NAT64 well-known prefix
    _v6net(0x0064, 0xFF9B, 1, 48), # NAT64 local-use prefix
    _v6net(0x0100, 0, 0, 64),      # Discard-only
    _v6net(0x2001, 0x0DB8, 0, 32), # Documentation
    _v6net(0xFEC0, 0, 0, 10),      # Deprecated site-local (RFC 3879)
)


def select_bgm_windows(
    bgm_wav: Path,
    windows_dir: Path,
    *,
    vocals_wav: Path | None = None,
    window_sec: float = 14.0,
    window_count: int = 3,
    target_lufs: float = -14.0,
) -> dict[str, Any]:
    """Boost BGM to -14 LUFS and export up to N non-overlapping high-energy low-bleed windows."""
    safe_win_dir = ensure_safe_dir(windows_dir)
    for old_win in safe_win_dir.iterdir():
        if not old_win.is_symlink() and old_win.is_file() and _OWNED_WINDOW_RE.fullmatch(old_win.name):
            old_win.unlink()

    boosted_wav = assert_safe_output_path(safe_win_dir.parent / "bgm_boosted.wav", root=safe_win_dir.parent)
    ln_info = apply_loudnorm(
        bgm_wav,
        boosted_wav,
        target_i=target_lufs,
        target_tp=-1.5,
        sample_rate=44100,
        channels=2,
    )
    sr, b_samples = read_wav_mono(boosted_wav)
    frame_ms = 50.0
    bgm_db = compute_frame_rms_db(b_samples, sr, frame_ms=frame_ms)
    n_frames = len(bgm_db)
    total_sec = n_frames * frame_ms / 1000.0

    vocal_db: list[float] | None = None
    if vocals_wav is not None and vocals_wav.is_file():
        vsr, v_samples = read_wav_mono(vocals_wav)
        vocal_db = compute_frame_rms_db(v_samples, vsr, frame_ms=frame_ms)

    eff_win_sec = min(window_sec, max(2.0, total_sec))
    win_frames = max(1, int(round(eff_win_sec * 1000.0 / frame_ms)))
    step_frames = max(1, int(round(1000.0 / frame_ms)))

    scored: list[tuple[int, int, float]] = []
    max_start = max(0, n_frames - win_frames)
    for s in range(0, max_start + 1, step_frames):
        e = min(n_frames, s + win_frames)
        seg_b = bgm_db[s:e]
        mean_b = sum(seg_b) / len(seg_b)
        if vocal_db is not None:
            seg_v = vocal_db[s : min(len(vocal_db), e)]
            mean_v = sum(seg_v) / len(seg_v) if seg_v else -70.0
            bleed_penalty = max(0.0, mean_v - mean_b + 6.0) * 0.7
        else:
            bleed_penalty = 0.0
        score = mean_b - bleed_penalty
        scored.append((s, e, score))
    if not scored and n_frames > 0:
        scored.append((0, n_frames, sum(bgm_db) / n_frames))

    scored.sort(key=lambda item: item[2], reverse=True)
    chosen: list[tuple[int, int, float]] = []
    for s, e, score in scored:
        if all(min(e, ce) - max(s, cs) <= int(0.15 * win_frames) for cs, ce, _ in chosen):
            chosen.append((s, e, score))
            if len(chosen) >= max(1, window_count):
                break

    exported_windows: list[dict[str, Any]] = []
    for idx, (s, e, score) in enumerate(chosen, start=1):
        start_sec = round(s * frame_ms / 1000.0, 3)
        dur_sec = round((e - s) * frame_ms / 1000.0, 3)
        out_path = assert_safe_output_path(safe_win_dir / f"win_{idx:02d}.wav", root=safe_win_dir)
        run_ffmpeg(
            [
                "-y",
                "-ss",
                f"{start_sec:.3f}",
                "-t",
                f"{dur_sec:.3f}",
                "-i",
                safe_media_arg(boosted_wav),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "44100",
                "-ac",
                "1",
                str(out_path),
            ]
        )
        exported_windows.append(
            {
                "index": idx,
                "path": str(out_path),
                "start_sec": start_sec,
                "duration_sec": dur_sec,
                "energy_score": round(score, 2),
            }
        )

    return {
        "bgm_boosted_path": str(boosted_wav),
        "loudnorm": ln_info,
        "windows": exported_windows,
    }


def build_offline_style_guidance(acoustic_profile: dict[str, Any]) -> dict[str, Any]:
    """Generate royalty-free / Vytal-native music direction prompts from irreversible acoustic stats."""
    bpm = float(acoustic_profile.get("estimated_bpm") or 0.0)
    centroid = float(acoustic_profile.get("spectral_centroid_hz") or 0.0)
    energy = float(acoustic_profile.get("energy_p75_db") or -40.0)
    pitch = str(acoustic_profile.get("dominant_pitch_class") or "C")

    if bpm <= 0:
        tempo_tag = "自由节拍/氛围铺底"
    elif bpm < 85:
        tempo_tag = f"慢速抒情/叙事（约 {int(round(bpm))} BPM）"
    elif bpm <= 118:
        tempo_tag = f"中速稳健节奏（约 {int(round(bpm))} BPM）"
    else:
        tempo_tag = f"快节奏推进感（约 {int(round(bpm))} BPM）"

    if centroid < 900:
        timbre_tag = "低频温暖/偏暗氛围（大提琴、低音合成器、柔和钢琴）"
    elif centroid < 1800:
        timbre_tag = "中频均衡/自然原声（原声吉他、轻打击乐、温暖弦乐）"
    else:
        timbre_tag = "明快通透/轻节奏（电子脉冲、清脆拨弦、明亮合成器）"

    energy_tag = "强推进高能量" if energy > -18.0 else ("中等律动" if energy > -30.0 else "轻柔低存在感铺底")

    return {
        "mode": "offline_irreversible_acoustic_features",
        "estimated_bpm": bpm,
        "dominant_pitch_class": pitch,
        "tempo_label": tempo_tag,
        "timbre_label": timbre_tag,
        "energy_label": energy_tag,
        "recommended_search_keywords": [tempo_tag, energy_tag, timbre_tag],
        "vytal_native_music_prompt": (
            f"纯器乐无歌词背景配乐，{tempo_tag}，{timbre_tag}，{energy_tag}，"
            f"主调参考 {pitch}，结构干净便于口播压低铺底，适配原创短视频商业化使用。"
        ),
    }


def _is_public_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Strictly verify an IP address is globally routable public unicast (blocks 6to4/Teredo/NAT64/mapped)."""
    if isinstance(ip_obj, ipaddress.IPv6Address):
        if ip_obj.ipv4_mapped is not None:
            return _is_public_ip(ip_obj.ipv4_mapped)
        if ip_obj.sixtofour is not None or ip_obj.teredo is not None:
            return False
        if getattr(ip_obj, "is_site_local", False):
            return False
        if any(ip_obj in net for net in _FORBIDDEN_IPV6_NETS):
            return False
    elif isinstance(ip_obj, ipaddress.IPv4Address):
        if any(ip_obj in net for net in _FORBIDDEN_IPV4_NETS):
            return False
    return bool(
        ip_obj.is_global
        and not ip_obj.is_private
        and not ip_obj.is_loopback
        and not ip_obj.is_link_local
        and not ip_obj.is_multicast
        and not ip_obj.is_reserved
        and not ip_obj.is_unspecified
    )


def _resolve_and_validate_public_ips(hostname: str, port: int = 443) -> list[str]:
    """Resolve hostname DNS once and require non-empty, 100% public routable IPs."""
    infos = socket.getaddrinfo(hostname, port, type=socket.SOCK_STREAM)
    if not infos:
        raise ValueError(f"无法解析目标主机 DNS 记录，已拒绝连接: {hostname}")
    validated: list[str] = []
    for info in infos:
        ip_str = info[4][0]
        # Strip IPv6 zone index if present (e.g., <ipv6>%en0)
        if "%" in ip_str:
            raise ValueError(f"目标主机解析到带作用域标识的非公网 IP，已拦截 SSRF: {ip_str}")
        resolved_ip = ipaddress.ip_address(ip_str)
        if not _is_public_ip(resolved_ip):
            raise ValueError(f"目标主机解析到非公网/私网/过渡 IP，已拦截 SSRF: {resolved_ip}")
        norm = str(resolved_ip)
        if norm not in validated:
            validated.append(norm)
    if not validated:
        raise ValueError(f"目标主机未返回有效公网 IP: {hostname}")
    return validated


def validate_acrcloud_url(raw_host: str, *, resolve_dns: bool = False) -> str:
    """Strictly validate ACRCLOUD_HOST to prevent SSRF, plaintext HTTP, bare IPs, and credential leaks."""
    text = raw_host.strip()
    if not text:
        raise ValueError("ACRCLOUD_HOST 不能为空。")
    if any(ord(ch) < 32 or ord(ch) == 127 or ch.isspace() for ch in text):
        raise ValueError("ACRCLOUD_HOST 包含非法空白或控制字符。")

    candidate = text if "://" in text else f"https://{text}"
    parsed = urllib.parse.urlparse(candidate)
    if parsed.scheme.lower() != "https":
        raise ValueError(f"ACRCLOUD_HOST 仅允许 https 协议，拒绝: {parsed.scheme}")
    if parsed.username or parsed.password or "@" in (parsed.netloc or ""):
        raise ValueError("ACRCLOUD_HOST 禁止包含 userinfo 认证信息。")
    if parsed.query or parsed.fragment or parsed.params:
        raise ValueError("ACRCLOUD_HOST 禁止携带查询参数或片段。")
    if parsed.path not in {"", "/", "/v1/identify"}:
        raise ValueError(f"ACRCLOUD_HOST 仅允许固定路径 /v1/identify，拒绝: {parsed.path}")

    raw_hostname = (parsed.hostname or "").strip().lower()
    if not raw_hostname or ".." in raw_hostname:
        raise ValueError(f"ACRCLOUD_HOST 包含非法或空主机名: {raw_hostname or raw_host}")
    hostname = raw_hostname[:-1] if raw_hostname.endswith(".") else raw_hostname
    if not hostname or hostname.endswith("."):
        raise ValueError("ACRCLOUD_HOST 缺少有效主机名。")
    if parsed.port not in {None, 443}:
        raise ValueError(f"ACRCLOUD_HOST 仅允许标准 HTTPS 443 端口，拒绝端口: {parsed.port}")

    if hostname == "localhost" or any(hostname.endswith(sfx) for sfx in _LOCAL_DOMAIN_SUFFIXES):
        raise ValueError(f"ACRCLOUD_HOST 禁止指向本地或内网域名: {hostname}")

    is_ip_literal = False
    try:
        ipaddress.ip_address(hostname)
        is_ip_literal = True
    except ValueError:
        pass
    if is_ip_literal:
        raise ValueError(f"ACRCLOUD_HOST 必须使用有效 HTTPS 域名，禁止直接使用裸 IP: {hostname}")

    if not _SAFE_HOSTNAME_RE.match(hostname):
        raise ValueError(f"ACRCLOUD_HOST 非法公网域名格式: {hostname}")

    if resolve_dns:
        _resolve_and_validate_public_ips(hostname, 443)

    return f"https://{hostname}/v1/identify"


def _sanitize_multipart_filename(filename: str) -> str:
    base = Path(filename).name
    cleaned = _FILENAME_SANITIZE_RE.sub("_", base).strip(".")
    return cleaned or "clip.wav"


def _encode_multipart(fields: dict[str, str], file_field: str, filename: str, data: bytes) -> tuple[bytes, str]:
    safe_file_field = _FILENAME_SANITIZE_RE.sub("_", file_field) or "file"
    safe_filename = _sanitize_multipart_filename(filename)
    boundary = f"----VytalMultipart{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for k, v in fields.items():
        safe_k = _FILENAME_SANITIZE_RE.sub("_", str(k))
        chunks.append(f"--{boundary}\r\n".encode("ascii"))
        chunks.append(f'Content-Disposition: form-data; name="{safe_k}"\r\n\r\n'.encode("utf-8"))
        chunks.append(f"{v}\r\n".encode("utf-8"))
    chunks.append(f"--{boundary}\r\n".encode("ascii"))
    chunks.append(
        f'Content-Disposition: form-data; name="{safe_file_field}"; filename="{safe_filename}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n".encode("utf-8")
    )
    chunks.append(data)
    chunks.append(f"\r\n--{boundary}--\r\n".encode("ascii"))
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


def build_acrcloud_signature(
    access_key: str,
    access_secret: str,
    timestamp: str,
    *,
    http_method: str = "POST",
    http_uri: str = "/v1/identify",
    data_type: str = "audio",
    signature_version: str = "1",
) -> str:
    """Compute official ACRCloud Identify API v1 HMAC-SHA1 signature."""
    string_to_sign = "\n".join(
        [http_method, http_uri, access_key, data_type, signature_version, timestamp]
    )
    digest = hmac.new(
        access_secret.encode("utf-8"),
        string_to_sign.encode("utf-8"),
        hashlib.sha1,
    ).digest()
    return base64.b64encode(digest).decode("ascii")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Forbid following HTTP 3xx redirects to prevent cross-origin/SSRF credential leaks."""

    def redirect_request(self, req: Any, fp: Any, code: int, msg: str, headers: Any, newurl: str) -> Any:
        raise urllib.error.HTTPError(
            req.full_url,
            code,
            "HTTP redirects are disallowed for BYOK endpoints",
            headers,
            fp,
        )


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection pinned to a pre-validated public IP while preserving TLS SNI & cert verification."""

    def __init__(
        self,
        host: str,
        port: int | None = None,
        *,
        pinned_ip: str,
        expected_host: str,
        timeout: float | None = None,
        context: ssl.SSLContext | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            host,
            port=port,
            timeout=timeout,
            context=context or ssl.create_default_context(),
            **kwargs,
        )
        self._pinned_ip = pinned_ip
        self._expected_host = expected_host

    def connect(self) -> None:
        sock = socket.create_connection(
            (self._pinned_ip, self.port),
            timeout=self.timeout,
            source_address=self.source_address,
        )
        try:
            self.sock = self._context.wrap_socket(sock, server_hostname=self._expected_host)
        except Exception:
            sock.close()
            raise


class _PinnedHTTPSHandler(urllib.request.HTTPSHandler):
    """HTTPS handler that forces connections to a pre-validated public IP (anti-DNS-Rebinding)."""

    def __init__(
        self,
        *,
        pinned_ip: str,
        expected_host: str,
        context: ssl.SSLContext | None = None,
    ) -> None:
        super().__init__(context=context or ssl.create_default_context())
        self._pinned_ip = pinned_ip
        self._expected_host = expected_host

    def https_open(self, req: urllib.request.Request) -> Any:
        pinned_ip = self._pinned_ip
        expected_host = self._expected_host
        ssl_ctx = self._context

        def _factory(host: str, **kwargs: Any) -> _PinnedHTTPSConnection:
            kwargs.pop("context", None)
            return _PinnedHTTPSConnection(
                host,
                pinned_ip=pinned_ip,
                expected_host=expected_host,
                context=ssl_ctx,
                **kwargs,
            )

        return self.do_open(_factory, req)


def _build_pinned_opener(*, pinned_ip: str, hostname: str) -> urllib.request.OpenerDirector:
    """Build a minimal allowlist OpenerDirector (zero proxy, HTTP, file, FTP, or data handlers)."""
    opener = urllib.request.OpenerDirector()
    for handler in (
        _PinnedHTTPSHandler(pinned_ip=pinned_ip, expected_host=hostname),
        _NoRedirectHandler(),
        urllib.request.HTTPErrorProcessor(),
        urllib.request.HTTPDefaultErrorHandler(),
        urllib.request.UnknownHandler(),
    ):
        opener.add_handler(handler)
    return opener


def _default_http_post(url: str, body: bytes, content_type: str, timeout: float) -> dict[str, Any]:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme.lower() != "https" or not parsed.hostname or parsed.port not in {None, 443}:
        raise ValueError(f"仅允许向标准 HTTPS (443) 公网端点发送请求: {url}")
    raw_hostname = parsed.hostname.strip().lower()
    if ".." in raw_hostname:
        raise ValueError(f"仅允许合法标准域名，拒绝非法连续点号: {raw_hostname}")
    hostname = raw_hostname[:-1] if raw_hostname.endswith(".") else raw_hostname
    if not hostname:
        raise ValueError(f"缺少有效目标域名: {url}")
    validated_ips = _resolve_and_validate_public_ips(hostname, 443)
    pinned_ip = validated_ips[0]

    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": content_type,
            "User-Agent": "vytal-reference-breakdown/1.0",
            "Host": hostname,
        },
        method="POST",
    )
    opener = _build_pinned_opener(pinned_ip=pinned_ip, hostname=hostname)
    with opener.open(req, timeout=timeout) as resp:
        raw = resp.read(MAX_BYOK_RESPONSE_BYTES + 1)
        if len(raw) > MAX_BYOK_RESPONSE_BYTES:
            raise ValueError(
                f"BYOK 响应体超出安全上限 ({MAX_BYOK_RESPONSE_BYTES} 字节)，已中止读取。"
            )
        return json.loads(raw.decode("utf-8"))


def _recognize_acrcloud(
    clip_wav: Path,
    env: dict[str, str],
    timeout: float,
    http_post: Callable[[str, bytes, str, float], dict[str, Any]],
) -> dict[str, Any] | None:
    host = env.get("ACRCLOUD_HOST", "").strip()
    access_key = env.get("ACRCLOUD_ACCESS_KEY", "").strip()
    access_secret = env.get("ACRCLOUD_ACCESS_SECRET", "").strip()
    if not (host and access_key and access_secret):
        return None
    url = validate_acrcloud_url(host, resolve_dns=(http_post is _default_http_post))
    sample_bytes = clip_wav.read_bytes()
    ts = str(int(time.time()))
    sig = build_acrcloud_signature(access_key, access_secret, ts)
    fields = {
        "access_key": access_key,
        "sample_bytes": str(len(sample_bytes)),
        "timestamp": ts,
        "signature": sig,
        "data_type": "audio",
        "signature_version": "1",
    }
    body, content_type = _encode_multipart(fields, "sample", clip_wav.name, sample_bytes)
    payload = http_post(url, body, content_type, timeout)
    music_list = (payload.get("metadata") or {}).get("music") or []
    if not music_list:
        return None
    top = music_list[0]
    artists = ", ".join(a.get("name", "") for a in (top.get("artists") or []) if a.get("name"))
    return {
        "provider": "acrcloud",
        "title": str(top.get("title") or "").strip(),
        "artist": artists,
        "album": str((top.get("album") or {}).get("name") or "").strip(),
        "score": float(top.get("score") or 0.0),
    }


def _recognize_audd(
    clip_wav: Path,
    env: dict[str, str],
    timeout: float,
    http_post: Callable[[str, bytes, str, float], dict[str, Any]],
) -> dict[str, Any] | None:
    api_key = env.get("AUDD_API_KEY", "").strip()
    if not api_key:
        return None
    sample_bytes = clip_wav.read_bytes()
    body, content_type = _encode_multipart(
        {"api_token": api_key, "return": "timecode"},
        "file",
        clip_wav.name,
        sample_bytes,
    )
    payload = http_post("https://api.audd.io/", body, content_type, timeout)
    result = payload.get("result")
    if not isinstance(result, dict) or not result.get("title"):
        return None
    return {
        "provider": "audd",
        "title": str(result.get("title") or "").strip(),
        "artist": str(result.get("artist") or "").strip(),
        "album": str(result.get("album") or "").strip(),
        "score": 85.0,
    }


def _prepare_bounded_clip(
    source_path: Path,
    dest_path: Path,
    *,
    speed: float,
    max_clip_sec: float,
    max_clip_bytes: int,
) -> Path:
    """Always enforce physical duration (<= max_clip_sec) & byte-size bounds in an isolated temp dir."""
    af_args: list[str] = []
    if abs(speed - 1.0) > 1e-3:
        af_args = ["-af", f"atempo={speed:.3f}"]
    safe_dest = assert_safe_output_path(dest_path)
    run_ffmpeg(
        [
            "-y",
            "-i",
            safe_media_arg(source_path),
            *af_args,
            "-t",
            f"{max_clip_sec:.3f}",
            "-vn",
            "-acodec",
            "pcm_s16le",
            "-ar",
            "44100",
            "-ac",
            "1",
            str(safe_dest),
        ]
    )
    size_bytes = safe_dest.stat().st_size
    if size_bytes <= 0:
        raise MediaToolError(f"裁切后的识曲切片为空: {source_path.name}")
    if size_bytes > max_clip_bytes:
        raise MediaToolError(
            f"识曲切片体积 {size_bytes} 字节超出费用/传输护栏上限 {max_clip_bytes} 字节，已拦截。"
        )
    return safe_dest


def recognize_bgm_byok(
    windows: list[dict[str, Any]],
    *,
    enabled: bool = False,
    engines: tuple[str, ...] = ("acrcloud", "audd"),
    speed_factors: tuple[float, ...] = (1.0, 0.95, 0.90),
    guardrails: CostGuardrails | None = None,
    env: dict[str, str] | None = None,
    http_post: Callable[[str, bytes, str, float], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run opt-in official BYOK music recognition with strict physical cost guardrails."""
    rules = guardrails or CostGuardrails()
    source_env = dict(os.environ) if env is None else env
    poster = http_post or _default_http_post

    if not enabled:
        return {
            "status": "disabled_by_default",
            "requests_made": 0,
            "matches": [],
            "message": (
                "官方 BYOK 云端识曲默认关闭（零擅自消费）。"
                "若需开启，请在本地配置 ACRCLOUD_* 或 AUDD_API_KEY 环境变量并显式传入 --enable-byok-recognize。"
            ),
        }

    configured: list[str] = []
    for eng in engines:
        key = eng.strip().lower()
        if key == "acrcloud" and all(
            source_env.get(k, "").strip()
            for k in ("ACRCLOUD_HOST", "ACRCLOUD_ACCESS_KEY", "ACRCLOUD_ACCESS_SECRET")
        ):
            configured.append("acrcloud")
        elif key == "audd" and source_env.get("AUDD_API_KEY", "").strip():
            configured.append("audd")

    if not configured:
        return {
            "status": "skipped_no_byok_key",
            "requests_made": 0,
            "matches": [],
            "message": (
                "未检测到已配置的官方 BYOK 识曲密钥（ACRCLOUD_* / AUDD_API_KEY），"
                "已优雅降级至纯本地离线声学特征分析与自有曲库匹配（0 网络请求、0 费用）。"
            ),
        }

    requests_made = 0
    hits: list[dict[str, Any]] = []
    errors: list[str] = []

    with tempfile.TemporaryDirectory(prefix="vytal_byok_clips_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for w_idx, win in enumerate(windows):
            if requests_made >= rules.max_requests_per_run:
                break
            win_path = Path(win["path"])
            if not win_path.is_file():
                errors.append(f"窗口文件不存在，已跳过: {win_path.name}")
                continue

            # Never trust caller-supplied duration metadata: probe actual physical file duration.
            try:
                media_meta = probe_media(win_path)
            except MediaToolError as exc:
                errors.append(f"窗口 {win_path.name} 物理时长探测失败: {exc}")
                continue
            real_dur = media_meta.duration_sec
            try:
                raw_claimed = win.get("duration_sec")
                claimed_dur = 0.0 if raw_claimed is None else float(raw_claimed)
            except (TypeError, ValueError):
                errors.append(
                    f"窗口 {win_path.name} 申报时长非法 ({win.get('duration_sec')})，已 Fail-Closed 拦截。"
                )
                continue
            if not math.isfinite(real_dur) or real_dur <= 0.0:
                errors.append(
                    f"窗口 {win_path.name} 无法测定有效有限正物理时长 ({real_dur})，"
                    "出于费用安全护栏已 Fail-Closed 拦截。"
                )
                continue
            if not math.isfinite(claimed_dur) or claimed_dur < 0.0:
                errors.append(
                    f"窗口 {win_path.name} 申报时长非法 ({claimed_dur})，已 Fail-Closed 拦截。"
                )
                continue
            if max(real_dur, claimed_dur) > rules.max_clip_sec_per_request + 0.05:
                errors.append(
                    f"窗口 {win_path.name} 实测物理时长 {real_dur:.2f}s（申报 {claimed_dur:.2f}s）"
                    f"超出费用护栏上限 {rules.max_clip_sec_per_request:.1f}s，已拦截。"
                )
                continue

            matched_this_window = False
            for s_idx, speed in enumerate(speed_factors):
                if requests_made >= rules.max_requests_per_run or matched_this_window:
                    break
                bounded_clip = tmp_root / f"w{w_idx:02d}_s{s_idx:02d}.wav"
                try:
                    probe_file = _prepare_bounded_clip(
                        win_path,
                        bounded_clip,
                        speed=speed,
                        max_clip_sec=rules.max_clip_sec_per_request,
                        max_clip_bytes=rules.max_clip_bytes_per_request,
                    )
                except MediaToolError as exc:
                    errors.append(f"窗口 {win_path.name} 切片准备失败: {exc}")
                    break

                for eng in configured:
                    if requests_made >= rules.max_requests_per_run:
                        break
                    requests_made += 1
                    try:
                        if eng == "acrcloud":
                            res = _recognize_acrcloud(probe_file, source_env, rules.http_timeout_sec, poster)
                        else:
                            res = _recognize_audd(probe_file, source_env, rules.http_timeout_sec, poster)
                    except (
                        urllib.error.URLError,
                        http.client.HTTPException,
                        OSError,
                        ValueError,
                        MediaToolError,
                    ) as exc:
                        errors.append(f"{eng} 请求失败: {exc}")
                        continue
                    if res and res.get("title"):
                        hits.append({**res, "window": win_path.name, "speed_factor": speed})
                        matched_this_window = True
                        break

            if len(hits) >= 2:
                # Early stop once consensus across 2 windows is reached.
                break

    # Majority vote aggregation by normalized (title, artist)
    vote_buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for hit in hits:
        key = (hit["title"].lower(), hit["artist"].lower())
        vote_buckets.setdefault(key, []).append(hit)

    ranked = sorted(
        vote_buckets.values(),
        key=lambda items: (len(items), max(i["score"] for i in items)),
        reverse=True,
    )
    consensus = None
    if ranked:
        top_group = ranked[0]
        consensus = {
            "title": top_group[0]["title"],
            "artist": top_group[0]["artist"],
            "album": top_group[0].get("album", ""),
            "votes": len(top_group),
            "providers": sorted({i["provider"] for i in top_group}),
            "best_score": max(i["score"] for i in top_group),
        }

    return {
        "status": "matched" if consensus else "no_match",
        "providers_attempted": configured,
        "requests_made": requests_made,
        "max_requests_guardrail": rules.max_requests_per_run,
        "consensus": consensus,
        "matches": hits,
        "errors": errors,
    }


def analyze_bgm_bundle(
    bgm_wav: Path,
    bgm_dir: Path,
    *,
    vocals_wav: Path | None = None,
    window_sec: float = 14.0,
    window_count: int = 3,
    target_lufs: float = -14.0,
    enable_byok_recognize: bool = False,
    byok_engines: tuple[str, ...] = ("acrcloud", "audd"),
    speed_factors: tuple[float, ...] = (1.0, 0.95, 0.90),
    local_bgm_dir: Path | None = None,
    guardrails: CostGuardrails | None = None,
) -> dict[str, Any]:
    """Run complete local BGM boosting, acoustic profiling, local matching, and opt-in BYOK."""
    from .acoustic import match_local_library

    safe_bgm_dir = validate_output_dir(bgm_dir)
    windows_info = select_bgm_windows(
        bgm_wav,
        safe_bgm_dir / "windows",
        vocals_wav=vocals_wav,
        window_sec=window_sec,
        window_count=window_count,
        target_lufs=target_lufs,
    )
    boosted_path = Path(windows_info["bgm_boosted_path"])
    profile = extract_acoustic_profile(boosted_path)
    public_profile = {k: v for k, v in profile.items() if not k.startswith("_")}
    style_guidance = build_offline_style_guidance(public_profile)

    byok_result = recognize_bgm_byok(
        windows_info["windows"],
        enabled=enable_byok_recognize,
        engines=byok_engines,
        speed_factors=speed_factors,
        guardrails=guardrails,
    )

    local_library_result: dict[str, Any] | None = None
    if local_bgm_dir is not None:
        local_library_result = match_local_library(boosted_path, local_bgm_dir, top_k=5)

    return {
        "bgm_boosted_path": windows_info["bgm_boosted_path"],
        "loudnorm": windows_info["loudnorm"],
        "windows": windows_info["windows"],
        "acoustic_profile": public_profile,
        "byok_recognition": byok_result,
        "local_library_match": local_library_result,
        "offline_style_guidance": style_guidance,
        "audio_downloads_performed": 0,
    }
