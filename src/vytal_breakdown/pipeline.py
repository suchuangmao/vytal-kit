"""End-to-end local breakdown pipeline, doctor diagnostics, and report generation."""

from __future__ import annotations

import json
import platform
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .compliance import (
    VOICE_RIGHTS_NOTICE_CN,
    compliance_summary,
    ensure_compliance_accepted,
    validate_local_media_path,
)
from .config import BreakdownConfig, inspect_byok_env_status, load_dotenv_file
from .fs_guard import ensure_safe_dir, is_safe_regular_file, safe_copy_file, safe_write_text
from .media import (
    MediaToolError,
    compute_backend_name,
    extract_audio_wav,
    get_tool_version,
    has_numpy,
    probe_media,
)
from .recognize import analyze_bgm_bundle
from .separation import detect_available_engines, separate_stems
from .visual_probe import build_av_timeline_summary, probe_visual_physics
from .vocal_selector import process_and_select_vocals


def run_doctor() -> dict[str, Any]:
    """Inspect local runtime, ffmpeg/ffprobe, numerical backend, engines, and redacted BYOK env."""
    load_dotenv_file()
    ffmpeg_ver = get_tool_version("ffmpeg")
    ffprobe_ver = get_tool_version("ffprobe")
    return {
        "package": "vytal-kit",
        "version": __version__,
        "schema_version": "1.0.0",
        "cli_commands": ["vytal-kit", "vytal-breakdown"],
        "python": {
            "version": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
        "numerical_backend": {
            "active": compute_backend_name(),
            "numpy_available": has_numpy(),
        },
        "system_tools": {
            "ffmpeg": {"available": ffmpeg_ver is not None, "version": ffmpeg_ver},
            "ffprobe": {"available": ffprobe_ver is not None, "version": ffprobe_ver},
        },
        "separation_engines": detect_available_engines(),
        "byok_status": inspect_byok_env_status(),
        "compliance": compliance_summary(),
    }


def render_markdown_report(report: dict[str, Any]) -> str:
    """Render a concise human-readable Chinese breakdown verification report."""
    media = report.get("media") or {}
    sep = report.get("separation") or {}
    vocals = report.get("vocals") or {}
    bgm = report.get("bgm") or {}
    visual = report.get("visual") or {}
    av = report.get("av_timeline") or {}
    cands = vocals.get("candidates") or []

    lines: list[str] = [
        "# Vytal 本地参考视频/音频拆解报告",
        "",
        f"- **生成时间 (UTC)**：`{report.get('generated_at')}`",
        f"- **工具版本**：`vytal-kit {report.get('version')}`（许可：`Apache-2.0`｜计算后端：`{report.get('numerical_backend')}`）",
        f"- **零留存模式 (`--ephemeral`)**：`{report.get('ephemeral')}`",
        f"- **输入指纹 (`artifact_sha256`)**：`{media.get('artifact_sha256')}`",
        f"- **输入时长 / 音视频流**：`{media.get('duration_sec')}s`｜视频 `{media.get('has_video')}`（`{media.get('video_codec')}` {media.get('width')}x{media.get('height')}）｜音频 `{media.get('has_audio')}`（`{media.get('audio_codec')}` {media.get('sample_rate')}Hz）",
        "",
        f"> {VOICE_RIGHTS_NOTICE_CN}",
        "",
    ]

    if sep:
        lines.extend(
            [
                "## 1. 人声 / 伴奏分离与降噪引擎",
                f"- **引擎**：`{sep.get('engine')}`（`quality_tier={sep.get('quality_tier')}`｜AI 分离：`{sep.get('is_ai_separation')}`｜复用：`{sep.get('reused')}`）",
                f"- **许可边界**：{sep.get('license_note')}",
            ]
        )
        for note in sep.get("notes") or []:
            lines.append(f"- 说明：{note}")
        lines.append("")

    if vocals:
        ln = vocals.get("loudnorm") or {}
        dn = vocals.get("denoise") or {}
        cr = vocals.get("clone_readiness_check") or {}
        lines.extend(
            [
                "## 2. 干声提纯与 Top-3 完整句精选（严禁自动克隆）",
                f"- **自适应降噪档位**：`{dn.get('profile')}`（底噪 `p5={dn.get('p5_noise_floor_db')} dB`，滤镜：`{', '.join(dn.get('filters') or [])}`）",
                f"- **EBU R128 归一化**：模式 `{ln.get('mode')}`｜实测 `{ln.get('verified_lufs')} LUFS / {ln.get('verified_true_peak_dbtp')} dBTP`",
                f"- **合规闸门 (`clone_readiness_check`)**：`auto_cloned={cr.get('auto_cloned')}`、`requires_legal_consent={cr.get('requires_legal_consent')}`、`technical_ready={cr.get('technical_ready')}`",
                "",
                "| 排名 | 区间 (s) | 时长 (s) | 气口吸附 | 总分 | 头/尾停顿 (ms) | 切点电平 (dB) | SNR / p10 / 开口2s (dB) | 实测 LUFS |",
                "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for c in cands:
            lines.append(
                f"| #{c['rank']} | {c['start_sec']}–{c['end_sec']} | {c['duration_sec']} | "
                f"`{c['boundary_snapped']}` | **{c['total_score']}** | "
                f"{c['head_pause_ms']} / {c['tail_pause_ms']} | "
                f"{c['edge_start_db']} / {c['edge_end_db']} | "
                f"{c['snr_db']} / {c['p10_snr_db']} / {c['opening_snr_db']} | "
                f"{c.get('measured_lufs')} |"
            )
        lines.append("")

    if bgm:
        ap = bgm.get("acoustic_profile") or {}
        byok = bgm.get("byok_recognition") or {}
        style = bgm.get("offline_style_guidance") or {}
        lines.extend(
            [
                "## 3. BGM 声学特征、自有曲库比对与可选官方 BYOK 识曲",
                f"- **离线不可逆特征**：估计 BPM `{ap.get('estimated_bpm')}`｜主调 `{ap.get('dominant_pitch_class')}`｜频谱质心 `{ap.get('spectral_centroid_hz')} Hz`｜检测到音乐断点 `{len(ap.get('music_breaks') or [])}` 处",
                f"- **官方 BYOK 状态**：`{byok.get('status')}`（请求数 `{byok.get('requests_made', 0)}`，音频下载数 `0`）",
                f"- **合规原创配乐提示词**：{style.get('vytal_native_music_prompt')}",
                "",
            ]
        )

    if visual and visual.get("has_video"):
        mot = visual.get("motion") or {}
        bri = visual.get("brightness_distribution") or {}
        colors = ", ".join(f"{c['hex']}({int(c['ratio']*100)}%)" for c in (visual.get("dominant_colors") or []))
        lines.extend(
            [
                "## 4. 视觉物理探针与音画时间轴对齐",
                f"- **镜头切点与动量**：共检测到 `{visual.get('scene_cut_count')}` 处切点/转场｜5fps MAD 均值 `{mot.get('mad5_mean')}`（静态 PPT 风险：`{mot.get('is_static_ppt_risk')}`）",
                f"- **画面亮度与主色调**：亮度均值 `{bri.get('luma_mean')}`（`{bri.get('bucket')}`，p10/p50/p90 = {bri.get('luma_p10')}/{bri.get('luma_p50')}/{bri.get('luma_p90')}）｜色温 `{visual.get('color_temperature')}`｜主色：{colors}",
                f"- **音画对齐摘要**：平均镜头时长 `{av.get('average_shot_duration_sec')}s`｜切点落入 `±{av.get('sync_tolerance_sec')}s` 音轨锚点命中率 `{av.get('av_sync_hit_rate')}`",
                "",
            ]
        )

    return "\n".join(lines) + "\n"


def run_breakdown(
    input_path: str | Path,
    output_dir: str | Path | None = None,
    *,
    config: BreakdownConfig | None = None,
    accept_compliance_terms: bool = False,
    state_dir: Path | None = None,
    interactive: bool | None = None,
) -> dict[str, Any]:
    """Execute full local reference breakdown pipeline."""
    cfg = config or BreakdownConfig()
    # Enforce compliance acknowledgement BEFORE loading any external .env file.
    compliance_ack = ensure_compliance_accepted(
        accept_flag=accept_compliance_terms,
        state_dir=state_dir,
        interactive=interactive,
    )
    load_dotenv_file()
    media_path = validate_local_media_path(input_path)
    if cfg.local_bgm_dir:
        lib_check = Path(cfg.local_bgm_dir).expanduser().resolve()
        if not lib_check.is_dir():
            raise MediaToolError(f"--local-bgm-dir 指定的本地曲库目录不存在或不是目录: {lib_check}")
    media_info = probe_media(media_path)

    ts_tag = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    raw_out = (
        Path(output_dir).expanduser()
        if output_dir is not None
        else (Path.cwd() / "outputs" / f"{media_path.stem}_{ts_tag}")
    )
    final_out = ensure_safe_dir(raw_out)

    temp_ctx = tempfile.TemporaryDirectory(prefix="vytal_ephemeral_") if cfg.ephemeral else None
    work_dir = Path(temp_ctx.name) if temp_ctx is not None else final_out

    try:
        separation_report: dict[str, Any] | None = None
        vocals_report: dict[str, Any] | None = None
        bgm_report: dict[str, Any] | None = None
        speech_segments: list[dict[str, Any]] = []
        music_breaks: list[dict[str, Any]] = []

        if media_info.has_audio:
            source_wav = work_dir / "01_source.wav"
            stems_dir = work_dir / "02_stems"
            vocals_stem = stems_dir / "vocals.wav"
            bgm_stem = stems_dir / "bgm.wav"
            extract_channels = 1 if media_info.channels == 1 else 2

            if cfg.skip_separate:
                source_reused = bool(cfg.reuse and is_safe_regular_file(source_wav))
                if not source_reused:
                    extract_audio_wav(
                        media_path, source_wav, sample_rate=44100, channels=extract_channels
                    )
                ensure_safe_dir(stems_dir)
                safe_v = safe_copy_file(source_wav, vocals_stem, root=work_dir)
                safe_b = safe_copy_file(source_wav, bgm_stem, root=work_dir)
                separation_report = {
                    "vocals_path": str(safe_v),
                    "bgm_path": str(safe_b),
                    "engine": "skipped_direct_source",
                    "quality_tier": "direct_source",
                    "is_ai_separation": False,
                    "reused": source_reused,
                    "license_note": "Direct source audio pass-through (--skip-separate).",
                    "notes": [
                        "已复用已有 01_source.wav 并跳过分离（--reuse --skip-separate）。"
                        if source_reused
                        else "已按 --skip-separate 跳过分离，直接使用原始音轨。"
                    ],
                }
            else:
                if not (
                    cfg.reuse
                    and is_safe_regular_file(vocals_stem)
                    and is_safe_regular_file(bgm_stem)
                ):
                    extract_audio_wav(
                        media_path, source_wav, sample_rate=44100, channels=extract_channels
                    )
                sep = separate_stems(
                    source_wav,
                    stems_dir,
                    engine=cfg.separator_engine,
                    external_cmd=cfg.external_separator_cmd,
                    model_path=cfg.model_path,
                    reuse=cfg.reuse,
                )
                separation_report = sep.to_dict()

            already_ai = bool(separation_report.get("enhancer_applied"))
            vocals_report = process_and_select_vocals(
                vocals_stem,
                work_dir / "03_vocals",
                bgm_wav=bgm_stem if not cfg.skip_separate else None,
                already_ai_enhanced=already_ai,
                target_sec=cfg.vocal_target_sec,
                min_sec=cfg.vocal_min_sec,
                max_sec=cfg.vocal_max_sec,
                max_candidates=cfg.vocal_candidates,
                target_lufs=cfg.vocal_target_lufs,
                target_tp=cfg.vocal_true_peak_dbtp,
                fade_in_ms=cfg.fade_in_ms,
                fade_out_ms=cfg.fade_out_ms,
            )
            speech_segments = vocals_report.get("speech_segments") or []

            local_bgm_dir = Path(cfg.local_bgm_dir).expanduser().resolve() if cfg.local_bgm_dir else None
            bgm_report = analyze_bgm_bundle(
                bgm_stem,
                work_dir / "04_bgm",
                vocals_wav=vocals_stem if not cfg.skip_separate else None,
                window_sec=cfg.bgm_window_sec,
                window_count=cfg.bgm_window_count,
                target_lufs=cfg.bgm_target_lufs,
                enable_byok_recognize=cfg.enable_byok_recognize,
                byok_engines=cfg.byok_engines,
                speed_factors=cfg.speed_factors,
                local_bgm_dir=local_bgm_dir,
                guardrails=cfg.guardrails,
            )
            music_breaks = (bgm_report.get("acoustic_profile") or {}).get("music_breaks") or []

        visual_report: dict[str, Any] | None = None
        if media_info.has_video and not cfg.skip_visual:
            frames_dir = None if cfg.ephemeral else (final_out / "06_frames")
            visual_report = probe_visual_physics(
                media_path,
                frames_dir=frames_dir,
                keyframes=0 if cfg.ephemeral else cfg.keyframes,
            )

        av_timeline = build_av_timeline_summary(
            duration_sec=media_info.duration_sec,
            scene_cuts=(visual_report or {}).get("scene_cuts") or [],
            speech_segments=speech_segments,
            music_breaks=music_breaks,
        )

        # In --ephemeral mode, scrub temp media paths since the temp directory is purged on exit.
        if cfg.ephemeral:
            if separation_report:
                separation_report["vocals_path"] = "<ephemeral_purged>"
                separation_report["bgm_path"] = "<ephemeral_purged>"
            if vocals_report:
                vocals_report["vocals_clean_path"] = "<ephemeral_purged>"
                vocals_report["vocals_best_15s_path"] = "<ephemeral_purged>"
                for cand in vocals_report.get("candidates") or []:
                    cand["path"] = "<ephemeral_purged>"
            if bgm_report:
                bgm_report["bgm_boosted_path"] = "<ephemeral_purged>"
                for win in bgm_report.get("windows") or []:
                    win["path"] = "<ephemeral_purged>"

        report: dict[str, Any] = {
            "package": "vytal-kit",
            "version": __version__,
            "schema_version": "1.0.0",
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "numerical_backend": compute_backend_name(),
            "ephemeral": cfg.ephemeral,
            "output_dir": str(final_out),
            "compliance_ack": compliance_ack,
            "media": media_info.to_dict(),
            "separation": separation_report,
            "vocals": vocals_report,
            "bgm": bgm_report,
            "visual": visual_report,
            "av_timeline": av_timeline,
        }

        report_json_path = safe_write_text(
            final_out / "report.json",
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            root=final_out,
        )
        report_md_path = safe_write_text(
            final_out / "report.md",
            render_markdown_report(report),
            root=final_out,
        )
        report["report_json_path"] = str(report_json_path)
        report["report_md_path"] = str(report_md_path)
        return report
    finally:
        if temp_ctx is not None:
            temp_ctx.cleanup()
