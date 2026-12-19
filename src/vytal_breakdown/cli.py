"""Command-line interface for vytal-kit."""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

from . import __version__
from .acoustic import match_local_library, verify_audio_match
from .compliance import (
    ComplianceError,
    compliance_summary,
    ensure_compliance_accepted,
    validate_local_media_path,
)
from .config import BreakdownConfig, CostGuardrails
from .fs_guard import ensure_safe_dir, is_safe_regular_file
from .media import MediaToolError, extract_audio_wav, probe_media, validate_output_dir
from .pipeline import run_breakdown, run_doctor
from .separation import separate_stems
from .visual_probe import probe_visual_physics
from .vocal_selector import process_and_select_vocals


def _emit(payload: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    if "error" in payload:
        print(f"[ERROR:{payload['error']}] {payload.get('message', '')}", file=sys.stderr)
        if payload.get("guidance"):
            print(payload["guidance"], file=sys.stderr)
        return
    print(json.dumps(payload, ensure_ascii=False, indent=2))


def _parse_speed_factors(raw: str) -> tuple[float, ...]:
    vals: list[float] = []
    for part in raw.split(","):
        s = part.strip()
        if not s:
            continue
        f = float(s)
        if not math.isfinite(f) or not (0.5 <= f <= 2.0):
            raise ValueError(f"变速系数超出范围 [0.5, 2.0]: {f}")
        vals.append(f)
    return tuple(vals) or (1.0,)


def _validate_positive_float(name: str, value: float | None, *, allow_none: bool = False) -> None:
    if value is None and allow_none:
        return
    if value is None or not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"参数 {name} 必须为有限正数，收到: {value}")


def _validate_vocal_params(
    clip_sec: float,
    min_sec: float | None,
    max_sec: float | None,
    candidates: int,
) -> None:
    _validate_positive_float("--vocal-clip-sec", clip_sec)
    _validate_positive_float("--vocal-min-sec", min_sec, allow_none=True)
    _validate_positive_float("--vocal-max-sec", max_sec, allow_none=True)
    if min_sec is not None and max_sec is not None and min_sec > max_sec:
        raise ValueError(f"--vocal-min-sec ({min_sec}) 不能大于 --vocal-max-sec ({max_sec})")
    if candidates < 1:
        raise ValueError(f"--vocal-candidates 必须 >= 1，收到: {candidates}")
def _add_compliance_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--accept-compliance-terms",
        action="store_true",
        help="显式确认同意《合规声明、许可边界与声音权自证条款》（非交互模式必选）",
    )
    parser.add_argument(
        "--state-dir",
        type=str,
        default=None,
        help="自定义合规确认状态目录（默认 ~/.config/vytal-kit）",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vytal-kit",
        description="Vytal 官方本地音视频拆解工具箱（vytal-kit）— 提取干净人声、分析配乐节拍与镜头节奏（Apache-2.0）",
        epilog="Vytal 官方生态：总入口 https://github.com/suchuangmao/vytal ｜公开技能 https://agent.ai-tools.cn/video-workflow-skill ｜轻量主 CLI https://agent.ai-tools.cn/vytal-cli/guide.md",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser(
        "doctor",
        help="检测系统环境、ffmpeg、计算后端、可用引擎与 BYOK 环境变量配置状态（隐藏密钥明文）",
    )
    p_doc.add_argument("--json", action="store_true", help="输出 JSON")

    p_comp = sub.add_parser("compliance-info", help="打印完整合规声明、声音权条款与开源边界")
    p_comp.add_argument("--json", action="store_true", help="输出 JSON")

    p_brk = sub.add_parser("breakdown", help="执行完整参考视频/音频拆解流水线")
    p_brk.add_argument("input_path", help="本地合法视频或音频文件路径（禁止在线 URL）")
    p_brk.add_argument("-o", "--output", default=None, help="输出目录路径")
    p_brk.add_argument("--engine", default="auto", help="分离引擎: auto|ffmpeg_dsp|clearervoice|deepfilternet|spleeter|external_cli")
    p_brk.add_argument("--external-separator-cmd", default=None, help="external_cli 命令模板")
    p_brk.add_argument("--model-path", default=None, help="可选自备模型权重路径（BYOM，须自行核验商用许可）")
    p_brk.add_argument("--vocal-clip-sec", type=float, default=15.0, help="目标干声精选时长（秒）")
    p_brk.add_argument("--vocal-min-sec", type=float, default=None, help="干声最小时长（秒）")
    p_brk.add_argument("--vocal-max-sec", type=float, default=None, help="干声最大时长（秒）")
    p_brk.add_argument("--vocal-candidates", type=int, default=3, help="非重叠干声备选数量")
    p_brk.add_argument("--keyframes", type=int, default=0, help="均匀提取关键帧数量（0 表示不落盘图片）")
    p_brk.add_argument("--skip-separate", action="store_true", help="跳过人声/BGM 分离")
    p_brk.add_argument("--skip-visual", action="store_true", help="跳过视觉物理探针")
    p_brk.add_argument("--local-bgm-dir", default=None, help="用户自有合规本地曲库目录（纯离线 Chroma 匹配）")
    p_brk.add_argument("--enable-byok-recognize", action="store_true", help="显式开启官方 BYOK 云端识曲（默认关闭）")
    p_brk.add_argument("--byok-engines", default="acrcloud,audd", help="官方 BYOK 引擎优先级（逗号分隔）")
    p_brk.add_argument("--speed-factors", default="1.0,0.95,0.90", help="BYOK 变速补偿系数")
    p_brk.add_argument("--max-byok-requests", type=int, default=6, help="单次运行 BYOK 最大请求上限")
    p_brk.add_argument("--reuse", action="store_true", help="复用已有 02_stems/ 音轨跳过重复分离")
    p_brk.add_argument("--ephemeral", action="store_true", help="零留存模式：中间音视频用毕即焚，仅留结构化报告")
    p_brk.add_argument("--json", action="store_true", help="输出 JSON")
    _add_compliance_flags(p_brk)

    p_sep = sub.add_parser("separate", help="仅执行人声与 BGM 合规分离")
    p_sep.add_argument("input_path", help="本地合法音视频文件路径")
    p_sep.add_argument("-o", "--output", required=True, help="输出目录")
    p_sep.add_argument(
        "--engine",
        default="auto",
        help="分离引擎: auto|ffmpeg_dsp|clearervoice|deepfilternet|spleeter|external_cli",
    )
    p_sep.add_argument("--external-separator-cmd", default=None, help="external_cli 命令模板")
    p_sep.add_argument("--model-path", default=None, help="可选 BYOM 模型路径")
    p_sep.add_argument("--reuse", action="store_true", help="复用已有 02_stems/ 分离结果并跳过重复抽轨")
    p_sep.add_argument("--json", action="store_true", help="输出 JSON")
    _add_compliance_flags(p_sep)

    p_voc = sub.add_parser("select-vocals", help="对已分离干声做自适应降噪、-16 LUFS 与 Top-3 气口精选")
    p_voc.add_argument("vocals_path", help="本地人声 WAV 文件路径")
    p_voc.add_argument("-b", "--bgm", default=None, help="可选同期伴奏 WAV 路径用于串音 SNR 评分")
    p_voc.add_argument("-o", "--output", required=True, help="输出目录")
    p_voc.add_argument("--vocal-clip-sec", type=float, default=15.0, help="目标干声精选时长（秒）")
    p_voc.add_argument("--vocal-min-sec", type=float, default=None, help="干声最小时长（秒）")
    p_voc.add_argument("--vocal-max-sec", type=float, default=None, help="干声最大时长（秒）")
    p_voc.add_argument("--vocal-candidates", type=int, default=3, help="非重叠干声备选数量")
    p_voc.add_argument("--json", action="store_true", help="输出 JSON")
    _add_compliance_flags(p_voc)

    p_ver = sub.add_parser("verify-match", help="独立双轨纯 NumPy 色度声学二次核对")
    p_ver.add_argument("reference_audio", help="参考音频路径")
    p_ver.add_argument("candidate_audio", help="候选音频路径")
    p_ver.add_argument("--json", action="store_true", help="输出 JSON")
    _add_compliance_flags(p_ver)

    p_lib = sub.add_parser("match-library", help="纯离线比对用户自有合规本地曲库")
    p_lib.add_argument("reference_audio", help="参考 BGM 音频路径")
    p_lib.add_argument("--library-dir", required=True, help="用户自有合规曲库目录")
    p_lib.add_argument("--top-k", type=int, default=5, help="返回最相似曲目的前 K 条结果")
    p_lib.add_argument("--json", action="store_true", help="输出 JSON")
    _add_compliance_flags(p_lib)

    p_vis = sub.add_parser("probe-visual", help="纯 FFmpeg 视觉物理探针（切点、亮度、主色调、关键帧）")
    p_vis.add_argument("video_path", help="本地合法视频路径")
    p_vis.add_argument("--keyframes", type=int, default=0, help="均匀提取关键帧数量（0 表示不落盘图片）")
    p_vis.add_argument("-o", "--output", default=None, help="关键帧输出目录")
    p_vis.add_argument("--json", action="store_true", help="输出 JSON")
    _add_compliance_flags(p_vis)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    as_json = bool(getattr(args, "json", False))
    state_dir = Path(args.state_dir).expanduser() if getattr(args, "state_dir", None) else None

    try:
        if args.command == "doctor":
            _emit(run_doctor(), as_json=True if as_json else True)
            return 0

        if args.command == "compliance-info":
            info = compliance_summary()
            if as_json:
                _emit(info, as_json=True)
            else:
                print(info["declaration"])
                print()
                print(info["voice_rights_notice"])
            return 0

        if args.command == "breakdown":
            _validate_vocal_params(
                args.vocal_clip_sec, args.vocal_min_sec, args.vocal_max_sec, args.vocal_candidates
            )
            if args.keyframes < 0:
                raise ValueError(f"--keyframes 不能为负数，收到: {args.keyframes}")
            if args.max_byok_requests < 1:
                raise ValueError(f"--max-byok-requests 必须 >= 1，收到: {args.max_byok_requests}")
            cfg = BreakdownConfig(
                vocal_target_sec=args.vocal_clip_sec,
                vocal_min_sec=args.vocal_min_sec,
                vocal_max_sec=args.vocal_max_sec,
                vocal_candidates=args.vocal_candidates,
                keyframes=args.keyframes,
                separator_engine=args.engine,
                external_separator_cmd=args.external_separator_cmd,
                model_path=args.model_path,
                skip_separate=args.skip_separate,
                skip_visual=args.skip_visual,
                enable_byok_recognize=args.enable_byok_recognize,
                byok_engines=tuple(e.strip() for e in args.byok_engines.split(",") if e.strip()),
                speed_factors=_parse_speed_factors(args.speed_factors),
                local_bgm_dir=args.local_bgm_dir,
                reuse=args.reuse,
                ephemeral=args.ephemeral,
                guardrails=CostGuardrails(max_requests_per_run=args.max_byok_requests),
            )
            result = run_breakdown(
                args.input_path,
                args.output,
                config=cfg,
                accept_compliance_terms=args.accept_compliance_terms,
                state_dir=state_dir,
                interactive=(False if as_json else None),
            )
            _emit(result, as_json=True)
            return 0

        ensure_compliance_accepted(
            accept_flag=args.accept_compliance_terms,
            state_dir=state_dir,
            interactive=(False if as_json else None),
        )

        if args.command == "separate":
            media_path = validate_local_media_path(args.input_path)
            media_info = probe_media(media_path)
            if not media_info.has_audio:
                raise MediaToolError(
                    f"输入文件不包含音频流（无音轨），无法执行人声/BGM 分离: {media_path.name}。"
                    "如需仅分析画面，请改用 `vytal-kit probe-visual`。"
                )
            extract_channels = 1 if media_info.channels == 1 else 2
            out_dir = ensure_safe_dir(args.output)
            src_wav = out_dir / "01_source.wav"
            stems_dir = out_dir / "02_stems"
            vocals_stem = stems_dir / "vocals.wav"
            bgm_stem = stems_dir / "bgm.wav"
            if not (
                args.reuse
                and is_safe_regular_file(vocals_stem)
                and is_safe_regular_file(bgm_stem)
            ):
                extract_audio_wav(
                    media_path, src_wav, sample_rate=44100, channels=extract_channels
                )
            res = separate_stems(
                src_wav,
                stems_dir,
                engine=args.engine,
                external_cmd=args.external_separator_cmd,
                model_path=args.model_path,
                reuse=args.reuse,
            )
            _emit(res.to_dict(), as_json=True)
            return 0

        if args.command == "select-vocals":
            _validate_vocal_params(
                args.vocal_clip_sec, args.vocal_min_sec, args.vocal_max_sec, args.vocal_candidates
            )
            v_path = validate_local_media_path(args.vocals_path)
            b_path = validate_local_media_path(args.bgm) if args.bgm else None
            out_dir = validate_output_dir(args.output)
            res = process_and_select_vocals(
                v_path,
                out_dir,
                bgm_wav=b_path,
                target_sec=args.vocal_clip_sec,
                min_sec=args.vocal_min_sec,
                max_sec=args.vocal_max_sec,
                max_candidates=args.vocal_candidates,
            )
            _emit(res, as_json=True)
            return 0

        if args.command == "verify-match":
            ref_path = validate_local_media_path(args.reference_audio)
            cand_path = validate_local_media_path(args.candidate_audio)
            _emit(verify_audio_match(ref_path, cand_path), as_json=True)
            return 0

        if args.command == "match-library":
            if args.top_k < 1:
                raise ValueError(f"--top-k 必须 >= 1，收到: {args.top_k}")
            ref_path = validate_local_media_path(args.reference_audio)
            lib_dir = Path(args.library_dir).expanduser().resolve()
            _emit(match_local_library(ref_path, lib_dir, top_k=args.top_k), as_json=True)
            return 0

        if args.command == "probe-visual":
            if args.keyframes < 0:
                raise ValueError(f"--keyframes 不能为负数，收到: {args.keyframes}")
            vid_path = validate_local_media_path(args.video_path)
            frames_dir = validate_output_dir(args.output) if args.output else None
            _emit(
                probe_visual_physics(vid_path, frames_dir=frames_dir, keyframes=args.keyframes),
                as_json=True,
            )
            return 0

    except ComplianceError as exc:
        _emit(exc.to_dict(), as_json=as_json)
        return 2
    except (MediaToolError, ValueError, OSError) as exc:
        _emit({"error": "RUNTIME_ERROR", "message": str(exc)}, as_json=as_json)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
