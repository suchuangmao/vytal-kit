# Vytal Kit (`vytal-kit`)

[![License](https://img.shields.io/badge/License-Apache--2.0-blue.svg)](./LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-green.svg)](#快速开始)

**Vytal 官方本地音视频拆解工具箱**——一键提取干净人声、分析配乐节拍与镜头节奏，输出标准化 JSON 蓝图直接喂给 AI 视频工作流复刻同款。

**Local video & audio breakdown toolkit for Vytal** — extract clean vocals, analyze BGM rhythm & shot pacing, and feed structured JSON blueprints straight into AI video workflows.

> **Vytal 三层轻重分离官方生态（双向直连）**
> - **官方总入口（Official Hub）**：[suchuangmao/vytal](https://github.com/suchuangmao/vytal)
> - **层 1 · 公开视频工作流技能（0 重依赖编排）**：[agent.ai-tools.cn/video-workflow-skill](https://agent.ai-tools.cn/video-workflow-skill)
> - **层 2 · 轻量主 CLI（`vytal`，仅需 Node 18+）**：[agent.ai-tools.cn/vytal-cli/guide.md](https://agent.ai-tools.cn/vytal-cli/guide.md)
> - **层 3 · 本地重媒体拆解引擎（本仓，`vytal-kit`）**：[suchuangmao/vytal-kit](https://github.com/suchuangmao/vytal-kit)

本仓库从零独立编写，坚持 **0 GPL / 0 LGPL / 0 CC-BY-NC 依赖、0 捆绑第三方 AI 模型权重、0 逆向私有接口、0 版权音频下载、0 擅自付费/克隆** 的商业合规底座，承接系统 `ffmpeg`/`ffprobe` + Python/NumPy 本地重媒体分析与可选隔离语音分离，并输出稳定版本化 `report.json`（含 `schema_version` 与永久锁定 `auto_cloned: false`）供 Vytal 公开技能与轻量主 CLI 无缝消费。

---

## 核心能力全景

1. **媒体安全探测与无损抽轨（纯系统 `ffmpeg`/`ffprobe` subprocess）**
   - 仅接受本地合法文件（内置 URL 抓取拦截与目录防呆）、流式 64KB `artifact_sha256` 校验、不兼容私有视频编码（如 `bvc2`）预警、无损 `44.1kHz stereo WAV` 抽轨。
2. **合规可商用人声/伴奏分离与语音净化**
   - **L0/L1 开箱即用通道 (`ffmpeg_dsp`)**：零外部 AI 模型依赖，直接通过系统 FFmpeg Mid/Side 与频段塑形分离，并在报告中诚实标注 `quality_tier: "fallback_dsp"`；
   - **可选独立外部 AI 引擎（不在 `pyproject.toml` 声明，由用户按需在隔离环境自装并自核上游传递依赖）**：
     - `DeepFilterNet`（**MIT / Apache-2.0** 双许可，推荐独立 Rust `deepFilter` CLI 做轻量 CPU 降噪）
     - `ClearerVoice-Studio`（代码与官方 `MossFormer2_SE_48K` 权重为 **Apache-2.0**；其上游 PyPI 包传递依赖 LGPL-2.1 音频 I/O 库，故不纳入本包依赖，详见 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)）
     - `Spleeter`（代码 **MIT**，支持 Python 3.8–3.11；预训练权重商用再分发请核验上游条款）
     - `external_cli`（工具中立本地插件协议，支持 `--external-separator-cmd` 与可选 `--model-path`）
3. **自适应降噪、-16 LUFS 归一化与 20ms 气口 6 维 Top-3 干声精选**
   - 按 `p5` 底噪自动选择 `afftdn` 参数防止吞字头；
   - 双遍线性 EBU R128 归一化至 **`-16.0 LUFS / -1.5 dBTP`**；
   - `20ms` 步长气口吸附 + **6 维透明评分**（边界停顿深度、完整句连续度与 `<0.75s` 碎词惩罚、全局/`p10` SNR 与尖峰抑制、前 2.0s 开口纯净度、内部气口残噪底噪、韵律稳态）精选非重叠 Top-3 完整句；
   - 导出前施加 **`15ms` 淡入 / `25ms` 淡出**，并输出永久锁定 `auto_cloned: false` 的 `clone_readiness_check`。
4. **BGM 离线纯 NumPy 色度声学核对 + 默认关闭的官方 BYOK 识曲**
   - BGM 提响至 `-14.0 LUFS` 并智能挑选高能量低串音窗口；
   - 纯 NumPy 12-bin Chroma FFT（无 NumPy 环境自动切纯 stdlib Goertzel 精确兜底）计算最佳偏移余弦相似度、背景区分度 `z_score`、起音包络相关性 `onset_corr`、BPM 与 `music_breaks` 断点；
   - 支持纯离线扫描用户自有合规曲库（`match-library`）与双轨核对（`verify-match`）；
   - 官方 BYOK 识曲适配器（**ACRCloud Identify API v1**、**AudD Official API**）默认关闭，需用户自配 Key 并显式 `--enable-byok-recognize`，内置单窗 `<=20s` 与请求次数硬护栏，无 Key 时自动输出离线风格配乐提示词。
5. **纯净视觉物理探针与音画时间轴对齐（零第三方解码绑定库）**
   - 纯系统 `ffmpeg` 轻量 `96x54@5fps RGB24` 管道实时测量镜头硬切/转场点、5fps MAD 动量（反静态 PPT）、画面亮度分布（p10/p50/p90）、Top-5 主色调 HEX/色温、上下/左右黑边探测、可选均匀关键帧抽图；
   - 自动将视觉切点、人声边界与 BGM 断点映射到同一时间轴计算卡点率。
6. **企业级合规安全机制**
   - 首次运行强制合规与声音权确认闸门（支持 `--accept-compliance-terms`）；
   - `--ephemeral` 零留存模式（临时媒体用毕即焚，仅留结构化报告）；
   - 内置 `scripts/check_compliance.py` 全仓自动化 Fail-Closed 许可合规与敏感信息防护门禁。

---

## 快速开始

### 前置依赖
- Python `>= 3.9`（核心加速推荐安装 `numpy`，亦支持无 `numpy` 的纯标准库 L0 零依赖运行）
- 系统已安装 `ffmpeg` 与 `ffprobe`：
  - macOS：`brew install ffmpeg`
  - Ubuntu / Debian：`sudo apt-get install -y ffmpeg`
  - Windows：`winget install Gyan.FFmpeg`

### 安装

```bash
# 推荐：一行独立工具安装（隔离环境，不污染全局 Python）
uv tool install git+https://github.com/suchuangmao/vytal-kit

# 或使用 pip 安装（仅 BSD-3 的 numpy，0 GPL / 0 LGPL / 0 非商用依赖）
pip install git+https://github.com/suchuangmao/vytal-kit

# 本地源码开发安装
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

> 注：CLI 主命令为 `vytal-kit`（同时保留别名 `vytal-breakdown` 向后兼容）。如需在本地启用可选 AI 降噪/分离引擎（如 Rust `deepFilter` CLI 或独立环境中的 `ClearerVoice-Studio` / `Spleeter`），请另行在独立环境安装并核验上游许可证（详见 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)）。

### 常用命令

```bash
# 1. 环境、引擎与 BYOK 环境变量配置状态自检（隐藏密钥明文）
vytal-kit doctor --json

# 2. 查看完整合规声明与声音权边界
vytal-kit compliance-info

# 3. 完整拆解一条本地合法参考视频（L0/L1 开箱可跑）
vytal-kit breakdown "./demo.mp4" \
  --vocal-clip-sec 15 --vocal-candidates 3 --keyframes 8 \
  -o "./outputs/demo" --accept-compliance-terms --json

# 4. 零留存模式（用毕自动清理中间音频，仅保留 JSON/MD 报告）
vytal-kit breakdown "./demo.mp4" --ephemeral \
  -o "./outputs/demo_report" --accept-compliance-terms --json

# 5. 双轨纯 NumPy 色度声学核对
vytal-kit verify-match "./outputs/demo/04_bgm/bgm_boosted.wav" "./my_bgm/track01.wav" \
  --accept-compliance-terms --json

# 6. 纯离线匹配用户自有合规曲库目录
vytal-kit match-library "./outputs/demo/04_bgm/bgm_boosted.wav" \
  --library-dir "./my_bgm" --top-k 5 --accept-compliance-terms --json

# 7. 独立运行纯 FFmpeg 视觉物理探针
vytal-kit probe-visual "./demo.mp4" --keyframes 6 -o "./outputs/frames" \
  --accept-compliance-terms --json
```

### 运行测试与合规门禁

```bash
# 自动化许可白名单、敏感信息防护与合规条款门禁（支持 --extra-denylist-file 加载自定义扩展规则）
python3 scripts/check_compliance.py

# 纯标准库零依赖单测（无需安装 pytest 亦可直接跑通）
PYTHONPATH=src python3 -m unittest discover -s tests -v

# 若已安装 dev 依赖，亦可使用 pytest
pytest
```

### 与 Vytal 官方工作流联动
- 轻量编排与云端渲染请接入 **[Vytal 公开技能](https://agent.ai-tools.cn/video-workflow-skill)** 与 **[轻量主 CLI (`vytal`)](https://agent.ai-tools.cn/vytal-cli/guide.md)**；
- `vytal-kit` 输出的标准 `report.json`（含 `schema_version`、`vocals.candidates`、`bgm`、`visual`、`av_timeline` 与 `auto_cloned: false`）可直接作为上游素材蓝图喂给 Vytal 视频工作流，做到三层解耦、独立演进。

---

## 【合规声明、许可边界与免责条款】

1. **工具中立限定**：本工具为纯本地音视频工程处理与官方开放协议适配工具，不存储、不传输、不分发任何第三方版权音视频素材，不含任何规避技术保护措施、破解平台签名、去除水印或抓取非公开数据的功能。
2. **素材权属与声音权承诺**：使用者承诺仅对本人原创或已获合法书面授权的本地音视频素材使用本工具；依据《民法典》第 1023 条第 2 款与《互联网信息服务深度合成管理规定》第 14 条，严禁用于侵权传播或未经说话人单独书面授权的声音克隆/深度合成，一切版权与声音权合规责任由使用者自行承担。
3. **BYOK 与外部组件**：云端识别及工作流能力均采用 BYOK（Bring Your Own Key）标准开放协议适配，默认关闭且零擅自扣费；使用者须自行向对应官方平台（速创猫 Vytal、ACRCloud、AudD 等）签约获取合法 Key 并遵守其服务条款；本包不捆绑分发 FFmpeg 二进制或未明示商用许可的第三方 AI 模型权重，使用者在商用场景调用外部工具或自备模型权重前须自行核验上游许可证。

详见 [LICENSE](./LICENSE)、[NOTICE](./NOTICE)、[COMPLIANCE_NOTICE.md](./COMPLIANCE_NOTICE.md) 与 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。
