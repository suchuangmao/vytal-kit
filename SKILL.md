---
name: vytal-kit
description: Vytal 官方本地音视频拆解工具箱（Apache-2.0）：基于系统 FFmpeg/FFprobe 与纯 Python/NumPy 实现音视频探测、合规人声/伴奏分离与 L0/L1 零模型降级、自适应降噪与 EBU R128 -16 LUFS 归一化、20ms 气口吸附 + 6 维评分精选 Top-3 完整句干声（含 15/25ms 微淡入淡出）、纯离线 12-bin 色度声学核对与自有曲库匹配、默认关闭的官方 BYOK 识曲通道，以及纯净视觉物理探针（关键帧、切点、亮度、主色调与音画对齐）。输出标准化版本化 report.json 衔接 Vytal 公开视频工作流技能与轻量主 CLI；严禁自动触发声音克隆，严禁抓取在线链接或未经用户确认擅自扣费。
---

# Vytal Kit (`vytal-kit`) 标准作业流程（SOP）

**Vytal 官方本地音视频拆解工具箱**——一键提取干净人声、分析配乐节拍与镜头节奏，输出标准化 JSON 直接喂给 AI 视频工作流复刻同款。
**Local video & audio breakdown toolkit for Vytal** — extract clean vocals, analyze BGM rhythm & shot pacing, and feed structured JSON blueprints straight into AI video workflows.

> **工具定位与官方生态互链**：
> - **合规底座**：纯本地音视频工程分析与官方开放协议适配工具（`Apache-2.0`，0 GPL / 0 LGPL / 0 非商用依赖，0 捆绑第三方 AI 权重），仅接受用户拥有合法权利或明确书面授权的**本地音视频文件**。
> - **官方总入口 Hub**：`https://github.com/suchuangmao/vytal`
> - **层 1 · 公开视频工作流技能（0 重依赖编排）**：`https://agent.ai-tools.cn/video-workflow-skill`
> - **层 2 · 轻量主 CLI（`vytal`，仅需 Node 18+）**：`https://agent.ai-tools.cn/vytal-cli/guide.md`
> - **层 3 · 本工具库（`vytal-kit`，同时保留别名 `vytal-breakdown` 兼容）**：`https://github.com/suchuangmao/vytal-kit`

---

## 1. 首次运行合规确认与前置自检（必跑）

### 1.1 环境能力自检（绝不打印任何 API Key 明文）
```bash
vytal-kit doctor --json
```
检查项包括：
- 工具包名、版本与契约号（`package: "vytal-kit"`、`schema_version: "1.0.0"`）；
- Python 版本（`>= 3.9`）与数值计算后端（`numpy` 向量化加速或零依赖 `stdlib_l0` 兜底）；
- 系统 PATH 中的 `ffmpeg` / `ffprobe`（纯外部进程调用，零二进制捆绑）；
- 可用合规分离/降噪引擎：`ffmpeg_dsp`（L0/L1 默认开箱可用）、`deepfilternet`（MIT/Apache-2.0，推荐独立 Rust `deepFilter` CLI）、`clearervoice`（Apache-2.0 代码与权重；独立环境自装，注意上游传递依赖含 LGPL-2.1 音频库）、`spleeter`（MIT 代码，独立环境自装）、`external_cli`（用户自备合规本地插件）；
- 官方 BYOK 环境变量状态（仅显示 `SET` / `missing`）。

### 1.2 首次运行合规确认闸门
首次执行拆解、分离或声学比对前，必须先向用户宣读并取得确认，再传入 `--accept-compliance-terms`（或在用户明确同意后设置环境变量 `VYTAL_KIT_ACCEPT_TERMS=1`，向后兼容 `VYTAL_BREAKDOWN_ACCEPT_TERMS=1`）：
> **[首次运行合规确认]** 本工具仅限处理您拥有合法权利或明确授权的本地音视频文件；依据《民法典》第 1023 条与《深度合成管理规定》第 14 条，严禁用于侵权传播、未经说话人单独书面授权的声音克隆/深度合成，亦禁止绕过任何平台技术保护措施或下载限制；外部模型权重及官方 API (BYOK) 由您自行合规配置并承担费用与授权责任。

---

## 2. 标准调用场景

### 场景 A：完整参考视频拆解（人声干声 + BGM 离线特征 + 视觉物理探针 + 音画对齐）
```bash
vytal-kit breakdown "./demo.mp4" \
  --vocal-clip-sec 15 --vocal-candidates 3 \
  --keyframes 8 -o "./outputs/demo_task" \
  --accept-compliance-terms --json
```
- L0/L1 零外部模型依赖默认即可跑通完整流程（报告明确标注 `quality_tier: "fallback_dsp"`）；
- 若本机隔离环境已自装独立外部引擎（如 Rust `deepFilter` CLI 或 `ClearerVoice-Studio`），`--engine auto` 自动升级语音净化质量；
- 官方 BYOK 识曲**默认关闭**（零网络请求、零费用）。

### 场景 B：零留存模式（`--ephemeral`，用毕即焚中间音视频）
```bash
vytal-kit breakdown "./demo.mp4" \
  --ephemeral -o "./outputs/demo_report_only" \
  --accept-compliance-terms --json
```
- 所有中间抽轨、分离音轨和临时窗口仅存于系统临时目录，结束后立即销毁，输出目录只保留结构化 `report.json` 与 `report.md`。

### 场景 C：复用已分离音轨快速重算 Top-3 干声
```bash
vytal-kit breakdown "./demo.mp4" \
  --reuse --vocal-min-sec 15 --vocal-max-sec 21 \
  --vocal-candidates 3 -o "./outputs/demo_task" \
  --accept-compliance-terms --json
```
- 若 `02_stems/vocals.wav` 与 `02_stems/bgm.wav` 已存在，自动跳过抽轨与分离并先清理旧候选文件。

### 场景 D：纯离线自有合规曲库匹配与双轨色度核对
```bash
# 比对两段本地音频是否为同一首曲目（纯 NumPy 12-bin Chroma FFT + z-score + 起音相关）
vytal-kit verify-match "./outputs/demo_task/04_bgm/bgm_boosted.wav" "./my_licensed_bgm/track_a.wav" \
  --accept-compliance-terms --json

# 扫描用户自有正版/免版税曲库目录按相似度排序
vytal-kit match-library "./outputs/demo_task/04_bgm/bgm_boosted.wav" \
  --library-dir "./my_licensed_bgm" --top-k 5 \
  --accept-compliance-terms --json
```

### 场景 E：按需显式开启官方 BYOK 识曲（仅在用户自配官方 Key 且同意调用时）
```bash
vytal-kit breakdown "./demo.mp4" \
  --enable-byok-recognize --byok-engines "acrcloud,audd" \
  --max-byok-requests 6 -o "./outputs/demo_byok" \
  --accept-compliance-terms --json
```
- 内置硬护栏：单段切片严格 `<= 20s`、默认总请求上限 `<= 6` 次、双窗共识即早停、无 Key 时优雅降级为纯离线声学特征反推配乐提示词，**绝不下载任何第三方版权音频流**。

### 场景 F：独立视觉物理探针（零第三方解码库，纯系统 FFmpeg）
```bash
vytal-kit probe-visual "./demo.mp4" --keyframes 8 -o "./outputs/frames" \
  --accept-compliance-terms --json
```
- 输出：镜头硬切/转场时间戳、5fps MAD 动量与静态 PPT 风险标记、画面亮度分布（p10/p50/p90）、Top-5 主色调 HEX 与色温分类、上下/左右黑边探测。

---

## 3. 干声产出与验收指标（向用户汇报时缺一不可）

标准流水线自动执行：**自适应 `afftdn` 降噪**（按 `p5` 底噪动态切换 `nf=-46:tn=0` / `nf=-38:tn=0` / `nf=-28:tn=1`，避免吞掉字头）→ **双遍线性 EBU R128 `-16.0 LUFS / -1.5 dBTP`** → **20ms 气口吸附 + 6 维评分**（边界停顿深度、完整句连续度与 `<0.75s` 碎词惩罚、全局/`p10` SNR + 尖峰抑制、前 2.0s 开口纯净度、内部气口残噪底噪、韵律稳态）→ **`15ms` 淡入 / `25ms` 淡出**。

交付时必须完整回报：
1. 主推片段 `03_vocals/vocals_best_15s.wav`（默认向上弹性吸附在 `15.0–21.0s` 完整句）与 Top-3 非重叠备选 `03_vocals/candidates/cand_01_*.wav` .. `cand_03_*.wav`；
2. 完整提纯人声 `03_vocals/vocals_clean.wav`、`report.json`（含 `schema_version`）与 `report.md`；
3. 核心指标：`boundary_snapped`、头/尾停顿时长（ms）、切点电平 `edge_start_db / edge_end_db`、`snr_db / p10_snr_db / opening_snr_db`、实测 `measured_lufs`；
4. 合规闸门：`clone_readiness_check` 必须保持 `auto_cloned: false`、`requires_legal_consent: true`。

---

## 4. 对接速创猫 Vytal 官方工作流生态（三层协作契约）

完成本地参考拆解后，可直接将 `report.json` 交还给 **层 1 公开技能**（`https://agent.ai-tools.cn/video-workflow-skill`）或 **层 2 轻量主 CLI**（`https://agent.ai-tools.cn/vytal-cli/guide.md`）在 Vytal 云端画布构建新工作流：
- **音色与配乐合规衔接**：仅上传用户原创或已获合法商用授权的本地音频至 Vytal 官方托管存储，或使用 `report.json` 中的 `bgm.offline_style_guidance.vytal_native_music_prompt` 与 `visual` / `av_timeline` 参数驱动 Vytal 官方工作流编排；
- **费用与执行红线**：本工具绝不自动调用任何收费接口、云端渲染或声音克隆；任何消耗积分或付费的 Vytal API 操作必须先经用户明确确认。

---

## 5. 不可逾越的 6 项合规与安全红线

1. **合法本地素材限定**：仅处理用户本人原创或已获合法书面授权的本地音视频文件；遇到用户贴出在线平台链接时，明确拒绝抓取并引导提供本地授权文件。
2. **禁止绕过下载限制与验证码**：严禁破解平台签名、绕过访问限制、绕过人机验证码（CAPTCHA）或去除他人作品水印。
3. **禁止未授权声音克隆（声音权自证）**：依据《民法典》第 1023 条第 2 款与《互联网信息服务深度合成管理规定》第 14 条，全链路硬锁 `auto_cloned: false`；未经说话人单独书面授权，严禁将干声送入任何声音克隆或深度合成服务。
4. **BGM 版权与零下载边界**：不逆向任何私有识曲或曲库接口，不下载、不缓存、不分发任何第三方版权音频流；仅提供离线不可逆色度声学核对（用户自有合规曲库）与默认关闭的官方 BYOK 识别适配。
5. **联网参考素材与外部组件自查责任**：使用本工具生成的分析摘要、关键帧或接入自备外部模型/官方 BYOK 服务时，使用者须自行核验对应素材权属、上游开源许可与商用合规责任。
6. **零密钥泄露与零擅自消费**：绝不打印 API Key 明文，绝不提交 `.env` 或媒体产物至 Git；使用 `ffmpeg_dsp` 降级通道时必须如实说明非 AI 分离，未经用户明确确认严禁发起任何付费 API 调用。
