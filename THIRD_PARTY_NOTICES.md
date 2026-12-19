# Third-Party Notices & Open-Source License Compliance

`vytal-reference-breakdown` is licensed under the **Apache License 2.0** (`Apache-2.0`) and is designed as a standalone, commercially permissible local media analysis toolkit with **zero GPL, zero LGPL, and zero NonCommercial (NC) declared or transitive dependencies**.

## 1. Core Runtime Dependencies

| Component | License | Commercial Use | Role |
| :--- | :--- | :---: | :--- |
| Python Standard Library (`>= 3.9`) | PSF-2.0 | Yes | CLI, process invocation, hashing, audio framing, stdlib math fallback |
| `numpy` (recommended core acceleration; L0 stdlib fallback built in) | BSD-3-Clause | Yes | Vectorized 12-bin Chroma FFT, cross-correlation, z-score, onset & frame statistics |

## 2. External System Tools (Dynamic Subprocess Invocation Only)

| Tool | Invocation Boundary | Compliance Rationale |
| :--- | :--- | :--- |
| System `ffmpeg` / `ffprobe` | Invoked exclusively via `subprocess.run(shell=False)` against user-installed executables on `PATH`. **Zero binaries or shared libraries are bundled or linked.** | Under the FSF GNU GPL FAQ ("separate programs communicating via command-line arguments / pipes"), invoking a user-installed external CLI executable as an independent OS process does not create a combined/derivative work and triggers no copyleft contagion. |

**FFmpeg Build Configuration Notice**: Upstream FFmpeg can be compiled under different license configurations — pure **LGPL-2.1+** builds (without GPL encoders), **GPL-2.0+/3.0+** builds (e.g., when compiled with `libx264`/`libx265`), or **non-redistributable** builds (`nonfree` flags). Because this package never bundles or distributes FFmpeg binaries, users are responsible for installing `ffmpeg` / `ffprobe` via their OS package manager (e.g., Homebrew, apt, winget) and verifying that their chosen build complies with their intended deployment scenario.

## 3. Optional External AI Engines (User-Installed Outside This Package)

This repository **does not bundle any pretrained AI model weights** and **does not declare any optional AI engine in `pyproject.toml`** so that installing this package never pulls copyleft (GPL/LGPL) or non-commercial transitive dependencies. Users who need neural speech enhancement or stem separation beyond the built-in L0/L1 `ffmpeg_dsp` channel may independently install an engine in a separate user-managed environment after verifying its upstream code, weight, and transitive dependency licenses:

| Optional External Engine | Upstream License & Transitive Notes | Commercial Use | Notes |
| :--- | :--- | :---: | :--- |
| **ClearerVoice-Studio** (`MossFormer2_SE_48K`) | Upstream code & official `MossFormer2_SE_48K` weights are **Apache-2.0**; however, the upstream PyPI `clearvoice` package transitively depends on **LGPL-2.1** audio I/O libraries (e.g., `libsndfile` / resampler wheels) and pins `numpy<2.0`. | Verify LGPL-2.1 dynamic compliance | Intentionally **excluded** from `pyproject.toml`; install independently in an isolated environment if desired. |
| **DeepFilterNet** | **MIT / Apache-2.0** dual-licensed (code & weights). | Yes | Prefer the standalone Rust `deepFilter` CLI binary for lightweight CPU speech noise suppression without extra Python dependencies. |
| **Spleeter** (Deezer) | Upstream source code is **MIT**; for commercial redistribution of pretrained weights, users must independently verify upstream terms. Note upstream Python compatibility is limited (typically Python 3.8–3.11). | Verify upstream weight terms | Optional 2-stem vocal/accompaniment CLI invoked out-of-process in an isolated user environment. |
| Generic External CLI (`--external-separator-cmd` + optional `--model-path`) | Determined by user's chosen binary/weights | User-verified | Tool-neutral local plugin hook; users must independently verify commercial rights of any self-supplied executable or weights. |

## 4. Official BYOK Cloud Adapters (Opt-In, Disabled by Default)

No API keys, credentials, or third-party media assets are bundled in this repository. External API calls are disabled by default and only execute when the user supplies their own official credentials via environment variables and explicitly opts in:

- **ACRCloud Identify API v1** (official commercial audio recognition API via user-supplied `ACRCLOUD_HOST`, `ACRCLOUD_ACCESS_KEY`, `ACRCLOUD_ACCESS_SECRET`)
- **AudD Music Recognition API** (official commercial audio recognition API via user-supplied `AUDD_API_KEY`)
- **Vytal Official Platform API** (optional user-supplied `VYTAL_API_KEY` for official workflow integration; never auto-invoked for paid execution or voice cloning)

## 5. Development & Testing Dependencies (Optional `dev` Extra)

| Component | License | Role |
| :--- | :--- | :--- |
| `pytest` | MIT | Optional test runner (all tests also pass natively under stdlib `unittest`) |
| `ruff` | MIT | Optional static linting and formatting |

## 6. Explicitly Excluded Categories

To maintain commercial legal safety, this repository permanently forbids and verifies zero presence of:

- NonCommercial (`CC-BY-NC-*`) Python packages or bundled/unverified third-party AI model weights
- Copyleft (`GPL-*` / `LGPL-*`) Python bindings or bundled media libraries
- Unofficial reverse-engineered private endpoints, forged client headers, platform scrapers, or copyrighted streaming audio downloaders
- Hardcoded local absolute paths, private credentials, internal network addresses, or proprietary third-party media assets
