<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/media/logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/media/logo-light.svg">
    <img alt="4gbVramStrata" src="docs/media/logo-dark.svg" width="520">
  </picture>

  <p>Run 24B–40B+ Mixture-of-Experts LLMs locally on a 4 GB VRAM laptop (Windows &amp; Linux, CUDA 13) with adaptive PCIe expert caching, lossless KV options, and a live telemetry Web UI.</p>

  <p><strong>English</strong> · <a href="docs/i18n/README.ru.md">Русский</a> · <a href="docs/i18n/README.es.md">Español</a> · <a href="docs/i18n/README.de.md">Deutsch</a> · <a href="docs/i18n/README.fr.md">Français</a> · <a href="docs/i18n/README.zh-CN.md">简体中文</a> · <a href="docs/i18n/README.ja.md">日本語</a></p>

  <p><strong>v0.1.69</strong> · CUDA 13 (<code>sm_75</code>–<code>sm_120</code>) · Windows &amp; Linux · <a href="LICENSE">MIT License</a></p>
  <p><a href="#quick-start">Quick Start</a> · <a href="#models--speed">Models &amp; Speed</a> · <a href="#documentation">Documentation</a> · <a href="#support">Support</a></p>
</div>

## Live demos

<div align="center">
  <img src="docs/media/demo-chat-16x9.gif" alt="4gbVramStrata live Basalt Chat UI running Gemma 4 26B-A4B on 4 GB VRAM" width="820">
  <p>Gemma 4 26B-A4B QAT-UD-Q4_K_XL streaming locally on an RTX 3050 Laptop 4 GB.</p>
  <img src="docs/media/demo-monitor-16x9.gif" alt="4gbVramStrata live Monitor dashboard showing Decode/Prefill graphs and Expert Cache heatmap" width="820">
  <p>Real-time Decode/Prefill sparklines, VRAM/RAM and a hexagonal expert-cache map.</p>
</div>

## Quick Start

> **New to local models?** Start with the [Beginner Quick Start Guide](docs/QUICKSTART.md)—no coding required.

| Windows | Linux |
| --- | --- |
| Download the latest ZIP → unzip → double-click `START-HERE.bat` → open [127.0.0.1:8080](http://127.0.0.1:8080/) | Run `./setup.sh` → choose a model → run `./run-<model>.sh` → open [127.0.0.1:8080](http://127.0.0.1:8080/) |

## Why 4gbVramStrata

- **4 GB VRAM MoE execution:** Adaptive PCIe miss split, doorbell overlap, topology-aware CPU pool, AVX2 multi-token kernels, CPU activation prequant, and `sm_86` occupancy tuning.
- **Live Basalt Web UI + OpenAI API:** Chat with thinking toggle, per-chat sampling, attachments and MCP tools; Monitor telemetry for `Decode`, `Prefill`, `Experts` and `Logs`; Classic UI toggle; `/v1/chat/completions`.
- **Quality-first accuracy:** Lossless KV defaults—`FP16` on Gemma 4 and `FP8` on Inkling 2 Mini—checked by the 22-prompt [quality gate](docs/QUALITY-4GB.md).
- **One shared Windows & Linux tree:** Native C++/CUDA engine (`_WIN32` + Linux), synchronized across [`RandoTeam/4gbVramStrata`](https://github.com/RandoTeam/4gbVramStrata) (Windows) and [`RandoTeam/4gbVramStrata-Linux`](https://github.com/RandoTeam/4gbVramStrata-Linux) (Linux).

## Models & speed

Fourteen supported model families, grouped by the intended hardware path. See [the full model guide](docs/MODELS-4GB.md) for quant sizes, memory estimates and compatibility details.

**4–6 GB laptop daily drivers**

Gemma 4 26B-A4B · Clover-35B-A3B · Inkling 2 Mini · Flint 40B-A2.5B · LFM2.5-24B-A2B · Qwen3.6-35B-A3B · Ornith 1.5-35B-A3B · Tiel Coder 35B-A3B · MiniCPM-V 4.7 35B-A3B

**32 GB+ RAM / workstation or separate engine**

Qwen4-35B-A3B (`q4_lite` / `qwen4exp`) · Kolibri 1 (78B) · GLM 5.3 Flash (320B) · DeepSeek V4 Flash (284B) · Qwen3.8-Flash-Next (`flash_next`)

### Approximate reference results

RTX 3050 Laptop 4 GB · Ryzen 5 5500U · 30 GB RAM. Speed depends heavily on the laptop power envelope: automated runs near 40 W GPU / `powersave` CPU are not comparable with full-power runs. HTTP chat and engine decode are different workloads; Windows has not been re-measured since `v0.1.45-poly.10`.

| Model | Reference status | Approximate result |
| --- | --- | --- |
| Gemma 4 26B-A4B QAT-UD-Q4_K_XL (14.7 GB) | **Currently Installed (Active Reference)** | `31.3 tok/s` HTTP chat, Linux (`v0.1.66` frozen) · `37.13 tok/s` mean engine decode (`all9_geom 34.57`, Dec 7 Wave 2C-bis, 40 W / `powersave`) · `471–735 tok/s` prefill · `21/22` quality gate |
| Qwen4-35B-A3B UD-Q3_K_XL | **Installed — Separate Engine** | 30.9 GB RAM / 2.4–3.5 GB VRAM estimate. `q4_lite` / `qwen4exp` path: [Qwen4 guide](docs/QWEN4-4GB.md) |
| Clover-35B-A3B-Preview APEX-I-NANOPLUS (12.6 GB) | **Historical Reference** (`v0.1.66`) | `39.2 tok/s` Linux · `38.1 tok/s` Windows history · `542 tok/s` prompt · `22/22` quality gate |
| Inkling 2 Mini UD-Q4_K_XL (17 GB) | **Historical Reference** (`v0.1.66`) | `24.1 tok/s` Linux · `214 tok/s` prompt |
| Flint 40B-A2.5B UD-Q3_K_XL (17.2 GB) | **Historical Reference** (Windows) | `21.9 tok/s` Windows history · `331 tok/s` prompt · `21/22` quality gate |

Full power-tagged measurements and quality results: [BENCH-4GB.md](docs/BENCH-4GB.md) · [QUALITY-4GB.md](docs/QUALITY-4GB.md).

## Documentation

| Guide | What it covers |
| --- | --- |
| [Beginner Quick Start](docs/QUICKSTART.md) | Windows ZIP and Linux setup, step by step |
| [Models](docs/MODELS-4GB.md) | Supported families, quants and compatibility |
| [Benchmarks](docs/BENCH-4GB.md) | Measured performance, settings and power envelopes |
| [Quality gate](docs/QUALITY-4GB.md) | The 22-prompt quality check and results |
| [Qwen4 on 4 GB](docs/QWEN4-4GB.md) | Separate `q4_lite` engine path |
| [Platforms](docs/PLATFORMS.md) | What compiles, runs and ships |
| [Development](docs/DEVELOPMENT.md) | Repository workflow and verification |
| [Release](docs/RELEASE.md) | Release contract and packaging |
| [Testing methodology](docs/TESTING-METHODOLOGY.md) | Benchmark, quality and evidence rules |
| [Documentation index](docs/INDEX.md) | Complete map of project documentation |

## Support

<div align="center">
  <p>Built, tuned, and benchmarked on one 4 GB RTX 3050 laptop — if it unlocked local MoE models on your machine, consider buying a coffee:</p>
  <p>
    <a href="https://www.tbank.ru/cf/9YuuZydrQlI"><img src="docs/media/donate-tbank.svg" alt="Donate with T-Bank"></a>
    <a href="DONATION.md#direct-banking-russia-cis-and-central-asia"><img src="docs/media/donate-kaspi.svg" alt="Donate with Kaspi"></a>
    <a href="DONATION.md#worldwide-support-direct-cryptocurrency"><img src="docs/media/donate-crypto.svg" alt="Donate with crypto"></a>
  </p>
  <p><a href="DONATION.md">Donation details and other ways to support</a></p>
</div>

## Credits & License

Built on [Strata](https://github.com/Niko1221/Strata), [PolyStrata](https://github.com/VecSzn/PolyStrata) and [Basalt](https://github.com/jesdga95/basalt). Licensed under the [MIT License](LICENSE).
