# v0.2.0

Unified Linux x64 and Windows x64 CUDA 13 release (`sm_75`, `sm_80`, `sm_86`, `sm_89`, `sm_120`).

## Highlights

### Vision Restored & Fixed (Qwen4 & Gemma 4)

- Multimodal image understanding is restored and verified for **Qwen4-35B-A3B** and **Gemma 4 26B-A4B** using CPU-first `strata-vision` built on `llama.cpp` `6e782a1`.
- Runs with **0 MiB VRAM overhead** on 4 GB cards by default (`--gpu` remains opt-in), adds Qwen4 `mmproj` image encoding, and supports `--version` probes without initializing CUDA.

### Performance on Active v0.2.0 Configs (4 GB VRAM Reference Laptop)

`RTX 3050 Laptop 4 GB (sm_86, 60 W)` · `Ryzen 5 5500U (performance)` · `30 GB RAM` · `Ubuntu 26.04 / CUDA 13.3` · `131K context` · `~4.1K-token Russian historical prompt (deep thinking + narrative, up to 6,000 generated tokens, 0 KV overflows)`.

| Model | Config | Decode (`ramp-up → warmed` / `avg`) | Prefill |
| --- | --- | --- | ---: |
| **Gemma 4 26B-A4B QAT-UD-Q4_K_XL** | `131K · FP16 KV · hybrid · MTP Q8_0 · CPU vision` | `29.8 → 38.6 tok/s` (`avg 34.2 tok/s`) | `687.3 tok/s` |
| **Qwen4-35B-A3B GSQ-RCO IQ3_XXS + BF16** | `131K · cache 280 · prefill 512 · spec 4 host-RAM MTP · CPU vision` | `31.4 → 37.3 tok/s` (`avg 33.1 tok/s`) | `313.6 tok/s` |
| **Qwen4-35B-A3B UD-Q3_K_XL + BF16** | `131K · cache 240 · prefill 512 · spec 4 host-RAM MTP · CPU vision` | `22.2 → 36.4 tok/s` (`avg 30.7 tok/s`) | `195.1 tok/s` |

Ramp-up shows the early cold window (`1–250` / `250–1000` tokens) through the warmed sustained 500-token window; `avg` is full-request engine decode throughput. Full logs and telemetry: [BENCH-4GB.md](BENCH-4GB.md).

### What's New in v0.2.0

- **New Basalt Web UI & Server Control Fixes:** Responsive header layout without button overlap or clipped model popovers, unified `api/models/load` & `api/models/unload` switching matching Classic UI, live `strata:model` settings/MCP sync, clean `Sleep` button hiding on unload, automatic wake on model switch, and surfaced `/sleep`/`/wake` error banners.
- **Qwen4 `q4_lite` Engine & Catalog:** Zero-copy pinned host-RAM MTP experts (`STRATA_MTP_EXPERTS_HOST=1`), direct `Q4_0` MTP head streaming, aligned explicit prefill lend keep floor, `IQ1_M` / `IQ2_*` CUDA down kernels, expanded Unsloth `qwen4` catalog (22 quants, preserving `UD-Q3_K_XL` default), and new `qwen4-gsq-rco` family (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, `--ple Q8_0|BF16`).
- **HuggingFace Catalog Hardening & Windows CI Fixes:** Updated pins for `LFM2.5-24B-A2B` and `Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO` (with full SHA-256 table), fixed `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` key path, added `.stale-pin` / `.verify-failures` re-download loop breaker, and excluded top-level `llama.cpp/ui/` to prevent Windows `MAX_PATH` extraction errors.

## Unified Assets (Linux x64 + Windows x64 CUDA 13)

- **Linux x64 (`CUDA 13.3`, built and verified on the 4 GB reference laptop):**
  - `4gbVramStrata-v0.2.0-linux-x64.tar.gz`
  - `strata-fourgbvram-linux-x64-b4675fdfdee52bcc.tar.gz`
  - `SHA256SUMS-linux.txt`
- **Windows x64 (`CUDA 13.0.2 + MSVC`, built via `.github/workflows/release-windows.yml` on `windows-2022`, including Qwen4 `q4_lite` `sm_86` geometry check):**
  - `4gbVramStrata-v0.2.0-windows-x64.zip`
  - `strata-fourgbvram-windows-x64-b4675fdfdee52bcc.zip`
  - `SHA256SUMS-windows.txt`
