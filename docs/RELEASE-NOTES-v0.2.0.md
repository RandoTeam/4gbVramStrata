# v0.2.0

Unified Linux x64 and Windows x64 CUDA 13 release, built for `sm_75`, `sm_80`, `sm_86`, `sm_89`, and `sm_120`. Linux is built and started on the Ubuntu 26.04 reference laptop with an RTX 3050 Laptop 4 GB; Windows assets are built by CI, with the platform and measurement caveats below.

## What's New in v0.2.0

### New Basalt Web UI & Server Control Fixes

- Responsive header layout in `serve/web/app.css` that prevents `Sleep`, `Chat`, and `Classic UI` button collisions and unclips the model selector popover.
- Unified model selector switching (`api/models/load` and `api/models/unload`) matching Classic UI, with live `strata:model` synchronization across chat settings, config, extras, and MCP tools.
- Fixed `Sleep` / `Wake` and `Unload` state handling: `switch_model()` wakes a sleeping model cleanly, `#sleep-btn` hides when the engine is unloaded, and `/sleep` or `/wake` refusal reasons (`error.message`) render in the header banner.

### CPU-First `strata-vision` & Qwen4 Multimodal Support

- Updated `strata-vision` to `llama.cpp` `6e782a1` with CPU-first defaults (0 VRAM used on 4 GB cards; `--gpu` remains opt-in), `--version` support without opening a CUDA context, and Qwen4 `mmproj` image encoding.

### Qwen4-35B-A3B Engine & Catalog Expansion

- Zero-copy pinned host-RAM MTP experts (`STRATA_MTP_EXPERTS_HOST=1`), direct `Q4_0` MTP head streaming, aligned explicit prefill lend keep floor, and `IQ1_M` / `IQ2_*` CUDA down kernels for Qwen4 GSQ-RCO.
- Expanded Unsloth `qwen4` catalog to 22 quant variants (preserving `UD-Q3_K_XL` as the measured 4 GB default) and added the `qwen4-gsq-rco` family (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, `--ple Q8_0|BF16`).

### HuggingFace Catalog Hardening & Stale-Pin Loop Breaker

- Refreshed pins for `LiquidAI/LFM2.5-24B-A2B-GGUF` and `ukisai/Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-GGUF` (with full SHA-256 table) and fixed the `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` key path.
- Hardened `download()` and `verify_sha256()` against repeated full-file re-downloads on stale pins via pre-GET `Content-Length` checks, `.stale-pin` preservation, and `.verify-failures` loop breaking.

## Unified Assets (Linux x64 + Windows x64 CUDA 13)

- **Linux x64** (`CUDA 13.3`): built and started on the Ubuntu 26.04 reference laptop with an RTX 3050 Laptop 4 GB.
  - `4gbVramStrata-v0.2.0-linux-x64.tar.gz`
  - `strata-fourgbvram-linux-x64-<src>.tar.gz`
  - `SHA256SUMS-linux.txt`
- **Windows x64** (`CUDA 13.0.2 + MSVC`): built by `.github/workflows/release-windows.yml` on `windows-2022`; includes the Qwen4 `q4_lite` `sm_86` geometry check.
  - `4gbVramStrata-v0.2.0-windows-x64.zip`
  - `strata-fourgbvram-windows-x64-<src>.zip`
  - `SHA256SUMS-windows.txt`

## Reference Numbers & Explicit Caveats

- Linux reference results are unchanged from [BENCH-4GB.md](BENCH-4GB.md) and [QUALITY-4GB.md](QUALITY-4GB.md):
  - **Gemma 4 26B-A4B QAT-UD-Q4_K_XL** (lossless `FP16` KV, ~40 W GPU / CPU `powersave`): `all9_geom 34.57`, `ctx_16k` prefill `734.9 tok/s` / decode `34.9 tok/s`, engine decode mean `37.13 tok/s`, 22-prompt quality gate `21/22`.
  - **Clover-35B-A3B-Preview APEX-I-NANOPLUS** (`v0.1.66` frozen): `39.2 tok/s` Linux chat decode, `542 tok/s` prompt read, `22/22` quality gate.
- Windows decode and prefill speeds have **not** been re-measured on hardware since `v0.1.45-poly.10`. Qwen4 `q4_lite` has not been started or measured on Windows. Windows CI establishes compilation, packaging, and `strata.exe --geometry` only; it is not a hardware run or speed measurement.
- Release process and platform claims follow [RELEASE.md](RELEASE.md).
