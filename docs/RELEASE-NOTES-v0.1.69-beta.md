# 4gbVramStrata v0.1.69 (Beta)

This unified beta pre-release provides Linux x64 and Windows x64 CUDA 13 assets, built for `sm_75`, `sm_80`,
`sm_86`, `sm_89`, and `sm_120`. Linux was built and started on the Ubuntu 26.04 reference laptop with an RTX 3050
4 GB; Windows assets are built by CI, with the platform and measurement caveats below.

## What's New in v0.1.69 (Beta)

### Gemma 4 26B-A4B Wave 1B–2C-bis Lossless Optimizations

- FIFO `refill_` with evicted-expert recall, a `kBlockWindow=6` speculative window, and the PCIe ahead pipeline
  (`own_n -> vram_ahead`) with AIMD split fixes.
- 0-ULP AVX2 `Q4_0` multi-token kernels, end-read asynchronous refill, and a 64-expert burst.
- These optimizations preserve the lossless `FP16` KV default. On Linux in the approximately 40 W GPU / CPU
  `powersave` envelope, Gemma 4 recorded `all9_geom 34.57`, `ctx_16k` prefill `734.9 tok/s` and decode
  `34.9 tok/s`; the 22-prompt quality gate scored `21/22`. See [BENCH-4GB.md](BENCH-4GB.md) for measurement context.

### Basalt Telemetry & Original 4gbVramStrata UI Mark

- Dual Web UI: Basalt and the persisted Classic UI cookie.
- Live current-request Prefill (`this request`) is shown immediately on first turns.
- Original four-strata **4gbVramStrata** emblem across `mark.svg`, favicons, and dark/light SVG lockups.

### Opt-In Web Search Reliability

- Clean `web_search` fallback in `serve/web_tools.py`: Open-Meteo instant weather readings, Bing Web RSS, localized
  Google News RSS, and relevance-filtered Wikipedia.
- No anti-bot bypass; default API calls remain completely clean.

### Documentation, Beginners Guide & i18n

- Modernized [README.md](../README.md), beginner [QUICKSTART.md](QUICKSTART.md), and six full translations:
  `docs/i18n/README.{ru,es,de,fr,zh-CN,ja}.md`.
- Strict `1280×720` live UI demos, plus CI fixes for clean-checkout link checks, Windows `/proc`/`/sys` mocks, and
  macOS arm64 Metal.

## Unified Assets (Linux x64 + Windows x64 CUDA 13)

- **Linux x64** (`CUDA 13.3`): built and started on the Ubuntu 26.04 reference laptop with an RTX 3050 4 GB.
  - `4gbVramStrata-v0.1.69-linux-x64.tar.gz`
  - `strata-fourgbvram-linux-x64-<src>.tar.gz`
  - `SHA256SUMS-linux.txt`
- **Windows x64** (`CUDA 13.0.2 + MSVC`): built by `.github/workflows/release-windows.yml` on `windows-2022`;
  includes the Qwen4 `q4_lite` `sm_86` geometry check.
  - `4gbVramStrata-v0.1.69-windows-x64.zip`
  - `strata-fourgbvram-windows-x64-<src>.zip`
  - `SHA256SUMS-windows.txt`

## Explicit Platform & Measurement Caveats

- Windows decode and prefill speeds have **not** been re-measured on hardware since `v0.1.45-poly.10`. Qwen4
  `q4_lite` has not been started or measured on Windows. Windows CI establishes compilation, packaging, and
  `strata.exe --geometry` only; it is not a hardware run or speed measurement.
- No existing frozen benchmark row in [BENCH-4GB.md](BENCH-4GB.md) or [QUALITY-4GB.md](QUALITY-4GB.md) was altered
  or weakened.
- Release process and platform claims follow [RELEASE.md](RELEASE.md).
