# 4gbVramStrata v0.1.68

## Qwen4-35B-A3B setup

- Adds Qwen4-35B-A3B as a setup family with a separate `q4_lite` CUDA engine. The downloader pins the model revision
  and verifies model shard sizes and SHA-256 digests before setup writes the trunk, pack, tokenizer, profile, and run
  configuration.
- The measured configuration is UD-Q3_K_XL on the 4 GB Linux/CUDA reference laptop. Its quality gate scored 21/22;
  details and the one instruction-following miss are in [QUALITY-4GB.md](QUALITY-4GB.md). This release makes no new
  speed claim; the measurements remain in [QWEN4-4GB.md](QWEN4-4GB.md) and its dated archive.
- Setup labels other quant sizes as estimates. Q4/Q5/Q6/Q8 memory figures are not measured performance results, and
  this release does not promise predictive placement of popular experts in VRAM, RAM, and SSD without a decode-speed
  penalty.
- The Windows release workflow compiled the Qwen4 `q4_lite` engine, but Qwen4 has not been started or measured on
  Windows. The MTP sidecar is manual, image input is not wired for Qwen4, and the Qwen4 path is CUDA-only.

## Existing models and release builds

- The existing setup families remain available; Qwen4 is added without replacing the existing model configs or
  engine path.
- The Linux portable CUDA 13 engine archive contains `strata-fourgbvram`, `strata-vision`, and `BUILD.json`. It is
  built for `sm_75`, `sm_80`, `sm_86`, `sm_89`, and `sm_120`.
- The Windows portable CUDA 13 engine archive contains `strata-fourgbvram.exe`, `strata-vision.exe`, and `BUILD.json`.
  It is built for the same five architectures from `965b409`, the commit that replaces five MSVC-incompatible
  `__builtin_memcpy` calls in `src/kernels/cuda/iq_kernels.cu` with `memcpy`; no other source differs from the Linux
  commit.
- Windows model speed is not re-measured by this release; retain the platform status in [PLATFORMS.md](PLATFORMS.md).
- No existing speed numbers are changed in this release. Use [BENCH-4GB.md](BENCH-4GB.md) for the frozen reference
  measurements and their prompts, binary hashes, settings, and run counts.

## Checks recorded for this release

- Setup suite: 845 tests passed, 1 skipped.
- Qwen4 setup tests: 34 passed (included in the setup suite).
- Expert trace / eviction analysis tests: 18 passed.
- Name checks, Python/shell syntax checks, and Linux and Windows package allowlists passed.
- Linux portable CUDA 13 build completed with CUDA 13.3.73. The Linux installer archive was built from the Linux
  release commit.
- Windows portable CUDA 13 and Qwen4 `q4_lite` builds completed in GitHub Actions run `47569164603` from `965b409`
  with CUDA 13.0.2. `strata.exe --geometry` returned `q4_lite`, and the installer archive, engine archive, and
  `SHA256SUMS-windows.txt` were uploaded to the release.

Windows has not been re-measured on hardware since `v0.1.45-poly.10`, and Qwen4 has not been started on Windows. The
Windows job establishes compilation, packaging, and the geometry probe only; it is not a Windows hardware run or a
speed claim.
