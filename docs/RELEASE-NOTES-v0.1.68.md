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
- Windows can compile the Qwen4 `q4_lite` engine in the release workflow, but Qwen4 has not been started or measured
  on Windows. The MTP sidecar is manual, image input is not wired for Qwen4, and the Qwen4 path is CUDA-only.

## Existing models and release builds

- The existing setup families remain available; Qwen4 is added without replacing the existing model configs or
  engine path.
- The Linux portable CUDA 13 engine archive contains `strata-fourgbvram`, `strata-vision`, and `BUILD.json`. It is
  built for `sm_75`, `sm_80`, `sm_86`, `sm_89`, and `sm_120`.
- Windows CUDA 13 release assets are built by `.github/workflows/release-windows.yml`. Windows model speed is not
  re-measured by this release; retain the platform status in [PLATFORMS.md](PLATFORMS.md).
- No existing speed numbers are changed in this release. Use [BENCH-4GB.md](BENCH-4GB.md) for the frozen reference
  measurements and their prompts, binary hashes, settings, and run counts.

## Checks recorded for this candidate

- Setup suite: 845 tests passed, 1 skipped.
- Qwen4 setup tests: 34 passed (included in the setup suite).
- Expert trace / eviction analysis tests: 18 passed.
- Name checks, Python/shell syntax checks, and Linux and Windows package allowlists passed.
- Linux portable CUDA 13 build completed with CUDA 13.3.73. The Linux installer archive was built from the same
  candidate tree.

This is a release candidate note. The Windows build and upload still need the Windows release workflow to complete;
compilation does not establish a Windows hardware run or speed claim.
