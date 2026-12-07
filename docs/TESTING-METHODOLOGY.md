# Testing, Benchmarking & Archival Methodology (`4gbVramStrata`)

This document defines the mandatory verification and archival contract for all changes in `4gbVramStrata` (both `strata` and `strata-fourgbvram` engines, plus `serve/`).

## 1. Current Release and Frozen Baselines (`bench/baselines/`)

- **`bench/baselines/REGISTRY.json`** is the single source of truth for frozen release baselines (`v0.1.66`, `v0.1.67`, future releases) and pre-change reference baselines. The current release is `v0.1.68`; until a new frozen entry is recorded, candidate comparisons continue to use the immutable `v0.1.67` baseline.
  - Every baseline entry pins: `version`, `git_commit`, `date`, `binary_path`, `binary_sha256`, `hardware`, exact `args`/`env`, and verified speed + quality metrics across all supported models (`Clover`, `Gemma 4`, `Inkling 2 Mini`, `Qwen3.8-Flash-Next Q2_0`).
  - **Immutable rule:** Past release records in `REGISTRY.json` are never overwritten or deleted. Comparisons always target the **latest frozen release baseline** (currently `v0.1.67`, `engine-fourgbvram/strata-fourgbvram` SHA-256 `c35a23c3aa37a7124123590ebdc9c1e2ac383aef267a0492dea162ec37162d53`).
- **`bench/baselines/HISTORY.jsonl`** is an append-only ledger (one JSON object per verified campaign run across versions/models). Never truncate or edit historical rows.

## 2. Dated Verification Archives (`bench/results/archive/`)

Every release candidate or optimization pass creates a dedicated archive folder:
- **Tracked structured summaries:** `bench/results/archive/<YYYY-MM-DD>-<tag>/`
  - `SUMMARY.md`: side-by-side comparison table against the frozen release baseline in `REGISTRY.json`.
  - `<model>-<workload>.json`: full structured benchmark metrics, binary SHA-256, config args/env, windowed decode speed profile, engine telemetry, and browser gate verdicts.
- **Heavy / local artifacts (git-ignored):** `.local/archive/<YYYY-MM-DD>-<tag>/`
  - Extracted generated HTML files, headless Firefox PNG screenshots, and raw server stdout/stderr logs.

## 3. Mandatory Verification Gates

A change is **not accepted** unless all 6 gates pass:

1. **Quiet Hardware Pre-Check:**
   - Before every benchmark, `nvidia-smi` must show idle GPU (`<= 80 MiB` VRAM used, `0–5%` util), no running `strata`/`server.py` processes, and no active CMake/Ninja/browser load.
2. **Full Model Matrix vs Current Frozen Release Baseline (`v0.1.67`; current release `v0.1.68`):**
   - Changes in `strata` must be tested on `Qwen3.8-Flash-Next Q2_0`; changes to the `q4_lite` geometry or Qwen4's
     setup path must also be tested on `Qwen4-35B-A3B UD-Q3_K_XL` with its separate engine.
   - Changes in `strata-fourgbvram`, shared C++ kernels (`src/quant/`, `src/core/`, `src/kernels/`), or `serve/` must be tested across **all active models** (`Clover`, `Gemma 4`, `Inkling 2 Mini`, `Qwen3.8-Flash-Next Q2_0`), directly head-to-head against the frozen `v0.1.67` binary when evaluating speed.
3. **Windowed Long-Generation Speed Profile (Realistic Workload):**
   - Never rely solely on 128-token English `bench/speed/prompt.txt` bursts.
   - Always measure [`bench/prompts/ru_html_room.txt`](../bench/prompts/ru_html_room.txt) (`~800` tokens Russian + 3D WebGL coding, `>= 1,500–4,096` generated tokens) via `.venv/bin/python tools/bench_suite.py long-profile`, recording:
     - Windowed decode speed at **`1..100`**, **`100..250`**, **`250..500`**, **`500..1000`**, **`1000..1500`**, **`1500..end`** tokens, plus overall `tok/s` and TTFT;
     - Engine log telemetry: `RAM budget`, `free VRAM`, `GPU hit %`, `OS SSD read MB/tok`, `major faults`, `KV VRAM/RAM MiB`, and `OVERFLOW` count (`0` required).
   - Also keep `bench/speed/prompt.txt` and long-context (`17.5K` / `31K`) checks on the **exact final user config**.
4. **Headless Firefox Browser Gate (Real HTML/JS Runtime Check):**
   - `node --check` alone is **prohibited** as evidence that generated HTML/WebGL works.
   - Run `.venv/bin/python tools/bench_suite.py html-gate <file.html>` over HTTP via `/snap/bin/geckodriver` + `/usr/bin/firefox -headless`, requiring:
     - `0` JS `window.error` / `unhandledrejection` / `console.error` / resource load errors;
     - At least one visible `<canvas>` (`>= 200x200`);
     - Non-blank center-viewport PNG render check (`center_non_black_pct` and pixel variance above threshold).
5. **Config Parity Guarantee:**
   - The `strata-<model>.json` configs launched by the user must execute the **exact binary and flags** (`--kv-policy hybrid`, `reasoning_budget_tokens`, `reasoning_loop_recovery`, original GGUF `chat_template.jinja` unless explicitly documented) that passed the gates.

6. **Power-Envelope Parity:**
   - Every performance result must name its power envelope and CPU governor. Automated/background runs may use approximately
     40 W GPU power with `powersave` CPU; owner runs may use full power. Keep these conditions in separate comparison
     columns and never treat one as a before/after comparison for the other.

## 4. Quality Preservation Policy (Hard Rule)

- **No unrequested precision degradation:** Never propose, test-as-default, or enable lower-precision KV-cache modes (`--kv int8`, `--kv k8v5`, `--kv q4_0`) or lower model weight quantizations on models that already run cleanly at higher precision (for example, Gemma 4 on `FP16` KV or Inkling 2 Mini on `FP8` KV) unless the owner explicitly requests it for a documented, unavoidable memory requirement.
- Small local models already operate near their reasoning floor; speed optimizations must prioritize **mathematically lossless** mechanisms (kernel efficiency, memory staging, CPU-GPU overlap, bit-exact `0 ULP` SIMD kernels, scheduling) before any lossy trade-off is ever discussed.

## 5. Step-by-Step Interim Reporting & Chronological Progress Ladder

- **Short checkpoints with visible interim reports:** Every optimization phase must be split into small, independently verifiable steps (typically 15–20 minutes each). After each step, deliver a concise report to the user stating: (a) what changed, (b) exact before/after metrics on the same prompt and governor, and (c) pass/fail status of unit/parity gates.
- **Strict append-only history (zero overwriting):** After every verified phase, update **all three** layers without modifying or deleting prior rows:
  1. Immutable dated archive folder `bench/results/archive/<YYYY-MM-DD>-<tag>/`.
  2. Append-only ledger `bench/baselines/HISTORY.jsonl`.
  3. New dated comparison block in `docs/BENCH-4GB.md` comparing directly against the frozen release baseline in `bench/baselines/REGISTRY.json` (strictly keeping `HTTP` vs `CLI`, prompt shapes, and CPU governor separated so progress vs regression is unambiguous).
