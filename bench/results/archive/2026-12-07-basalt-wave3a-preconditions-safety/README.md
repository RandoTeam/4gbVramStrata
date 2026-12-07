# Basalt Wave 3A — Preconditions Resolved & 131K Safety Hardening

Model: `qwen4-q5-131k` (`Qwen3.8-Flash-Next`, `UD-Q5_K_XL`, `131072` ctx, `--kv-resident 4096` FP16 KV,
`BF16` Engram, `--suffix-draft 3`). Run date `2026-12-07`, Wave 3A of `4gbVramStrata`. Strictly
lossless: no KV-cache precision cut, no weight-quant change, nothing lossy.

## Machine / OS

| Item | Value |
| --- | --- |
| GPU | RTX 3050 Laptop 4 GB `sm_86` |
| CPU | Ryzen 5 5500U, 6C/12T, AVX2 |
| RAM | 30.7 GiB (30.7 total, 15.8 GiB resident for this model) |
| OS | Ubuntu 26.04 |
| CUDA | 13.3 |
| CPU governor | `powersave` |

## Binary

| Artifact | `sha256` | Bytes |
| --- | --- | ---: |
| `engine-qwen4/strata` (deployed) | `770936650c906d5b0d98db21aceb918a0d26b74ee75045f71e73c0386795ecd1` | `81,589,976` |
| `build-dev/strata` (untouched) | `005c7b5b19981e1ee9da4eef0af126759232f6395fe3f63ecdf688d7adf86ce9` | — |

Every live number below was taken on `engine-qwen4/strata` = `770936650c906d5b`.

## What Wave 3A delivered

All five `[latent]` preconditions that Wave 1C deferred — each defined with `keep_hottest` gaining a
live caller as the trigger — are resolved under **Option A**:

1. `admit()` and the `keep_hottest()` cursor reset are clamped to `live_slots_`, and `keep_hottest()`
   is now copies-then-commit atomic: the `cudaMemcpyAsync` plus its sync are checked *before* the slot
   table is mutated (`src/core/expert_cache.cpp`).
2. The `!per_layer_` `next_free_` update in `keep_hottest()` (plus hole-skipping `admit()`), and
   `owner / n_expert_` carried into the `recall_` push (`src/core/expert_cache.cpp`).
3. Regression coverage added: `tests/core/expert_cache_keep_hottest_test.cpp` (heterogeneous sized
   capacity refusal, shrunk `live_slots_` admit/cursor clamp, occupied shrink `keep_hottest`,
   `!per_layer_` `resident()` / `next_free_`, `bool replace()` contract) and
   `tests/core/exact_slots_test.cpp` (CPU heterogeneous refusal).
4. `q <= 0` stderr diagnostic on the `shrink_to` path at `src/program/generate.cpp:9678`. Option A
   defers wiring a live `keep_hottest` here because `strata serve` `p.lent` already preserves `adapt`
   swaps in `host_res`, and Qwen4 `first=47` yields `keep[10..39]=0`.
5. `bool ExpertCache::replace()` (`include/strata/core/expert_cache.hpp`) with a pre-check before
   `fill_slot` and a mirror guard (`src/core/remote_expert_opt.cu`).

**131K safety hardening.** `route_kernel` NaN / `-INFINITY` / out-of-bounds clamp in
`src/prefill/kernels.cu` (finite-identical), a `#if !defined(__HIPCC__)` early return in
`fused_gr_persist_init` (`src/kernels/cuda/fused_gr.cu`), and `idx_pooled_rows` audited safe by
construction: `max_cells / idx_block + 2 = 32770` at `131072`.

## Unit tests — 6/6 PASS

All six binaries exited `0` with no skips and clean stderr.

| Test | Result |
| --- | --- |
| `tier_policy_test` | PASS |
| `exact_slots_test` | PASS |
| `expert_cache_per_layer_test` | PASS |
| `expert_cache_segmented_test` | PASS |
| `expert_cache_keep_hottest_test` | PASS |
| `kq256_parity` | PASS (`432 cases, 0 differ`) |

## Live check 1 — `parity-wave3a-cpu.json`

`code_edit_prompt.txt` (`5061` chars, `prompt_sha256: bc95f6136f5f325b…`, `2145` prompt tokens),
`--deterministic --pcie-frac 0 --runs 1 --max-tokens 128`, `2026-12-07T01:25:29 → 01:26:57`.

| Metric | Value |
| --- | --- |
| prefill | `56.4 tok/s` |
| decode | `7.9 tok/s` |
| wall | `53.0 s` |
| generated | `110` (128 with reasoning, `finish_reason: length`) |
| drafts accepted/proposed | `4/15` |
| output | `453 chars` |
| `text_sha256` | `9b8a2279c19b59ca6600e5b98346ea2343a79635bb511f300f5447a29b8e7696` |
| VRAM slots | `200` (`0.44 GiB`) |
| resident RAM | `15.80 GiB` |
| `oom_lines` | `[]` |

`--compare-parity` against `bench/results/archive/2026-12-06-basalt-wave1-kq-spec/parity-cpu-kq1.json`:
**`PARITY: PASS`** — bit-identical text, same hash, same `453` characters.

The NaN/Inf clamp and the HIP-guarded early return therefore change no deterministic output: the CPU
path is byte-for-byte what Wave 1C produced.

## Live check 2 — `prompt-wave3a.json` (chat sanity)

`chat` = `bench/speed/prompt.txt`, **`1998` tokens**, `--task chat --runs 3 --max-new 128`,
`2026-12-07 01:31`, governor `powersave`.

| Metric | Value | Runs |
| --- | --- | --- |
| decode | **`12.4 tok/s`** (median) | `11.1 / 12.4 / 12.7` |
| prefill | **`18.6 tok/s`** (median) | `19.5 / 18.1 / 18.6` |
| generated | `46` per run | `46 / 46 / 46` |
| drafts kept | — | `2/5`, `0/0`, `0/0` |
| VRAM slots | `200` (`0.44 GiB`) | — |
| OOM / error lines | `0` | — |

**This arm is a sanity check, not a performance claim.** It was taken under host load: `loadavg`
`3.68 -> 7.81` during the run, and the host RAM headroom clamp tightened `--resident-budget-gib`
`15.80 -> 15.51 GiB` because other host sessions were live. Wave 3A touched **zero** decode, prefill or
I/O hot paths — the changes are cursor clamps, atomicity ordering, a diagnostic, a `bool` return and
guards on cold/init paths — so no regression is expected and none is measurable from this arm.

Clean A/B comparisons begin in **Wave 3B**, in single-session interleaved arms with the resident budget
held fixed.

## Scope note

This wave claims correctness, parity and memory behaviour only: unit matrix `6/6`, a bit-identical CPU
parity hash, and unchanged residency (`200` VRAM slots, `0.44 GiB`). The 22-prompt quality gate is
deferred per owner instruction, so no quality claim is made here.

## Artifacts

`parity-wave3a-cpu.json` (+ `.server.log`), `prompt-wave3a.json`, this README.
