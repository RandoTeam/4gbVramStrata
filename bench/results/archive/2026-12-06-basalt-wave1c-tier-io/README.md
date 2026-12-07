# Basalt Wave 1C — Tier Policy, Plan-then-Apply Compaction & Prefetch Gate A/B

Model: `qwen4-q5-131k` (`Qwen3.8-Flash-Next`, `UD-Q5_K_XL`, `131072` ctx, `--kv-resident 4096` FP16 KV,
`BF16` Engram, `--suffix-draft 3`). Commit `5540d4c4c`; anchored to Wave 1B
(`bench/results/archive/2026-12-06-basalt-wave1-kq-spec/`, engine `4164504385fc07fa`).

## Machine / OS

| Item | Value |
| --- | --- |
| GPU | RTX 3050 Laptop 4 GB `sm_86` |
| CPU | Ryzen 5 5500U, 6C/12T, AVX2 |
| RAM | 30.7 GiB (30.7 total, 15.8 GiB resident for this model) |
| OS | Ubuntu 26.04 |
| CUDA | 13.3 |
| CPU governor | `powersave` |

Every number below states its binary, prompt, settings, run count and task. Nothing here is a quality
claim: the 22-prompt gate was deferred per owner instruction, so this section claims speed, parity and
memory behaviour only.

## Sub-phase 1C-0 — Diagnostic A/B (pre-change engine)

Engine `engine-qwen4/strata` = `4164504385fc07fa` (`q4_lite`, `strata 0.1.67` lineage of Wave 1B).
Prompt `code_edit_prompt.txt`, **2123 tokens**, `--task chat`-style code benchmark, **2 runs x 512 tokens**,
**2 checkpoints per run**. Resident footprint identical across all three arms: **200 VRAM slots
(0.44 GiB)**, **15.8 GiB** RAM, `oom_lines: []`. The only variable is the expert-tier I/O policy.

| Arm | Env / flags | decode median tok/s | decode range | prefill median tok/s | prefill range | wall median |
| --- | --- | ---: | --- | ---: | --- | ---: |
| `arm-g1-gate0` | `STRATA_IO_PF_GATE=0` | 5.215 | 4.61–5.82 | 41.1 | 11.8–70.4 | 113.035 s |
| `arm-g2-gate0-sched1` | `+ STRATA_IO_PF_SCHED=1` | 9.45 | 9.14–9.76 | 37.95 | 14.3–61.6 | 70.875 s |
| `arm-g3-mingain4` | `--adapt-min-gain 4.0` (gate default `1`) | 10.055 | 9.85–10.26 | 40.3 | 11.5–69.1 | 65.87 s |

Artifacts: `code-g1-gate0.json`, `code-g2-gate0-sched1.json`, `code-g3-mingain4.json` (+ `arm-*.json`
and per-arm `.log` / `.server.log` files in this directory).

**Reading.** With the prefetch gate open (`GATE=0`), buffered read-ahead thrashed the small free OS page
cache: decode collapsed to 5.215 tok/s and wall clock more than doubled. Scheduling-aware prefetch
(`SCHED=1`) recovered most of it (9.45 tok/s) but not the wall clock. Raising the adaptation threshold
to `--adapt-min-gain 4.0` on the *default* gate (`1`) was the only arm that also cut wall time
(65.87 s) — it fires fewer, larger, better-justified promotions instead of racing the page cache.

**Anchor.** Wave 1B (`code-arm-1b-sfx3-kq256`, default gate `1` + `--adapt-min-gain 1.5`) was
**10.47 tok/s**. `mingain4` (10.055) is inside run-to-run noise of the anchor and *not* a win, while
`gate0` is a clear regression.

**Decision.** Keep `STRATA_IO_PF_GATE=1` and `--adapt-min-gain 1.5`; keep `src/core/expert_source.cpp`
unchanged; defer `O_DIRECT FileReads` to Wave 3 (it is the only way to make `GATE=0` read-ahead safe, and
it must be measured on its own).

## Sub-phase 1C-1 — Changes

| File | Lines | Change |
| --- | ---: | --- |
| `include/strata/core/tier_policy.hpp` | 130 | New, CUDA/SIMD-free tier policy: `count_look`, `yields_before`, `layer_slots`, `holds_exact`, `pick_victim`. |
| `include/strata/core/exact_slots.hpp` | 38 | New, CPU-only exact-slot refusal helpers: `blobs_within`, `exact_slots_refusal`. |
| `include/strata/core/expert_cache.hpp` | 348 | `open_impl(..., bool alloc_meta, ...)` (skip host table allocation in `open_sized`), `set_layer_slots`, `record_lookup`, plan-then-apply `keep_hottest`, `pop_recall`, `verify_slots_invariant`, guarded `replace()`. |
| `src/core/expert_cache.cpp` | 1245 | Same surface implemented: pre-validating compaction, `admitted_` decremented per evicted slot, refusal paths for `replace()` (bounds, `old == new`, non-resident `old`, already-resident `new`). |
| `src/program/generate.cpp` | — | Wired `tier_policy.hpp` / `exact_slots.hpp`; opt-in `STRATA_EXPERT_EXACT=1` refusal (**default OFF**); uniform `policy::layer_slots`; fatal `return 1` diagnostic if `set_layer_slots` returns `false`. |

`keep_hottest` is now **plan-then-apply**: it pre-validates the whole victim/keep set before mutating
state, so a refusal leaves the cache exactly as it was, and it decrements `admitted_` per evicted slot
rather than recomputing it.

**Unchanged.** Config `strata-qwen4-ud-q5_k_xl-bf16.json` (`131072` ctx, `--kv-resident 4096` FP16 KV,
`UD-Q5_K_XL`, `BF16` Engram, `--suffix-draft 3`), `src/fourgbvram/`, and `src/core/expert_source.cpp` are
byte-identical to Wave 1B.

## Binary hashes

| Binary | SHA-256 | Note |
| --- | --- | --- |
| `engine-qwen4/strata` (= `build-qwen4/strata`) | `05b55497f14057ca66a245010353018ff923b6336068f06d3577073db27eaa80` | `q4_lite`, `strata 0.1.68` |
| `build-dev/strata` | `005c7b5b19981e1ee9da4eef0af126759232f6395fe3f63ecdf688d7adf86ce9` | untouched this wave |

## Unit test matrix — 6/6 PASS

Built and run in `build-qwen4-tests`; every target exited `0` with clean stderr.

| Test | Result | What it covers |
| --- | --- | --- |
| `tier_policy_test` | `tier_policy_test: ok` | Victim choice, layer slot arithmetic, look accounting, exactness predicate. |
| `exact_slots_test` | `exact_slots_test: ok` | `blobs_within` / `exact_slots_refusal` boundaries. |
| `expert_cache_per_layer_test` | `passed` | Per-layer slot partitioning. |
| `expert_cache_segmented_test` | `passed` | Shrunk / segmented cache behaviour. |
| `expert_cache_keep_hottest_test` | `passed` | Plan-then-apply compaction, `admitted_` accounting, refusal atomicity. |
| `kq256_parity` | `432 cases, 0 differ: PASS` | `kq256` kernel parity is untouched by the tier work. |

**CI coverage boundary.** `tier_policy_test` and `exact_slots_test` are CPU-only, registered in
`CMakeLists.txt` under `STRATA_BUILD_TESTS`. `expert_cache_keep_hottest_test` is registered in
`cmake/strata_gpu_engine.cmake` under `STRATA_NATIVE_EXPERTS` and therefore runs locally on the RTX 3050;
CI GPU jobs build with `-DSTRATA_BUILD_TESTS=OFF`, so it is not a CI regression guard on this branch. That
gap is the reason item 3 of the deferred list below exists.

## Live measurements (step 4B)

Engine `engine-qwen4/strata` `05b55497f14057ca`, governor `powersave`, pre-flight `load1m=2.83`.

### `prompt-wave1c.json` — chat, 3 runs

Prompt `bench/speed/prompt.txt`, **1998 tokens**, `--task chat`, 3 runs, `--max-new 128`.

| Metric | Median | Runs |
| --- | ---: | --- |
| decode | **13.9 tok/s** | `13.9 / 15.1 / 13.5` (range 13.5–15.1) |
| prefill | **23.9 tok/s** | `23.9 / 25.3 / 22.1` |
| drafts kept | — | `0/1`, `0/0`, `1/1` |

This matches Wave 1B's `13.9 tok/s` exactly: **zero decode regression** from the tier-policy refactor.

### `parity-wave1c-cpu.json` — CPU-forced parity

`code_edit_prompt.txt`, `--deterministic --pcie-frac 0 --runs 1 --max-tokens 128`.

| Metric | Value |
| --- | --- |
| prefill | `73.1 tok/s` |
| decode | `9.84 tok/s` |
| output | `453 chars` |
| `text_sha256` | `9b8a2279c19b59ca6600e5b98346ea2343a79635bb511f300f5447a29b8e7696` |
| VRAM slots | `200` (`0.44 GiB`) |
| resident RAM | `15.8 GiB` |
| `oom_lines` | `[]` |

`--compare-parity` against `bench/results/archive/2026-12-06-basalt-wave1-kq-spec/parity-cpu-kq1.json`:
**`PARITY: PASS`** — bit-identical text, same hash, same character count.

## Step 3 review verdict

**`APPROVE WITH COMMENTS`.** The tier-policy split, plan-then-apply compaction and the guarded
`replace()` are correct as written; the five items below are latent preconditions, not current defects,
because `keep_hottest` and `record_lookup` have no live production caller yet in this wave.

## Deferred preconditions — must resolve before `keep_hottest` gets a live caller

1. **[latent]** Clamp the `keep_hottest` cursor reset and the per-layer `admit()` `hi` bound to
   `live_slots_` on shrunk segmented caches.
2. **[latent]** Resolve the `resident()` / `next_free_` inconsistency when `per_layer_ == false`
   (reject the configuration or update `next_free_`).
3. **[latent]** Add a sized-cache heterogeneous capacity-refusal regression test to
   `tests/core/expert_cache_keep_hottest_test.cpp` (and register it where CI can see it — see the CI
   coverage boundary above).
4. **[latent]** Emit a `q == 0` diagnostic in the `else` branch around `src/program/generate.cpp:9787`.
5. **[latent]** Consider returning `bool` from `replace()` so callers that hold a local residency mirror
   (`src/core/remote_expert_opt.cu:194`) stay in lockstep on refusals.
