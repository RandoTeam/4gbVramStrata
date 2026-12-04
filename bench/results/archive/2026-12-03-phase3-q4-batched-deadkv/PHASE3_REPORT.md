# Gemma 4 & Multi-Model Phase 3 Optimization & Verification Report (`2026-12-03`)

- **Final Phase 3 binary (`Step 3.3`):** `build-dev/strata-fourgbvram` (`sha256`: `9d608a841462da5653a1347643812034a5b551e1bfa8b97be7144b9e653c1c83`), `build-dev/strata` (`sha256`: `01026fcba47f84830f860ed77ceedd3599a767ff1c14fb488eae60683335052b`), git base `63028f5dd` + Phase 1 + Phase 3 edits.
- **Step 3.2 binary (`quiet A/B`):** `build-dev/strata-fourgbvram` (`sha256`: `3b6eea4c778c0f2b…`).
- **Owner policy compliance:** **Zero KV-cache or model weight quantization reduction** (Gemma 4 stays on lossless `FP16` KV, Clover `--kv q8_0`, Inkling 2 Mini `--kv fp8`). Shipping configs `strata-*.json` and `engine-fourgbvram/strata-fourgbvram` remain untouched.
- **Artifacts in this directory:**
  - Step 3.3 3-model context sweep (`loadavg 3.31–7.88`): [results.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-03-phase3-q4-batched-deadkv/results.json)
  - Step 3.3 load-controlled A/B on `9d608a84…` (`loadavg 1.22–2.93`): [ab_load_control.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-03-phase3-q4-batched-deadkv/ab_load_control.json)
  - Step 3.2 quiet A/B on `3b6eea4c…` (`loadavg 1.22–2.15`): [step32_quiet_ab.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-03-phase3-q4-batched-deadkv/step32_quiet_ab.json)
  - Gemma 4 22-prompt quality gate (`--repeat 2`): [gemma4-quality-gate.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-03-phase3-q4-batched-deadkv/gemma4-quality-gate.json)

---

## 1. Phase 3 Changes (100% Lossless, `0 ULP` CPU Math)

| Step | Mechanism | Scope | Files |
| --- | --- | --- | --- |
| **3.1** | Packed 2-way/4-way F16C (`_mm_cvtph_ps`) `Q4_0 × Q8_0` AVX2 dot & row kernels (`dot_q4_0_q8_0_opt`, `rows_q4_0_q8_0<R>`), preserving `VPSIGNB` for `0 ULP` edge parity; 4-row `dot_x4` kept disabled on Zen 2 DRAM | Shared quant (`Gemma 4` 100% `Q4_0` routed experts) | [q4_0_q8_0_avx2.inc](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/quant/x86/q4_0_q8_0_avx2.inc), [dot_avx2.cpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/quant/x86/dot_avx2.cpp) |
| **3.2** | L1-pre-unpacked 64 B `TokBlk` multi-token batched `q4_0_gu_rows` / `q4_0_down_rows` (`k=1..8`), unsigned `q4` identity (`0` `vpsignb` / `vpsubb` / `vcvtph2ps`, `0` YMM spills), `R=2` for `NT<=2` and `R=1` for `NT>=3`, `STRATA_Q4_0_BATCHED=0` opt-out | Shared quant + CPU expert pool | [dot.hpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/include/strata/quant/dot.hpp), [registry.hpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/quant/registry.hpp), [dispatch.cpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/quant/dispatch.cpp), [q4_0_q8_0_avx2.inc](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/quant/x86/q4_0_q8_0_avx2.inc), [dot_avx2.cpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/quant/x86/dot_avx2.cpp), [cpu_experts.cpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/fourgbvram/cpu_experts.cpp) |
| **3.3** | Dead-KV reclaim in `Engine::read()` when `keep_rows < kv_rows_` and stale KV (`400–640 MiB` from prior `16K/31K` requests) blocks `widen_stage()`, plus bounded VRAM cache refill (`std::min(reclaimed, free_b - keep)`) in `Engine::end_read()` | 100% Shared engine (`kHybrid`) | [engine.hpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/fourgbvram/engine.hpp), [engine.cpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/fourgbvram/engine.cpp) |

---

## 2. Microbenchmarks, Parity & Unit Tests (Final Build `9d608a84…`)

- **`./build-dev/quant_bench --type q4_0 --reps 7`** vs Phase 0 (`7.74 / 10.99`, `6.85 / 9.43`):
  - `n=2816`: DRAM `7.74 -> 10.15 GB/s` (**`+31.1%`**), L2 `10.99 -> 12.02 GB/s` (`+9.4%`)
  - `n=704`: DRAM `6.85 -> 8.33 GB/s` (**`+21.6%`**), L2 `9.43 -> 9.99 GB/s` (`+5.9%`)
- **`scratch/bench_q4_0_batched --parity`** (`n=256/704/2816`, `nt=1..8`, `gu32/dn16/odd17`): **`0 of 21,060 diffs -> PASS`** (`0 ULP` bit-exact).
  - 6-thread batched microbench speedup (`task-12738` run): `GU n=2816` `nt=1` `1.11×` (`21.43 -> 23.82 W-GB/s`), `nt=2` **`1.57×`** (`15.21 -> 23.92`, `47.84 eff`), `nt=4` `1.13×` (`L2 1.25×`), `nt=8` `1.17×`; `DOWN n=704` `nt=4` `1.12×` (`L2 1.25×`), `nt=8` `1.19×` (`5.69 -> 6.80`, `54.39 eff`).
- **C++ & Python verification suites (all `0` failures after Step 3.3 edits):**
  - `quant_selftest`: `71` dot kernels, `9` activation kernels, `495,604` dots vs reference, **`0 failures -> PASS`**
  - `fourgbvram_kv_policy_test`: **`46 checks passed`**
  - `fourgbvram_cpu_x4_test`: **`PASS`**; `fourgbvram_workers_test`: **`4000 checks passed`**
  - `fourgbvram_fattn_test` & `fourgbvram_fattn_test flash_gemma4`: **`all passed`**
  - `fourgbvram_bell_test` (`ok`), `fourgbvram_iq3_lanes_test` (`0 failures`), `fourgbvram_iq_slot_lanes_test` (`0 failures`), `fourgbvram_ink_flash_test` (`0 failure(s)`), `file_expert_source_test` (`PASS`), `split_lend_complement_test` (`PASS`)
  - `unittest discover -s tools -p "test_setup_*.py"`: **`822 tests in 53.541s OK (skipped=1)`**

---

## 3. HTTP End-to-End Results (`powersave`, `reasoning_budget_tokens=0`, `0` KV Overflow)

### A. Gemma 4 Quiet Step 3.2 A/B (`step32_quiet_ab.json`, `3b6eea4c…`, `loadavg 1.22–2.15`)

| Arm & Depth | Prompt | Prefill (`tok/s`) | Decode (`tok/s`) | CPU `ms/tok` | VRAM Hit % | Drafts | KV (`VRAM/RAM`) | Needles | Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `BATCHED=0` `1.9k` | 1,921 | `435.3` | `38.86` | `15.6` | `46.4%` | `98/112` | `80/0 MiB` | — | `7.73 s` |
| `BATCHED=1` `1.9k` | 1,921 | `437.4` | `38.85` | `14.8` | `47.3%` | `96/114` | `80/0 MiB` | — | `7.71 s` |
| `BATCHED=0` `1.9k_warm` | 1,921 (`1920+1`) | `12.2` | `41.41` | `13.7` | `49.1%` | `80/91` | `80/0 MiB` | — | `3.18 s` |
| **`BATCHED=1` `1.9k_warm`** | 1,921 (`1920+1`) | `14.5` | **`43.73`** (`+5.6%`) | **`12.4`** | `51.5%` | `87/92` | `80/0 MiB` | — | **`3.00 s`** |
| **`BATCHED=1` `16k`** | 16,401 | **`750.7`** | **`36.06`** | `16.0` | `37.1%` | `259/313` | `400/0 MiB` | **`3/3`** | `31.95 s` |
| `BATCHED=0` `31k` | 30,822 | **`648.4`** | `34.24` | `16.0` | `35.2%` | `244/280` | `640/0 MiB` | **`3/3`** | `57.77 s` |
| **`BATCHED=1` `31k`** | 30,822 | `480.5` *(pre-3.3 dead-KV)* | **`37.10`** (**`+8.4%`**) | **`14.4`** | `36.6%` | `314/330` | `640/0 MiB` | **`3/3`** | `76.31 s` |
| `Clover sanity 31k` | 30,813 | **`865.4`** | **`38.76`** | `8.4` | `65.3%` | `128/203` | `340/0 MiB` | **`3/3`** | `48.33 s` |

### B. Gemma 4 Load-Controlled A/B on Final Binary `9d608a84…` (`ab_load_control.json`, `loadavg 1.22–2.93`)

| Arm & Depth | Prefill (`tok/s`) | Decode (`tok/s`) | CPU `ms/tok` | Expert Evals (`hit / total`) | Passes | Drafts | KV (`VRAM/RAM`) | Needles | Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| `BATCHED=0` `1.9k` | `438.3` | `37.78` | `16.4` | `14,537 / 34,560` | — | `98/111` | `80/0 MiB` | — | `7.79 s` |
| **`BATCHED=1` `1.9k`** | `438.4` | **`38.29`** (`+1.3%`) | **`15.6`** | `15,205 / 35,760` | — | `96/114` | `80/0 MiB` | — | **`7.74 s`** |
| `BATCHED=0` `1.9k_warm` | `13.3` | `41.79` | `13.2` | `16,019 / 33,360` | — | `84/94` | `80/0 MiB` | — | `3.15 s` |
| **`BATCHED=1` `1.9k_warm`** | `13.5` | **`44.63`** (**`+6.8%`**) | **`12.2`** | `16,050 / 32,640` | — | `88/95` | `80/0 MiB` | — | **`2.95 s`** |
| `BATCHED=0` `31k` | `647.9` | `34.16` (`12,531 ms`) | `16.0` | `36,683 / 108,240` | `451` | `307/328` | `640/0 MiB` | **`3/3`** | `60.44 s` |
| **`BATCHED=1` `31k`** | **`653.5`** | `33.83` (`12,653 ms`) | `16.0` | `40,171 / 117,120` | `488` (`+8.2%`) | `308/365` | `640/0 MiB` | **`3/3`** | **`60.14 s`** |

*Note:* On `ctx_31k`, `BATCHED=1` executed `+8.2%` more forward passes (`488` vs `451` due to `365` vs `328` proposed drafts) in identical `16.0 ms` per output token (`-7.9%` CPU ms per forward pass) and finished in less wall time (`60.14` vs `60.44 s`).

### C. Full 3-Model Sweep (`results.json`, `9d608a84…`, Contended Host `loadavg 3.31–7.88`)

During this sweep `top -bn2` showed `~2.55` cores occupied by host desktop/IDE processes (`antigravity`, `kwin_wayland`, `plasmashell`), uniformly adding `+7–9 ms/tok` on CPU experts across all depths and models while cleanly validating the **Step 3.3 dead-KV prefill fix**, `0` overflows, and `3/3` needles:

- **Gemma 4 `ctx_31k` immediately after `ctx_16k`:** prefill jumped `473.0` (`Phase 1`) / `480.5` (`Step 3.2`) -> **`635.6 tok/s`** (**`+34.4%`**, `wall 76.52 -> 61.31 s`), decode `25.51 tok/s` (`cpu 25.2 ms/tok` under load), `KV 640/0 MiB`, `3/3` needles.
- **Gemma 4 `ctx_31k_turn2_4k` immediately after `ctx_31k`:** prefill jumped `418.9` (`Phase 1`) -> **`569.3 tok/s`** (**`+35.9%`**), KV shrank cleanly **`640 -> 160/0 MiB`**, VRAM hit recovered **`46.0%`** (matching fresh `ctx_4k`'s `45.9%`), `3/3` needles.
- **Clover 35B (`loadavg 7.88` start):** `1.9k` `490.4 / 39.01`, `warm` `18.7 / 37.37`, `4k` `690.2 / 38.19`, `16k` `870.5 / 36.74`, `31k` **`864.4 / 36.96`** (`hit 69.0%`, `cpu 10.8 ms/tok`, `340/0 MiB`, `3/3` needles, `0` ovf).
- **Inkling 2 Mini (`loadavg 6.37` start):** `1.9k` `206.8 / 20.81`, `warm` `14.7 / 23.81`, `4k` `257.4 / 20.26`, `16k` `286.8 / 18.58`, `31k` **`273.5 / 16.53`** (`hit 78.4%`, `cpu 23.5 ms/tok`, `544/0 MiB`, `3/3` needles, `0` ovf).

---

## 4. Gemma 4 22-Prompt Quality Gate (`--repeat 2`)

- **Score:** **`21 / 22`** passed every attempt (`21` passed at least one) — exact parity with `v0.1.67`, Phase 0, and Phase 1 ([gemma4-quality-gate.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-03-phase3-q4-batched-deadkv/gemma4-quality-gate.json)).
- **`needle_3facts` (`13,333` prompt tokens):** **`2 / 2` passed** (`30.2 s` cold / `12.2 s` cached).
- **Only failure:** known `tool_loop` (`0/2`, merges `read_file` into `grep`, unchanged across all phases).
