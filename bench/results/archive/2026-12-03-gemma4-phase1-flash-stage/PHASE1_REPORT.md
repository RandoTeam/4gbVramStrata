# Gemma 4 26B-A4B QAT-UD-Q4_K_XL — Phase 1 Optimization & Verification Report (`2026-12-03`)

- **Binary under test:** `build-dev/strata-fourgbvram` (`exe_sha256`: `70331562848d5c9947701401de68c744e0fa3ca297ade6aba7b5ccda29f6a652`, git base `63028f5dd` + Phase 1 edits)
- **Untouched baselines & shipping config:** [strata-gemma4-qat-ud-q4_k_xl.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/strata-gemma4-qat-ud-q4_k_xl.json), [strata-clover-apex-i-nanoplus.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/strata-clover-apex-i-nanoplus.json), `engine-fourgbvram/strata-fourgbvram`
- **Artifacts:**
  - Context sweep (Gemma 4 + Clover sanity): [results.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-03-gemma4-phase1-flash-stage/results.json)
  - Nsight Systems (`31K` CLI `pf1` vs `dec64`): [nsys_summary.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-03-gemma4-phase1-flash-stage/nsys_summary.json)
  - 22-prompt quality gate (`--repeat 2`): [gemma4-quality-gate.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-03-gemma4-phase1-flash-stage/gemma4-quality-gate.json)
  - Baselines compared against: [hybrid-kv-promote-3models/results.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-03-hybrid-kv-promote-3models/results.json), [phase0/nsys_summary.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-03-gemma4-phase0-profile/nsys_summary.json), [phase0/gemma4-quality-gate.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-03-gemma4-phase0-profile/gemma4-quality-gate.json)

---

## 1. Summary of Phase 1 Mechanisms (Shared Engine vs Gemma 4)

| # | Mechanism | Scope | Files |
| --- | --- | --- | --- |
| 1 | **`pre_widen` + `preserve_wide_stage_` + `Engine::kv_host_from()`** | **100% Shared Engine** | [engine.hpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/fourgbvram/engine.hpp), [engine.cpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/fourgbvram/engine.cpp) |
| 2 | **Host-KV Sequential Staging (`<= 1 MiB` tail of `score_`) + `!host_kv` Flash Guards** | **Shared Engine** (+ Gemma 4 wiring) | [kernels.hpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/include/strata/fourgbvram/kernels.hpp), [kernels.cu](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/fourgbvram/kernels.cu), [gemma4.cpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/fourgbvram/gemma4.cpp) |
| 3 | **FlashAttention-2 Prefill (`attn_flash256_kernel<2>` w/ `window`/`ring` + `attn_flash512_kernel` crossover)** | **100% Shared Engine** | [kernels.cu](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/fourgbvram/kernels.cu) |
| 4 | **Split-K Tensor-Core FlashDecode `fdec_kernel_512` + `fdec_merge_kernel<Group, D>`** | **Shared `fattn.cu`** + Gemma 4 wiring | [fattn.cu](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/fourgbvram/fattn.cu), [gemma4.hpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/fourgbvram/gemma4.hpp), [gemma4.cpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/fourgbvram/gemma4.cpp) |

### Why Step 5 Needed Host-KV Staging
In the intermediate Phase 1 build without host-KV staging, `pre_widen` eliminated `gather_pieces_kernel` (`22,343 ms -> 0 ms`) and dropped H2D memcpy (`21,369 -> 4,120 ms`), but allocating `stage_wide` (`408.4 MiB`) before `cover(30801)` increased host-backed KV during prefill from `32 MiB` to `312 MiB`. Because cuBLAS `cublasGemmStridedBatchedEx` repeatedly reads every key/value tile (`4` outer chunks × ~`16` M-tiles), uncached PCIe reads caused `cutlass_80_tensorop_s16816gemm_f16_256x128` (`4,787 -> 21,903 ms`) and `ampere_s1688gemm_fp16_128x128` (`2,758 -> 18,684 ms`) to spike by `+33,041 ms`, and `attn_flash512_kernel`'s `rows < 128` branch hit the `pos=30720, rows=81` tail across host KV (`1,676 ms`). Adding `!host_kv` Flash guards, restricting `rows < 128` to `pos < 2048`, reusing `<= 1 MiB` (`262,144` floats) at the tail of `score_` as a sequential D2D-staged block buffer (`kAttendResults * 2` -> `c = 512`), turned that `+33 s` host-KV penalty into an end-to-end **+44.2%** CLI `31K` prefill gain (`453.3 -> 653.5 tok/s`).

*Note on `ctx_16k`:* In `Engine::read()`, `take_prompt()` maps `624 MiB` of `prompt_map_` before `cover()` runs, so `pre_widen` still saw `avail < kv_more + stage_want + kv_reserve` and pre-widened at `16K` (`promoted 216 MiB` after prefill). With host-KV staging active, `16K` prefill stayed flat (`706.1 -> 701.7 tok/s`, `-0.6%`) while decode jumped `+18.9%` (`26.27 -> 31.23 tok/s`) and total request wall time improved (`38.45 s -> 34.73 s`).

---

## 2. Unit Tests & Kernel Register Usage (`cuobjdump`)

- **`./build-dev/fourgbvram_kv_policy_test`** (final build): **`39 checks passed`**
- **`./build-dev/fourgbvram_fattn_test flash_gemma4`** (final build): **`all passed` (16 / 16)**, `max_diff_fp64 <= 7.22e-03`:
  - `SWA d256 G2` (`window=1024, ring=2048`): `0.029–2.045 ms` across `pos=0..30000` (all on FA2)
  - `FULL d512 G8`: FA512 on `pos <= 1023` / short (`0.015–7.289 ms`), cuBLAS on `pos >= 4096` (`16.94–104.36 ms`), plus `host-stage pos 4096 rows 1024` (`3.63e-03`, `22.254 ms`) and `host-tail pos 29776 rows 81` (`3.63e-03`, `13.922 ms`).
- **Additional `fattn_test` suites (passed pre-Step-5.2, device code in `fattn.cu` unchanged):**
  - `fourgbvram_fattn_test` (`d256` prefill): `20 / 20` passed (`all passed`)
  - `fourgbvram_fattn_test dec` (`d256` decode up to `170K`): `26 / 26` passed (`all passed`)
  - `fourgbvram_fattn_test dec d512` (`q8` + `f16` up to `32K`): `22 / 22` passed (`<= 2.35e-03`, `1.46x–5.68x` vs `attend()`)
- **`cuobjdump -res-usage build-dev/strata-fourgbvram` (`sm_86`, final binary):**
  - `attn_flash256_kernel<2/8/16>`: `REG:253 STACK:0`
  - `attn_flash512_kernel`: `REG:255 STACK:0`
  - `fdec_kernel_512<1|2, true, 8>` (`f16`): `REG:84 / 136`, **`STACK:0`**, `SHARED:19,968 / 39,936`
  - `fdec_merge_kernel<8, 256|512>`: `REG:43 STACK:0`

---

## 3. End-to-End HTTP Context Sweep (Before vs After)

### A. Gemma 4 26B-A4B QAT-UD-Q4_K_XL (`port=8090`, `--kv-policy hybrid`, MTP Q8_0)

| Depth | Prefill Before | Prefill After | Δ Prefill | Decode Before | Decode After | Δ Decode | Hit % Before → After | KV (VRAM/RAM) | Needles (`content`) | Wall Before → After |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `chat_1_9k` (`1921`) | `422.9` | **`431.1`** | `+1.9%` | `29.91` | **`31.75`** | **`+6.2%`** | `49.2% → 52.8%` | `80 / 0 MiB` | — | `8.84 → 8.51 s` |
| `chat_1_9k_warm` | `12.3` *(1 tok)* | `12.5` *(1 tok)* | — | `33.94` | **`34.81`** | `+2.6%` | `51.3% → 56.6%` | `80 / 0 MiB` | — | `3.86 → 3.76 s` |
| `ctx_4k` (`4106/4109`) | `583.2` | **`603.4`** | `+3.5%` | `30.09` | **`32.13`** | **`+6.8%`** | `43.8% → 52.6%` | `160 / 0 MiB` | **`3/3`** | `20.83 → 22.12 s` |
| `ctx_16k` (`16384/16387`) | `706.1` | `701.7` | `-0.6%` | `26.27` | **`31.23`** | **`+18.9%`** | `44.2% → 52.8%` | `400 / 0 MiB` | **`3/3`** | `38.45 → 34.73 s` |
| `ctx_31k` (`30804/30807`) | `418.7` | **`473.0`** | **`+13.0%`** | `23.69` | **`28.38`** | **`+19.8%`** | `39.5% → 49.3%` | `640 / 0 MiB` | **`3/3`** | `93.53 → 76.52 s` |
| `ctx_31k_turn2_4k` (`4108/4111`) | `419.3` | `418.9` | `-0.1%` | `30.17` | **`31.63`** | **`+4.8%`** | `37.6% → 47.1%` | `640 / 0 MiB` | **`3/3`** | `23.53 → 25.18 s` |

- `overflow_count = 0` on all 6 requests; KV promoted `184 MiB` in `84.4 ms` on `ctx_31k` (`640 / 0 MiB` in VRAM for decode and Turn-2).

### B. Clover-35B-A3B APEX-I-NANOPLUS Sanity Check (`port=8080`, `--kv q8_0 --kv-policy hybrid`)

| Depth | Prefill Before | Prefill After | Δ Prefill | Decode Before | Decode After | Δ Decode | KV (VRAM/RAM) | Needles (`content` / `any`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ctx_4k` (`4112/4115`) | `698.6` | `685.1` | `-1.9%` | `39.50` | **`40.79`** | `+3.3%` | `86 / 0 MiB` | `0/3` / `3/3` *(length @ 512, matches baseline)* |
| `ctx_31k` (`30803/30806`) | `866.5` | **`869.3`** | `+0.3%` | `36.29` | `34.79` | `-4.1%` | `340 / 0 MiB` | **`3/3` / `3/3`** |

---

## 4. `nsys` `31K` CLI Comparison (`tok_31k.txt`, `30,801` tokens, `temperature=0, seed=1`)

| Metric | Phase 0 Baseline | Phase 1 Un-staged (intermediate) | Phase 1 Final | Δ Final vs Phase 0 |
| --- | ---: | ---: | ---: | ---: |
| **`gemma4_31k_pf1` Prefill (`tok/s`)** | `453.3` | `380.2` | **`653.5`** | **`+44.2%`** |
| `gemma4_31k_pf1` Wall time (`s`) | `84.27` | `95.83` | **`63.30`** | **`-24.9%`** |
| `pf1` Total GPU kernel time (`ms`) | `64,494.7` | `77,222.1` | **`42,038.5`** | **`-34.8%` (`-22.46 s`)** |
| `pf1` Total CUDA memcpy (`ms`) | `23,697.5` | `6,068.3` | **`7,692.5`** | **`-67.5%` (`-16.01 s`)** |
| `gather_pieces_kernel` (`ms` / calls) | `22,343.1` (`1,482`) | `0` | **`0`** | **Eliminated (`-22.34 s`)** |
| Attention prefill (`pf1`, all layers, `ms`) | `13,900.0` *(unfused)* | `44,664.2` *(host-KV spike)* | **`~11,761`** *(FA256 `1,598`, FA512 `121`, cuBLAS `6,470`, softmax/etc `3,573`)* | **`-15.4%` (`-2.14 s`)** |
| **`gemma4_31k_dec64` Decode (`tok/s`)** | `21.02` (`47.57 ms/tok`) | `23.36` (`42.81 ms/tok`) | **`25.82`** (`38.73 ms/tok`) | **`+22.8%` (`-8.84 ms/tok`)** |
| `5` FULL `d=512` layers decode (`ms/tok`) | **`7.69`** (`attn_score_reg` + `attn_value_t`) | `3.26` | **`3.28`** (`fdec_kernel_512` + `fdec_merge`) | **`-57.3%` (`2.34x` faster)** |
| `dec64` Needles & KV placement | `3/3`, `640/0 MiB` (`32 MiB` prom.) | `3/3`, `640/0 MiB` (`312 MiB` prom.) | **`3/3`, `640/0 MiB`** (`312 MiB` prom.) | Parity (`0 MiB` RAM) |

---

## 5. 22-Prompt Quality Gate (`--repeat 2`)

- **Phase 1 score:** **`21 / 22`** passed every attempt (`21` passed at least one) — exact parity with Phase 0 (`21 / 22`).
- **Only failure:** known `tool_loop` (`0/2`, merges `read_file` into `grep`, same as Phase 0).
- **Long-context gate (`needle_3facts`, `13,333` prompt tokens):** `2 / 2` passed (`1. ZUBROVKA-7741`, `2. Thursday at 07:40`, `3. SP-88213-K`).

---

## 6. Remaining Bottlenecks for Phase 2 & Phase 3

1. **Phase 2 — Quantized KV (`int8` / `k8v5` without `O(L²)` `twin_` overhead):** shrinks `31K` KV from `640 MiB` (`FP16`) to `~290–340 MiB`, eliminating prefill KV RAM spill completely, halving FULL decode KV bandwidth (`3.28 ms/tok -> ~1.7 ms/tok`), freeing `~300 MiB` for VRAM experts, and making **`64K` context fit 100% in VRAM**.
2. **Phase 3 — Zen 2 `avx2_q4_0_q8_0` multi-row optimization + CPU-GPU parallel sparse expert split:** `cpu_experts_ms_per_tok` is currently `0.0 ms/tok` at `31K` while `50.7%–55.1%` of routed experts cross PCIe (`native_mmvq_multi<Q40>` + `native_mmvq_slots<Q40>` = `~10.5 ms/tok`, `mem_delta` = `7.44 ms/tok`).
