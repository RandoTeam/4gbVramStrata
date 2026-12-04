# Gemma 4 26B-A4B QAT-UD-Q4_K_XL — Phase 0 Bottleneck Profiling Report (`2026-12-03`)

- **Binary:** `build-dev/strata-fourgbvram` (with opt-in `STRATA_VRAM_DUMP=1` added in [engine.hpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/fourgbvram/engine.hpp) and [engine.cpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/fourgbvram/engine.cpp); shipping config [strata-gemma4-qat-ud-q4_k_xl.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/strata-gemma4-qat-ud-q4_k_xl.json) untouched)
- **Artifacts:**
  - CPU quant benchmark: [quant_bench_q4_0.txt](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-03-gemma4-phase0-profile/quant_bench_q4_0.txt)
  - Nsight Systems (`nsys`) parsed summary: [nsys_summary.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-03-gemma4-phase0-profile/nsys_summary.json)
  - 22-prompt quality gate (`--repeat 2`): [gemma4-quality-gate.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-03-gemma4-phase0-profile/gemma4-quality-gate.json)
  - Unit check: `./build-dev/fourgbvram_kv_policy_test` -> **`39 checks passed`**

---

## 1. Exact VRAM Map (`STRATA_VRAM_DUMP=1` on RTX 3050 4 GB)

Measured right after `Engine::load()` on `gemma4_4k_dec64` (`max_context=32768`, `--kv-policy hybrid`, `--draft-model mtp-gemma-4-26B-A4B-it-Q8_0.gguf`):

| Allocation | Size (MiB) | Notes / Behavior |
| --- | ---: | --- |
| Total Card VRAM | **3,821.9** | CUDA visible device budget |
| Main model dense arena (`main_dense_mib`) | **1,322.8** | `30` layers dense weights (`Q4_0`), norms, router |
| Draft MTP dense arena (`draft_dense_mib`) | **297.3** | `4` draft layers (`Q8_0`), projections, head |
| Total dense weights (`dense_total_mib`) | **1,620.1** | `42.4%` of VRAM (permanent) |
| Fixed decode scratch (`scratch_few_mib`, `two_scratch=1`) | **26.1** | Kept permanently (`< kStageRows` layout) |
| Lendable prompt scratch (`prompt_map_mib`, `prompt_lends=1`) | **624.0** | Mapped during prefill (`prompt_mapped_mib=624.0`), lent to expert cache during decode |
| Work map (`work_map_mib`) | **0.0** | No extra VMM work buffer |
| Staging buffer (`stage_narrow` / `stage_wide`) | **128.0** -> **408.4** | `128.0 MiB` during decode; grows by `+280.4 MiB` during prefill |
| KV cache (initial -> `31K`) | **80.0** -> **640.0** | Initial `cover(1)` = `80.0 MiB`; at `30,801` tokens grows to `640.0 MiB` (`0 MiB` RAM after `promote_host_kv()`, which moved `32 MiB` in `30.9 ms` in CLI and `192 MiB` in `79.5 ms` in prior `server.py` sweep) |
| Initial routed expert cache (`arena_initial_mib`) | **492.0** | `488.2 MiB` weights = **`153 / 3,840` experts (`4.0%`)**; `--kv-policy hybrid` floor = `123 MiB` |
| CUDA context + fixed runtime buffers (residual) | **621.4** | `total - free - dense - scratch_few - prompt - stage - kv - arena` (`xq_`, `q8_`, `wlogits_`, `d_ids_`, `d_wts_`, `state_`, `ahead_dev_`, cuBLAS, driver) |
| Free reserve right after load (`free_mib`) | **230.3** | Reserve margin (`cudaMemGetInfo` free) |

**Key VRAM takeaway:** Between permanent dense weights (`1,620.1 MiB`), context/runtime buffers (`~621 MiB`), reserve (`~230 MiB`), and narrow staging (`128 MiB`), only **`~1.22 GiB`** remains for **KV cache + expert cache combined** during decode (even after lending all `624 MiB` of `prompt_map_`). At `31K`, `640 MiB` of `fp16` KV eats over half of that budget, capping VRAM expert hit rate at **`48.4%`** and pushing `51.6%` of routed expert compute across PCIe.

---

## 2. CPU `Q4_0` Microbenchmark (`quant_bench`)

Measured on idle CPU (`Ryzen 5 5500U`, Zen 2, 1 thread per `quant_bench`, median of 7) for Gemma 4's exact hidden dimensions (`n=2816` dense/expert input, `n=704` expert intermediate):

| Quant / Kernel | `--n` | ISA (`--arith`) | DRAM (GB/s) | L2 (GB/s) |
| --- | ---: | --- | ---: | ---: |
| `q4_0` (`avx2_q4_0_q8_0`) | 2816 | `avx2` | **7.74** | **10.99** |
| `q4_0` (`avx2_q4_0_q8_0`) | 704 | `avx2` | **6.85** | **9.43** |
| `q4_0` (`avx_q4_0_q8_0`) | 2816 | `avx` | 5.42 | 6.34 |
| `q4_0` (`generic_q4_0_generic`) | 2816 | `scalar` | 3.27 | 3.56 |
| `q4_K` (`avx2_q4_K_q8_K`) *(ref)* | 2816 | `avx2` | **11.37** | **19.20** |
| `q8_0` (`avx2_q8_0_q8_0`) *(ref)* | 2816 | `avx2` | **10.52** | **25.42** |

**Key CPU takeaway:** `q4_0` in `avx2_q4_0_q8_0` is **`32%` slower from DRAM (`7.74` vs `11.37 GB/s`) and `43%` slower from L2 (`10.99` vs `19.20 GB/s`) than `q4_K`** (and `-57%` from L2 vs `q8_0`).

---

## 3. `nsys` GPU + CUDA API Profiling (`4K` vs `31K Prefill` vs `31K Decode Delta`)

All three CLI runs used `temperature=0, seed=1` and verified `3/3` needle recall (`ZUBROVKA-7741`, `07:40`, `SP-88213-K`) in greedy output on `dec64`.

### A. Run Totals (`nsys profile --trace=cuda`)

| Metric | `4K dec64` (`4,103` -> `36` tok) | `31K pf1` (`30,801` -> `1` tok) | `31K dec64` (`30,801` -> `36` tok) |
| --- | ---: | ---: | ---: |
| Wall time (s) | 24.58 | 84.27 | 86.06 |
| Prompt speed (`tok/s`) | **591.1** | **453.3** | **454.0** |
| Decode speed (`tok/s`) | **24.56** *(36 tok)* | — *(1 tok)* | **21.02** *(36 tok)* |
| VRAM expert hit rate | 49.0% | 22.9% | 48.4% |
| CPU experts / Router wait (`ms/tok`) | `0.2` / `1.4` | `0.0` / `1.9` | `0.0` / `1.9` |
| Experts staged ahead / uses | `1,088` / `2,671` | `71` / `55` | `1,034` / `2,516` |
| MTP drafts accepted | `24 / 27` | `0 / 0` | `25 / 28` |
| Total GPU kernels (`ms`) | 5,183.6 | 64,494.7 | 65,222.0 |
| Total CUDA memcpy+memset (`ms`) | 4,595.0 | 23,697.5 | 24,457.2 |
| Total CUDA API time (`ms`) | 13,023.9 | 69,413.3 | 70,257.1 |

*(Note on `Engine::load()`: outside-VRAM experts are pinned via `cudaHostRegister` in `5.3–6.2 s` — `11.7 GiB`, `3,687` experts — plus `~2.7 s` in `cudaHostRegister` API and ~`4 s` weight H2D inside total `load_s = 7.2–9.7 s`.)*

### B. Why `31K` Prefill Drops (`591.1` -> `453.3 tok/s`)

In `gemma4_31k_pf1` (`64,494.7 ms` total GPU kernel time across `30,801` tokens):
1. **`gather_pieces_kernel`:** **`22,343.1 ms` (`34.6%` of all GPU kernel time, `1,482` calls, avg `15.08 ms`/call)** vs **`0 ms`** at `4K`. Copying/gathering KV chunks across non-contiguous/host KV segments during attention accounts for over a third of the entire 31K prefill kernel time.
2. **MMQ (`i8m_kernel` + `i8m_quantize4` + `gemm_tile`):** **`22,868.2 ms` (`35.5%`)** for MoE & dense matmuls.
3. **Unfused Prefill Attention (`cuBLAS` FP16 GEMMs + softmax/scale/group/ungroup):** **`13,900.0 ms` (`21.6%`)** — split across CUTLASS/Ampere FP16 GEMMs (`9,409.3 ms`), `attn_softmax_block_kernel` (`3,278.2 ms`, `6,740` calls), `attn_scale_kernel` (`630.5 ms`), and `attn_group`/`attn_ungroup` (`582.0 ms`). Gemma 4 lacks a FlashAttention-2 prefill kernel for `dim=256, per=2` (SWA) and `dim=512, per=8` (FULL).
4. **Norms / RoPE / Eltwise (`rms_norm`, `head_norm_rope`, `axpy`, `geglu`, `moe_sum`, `store_f16`, `copy`):** **`5,304.4 ms` (`8.2%`)**.

Together, **`gather_pieces_kernel` (`22.34 s`) + unfused Attention (`13.90 s`) = `36.24 s` (`56.2%` of all 31K prefill GPU time)**.

### C. Where Every Millisecond of `31K` Decode Goes (`dec64 - pf1`, `35` Tokens @ `21.02 tok/s` = `47.57 ms/tok`)

| Category | Delta (`35` tok) | Cost (`ms/tok`) | Main Contributors |
| --- | ---: | ---: | --- |
| **PCIe Transfers (`mem_delta`)** | **759.7 ms** | **21.71 ms/tok** | **H2D `672.2 ms` (`19.20 ms/tok`, `36.8` transfers/tok)** + **D2H `87.3 ms` (`2.50 ms/tok`, `5.0` transfers/tok)** |
| **GPU Kernels (`kern_delta`)** | **727.3 ms** | **20.78 ms/tok** | Partially overlapped with H2D on async stream |
| — Attention: 5 FULL layers (`dim=512, per=8`) | `269.0 ms` | **`7.69 ms/tok`** | `attn_score_reg_kernel` (`148.1 ms`, `80` calls @ `1.85 ms` avg) + `attn_value_t_kernel` (`120.8 ms`, `80` calls) — **no Split-K FlashDecode** |
| — Attention: 25 SWA + MTP layers | `87.3 ms` | **`2.49 ms/tok`** | `attn_score` (`31.8 ms`) + `attn_value` (`28.1 ms`) + `attn_softmax` (`27.4 ms`, `340–420` calls) |
| — Dense / LM head / MTP Draft MMVQ | `253.4 ms` | **`7.24 ms/tok`** | `native_mmvq_multi<Q40>` (`182.0 ms`), LM head `Q4_0` (`39.0 ms`), **MTP draft `Q8_0` (`32.1 ms`)** |
| — MoE `MMVQ Slots` (cached+staged) | `167.4 ms` | **`4.78 ms/tok`** | `native_mmvq_slots<Q40, 1>` (`96.5 ms`) + `<Q40, 2>` (`70.8 ms`, `548` calls each) |
| — `gemv_rows` + norms/axpy/eltwise | `54.0 ms` | **`1.54 ms/tok`** | `gemv_rows<float>` (`23.0 ms`, `590` calls) + norms/activations/copies (`31.0 ms`) |
| **CPU Wait & Launch (`api_delta`)** | — | — | `cudaEventSynchronize` (`14.74 ms/tok`) + `cudaStreamSynchronize` (`5.25 ms/tok`) + `cudaLaunchKernel` (`1.98 ms/tok`) + `cudaGraphLaunch` (`1.32 ms/tok`) + **`cudaGraphInstantiateWithFlags` (`0.82 ms/tok`)** |

*(Also recorded in stderr: `cpu_experts_ms_per_tok = 0.0 ms/token` — all 6 Zen 2 cores sit idle on expert math during `31K` decode while `19.20 ms/tok` is spent streaming `51.6%` missed experts via PCIe H2D staging (`1,034` uploads -> `2,516` uses across MTP windows).)*

---

## 4. 22-Prompt Quality Gate Baseline (`--repeat 2`)

- **Score:** **`21 / 22`** passed every attempt (`21` passed at least one), matching the documented `AGENTS.md` baseline (`21/22` in [bench/results/archive/2026-12-03-gemma4-phase0-profile/gemma4-quality-gate.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-03-gemma4-phase0-profile/gemma4-quality-gate.json)).
- **Passing (`21/22`, all `2/2`):** `math_mul`, `math_train`, `math_pencils`, `logic_roses`, `logic_order`, `code_palindrome`, `code_listcomp`, `json_city`, `tool_call`, `lang_russian`, `lang_german`, `instruction_words`, `instruction_five`, `summary_moe`, `fact_capital`, `seq_fib`, `math_change`, `lang_spanish`, `json_array`, `code_runs`, `needle_3facts` (`13,333` prompt tokens, `34.4–35.7 tok/s`, all 3 needles exact).
- **Failing (`1/22`):** `tool_loop` (`0/2`) — identical known failure (`grep` + `write_file` returned, omitting `read_file`).

---

## 5. Data-Backed Optimization Priorities (Phase 1 -> Phase 4)

1. **Priority 1 — Split-K FlashDecode & Paged/Tiled Prefill FlashAttention-2 (`kernels.cu` + `gemma4.cpp`) [Mostly Shared Engine]:**
   - **Evidence:** At `31K`, `gather_pieces_kernel` (`22.34 s`) + unfused prefill attention (`13.90 s`) consume **`56.2%` (`36.24 s`) of prefill GPU time**, and `5` FULL `dim=512, per=8` layers alone cost **`7.69 ms/tok` (`37.0%` of decode GPU kernel time)** because `attn_score_reg_kernel` (`1.85 ms`/launch) and `attn_value_t_kernel` (`2.09 ms`/launch) lack Split-K parallelism across SM blocks. Adding `dim=512, per=8` Split-K decode + FA-2 prefill (and `dim=256, per=2` register decode/FA-2 prefill) attacks the largest single GPU compute bottleneck for both prefill and `31K` decode.
2. **Priority 2 — Quantized KV (`int8` / `k8v5`) + Host-Spill/Scatter Avoidance & `prompt_map` Tuning [Shared KV Core + Gemma 4 Wiring]:**
   - **Evidence:** `640 MiB` `fp16` KV at `31K` leaves VRAM expert hit rate at only `48.4%`, causing **`19.20 ms/tok` PCIe H2D** (`1,034` expert uploads across 36 tokens) AND spilling KV during `31K` prefill (triggering `gather_pieces_kernel`). Quantized `k8v5` (~`2.4x` smaller KV) shrinks `31K` KV from `640 MiB` to ~`265–340 MiB`, eliminating prefill KV host spill, nearly halving FULL attention memory traffic, and freeing `~300+ MiB` (`~94+` hot expert slots) for higher VRAM hit rate — provided Gemma 4 passes `21/22` quality & `31K` needle tests without `O(L²)` `twin_` dequant overhead!
3. **Priority 3 — CPU-GPU Hybrid Co-Execution & `avx2_q4_0_q8_0` Multi-Row Zen 2 Optimization (`src/quant/x86/dot_avx2.cpp`, `cpu_experts.cpp`, `engine.cpp`) [100% Shared Engine]:**
   - **Evidence:** During `31K` decode, **`cpu_experts_ms_per_tok = 0.0`**, so all 6 Ryzen 5 5500U cores sit idle while PCIe spends `19.20 ms/tok` uploading missed experts; meanwhile single-thread `q4_0` runs at only `7.74 / 10.99 GB/s` vs `11.37 / 19.20 GB/s` for `q4_K`. Rebuilding `strata_quant` with Zen 2 tuning + multi-row `2–4x` `avx2_q4_0_q8_0` kernels + pipelining sparse single-token tail experts on CPU in parallel with `Ahead` PCIe/GPU attention directly overlaps the `19.20 ms/tok` PCIe wall!
4. **Priority 4 — Gemma 4 Draft Quantization (`Q8_0` -> `Q4_0`?) & Decode Graph Stability (`gemma4.cpp`) [Gemma-4-Specific]:**
   - **Evidence:** The `Q8_0` MTP drafter permanently occupies **`297.3 MiB`** of VRAM (worth ~`93` routed expert slots = ~`15%` higher expert cache capacity!) while `cudaGraphInstantiateWithFlags` still fires during decode (`0.82 ms/tok`), and `gemv_rows` + ungraphed draft launches add launch overhead (`3.30 ms/tok` CUDA launch/graph API).
