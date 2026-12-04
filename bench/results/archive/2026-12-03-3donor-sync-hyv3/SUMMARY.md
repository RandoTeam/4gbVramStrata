# 3-Donor Synchronization (`Waves 1–4`) & `Hy-MT3` (`hy_v3`) Verification Report (`2026-12-03`)

- **Built binaries under test:**
  - `build-dev/strata-fourgbvram` (`sha256`: `bc23833235c696a289da740f3fc18254c0f48f5852e4dd93015fafae14ceb313`)
  - `build-dev/strata` (`sha256`: `e57b53e77c5f1fcf1fea0d4ebee586fa0d79a3ed2b3e36b58312a67de5570a43`)
  - Frozen `v0.1.67` shipping reference (`engine-fourgbvram/strata-fourgbvram`, `sha256`: `c35a23c3aa37a7124123590ebdc9c1e2ac383aef267a0492dea162ec37162d53`, `bench/baselines/REGISTRY.json`) — untouched.
- **Policy & config compliance:** Zero KV or weight precision reduction (`Gemma 4` stays `FP16` KV, `Clover` `--kv q8_0`, `Inkling 2 Mini` `--kv fp8`). Shipping `strata-*.json` configs and `bench/baselines/REGISTRY.json` remain untouched. `brand_names.py --check` and `rename_fourgbvram.py --check` both report `0 file(s)`.

---

## 1. Adopted Changes (`Strata v0.2.24`, `PolyStrata v0.2.20-poly.9`, `Basalt v0.6.2`, Issue `#28`)

- **Wave 1 — Native `hy_v3` (`Hy-MT3 30B-A3B`) + Setup/HIP Hygiene:**
  - Native `hy_v3` adapter ([hy_v3.hpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/fourgbvram/hy_v3.hpp), [hy_v3.cpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/fourgbvram/hy_v3.cpp)), NeoX RoPE + pre-RoPE QK RMS norm, dense leading layers (`!ffn_gate_inp.weight`), FP16 and `--kv q8_0` hybrid VMM caches, `hunyuan-dense` pre-tokenizer (`DEEPSEEK3_SEQUENCE`) in [strata_tokenizer.py](file:///home/ilia/Документы/OpenCode/4gbVramStrata/tools/strata_tokenizer.py), `setup.py` `hymt3` preset + `853cba81d` shard filtering, [test_setup_hymt3.py](file:///home/ilia/Документы/OpenCode/4gbVramStrata/tools/test_setup_hymt3.py), and HIP Win32 header guards (`7f19930d4`).
  - Verified via synthetic 2-layer `hy_v3` GGUF (`fp16` & `q8_0` GPU vs CPU `max_diff=0.000000e+00`, `7/7` identical greedy tokens `[246, 112, 271, 246, 121, 271, 101]`, `--check-batch 2` `4/4`).
- **Wave 2 — CUDA Kernels (`PolyStrata` `686ba9fa8`, `5f969cdf2`, `337600a69`):**
  - Specialized `kDsSmTile=16` tag-free `ds_part_kernel<HAS_TAGS>` (preserving `__launch_bounds__(768)` for `kDsRows=24`), `float4` `taps==4` `ink_conv_mix*`, and `__shared__ swk[16]` in [inkling2.cu](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/fourgbvram/inkling2.cu).
  - Full-lane grouped `NVFP4`/`IQ3`, `STAGE_GRID` SMEM staging, hoisted `r`/`c`, and 8-value `nvfp4_dq8` prompt dequant (preserving null-slot early exits) in [iq_kernels.cu](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/kernels/cuda/iq_kernels.cu) and [native_mmvq.cu](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/kernels/cuda/native_mmvq.cu).
  - Verified on RTX 3050: `fourgbvram_inkling2_test` (`637 checks, 0 failed`), `fourgbvram_ink_flash_test` (`0 failed`), `fourgbvram_iq3_lanes_test` (`0 failures`), `fourgbvram_iq_slot_lanes_test` (`0 failure(s)`).
- **Wave 3 — Staging, VMM Rollback & Watchdog (`PolyStrata` `efd0222f2`, `432437210`, `c7a368430`):**
  - Opt-in `STRATA_FOURGBVRAM_MIRROR_LENT`, opt-in `--stage-ring 0|1`, VMM `cover()` rollback contract ([vmm_rollback.hpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/include/strata/fourgbvram/vmm_rollback.hpp)), Win32/POSIX page-aligned locking ([memory.cpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/platform/memory.cpp)), and `majflt`-aware page-fault stall watchdog ([server.py](file:///home/ilia/Документы/OpenCode/4gbVramStrata/serve/server.py)).
  - Verified via 4-arm `STRATA_GPU_EXPERTS=2` parity (`MIRROR_LENT=0|1` × `--stage-ring=0|1` all emitted `246,112,271,246,121,271`), `test_vmm_rollback`, `kv_policy_test` (`46/46`), `memory_test`.
- **Wave 4 — Engine Determinism (`Strata` `afb43ae35`), H2D Flush & Quote/Fence Parser (`Basalt` `b1797061`, `bd4f0db34`), Fast Paths & RFC 9112 (`PolyStrata` `f5bde7228`, `562684d6b`):**
  - Opt-in `--deterministic` / `STRATA_DETERMINISTIC=1` in [generate.cpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/program/generate.cpp); `cudaStreamQuery` H2D submit flushes in [engine.cpp](file:///home/ilia/Документы/OpenCode/4gbVramStrata/src/fourgbvram/engine.cpp); `PromptEncoder` exact-hit & `encode_known_prefix` in [strata_tokenizer.py](file:///home/ilia/Документы/OpenCode/4gbVramStrata/tools/strata_tokenizer.py); `self.fence` preservation + quoted-string `\n` check + `ends_in_a_quote` continuation + `_held_tail`/`InklingOutputParser` fast paths in [frontend.py](file:///home/ilia/Документы/OpenCode/4gbVramStrata/serve/frontend.py) & [server.py](file:///home/ilia/Документы/OpenCode/4gbVramStrata/serve/server.py); RFC 9112 close-on-malformed-chunked-body in [server.py](file:///home/ilia/Документы/OpenCode/4gbVramStrata/serve/server.py).
  - Verified: parser/tokenizer tests (`142 OK`), server/models/slots/responses tests (`476 OK, skipped=1`), setup tests (`827 OK, skipped=1`).

---

## 2. 3-Model Context Sweep (`powersave`, `reasoning_budget_tokens=0`, `0` KV Overflow)

Full data: [results.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-03-3donor-sync-hyv3/results.json). Hardware governor: `powersave`; `/proc/loadavg` at model starts: `4.15` (`gemma4`), `6.20` (`clover`), `5.59` (`inkling`).

| Model | `1.9K` cold (`pre / dec`) | `1.9K` warm (`pre / dec`) | `4K` (`pre / dec`) | `16K` (`pre / dec`) | `31K` (`pre / dec`) | `Turn-2 4K` | `KV` max (`VRAM/RAM`), Needles |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Gemma 4 26B** (`FP16` KV) | `432.9 / 28.76` | `13.6 / 33.35` | `593.4 / 31.09` | **`727.6 / 28.83`** | **`632.0 / 26.36`** | **`580.6 / 30.71`** | `640/0 MiB`, `3/3` everywhere, `0` ovf |
| **Clover 35B** (`--kv q8_0`) | `492.4 / 35.25` | **`19.8 / 44.49`** | `687.7 / 39.66` | `869.8 / 36.53` | `865.3 / 35.09` | `—` | `340/0 MiB`, `3/3` everywhere, `0` ovf |
| **Inkling 2 Mini** (`--kv fp8`) | **`230.5 / 21.72`** | **`13.7 / 24.64`** | **`292.7 / 20.82`** | **`327.0 / 19.30`** | **`309.7 / 17.33`** | `—` | `544/0 MiB`, `3/3` everywhere, `0` ovf |

- **Key Wave 2 win:** `Inkling 2 Mini` prefill jumped **`+11.5%` to `+14.0%`** across every depth vs Phase 3 (`206.8 -> 230.5`, `257.4 -> 292.7`, `286.8 -> 327.0`, `273.5 -> 309.7 tok/s`), while decode held or exceeded prior levels even under `loadavg 5.59`.

---

## 3. Interleaved ABBA `--stage-ring 0` vs `1` (`stage_ring_ab.json`)

| Model | Prompt | `--stage-ring 0` median (`pre / dec`) | `--stage-ring 1` median (`pre / dec`) | Prefill Delta | Notes |
| --- | --- | ---: | ---: | ---: | --- |
| **Clover 35B** | `chat_1_9k` (`1,904` tok) | `501.8 / 35.09` | **`567.85`** `/ 34.63` | **`+13.2%`** | `decode` `-1.3%` on identical prompt |
| **Clover 35B** | `ctx_16k` (`16,385` tok) | `853.6 / 38.22` | **`883.4`** `/ 34.80` | **`+3.5%`** | `ring_1` stopped earlier (`319`/`357` vs `512` tok) on arm-tagged prompt (`43/75` vs `101/146` drafts) |
| **Inkling 2 Mini** | `chat_1_9k` (`1,981` tok) | `231.55 / 21.09` | **`253.30`** `/ 21.05` | **`+9.4%`** | `decode` `-0.2%` (neutral) |
| **Inkling 2 Mini** | `ctx_16k` (`16,401` tok) | `327.95 / 19.05` | **`341.90`** `/ 18.97` | **`+4.3%`** | `decode` `-0.4%` (neutral), all `3/3` needles |

---

## 4. 22-Prompt Quality Gates (`--repeat 2`)

- **Clover 35B (`clover-quality-gate.json`):** **`22 / 22`** passed every attempt (`needle_3facts 2/2`, `tool_loop 2/2`).
- **Inkling 2 Mini (`inkling-quality-gate.json`):** **`22 / 22`** passed every attempt (`needle_3facts 2/2`, `tool_loop 2/2` — improved from `21/22` in `v0.1.67`).
- **Gemma 4 26B (`gemma4-quality-gate.json` from Phase 3):** **`21 / 22`** (`needle_3facts 2/2`, known `tool_loop 0/2`).
