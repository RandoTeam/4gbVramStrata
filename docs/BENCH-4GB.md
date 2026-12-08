# Measured on a 4 GB card

What this project's engine does on the laptop it is made for. Every number here comes from a run on that laptop;
nothing is estimated.

**The laptop:** NVIDIA GeForce RTX 3050 Laptop, 4 GB of VRAM, `sm_86`; AMD Ryzen 5 5500U, 6 cores and 12 threads;
32 GB of DDR4-3200. The Windows 11 rows below were measured with CUDA 12.8 (`strata-fourgbvram.exe`); the
[Linux section](#linux-ubuntu-2604-2026-11-12-the-same-laptop-the-os-changed) has the same hardware on Ubuntu 26.04
with a locally compiled engine (CUDA 13.3). The newest row — the engine updated to the donor's v0.1.45-poly.10, with
the old binary measured beside the new one in the same session — is
[poly.7 → poly.10](#poly7--poly10-2026-11-20-the-engine-updated-the-numbers-did-not-move).

**What the server prints.** Each request adds one line to the log:

```text
strata serve: prompt 495 tokens = 12 reused + 483 read in 2151 ms (224.6 tok/s), 9148 generated in 349079 ms (26.2 tok/s), drafts accepted 1009 of 1492
```

## The number that matters now (2026-11-03, evening): a chat request on a saved prompt

Everything below this section was measured before there was a saved prompt, and much of it in the engine's raw token-id
mode — the model continues the text instead of answering a question. That is a different task, and its speed is not
what a person sees. Both are now measured side by side, with the same saved prompt (`bench/speed/prompt.txt`, about
1,900 tokens, a question at the end), the same engine, eight runs each, 128 new tokens, 32K context, on a quiet machine:

| Model | Task | Written tokens/s, median (range) | Prompt read | Draft guesses kept |
| --- | --- | ---: | ---: | ---: |
| Clover APEX-I-NANOPLUS | **chat through the server** | **38.1 (32.6-39.1)** | 449 tokens/s | 22-51 of 41-74 |
| Clover APEX-I-NANOPLUS | raw continuation | 31.1 (29.5-34.4) | 496 tokens/s | 32-53 of 55-81 |
| Flint UD-Q3_K_XL | **chat through the server** | **21.9 (20.5-22.4)** | 331 tokens/s | 1-8 of 5-19 |
| Flint UD-Q3_K_XL | raw continuation | 21.6 (21.2-23.3) | 326 tokens/s | 28 of 38-40 |

The engine was `strata-fourgbvram.exe` with SHA-256 `a37654f5f940047f…`, built from the commit this page ships with;
the settings are the ones setup writes (Clover `--tail-skip 6 --no-graphs --kv q8_0`; Flint `--prompt-batch 512
--expert-swaps 32 --no-graphs`). The rows are `bench/speed/results/*.json`, the appended log is `bench/speed/runs.log`,
and the harness is `bench/speed/run.py`.

**The earlier table — 47.5 and 40.7 written tokens/s — is not reproduced.** Its prompt was not saved and its logs were
lost, so it cannot be re-run; the same request today writes at 38.1 and 21.9. It is kept further down with that mark,
because a number that did not reproduce is part of the record, not something to erase.

Two things stand out:

- **Flint's draft head keeps almost none of its guesses on a question-answering prompt** (1 to 8 of 5 to 19). That is
  where its time goes: the earlier 40.7 was written on a task where the guesses were kept.
- **The raw continuation is not always faster than chat.** With a question at the end of the text, continuing the
  document is the *harder* task (Clover 31.1 against 38.1), which is the opposite of what a prose prompt shows.

- *prompt N tokens* is what the request carried; *reused* is what the conversation cache already held, *read* is
  what the engine had to take in, and the speed is for the read part.
- *generated* is the answer, and its speed counts from the first token to the last.
- *drafts accepted* is the draft head's guesses the model kept; the rest it replaced.

## Linux (Ubuntu 26.04, 2026-11-12): the same laptop, the OS changed

The same hardware as above, now running Ubuntu 26.04, driver 595, CUDA 13.3, with the engine compiled locally from
this repository (`engine-fourgbvram/strata-fourgbvram`, SHA-256 `285f20e579b6bc19…`, `sm_86`). The run config is
unchanged: `--max-context 32768 --tail-skip 6 --no-graphs --kv q8_0`. **The decode numbers in this section are not
reproduced by the same binary on 2026-11-20 (36.1 → 44.5); the comparison that replaces them is
[poly.7 → poly.10](#poly7--poly10-2026-11-20-the-engine-updated-the-numbers-did-not-move) below.**

**The saved-prompt chat task** (`bench/speed/prompt.txt`, 1,904 tokens, 128 new, eight runs):

| Model | Task | Written tokens/s, median (range) | Prompt read |
| --- | --- | ---: | ---: |
| Clover APEX-I-NANOPLUS | **chat through the server** | **36.1 (34.2-44.3)** | **543 tokens/s** |
| Clover APEX-I-NANOPLUS (Windows 11, above) | chat through the server | 38.1 (32.6-39.1) | 449 tokens/s |

The decode medians are inside each other's range: the OS change did not make the answer faster or slower in any way
that reproduces. Prompt reading is the real difference: **543 against 449 tokens/s, about 21% faster**.

**The full suite** (`./bench.sh --long --runs 3`, the engine's own timings, medians of three fresh prompts):

| Test | Result |
| --- | ---: |
| chat decode, 9 short answers | 38.8 tokens/s (34.0-44.4) |
| 4K prompt, 4,019 tokens | 712.5 tokens/s, first token 5.65 s |
| 16K prompt, 16,058 tokens | 661.4 tokens/s, first token 24.30 s |
| **32K prompt, 31,294 tokens** | **613.6 tokens/s, first token 51.06 s** |
| agent session (6 turns, 4 tools) | cache hit 68.5%, turn decode 32.8 tokens/s |

The 32K row is a real 31,294-token prompt with 24 new tokens, not a 1,900-token prompt with a 32K context *setting*.
It is the row to quote for "32K on this laptop". The report is
`bench/results/2026-11-12-community-rtx-3050-laptop-gpu-clover-35b-a3b-preview-apex-i-nanoplus-q/`.

**After the performance profile (same day, second run).** CPU governor and power profile were set to `performance`
before this run; the engine, config, model and prompts are the same, and the card was free (120 MiB used):

| Test | Before | Performance profile | Change |
| --- | ---: | ---: | ---: |
| 4K prompt | 712.5 tok/s | 718.3 tok/s | +0.8% |
| 16K prompt | 661.4 tok/s | 703.4 tok/s | +6.4% |
| **32K prompt** | **613.6 tok/s** | **668.2 tok/s** | **+8.9%** |
| 32K first token | 51.06 s | 46.90 s | -8.2% |
| chat decode | 38.8 tok/s | 38.7 tok/s | unchanged |
| agent decode | 32.8 tok/s | 33.1 tok/s | +0.9% |

The gain is in prefill and grows with depth, which is where the CPU computes more of the experts; decode is unchanged
inside its range. The second report is
`bench/results/2026-11-12-community-rtx-3050-laptop-gpu-clover-35b-a3b-preview-apex-i-nanoplus-q-2/`.

**What changed for Linux.** Setup installs CUDA on Ubuntu 26.04 from NVIDIA's repository (there is no
`cuda-toolkit-13-0` there; it takes 13.3). The benchmark no longer calls PowerShell or writes a `C:\Temp` profile. The
32K test used to be skipped whenever the context was 32768, because the old margin check demanded 32768 + 24 + 256
tokens; it now measures 32,000 and reports the actual count (31,294).

**64K is possible, with a price at depth.** A duplicate run config with `--max-context 65536` (the 32K one otherwise
unchanged; local, not in git) starts on this card and keeps **674 of 10,240 experts** in VRAM (0.7 GiB, 3,515 MiB
used), against 784 at 32K. A **57,897-token** prompt reads at **634.3 tok/s** (91.3 s) and its 16 new tokens decode at
**8.2 tok/s** at that depth. So 64K is usable for a long document and a short answer, not for a fast conversation;
32K remains the daily window. The launcher is `run-clover-apex-i-nanoplus-64k.sh`, and its desktop shortcut opens the
chat page in the browser.

## Lossless Hybrid-KV Promotion & Gemma 4 Phase 1 Context-Sweep Progression (2026-12-03, Uncommitted Working Tree)

Measured on the same 4 GB Linux reference laptop (RTX 3050 Laptop 4 GB `sm_86`, Ryzen 5 5500U, `30.7 GiB` usable RAM, Ubuntu 26.04, CUDA 13.3, `powersave` CPU governor) under strict quality-preservation rules (**zero precision reduction**: Gemma 4 stays on lossless `FP16` KV). Direct chronological comparison anchors every working-tree checkpoint (`8d2b30e5…` `all4-context-sweep` -> `b18817ff…` `hybrid-kv-promote` -> `70331562…` `Phase 1`) against the frozen `v0.1.67` release baseline in `bench/baselines/REGISTRY.json` (`c35a23c3…`), with full logs archived in `bench/results/archive/2026-12-02-all4-context-sweep/`, `bench/results/archive/2026-12-03-hybrid-kv-promote-3models/`, `bench/results/archive/2026-12-03-gemma4-phase0-profile/`, and `bench/results/archive/2026-12-03-gemma4-phase1-flash-stage/`.

**Table 1 — HTTP Server Context-Sweep Progression (`powersave`, `reasoning_budget_tokens=0`, `0` KV overflow; cells show `prefill / decode tok/s`):**

| Model & Depth | `v0.1.67` Frozen (`REGISTRY.json`) | `2026-12-02` Pre-Fix (Firefox open, `8d2b30e5`) | `2026-12-03` Hybrid Promote (`b18817ff`) | **`2026-12-03` Phase 1 (`70331562`)** | Phase 1 KV / CPU `ms/tok` / Needles |
| --- | ---: | ---: | ---: | ---: | --- |
| **Gemma 4 26B** `1.9K` cold (`1921`) | `39.4` *(quiet think)* / `31.25` *(v0.1.66)* | `416.6 / 27.38` | `422.9 / 29.91` | **`431.1 / 31.75`** (`+6.2%` dec vs promote) | `80/0 MiB`, `21.0 ms/tok`, `—` |
| **Gemma 4 26B** `1.9K` warm (`1920+1`) | `35.2` | `10.5 / 28.26` | `12.3 / 33.94` | **`12.5 / 34.81`** (`+2.6%`) | `80/0 MiB`, `18.7 ms/tok`, `—` |
| **Gemma 4 26B** `4K` (`4109`) | `—` | `573.5 / 22.83` | `583.2 / 30.09` | **`603.4 / 32.13`** (`+6.8%`) | `160/0 MiB`, `20.5 ms/tok`, `3/3` |
| **Gemma 4 26B** `16K` (`16387`) | `601.8 / 24.4` | `706.2 / 21.59` | `706.1 / 26.27` | **`701.7 / 31.23`** (**`+18.9%`** vs promote, **`+28.0%`** vs `v0.1.67`) | `400/0 MiB`, `19.9 ms/tok`, `3/3` |
| **Gemma 4 26B `31K` (`30807`)** | `492.8 / 10.2` (`416/224 MiB`) | `423.2 / 11.74` (`496/144`) | `418.7 / 23.69` (`640/0`) | **`473.0 / 28.38`** (**`+19.8%`** vs promote, **`2.78×`** vs `v0.1.67` `10.2`) | **`640/0 MiB`**, `21.4 ms/tok`, `3/3` |
| **Gemma 4 26B** `31K` Turn-2 `4K` (`4111`) | `—` | `—` | `419.3 / 30.17` | **`418.9 / 31.63`** (`+4.8%`) | `640/0 MiB`, `21.5 ms/tok`, `3/3` |
| **Clover 35B** `4K` (`4115`, `--kv q8_0`) | `—` | `685.7 / 33.09` | `698.6 / 39.50` | **`685.1 / 40.79`** | `86/0 MiB`, `10.1 ms/tok`, `3/3` any |
| **Clover 35B** `31K` (`30806`, `--kv q8_0`) | `872.3 / 32.8` | `869.4 / 30.39` | `866.5 / 36.29` | **`869.3 / 34.79`** (`+6.1%` vs `v0.1.67`; `-4.1%` vs promote) | `340/0 MiB`, `11.2 ms/tok`, `3/3` |
| **Inkling 2 Mini** `1.9K / 16K / 31K` (`--kv fp8`) | `25.65 / 20.5 / 18.9` | `20.35 / 17.35 / 15.91` | `21.96 / 19.31 / 17.30` | *(not re-run in Phase 1)* | `544/0 MiB`, `3/3` needles (`2026-12-03` promote) |

- **Gemma 4 Quality Gate (`--repeat 2`, 22 prompts):** **`21 / 22`** passed every attempt (`bench/results/archive/2026-12-03-gemma4-phase1-flash-stage/gemma4-quality-gate.json`), identical pass/fail set to `v0.1.67` and Phase 0 (`needle_3facts` `2/2`; only fail known `tool_loop` `0/2`).

**Table 2 — CLI `nsys` `31K` Profiling Delta (`tok_31k.txt`, `30,801` tokens, `temperature=0, seed=1` — raw CLI task, separate from HTTP):**

| Metric | Phase 0 Baseline | Phase 1 Final (`70331562`) | Change |
| --- | ---: | ---: | ---: |
| `gemma4_31k_pf1` Prefill speed (`tok/s`) | `453.3` | **`653.5`** | **`+44.2%`** |
| `gemma4_31k_pf1` Wall time (`s`) | `84.27` | **`63.30`** | **`-24.9%`** |
| `gather_pieces_kernel` (`ms`) | `22,343.1` | **`0.0`** | **Eliminated (`-22.34 s`)** |
| `pf1` Total GPU kernel time (`ms`) | `64,494.7` | **`42,038.5`** | **`-34.8%` (`-22.46 s`)** |
| `pf1` Total CUDA memcpy (`ms`) | `23,697.5` | **`7,692.5`** | **`-67.5%` (`-16.01 s`)** |
| `gemma4_31k_dec64` Decode speed (`tok/s`) | `21.02` | **`25.82`** | **`+22.8%`** |
| `5` FULL `d=512` layers decode (`ms/tok`) | `7.69` | **`3.28`** | **`-57.3%` (`2.34×` faster)** |

- **Key takeaway:** In real HTTP decode at `31K` on Gemma 4 (`28.38 tok/s` = `35.2 ms/tok`), `CPU experts` accounts for **`21.4 ms/tok` (~61%)**, and **`11.2 ms/tok` (~39%)** on Clover (`34.79 tok/s` = `28.7 ms/tok`), making lossless CPU `Q4_0` AVX2 + multi-token `down` optimization (Phase 3) the highest-leverage next step without touching KV precision.

### Phase 3: Lossless Q4_0 Batched AVX2 + Dead-KV Pre-Widen Fix (2026-12-03, Uncommitted Working Tree)

Continuing directly from Phase 1 on the same 4 GB Linux reference laptop (`powersave`, `reasoning_budget_tokens=0`, `0` KV overflow, **zero precision reduction**), Phase 3 adds packed F16C `Q4_0 × Q8_0` AVX2 math (`+31.1%` `quant_bench` DRAM `7.74 -> 10.15 GB/s` at `n=2816`, `+21.6%` at `n=704`), L1-pre-unpacked `TokBlk` multi-token `q4_0_gu_rows` / `q4_0_down_rows` (`0 of 21,060` diffs vs reference; `1.57×` 6T `nt=2` GU DRAM in `bench_q4_0_batched`), and a dead-KV reclaim in `Engine::read()` before `widen_stage()` + bounded `end_read()` cache refill. Archived in `bench/results/archive/2026-12-03-phase3-q4-batched-deadkv/`:

| Model & Depth | Phase 1 (`70331562`) | Step 3.2 Quiet A/B (`3b6eea4c`, `load 1.2–2.1`) | Step 3.3 Final A/B (`9d608a84`, `load 1.2–2.9`) | Step 3.3 3-Model Sweep (`9d608a84`, `load 3.3–7.9`* ) | Notes (`CPU ms/tok` / `KV` / `Needles`) |
| --- | ---: | ---: | ---: | ---: | --- |
| **Gemma 4 26B** `1.9K` cold | `431.1 / 31.75` | **`437.4 / 38.85`** (`+22.4%` dec) | **`438.4 / 38.29`** (`+1.3%` vs `BATCHED=0`) | `427.2 / 29.52` | Quiet CPU `14.8–15.6 ms/tok`; `80/0 MiB` |
| **Gemma 4 26B** `1.9K` warm | `12.5 / 34.81` | **`14.5 / 43.73`** (**`+25.6%`**) | **`13.5 / 44.63`** (**`+6.8%`** vs `41.79` `BATCHED=0`) | `9.9 / 33.53` | Quiet CPU `12.2–12.4 ms/tok`; `80/0 MiB` |
| **Gemma 4 26B** `4K` (`4109`) | `603.4 / 32.13` | `—` | `—` | `598.8 / 29.71` | `160/0 MiB`, `3/3` needles |
| **Gemma 4 26B** `16K` (`16401`) | `701.7 / 31.23` | **`750.7 / 36.06`** (`+15.5%` dec) | `—` | `718.9 / 26.74` | `400/0 MiB`, `3/3` needles |
| **Gemma 4 26B `31K` (`30822`)** | `473.0 / 28.38` | `480.5 /` **`37.10`** (`CPU 14.4 ms/tok`) | **`653.5 / 33.83`** (`488` passes, `60.14 s`) | **`635.6`** `/ 25.51` (`61.31 s`) | **Dead-KV fix:** `+34.4%` `31K` prefill after `16K`; `640/0 MiB`, `3/3` |
| **Gemma 4 26B** `31K` Turn-2 `4K` | `418.9 / 31.63` | `—` | `—` | **`569.3`** `/ 29.47` (**`+35.9%`** prefill) | KV shrank **`640 -> 160/0 MiB`**, hit `46.0%`, `3/3` |
| **Clover 35B** `1.9K / 16K / 31K` | `869.3 / 34.79` *(31K)* | `865.4 / 38.76` *(31K, CPU `8.4`)* | `—` | `490.4/39.01` · `870.5/36.74` · **`864.4/36.96`** | `340/0 MiB`, `3/3` needles everywhere |
| **Inkling 2 Mini** `1.9K / 16K / 31K` | `—` | `—` | `—` | `206.8/20.81` · `286.8/18.58` · `273.5/16.53` | `544/0 MiB`, `3/3` needles everywhere |

*Host contention note (`Step 3.3 3-Model Sweep`):* `top -bn2` during that sweep showed ~`2.55` cores occupied continuously by IDE/compositor processes (`loadavg 3.31 -> 7.88 -> 6.37`), raising `CPU experts` across all runs while preserving the dead-KV prefill speedup; `ab_load_control.json` on `9d608a84…` confirmed full speed at `loadavg 1.22–2.93` (`44.63` warm, `653.5 / 33.83` at `31K`, completing `+8.2%` more drafted passes in `16.0 ms/out_tok` = `-7.9%` CPU time per forward pass).
- **Phase 3 Gemma 4 Quality Gate (`--repeat 2`, 22 prompts):** **`21 / 22`** passed every attempt (`bench/results/archive/2026-12-03-phase3-q4-batched-deadkv/gemma4-quality-gate.json`; `needle_3facts` `2/2`, only known fail `tool_loop` `0/2`), and all C++/Python verification suites (`quant_selftest` `495,604` dots, `kv_policy_test` `46/46`, `bench_q4_0_batched` `0/21,060` diffs, `fattn_test`, `ink_flash_test`, `workers_test`, `822` Python setup tests) passed with `0` failures.

### 3-Donor Sync (Waves 1–4) & `hy_v3` Verification (`2026-12-03`, Uncommitted Working Tree)

Synchronized Waves 1–4 from `Niko1221/Strata` (`v0.2.24`), `VecSzn/PolyStrata` (`v0.2.20-poly.9`), `jesdga95/basalt` (`v0.6.2`), and Issue `#28` (`tencent/Hy-MT3-30B-A3B` / `hy_v3`) into `build-dev/strata-fourgbvram` (`sha256` `bc23833235c696a2…`) and `build-dev/strata` (`e57b53e77c5f1fcf…`) with **zero KV/weight precision reduction** (`Gemma 4` `FP16` KV, `Clover` `--kv q8_0`, `Inkling 2 Mini` `--kv fp8`). Archived in `bench/results/archive/2026-12-03-3donor-sync-hyv3/`:

| Model & Depth (`powersave`, `0` KV ovf) | `v0.1.67` Frozen (`REGISTRY.json`) | Phase 3 (`9d608a84`, `load 3.3–7.9`) | **3-Donor Sync (`bc238332`, `load 4.15–6.20`)** | Notes (`KV VRAM/RAM`, Needles) |
| --- | ---: | ---: | ---: | --- |
| **Gemma 4 26B** `1.9K` cold / warm | `39.4` *(think)* / `35.2` | `427.2 / 29.52` · `9.9 / 33.53` | `432.9 / 28.76` · `13.6 / 33.35` | `80/0 MiB`, `hit 53.4% / 57.0%`, `0` ovf |
| **Gemma 4 26B** `4K` / `16K` | `—` · `601.8 / 24.4` | `598.8 / 29.71` · `718.9 / 26.74` | `593.4 / 31.09` · **`727.6 / 28.83`** | `3/3` needles, `160/0` · `400/0 MiB` |
| **Gemma 4 26B `31K`** / `Turn-2 4K` | `492.8 / 10.2` · `—` | `635.6 / 25.51` · `569.3 / 29.47` | **`632.0 / 26.36`** · **`580.6 / 30.71`** | `2.58×` decode vs `v0.1.67`, `KV 640 -> 160/0 MiB`, `3/3` |
| **Clover 35B** `1.9K` cold / warm | `503.8 / 38.2` · `43.97` *(prom.)* | `490.4 / 39.01` · `37.37` | `492.4 / 35.25` · **`19.8 / 44.49`** | `44/0 MiB`, `cpu 8.3 ms/tok` warm |
| **Clover 35B** `4K` / `16K` / `31K` | `—` · `883.2/36.8` · `872.3/32.8` | `690.2/38.19` · `870.5/36.74` · `864.4/36.96` | `687.7 / 39.66` · `869.8 / 36.53` · `865.3 / 35.09` | `3/3` needles, `86..340/0 MiB`, `0` ovf |
| **Inkling 2 Mini** `1.9K` cold / warm | `215.0 / 25.65` · `24.49` *(prom.)* | `206.8 / 20.81` · `14.7 / 23.81` | **`230.5 / 21.72`** · **`13.7 / 24.64`** | Prefill **`+11.5%`** vs Phase 3, `96/0 MiB` |
| **Inkling 2 Mini** `4K` / `16K` / `31K` | `255.0/21.1` *(prom.)* · `311.1/20.5` · `298.3/18.9` | `257.4/20.26` · `286.8/18.58` · `273.5/16.53` | **`292.7 / 20.82`** · **`327.0 / 19.30`** · **`309.7 / 17.33`** | Wave 2 CUDA kernels: **`+13.2%..+14.0%`** prefill, `3/3` needles |

- **Opt-in `--stage-ring 0` vs `1` ABBA A/B (`stage_ring_ab.json`, 2 fresh runs/arm):**
  - **Clover 35B:** `1.9K` prefill `501.8 -> 567.85 tok/s` (**`+13.2%`**, dec `35.09 -> 34.63`); `16K` prefill `853.6 -> 883.4 tok/s` (**`+3.5%`**, dec `38.22 -> 34.80` on shorter arm-tagged answers `319/357` vs `512` tok).
  - **Inkling 2 Mini:** `1.9K` prefill `231.55 -> 253.30 tok/s` (**`+9.4%`**, dec `21.09 -> 21.05`); `16K` prefill `327.95 -> 341.90 tok/s` (**`+4.3%`**, dec `19.05 -> 18.97`). Default stays `--stage-ring 0`.
- **`hy_v3` Synthetic Parity (`test_hy_v3_synth.py`) & 4-Arm `MIRROR_LENT`/`--stage-ring` Parity:** `fp16` and `--kv q8_0` GPU vs CPU `max_diff=0.000000e+00`, `7/7` identical greedy tokens `[246, 112, 271, 246, 121, 271, 101]`, `--check-batch 2` `4/4` on both, and identical output `246,112,271,246,121,271` across `MIRROR_LENT=0|1` × `--stage-ring 0|1` at `STRATA_GPU_EXPERTS=2`.
- **22-Prompt Quality Gates (`--repeat 2`):** **Clover 35B `22 / 22`** (`clover-quality-gate.json`) and **Inkling 2 Mini `22 / 22`** (`inkling-quality-gate.json`, `tool_loop 2/2`, `needle_3facts 2/2`); Unit/Setup/Serve checks: GPU unit tests (`inkling2_test` `637/637`, `ink_flash`, `iq3_lanes`, `iq_slot_lanes`), parser/tokenizer (`142 OK`), server/models/slots/responses (`476 OK, skipped=1`), setup (`827 OK, skipped=1`).

## Post-v0.1.67 Recovery & Split-I/O Optimization (2026-12-02, Uncommitted Working Tree)

Measured on the same 4 GB Linux reference laptop (RTX 3050 Laptop 4 GB `sm_86`, Ryzen 5 5500U, 30.7 GiB usable RAM, Ubuntu 26.04, CUDA 13.3, current `powersave` / `balance_performance` governor) on locally built `build-dev/strata` and `build-dev/strata-fourgbvram` against the frozen `v0.1.67` binary `engine-fourgbvram/strata-fourgbvram` (`c35a23c3aa37a712…`), archived in `bench/results/archive/2026-12-02-post-v0167-recovery/`:

- **AVX2 `Q2_0` bit-plane kernel + barrierless pool (`STRATA_Q2_BITPLANE=1`, `STRATA_POOL_DEP=1`):** Default-enabled bit-plane `Q2_0` rows (`2.40×–2.67×` single-thread kernel speedup), vectorized `act_quant_q8_1_avx2` packing, and barrierless `mode 7` `dep_task` for `q2_native_kernels` (`0`-ULP CPU parity).
- **Stage 2 global `STRATA_UNBUFFERED_LOAD=1` (`O_DIRECT` everywhere) on `Qwen3.8-Flash-Next Q2_0` — `not reproduced on real RU+HTML generation (reverted)`:** Although 128-token `prompt.txt` runs measured `200.1 tok/s` prefill / `12.5 tok/s` decode (`n = 3`), disabling the OS page cache during decode on real Russian/Three.js generation (`strata-qwen38-q2_0.log` Run `#24`) dropped page-cache hits to `0.0%`, amplified NVMe reads **4.9×** (`42.8 → 208.3 MB/tok`), and crashed decode to **`5.4 tok/s`** (`1,342` tokens). Global `O_DIRECT` was removed from `strata-qwen38-q2_0.json` and replaced beside it with **split I/O**:
  - **Split I/O (`Qwen3.8-Flash-Next Q2_0`):** Linux `O_DIRECT` startup fill + 6-thread page touch (`~55 s → 29.3 s` cold load, `189/189` lend-region slots kept in pinned RAM) + batched `O_DIRECT` prefill (`pdirect_`, `8` threads, `kRing=32`, `batch=8`) + buffered `STRATA_IO_PREFETCH=1` decode (`data/expert-profile.bin`). Controlled ablations also kept `STRATA_RAM_ADAPT=0` (`-6.3%` to `-17.5%`), `default_cold_mode() = 4` (`3` collapsed under `read_direct`), `SuffixDrafter` `min_match = 3`, and `lm_prepare` `min_s = 2 * m.T` (`37.3` vs `32.8` on short prompts).
- **Cross-model `strata-fourgbvram` (`--kv-policy hybrid` in daily configs + fixes):**
  - **Basalt `#593` `bells()` on `Qwen35` (`Clover`) & `Gemma4` (`Gemma 4`) — `not adopted (reverted)`:** Enabling `bells()` disabled `vram_ahead()` and bypassed `AdaptivePcieSplit`, dropping VRAM hits by `10–24 pp` (`76.5% → 66.4%` on Clover, `58.3% → 40.4%` on Gemma 4) and costing `3–5 tok/s` (`fourgb_bell_parity.json`, `fourgb_opt_speed.json`).
  - **Opt-in CPU thread pinning (`STRATA_CPU_AFFINITY=1`, default OFF):** Pinning workers `1..5` while leaving calling thread `0` unpinned caused core collisions on 6C/12T Ryzen (`35.6 → 40.1–41.5 tok/s` on Clover when off); affinity pinning is now opt-in.
  - **Reusable `upload_as(kGuessMat)` pool & buffers (`Inkling 2 Mini`):** Cold load shortened **`16.4 s → 9.2–9.6 s`** (`1.78×`), with `--kv-policy hybrid` lifting `15.3K`-token `needle_3facts` decode from **`11.4 → 18.7 tok/s` (`+64%`)**.
  - **Parser & frontend fixes (`serve/`):** Restored native GGUF templates on Clover/Gemma 4 (removing foreign `xhigh` injection), kept tags literal inside `assistant.reasoning_content`, and fixed `InklingOutputParser.state` / `.buf` aliasing (`serve/frontend.py`) so post-thinking content tokens never trigger `reasoning_budget_tokens` mid-answer.
  - **KV safety & cleanup (`src/fourgbvram/engine.cpp`, `src/core/verify.cpp`, `src/kernels/cuda/kv_stream.cu`):** Reclaimed `stage_lent_` + synchronized rollback in `Engine::cover()` under `hybrid_kv`, and sub-chunked `qsa_kv_resolve` past `4,096` tokens (`0` KV overflow).

| Model & Config | Workload | Runs | Load | Prompt Read | **Answer Write** | Notes / Verification |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Qwen3.8-Flash-Next Q2_0** (Stage 2 `STRATA_UNBUFFERED_LOAD=1`, **reverted**) | `bench/speed/prompt.txt` (1,946 tok) | 3 | 31.0–31.1 s | 200.1 tok/s | 12.5 tok/s *(reverted)* | **Not reproduced on RU+HTML:** real generation fell to **`5.4 tok/s`** (`208.3 MB/tok`, `0%` page cache) |
| **Qwen3.8-Flash-Next Q2_0** (`build-dev/strata`, split I/O: `O_DIRECT` startup+prefill, `STRATA_IO_PREFETCH=1` decode, `data/expert-profile.bin`) | `bench/speed/prompt.txt` (1,946 tok) | 1+1 | **29.3 s** | **192.5 tok/s** | 10.1 / **12.5** tok/s (`p1` / `p2`) | Prefill `+51%` vs `127.2` buffered (`144,940 → 21,185` faults); `189/189` lend slots |
| | `bench/prompts/ru_html_room.txt` (875 tok) | 1 | 29.7 s | **119.7 tok/s** | **8.16 tok/s** (`1,007` tok) | Beat `IO_PREFETCH=0` (`6.95`) & `RAM_ADAPT` (`7.64`); `2.17×` vs `55.1` prefill |
| | `needle_3facts` (13,764 tok, 32K ctx) | 1 | 29.5 s | **225.5 tok/s** | **7.47 tok/s** (`128` tok) | **+83%** vs `123.2` buffered; `-90.7%` faults; **`3/3` needles**, **`0` KV overflow** |
| **Clover-35B-A3B APEX-I-NANOPLUS** (`build-dev/strata-fourgbvram`, `--kv q8_0 --kv-policy hybrid --tail-skip 6 --no-graphs`) | `bench/speed/prompt.txt` (1,904 tok) | 3 | 5.5–5.7 s | **498.1 tok/s** | **40.3 tok/s** (`40.1–41.5`) | Affinity OFF arm (`clover_th6_noaff`) on `powersave` governor |
| | `bench/prompts/ru_html_room.txt` (833 tok) | 1 | 6.0 s | 458.4 tok/s | **38.13 tok/s** (`11,848` tok) | `finish: "stop"`, `tok_1500_11848: 38.27`, `KV 170/0 MiB`, `0` overflow |
| **Gemma 4 26B-A4B QAT-UD-Q4_K_XL** (`build-dev/strata-fourgbvram`, `--draft-model` MTP-Q8_0, `--kv-policy hybrid`) | `bench/prompts/ru_html_room.txt` (848 tok) | 1 | 9.3 s | 363.2 tok/s | **30.80 tok/s** (`8,959` tok) | `finish: "stop"`, `tok_1500_8959: 31.61`, `KV 240/0 MiB`, Firefox **`html-gate PASS`** (`1280×714`) |
| **Inkling 2 Mini UD-Q3_K_XL** (`build-dev/strata-fourgbvram`, `--attn-requant q5_k --loop-bf16 --tail-skip 4 --kv fp8 --kv-policy hybrid`) | `bench/speed/prompt.txt` (1,981 tok) | 1+1 | **9.2 s** | 207.4 tok/s | 23.26 / **24.98** tok/s (`p1` / `p2`) | Reusable `upload_as` pool cut load `16.4 → 9.2 s` (`1.78×`) |
| | `needle_3facts` (15,323 tok, 32K ctx) | 1 | 9.6 s | **284.4 tok/s** | **18.71 tok/s** (`128` tok) | **+64%** vs `--kv-policy host` (`11.41 tok/s`); `KV 288/0 MiB`, **`3/3` needles** |

## 4gbVramStrata v0.1.67 (2026-12-01): Basalt 5-Candidate Optimizations & Opt-in `--kv k8v5`

Measured on the same 4 GB Linux reference laptop (RTX 3050 Laptop 4 GB `sm_86`, Ryzen 5 5500U, 30 GB usable RAM, Ubuntu 26.04, CUDA 13.3) with `--kv-policy hybrid --conversation-cache-mib 0`, shared `expert-profile.txt` copied per arm, interleaved `BEFORE ↔ AFTER` (`n = 2` rounds) across `BEFORE` (`ade1096ad7458b9f…`) and `AFTER` (`a61c5d8078aa9761…`, followed by final commit `c29cfc154` / `51d79d1461b66efa…` making `STRATA_SPILL_WIN_READ` opt-in `default 0`):

- **AVX2 multi-token + `q2_0_unpack64` (`edd89b7b3`):** sequential 64-code `Q2_0` unpacking, `rows_by_eight` (`Q4_0`, `Q8_0`, `Q2_0`, `IQ4_NL`, `NVFP4`), and multi-token `rows_{q5_1,iq1_s,iq1_m}` (495,604 `quant_selftest` dots, `0` failures).
- **Adaptive miss ranking, PCIe split, & CPU prequant (`e4e67de80`):** multi-token `vram_ahead()` ranking, zero-sync `AdaptivePcieSplit` up to 4 non-evicting staging slots, looped `admit_min_for_passes(n_pass_)`, and `bell_publish_rows` / concurrent `cpu_prequant_act`.
- **Short eval CUDA graph replay & opt-in `STRATA_SPILL_WIN_READ` (`99fd685cb`, `c29cfc154`):** CUDA Graph replay enabled for short non-windowed `eval(n <= window)` calls. `STRATA_SPILL_WIN_READ=64` slowed short follow-up prefill by `-21.2%` to `-22.0%` (`1004 → 1276 ms` on Gemma 4, `1085 → 1390 ms` on Inkling 2) because 5–8 decode-window calls re-stream cold RAM experts, so it is kept **opt-in (`default 0`)**.
- **`sm_86` occupancy & opt-in `--kv k8v5` (`1ec548150`):** `16`-warp `value_warps()` + `3×` wave fill on 48-warp Ampere SMs (`inkling2.cu`), `<8, 512/WARP>` register-blocked int8 scores (`REG:76, LOCAL:0`), and **opt-in `--kv k8v5`** (256-pt WHT Hadamard rotation + `Q8_0` keys + asymmetric `Q5_1` values) for Gemma 4 and Qwen35/Clover (`kv_k8v5_test`: 2,072 checks PASS, cosine `0.99957–0.99963`).

| Model & Settings | Scenario (tokens) | `BEFORE` Read | **`BEFORE` Write** | `AFTER` Read | **`AFTER` Write** | Notes |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Gemma 4 26B-A4B QAT-UD-Q4_K_XL** (`fp16` KV, `--draft-model` MTP-Q8_0) | `chat_1_9k` (1,918 read, warm ablation, `n=2`) | 470.5 tok/s | 34.0 tok/s | 456.8 tok/s | **35.2 tok/s** | **+3.5%** decode (`VRAM 49.4% → 52.8%`; `PCIE_ADAPTIVE=0` drops to `34.6` / `49.6%`) |
| | `chat_1_9k` (1,921 read, final `51d79d14` R1 thinking on) | 427.9 tok/s | 37.8 tok/s | 424.6 tok/s | **39.4 tok/s** | **+4.2%** decode (35.05s vs 40.97s wall) |
| | `followup_t2` (64 read after 481 reused, `n=2`) | 63.7 tok/s (1,004 ms) | 36.7 tok/s | **66.5 tok/s (961 ms)** | **37.8 tok/s** | Fast path with `win_read=0` beats `BEFORE` (6.66s vs 6.82s wall) |
| | `mid_16k` (15,988 read, `n=2`, `KV 400/0 MiB`) | 585.7 tok/s | 22.0 tok/s | **601.8 tok/s** | **24.4 tok/s** | **+10.9%** decode, `3/3` needles |
| | `end_31k` (30,988 read, `n=2`, `KV 416/224 MiB`) | 482.4 tok/s | 9.1 tok/s | **492.8 tok/s** | **10.2 tok/s** | **+12.1%** decode, `3/3` needles |
| **Gemma 4 `--kv k8v5`** (opt-in, `290/0 MiB` KV at 31K) | `end_31k` (30,988 read, `n=2`, `KV 290/0 MiB`) | 482.4 tok/s | 9.1 tok/s | 242.5 tok/s | **15.9 tok/s** | **+74.7%** decode vs `BEFORE` & **`0 MiB` RAM spill** (`51d79d14` R1/R2: `17.3–17.6 tok/s`), `3/3` needles; prefill ~2× slower (`O(L²)` prompt dequant) |
| **Inkling 2 Mini UD-Q3_K_XL** (`--attn-requant q5_k --loop-bf16 --tail-skip 4 --kv fp8`) | `chat_1_9k` (1,981 read, warm ablation, `n=2`) | 215.3 tok/s | 25.0 tok/s | 214.9–215.1 tok/s | **25.6–25.7 tok/s** | **+2.4–2.8%** decode |
| | `followup_t2` (37 read after 505 reused, `n=2`) | 34.1 tok/s (1,085 ms) | 25.7 tok/s | **34.3 tok/s (1,077 ms)** | **26.2 tok/s** | Zero short-read penalty with `win_read=0` |
| | `mid_16k` (15,990 read, `n=2`, `KV 352/0 MiB`) | 312.5 tok/s | 19.6 tok/s | 311.1 tok/s | **20.5 tok/s** | **+4.6%** decode, `3/3` needles |
| | `end_31k` (30,990 read, `n=2`, `KV 544/0 MiB`) | 298.8 tok/s | 17.4 tok/s | 298.3 tok/s | **18.9 tok/s** | **+8.6%** decode, `3/3` needles |

*Note:* The 8-run `v0.1.66` baseline rows (`bench/speed/results/`) and historical `v0.2.19-poly.1` / `poly.10` / Windows rows are kept unchanged below. Windows decode speed has not been re-measured on hardware since `v0.1.45-poly.10`.

## Opt-in `--kv-policy hybrid` (2026-11-30): keeping long-context KV in VRAM on 4 GB

All runs in this section were measured on the same laptop hardware (RTX 3050 Laptop 4 GB `sm_86`, Ryzen 5 5500U, 6 CPU
threads, 30 GB usable RAM, Ubuntu 26.04, CUDA 13.3) on a quiet machine, locally built binary
`engine-fourgbvram/strata-fourgbvram` (SHA-256 `e1f1a1572e2290b0…`, commit `3d8f54df2`, tracking
[PolyStrata](https://github.com/VecSzn/PolyStrata) `v0.2.20-poly.7` subset + topology-aware CPU pool). Default engine
behavior (`--kv-policy host`) is unchanged; `--kv-policy hybrid` is strictly opt-in. Windows has not been re-measured
since `v0.1.45-poly.10`.

**Interleaved `HOST` vs `HYBRID` across the 32K context** (`chat` task through `serve/server.py`, `n = 2` interleaved
rounds per model with `HOST ↔ HYBRID` order swapped between rounds, `temperature = 0`, `max_tokens = 128`,
`--conversation-cache-mib 0`, shared `expert-profile.txt` copied per arm; ~1.9K uses `bench/speed/prompt.txt`, while
4K / 16K / 31K use synthetic 3-needle archive prompts verifying `3/3` retrieval):

| Model & Settings | Depth (tokens) | `HOST` Read | **`HOST` Write** | `HOST` KV (VRAM/RAM) | `HYBRID` Read | **`HYBRID` Write** | `HYBRID` KV (VRAM/RAM) | Speedup / Needles |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Clover-35B-A3B APEX-I-NANOPLUS** (`--max-context 32768 --tail-skip 6 --no-graphs --kv q8_0`, 897/10,240 experts `0.9 GiB`, auto floor `231 MiB`) | 1,904 | 497.6 tok/s | 36.8 tok/s | 44 / 0 MiB | 503.8 tok/s | **38.2 tok/s** | 44 / 0 MiB | 1.04× / — |
| | 4,083 | 701.5 tok/s | 31.8 tok/s | 44 / 42 MiB | 703.2 tok/s | **35.8 tok/s** | **86 / 0 MiB** | 1.13× / 3/3 |
| | 16,371 | 660.5 tok/s | 15.8 tok/s | 44 / 170 MiB | **883.2 tok/s** | **36.8 tok/s** | **214 / 0 MiB** | **2.33×** / 3/3 |
| | 30,987 | 623.0 tok/s | **9.6 tok/s** | 44 / 296 MiB | **872.3 tok/s** | **32.8 tok/s** | **340 / 0 MiB** | **3.42×** / 3/3 |
| **Inkling 2 Mini UD-Q3_K_XL** (`--max-context 32768 --attn-requant q5_k --loop-bf16 --tail-skip 4 --kv fp8`, 334/3,072 experts `1.3 GiB`, auto floor `256 MiB`) | 1,981 | 202.6 tok/s | 21.1 tok/s | 96 / 0 MiB | 202.6 tok/s | **21.7 tok/s** | 96 / 0 MiB | 1.03× / — |
| | 4,086 | 267.5 tok/s | 19.5 tok/s | 96 / 64 MiB | 267.8 tok/s | **20.1 tok/s** | **160 / 0 MiB** | 1.03× / 3/3 |
| | 16,373–16,374 | 298.4 tok/s | 9.4 tok/s | 96 / 256 MiB | **312.8 tok/s** | **18.1 tok/s** | **352 / 0 MiB** | **1.93×** / 3/3 |
| | 30,989–30,990 | 274.1 tok/s | **5.6 tok/s** | 96 / 448 MiB | **297.8 tok/s** | **16.3 tok/s** | **544 / 0 MiB** | **2.91×** / 3/3 |
| **Gemma 4 26B-A4B QAT-UD-Q4_K_XL** (`--max-context 32768 --draft-model` MTP-Q8_0, default `fp16` KV, 162/3,840 experts `0.5 GiB`, auto floor `129 MiB`) | 1,921 | 416.8 tok/s | 35.1 tok/s *(39.5 cold / 30.8)* | 80 / 0 MiB | 416.6 tok/s | 29.1 tok/s | 80 / 0 MiB | 0.83× / — |
| | 4,084 | 611.5 tok/s | 25.0 tok/s *(26.7 / 23.3)* | 80 / 80 MiB | 600.5 tok/s | 22.8 tok/s | **160 / 0 MiB** | 0.91× / 3/3 |
| | 16,372 | 431.9 tok/s | 8.4 tok/s | 80 / 320 MiB | **741.8 tok/s** | **21.6 tok/s** | **400 / 0 MiB** | **2.57×** / 3/3 |
| | 30,988 | 254.6 tok/s | **5.2 tok/s** | 80 / 560 MiB | **491.3 tok/s** | **9.2 tok/s** | **456 / 184 MiB** | **1.77×** / 3/3 |

**Dynamic reclaim, floor overflow, and isolated controls** (same binary `e1f1a1572e2290b0…`, `chat` task):

- **Reclaim (`2K → 31K → 2K → 2K`, Clover `--kv-policy hybrid`, `n = 1`):** `44/0 MiB` (`31.2 tok/s`) → `340/0 MiB` at `30,987` tok (`867.9` read / `29.8` write, `3/3` needles) → `340/0 MiB` on first short turn (`32.7 tok/s`) → second consecutive short turn triggers `trim_kv()` (`the attention caches gave back 0.29 GiB...; the expert cache 1091 -> 1345 experts`), returning KV to `44/0 MiB`, VRAM hits from `60.4%` to `72.6%`, and decode to **`35.0 tok/s`**.
- **Floor Overflow No-OOM (`Inkling 2 Mini`, `STRATA_KV_POLICY=hybrid STRATA_KV_VRAM_MIN_EXPERTS_MIB=1100`, `30,989` tok, `n = 1`):** `0` OOM, honored the `1,100 MiB` expert floor (`83.4%` VRAM hits), kept **`396 MiB` KV in VRAM / `148 MiB` in RAM**, `287.9` read / **`10.0` write tok/s**, `3/3` needles.
- **Clover 64K scaling probe (`--max-context 65536 --kv q8_0`, `57,987`-tok 3-needle prompt, `n = 1`):**
  - `HOST`: `567.4` read / **`5.2 tok/s` write** (`KV 44 / 594 MiB`, TTFT `102.26 s`, `3/3` needles).
  - `HYBRID`: **`783.4` read (+38.1%) / `24.6 tok/s` write (`4.73×`)** (`KV 638 / 0 MiB` — 100% VRAM, TTFT `74.09 s`, `3/3` needles).
  - `HYBRID + --prompt-batch 512`: `708.9` read / **`25.0 tok/s` write** (`KV 638 / 0 MiB`, `3/3` needles).
- **Gemma 4 32K `--kv int8` + `--kv-policy hybrid` probe (`n = 1`, `162→219` initial experts, auto floor `175 MiB`):** at `16,372` tok `405.4` read / **`20.3` write** (`KV 220 / 0 MiB`, `3/3`); at `30,988` tok `235.2` read / **`18.9` write** (`KV 340 / 0 MiB`, **100% VRAM**, **2.05×** `HYBRID fp16` and **3.63×** `HOST fp16`, `3/3` needles; slower prefill reflects prompt `fp16` twin dequantization).
- **Isolated `STRATA_FDEC_BLOCK=1` A/B on Clover (`HYBRID`, `n = 2` interleaved rounds):** `16K` `31.6` (`OFF`) vs `31.8` (`ON`); `31K` `30.8` (`OFF`) vs `31.9 tok/s` (`ON`), kept strictly opt-in (`default OFF`).
- **22-prompt quality gate (`bench/quality/run.py --model local --repeat 2` under `STRATA_KV_POLICY=hybrid`):**
  - **Clover APEX-I-NANOPLUS:** **`22 / 22`** (all prompts `2/2`).
  - **Inkling 2 Mini UD-Q3_K_XL:** **`21 / 22`** (21 prompts `2/2` including `needle_3facts` 18K context; `tool_loop` `0/2` stopping after `read_file`/`grep`, matching prior baseline behavior).

## 4gbVramStrata v0.1.66 (2026-11-23): Inkling 2 Mini, Clover, Gemma 4 + [PolyStrata](https://github.com/VecSzn/PolyStrata) `v0.2.20-poly.2` & [Basalt](https://github.com/jesdga95/basalt) `#593`

Eight-run `chat` measurements on the saved prompt (`bench/speed/prompt.txt`, `--max-context 32768`) recorded on the `4gbVramStrata v0.1.66` engine (`45a9f28d13f90494…`, `bench/speed/results/{clover,gemma4,inkling}-chat.json`):

| Model | Settings | Prompt | Reads the prompt | **Answers (median / range)** | Experts in VRAM |
| --- | --- | ---: | ---: | ---: | ---: |
| **Clover-35B-A3B-Preview APEX-I-NANOPLUS** | `--kv q8_0 --tail-skip 6 --no-graphs` | 1,904 tok | 541.8 tok/s | **39.2 tok/s** (36.4–40.4) | 897 / 10,240 |
| **Gemma 4 26B-A4B QAT-UD-Q4_K_XL** | `--draft-model` (MTP-Q8_0) | 1,921 tok | 470.6 tok/s | **31.3 tok/s** (`31.25`, 30.0–31.9) | 162 / 3,840 |
| **Inkling 2 Mini UD-Q4_K_XL** | `--attn-requant q5_0 --loop-bf16 --tail-skip 4 --kv fp8` | 1,981 tok | 214.2 tok/s | **24.1 tok/s** (`24.05`, 23.0–25.5) | 279 / 3,072 |

The shipped portable Linux x86-64 engine was rebuilt cleanly on commit `009b2bf1f` (`engine-fourgbvram/strata-fourgbvram` SHA-256 `780e2f7b4a07e9dd…`, `BUILD.json` `src` `ab30946605188513`, CUDA 13.3 `sm_75;80;86;89;120`), adopting [PolyStrata](https://github.com/VecSzn/PolyStrata) `v0.2.20-poly.2` + main PRs 264/278/266/`#181` (Prompt FlashAttention without `llama.cpp` including `fattn_mma_d256.cuh`, Inkling 2 `reasoning_budget_tokens` close, layer-split `eval_picks`/`picked`, staged-codebook `IQ1_S`/`IQ2_*` slot lanes + `sm_86` enablement for `IQ3` and staged slot lanes, `ink_mma75_kernel` for Turing, `--inkling-small-card on|off`, and Linux x86-64 prebuilt tarball support), [Basalt](https://github.com/jesdga95/basalt) `#593` (mapped `ExpertBell` multi-row doorbell `kBellRows=8`/`kBellJobs=64`, system-scope PTX atomics, `float4` + `__ldcv`, batched `cudaEventQuery`, abort safety), and null-slot `native_mmvq_ids` early exit (`slots.cuh`, `native_mmvq.cu`, `iq_kernels.cu`). That build's kernels passed all five CUDA unit tests on `RTX 3050 Laptop (sm_86)` (`fourgbvram_iq3_lanes_test`, `fourgbvram_iq_slot_lanes_test`, `fourgbvram_bell_test`, `fourgbvram_fattn_test`, `fourgbvram_ink_flash_test`, `0` differences across all bit-parity cases), plus hardware smoke passes on Inkling 2 Mini and Clover (`8cb86071445a885e…` on `af00ac464`); the 8-run speed table above and quality JSONs were recorded on `45a9f28d13f90494…` before these final rebuilds and are kept transparently beside earlier baselines. Windows has not been re-measured since `v0.1.45-poly.10`.

## [PolyStrata](https://github.com/VecSzn/PolyStrata) v0.2.19-poly.1 (2026-11-23): Inkling 2 Mini, Clover and Gemma 4

Engine updated from `v0.1.45-poly.10` to `v0.2.19-poly.1` (commit `c16b5bd07`, locally compiled for `sm_86`, CUDA 13.3, `engine-fourgbvram/strata-fourgbvram` SHA-256 `274a7e4d3fb0ed2e…`, Ubuntu 26.04, `performance` governor, quiet card at 42 MiB before each run). Added Inkling 2 Mini support including Unsloth's top-level `architecture = 'inkling2'` layout alongside `inkling2_loop` (`src/fourgbvram/inkling2.cpp`, `src/fourgbvram/engine.cpp`).

**The saved-prompt chat task** (`bench/speed/prompt.txt`, 8 runs each, 128 new tokens, 32K context):

| Model | Prompt tokens | Written tokens/s, median (range) | Prompt read | Draft guesses kept | Experts in VRAM at load |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Clover APEX-I-NANOPLUS** | 1,904 | **40.6 (36.9–41.7)** | **547 tok/s** | 23–57 of 38–79 | 896 of 10,240 (0.9 GiB) |
| **Gemma 4 26B-A4B QAT-UD-Q4_K_XL** | 1,921 | **34.0 (31.2–35.6)** | **475 tok/s** | 92–96 of 99–117 | 170 of 3,840 (0.5 GiB) |
| **Inkling 2 Mini UD-Q4_K_XL** | 1,981 | **25.1 (24.6–25.3)** | **208 tok/s** | — (no draft head) | 280–281 of 3,072 (1.2 GiB) |

Settings:
- **Clover**: `--max-context 32768 --conversation-cache-mib auto --tail-skip 6 --no-graphs --kv q8_0` (`bench/speed/results/clover-chat-v0219.json`)
- **Gemma 4**: `--max-context 32768 --draft-model mtp-gemma-4-26B-A4B-it-Q8_0.gguf` (`bench/speed/results/gemma4-chat-v0219.json`)
- **Inkling 2 Mini**: `--max-context 32768 --attn-requant q5_0 --loop-bf16 --tail-skip 4 --expert-swaps 0 --kv fp8` (`bench/speed/results/inkling-chat.json`; 2,826 experts outside VRAM in 13.9 GiB of pinned memory, 48 looped passes across 24 physical blocks)

All three models were verified end-to-end through `serve/server.py` on the same engine build (`bench/quality/results/`): Clover **22/22**, Gemma 4 **21/22**, Inkling 2 Mini **21/22**. Note that in this session Clover (40.6 vs 43.2–44.3) and Gemma 4 (34.0 vs 39.0) measured slightly slower than the `poly.10` session below (Gemma 4 cached 170 experts instead of 178 at load); both sets of runs remain side by side without rewriting older rows.

## poly.7 → poly.10 (2026-11-20): the engine updated, the numbers did not move

The fork took the donor's v0.1.45-poly.10 (commit `913f97883`; the donor carries the shared expert scratch, the
Gemma 4 tool-call fix, `--kv` in setup, the RAM budget with SSD spill and `--batch-mtp`). The engine was rebuilt here
for `sm_86` from the merged tree: `engine-fourgbvram/strata-fourgbvram`, SHA-256 `cf0e29415ce7b486…`. The old binary
(`285f20e579b6bc19…`, poly.7) was kept and measured beside it in the same session.

**The saved-prompt chat task, the two binaries one after the other** (`bench/speed/prompt.txt`, 1,904 tokens, 128 new,
32K context, `--tail-skip 6 --no-graphs --kv q8_0`, 11 and 8 runs of one run each, the profile file shared):

| Engine | Written tokens/s, median (range) | Prompt read |
| --- | ---: | ---: |
| poly.7, `285f20e5…` | 44.5 (41.6-46.2), n=11 | 543 tokens/s |
| poly.10, `cf0e2941…` | 43.2 (38.9-45.3), n=8 | 546 tokens/s |

**The full suite, `./bench.sh --long --runs 3`, one binary and then the other:**

| Test | poly.7 | poly.10 |
| --- | ---: | ---: |
| chat decode, 9 short answers | 43.5 tok/s | 46.0 tok/s |
| 4K prompt | 718.8 tok/s | 731.2 tok/s |
| 16K prompt | 699.2 tok/s | 709.8 tok/s |
| **32K prompt, 31,294 tokens** | **668.0 tok/s** | **668.5 tok/s** |
| 32K first token | 46.88 s | 46.84 s |
| agent cache hit | 68.61% | 68.71% |
| agent turn decode | 34.3 tok/s | 34.7 tok/s |
| experts in VRAM at load (32K) | 804 | 791 to 895 |

Every row is inside the other's range or a fraction of a percent apart, except the 4K and 16K reads, which are 1.0
and 1.5% faster: **poly.10 is not slower here and is not measurably faster.** (The suites ran one after the other, so
that 1 to 1.5% may be the card being warm; the two chat runs above, alternated, put the two engines the other way
round.) The donor's own gain from the shared scratch (+93 to 190 MiB of experts) is a 32 GB-card figure; on this card
the cache is sized by what VRAM is free after the reserve, and the reserve already leaves the scratch room, so the
bytes land in the reserve rather than in more experts.

The reports are `bench/results/2026-11-20-community-rtx-3050-laptop-gpu-clover-35b-a3b-preview-apex-i-nanoplus-poly7/`
(the engine named `strata-fourgbvram.poly7.bin`) and `…-apex-i-nanoplus-q/`.

**Two things moved and must not be read as engine speed.**

- **The old 36.1 tokens/s is not reproduced.** The same poly.7 binary wrote 44.5 today, so the machine is faster than
  it was on 2026-11-12 (the `performance` governor and power profile are now set permanently, which the 2026-11-12
  section added part-way through, and the expert profile has been written by forty more requests). The 2026-11-12 row
  stays where it is, marked here; the comparison above is the one to quote, because both binaries ran in one session.
- **The default CPU thread count changed** with poly.10: 70% of the usable CPUs (8 here) instead of all 12. Matched,
  thread for thread, it is still parity: poly.7 at `--threads 8` 44.9 tok/s (n=4) against poly.10 at `--threads 8`
  44.5 (n=4), and poly.10 at `--threads 12` 43.1 (n=7).

**Quality.** The 22-prompt gate on poly.10, two attempts each: **22 of 22**, every domain including code that runs,
the three-call tool loop and the three facts across about 18K tokens (`bench/quality/results/local.json`).

**Not measured here.** The 8-bit attention caches at depth, the SSD expert spill (this model's experts fit in RAM)
and `--batch-mtp` (the parallel-request path) are donor changes that need their own runs on this card.

## Clover-35B-A3B-Preview APEX-I-NANOPLUS

`Clover-35B-A3B-Preview.APEX-I-NanoPlus-V2.1.gguf`, 11.69 GB, 32K context, 2026-10-31. The run config is
`strata-clover-apex-i-nanoplus.json`: the engine's defaults plus `--expert-profile` and
`--conversation-cache-mib auto`. The whole log:

```text
[strata] 2026-10-31 01:50:09 engine started: ...\strata-fourgbvram.exe --serve --model ...\Clover-35B-A3B-Preview.APEX-I-NanoPlus-V2.1.gguf --max-context 32768 --expert-profile ...\expert-profile.txt --conversation-cache-mib auto
strata-fourgbvram: STRATA_FATTN: prompt attention through llama.cpp's flash-attention kernel (STRATA_FATTN=0 turns it off)
strata-fourgbvram: STRATA_FDEC: decode attention through the tensor-core decode kernel from 4,096 tokens of context (STRATA_FDEC=0 turns it off)
strata-fourgbvram: loaded in 1.8 s; 244 of 10240 routed experts in VRAM (0.2 GiB), 12 CPU threads
strata-fourgbvram: conversation cache sized from the free RAM: 8192 MiB for up to 4 parked conversations (--conversation-cache-mib N sets it, 0 turns it off)
strata serve: prompt 13 tokens = 0 reused + 13 read in 938 ms (13.9 tok/s), 43 generated in 1453 ms (29.6 tok/s), drafts accepted 0 of 2
strata-fourgbvram: the expert cache 244 -> 337 experts (0.34 GiB) for the VRAM free now, 127 MiB left
strata serve: prompt 495 tokens = 12 reused + 483 read in 2151 ms (224.6 tok/s), 9148 generated in 349079 ms (26.2 tok/s), drafts accepted 1009 of 1492
```

What it says:

| | |
| --- | ---: |
| Load, 32K context | 1.8 s |
| Experts in VRAM at the start | 244 of 10,240 (0.2 GiB) |
| Experts in VRAM after the first request | 337 of 10,240 (0.34 GiB), 127 MiB of VRAM left |
| Writes a short answer (43 tokens) | 29.6 tokens/s |
| Writes a long answer (9,148 tokens) | 26.2 tokens/s |
| Reads a 483-token prompt | 224.6 tokens/s |
| Draft guesses kept | 1,009 of 1,492 (68%) |

The first request's 13-token read took 938 ms, which is the engine warming up rather than a read speed: at 13 tokens
there is nothing to measure.

## Gemma 4 26B-A4B QAT-UD-Q4_K_XL (2026-11-20): the third model, and the one setup said was too big

`gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`, 14.25 GB, with its own draft model `mtp-gemma-4-26B-A4B-it-Q8_0.gguf`
(461 MB). The run config is the one setup wrote: `--max-context 32768 --expert-profile … --draft-model …`, and
nothing else. Engine `cf0e29415ce7b486…` (poly.10, `sm_86`), rebuilt for this session.

`setup.sh --check` says **"does not fit: it takes about 4.1 GB of VRAM before any expert, and this card has 4 GB"**.
That is wrong for this file, and the reason is worth knowing before any other 26B model is judged:

| What | Bytes | Why |
| --- | ---: | --- |
| dense weights, head included | 1.29 GiB | 658 tensors from the header; the head is `token_embd` (Q4_0, 396 MiB), there is no `output.weight` |
| attention caches at 32K, fp16 | **0.84 GiB** | 25 of its 30 layers are sliding-window with a 1,024-row ring and 8 KV heads; only 5 are global (512 wide, 2 KV heads) |
| draft model | 0.44 GiB | Q8_0, 461 MB |
| **sum** | **≈2.6 GiB** | against 3.68 GiB usable — so **~1.0 GiB is left for experts**, and 178 of 3,840 fit (0.6 GiB) |

A dense 30-layer estimate would put the caches at 5.5 GiB and the model out of reach. The sliding window is the whole
difference, and `vram_beside_gb` (measured on an RTX 5090 at 32K, with the draft included and nothing subtracted) does
not see it.

**The saved-prompt chat task** (`bench/speed/prompt.txt`, 1,921 tokens, 128 new, eight runs, 32K context):

| Setting | Written tokens/s, median (range) | Prompt read | What it shows |
| --- | ---: | ---: | --- |
| setup's config | **39.0 (38.4-39.8)** | 524 tok/s | the honest headline |
| `--kv int8` | 39.5 (37.6-43.5) | 536 tok/s | +0.5 tok/s at a short prompt; wins 3 of 3 interleaved rounds |
| `--kv int8k` | 38.8 (36.9-39.9) | 524 tok/s | no gain over fp16 |
| `--no-draft` | **32.2 (30.9-33.8)** | 525 tok/s | the draft block is worth **+21%** |
| `--threads 12` | 34.3 | 506 tok/s | 8 threads (setup's 70%) is better here |
| `--expert-swaps 0` | 34.8 | 502 tok/s | swapping pays |

The draft block keeps **92 of ~108** guesses — the opposite of Flint, whose draft keeps almost none on this same
prompt. That is most of why a 26B model with a tenth of Clover's cached experts answers only 11% slower than Clover
(39.0 against 44.3 tokens/s) while reading 4% slower (524 against 546).

**Depth is where it gives up.** `./bench.sh --long --runs 3`, three fresh prompts at each depth:

| Test | Gemma 4 QAT | Clover APEX, same session |
| --- | ---: | ---: |
| 4K prompt | 692.2 tok/s | 731.2 tok/s |
| 16K prompt | **501.4 tok/s** | 709.8 tok/s |
| **32K prompt, 32,006 tokens** | **286.4 tok/s** | **668.5 tok/s** |
| 32K first token | 111.8 s | 46.8 s |
| chat decode (9 short answers) | 35.2 tok/s | 46.0 tok/s |
| agent turn decode | 16.2 tok/s | 34.7 tok/s |

The engine's own log says why: as the context grows the caches take VRAM back from the experts, and Gemma's cache
falls from **178 to 100 experts** (0.6 → 0.31 GiB) while Clover's *grows* to 1,019. Gemma routes 8 of 128 experts a
layer, so 240 expert slots a token against a cache of 100 — most of every token's experts come from RAM. Clover routes
8 of 256 and caches 1,019, so the same read finds most of them already there. **A 26B model with a tenth of the
cache does not survive a long prompt on this card**, and that, not raw speed, is the finding.

Neither of the two obvious remedies helps at depth, and both were measured:

| Remedy | 4K | 16K | 32K | Verdict |
| --- | ---: | ---: | ---: | --- |
| `--kv int8` | **724.9** (better) | 425.4 (worse) | 243.6 (worse) | more experts (200 against 100) but the 8-bit read costs more than they win |
| `--no-graphs` | 705.0 | 504.1 | 287.3 | level at 32K, 40.9 tok/s chat decode against 35.2 — the better daily setting |

The reports are `bench/results/2026-11-20-community-rtx-3050-laptop-gpu-gemma-4-26b-a4b-qat-ud-q4-k-xl/` (setup's
config), `…-2/` (`--kv int8`) and `…-3/` (`--no-graphs`).

**An engine defect this model found.** A 13,335-token prompt with 700 new tokens ended the request with
`cudaGraphInstantiate: out of memory`: the CUDA graph for that row count did not fit the 128 MiB the reserve leaves
after the first request. Both binaries did it, the poly.7 one included, so it was an engine defect and not the merge's.
`Engine::record()` now returns null instead of throwing and the kernels launch one by one; the case generates all 700
tokens at 14.6 tok/s with one line on stderr. See the commit `7aa47611`.

**Pictures were not tried.** The image encoder is 1.19 GB and needs 2.4 GB of VRAM warm, which this configuration does
not have; `--vision cpu` is the option and it is unmeasured here.

## Flint 40B-A2.5B UD-Q3_K_XL

`flint-UD-Q3_K_XL.gguf`, 17.22 GB, 32K context. The log of the first start, 2026-10-31:

```text
[strata] 2026-10-31 03:00:41 engine started: ...\strata-fourgbvram.exe --serve --model ...\flint-UD-Q3_K_XL.gguf --max-context 32768 --expert-profile ...\expert-profile.txt --conversation-cache-mib auto
strata-fourgbvram: loaded in 1.2 s; 0 of 12032 routed experts in VRAM (0.0 GiB), 12 CPU threads
strata-fourgbvram: conversation cache sized from the free RAM: 7168 MiB for up to 4 parked conversations (--conversation-cache-mib N sets it, 0 turns it off)
```

That run got no expert into VRAM, and no request was sent in it. The same file started with the card to itself
reports **342 of 12,032 experts (0.4 GiB)**, so the difference was what else held the card: Clover's server had been
serving since 01:50 and kept its own share. One model at a time on 4 GB.

With the card free, a 2,000-token prompt is read at 379 tokens/s and 128 tokens are written at 24.5 tokens/s
(median of three runs, engine defaults). `--prompt-batch 512` writes 31.5 tokens/s and `--prompt-batch 2048` reads
453 tokens/s; [the table above](#settings-measured-one-at-a-time) has both.

The first request of a fresh process is slower than the rest: on Flint it read the same prompt at 131 tokens/s where
the next runs read it at 379. The engine records a layer's kernels once (CUDA graphs), and the expert cache has no
history yet.

## Not measured

- Every other model on 4 GB of VRAM. The tables in the README for them come from an 8 GB laptop and a 32 GB
  workstation.
- Memory use of the rest of the PC, so the numbers hold only on a laptop with nothing else on the GPU.

## Settings, measured one at a time

One engine process per run, the model's own tokenizer, a 2,000-token prompt, 128 new tokens, 32K context, greedy
sampling, nothing else on the GPU. The median of three runs, except where a row says otherwise. "Experts at load" is
what the engine reports before the first request.

Clover-35B-A3B-Preview APEX-I-NANOPLUS:

| Setting | Reads a 2,000-token prompt | Writes 128 tokens | Experts at load |
| --- | ---: | ---: | ---: |
| the engine's defaults | 505 tokens/s | 31.3 tokens/s | 247 |
| `--tail-skip 6` | 506 tokens/s | 36.3 tokens/s | 247 |
| `--prompt-batch 2048` | 566 tokens/s | 30.8 tokens/s | 0 |
| `--prompt-batch 512` | 409 tokens/s | 29.9 tokens/s | 454 |
| `--threads 6` | 507 tokens/s | 32.2 tokens/s | 247 |
| `--window 4` | 511 tokens/s | 31.5 tokens/s | 495 |
| `--kv-whole` (one run) | 509 tokens/s | 30.8 tokens/s | 0 |
| `--kv q8_0` (one run) | 513 tokens/s | 31.6 tokens/s | 243 |

Flint 40B-A2.5B UD-Q3_K_XL:

| Setting | Reads a 2,000-token prompt | Writes 128 tokens | Experts at load |
| --- | ---: | ---: | ---: |
| the engine's defaults | 379 tokens/s | 24.5 tokens/s | 342 |
| `--prompt-batch 512` | 335 tokens/s | 31.5 tokens/s | 490 |
| `--prompt-batch 2048` (one run) | 453 tokens/s | 28.4 tokens/s | 51 |
| `--threads 6` (one run) | 374 tokens/s | 23.9 tokens/s | 342 |
| `--stage-mib 1024` (one run) | 380 tokens/s | 24.6 tokens/s | 342 |

What the numbers say:

- **`--tail-skip 6` is the one clear gain on Clover: +16% written tokens.** The engine leaves out an expert outside
  VRAM that every token of a window ranks at place 7 or later; the answers move a little, and how much was not
  measured here. Setup gives Qwen3.6 6 and leaves the other families at 0.
- **`--kv-whole` is wrong on a 4 GB card:** the whole 32K of attention caches leaves no room for a single expert.
  The engine's default, growing the caches with the conversation, is what makes 32K work here at all.
- **`--kv q8_0` used to change nothing measurable on Clover**, and that was measured at load, where the attention
  caches are still tiny (243 against 247 experts). At depth it is the largest single win in this document: see
  [the section above](#the-attention-caches-8-bit-at-depth-half-the-vram-half-the-wait). The engine takes q8_0 for
  `clover_moe`, `qwen35moe` and `kolibri1`; Flint rejects it.
- **`--prompt-batch` cuts both ways, and the 8-bit caches killed the smaller batch's case.** With fp16 caches, 512
  gave Clover +7% written tokens for −13% prompt reading at 8K (and +38% expert slots); with `--kv q8_0` the same
  comparison at 8K is 55.1 against 56.3 written — no gain, inside the noise — and at 24K only +4% (40.9 against
  39.2), both for −10 to −12% prompt reading. Once the caches are 8-bit the expert cache is no longer the shortage, so
  Clover keeps 1,024. Flint is the other way round: 512 writes 28% faster and 2,048 reads 19% faster, so setup writes
  512 there.
- **`--tail-skip 6` still pays on the bigger cache:** at 24K with `--kv q8_0`, 37.4 against 35.3 written tokens/s
  (3 of 3 rounds), prefill unchanged. Setup now writes it for Clover too; before this it did not, so a Clover install
  from setup was slower than every number in this document.
- **Six CPU threads are not faster than twelve** on either model, so the old configs' `--threads 6` only cost speed.

## The engine this release ships

The zip's engine is built with CUDA 13.0 for sm_75, 80, 86, 89 and 120 (RTX 20 to RTX 50) with `STRATA_PORTABLE`, from
v0.1.45-poly.10 (the donor's shared expert scratch, the Gemma 4 tool-call fix, `--kv` in setup, the RAM budget with SSD
spill, `--batch-mtp`; the measurements below were taken on the poly.7 engine before the merge, and the two binaries
measure the same on this card — [see above](#poly7--poly10-2026-11-20-the-engine-updated-the-numbers-did-not-move)).
The same harness, the same prompt, the same settings — only these four were re-measured, the median of three
runs, except Flint's defaults: six runs, because its first two in a fresh process read at 112 and 258 tokens/s while
the card's clocks settled.

| Model and setting | Reads a 2,000-token prompt | Writes 128 tokens | Experts at load |
| --- | ---: | ---: | ---: |
| Clover, engine defaults | 522 tokens/s | 33.4 tokens/s | 421 (0.4 GiB) |
| Clover, `--tail-skip 6` | 519 tokens/s | 38.3 tokens/s | 421 (0.4 GiB) |
| Flint, engine defaults | 420 tokens/s | 38.5 tokens/s | 561 (0.7 GiB) |
| Flint, `--prompt-batch 512` | 372 tokens/s | 39.9 tokens/s | 710 (0.9 GiB) |

**The absolute figures in this table are not reproduced either** (same cause as the section at the top: the prompt was
not saved). What the section claims is the *comparison* — poly.6 against poly.7 — and that held: the same relative
gains were seen again in later sessions.

Against poly.6 (505 / 31.3, 506 / 36.3, 379 / 24.5, 335 / 31.5): the answers are 6% faster on Clover (5% with
`--tail-skip 6`) and 27 to 57% faster on Flint, and the expert cache at load more than doubled on both (Clover 247 →
421, Flint 342 → 561), because the engine now gives each layer's experts the slot size they need instead of one size
for all.

The same source built with CUDA 12.8 on the development PC measured 30.5, 36.4, 33.8 and 36.7 written tokens/s with
the same settings, so the CUDA 13 build is faster on all four. How much of that is codegen and how much the card
being warm was not separated. The tables above are poly.6 numbers; every setting there other than these four was not
measured again.

## How many experts swap per answer

`--expert-swaps` is a concurrency cap: while an answer is written, up to N experts are on their way into VRAM in place
of cached ones the answer uses less. The default is 64 and the engine refuses more. Two requests in one process — the
answer, then the same prompt again so the cache has settled — on 2026-11-02:

Clover APEX-I-NANOPLUS with `--tail-skip 6`, median of three runs:

| `--expert-swaps` | First answer | Second answer |
| ---: | ---: | ---: |
| 0 (cache frozen at load) | 28.4 | 31.5 |
| 32 | 37.5 | 40.3 |
| 64 (default) | **41.8** | **45.3** |

Flint UD-Q3_K_XL with `--prompt-batch 512`, the release engine, 32 and 64 interleaved in one session (four pairs):
**32 gives 38.0 written tokens/s on the settled answer against 30.6 for 64**, and 32 was ahead in all four pairs
(by 4.7 to 8.0).

What it says:

- **Swapping is what makes the cache useful.** Freezing it at load (`--expert-swaps 0`) costs 22 to 30%: on a 4 GB
  card 421 or 710 slots are 4 to 6% of the experts, and the answer keeps needing others.
- **The two families want different counts.** Clover does best at the engine's maximum (64); Flint does best at 32.
  Setup writes the measured value per family: a Flint config now carries `--expert-swaps 32`, Clover's nothing (the
  default).
- **The build matters as much as the setting.** The same A/B on the development build (CUDA 12.8, one architecture)
  put 64 ahead on Flint, 37.5 against 36.1. The release binary is the one users get, so its result is the one setup
  follows — a settings comparison measured on a dev build is not quoted as a property of the release.
- **An `--expert-swaps-after` prototype** (64 for the first answer, cooled to 32 after) measured 32.4 on the settled
  answer in the development build — below both fixed counts — and was dropped rather than shipped.
- **The lesson for the next measurement:** compare settings interleaved, in one session, on the binary that ships,
  with the expert profile fixed; a batch of one setting and then a batch of another is not an A/B.

## CUDA graphs cost more than they save here

`--no-graphs` launches a token's kernels one by one instead of replaying a CUDA graph recorded per layer. On this card
the replay is the more expensive of the two. Measured 2026-11-03, both models with their shipped settings (Clover
`--tail-skip 6`, Flint `--prompt-batch 512 --expert-swaps 32`), eight runs each in one session, written tokens/s:

| Model | With graphs, first / settled | `--no-graphs`, first / settled | Expert slots |
| --- | ---: | ---: | ---: |
| Clover | 38.4 / 38.8 | 38.5 / **47.5** (32.7-55.3) | 420 |
| Flint | 27.8 / 29.6 | 27.8 / **40.7** (38.3-45.1) | 518 |

**These settled figures are not reproduced (2026-11-03, evening).** The comparison itself — graphs against
`--no-graphs` — held in every later session (the first answer unchanged, later answers 10 to 25% faster without
graphs), but the absolute numbers came from a prompt that was not saved; on the saved prompt the same settings write
38.1 and 21.9 tokens/s. The *relative* result is what this section claims.

A three-request check on Flint, two runs each: with graphs 29.8 / 39.1 / 33.9 and 28.9 / 38.6 / 33.7; without,
29.9 / 44.4 / 44.3 and 27.7 / 39.3 / 42.7. The first answer is unchanged, every later one gains 10 to 25%.

Prefill does not move (Clover 519 against 514 on a 2,000-token prompt). The answers differ in their last bits, as any
change in cache timing does; the eight-prompt check below gives the same correct answers both ways.

Setup writes `--no-graphs` for the Clover and Flint families from these measurements; every other family keeps the
default. Why it wins is one hypothesis and not yet verified: a per-layer graph replay costs more than the handful of
launches it replaces when each layer's kernels are this small. A kernel-level profile is the next step.

## The attention caches 8-bit, at depth: half the VRAM, half the wait

Clover's attention cache is 40 KiB a token in fp16, so at 32K it is 1.25 GiB of a 4 GB card and the expert cache is
left with ~0.5 GiB. `--kv q8_0` stores K and V in ggml's Q8_0 blocks (34 bytes a 32 values, 0.53 of fp16). Measured
on Clover APEX-I-NANOPLUS, `--tail-skip 6 --no-graphs`, 32K context, a fresh engine per run, 128 tokens written, one
prompt per depth, median of 3 rounds alternating the two formats (2026-11-03):

| Prompt | fp16 reads | q8_0 reads | fp16 writes | q8_0 writes |
| --- | ---: | ---: | ---: | ---: |
| 2,000 tokens | 524 tokens/s | 526 tokens/s | 45.6 tokens/s | 47.1 tokens/s |
| 4,000 tokens | 679 | 677 | 61.5 | 61.3 |
| 8,000 tokens | 650 | **693** | 53.1 | **56.2** |
| 24,000 tokens | 245 | **676** | 30.9 | **39.0** |
| 32,000 tokens (one run each) | 180 | **663** | 25.7 | **33.9** |

The shape is the point: **up to ~4K the two are the same, and from 16K the fp16 cache is what starves the expert
cache.** At 24K the fp16 run reads at 245 tokens/s — a 24K prompt in 98 s — because almost no expert is cached and
every layer re-reads its experts from RAM; the q8_0 run reads the same prompt in 35 s. On the shipped engine
(`engine-fourgbvram\strata-fourgbvram.exe`, the zip's binary) the same 24K prompt: 245.6 against 679.4 tokens/s read,
30.9 against 39.1 written.

Quality: the sixteen-prompt suite passes 16 of 16 every attempt in both formats
([QUALITY-4GB.md](QUALITY-4GB.md)), and a needle placed at 15% of a 20,033-token prompt ("the calibration code for bay
seven is ZUBROVKA-7741") came back exactly right twice in both formats — the fp16 run took 79.0 s to its first answer,
the q8_0 run 38.5 s.

**Setup writes `--kv q8_0` for Clover on a card of 6 GB or less**, the card class it was measured on. A larger card
keeps fp16: the win there is untested, and the answers of a quantized cache are not byte-identical. `--kv fp16` in the
config turns it off.

## What a token costs, after the CUDA graphs came off

Clover with `--tail-skip 6 --no-graphs`, the engine's own counters, 96-token answers, 2026-11-03:

| Run | Tokens/s | Experts from VRAM | CPU experts | Router wait | Drafts kept |
| --- | ---: | ---: | ---: | ---: | ---: |
| the shipped settings | **45 to 48** | 21.6% | 0.7-0.8 ms | 0.9-1.0 ms | 75-76 of 77-89 (97%) |
| `--no-gpu-experts` | 32 to 36 | 0 | 21-22 ms | 3.1 ms | 97% |
| `--window 1` | 32 to 40 | 44-78% | 0.3-0.6 ms | 1.2-1.3 ms | none |

- **The expert cache is not the bottleneck any more.** With it holding a fifth of the experts, the CPU's share of a
  token is under a millisecond.
- **The split is still worth it:** all experts on the CPU triples that to 21 ms and costs a third of the speed.
- **The draft window is what pays.** `--window 1` lifts the VRAM hit rate to 44-78% and is still slower, because every
  pass then serves one token instead of eight; 97% of the guesses are kept.
- **`--tail-skip` 7 and 8 are slower than 6** (41 and 35-40 tokens/s against 47): the elbow is at 6.
- **What is left — about 20 ms a token — is GPU work per layer:** attention, the output head, the cached experts'
  MMVQ, and the waits around them. A kernel-level profile is the next step; no flag has moved it so far.
- **The card is not downclocking.** A 512-token answer ran at **50.6 tokens/s** with the GPU steady at 1,749-1,762 MHz,
  about 55% busy on average (30-93% between samples) and 35 W: half the time the card waits, so the headroom is in
  overlap and batch size, not in clocks. Longer answers also score higher than the 128-token table (50.6 against
  45-48): the same warm-up spread over more tokens.

## Parallel requests on a 4 GB card: a small gain in total, a loss per answer

A second sequence's attention cache is 0.59 GiB at 32K (0.27 at 8K), and `setup.parallel_recommend` says **0 slots** on
a 4 GB card at any context. Measured anyway, Clover at 8K with `"parallel": 2`, two 128-token answers (2026-11-03):

| | Wall time for 256 tokens | Total | Each answer |
| --- | ---: | ---: | ---: |
| one after the other | 11.6 s | 22.1 tokens/s | 6.4 s and 5.2 s |
| at the same time | 9.0 s | **28.4 tokens/s** | 9.0 s each |

So two at once is +28% in total and about 40% slower per answer, and it costs the 32K context to afford the second
slot. For one person at the keyboard that is a loss; for two people sharing a server it is a small gain. Left off: the
4 GB card is expert-starved, and setup's own rule already says so.

## Does `--tail-skip` cost quality?

`--tail-skip 6` leaves out an expert outside VRAM that every token of a window ranks at place 7 or later, so the
answers can move. Measured on 2026-11-02, Clover APEX-I-NANOPLUS, the server's OpenAI endpoint, greedy
(`temperature 0`), the same eight prompts with `--tail-skip 6` and with it off:

| Prompt | `--tail-skip 6` | Without |
| --- | --- | --- |
| 137 × 29 | 3973 | 3973 |
| five primes between 100 and 200 | 101, 103, 107, 109, 113 | the same |
| `is_palindrome(s)` in Python | correct, in a code fence | correct, no fence |
| Kyiv as JSON | `{"city":"Kyiv","country":"Ukraine"}` | the same |
| three reasons a laptop is slow, in Russian | three correct reasons | the same three, other wording |
| capital of Australia | Canberra | Canberra |
| one-sentence summary of MoE | correct sentence | correct sentence, other wording |
| first 8 Fibonacci numbers | `1,1,2,3,5,8,13,21` | `1, 1, 2, 3, 5, 8, 13, 21` |

**Every answer is correct in both runs.** Four of the eight are byte-identical; the other four differ in formatting or
wording, not in content. The reasoning block differs every time, which is expected: the expert cache changes where
each expert is computed, and the last bits of the sums move with it.

What this does **not** say: eight short prompts are not a quality gate. It says the flag does not obviously lobotomise
the model on these tasks. A wider set — long context, tool calls, code that has to run — is still to come.

## Settings that did not help

Clover APEX-I-NANOPLUS, `--tail-skip 6` unless the row says otherwise, three interleaved rounds, 2026-11-02. "First /
second" are written tokens/s of the first answer and of the same prompt asked again:

| Setting | What it did |
| --- | --- |
| `--ram-experts-mib 6144` | 21.4 / 18.7 against 38.4 / 40.9: 25 to 50% slower |
| `--ram-experts-mib 8192` | 27.9 / 28.2: slower too |
| `--stage-ahead 2048` | prefill 265 against 514: halved |
| `--cpu-share 0` | prefill 517 against 514: nothing |
| `--stage-mib 2048` | 34.2 / 32.7: slower |
| `--stage-read-mib 0` | prefill 343 against 514: the read-time staging the default does is worth 50% |
| `--stage-read-mib 4096` | prefill 515: nothing more (it is capped at a layer's experts) |
| `--prompt-batch 2048` | prefill 520 against 515, and the cache held 17 experts instead of 421: 30.5 written |
| `--prompt-batch 4096` | 0 experts at load |
| `--lookup 0` | 30.5 / 31.4: the repeat-based guesses pay for themselves |
| `--no-draft` | 36.5 / 37.3, the same as the default |
| `--window 4` against 8 | no difference: five interleaved pairs, 46.3 against 45.6, `--window 4` ahead in 2 of 5 |

## The machine varies more than the settings

The same configuration (`--tail-skip 6`, nothing else) measured **35 to 38** written tokens/s early in one session and
**45 to 48** an hour later — same binary, same prompt, same expert profile, the same 421 experts at load. That is a
±25% swing, wider than every effect in the table above.

What it changes:

- **Only interleaved pairs inside one session are comparable.** Absolute numbers from two sessions are not, and a
  batch of one setting followed by a batch of another is not an A/B (that mistake cost a reverted feature; see the
  section on `--expert-swaps`).
- **The 45 tokens/s line has been crossed here**: 45.3 to 48.0 in the last batch of pairs, with the shipped settings.
  Whether a given run lands at 35 or 48 is not decided by any flag measured so far.
- **Unseparated:** the card's clocks and temperature, the laptop's power budget, and Windows moving the process to the
  efficiency cores. The engine calls `no_power_throttling()` at start and the server starts it through
  `serve/winjob.py`; this harness starts the engine directly. Which of the three moves the number is the next thing to
  measure.

## Context and speed

One process, Clover with `--tail-skip 6`, one conversation grown in five requests: the same text cut at 2K, 4K, 8K,
16K and 32K tokens, 128 tokens answered at each depth (2026-11-03):

| Prompt | Reused | Read | Prefill | Decode | Expert cache |
| ---: | ---: | ---: | ---: | ---: | --- |
| 2,000 | 0 | 2,000 | 511 | 38.7 | 420 → 314 experts |
| 4,000 | 1,999 | 2,001 | 457 | 40.3 | 310 → 186 experts |
| 8,000 | 4,127 | 3,873 | 487 | 39.1 | — |
| 16,000 | 8,127 | 7,873 | 238 | 28.5 | — |
| 32,000 | 16,127 | 15,873 | 116 | 19.5 | — |

- **Decode holds to 8K, then falls:** 38.7 to 39.1 up to 8K, −27% at 16K, −50% at 32K.
- **Prefill of new tokens at depth falls with it:** about 490 up to 8K, 238 at 16K, 116 at 32K. A long prompt arriving
  in a long conversation is the slowest thing this engine does.
- **The expert cache shrinks as the attention caches grow:** 420 experts at a 2K prompt, 186 by 4K. That is the
  mechanism behind both curves, and it is where the work on the 8-16K zone goes.

So the two numbers in the README's table are a 2,000-token prompt at a 32K context *setting*, not a 32K-deep
conversation; the last row above is what the latter costs.

## Prefill: where the 800 tokens/s is

A 2,000-token prompt is read at 515 tokens/s, an 8,000-token one at 649: the first second of any read is the engine
warming up (the first 249-token piece runs at 441, the rest at about 650). `--prompt-batch` is the lever that moves it:

| 8,000-token prompt | Prefill | Expert slots at load |
| --- | ---: | ---: |
| `--prompt-batch 1024` (default) | 649 tokens/s | 421 |
| `--prompt-batch 2048` | **765 tokens/s** | **17** |
| `--prompt-batch 4096` | 522 tokens/s | 0 |

So 2,048-token batches buy 18% of prefill, and cost the expert cache: the batch's buffers take about 2.8 GB of VRAM,
which on a 4 GB card leaves 17 slots instead of 421, and decode collapses. `--stage-read-mib 0` (the read-time staging
off) costs 33% of prefill, so the default there is already the good one.

That is the shape of the next engine change: **lend the prompt batch its VRAM for the read and give it back to the
expert cache before the answer starts**, the way `--stage-read-mib` already lends the staging buffer. Then a long
prompt reads at 765 with 421 slots for the answer, instead of one or the other.

## Prompt size: the short prompt is the slow one

A fresh prompt, one request per process, Clover with `--tail-skip 6` (2026-11-03):

| Prompt | Time to first token | "Prefill" | After the first batch |
| ---: | ---: | ---: | ---: |
| 300 tokens | 2.97 s | 112 tokens/s | — |
| 600 | 3.34 s | 181 | — |
| 1,200 | 3.43 s | 351 | — |
| 2,400 | 4.55 s | 530 | — |
| 4,800 | 6.92 s | 694 | — |
| 8,000 | 12.46 s | 649 | ~650 tokens/s for every later piece |

Read the second and fourth columns together: the *first* batch of a prompt costs about 2.5 seconds, whatever its size,
and every later batch runs at 650 to 1,000 tokens per second. A 600-token message is therefore 2.5 seconds of expert
staging plus 0.6 seconds of tokens — 181 "tokens/s", though the tokens themselves were read at about 1,000.

The first batch of a fresh prompt routes to nearly every expert in the model (599 tokens × 8 experts × 48 layers), and
the ones that are not in the card's cache come from RAM over PCIe 3.0 x8: about 11 GB at roughly 6 GB/s. That is the
floor for a new prompt, and it is why "prefill tokens/s" is a long-prompt figure. For a short prompt the number that
matters is **time to first token**, about 2.5 to 3 seconds.

What moves it:

- `--stage-ahead` 512 or 256: about 15% (187 to 213 tokens/s cold, 223 to 240 warm).
- `--cpu-share 0.5`: about 6%.
- A *smaller* `--prompt-batch` is worse, not better: 512 gives 142 tokens/s, 256 gives 101 — every piece pays the
  staging again, so one batch is right for a short prompt.
- A smaller model file stages less; a continuation of the same conversation pays nothing (a 2,000-token follow-up:
  1,999 tokens reused, 1 read, 50 ms).

So **800 tokens/s is a long-prompt figure**: 600 tokens at 800 would be 0.75 s, while the staging alone is about 2.5 s
on this link. The target for a short prompt is time to first token near 2 seconds, reached by staging less, not by
reading faster.

## Measuring your own

The server prints the same lines for your requests, so a chat and a long prompt are enough. For a run with numbers
side by side, `python fourgbvramstrata.py benchmark --model <name> --prompt-tokens 24000`
([what it sends and prints](BACKENDS.md#benchmark)) and `./bench.sh` write a report you can share
([how](COMMUNITY_BENCHMARKS.md#run-the-benchmark)).

## 2026-12-06 — Wave 1A+1B: Basalt kq_avx2 (Q5_K/Q6_K) + SuffixDrafter on Qwen4 UD-Q5_K_XL @ 131K

Engine `4164504385fc07fa…` (`strata 0.1.68`, `q4_lite`), commit `5540d4c4c`, governor `powersave`.
Model `Qwen4-35B-A3B UD-Q5_K_XL` + `BF16` Engram, `--max-context 131072 --kv-resident 4096` (`FP16`
KV), `--expert-cache 200 --expert-cache-per-layer` (`0.44 GiB`, 5 slots/layer),
`--resident-budget-gib 15.8` (7204 of 10240 experts in RAM). No lossy quantization added.
Full artifacts and log excerpts: `bench/results/archive/2026-12-06-basalt-wave1-kq-spec/`.

**Wave 1A — parity and cold-DRAM microbench (quiet, `loadavg 3.12 3.61 5.07`).**
`kq256_parity`: 432 cases, 0 differ (54/54 each across Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q5_0, Q5_1,
Q8_0). `router_dot_parity`: 0 failures (`avx2` 0.264 ms vs `avx` 0.349 ms). Cold-DRAM, 702 MiB
distinct blobs, 5 threads, `STRATA_KQ256=0 -> 1`, median of 5 sweeps:

| threads | Q5_K gu ms/expert | GB/s | Q6_K down ms/expert | GB/s |
| ---: | --- | --- | --- | --- |
| 1 | 0.317 -> 0.251 | 22.8 -> 28.8 | 0.171 -> 0.157 | 25.1 -> 27.5 |
| 2 | 0.407 -> 0.263 | 17.7 -> 27.4 | 0.257 -> 0.147 | 16.7 -> 29.2 |
| 4 | 0.879 -> 0.352 | 8.2 -> 20.5 | 0.342 -> 0.234 | 12.6 -> 18.4 |
| 8 | 1.260 -> 0.894 | 5.7 -> 8.1 | 0.652 -> 0.497 | 6.6 -> 8.6 |

**Wave 1B — `bench/speed/prompt.txt`, `--task chat`, 3 runs, 1998 prompt tokens (suffix decode).**

| arm | KQ256 | suffix-draft | median decode | drafts | verify window |
| --- | ---: | ---: | ---: | --- | --- |
| `1a-kq256-nosfx` | 1 | 0 | 13.3 tok/s | 0/0 | 2 tok / 47.9 MiB |
| `1b-sfx3-kq256` | 1 | 3 | **13.9 tok/s (+4.51%)** | 2/3, 0/0, 2/2 | 4 tok / 56.4 MiB |

Warmup on a 1916-token context: prefill median 66.9 -> 73.6 tok/s, decode median 10.7 -> 11.4 tok/s.
Both arms keep `200 slots, 5 per layer (0.44 GiB)` and `oom_lines: []`.

**Wave 1B — `code_edit_prompt.txt`, 2123 prompt tokens, 2 runs × 2 checkpoints (2145 + 2419 prompt checkpoints, 988-990 generated).**

| arm | KQ256 | suffix-draft | decode | pure compute | drafts |
| --- | ---: | ---: | ---: | ---: | --- |
| `1a-kq256-nosfx` | 1 | 0 | 9.16 tok/s | 20.42 tok/s (48.96 ms/tok) | 0/0 |
| `1b-sfx3-nokq` | 0 | 3 | 10.74 tok/s | 23.18 tok/s (43.14 ms/tok) | 180/196 (91.8%) |
| `1b-sfx3-kq256` | 1 | 3 | 10.47 tok/s | 24.68 tok/s (40.52 ms/tok) | 163/199 (81.9%) |

Cold prefill was 68.2 / 73.0 / 73.8 tok/s for the three arms. The `kq256` arm has the fastest pure
compute but not the fastest wall clock: 50–62% of decode time is `decode-waited` cold SSD stalls
(`decode gate closed`, `io prefetch: 0 read ahead`), which varies run to run because `ADAPT_FETCH`
does not produce bit-for-bit identical text, so suffix hit rates (81.9–91.8%) differ. Registering a
`code_edit` gain therefore needs the Wave 1C / Wave 3 cache-and-prefetch work, not just the kernel.

**Parity.** GPU `parity-det-1a` vs `parity-det-1b` differed under `--deterministic --pcie-frac 1`
because `--suffix-draft 0` vs `3` picks a GPU `nt=1` vs `nt=4` verify window with different FP16/BF16
reduction rounding — not a CPU `kq_avx2` effect. With the CPU path forced (`--pcie-frac 0
--suffix-draft 3 --max-tokens 128`) `PARITY: PASS` (`text_sha256: 9b8a2279c19b59ca…`, 453 chars, 110
generated, 4/15 drafts).

**Decision.** `--suffix-draft 3` is now in `strata-qwen4-ud-q5_k_xl-bf16.json`; `131K`, `FP16` KV and
`BF16` Engram are unchanged. The 22-prompt quality gate is deferred per owner instruction, so this
section claims speed and parity, not quality.

## 2026-12-06 — Basalt Wave 1C: Tier Policy, Plan-then-Apply Compaction & Prefetch Gate A/B

**Anchor.** Wave 1B, `bench/results/archive/2026-12-06-basalt-wave1-kq-spec/`, engine `4164504385fc07fa`,
commit `5540d4c4c`, governor `powersave`. Model `qwen4-q5-131k` (`UD-Q5_K_XL`, `131072` ctx,
`--kv-resident 4096` FP16 KV, `BF16` Engram, `--suffix-draft 3`) — config, `src/fourgbvram/` and
`src/core/expert_source.cpp` byte-identical to Wave 1B. Shipped binary this wave:
`engine-qwen4/strata` = `05b55497f14057ca66a245010353018ff923b6336068f06d3577073db27eaa80`
(`q4_lite`, `strata 0.1.68`); `build-dev/strata` = `005c7b5b19981e1e…` untouched.

**Task.** `chat` = `bench/speed/prompt.txt`, 1998 tokens, 3 runs, `--max-new 128`. `code-ab` =
`code_edit_prompt.txt`, 2123 tokens, 2 runs x 512 tokens with 2 checkpoints per run. Same machine
throughout: RTX 3050 Laptop 4 GB `sm_86`, Ryzen 5 5500U 6C/12T AVX2, 30.7 GiB RAM, Ubuntu 26.04,
CUDA 13.3, governor `powersave`, pre-flight `load1m=2.83`.

### 1C-0 — diagnostic A/B before the change

Three arms, identical residency (200 VRAM slots, 0.44 GiB; 15.8 GiB RAM; `oom_lines: []`), only the
expert-tier I/O policy differs. `code-ab`, 2 runs x 512 tokens, 2 checkpoints per run.

| Arm | Env / flags | decode median tok/s | prefill median tok/s | wall median |
| --- | --- | ---: | ---: | ---: |
| `g1-gate0` | `STRATA_IO_PF_GATE=0` | 5.215 (4.61–5.82) | 41.1 (11.8–70.4) | 113.035 s |
| `g2-gate0-sched1` | `+ STRATA_IO_PF_SCHED=1` | 9.45 (9.14–9.76) | 37.95 (14.3–61.6) | 70.875 s |
| `g3-mingain4` | `--adapt-min-gain 4.0`, gate default `1` | 10.055 (9.85–10.26) | 40.3 (11.5–69.1) | 65.87 s |

Buffered read-ahead with the gate open thrashed the small free OS page cache: 5.215 tok/s and a 113 s
wall clock. Scheduler-aware prefetch recovered the rate but not the wall clock. `--adapt-min-gain 4.0`
on the default gate was the only arm to also cut wall time. Against the Wave 1B anchor of
**10.47 tok/s** (`code-arm-1b-sfx3-kq256`, default gate + `--adapt-min-gain 1.5`), `mingain4` is noise,
not a win.

**Decision.** Keep `STRATA_IO_PF_GATE=1` and `--adapt-min-gain 1.5`; leave `src/core/expert_source.cpp`
unchanged; defer `O_DIRECT FileReads` to Wave 3, where it can be measured on its own.

### 1C-1 — what changed

`include/strata/core/tier_policy.hpp` (130 lines, CUDA/SIMD-free: `count_look`, `yields_before`,
`layer_slots`, `holds_exact`, `pick_victim`) and `include/strata/core/exact_slots.hpp` (38 lines:
`blobs_within`, `exact_slots_refusal`) are new. `include/strata/core/expert_cache.hpp` (348 lines) and
`src/core/expert_cache.cpp` (1245 lines) gain `open_impl(..., bool alloc_meta, ...)` (no host table
allocation in `open_sized`), `set_layer_slots`, `record_lookup`, a **plan-then-apply** `keep_hottest`
(pre-validates the whole set before mutating, decrements `admitted_` per evicted slot), `pop_recall`,
`verify_slots_invariant`, and a guarded `replace()` (bounds, `old == new`, non-resident `old`,
already-resident `new`). `src/program/generate.cpp` wires both headers, adds opt-in
`STRATA_EXPERT_EXACT=1` refusal (**default OFF**), uniform `policy::layer_slots`, and a fatal `return 1`
diagnostic when `set_layer_slots` returns `false`.

Unit matrix in `build-qwen4-tests`, all `exit 0`, clean stderr — **6/6 PASS**: `tier_policy_test`
(`ok`), `exact_slots_test` (`ok`), `expert_cache_per_layer_test`, `expert_cache_segmented_test`,
`expert_cache_keep_hottest_test` (`passed`), and `kq256_parity` (`432 cases, 0 differ: PASS`).
CI boundary: the two policy tests are CPU-only under `STRATA_BUILD_TESTS`; the `keep_hottest` test is
registered in `cmake/strata_gpu_engine.cmake` under `STRATA_NATIVE_EXPERTS` and runs only locally, because
CI GPU jobs build with `-DSTRATA_BUILD_TESTS=OFF`.

### 4B — verification on the shipped binary

`chat`, 3 runs, engine `05b55497f14057ca`, `powersave`: median decode **13.9 tok/s**
(`13.9 / 15.1 / 13.5`), median prefill **23.9 tok/s** (`23.9 / 25.3 / 22.1`), drafts `0/1, 0/0, 1/1`.
Identical to the Wave 1B 13.9 tok/s: **no regression** from the tier-policy split.

CPU-forced parity (`--deterministic --pcie-frac 0 --runs 1 --max-tokens 128`): prefill 73.1 tok/s,
decode 9.84 tok/s, 453 chars, `text_sha256: 9b8a2279c19b59ca…`, 200 slots (0.44 GiB), 15.8 GiB RAM,
`oom_lines: []`. `--compare-parity` against Wave 1B's `parity-cpu-kq1.json`: **`PARITY: PASS`**,
bit-identical.

### Review verdict and deferred preconditions

**`APPROVE WITH COMMENTS`.** Five `[latent]` items must land before `keep_hottest` gets a live caller:
(1) clamp the `keep_hottest` cursor reset and per-layer `admit()` `hi` to `live_slots_` on shrunk
segmented caches; (2) resolve `resident()` / `next_free_` when `per_layer_ == false`; (3) add the
sized-cache heterogeneous capacity-refusal test to `tests/core/expert_cache_keep_hottest_test.cpp`;
(4) emit a `q == 0` diagnostic in the `else` branch at `src/program/generate.cpp:9787`; (5) consider
`bool replace()` so callers mirroring residency (`src/core/remote_expert_opt.cu:194`) stay in lockstep.

This section claims speed, parity and memory behaviour only: the 22-prompt quality gate is deferred per
owner instruction.

## 2026-12-07 — Basalt Wave 3A: Deferred Preconditions Resolved & 131K Safety Hardening

**Anchor.** Wave 1C, `bench/results/archive/2026-12-06-basalt-wave1c-tier-io/`, engine `05b55497f14057ca`,
commit `5540d4c4c`, governor `powersave`. Model `qwen4-q5-131k` (`UD-Q5_K_XL`, `131072` ctx,
`--kv-resident 4096` FP16 KV, `BF16` Engram, `--suffix-draft 3`) — strictly lossless: no KV precision
cut, no weight-quant change. Shipped binary this wave:
`engine-qwen4/strata` = `770936650c906d5b0d98db21aceb918a0d26b74ee75045f71e73c0386795ecd1`
(`81,589,976` bytes); `build-dev/strata` = `005c7b5b19981e1e…` untouched.

**Task.** `chat` = `bench/speed/prompt.txt`, 1998 tokens, 3 runs, `--max-new 128`. `code-ab` =
`code_edit_prompt.txt`, 2123 tokens, deterministic CPU parity, `--pcie-frac 0`, 1 run, `--max-tokens 128`.

**Step 3A — what changed.** All five `[latent]` preconditions Wave 1C deferred are resolved under
Option A:

1. `admit()` and the `keep_hottest()` cursor reset are clamped to `live_slots_`; `keep_hottest()` is
   copies-then-commit atomic — the `cudaMemcpyAsync` and its sync are checked *before* the slot table is
   mutated (`src/core/expert_cache.cpp`).
2. `!per_layer_` `next_free_` is updated in `keep_hottest()` (with hole-skipping `admit()`), and
   `owner / n_expert_` is carried into the `recall_` push (`src/core/expert_cache.cpp`).
3. Regression tests: `tests/core/expert_cache_keep_hottest_test.cpp` (heterogeneous sized capacity
   refusal, shrunk `live_slots_` admit/cursor clamp, occupied shrink `keep_hottest`, `!per_layer_`
   `resident()` / `next_free_`, `bool replace()` contract) and `tests/core/exact_slots_test.cpp` (CPU
   heterogeneous refusal).
4. `q <= 0` stderr diagnostic on the `shrink_to` path at `src/program/generate.cpp:9678`. Option A
   defers a live `keep_hottest` wiring there: `strata serve` `p.lent` already preserves `adapt` swaps in
   `host_res`, and Qwen4 `first=47` yields `keep[10..39]=0`.
5. `bool ExpertCache::replace()` (`include/strata/core/expert_cache.hpp`) with a pre-check before
   `fill_slot` and a mirror guard (`src/core/remote_expert_opt.cu`).

**131K safety hardening.** `route_kernel` NaN / `-INFINITY` / out-of-bounds clamp
(`src/prefill/kernels.cu`, finite-identical), a `#if !defined(__HIPCC__)` early return in
`fused_gr_persist_init` (`src/kernels/cuda/fused_gr.cu`), and `idx_pooled_rows` audited safe by
construction: `max_cells / idx_block + 2 = 32770` at `131072`.

**Unit matrix — 6/6 PASS**, every binary `EXIT 0`, no skips: `tier_policy_test`, `exact_slots_test`,
`expert_cache_per_layer_test`, `expert_cache_segmented_test`, `expert_cache_keep_hottest_test`,
`kq256_parity` (`432 cases, 0 differ: PASS`).

**Parity.** `code_edit_prompt.txt`, `--deterministic --pcie-frac 0 --runs 1 --max-tokens 128`: prefill
`56.4 tok/s`, decode `7.9 tok/s`, wall `53.0 s`, 453 chars,
`text_sha256: 9b8a2279c19b59ca…`, 200 slots (`0.44 GiB`), `15.80 GiB` RAM, `oom_lines: []`.
`--compare-parity` against Wave 1C's `parity-cpu-kq1.json`: **`PARITY: PASS`**, bit-identical — the NaN
clamp and the HIP-guarded early return change no deterministic output.

**Chat sanity — not a performance claim.** 3 runs, 1998 tokens: median decode **12.4 tok/s**
(`11.1 / 12.4 / 12.7`), median prefill **18.6 tok/s** (`19.5 / 18.1 / 18.6`), drafts `2/5, 0/0, 0/0`,
200 slots (`0.44 GiB`), 0 OOM/error lines. The arm ran under host load — `loadavg` `3.68 -> 7.81`, the
host RAM headroom clamp tightening `--resident-budget-gib` `15.80 -> 15.51 GiB` because other host
sessions were live — and Wave 3A touched zero decode, prefill or I/O hot paths. Clean A/B comparisons
start in Wave 3B in single-session interleaved arms.

**Decision.** Ship Wave 3A: the five preconditions are closed, the CPU path is bit-identical and
residency is unchanged. The 22-prompt quality gate is deferred per owner instruction, so this section
claims correctness, parity and memory behaviour, not quality.

## 2026-12-07 — Gemma 4 Basalt Lossless Waves 1B–2C-bis (Cache, PCIe Ahead, CPU Q4_0, Long-Context Recovery)

**Anchor.** Frozen `v0.1.67` (`bench/baselines/REGISTRY.json`, `c35a23c3aa37a712…`: `ctx_16k` `601.8` pre / `24.4` dec `400/0`, `ctx_31k` `492.8` pre / `10.2` dec `416/224`, quality `21/22`) and `2026-12-07` Basalt baseline (`bench/results/archive/2026-12-07-gemma4-basalt-baseline/results.json`: 9-task `29.09` mean / `28.73` geom; `1.9k_nothink` `449.8` pre / `25.6` cold, `28.4` warm; `struct` `30.8` / `35.5`; `code` `30.5` / `35.3`; `ctx_16k` `765.9` pre / `30.3` dec; `ctx_31k` `659.4` pre / `21.9` dec; `ctx_4k_after_31k` `556.2` pre / `23.5` dec; quality `21/22`).

**Config & hardware.** Gemma 4 26B-A4B QAT-UD-Q4_K_XL, `--max-context 32768 --draft-model mtp-gemma-4-26B-A4B-it-Q8_0.gguf --kv-policy hybrid` (strictly lossless `FP16` KV, zero weight downgrades), dev binary `build-dev/strata-fourgbvram` (`10a724f7c0b74267…`, commit `5540d4c4c`), RTX 3050 Laptop 4 GB (`sm_86`), Ryzen 5 5500U, Ubuntu 26.04, CUDA 13.3, `powersave`.

**What shipped across Waves 1B–2C-bis:**
- **Wave 1B (`bench/results/archive/2026-12-07-gemma4-wave1b-cache/`):** FIFO `refill_` queue, evicted-expert recall, `read_depth_` hysteresis (9-task `31.02` mean / `30.47` geom, quality `21/22`).
- **Wave 1C (`bench/results/archive/2026-12-07-gemma4-wave1c-flash-spec/`):** `kBlockWindow=6` speculative draft window (`31.73` mean / `31.02` geom).
- **Wave 2A (`bench/results/archive/2026-12-07-gemma4-wave2a-pcie-ahead/sweep_w2a.json`):** `Gemma4::router_ahead_scores` `rscale` fix, `own_n -> vram_ahead` pipeline starvation fix, `kAheadGroups=3` (`5->10` slots), `AdaptivePcieSplit` AIMD fix (quiet-machine 9-task `36.27` mean / `35.44` geom, `short6` `39.57` mean / `39.19` geom, `struct_warm` `48.2`, `ctx_31k` `22.4`, `ctx_4k_after_31k` `38.2`, quality `21/22`).
- **Wave 2B (`bench/results/archive/2026-12-07-gemma4-wave2b-telemetry-cpu/sweep_w2b.json`):** Basalt telemetry closure (`V/P/R` tier split, `pcie` breakdown, `experts_map`, `XGAP` attribution) + 0-ULP bit-exact AVX2 `Q4_0` prepped multi-token kernels (`gu_rows=64`, `down_rows=64`, `+5.2%` geom in same-session A/B).
- **Wave 2C-bis (`bench/results/archive/2026-12-07-gemma4-wave2c-cache-reset/sweep_w2c.json`):** `STRATA_PROMPT_DECAY_RECENT=2` (zero stale `recent_` on `pos_ == 0 && all >= 256`, preserving `recent_` on warm/multi-turn `pos_ > 0`), `admit_min()` filter matched in `shrink_cache()` and `grow_cache()`, `STRATA_END_READ_ASYNC=1` (`follow(0)` in `end_read()` + `refill_` loop before `if (written <= 0)`), and `STRATA_END_READ_BURST=64` (gated on `refill >= 128 MiB`, supporting both mirrored and unmirrored `h2d` on `st_`).

**Wave 2C-bis same-session 3-arm comparison (`powersave`, `loadavg 3.27->5.44`, desktop renderer active):**

| Arm | `all9` mean / geom | `short6` mean / geom | `long3` mean / geom | `ctx_16k` (pre / dec / V-P-R / KV) | `ctx_31k` (pre / dec / V-P-R / KV) | `ctx_4k_after_31k` (pre / dec / V-P-R / KV) |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `s1_ctrl` (`0/0/0`) | `34.12 / 33.39` | `37.78 / 37.56` | `26.80 / 26.40` | `737.0 / 28.3` / `2.2-17.2-80.6%` / `400/0` | `653.8 / 20.7` / `2.5-18.7-78.8%` / `576/64` | `587.3 / 31.4` / `15.9-11.5-72.6%` / `160/0` |
| `s2_zero_async` (`1/2/0`) | `34.14 / 33.47` | `36.68 / 36.24` | `29.07 / 28.55` | `735.4 / 32.2` (+13.8%) / `26.9-12.6-60.4%` / `400/0` | `652.0 / 21.7` (+4.8%) / `27.4-13.2-59.4%` / `568/72` | `583.4 / 33.3` (+6.0%) / `28.2-10.0-61.8%` / `160/0` |
| **`s3_zero_burst64` (`1/2/64`)** | **`35.07 / 34.57` (+3.5% geom)** | `37.15 / 36.99` | **`30.90 / 30.20` (+14.4% geom)** | **`734.9 / 34.9` (+23.3%) / `27.1-12.2-60.7%` / `400/0`** | **`645.1 / 22.1` (+6.8%) / `27.2-12.9-60.0%` / `560/80`** | **`572.4 / 35.7` (+13.7%) / `29.4-10.8-59.8%` / `160/0`** |

Note: Because desktop processes held `loadavg` at `3.27->5.44` during Wave 2C-bis (vs `3.36` in Wave 2A), `short6` absolutes in Wave 2C-bis (`37.15`) sit below Wave 2A's `39.57`, while long-context decode (`long3` `30.90 / 30.20`) beats both `v0.1.67` (`16k 24.4`, `31k 10.2`), the `2026-12-07` baseline (`16k 30.3`, `31k 21.9`, `4k_after_31k 23.5`), and `s1_ctrl` (`+23.3%` on `ctx_16k`, `+13.7%` on `ctx_4k_after_31k`), with all 3 needles (`3/3`) intact on every long prompt.

**Quality gate (`bench/results/archive/2026-12-07-gemma4-wave2c-cache-reset/gemma4-quality-gate.json`):** `21/22` (`tool_loop 0/2` unchanged), `needle_3facts` (`13,333` tok) **`2/2`** (`726.3` tok/s prefill, `34.0 / 34.2` tok/s decode, `KV 320/0 MiB`), `0` KV overflows, `0` `no VRAM for a recorded launch` warnings, engine decode mean `37.13 tok/s` (max `45.5`).

**Rejected / reverted candidates:** Wave 1A `#593` doorbell (slower, reverted); `attn_flash512_kernel > 3072` (29–41% slower than cuBLAS, reverted); `attn_mma512_kernel` prompt (`RG=4, DS=4`, FP64 parity passed but 19–59% slower than `attn_flash512` + cuBLAS on `sm_86`, reverted); `STRATA_PRE_WIDEN_KV_FIRST=1` (`-31%` to `-37%` prefill, kept default `0`); `STRATA_AHEAD_HIGH_MISS=6` (regressed `ctx_16k`, kept default `4`); `--threads 8` without SSE (hurt `short6` and `all9_geom`, kept default `--threads 6`).

Automated `powersave` runs were limited to an approximately 40 W GPU cap and reduced CPU power; full-power user runs are not directly comparable.

## 2026-12-09 — v0.2.0 Release Benchmarks (60 W GPU / `performance` CPU, `131K` Context, ~4.1K Historical Narrative Prompt)

Measured sequentially on the quiet 4 GB Linux reference laptop (RTX 3050 Laptop 4 GB `sm_86`, **60 W** power limit, Ryzen 5 5500U 6C/12T with **`performance`** CPU governor, 30 GiB RAM, Ubuntu 26.04, CUDA 13.3) via HTTP streaming (`/v1/chat/completions`, `131K` context, `max_tokens=6000`, `reasoning_budget_tokens=4096`) on `bench/results/archive/2026-12-09-v0.2.0-release-bench/prompt_history_ru.txt` (`4,057` tokens on Gemma 4; `4,117` tokens on Qwen4). Do not compare directly with `40 W` / `powersave` rows above. Archive: `bench/results/archive/2026-12-09-v0.2.0-release-bench/results.json`.

| Model | Engine & Config | Prefill | Decode (`early → warmed` / `avg`) | Generated / Drafts | KV / Overflows |
| --- | --- | ---: | --- | --- | --- |
| **Gemma 4 26B-A4B QAT-UD-Q4_K_XL** | `strata-fourgbvram` `v0.2.0` (`326da5e2…`), `131K`, lossless `FP16` KV, `--kv-policy hybrid`, MTP `Q8_0`, CPU vision | **`687.3 tok/s`** (`5.90 s`) | **`29.8 → 38.6 tok/s`** (`avg 34.15 tok/s`, Monitor peak `49.0`) | `4,815` (`stop`), `2804/4486` | `240 / 0 MiB`, `0` |
| **Qwen4-35B-A3B GSQ-RCO IQ3_XXS + BF16** | `engine-qwen4/strata` `v0.2.0` `q4_lite` (`7883d5e1…`), `131K`, `--expert-cache 280`, `--prefill 512` (`256` chunk), `--spec 4` host-RAM MTP, `--mtp-q4 head`, CPU vision | **`313.6 tok/s`** (`13.13 s`) | **`31.4 → 37.3 tok/s`** (`seg-2 34.9`, `avg 33.07 tok/s`, Monitor peak `45.6`) | `5,982` (`length`), `3293/4191` | VRAM hit `96.1%`, `0` |
| **Qwen4-35B-A3B UD-Q3_K_XL + BF16** | `engine-qwen4/strata` `v0.2.0` `q4_lite` (`7883d5e1…`), `131K`, `--expert-cache 240`, `--prefill 512` (`256` chunk), `--spec 4` host-RAM MTP, `--mtp-q4 head`, CPU vision | **`195.1 tok/s`** (`21.10 s`) | **`22.2 → 36.4 tok/s`** (`seg-2 34.0`, `avg 30.67 tok/s`, Monitor peak `44.5`) | `5,983` (`length`), `3414/4858` | VRAM hit `96.2%`, `0` |

Note: `early → warmed` reports the early generation window (`tok_1_250` on Gemma 4 / Qwen4 UD-Q3_K_XL; `tok_250_1000` on Qwen4 GSQ-RCO IQ3_XXS where `tok_1_250` started at `31.82`) up to the warmed sustained 500-token sliding window peak (`tok_4000_end`: `35.6` / `34.4` / `33.5 tok/s`); `avg` is the engine-logged full-response decode throughput.
