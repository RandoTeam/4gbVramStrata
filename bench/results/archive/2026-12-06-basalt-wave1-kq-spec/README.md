# 2026-12-06 — Basalt Wave 1 (kq_avx2 Q5_K/Q6_K + SuffixDrafter) on Qwen4 UD-Q5_K_XL @ 131K

Verified facts only. Everything below was read back from the artifacts in this folder, the engine
logs beside them, or the engine's own startup lines.

## Hardware & OS

- RTX 3050 Laptop 4 GB (`sm_86`), Ryzen 5 5500U (6C/12T, AVX2), 30.7 GiB RAM.
- Ubuntu 26.04, CUDA 13.3.
- CPU governor `powersave` (balanced profile).
- Git commit `5540d4c4c`.

## Binaries

- `engine-qwen4/strata` == `build-qwen4/strata` — `q4_lite`, `strata 0.1.68`,
  `sha256: 4164504385fc07fa8f6f9e75f1617fc623fb50cf9d70148a1cbf472f1e755273`.
- `build-dev/strata` untouched — `sha256: 005c7b5b19981e1ee9da4eef0af126759232f6395fe3f63ecdf688d7adf86ce9`.
- Unrelated full test build target `pinned_shared_test` had a pre-existing link error in
  `build-qwen4-tests`. Not caused by and not used for this wave.

## Model & fixed flags (131K lossless baseline)

- `Qwen4-35B-A3B UD-Q5_K_XL` + `BF16` Engram (`160,003,584` rows).
- `--max-context 131072 --kv-resident 4096` (`FP16` KV). Engine prints: "KV streaming: 4096 of
  131072 cells per QSA layer in VRAM, the K/V in 2.50 GiB of pinned RAM".
- `--expert-cache 200 --expert-cache-per-layer` → `0.44 GiB` VRAM, 5 slots/layer
  ("200 slots, 5 per layer (0.44 GiB)").
- `--resident-budget-gib 15.8` → 7204 of 10240 experts resident in RAM (log: "7204 of the 22.05 GiB
  of experts the GPU cache does not hold, by profile rank").
- `--vram-reserve-mib 200 --prefill 256 --spec 2 --ple-io direct --adapt-swaps 16`.
- `STRATA_PREFILL_KV_MAP=1`, `STRATA_UNBUFFERED_LOAD=0`.
- The run reports "94 MiB of VRAM free with everything loaded - LOW". No byte total for KV-in-VRAM is
  printed by the engine, only the cell residency above — hence `kv_vram_mib: null` in the history line.

## Wave 1A — parity & microbench

`powersave`, `loadavg 3.12 3.61 5.07`, machine reported `QUIET`.

- `kq256_parity`: `432 cases, 0 differ: PASS` — 54/54 each across Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q5_0,
  Q5_1, Q8_0. Q6_K fixed via `bsums`/`q8sclsub` matching `dot_q6_K_q8_K_opt`.
- `router_dot_parity`: `0 failures` (`avx2` 0.264 ms, `avx` 0.349 ms).

Cold-DRAM `kq256_parity --bench` — 702 MiB distinct blobs, Q5_K gu `2048->512`, Q6_K down `512->2048`,
5 threads, median of 5 sweeps, `STRATA_KQ256=0 -> 1` (ms/expert, GB/s):

| threads | gu | down |
| ---: | --- | --- |
| `nt=1` | `0.317 -> 0.251` (`22.8 -> 28.8`) | `0.171 -> 0.157` (`25.1 -> 27.5`) |
| `nt=2` | `0.407 -> 0.263` (`17.7 -> 27.4`) | `0.257 -> 0.147` (`16.7 -> 29.2`) |
| `nt=4` | `0.879 -> 0.352` (`8.2 -> 20.5`) | `0.342 -> 0.234` (`12.6 -> 18.4`) |
| `nt=8` | `1.260 -> 0.894` (`5.7 -> 8.1`) | `0.652 -> 0.497` (`6.6 -> 8.6`) |

## Wave 1B — `bench/speed/prompt.txt`, `--task chat`, 3 runs, `prompt 1998` tokens

- `arm-1a-kq256-nosfx` (`arm-1a-kq256-nosfx.json`): suffix decode `12.6 / 13.3 / 14.0` → median
  **`13.3 tok/s`** (`prompt-arm-1a.json`), `drafts 0/0`, verify window `2 tok / 47.9 MiB`,
  1916-token warmup prefill `62.9 / 66.9 / 74.4` (median `66.9`), warmup decode `10.2 / 10.7 / 11.6`
  (median `10.7`).
- `arm-1b-sfx3-kq256` (`arm-1b-sfx3-kq256.json`): suffix decode `13.0 / 13.9 / 14.4` → median
  **`13.9 tok/s`** (**`+4.51%`**) (`prompt-arm-1b.json`), `drafts 2/3, 0/0, 2/2`, verify window
  `4 tok / 56.4 MiB` (`+8.5 MiB`), 1916-token warmup prefill `73.6 / 68.4 / 74.7` (median `73.6`),
  warmup decode `11.5 / 10.4 / 11.4` (median `11.4`, drafts `3/8, 3/8, 2/7`).
- Both arms keep identical **`200 slots, 5 per layer (0.44 GiB)`** and `oom_lines: []`.

## Wave 1B — `code_edit_prompt.txt`, `2123` prompt tokens, 2 runs × 2 checkpoints (`2145 + 2419`)

Sums read from the run logs:

- `arm-1a-kq256-nosfx` (`STRATA_KQ256=1`, `--suffix-draft 0`): cold prefill `68.2 tok/s`, `989` gen in
  `107956 ms` (**`9.16 tok/s`**), `0/0` drafts, `decode-waited 59531.4 ms` (`59.0% / 50.1%`), pure
  compute `48424.6 ms` (`48.96 ms/tok` = **`20.42 tok/s`**), OS read `87583.4 MB`.
- `arm-1b-sfx3-nokq` (`STRATA_KQ256=0`, `--suffix-draft 3`): cold prefill `73.0 tok/s`, `990` gen in
  `92195 ms` (**`10.74 tok/s`**), `180/196 (91.8%)` drafts, `decode-waited 49486.8 ms`
  (`64.2% / 43.2%`), pure compute `42708.2 ms` (`43.14 ms/tok` = **`23.18 tok/s`**), OS read
  `83664.0 MB`.
- `arm-1b-sfx3-kq256` (`STRATA_KQ256=1`, `--suffix-draft 3`): cold prefill `73.8 tok/s`, `988` gen in
  `94324 ms` (**`10.47 tok/s`**), `163/199 (81.9%)` drafts, `decode-waited 54290.9 ms`
  (`53.3% / 62.0%`), pure compute `40033.1 ms` (**`40.52 ms/tok` = `24.68 tok/s`**, `-6.1%` vs
  `nokq`, `-17.2%` vs `1a`), OS read `86246.2 MB`.

### Why the arms spread

- The suffix hit rate drifts run to run because `ADAPT_FETCH` text is not bit-for-bit reproducible
  (`strata: ... ADAPT_FETCH is on because this card has 16 GiB of memory or less, it does not give
  bit-for-bit the same text`), so the drafter sees different prefixes.
- Wall time is dominated by cold SSD wait: `50–62%` of decode is `decode-waited`, and the run log
  shows the `decode gate closed` with `io prefetch: 0 read ahead`. That is the direct target for
  Wave 1C and Wave 3.

## Parity

- GPU `parity-det-1a` (`6777ee04…`) vs `parity-det-1b` (`76a4be88…`) differed under
  `--deterministic --pcie-frac 1` (all experts on GPU, zero CPU `kq_avx2`): `--suffix-draft 0` vs `3`
  selects an `nt=1` vs `nt=4` GPU verify window, whose FP16/BF16 reductions round differently. This
  is a GPU-window effect, not a `kq_avx2` effect.
- CPU E2E `parity-cpu-kq0` vs `parity-cpu-kq1` (`--deterministic --pcie-frac 0 --suffix-draft 3
  --max-tokens 128`): **`PARITY: PASS`** — `text_sha256:
  9b8a2279c19b59ca6600e5b98346ea2343a79635bb511f300f5447a29b8e7696`, 453 chars, `110` generated
  across checkpoints, `4/15` drafts, `200` slots / `0.44 GiB`, `15.8 GiB` resident RAM,
  `oom_lines: []`.

## Decision

Adopted `--suffix-draft 3` in `strata-qwen4-ud-q5_k_xl-bf16.json`. Preserved `131K` context, `FP16`
KV and `BF16` Engram. No lossy quantization was introduced. The 22-prompt quality gate is deferred
per owner instruction.
