# Qwen4 UD-Q5_K_XL @ 131K — Step 3 Part 6: Fix A (residency map) parity + unblocking + arm selection

**Date:** 2026-12-06
**Archive:** `bench/results/archive/2026-12-06-qwen4-q5-131k-fixA/`

This directory records the completion of Step 3 Part 6: the Fix A prefill
residency map (`STRATA_PREFILL_KV_MAP=1` plus the associated hardening guards)
is shown to be bit-exact and text-exact against the old path on UD-Q3_K_XL at
131K, and the same change plus a VRAM/RAM envelope tuning unblocks UD-Q5_K_XL
at 131K, on which three execution arms are compared and the winning arm is
long-prompt smoke-tested.

---

## 1. Overview & Binary

**Fix A** is the prefill KV residency map: `STRATA_PREFILL_KV_MAP=1` keeps the
prefill K/V in a residency map instead of a staging pool, together with
hardening guards for the cache-borrow and graph-eviction paths (a 2-token graph
must not evict the 1-token graph, and a borrow must not starve prefill
activations).

| Item | Value |
| --- | --- |
| Engine | `engine-qwen4/strata` |
| SHA-256 | `3aa839b10eca47d9a179a2f3442c4721c0e02f5dc5ee6c3b7732fc608dc6db7c` |
| Build | q4_lite, `strata 0.1.68` |
| GPU | RTX 3050 Laptop 4 GB (`sm_86`) |
| CPU | Ryzen 5 5500U (6 cores / 12 threads) |
| RAM | 30.7 GiB |
| OS | Ubuntu 26.04 |
| CUDA | 13.3 |

**Lossless requirements held for this work:** 131K context (`--max-context
131072`), `--kv-resident 4096`, BF16 Engram (`--ple-gguf … engram-BF16.gguf`),
FP16 KV, Q5 weights (`UD-Q5_K_XL` trunk), `STRATA_HC_Q8=1`. No KV or weight
precision was lowered for any of the runs below.

---

## 2. Deterministic Logit + Text Parity Gate (UD-Q3_K_XL @ 131K)

A single deterministic request (temperature 0, top_p 1, seed 42, max_tokens 32)
is replayed with `STRATA_PREFILL_KV_MAP` off and on, and the first-token logits
(`248320`-wide dumps of `993280` bytes each) and the generated text are compared.

### det1 — 10.20 GiB RAM budget, self-control first

The gate first proves the harness itself is deterministic: two identical "off"
runs (`logits-off.0` vs `logits-off.1`) at `RAM budget 10.20 GiB`.

| Metric | off.0 vs off.1 |
| --- | --- |
| max_abs_diff | `0.0` |
| mean_abs_diff | `0.0` |
| KL(ab) | `0.0` |
| bit_exact | `true` |
| top1 | `760` vs `760` (match) |
| top5 | match |
| text_exact_match | `true` |

So the pipeline reproduces itself bit-for-bit; any off-vs-on difference below is
the change, not noise.

At this 10.20 GiB budget the off and on engines pinned **different numbers of
RAM experts** — `6959` on the off run versus `6746` on the on run
(`FileExpertSource: RAM budget 10.20 GiB: 6959 …` / `… 6746 …`). The off-vs-on
logits are therefore not bit-exact at det1 (`max_abs_diff 1.4756498336791992`,
`KL 0.00047162491074538733`) because expert placement, and hence which experts
fall back to the CPU AVX-2 path, differs between the two runs. That is a
configuration confound, not a Fix A effect. det1 is the diagnosis; det2 removes
it.

### det2 — 15.50 GiB RAM budget, 100% GPU expert execution

The budget is raised to `RAM budget 15.50 GiB` so that every routed expert is
executed on the GPU. The det2 summary records `5440` routed experts per request
with `hits + pcie = routed = 5440` and **zero** file-tier reads on the on side.
Both a short prompt (`1952` tokens) and a long prompt (`5759` tokens, well past
`--kv-resident 4096`) are checked.

| Metric | short (1952 tok) | long (5759 tok) |
| --- | --- | --- |
| max_abs_diff | `0.0` | `0.0` |
| mean_abs_diff | `0.0` | `0.0` |
| KL(ab) | `0.0` | `0.0` |
| bit_exact | `true` | `true` |
| top1_match | `true` | `true` |
| top5_match | `true` | `true` |
| text_exact_match | `true` | `true` |

`max_abs_diff 0.0`, `mean 0.0`, `KL 0.0`, `top1=True`, `top5=True`,
`text_exact=True` on **both** the short and the long (over-`4096`) prompt. Fix A
is bit-exact and text-exact on the long path.

The gate also measures the cache pressure:

- off borrows **`382` of `400`** cache slots (`the loan keeps 18, not 128`) and
  the prompt path borrows `382 CUDA0 cache slots (0.56 GiB)`.
- on borrows **`202`** (`prompt path borrows 202 CUDA0 cache slots (0.31 GiB)`),
  i.e. `382 → 202` (0.56 GiB → 0.31 GiB).
- on logs `strata prefill: KV streaming uses residency map
  (STRATA_PREFILL_KV_MAP=1; 0 MiB staging pool)`.
- off shows `382` then `764` file-tier blob reads across the two requests, while
  on shows `0` and `0` (`0 blob reads from the file` on both). The `382/764`
  restore reads are **structural for `KV_MAP=0`**; the residency map removes
  them.

---

## 3. Unblocking UD-Q5_K_XL @ 131K (VRAM & RAM tuning)

Q5 at 131K does not fit the Q3 envelope; the earlier attempts failed before the
request path could even run:

- **`--expert-cache 280`, `--vram-reserve-mib 140`:** start-up succeeded, but the
  first prefill hit `prefill gemm: cublasGemmEx f16: cuBLAS status 14`.
- **`--expert-cache 240`, `--vram-reserve-mib 200`, `DEQUANT_SIDE=0`:** the
  prompt path reported `the prompt path allocates its own buffers (too few cache
  slots to borrow)` — no room to borrow for prefill.
- **Fix A at `--expert-cache 240` / `--resident-budget-gib 16.5`:** Fix A
  unblocked the borrow (`the 256-token chunk borrows 152 of 240 cache slots: the
  loan keeps 88, not 128`). But the `88` leftover slots left only `14 MiB of
  VRAM free with everything loaded`; capturing the window then produced `the
  2-token window (2 MiB of VRAM free)` and `no VRAM for the 2-token window
  graph: freed the graphs of 1 other window sizes`, and the request failed with
  `prefill: int8 experts: no memory for the activations`. At this size the RAM
  side also hit the mlock cap: `only 16.00 of 16.50 GiB could be page-locked …
  mlock failed`.

**Resolved envelope — `--expert-cache 200 --resident-budget-gib 15.8`:**

- borrows `153` of `200` cache slots (`the loan keeps 47, not 128`)
- `15.80` GiB resident and `pinned 15.80 GiB` page-locked, **0 mlock failures**
- `104 MiB of VRAM free with everything loaded` → `80 MiB … free at the start of
  this request` (Arm B measured `78 MiB` on the same envelope)
- **0 graph evictions, 0 errors**

This is the envelope used for every arm in Section 4.

---

## 4. Q5 @ 131K — Arm A / Arm B / Arm C Comparison

All arms use the resolved envelope above and the identical arg list; they differ
only in environment. Each arm was started fresh and each of the three runs
restarts the server, so each run contributes a **cold first-request 1916-token
row (64 generated)** and a warm **run.py 1998-token row (46 generated)**.

- **Arm A** — default file tier (unbuffered reads). Config
  `strata-qwen4-ud-q5_k_xl-bf16.json`.
- **Arm B** — `STRATA_UNBUFFERED_LOAD=0` (file-cache path, io-prefetch on).
- **Arm C** — same as B plus `STRATA_RAM_ADAPT=8` and `STRATA_RAM_ADAPT2=1`.

### 4a. run.py reported rows — 1998-token suffix, 46 generated, 3 runs

| Arm | Decode tok/s (runs) | Median | Decode min/max | Prefill tok/s (runs) | Median prefill | Drafts |
| --- | --- | ---: | --- | --- | ---: | --- |
| A | `5.7` / `5.6` / `5.8` | **5.7** | 5.6 / 5.8 | `6.6` / `6.7` / `6.5` | 6.6 | `0/0` |
| B | `13.7` / `13.6` / `12.9` | **13.6** | 12.9 / 13.7 | `18.8` / `18.6` / `19.4` | 18.8 | `0/0` |
| C | `13.4` / `15.1` / `13.3` | **13.4** | 13.3 / 15.1 | `17.2` / `20.5` / `17.9` | 17.9 | `0/0` |

### 4b. Cold first-request rows — 1916-token prompt, 64 generated

| Arm | Decode tok/s | Prefill tok/s | Cache hit% | RAM swaps exchanged | Cold total waited | OS read for expert reads | KV hit% |
| --- | ---: | ---: | --- | --- | ---: | --- | --- |
| A | `4.8` / `4.7` / `4.7` | `63.8` / `68.4` / `64.9` | `16.2%` (2678/16573) | `226` exchanged, `1656` blob reads | `1186.1 ms` | `48050.9 MB` (1117 faults) for `26860.7 MB` | `99.90%` (4905450 reads, 19.9 MiB from RAM) |
| B | `11.3` / `11.3` / `11.3` | `67.7` / `67.8` / `66.6` | `15.0%` (2571/17183) | `224` exchanged, `1624` blob reads | `2143.4 ms` | `47382.4 MB` (2770 faults) for `27042.1 MB` | `99.90%` (4905450 reads, 19.9 MiB from RAM) |
| C | `11.1` / `12.5` / `11.2` | `67.1` / `73.1` / `65.9` | `15.8%` (2543/16117) | `232` exchanged, `1388` blob reads | `2090.3 ms` | `47499.2 MB` (2578 faults) for `27046.7 MB` | `99.90%` (4905450 reads, 19.9 MiB from RAM) |

For the warm 1998 rows the corresponding cold-read waits were A `664.7 ms`,
B `842.4 ms`, C `897.7 ms`; the 1998 request OS read was A `1187.9 MB` (0
faults), B `676.7 MB` (934 faults), C `696.0 MB` (908 faults); all three kept
KV hit `99.90%` (5227530 reads, 20.6 MiB from RAM).

### 4c. Why Arm B won

- **Decode:** median **13.6** (B) vs **13.4** (C) vs **5.7** (A). Cold 1916
  decode is `11.3` (B) against `4.7–4.8` (A).
- **Arm A loses on the file tier.** Its engine reports `the file tier reads
  unbuffered … STRATA_IO_PREFETCH=1 is not available here (Linux mapped file
  tier only, not with unbuffered reads)`. Unbuffered reads give a clean cold OS
  read but starve the warm decode, hence 5.7 tok/s.
- **Arm C ties on speed but churns.** `STRATA_RAM_ADAPT=8` +
  `STRATA_RAM_ADAPT2=1` add adaptive-swap churn (18 RAM-churn log lines vs 6 for
  B) for no median gain. Arm B's `STRATA_UNBUFFERED_LOAD=0` file-cache path with
  gated prefetch is the cleanest: highest median, highest cold decode, fewest RAM
  adapt lines, 0 errors.

Winner: **Arm B** (`arm-winner.json`, rule: highest `median_decode` with no
error/graph-evict, tie to higher 1916 cold decode, lower RAM churn).

---

## 5. Long-Prompt Smoke Test on Winning Arm B (`smoke-6k.json`)

The winning config is run against a single long prompt that crosses the
`--kv-resident 4096` boundary, so the code path enters the batched residency
resolve (`total_blocks > n_slots`).

| Metric | Value |
| --- | --- |
| Prompt tokens | `6065` (beyond `4096` kv-resident) |
| Prefill | `60.8 tok/s` (`99706 ms`, ~99.7 s) |
| Decode | `9.7 tok/s` (`64` generated, `6587 ms`) |
| Close pass decode | second request `6147` tokens → `12.2 tok/s` (`46` generated) |
| KV streaming | `98.29%` of `26,203,900` block reads hit VRAM, `1802.3 MiB` read from RAM |
| Borrow | `153` of `200` cache slots |
| Errors | `0` (`errors: []`, `error_count: 0`) |

Verbatim engine lines:

```
strata serve: prompt 6065 tokens = 0 reused + 6065 read in 99706 ms (60.8 tok/s), 64 generated in 6587 ms (9.7 tok/s), drafts accepted 0 of 0, 1 checkpoints
strata serve: KV streaming: 98.29% of 26203900 block reads hit VRAM, 1802.3 MiB read from RAM
strata serve: prompt 6147 tokens = 6128 reused + 19 read in 1093 ms (17.4 tok/s), 46 generated in 3761 ms (12.2 tok/s), drafts accepted 0 of 0, 1 checkpoints
strata serve: KV streaming: 98.26% of 26532540 block reads hit VRAM, 1861.1 MiB read from RAM
```

The smoke HTTP response was `200`, ready in `35` s, `111.2` s total, with the
model answering "the main conclusion is that a forty-billion-parameter mixture
…". The residency-map path stayed in VRAM across the 6065-token prefill and the
second close pass with no errors.

---

## 6. Final Config & Artifact Inventory

**Config:** `strata-qwen4-ud-q5_k_xl-bf16.json` was updated to the Arm B
settings. Verified: `1952` bytes, UTF-8 without BOM (`b'\xef\xbb\xbf'` absent),
and identical to the archived `arm-b-mapped.json` **except the `log` path**
(`config minus B minus log: True`; config `log` is
`…/strata-qwen4-ud-q5_k_xl-bf16.log`). md5 `b1863cee7b12ed0d8a8573fac023a59d`.

**Surviving files in this archive directory:**

| File | Bytes | Role |
| --- | ---: | --- |
| `README.md` | — | this report |
| `arm-a.json` | 1809 | Arm A run.py summary (1998 rows) |
| `arm-b.json` | 1855 | Arm B run.py summary (1998 rows) |
| `arm-c.json` | 1858 | Arm C run.py summary (1998 rows) |
| `arm-winner.json` | 1932 | cross-arm comparison + winner |
| `arm-b-mapped.json` | 1935 | Arm B server config |
| `arm-c-ramadapt2.json` | 1993 | Arm C server config |
| `arm-b-mapped.log` | 57048 | Arm B engine log (includes smoke) |
| `arm-c-ramadapt2.log` | 43854 | Arm C engine log |
| `parity-q3-summary.json` | 19741 | first parity run summary |
| `parity-q3-det-summary.json` | 19658 | det1 (10.20 GiB) summary |
| `parity-q3-det2-summary.json` | 11194 | det2 (15.50 GiB) bit-exact summary |
| `parity-q3-control.json` | 12147 | off/off/off control |
| `parity-q3-off.log` | 50433 | Q3 off engine log |
| `parity-q3-on.log` | 16902 | Q3 on engine log |
| `parity-q3-off.server.log` | 4425 | Q3 off server log |
| `parity-q3-on.server.log` | 4430 | Q3 on server log |
| `parity-q3-off-r2.server.log` | 4425 | Q3 off repeat server log |
| `parity-q3-off-r3.server.log` | 4426 | Q3 off repeat server log |
| `parity-q3-det-off.log` | 28551 | det1 off engine log |
| `parity-q3-det-on.log` | 25944 | det1 on engine log |
| `parity-q3-det-off.server.log` | 10129 | det1 off server log |
| `parity-q3-det-on.server.log` | 8050 | det1 on server log |
| `parity-q3-det2-off.log` | 12823 | det2 off engine log |
| `parity-q3-det2-on.log` | 13034 | det2 on engine log |
| `parity-q3-det2-off.server.log` | 4135 | det2 off server log |
| `parity-q3-det2-on.server.log` | 3992 | det2 on server log |
| `smoke-6k.json` | 9904 | long-prompt smoke summary |
| `smoke-6k.server.log` | 3629 | long-prompt smoke server log |

**One-line result:** Fix A (`STRATA_PREFILL_KV_MAP=1`) is bit-exact and
text-exact on UD-Q3_K_XL @ 131K (det2, short and long, `max_abs_diff 0.0`,
`KL 0.0`); with the resolved `--expert-cache 200 --resident-budget-gib 15.8`
envelope it unblocks UD-Q5_K_XL @ 131K, where Arm B (`STRATA_UNBUFFERED_LOAD=0`)
wins at median **13.6** decode tok/s (cold 1916: **11.3**) and passes a 6065-token
smoke at **60.8** prefill / **9.7** decode tok/s with **0** errors.
