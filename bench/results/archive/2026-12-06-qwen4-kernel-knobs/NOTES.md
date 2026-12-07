# Qwen4 — sm_86 kernel switches and CPU pool: what was tested

Date: 2026-12-06. Binary: `build-qwen4/strata` `44730e3933a0eb85…` (clean HEAD, staging patch reverted).
Configs in this folder: all generated from the shipped `strata-qwen4-ud-q3_k_xl.json` **including its `env`
block** (losing that block is what produced the earlier "20 MiB free / instantiate OOM": 250 instead of 492
native dense matrices, 772 MiB loaded from the pack instead of 132 — a 212 MiB regression that had nothing to
do with the staging patch). `--pcie-frac 0.25` pinned so the arms share one regime; cache 400, reserve 240.

## B6 output-head rows per block (`STRATA_B6_MMVQ_ROWS`, default 1 = two rows)

`b6_mmvq_rows_kernel` is the Q6_K head: 398 MiB, one launch per token, 3.29 ms (≈122 GB/s) in the
`head` stage row. `b6_launch` accepts 0 (off), 1 (2 rows), 2/4 (4 rows), 8 (8 rows). Interleaved,
fresh server per arm, 256-token chat:

| arm | decode ms/window | head stage ms | stages total |
|---|---:|---:|---:|
| default (rows 1) | 37.81 (earlier 37.73 / 37.78) | **3.29** | 38.28 (38.22 / 38.25) |
| `STRATA_B6_MMVQ_ROWS=0` (off) | 37.91 / 37.83 | — | 38.42 / 38.37 |
| `STRATA_B6_MMVQ_ROWS=4` | 37.99 | 3.33 | 38.49 |
| `STRATA_B6_MMVQ_ROWS=8` | 37.77 | 3.48 | 38.43 |

The shipped default is right on this card too; 4 and 8 rows make the head slower, off is slower overall.
No change. (The startup comment says the mode was tuned on an A4000 and a 3060; the 3050 agrees.)

## CPU pool SMT (`--pool-cores`)

11 workers on logical CPUs 1-11 (i.e. all SMT siblings) measured **2× slower** (86 vs 40 ms/window):
the CPU expert tier is latency-bound per layer, two hyperthreads share one core's AVX2 units, and the
layer waits for its slowest worker. The default 5 workers on physical cores 1-5 plus the host on core 0
is correct. Do not retest.

## What the decode GPU actually spends (node-level nsys trace, CLI cold regime)

Per token at 50.9 ms (1,788 launches): dense `native_mmvq_multi` 11.70, PCIe staging copy 11.07, GPU spin
on CPU rows 4.35, output head 3.84, GDN `gr_down`+`gr_up` 5.32, shared expert gu 2.24, router 2.09,
expert down/gu 2.44, attention 0.85, bf16 mmvf 1.35, GDN state 1.26. At the fast serve regime the same
shares scale to ~37-38 ms.

The earlier "dequant is 43% of decode" reading was a **prefill** artifact: `dequant_gu_kernel` and
`dequant_flat_kernel` run in the prompt path (`src/prefill/prefill.cpp`), and the 19-24 s nsys window
was the 1,893-token prefill. Decode runs inside CUDA graphs (`--cuda-graph-trace=node` is required to
see the nodes).

## Remaining headroom (measured, not yet taken)

Small matrix groups run below the card's wall: hc 340 MiB at ~78-96 GB/s, shared 128 MiB at 81,
router 80 MiB at 56 GB/s, versus 147-187 GB/s for the large gemvs. If they reached 150 GB/s the gain
would be ~3-4 ms/token, but they are 25-40 µs kernels inside graphs, so it needs fusion/fewer launches —
real kernel work, not a switch. The CPU tier's 5.35 experts/layer cost ~6 ms of `waitCPU` at the AVX2
limit; hiding it needs speculative CPU evaluation of predicted experts.

## The 17-switch sm_86 stack (`STRATA_SM86_PERF=0` turns it off)

The defaults in `src/core/nv_defaults.cpp` were tuned on an A4000 and a 3060. Measured here as a stack,
interleaved dflt/sm86off/dflt/sm86off, 256-token chat, `--pcie-frac 0.25`, binary `44730e39…`:

| arm | decode ms/window | tok/s | adapt wait | GPU-reach wait | host (of it CPU) | stages total |
|---|---:|---:|---:|---:|---:|---:|
| dflt (17 on) | 37.78 / 37.76 | **26.5** | 0.30 | 20.37 / 20.32 | 13.20 / 13.24 (12.85 / 12.87) | 38.26 / 38.24 |
| `STRATA_SM86_PERF=0` | 39.63 / 39.61 | 25.2 | 1.30 | 21.52 / 21.46 | 12.81 / 12.86 (12.44 / 12.48) | 39.17 / 39.15 |

The stack is worth **1.85 ms (4.7%)**, and the loss when it is off is entirely on the GPU's critical path
(`GPU-reach wait` +1.15, `adapt wait` +1.0) while the host thread gets 0.4 ms *cheaper* — the switches
move work onto the device where it overlaps, exactly what they were tuned to do. No retune of the stack
as a whole: it holds on this card too.

## Adaptive expert-cache swaps (`--adapt-swaps`): the dampened default is right

The engine dampens 96 -> **16** swaps every 2 windows for this cache coverage (`400 of 10240 slots,
3.9%`, `low_vram_adapt_swaps`). Tested against a frozen profile and against 48, interleaved, two rounds,
fresh server per arm, 256-token chat, binary `44730e39…`, `--pcie-frac 0.25`, shipped env:

| arm | decode ms/window | tok/s | adapt wait | cache hit | waitB (copy) | stages total |
|---|---:|---:|---:|---:|---:|---:|
| `--adapt-swaps 0` (frozen) | 39.67 / 39.69 | 25.2 | 0.00 | **16.7%** | 10.40 + 3.22 | 39.63 / 39.65 |
| `--adapt-swaps 16` (effective default) | **37.81 / 37.81** | **26.5** | 0.30 | 32.8% | 8.66 + 2.69 | 38.27 / 38.28 |
| `--adapt-swaps 48` | 38.91 / 38.91 | 25.7 | 0.75 | 33.5% | 8.81 + 2.69 | 38.41 / 38.43 |

Adaptation earns **1.86 ms**: freezing the cache halves the hit rate (16.7 vs 32.8) and pushes 0.74 extra
experts/layer into the PCIe copy (+1.7 ms of `waitB`) plus 2.5 ms of extra host CPU-row waiting.
Doubling to 48 buys only +0.7 points of hit rate and costs 1.1 ms — each swap is 1.7 MB over the same
6.7 GB/s link, so the extra traffic is not repaid. **16 is the optimum of the three; keep the dampening.**

Caveat recorded honestly: the `--adapt-swaps 0` arms also took the prompt without the usual 2043-token
reuse (1916 read at 221 tok/s vs 19 read at 38 tok/s), so their cache started colder than the other arms'.
Both rounds reproduced to 0.02 ms and the direction is unambiguous, but the 1.86 ms is an upper bound.
