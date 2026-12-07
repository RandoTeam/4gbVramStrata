# Qwen4 PCIe staging overlap — measured result

Date: 2026-12-06. Engine: Qwen4-35B-A3B UD-Q3_K_XL, RTX 3050 4 GB, `build-qwen4` target `strata`.
Base binary `403a7476beae89fc…` (`/tmp/opencode/strata-base-403a7476`), patched `886c115346d17cc1…`.

## What was changed

`src/core/verify.cpp` / `include/strata/core/verify.hpp`: in `pcie_mode == 2` the layer's PCIe share
is staged (`fetch_blobs` + `rebase_ptrs`) on a dedicated stream `stage_cs_` as soon as the plan is
published, overlapping the resident-expert `grouped()` group; the compute stream waits on
`ev_stage_ready_` before the PCIe group. Gated by `STRATA_STAGE_PCIE=1`, default off.

## A/B (shipped config, 256-token chat, decode timing on)

| arm | ms/window | tok/s | GDN waitB | QSA waitB | GDN VRAM hits | QSA VRAM hits |
|---|---:|---:|---:|---:|---:|---:|
| base | 35.74 | 28.0 | 3.28 | 0.93 | 1.20 | 0.45 |
| stage (gp_lo) | 35.68 | 28.0 | 0.21 | 0.04 | 3.84 | 1.20 |
| base | 35.71 | 28.0 | 3.28 | 0.93 | 1.20 | 0.46 |
| stage (gp_lo) | 35.73 | 28.0 | 0.21 | 0.05 | 3.84 | 1.20 |

Delta −0.02 ms. Earlier, at `pcie_frac 0.25` (0.93 PCIe experts/layer): 43.11 → 41.66 ms (−1.45).
At `pcie_frac 0.15` (0.35/layer) the copy is link-bound and the resident group has only ~1.2 ms/layer
to hide it, so `waitB`'s 4.2 ms moves into `VRAM hits`.

## Gated default and lossless check

- default (env unset): 35.81 ms, 27.9 tok/s — same as base within noise.
- opt-in (`STRATA_STAGE_PCIE=1`): 35.70 ms, 28.0 tok/s.
- `STRATA_ADAPT_FETCH=0 --pcie-frac 0.2`, 50 greedy tokens: content and reasoning identical
  (`ident-base.txt` vs `ident-stage.txt`).

## Files

`qwen4-base.log`, `qwen4-stage.log` (per-arm engine logs), `qwen4-base.json`, `qwen4-stage.json`,
`qwen4-pcie0.json`, `qwen4-pciedma.json` (arms from the split experiments), `ident-*.txt|json`,
`base-run*.json`, `stage-run.json`.

## The copy engine (`--pcie-mode dma`) — no win either

After the node-level trace showed the 11 ms/token `fetch_blobs_kernel` occupying the compute stream,
the obvious alternative was the copy engine: `--pcie-mode dma` stages the same blobs with
`cudaMemcpyAsync` on the copy stream before the group runs (`ExpertPlan::fetch` / `Verifier::fetch_dma`,
`src/core/verify.cpp:4407`). It was re-measured here, not inherited.

Interleaved ×2, fresh server per arm, 256-token chat, binary `44730e39…`, `--pcie-frac 0.25`:

| arm | decode ms/window | tok/s | GPU-reach wait | host plan | waitB | stages total |
|---|---:|---:|---:|---:|---:|---:|
| kernel (default) | **37.69 / 37.74** | 26.5 | 20.30 / 20.44 | 0.08 | 8.67+2.69 | 38.17 / 38.21 |
| `--pcie-mode dma` | 38.02 / 37.94 | 26.3 / 26.4 | 19.95 / 19.96 | **0.82** | 8.84+2.48 | 38.55 / 38.50 |

Moving the bytes off the SMs does save ~0.35 ms of GPU-reach wait, but it costs +0.74 ms of host
plan time (40 `cudaMemcpyAsync` calls per token), and **`waitB` does not move at all**: the wait for the
bytes is the same whichever engine moves them, because the 6.7 GB/s link is the wall and layer L+1's
experts are unknown until L's router has run, so the copy cannot be hidden inside the layer. `dma` also
rules out `STRATA_ADAPT_FETCH`, which is inert in the resident-RAM mode anyway. Default stays `auto`
(the in-graph copy kernel). The PCIe line is closed until the expert bytes themselves change.
