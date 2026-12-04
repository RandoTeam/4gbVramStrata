# Qwen4 Q3_K_XL — VRAM expert-distribution experiment (negative result), 2026-12-04

Goal: copy Gemma 4's approach (give the expert cache a real share of VRAM) to Qwen4
(`q4_lite`, UD-Q3_K_XL, 40 layers x 256 experts, blob 1.49-1.70 MB). No quant, no KV,
no precision change — only where experts are computed and how much VRAM their cache gets.

Binary: build-dev/strata-qwen4 (0.1.67). Card: RTX 3050 Laptop 4 GB (4096 MiB, ~3.7 GiB usable).
Prompts: `bench/speed/prompt.txt` (1917 tokens) and a fixed 28,415-token Russian prompt with a
needle; `reasoning_effort=off`; one run each, same session, same day.

| Variant | cache slots | per layer | free VRAM | prefill 1.9K | decode 1.9K | prefill 28K | decode 28K | cache hit 1.9K / 28K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| baseline (`--expert-cache 16`, no per-layer, `--prefill 512`) | 17 | 0.4 | 76 MiB | 397.7 | 23.7 | 476.3 | 22.2 | 2.1% / 1.9% |
| C: `--expert-cache 400 --expert-cache-per-layer --prefill 512` | 360 | 9 | 280 MiB | 199.8 | 24.2 | 226.4 | 20.2 | 29.6% / 11.3% |
| D: same, `--prefill 256` | 360 | 9 | 280 MiB | 209.9 | 25.7 | 238.3 | 22.2 | 29.4% / 10.9% |
| A: `--expert-cache 320 --expert-cache-per-layer --prefill 256` | — | — | — | start fails: GEMM scratch does not fit | | | | |
| B200: `--expert-cache 200 --prefill 256` | — | — | — | start fails: 20 MiB free, next buffer wants 32 MiB | | | | |
| B300: `--expert-cache 300 --prefill 256` | — | — | — | start fails: GEMM scratch does not fit | | | | |

Findings:
- The VRAM window is narrow: below ~0.5 GiB the prompt path cannot borrow and its own buffers
  do not fit; at 0.53 GiB it borrows 224 slots (0.34 GiB) and starts.
- In that regime the cache works as designed (hit 29.4% at 1.9K, predicted 21-30%) and decode
  gains +8% at 1.9K — but prefill falls 47-50% on both prompt lengths, and decode at 28K is flat.
- The 28K hit rate is 11%: the profile was built from a 1.9K English trace, the 28K prompt is
  Russian; at depth decode is GPU-bound, so the hit rate does not translate into speed anyway.

Verdict: rejected. The cost (half the prompt-read speed) is larger than the gain (+8% at short
context only). The daily config stays `strata-qwen4-35b-a3b-q3.json` (cache 16, prefill 512).

The real path to Gemma's distribution on this card is freeing VRAM without touching the prompt
buffers: the 640 MiB of BF16 hyper-connections (Q4_K in the GGUF) are the largest such block,
and the per-layer overhead is ROADMAP item 2.

Logs: `q3-vram-*.log` (engine), `srv-*.out` (server). Baseline rows are in
`strata-qwen4-35b-a3b-q3.log` at the same timestamps.
