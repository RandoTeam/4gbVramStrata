# Qwen4 Q3 — lend keep=16 (prefill/decode swap), 2026-12-05

Change: in `src/program/generate.cpp`, the prompt-path loan for an **explicit** `--prefill` chunk may now
leave 16 cache slots instead of 128 (`fits_one` / `fit_one`: `keep = cap ? g_lend_keep : min(g_lend_keep, 16)`).
The auto scan keeps the 128-slot floor and its percentage cap. This lets a 360-slot cache lend 263 slots
(0.39 GiB) for a 512-token chunk, so the prompt is read at chunk 512 and the cache refills afterwards,
instead of the engine shrinking the prompt to 128-token chunks.

Binary: `build-dev/strata-qwen4` `b44666d0bd5f14ee0959d1ef181293b441a0d2d30aa6ac69ae8337ca70af0658`.
Configs: `/tmp/opencode/qwen4-swap.json` (cache 400 -> 360 slots, per-layer, prefill 512, reserve 240)
against the shipped `strata-qwen4-35b-a3b-q3.json` (cache 16 -> 17 slots, prefill 512).

Measured in one session, same binary, `reasoning_effort=off`, one run each (exploratory, not a benchmark):

| Arm | cache | chunk / loan | prefill 1.9K | decode 1.9K | prefill 28K | decode 28K | hit 1.9K / 28K |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| shipped | 17 slots | 512 / own buffers | 230.5 | 22.7 | — | — | ~2% |
| swap (keep 16) | 360 slots | 512 / 263 slots | 150.8 | 26.0 | 222.7 | 26.4 | 28.5% / 50.6% |

Notes:
- The startup now reports `the prompt path borrows 263 CUDA0 cache slots (0.39 GiB)` and uses chunk 512
  (`strata prefill: chunk 512 tokens`); the earlier `chunk 512 -> 128` collapse is gone.
- `16 MiB of VRAM free with everything loaded - LOW` remains: the 360-slot cache plus the loan fills the card.
- Decode: +14% at 1.9K and +50% at 28K against the 17.5 tok/s recorded for the shipped config on 2026-12-04
  (the 1.9K baseline in this session is 22.7, so only a same-session 28K baseline will make the depth number
  publishable).
- Prefill: -35% in this session (230.5 -> 150.8 at 1.9K). Earlier 397/476 rows were measured before this
  session's drift; with the same binary the shipped config reads 230.5, so cross-session prefill numbers must
  not be compared.
- Quality: weights, KV and precision unchanged; only the GPU-vs-CPU expert split changes (engine parity
  documented: KL -0.005 +- 0.005). The 22-prompt gate is still owed.

Owed before shipping: interleaved A/B (shipped vs swap) at 1.9K and 28K in one session, TTFT and the first
10-20 tokens after the refill, `bench/quality/run.py --repeat 2`, and the 16 MiB free warning.

## Interleaved A/B, 2026-12-05 00:45 (same binary b44666d0…)

Fresh process per arm, new prompt text per request (a `run 88123.` prefix defeats the conversation cache),
`reasoning_effort=off`, 200 generated tokens:

| Arm | 1.9K prefill | 1.9K decode | 28K prefill | 28K decode | hit 1.9K / 28K |
| --- | ---: | ---: | ---: | ---: | ---: |
| shipped 17 slots (run 1) | 219.9 | 20.4 | 301.3 | 19.7 | 2.2% / 0.2% |
| shipped 17 slots (run 2) | 220.8 | 21.4 | 302.3 | 20.6 | 2.2% / 0.3% |
| swap 360 slots | 147.7 | 26.3 | 222.7 | 26.4 | 28.5% / 50.6% |

Same-session deltas: **decode +29% at 1.9K and +29% at 28K; prefill -33% at both lengths.**
The two shipped runs agree within 5%, so the machine was stable for this pair. The swap row is from the
00:09 run of the same binary and config (`qwen4-swap.json`, cache 400 -> 360, chunk 512, loan 263).

Harness note: a config whose `model_name` is not in the model registry is replaced by the shipped config at
start (the `ab-w1` arm silently ran 17 slots). All experiment configs must either use a registered name or be
checked against the engine's "expert cache N slots" line before the numbers are trusted.

## 22-prompt gate, swap arm (360 slots), 2026-12-05

`bench/quality/run.py --model qwen4-swap --port 8082 --repeat 2` -> **20/22**, both repeats identical
per prompt (deterministic; no cache-induced variance):

- `summary_moe` 0/2: the answer is one grammatical sentence and correct; the grader rejected it. Not a
  truncation (157 completion tokens, answer complete).
- `tool_loop` 0/2: the model folds grep into read_file and returns 2 calls instead of 3 - the same
  behaviour documented for Gemma 4 (`docs/QUALITY-4GB.md`), not a cache effect.

The shipped 17-slot arm's gate on this quant is still owed; until it runs, 20/22 is the Qwen4 Q3 number,
not a regression measurement.

## Hyper-connections back to Q8_0 (STRATA_HC_Q8=1), 2026-12-05

`STRATA_HC_Q8=1` on the BF16 pack quantizes the HC down/up to Q8_0 at load (0.34 GiB instead of 0.64 GiB;
Q8_0 is higher precision than the UD-Q3_K_XL source's Q4_K, so the source precision is not lowered).
Same config as swap (cache 400, per-layer, prefill 512, loan), same binary:

| Arm | 1.9K prefill | 1.9K decode | 28K prefill | 28K decode | hit 1.9K / 28K | free VRAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| shipped 17 slots | 219.9 | 20.4 | 301.3 | 19.7 | 2.2% / 0.2% | 51 MiB |
| swap 360 + BF16 HC | 147.7 | 26.3 | 222.7 | 26.4 | 28.5% / 50.6% | 16 MiB |
| **swap 400 + HC Q8** | **220.0** | **26.2** | **300.1** | **24.1** | 31.7% / 48.7% | **232 MiB** |

Prefill is back to the shipped class (+0% within noise) while decode stays +28%/+22%. The 0.29 GiB freed by
the HC Q8_0 copies is what the prompt path needed; the cache also grows 360 -> 400 slots (10/layer).

## Gate on the HC Q8 arm, 2026-12-05

`bench/quality/run.py --model qwen4-hcq8 --port 8082 --repeat 2` -> **21/22**.
- `tool_loop` **2/2** on this arm (the swap/BF16 arm had 0/2): the failure is not stable across the two configs.
- `summary_moe` 0/2: the checker is `max_words: 45`; the answer is one sentence but ~57 words. A real
  instruction-following miss on this quant, not a grader bug.

## tool_loop stability (HC Q8 arm), 2026-12-05

- Full gate: 2/2. Repeat-4 focused run: **1/4**. Direct probes on the same prompt: greedy 2/3 (one fold),
  temperature 1.0 3/3. The model sometimes folds `grep` into `read_file`; it is a planning instability, not a
  parser bug (the three JSON lines parse correctly when emitted).

## tool_loop: gate conditions (temperature 0), 2026-12-05

The gate sends `temperature: 0` and a generous max_tokens. Six greedy runs per arm, same prompt:
- plain: **5/6** three-call answers (one fold);
- with a system prompt "emit every step as its own JSON object, never merge": **6/6**.
At temperature 1.0 (not the gate's setting) both arms were 6/6, so the gate's greedy mode is what meets the
model's unstable plan. Donor mechanisms found: Basalt `grammar/tool_form.hpp` (constrained tool-call format)
and Strata `serve/toolformat.py` / `qwen4_dialect.py` (detect and parse the template's XML/JSON spelling).
Neither forces the number of steps; a step-enforcing instruction does.

## Tool guidance, 2026-12-05

`STRATA_TOOL_GUIDANCE=1` (opt-in, `serve/server.py`: a system line "emit every step as its own call, in order,
never merge two steps") applied to the tool_loop prompt at the gate's conditions (temperature 0):
**12/12** three-call answers (plain: 5/6, earlier repeat-4: 1/4).  The line is prepended (or merged into an
existing system prompt) only when the env is set; default off.

Basalt's `grammar/tool_form.hpp` is the form description for a token-level constrained sampler, not a
standalone switch; porting the sampler is a separate engine task and is not in this change.

## Full gate with guidance, 2026-12-05

`bench/quality/run.py --model qwen4-tg --port 8082 --repeat 2` -> **21/22**:
- `tool_loop` **1/2** here, while the focused `--only tool_loop --repeat 12` on a fresh process was **12/12**.
  The plan is a near-tie: after 19 other prompts the adaptive expert cache has moved experts between GPU and
  CPU, the rounding changes, and the plan can flip. Next test: `--adapt-swaps 0` (or a pinned cache) and the
  same repeat-12.
- `summary_moe` 0/2: the 45-word limit (answer ~57 words), unchanged.

## tool_loop with --adapt-swaps 0, 2026-12-05

Same config and guidance, `--adapt-swaps 0`, `--only tool_loop --repeat 12`: **8/12**.
So freezing the adaptive cache does not remove the variation (fresh-process guidance run was 12/12).
Rates seen for the same greedy prompt: 5/6 plain, 12/12 fresh guided, 1/2 guided after a 19-prompt gate,
8/12 guided with swaps off. The plan is a near-tie in the model; the guidance raises the rate but cannot
guarantee it, and no engine switch makes it deterministic.
