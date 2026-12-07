# Gemma 4 26B-A4B — Verified Basalt Baseline (2026-12-07)

## Scope and provenance

This report freezes the supplied archived measurements; it makes no new benchmark or speed claim. Model: Gemma 4 26B-A4B QAT-UD-Q4_K_XL with MTP drafter file `mtp-gemma-4-26B-A4B-it-Q8_0.gguf`; local engine version in the recorded Issue #27 service status: 0.1.68. Machine: NVIDIA GeForce RTX 3050 Laptop GPU, 4096 MiB, `sm_86`; Ryzen 5 5500U (6 cores / 12 threads per project environment). The run used `cpu_governor=powersave`, six engine CPU threads, seed 42 for deterministic comparisons, and `worktree_dirty=true`.

- Capture timestamp: `2026-12-07T18:47:57+0300`; source revision: `5540d4c4c`.
- Executable: `/home/ilia/Документы/OpenCode/4gbVramStrata/build-dev/strata-fourgbvram`; full SHA-256: `05a6a1e2913224457e5925366614fcb64e05fdec525468a0a9a633e119c840cb` (HISTORY convention stores prefix `05a6a1e291322445`).
- Pre-run: load average `2.95`, available RAM `20431 MiB`; GPU `38 MiB used / 3785 MiB free / 4096 MiB total`, `42 C`, utilization `0%`.
- Post-run: load average `8.24`, available RAM `20771 MiB`; GPU `38 MiB used / 3785 MiB free`, `48 C`.
- All measured session runs report `overflow_count=0`; baseline KV remained FP16. No weight-precision change was made as part of this freeze.

## Session 1 — Basalt multi-topic run and allocation ledger

Engine ready in `13.62` s, context 32768, hybrid KV policy, grammar enabled, six CPU threads. The run log reports 3,840 experts, 166 routed expert slots at load (0.5 GiB), 12.2 GiB pinned host expert memory, and 118 MiB VRAM free at shutdown. Per-request results and both exact output digests:

| Run | temp | max tokens | prompt/completion | wall s | TTFT s | finish | prefill tok/s | decode tok/s | drafts accepted/offered | KV VRAM/RAM MiB | overflow | answer SHA-256 | full-output SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prompt_1.9k_thinking_cold | 0.0 | 2048 | 1921/1197 | 44.578 | 4.6395 | stop | 431.9 | 29.8 | 834/1065 | 80/0 | 0 | 0aa4e9532c72fb330fc7e743608228456412e6f0f4315ffd2382dfede821e7fa | 8eaeaae143de622830034ad84f0ba0dfac89aca9e9cc5202bd2a0cd90591e9f0 |
| prompt_1.9k_thinking_warm | 0.0 | 2048 | 1921/1490 | 52.268 | 0.2316 | stop | 10.2 | 28.6 | 996/1224 | 80/0 | 0 | cd5513dd63c996a6ca03b95ad99e1ff31e7e3f6a87dbccbd88c30fdb8cd93afb | a15fc6438813ca7a3ccf6a0ddb8fc5852af8b7d2763eaee4a0241bd0f59e3078 |
| conv_cold | 0.6 | 512 | 39/512 | 19.198 | 1.1928 | length | 36.8 | 28.2 | 311/433 | 80/0 | 0 | 2c71bcf798bdc28d8033a4f197fde72af807d7a342b1d51e4f9e5fae747bf831 | 8be51c6aeffb1fc8b0655f1e65a92de6b55c25d3ddbb912513352738b759af6c |
| conv_warm | 0.6 | 512 | 39/512 | 18.268 | 0.1622 | length | 15.9 | 28.1 | 294/424 | 80/0 | 0 | 592258f102514a07748de7983c8a66abfb8054bcde2407ddb43dc0c2b576f650 | 56dafc68a8e2d8ac248e3327c307d10dd7d941bfed3dad0c829cf0f2a26d8f3d |
| struct_cold | 0.0 | 512 | 99/512 | 17.947 | 1.4084 | length | 74.5 | 30.8 | 376/385 | 80/0 | 0 | 28b4c8e96ab0420cf709c36ba48ddf1500f33a069c572e441d82c538ddd20930 | b64f4e170809dfbd7b462995fc2421970ad8faf7ce674f0a65837f05c1227bf9 |
| struct_warm | 0.0 | 512 | 99/512 | 14.507 | 0.1507 | length | 16.1 | 35.5 | 367/371 | 80/0 | 0 | 28b4c8e96ab0420cf709c36ba48ddf1500f33a069c572e441d82c538ddd20930 | b64f4e170809dfbd7b462995fc2421970ad8faf7ce674f0a65837f05c1227bf9 |
| prose_cold | 0.6 | 512 | 20/512 | 20.934 | 0.9467 | length | 22.7 | 25.5 | 273/454 | 80/0 | 0 | 3085555f7bcd7df5bf2a44fe116262a728e360f1b7910c382724951b30a357ff | 06c002d93c1c29be51edb6259aaf733d9632bb48459a5f1daf3489bad1cf03e6 |
| prose_warm | 0.6 | 512 | 20/512 | 19.035 | 0.2071 | length | 16.3 | 27.0 | 275/467 | 80/0 | 0 | 0128656269c6d81fbf313f0adfe5746472651a26d1a313d2d4b0e4f6c8e0d2b6 | f595e47746d41e131ae958aa59ec2f3d3be8177ec501929391f2b61667b217b2 |
| code_cold | 0.0 | 512 | 36/512 | 18.182 | 1.5219 | length | 26.3 | 30.5 | 344/425 | 80/0 | 0 | 24a8e1b8c9100a411c0a44957bb48362ddcf9dac7378f4154ed86fb731a3625d | 329f299ee5745cea32ceff5661c65689bcdb4ab5736ccfc3e3af56312dde5738 |
| code_warm | 0.0 | 512 | 36/512 | 14.586 | 0.2163 | length | 16.5 | 35.3 | 346/398 | 80/0 | 0 | 13781beb8be327efd5ce461ce73468774d2916d5f42dd2f5e081ad6fe32e6da1 | 06d3a509c19423d46b49d69399d604209e242ee13b45fff2b8e8144742010574 |
| grammar_cold | 0.0 | 768 | 39/768 | 29.431 | — | length | 37.7 | 27.1 | 480/654 | 80/0 | 0 | 4b116e335417b02b3d6100cebd6f7d0f9bdff3adb3b7c20dceec481fc06c3e57 | 851ee84c31cd5b3fe2c2c8a35e4902cbff4f815d21b4749bcc29908705f5bd28 |
| grammar_warm | 0.0 | 768 | 39/768 | 27.36 | — | length | 16.5 | 28.1 | 485/664 | 80/0 | 0 | d910626f8267e065c1f97f0053cc67c8e6149cdb5e2a6878e00b24d2e8dfdcde | 37fb88f28a973a4ddc320925a500302ab6ca54d65aa496e7fefded2477a36637 |
| prompt_1.9k_nothink_cold | 0.0 | 256 | 1918/92 | 7.879 | 4.4237 | stop | 449.8 | 25.6 | 60/78 | 80/0 | 0 | 65cce3365a22995e1d3d9e768eb414d6df8af69f14f22ab3bf623ef83c154cf9 | 1a7ac032425bf80653084fc3e7dae7c51bad85625c246b750a4505e7ab65485f |
| prompt_1.9k_nothink_warm | 0.0 | 256 | 1918/92 | 3.355 | 0.2302 | stop | 9.1 | 28.4 | 60/80 | 80/0 | 0 | 65cce3365a22995e1d3d9e768eb414d6df8af69f14f22ab3bf623ef83c154cf9 | 1a7ac032425bf80653084fc3e7dae7c51bad85625c246b750a4505e7ab65485f |

SHA-256s for greedy (temperature 0) answers and full outputs:

| Run | answer SHA-256 | full-output SHA-256 |
| --- | --- | --- |
| prompt_1.9k_thinking_cold | 0aa4e9532c72fb330fc7e743608228456412e6f0f4315ffd2382dfede821e7fa | 8eaeaae143de622830034ad84f0ba0dfac89aca9e9cc5202bd2a0cd90591e9f0 |
| prompt_1.9k_thinking_warm | cd5513dd63c996a6ca03b95ad99e1ff31e7e3f6a87dbccbd88c30fdb8cd93afb | a15fc6438813ca7a3ccf6a0ddb8fc5852af8b7d2763eaee4a0241bd0f59e3078 |
| struct_cold | 28b4c8e96ab0420cf709c36ba48ddf1500f33a069c572e441d82c538ddd20930 | b64f4e170809dfbd7b462995fc2421970ad8faf7ce674f0a65837f05c1227bf9 |
| struct_warm | 28b4c8e96ab0420cf709c36ba48ddf1500f33a069c572e441d82c538ddd20930 | b64f4e170809dfbd7b462995fc2421970ad8faf7ce674f0a65837f05c1227bf9 |
| code_cold | 24a8e1b8c9100a411c0a44957bb48362ddcf9dac7378f4154ed86fb731a3625d | 329f299ee5745cea32ceff5661c65689bcdb4ab5736ccfc3e3af56312dde5738 |
| code_warm | 13781beb8be327efd5ce461ce73468774d2916d5f42dd2f5e081ad6fe32e6da1 | 06d3a509c19423d46b49d69399d604209e242ee13b45fff2b8e8144742010574 |
| grammar_cold | 4b116e335417b02b3d6100cebd6f7d0f9bdff3adb3b7c20dceec481fc06c3e57 | 851ee84c31cd5b3fe2c2c8a35e4902cbff4f815d21b4749bcc29908705f5bd28 |
| grammar_warm | d910626f8267e065c1f97f0053cc67c8e6149cdb5e2a6878e00b24d2e8dfdcde | 37fb88f28a973a4ddc320925a500302ab6ca54d65aa496e7fefded2477a36637 |
| prompt_1.9k_nothink_cold | 65cce3365a22995e1d3d9e768eb414d6df8af69f14f22ab3bf623ef83c154cf9 | 1a7ac032425bf80653084fc3e7dae7c51bad85625c246b750a4505e7ab65485f |
| prompt_1.9k_nothink_warm | 65cce3365a22995e1d3d9e768eb414d6df8af69f14f22ab3bf623ef83c154cf9 | 1a7ac032425bf80653084fc3e7dae7c51bad85625c246b750a4505e7ab65485f |

Cold-vs-warm greedy answer digest changes are observed for `prompt_1.9k_thinking` (cold `0aa4e9532c72fb330fc7e743608228456412e6f0f4315ffd2382dfede821e7fa`; warm `cd5513dd63c996a6ca03b95ad99e1ff31e7e3f6a87dbccbd88c30fdb8cd93afb`), `code` (cold `24a8e1b8c9100a411c0a44957bb48362ddcf9dac7378f4154ed86fb731a3625d`; warm `13781beb8be327efd5ce461ce73468774d2916d5f42dd2f5e081ad6fe32e6da1`), and `grammar` (cold `4b116e335417b02b3d6100cebd6f7d0f9bdff3adb3b7c20dceec481fc06c3e57`; warm `d910626f8267e065c1f97f0053cc67c8e6149cdb5e2a6878e00b24d2e8dfdcde`). Both grammar runs ended with `finish_reason=length` at `max_tokens=768`; that is a length-capped observation, not a completed-answer claim. Other multi-topic runs and their temp/finish status and hashes are fully tabulated above.

### `STRATA_VRAM_DUMP=1` ledger

Raw engine line:

```text
strata-fourgbvram: STRATA_VRAM_DUMP: main_dense_mib=1322.8 draft_dense_mib=297.3 dense_total_mib=1620.1 scratch_few_mib=10.1 prompt_map_mib=624.0 prompt_mapped_mib=624.0 two_scratch=1 prompt_lends=1 work_map_mib=0.0 stage_narrow_mib=128.0 stage_wide_mib=408.4 stage_bytes_mib=128.0 kv_vram_mib=80.0 kv_host_mib=0.0 arena_initial_mib=532.0 exp_at_mib=529.7 cached_experts=166 total_experts=3840 free_mib=230.3 total_mib=3821.9
```

The dump reported `total_mib=3821.9`, `free_mib=230.3` (occupied arithmetic `3591.6 MiB`). For a non-overlapping named-allocation estimate, count `dense_total_mib` once (already includes main+drafters), `scratch_few_mib`, `prompt_mapped_mib` once (`prompt_map_mib` is the same mapping), `work_map_mib`, active `stage_bytes_mib`, `kv_vram_mib`, and current expert footprint `exp_at_mib`:

| Named allocation (MiB) | Reported | Ledger treatment |
| --- | --- | --- |
| Dense: main 1322.8 + draft 297.3 = total | 1620.1 | count dense_total once; do not add draft again |
| Few/scratch | 10.1 | count |
| Prompt mapping | 624.0 | count once; prompt_map is duplicate field |
| Work mapping | 0.0 | count |
| Active stage bytes | 128.0 | count active bytes; narrow/wide are capacities |
| FP16 KV in VRAM | 80.0 | count |
| Current expert footprint exp_at | 529.7 | count; arena_initial is capacity, not additive |
| Named categories subtotal | 2991.9 | derived sum |
| Occupied total − free | 3591.6 | derived from rounded dump fields |
| Unclassified CUDA/driver residual | 599.7 | occupied minus named subtotal; not attributed |

`arena_initial_mib=532.0` and `exp_at_mib=529.7` are capacity/current measurements, not additive buckets. `stage_narrow_mib=128.0` and `stage_wide_mib=408.4` describe stage capacities; the active bytes are `stage_bytes_mib=128.0`. Residual includes allocations not separated by this dump (for example CUDA context/driver/library workspaces and allocator reserve) and dump rounding/omissions. It is explicitly **unclassified**, not asserted to be any one source. Ledger arithmetic is an interpretation of this time-specific dump, not a byte-perfect reconciliation to another time's device sample.

## Session 2 — FP16 context-window three-needle sweep

Ready in `12.55` s, context 32768, hybrid policy. Every sweep request reported zero overflow and all three needles found. The 31K request triggered a logged RAM-to-VRAM KV promotion of **216 MiB in 130.5 ms**, ending at 640 MiB VRAM / 0 MiB RAM KV.

| Run | prompt tokens | completion | prefill tok/s | decode tok/s | KV VRAM/RAM MiB | overflow | needles | answer SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| ctx_4k | 4104 | 34 | 603.7 | 24.2 | 160/0 | 0 | 3/3 | 4cb65c22d9fc2113af1f97177d7280c7b0f5f599630632d1444107b837c99cef |
| ctx_8k | 8189 | 34 | 721.3 | 31.1 | 240/0 | 0 | 3/3 | 91edd1431301856daeb6174f0f4619f27be944ac427baf9dab8c28462b24b193 |
| ctx_16k | 16383 | 37 | 765.9 | 30.3 | 400/0 | 0 | 3/3 | 25d7e4e9fc87fd7607ec444363d7c393b70757383eaa608420670f93a473eaaf |
| ctx_31k | 30813 | 37 | 659.4 | 21.9 | 640/0 | 0 | 3/3 | 76fe113cbfd0f8ea15c1939c598dce5c7a123e3e05341721195bd7be9d006750 |
| ctx_31k_turn2_4k | 4110 | 40 | 556.2 | 23.5 | 160/0 | 0 | 3/3 | 293b0624c3148ca1161a79d6ec29129bff0f80a192d98f2cb606feacdfc974b9 |

The `31k_turn2_4k` row is the second request after the 31K turn; it is recorded separately as `31K->4K` and still reports `3/3` needles on the saved test. The complete run log reports `0 of 63599 prompt tokens were not read again`, no parked/pushed conversations, and 110 MiB free at engine end.

## Sessions 3 and 4 — Issue #27 diagnostic, 7.8K prompt

Both are seeded greedy requests for the same 7,821-token diagnostic prompt, 37 completion tokens, and 3/3 needles. They returned identical answer and full-output SHA-256s; both accepted 27 of 31 draft proposals. This single paired diagnostic is not evidence of a meaningful speed difference.

| Session | mode | prompt tokens | completion | prefill tok/s | decode tok/s | VRAM expert slots | drafts | answer SHA-256 | full-output SHA-256 | needles |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| s3_issue27_hybrid | --kv-policy hybrid | 7821 | 37 | 715.0 | 26.1 | 166 | 27/31 | ff95cd370cd587c2cf7f3a5b9e9d33ace3287adc1b51a029876220a2550730f8 | 86275e1a14c529b76f7980268384e43674715f98fbec253996c396d97584cdc8 | 3/3 |
| s4_issue27_whole | --kv-whole | 7821 | 37 | 717.6 | 26.4 | 141 | 27/31 | ff95cd370cd587c2cf7f3a5b9e9d33ace3287adc1b51a029876220a2550730f8 | 86275e1a14c529b76f7980268384e43674715f98fbec253996c396d97584cdc8 | 3/3 |

- Hybrid telemetry: 160 MiB KV VRAM / 0 MiB KV RAM, 53.1% expert VRAM hit rate (5,990/11,280), 470 swaps, CPU experts 28.7 ms/token, router wait 232.8 ms/token.
- Whole-policy telemetry: 51.6% expert VRAM hit rate (5,818/11,280), 441 swaps, CPU experts 28.6 ms/token, router wait 232.8 ms/token. KV telemetry is not populated for this arm; do not infer a KV byte count from null fields.
- The displayed decode rates are 26.1 versus 26.4 tok/s; prefill 715.0 versus 717.6 tok/s. No gain is claimed from this one run.
- Paired B2 audit interpretation: `fdec_f16` may alter floating-point reduction order and MTP choices from the 4,096-position threshold, but this paired test has identical 27/31 proposal counts and exact answer digest; it does not demonstrate a mismatch or corruption. Hybrid promotion/demotion and expert shrink/refill are plausible transition costs requiring event/byte/timing instrumentation. These sessions do not isolate such transitions, so no cause is assigned.

## Session 5 — Quality gate

The archived gate artifact is `gemma4-quality-gate.json`; results metadata records return code `1`, `passed=21/22` and `passed_any=21`. Required case details: `tool_loop 0/2`; `needle_3facts 2/2`. This is a **21/22** gate, not a full pass. No speed/quality improvement is claimed.

## Basalt v0.7.1-only lossless `sm_86` roadmap (B1–B4 synthesis)

These are source-audit candidates, not measured gains. Keep `--kv fp16`, model and drafter weight precision unchanged; use same-binary/same-prompt comparisons and quality checks before any performance statement.

- **Bounded placement and FP16 KV budget (B1/B2):** explicit reservation, minimum free floor, settled segment-sized expert lend/reclaim, stable homes, and per-transition telemetry. Measure free-memory samples, allocations, resize bytes/time, slot counts, and matched cold/long-context runs; do not infer slot causality from start/end alone.
- **FDEC / hybrid stability (B2):** compare identical seeds with FDEC on/off and hybrid/whole FP16 KV; log KV promotion/demotion, cache shrink/refill, synchronization, and free-memory samples. Introduce hysteresis only after observing oscillation. The current runs do not establish corruption or an optimization win.
- **Long FULL prefill attention (B3):** evaluate the PDL-free Ampere FP16 online-softmax `mma.sync`/`cp.async` mechanism for 512-dimension FULL attention beyond the local long-context fused-path guard. Profile fixed 4K/16K/31K prefills; verify numerical/output behavior and the 22-prompt gate. Gain unmeasured.
- **Staging and router prefill (B3):** validate double-buffer staging overlap only if traces show transfer stalls; test multi-token router x-register activation reuse only on a shape-matched non-PDL branch. Compare copy/compute overlap, router time, selected experts, and end-to-end prefill. Gain unmeasured.
- **Adaptive speculative work (B3):** evaluate host-side cost learning and suffix continuation while preserving current model/drafter precision. Measure accepted verifier tokens/s, draft/verify time, memory, and repeatability; retain only verified outputs. Gain unmeasured.
- **Exact CPU expert rows and scheduling (B4):** evaluate a Q4_0 × quantized-activation multi-token row path only for `nt >= 2`, with 0-ULP row-level parity and unchanged rounding/accumulation; profile worker count, CPU overlap, doorbell and merge wait before tuning. No single-token decode gain is inferred.
- **Graph construction (B3):** measure instantiate/replay counts first; optimize only demonstrated repeated graph construction, preserving the existing low-memory eager fallback and validating long-prompt OOM/error behavior.

**Blackwell/Hopper exclusions:** do not recommend or count TMA, W4A4/NVFP4 tensor cores, PDL, thread-block clusters, or `mid_chain` for this `sm_86` target. No lossy KV mode or model/drafter weight downgrade is proposed. All audit-derived candidates remain unverified until measured on this machine.

## Reproduction/evidence boundary

This report transcribes the archived `results.json`, quality gate, and four session engine logs at `bench/results/archive/2026-12-07-gemma4-basalt-baseline/`, and synthesizes only the four supplied Basalt v0.7.1 audits. The run used a dirty worktree as recorded; this freeze does not claim that current uncommitted source is clean. Source-level audit premises are distinguished from measured session results; absent metrics remain absent rather than imputed.
