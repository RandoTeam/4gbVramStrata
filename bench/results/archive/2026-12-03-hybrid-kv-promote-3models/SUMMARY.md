# 3-Model Post-Fix Context Sweep: Hybrid KV Promotion (`2026-12-03`)

- **Git commit:** `63028f5dd` + uncommitted fix (`Engine::promote_host_kv()`, `Engine::end_read()`, `Engine::mind_card_vram()`, `max_kv_promote_bytes()`)
- **Archive JSON:** [results.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-03-hybrid-kv-promote-3models/results.json)
- **Previous baseline run (with Firefox open & pre-fix Gemma 4 31K host spill):** [2026-12-02-all4-context-sweep/SUMMARY.md](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-02-all4-context-sweep/SUMMARY.md)
- **Tested binary:** `build-dev/strata-fourgbvram` (`sha256: b18817ff354812b560f34ae9f1ba8db06235943288322cb456f1d4628de469c5`)
- **Host Conditions:**
  - `cpu_governor`: `powersave`
  - Firefox closed prior to benchmark; remaining desktop processes still active (`antigravity` renderer/gpu/server ~`133–145%` CPU total, `kwin_wayland` ~`14.5%`, `plasmashell` ~`13.1%`), yielding `loadavg = 2.90` (before Gemma 4), `4.79` (before Clover), `6.14` (before Inkling), `4.72` (post-sweep).
  - GPU idle before every model (`38 MiB` VRAM, `0%` util).
  - All requests sent with `"reasoning_budget_tokens": 0` (`segments = 1` across every depth), `max_tokens = 128` for `1.9K` chat probes, `max_tokens = 512` (`reasoning_effort = "low"`) for `4K`/`16K`/`31K` needle probes, and `overflow_count = 0` everywhere.

## Key Result: Gemma 4 `31K` KV Promotion Verified

- At `30,804` tokens, `take_prompt()` temporarily used VRAM for prompt/work buffers while `cover(30804)` grew KV (`192 MiB` spilled to host RAM).
- Right inside `Engine::end_read()`, after unmapping temporary prompt/stage buffers, `promote_host_kv()` copied and remapped all spilled pieces back into VRAM:
  - `strata-fourgbvram: --kv-policy hybrid: promoted 192 MiB of KV cache from RAM to VRAM (KV 640 MiB VRAM / 0 MiB RAM) in 79.5 ms`
  - `strata-fourgbvram: the expert cache 275 -> 240 experts (0.75 GiB) for the VRAM free now, 166 MiB left`
- Decode speed on `Gemma 4` at `31K` more than **doubled** (`11.74` -> **`23.69 tok/s`**, **`2.02x`**, `KV 640/0 MiB`), with all three needles intact in final visible content (`needles_content = 3/3`, `finish_reason = "stop"`).
- Immediate Turn-2 `4K` needle prompt (`ctx_31k_turn2_4k`, unique prompt) succeeded cleanly without OOM in `take_prompt()` (`30.17 tok/s`, `KV 640/0 MiB`, `3/3` in `content`, `finish_reason = "stop"`).

## Cross-Model Summary: BEFORE (`2026-12-02`) vs AFTER (`2026-12-03`) vs Quiet Reference

| Model | Depth | Tokens (`reused+read`) | BEFORE Dec / Pre | **AFTER Dec / Pre** | AFTER KV (`VRAM/RAM`) | AFTER Needles (`content/any`) | Quiet Ref [REGISTRY.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/baselines/REGISTRY.json) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma 4 26B** (`strata-gemma4-qat-ud-q4_k_xl.json`) | `chat_1_9k` | `1921` (`0+1921`) | `27.38` / `416.6` | **29.91** / `422.9` | `80 / 0 MiB` | `—` | `39.4` cold (`31.25` `v0.1.66`) |
| | `chat_1_9k_warm` | `1921` (`1920+1`) | `28.26` / `10.5` | **33.94** / `12.3` | `80 / 0 MiB` | `—` | `35.2` warm |
| | `ctx_4k` | `4106` (`0+4106`) | `22.83` / `573.5` | **30.09** / `583.2` | `160 / 0 MiB` | `3/3` / `3/3` (`stop`) | `—` |
| | `ctx_16k` | `16384` (`0+16384`) | `21.59` / `706.2` | **26.27** / `706.1` | `400 / 0 MiB` | `3/3` / `3/3` (`stop`) | `24.4` (`16K`) |
| | `ctx_31k` | `30804` (`0+30804`) | `11.74` / `423.2` (`496/144`) | **23.69** / `418.7` (**`2.02x`**) | **640 / 0 MiB** | `3/3` / `3/3` (`stop`) | `10.2` (`hybrid`) / `15.9` (`k8v5`) |
| | `ctx_31k_turn2_4k` | `4108` (`0+4108`) | `—` | **30.17** / `419.3` | **640 / 0 MiB** | `3/3` / `3/3` (`stop`) | No-OOM Turn-2 verification |
| **Clover 35B** (`strata-clover-apex-i-nanoplus.json`) | `chat_1_9k` | `1904` (`0+1904`) | `32.58` / `491.2` | **38.75** / `500.0` | `44 / 0 MiB` | `—` | `38.2` (`hybrid`) / `39.2` (`v0.1.66`) |
| | `chat_1_9k_warm` | `1904` (`1903+1`) | `38.54` / `16.9` | **43.97** / `18.7` | `44 / 0 MiB` | `—` | `—` |
| | `ctx_4k` | `4112` (`0+4112`) | `33.09` / `685.7` | **39.50** / `698.6` | `86 / 0 MiB` | `0/3` / `3/3` (`length` `512`) | `—` |
| | `ctx_16k` | `16388` (`0+16388`) | `32.65` / `875.5` | **37.69** / `873.9` | `214 / 0 MiB` | `2/3` / `3/3` (`length` `512`) | `36.8` (`16K`) |
| | `ctx_31k` | `30803` (`0+30803`) | `30.39` / `869.4` | **36.29** / `866.5` | `340 / 0 MiB` | `0/3` / `3/3` (`length` `512`) | `32.8` (`31K`) |
| **Inkling 2 Mini** (`strata-inkling-ud-q3_k_xl.json`) | `chat_1_9k` | `1981` (`0+1981`) | `20.35` / `203.0` | **21.96** / `209.6` | `96 / 0 MiB` | `—` | `25.65` (`1981`) |
| | `chat_1_9k_warm` | `1981` (`1980+1`) | `22.59` / `12.7` | **24.49** / `13.7` | `96 / 0 MiB` | `—` | `26.2` (`followup`) |
| | `ctx_4k` | `4088` (`0+4088`) | `19.80` / `250.3` | **21.06** / `255.0` | `160 / 0 MiB` | `3/3` / `3/3` (`stop`) | `—` |
| | `ctx_16k` | `16400` (`0+16400`) | `17.35` / `283.4` | **19.31** / `287.9` | `352 / 0 MiB` | `3/3` / `3/3` (`stop`) | `20.5` (`16K`) |
| | `ctx_31k` | `30802` (`0+30802`) | `15.91` / `272.6` | **17.30** / `273.6` | `544 / 0 MiB` | `3/3` / `3/3` (`stop`) | `18.9` (`31K`) |
