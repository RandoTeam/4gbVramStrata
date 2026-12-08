# Basalt Wave 2 — Dual-Engine Telemetry & Obsidian UI

Date: 2026-12-06. Tree: `5540d4c4c` + the `serve/` work described below (uncommitted at capture time).
Predecessor: Wave 1C (`bench/results/archive/2026-12-06-basalt-wave1c-tier-io/`).

## Scope

Wave 2 is a **`serve/`-only** wave: it gives the monitor one telemetry contract that both engine families
satisfy (`qwen4-native` and `fourgbvram`), and rebuilds the dashboard on an Obsidian token set.

**Wave 2 adds zero C++ speed-path changes.** `src/`, `engine-qwen4/`, `build-dev/` and `serve/web/monitor.js`
receive no edit from this wave — the `src/`, `include/` and `CMakeLists.txt` diffs present in the working tree
belong to the earlier kernel waves and are byte-identical before and after this work. Because no decode,
prefill, routing or cache behaviour changed, there is no new speed measurement to register:
**`bench/baselines/HISTORY.jsonl` and `docs/BENCH-4GB.md` are unchanged by Wave 2**, and no number in this
README is a speed claim. Nothing here is a quality claim either; the 22-prompt gate was not re-run.

Verification was two gates: a static + unit regression gate (`W2-2D-1`) and a dual-engine live HTTP smoke gate
(`W2-2D-2`).

## Delivered Files (`serve/`)

`git diff --stat -- serve/` at capture time:

```
 serve/server.py          |  69 ++++++-
 serve/telemetry.py       |  84 ++++++++-
 serve/web/app.css        |  32 +++-
 serve/web/app.js         | 467 +++++++++++++++++++++++++++++++++++++++++++++--
 serve/web/components.css |  58 ++++++
 serve/web/index.html     |  71 ++++++-
 serve/web/tokens.css     |  60 ++++--
 7 files changed, 793 insertions(+), 48 deletions(-)
```

`git status -s -- serve/` additionally lists two new, untracked files that the stat above does not count:

```
 M serve/server.py
 M serve/telemetry.py
 M serve/web/app.css
 M serve/web/app.js
 M serve/web/components.css
 M serve/web/index.html
 M serve/web/tokens.css
?? serve/test_tier_stats.py
?? serve/tier_stats.py
```

| File | State | What it carries |
| --- | --- | --- |
| `serve/tier_stats.py` | new (untracked) | Tier/VRAM/RAM/KV/routing/I/O derivation shared by both engine families |
| `serve/telemetry.py` | modified | Emits the unified shape; `null` for fields a family cannot supply |
| `serve/server.py` | modified | Serves the new payload; legacy endpoints kept |
| `serve/test_tier_stats.py` | new (untracked) | Unit tests for the derivation layer |
| `serve/web/tokens.css` | modified | Obsidian tokens |
| `serve/web/components.css` | modified | Component layer on those tokens |
| `serve/web/app.css` | modified | Layout/state styling |
| `serve/web/index.html` | modified | Markup for the telemetry panels |
| `serve/web/app.js` | modified | Renderer for the unified payload |

Preserved contract — the reason this wave is regression-safe:

- Legacy endpoints still answer: `/metrics`, `/v1/status`, and `/api-monitor` (**404 while the monitor is
  disabled**). Both live arms recorded `metrics_200: true` and `api_requests_404_when_off: true`.
- All **22 frozen DOM IDs** (the `cc-*` family and its siblings) are intact: both arms recorded
  `missing_ids: []`, and `html_200` / `app_js_200` / `tokens_css_200` were all `true`.
- `serve/web/monitor.js` is **not in the diff and not in `git status`** — untouched.

## Static & Unit Regression Gate (`W2-2D-1`)

Run after the final edit; every line below is the observed result.

| Check | Command | Result |
| --- | --- | --- |
| UI script syntax | `/home/<user>/.local/bin/node --check serve/web/app.js` | EXIT 0 |
| Monitor script syntax | `/home/<user>/.local/bin/node --check serve/web/monitor.js` | EXIT 0 |
| Name policy | `.venv/bin/python tools/brand_names.py --check` | `0 file(s)` — EXIT 0 |

Suites (all `unittest`, no GPU needed):

| Suite | Tests | Time | Failures | Errors | Skipped |
| --- | ---: | ---: | ---: | ---: | ---: |
| 9 suites: `serve.test_tier_stats`, `serve.test_monitor`, `serve.test_prometheus`, `serve.test_vram`, `serve.test_models`, `serve.test_frontend`, `serve.test_inkling`, `serve.test_laguna`, `serve.test_runconfig` | 144 | 29.141 s | 0 | 0 | 0 |
| `serve.test_server` | 359 | 109.995 s | 0 | 0 | 0 |
| **Combined** | **503/503 PASS** | | **0** | **0** | **0** |

## Dual-Engine Live HTTP Smoke Gate (`W2-2D-2`)

Two arms, one machine, one at a time on port 8080. Every value in this table is quoted from
`live-qwen4-q5.json` and `live-gemma4-q4.json` in this directory; `—` means the field is absent from the JSON,
and `null` means the field is literally `null` there.

| Evidence | Arm 1 — Qwen4 | Arm 2 — Gemma 4 |
| --- | --- | --- |
| Config | `strata-qwen4-ud-q5_k_xl-bf16.json` | `strata-gemma4-qat-ud-q4_k_xl.json` |
| Engine binary | `engine-qwen4/strata` | `build-dev/strata-fourgbvram` |
| Engine version | `0.1.68` | `0.1.68` |
| Model | `qwen4-35b-a3b-ud-q5_k_xl-bf16` | `gemma-4-26b-a4b-qat-ud-q4_k_xl` |
| Context | `131072` | `32768` |
| Boot time `startup_s` | **32.0 s** | **12.0 s** |
| Gate checks | **17/17 PASS** | **17/17 PASS** |
| `engine_family` | `qwen4-native` | `fourgbvram` |
| `missing_ids` | `[]` | `[]` |
| `api_requests_404_when_off` | `true` | `true` |
| `vram_parts_valid` / `ram_parts_valid` | `true` / `true` | `true` / `true` |
| `experts_present` / `kv_present` | `true` / `true` | `true` / `true` |
| `checks.routing_vram_pct` | `12.2` | `39.0` |

### `vram_parts` / `ram_parts` (bytes)

| Field | Arm 1 — Qwen4 | Arm 2 — Gemma 4 |
| --- | ---: | ---: |
| VRAM total | `4294967296` (4096.0 MiB) | `4294967296` (4096.0 MiB) |
| VRAM experts | `472488345` (450.6 MiB) | `536870912` (512.0 MiB) |
| VRAM kv | `83886080` (80.0 MiB) | `83886080` (80.0 MiB) |
| VRAM other | `3694224999` (3523.1 MiB) | `3497721856` (3335.7 MiB) |
| VRAM free | `44367872` (42.3 MiB) | `176488448` (168.3 MiB) |
| RAM total | `32943910912` (31418.0 MiB) | `32943910912` (31418.0 MiB) |
| RAM experts | `16653693747` (15882.2 MiB) | `13099650252` (12492.8 MiB) |
| RAM kv | `2684354560` (2560.0 MiB) | `0` |
| RAM other | `12113456333` (11552.3 MiB) | `10447545140` (9963.6 MiB) |
| RAM page_cache | `1492406272` (1423.3 MiB) | `9396715520` (8961.4 MiB) |
| RAM free | `0` | `0` |

Both arms satisfy `total = experts + kv + other + free`, and both report `free: 0` for RAM.

### Experts

| Field | Arm 1 — Qwen4 | Arm 2 — Gemma 4 |
| --- | ---: | ---: |
| VRAM slots | `200` | `166` |
| Total experts | `10240` | `3840` |
| VRAM | `450.6 MiB` | `512.0 MiB` |
| RAM count | `7073` | `3840` |
| RAM | `15882.2 MiB` | `12492.8 MiB` |
| RAM pinned | `15360.0 MiB` | `12492.8 MiB` |
| Outside VRAM | `22579.2 MiB` | `12492.8 MiB` |
| SSD count | `2967` | `0` |
| SSD | `6697.0 MiB` | `0.0 MiB` |

Gemma 4 is fully resident in pinned host RAM (no SSD tier); Qwen4 keeps 2967 experts on SSD.

### KV cache

| Field | Arm 1 — Qwen4 | Arm 2 — Gemma 4 |
| --- | --- | --- |
| `dtype` | `fp16` | `null` |
| `resident_cells` | `4096` | `null` |
| `total_cells` | `131072` | `null` |
| VRAM | `80.0 MiB` | `80.0 MiB` |
| RAM | `2560.0 MiB` | `0.0 MiB` |
| `kv_vram_estimated` | `true` | `false` |
| `vram_hit_pct` | `95.99` | `null` |
| `ram_read_mib` | `0.4` | `null` |

The Qwen4 arm's own log line confirms the same figure: `KV streaming: 95.99% of 2740 block reads hit VRAM,
0.4 MiB read from RAM`.

### Routing

| Field | Arm 1 — Qwen4 | Arm 2 — Gemma 4 |
| --- | ---: | ---: |
| VRAM % | `12.2` | `39.0` |
| PCIe % | `11.6` | `0.0` |
| RAM % | `71.9` | `61.0` |
| SSD % | `4.3` | `0.0` |
| Routed | `5760` | `11520` |
| Hits | `702` | `4497` |
| Lookups | `5093` | `11520` |
| Offloaded | `667` | `0` |
| `file_blobs` | `251` | `0` |
| `ram_blobs` | `4652` | `0` |
| `ram_misses` | `4140` | `7023` |
| `ssd_misses` | `251` | `0` |
| `file_mb` | `373.5` | `0.0` |
| `hit_rate` | `0.138` | `0.39` |

Percentages sum to 100.0 on both arms. Qwen4 is four-tier (VRAM / PCIe / RAM / SSD); Gemma 4 is two-tier
(VRAM / RAM) and therefore reports `pcie_pct: 0.0`, `ssd_pct: 0.0`, `offloaded: 0`.

### I/O

| Field | Arm 1 — Qwen4 | Arm 2 — Gemma 4 |
| --- | ---: | ---: |
| `vram_ram_swaps` | `47` | `473` |
| `file_blob_reads` | `1241` | `null` |
| `os_read_mb` | `22503.2` | `null` |
| `major_faults` | `11074` | `null` |
| `expert_read_mb` | `3399.3` | `null` |
| `page_cache_hit_mb` | `1422.9` | `null` |
| `page_cache_miss_mb` | `1504.8` | `null` |
| `prefetch_read_ahead` | `122` | `null` |
| `prefetch_mb` | `330.8` | `null` |
| `prefetch_used` | `25` | `null` |
| `decode_wait_ms` | `3187.9` | `null` |
| `decode_wait_fetches` | `1707` | `null` |
| `decode_gate` | `closed` | `null` |
| `cpu_experts_ms_tok` | `null` | `51.9` |
| `router_wait_ms_tok` | `null` | `13.3` |

This is the split the unified shape exists for: the SSD-tier family fills the disk/prefetch/decode-gate
fields and `null`s the CPU-expert timings; `fourgbvram` does the opposite.

### Engram, drafts, logs

| Field | Arm 1 — Qwen4 | Arm 2 — Gemma 4 |
| --- | ---: | ---: |
| `engram.rows` | `160003584` | `null` |
| `engram.probe_rps` | `50337.0` | `null` |
| Drafts accepted / offered | `1 / 2` (`50.0` %) | `11 / 18` (`61.1` %) |
| Suffix windows / accepted / offered | `1 / 1 / 2` | `null / null / null` |
| `/api/logs` count | `50` | `8` |
| `/api/logs` next | `94` | `9` |
| `/api/logs` warnings | `8` | `0` |
| `last_request.decode_tok_s` | `14.2` | `24.7` |

Engram is a Qwen4-only tier and is correctly `null` on Gemma 4, as is the suffix drafter. Log warnings are
expected on the Qwen4 arm only because it exercises the SSD prefetch/decode-gate path, which logs at `warn`.

Host line (identical for both arms, from `hardware_static`): `NVIDIA GeForce RTX 3050 Laptop GPU`,
`AMD Ryzen 5 5500U with Radeon Graphics`, `cores: 6`, `threads: 12`, driver `615.71.09`, CUDA `13.4`.

## Usage

Launch the server from the repository root and open the dashboard at `http://127.0.0.1:8080/`:

```bash
.venv/bin/python serve/server.py --engine strata --config strata-qwen4-ud-q5_k_xl-bf16.json --port 8080
# Gemma 4, Clover, Inkling: same command with their own config, served by build-dev/strata-fourgbvram
.venv/bin/python serve/server.py --engine strata --config strata-gemma4-qat-ud-q4_k_xl.json --port 8080
```

- Qwen4 configs load through `engine-qwen4/strata`; `strata-fourgbvram` configs (Gemma 4, Clover, Inkling)
  load through `build-dev/strata-fourgbvram`. The `engine_family` field above (`qwen4-native` vs
  `fourgbvram`) is how the dashboard knows which panels to populate and which to show as unavailable.
- The `strata-*.json` run configs are git-ignored; a fresh clone gets them from `./setup.sh`.
- Start one model at a time — every config uses port 8080 and the same 4 GB card.
- Ctrl+C (or SIGTERM) stops the engine with the server. After a `SIGKILL`, remove the orphan with
  `pkill -f engine-qwen4/strata` (Qwen4) or `pkill -f engine-fourgbvram/strata-fourgbvram` before restarting.
- `/metrics`, `/v1/status` and `/api-monitor` are unchanged; `/api-monitor` stays a 404 until the monitor is
  enabled in the config.
