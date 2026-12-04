# 2026-12-02 Post-v0.1.67 Recovery & Verification Archive

**Hardware:** RTX 3050 Laptop 4 GB (`sm_86`), Ryzen 5 5500U (6C/12T), 30.7 GiB usable RAM, NVMe, Ubuntu 26.04, CUDA 13.3.  
**Frozen reference binary (`v0.1.67`):** `engine-fourgbvram/strata-fourgbvram` (`sha256: c35a23c3aa37a7124123590ebdc9c1e2ac383aef267a0492dea162ec37162d53`).  
**Method & incident post-mortem:** [docs/TESTING-METHODOLOGY.md](../../../../docs/TESTING-METHODOLOGY.md) · `.local/incidents/2026-12-02-stage1-2-postmortem.md`.

---

## 1. `Qwen3.8-Flash-Next Q2_0` (`build-dev/strata`, `strata-qwen38-q2_0.json`)

- **Baseline & `O_DIRECT` regression discovery:**
  - `qwen38_buffered_std.json`: buffered `page_cache` baseline on `build-dev/strata` (`5fad69ddb79689f3…`): `prompt.txt` (`1,946` tok) median **`127.2 tok/s`** prefill / **`10.5 tok/s`** decode (`144,940` major faults); `13,764`-token `needle_3facts` **`123.2 tok/s`** prefill / **`6.8 tok/s`** decode (`454,431` major faults, `117,622.6 MB` OS read, `3/3` needles, `0` KV overflow).
  - Global `STRATA_UNBUFFERED_LOAD=1` (`strata-qwen38-q2_0.log` Run `#24`) dropped OS page-cache hits to `0.0%` and amplified NVMe reads **4.9×** (`42.8 → 208.3 MB/tok`), collapsing Russian+HTML decode to **`5.4 tok/s`** -> reverted from `strata-qwen38-q2_0.json`.
- **Profile A/B & blended-profile rollback (`qwen38_profile_ab.json`, `qwen38_opt_pass1.json`):**
  - `qwen38_profile_ab.json`: `expert-profile-ru-code.bin` improved `ru_html` decode (`5.87 → 7.56 tok/s`) but hurt English `prompt.txt` (`9.37 → 8.44 tok/s`); unweighted `--keep-base-top 1024` blend in `qwen38_opt_pass1.json` regressed `prompt.txt` (`9.85 → 8.90` cold, `14.01 → 11.77 tok/s` warm) -> kept stock `data/expert-profile.bin`.
- **Verified Split-I/O configuration (`O_DIRECT` startup + 6-thread page touch + batched `O_DIRECT` prefill `pdirect_` + buffered `STRATA_IO_PREFETCH=1` decode):**
  - `qwen38_pdirect_fixed.json` (`prompt.txt`, `1,946` tok): ready in **`29.31 s`** (`complement_ready` `18 s`, `16.26 GiB` pinned RAM, `189/189` lend-region slots); prefill **`192.5 tok/s`** (`+51.3%` vs `127.2`, major faults `21,185`), decode **`10.11 tok/s`** (`p1` cold) / **`12.50 tok/s`** (`p2` warm).
  - `qwen38_opt_pass2.json` & `qwen38_opt_combo.json` (`ru_html_room.txt`, `875` tok, `1,007` gen): `STRATA_IO_PREFETCH=1` (`arm3_base_io1`) achieved **`119.7 tok/s`** prefill (`2.17×` vs `55.1`) and **`8.16 tok/s`** decode (`82,821.1 MB` OS read, `181,471` faults), beating `IO_PREFETCH=0` (`6.95 tok/s`, `244,948` faults), `RAM_ADAPT=16` (`7.64 tok/s`), and combo (`7.40 tok/s`).
  - `qwen38_needle_check.json` (`13,764`-tok `needle_3facts`, `32K` ctx): ready **`29.5 s`**, prefill **`225.5 tok/s`** (**`+83.0%`** vs `123.2`), decode **`7.47 tok/s`** (`39/64` drafts, `42,064` faults `-90.7%`), **`check_ok=True` (`3/3` needles)**, `0` KV overflow.

---

## 2. `strata-fourgbvram` (`Clover`, `Gemma 4`, `Inkling 2 Mini`)

- **Bell (`#593`) rollback (`fourgb_bell_parity.json`, `fourgb_opt_speed.json`):**
  - `clover_bell_nographs` (`32.8 / 34.5`) and `clover_bell_graphs` (`35.6 / 33.3`) dropped VRAM hits `-10 pp` (`56.1–66.4%` vs `66.4–76.5%`), and `gemma4_bell` (`25.15 / 30.64`) dropped VRAM hits `-18 to -24 pp` (`29.8–40.4%` vs `53.5–58.3%`) because `bells()` bypassed `vram_ahead()` and `AdaptivePcieSplit` -> cleanly reverted from `qwen35.*`, `gemma4.*`, `engine.cpp` (`fourgbvram_bell_test: ok`).
- **Clover 35B-A3B (`clover_gemma_rootcause_ab.json`, `final_clover_long_profile.json`, `final_clover_html_gate.json`):**
  - `clover_gemma_rootcause_ab.json` (`prompt.txt`, `1,904` tok, `powersave` governor): `clover_th6_def` `35.6 / 40.4 / 40.3` (median `40.3 tok/s`), `clover_th8` `41.5 / 40.5 / 39.5` (median `40.5 tok/s`), `clover_th6_noaff` **`40.1 / 40.3 / 41.5 tok/s`** (median **`40.3 tok/s`**, prefill **`498.1 tok/s`**). Disabling thread-1..5 pinning resolved calling-thread core contention.
  - `final_clover_long_profile.json` (`ru_html_room.txt`, `833` tok, `16,384` max): **`11,848` gen tokens**, `finish: "stop"`, prefill `458.4 tok/s`, decode **`38.13 tok/s`** (`tok_1500_11848: 38.27`), `KV 170/0 MiB`, `0` overflow. `final_clover_html_gate.json`: model JS syntax typo on line 196 (`SyntaxError`, not an engine/template issue).
- **Gemma 4 26B-A4B (`clover_gemma_rootcause_ab.json`, `final_gemma4_long_profile.json`, `final_gemma4_html_gate.json`):**
  - `clover_gemma_rootcause_ab.json` (`prompt.txt`): `th6` `25.9 / 33.4`, `th8` `29.6 / 31.1 tok/s`.
  - `final_gemma4_long_profile.json` (`ru_html_room.txt`, `848` tok, `16,384` max): **`8,959` gen tokens**, `finish: "stop"`, prefill `363.2 tok/s`, decode **`30.80 tok/s`** (`tok_1500_8959: 31.61`), drafts `5,755/7,388` (`77.9%`), `KV 240/0 MiB`, `0` overflow. `final_gemma4_html_gate.json`: **`ok: true`** (`1280×714` canvas, `69.09%` non-black center, `0` errors).
- **Inkling 2 Mini `UD-Q3_K_XL` (`fourgb_opt_speed.json`, `inkling_16k_host.json`, `inkling_16k_hybrid.json`, `final_inkling_long_profile.json`, `final_inkling_html_gate.json`):**
  - `fourgb_opt_speed.json` (reusable `load_pool_` / `load_q_` / `load_f_` in `upload_as(kGuessMat)`): load time **`16.4 s → 9.2 s`** (`ready_s` `17.65 → 10.44 s`), `prompt.txt` decode `21.87 / 24.58 → 23.26 / 24.98 tok/s`.
  - `15,323`-tok `needle_3facts` (`inkling_16k_host.json` vs `inkling_16k_hybrid.json`): `--kv-policy host` `11.41 tok/s` (`KV 96/192 MiB`) vs `--kv-policy hybrid` **`18.71 tok/s`** (**`+64.0%`**, `KV 288/0 MiB`), prefill `284.4 tok/s`, `check_ok=True` (`3/3` facts).
  - `final_inkling_long_profile.json` (`ru_html_room.txt`, `933` tok, recorded *prior* to the `InklingOutputParser.state` fix): prefill `184.0 tok/s`, decode **`21.04 tok/s`** across `16,351` tokens (`tok_1500_16351: 20.83`, `KV 352/0 MiB`, `0` overflow). Subsequent `InklingOutputParser.state` / `.buf` property aliasing in `serve/frontend.py` fixed false mid-answer `reasoning_budget_tokens` interruptions (`serve/test_inkling.py`: PASS).
