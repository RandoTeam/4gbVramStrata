# All-4 Models Context Sweep (2026-12-02)

- **Git commit:** `63028f5dd`
- **Archive JSON:** [results.json](file:///home/ilia/Документы/OpenCode/4gbVramStrata/bench/results/archive/2026-12-02-all4-context-sweep/results.json)
- **Binaries (SHA-256):**
  - `build-dev/strata-fourgbvram`: `8d2b30e5a8a3b874cab9abe740fdd76268b024b8e60b3f6dbfa9e2f9a2b9c8bb` (`clover`, `gemma4`, `inkling`)
  - `build-dev/strata`: `331039fb1b1d581eb4356f316ed0eb400a4da416231c924079c5e24123f876cc` (`qwen38`)
  - `engine-fourgbvram/strata-fourgbvram` (frozen release binary): `c35a23c3aa37a7124123590ebdc9c1e2ac383aef267a0492dea162ec37162d53`
- **Host / Run Conditions:**
  - `cpu_governor`: `powersave`
  - Active desktop load during session (`loadavg`: `5.10` before Clover, `5.71` before Gemma 4, `5.47–6.56` before Inkling, `8.48` before Qwen3.8, `11.18` post-sweep; GPU idle before every model at `38 MiB` VRAM, `0%` util). Because `powersave` + desktop background processes competed for the 6C/12T CPU, short-context (`1.9K`) decode rates here sit below quiet `bench/baselines/REGISTRY.json` baselines and must be labeled accordingly.
  - Probe set per model: `chat_1_9k` (`bench/speed/prompt.txt`, cold), `chat_1_9k_warm` (`bench/speed/prompt.txt`, warm KV reuse), `ctx_4k`, `ctx_16k`, and `ctx_31k` / `ctx_30k` (`needle_3facts` filler with unique opener prefix so `prompt_reused = 0`).
  - All runs finished with `overflow_count = 0`.
  - Note on `segments`: Clover and Gemma 4 `ctx_4k` / `ctx_16k` / `ctx_31k` came from the initial pass before explicit `"reasoning_budget_tokens": 0` was passed in the request JSON, so config `"reasoning_budget_tokens": 4096` triggered `serve/server.py` 2-segment split (`seg=2`, weighted average reported alongside per-segment rates).
  - Note on `qwen38` `ctx_30k`: executed with `"reasoning_effort": "none"`, `"max_tokens": 96` to keep the Q2_0 sweep brief; output hit `finish_reason = "length"` mid-sentence right before printing the third fact (`SP-88213-K`), yielding `needles_any = 2/3`.

## Cross-Model Summary (Decode tok/s | Prefill tok/s)

| Model | Config & Engine | Startup (`ready_s`) | `~1.9K` cold | `~1.9K` warm | `4K` | `16K` | `30K–31K` | Quiet Ref (`REGISTRY.json`, `~1.9K` / `31K`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Clover-35B-A3B APEX-I-NANOPLUS` | `strata-clover-apex-i-nanoplus.json` (`strata-fourgbvram`, `--kv q8_0 --kv-policy hybrid --tail-skip 6 --no-graphs`) | `11.53 s` (`9.2 s` engine) | `32.58` / `491.2` | `38.54` / `16.9` (`1903` reused) | `33.09` / `685.7` | `32.65` / `875.5` | `30.39` / `869.4` | `38.2` (hybrid `1904`) / `32.8` (`31K`) |
| `Gemma 4 26B-A4B QAT-UD-Q4_K_XL` | `strata-gemma4-qat-ud-q4_k_xl.json` (`strata-fourgbvram`, `--draft-model mtp --kv-policy hybrid`) | `12.52 s` (`9.8 s` engine) | `27.38` / `416.6` | `28.26` / `10.5` (`1920` reused) | `22.83` / `573.5` | `21.59` / `706.2` | `11.74` / `423.2` | `39.4` cold / `35.2` warm (`1.9K`) / `10.2` (`31K` hybrid) |
| `Inkling 2 Mini UD-Q3_K_XL` | `strata-inkling-ud-q3_k_xl.json` (`strata-fourgbvram`, `--attn-requant q5_k --loop-bf16 --tail-skip 4 --kv fp8 --kv-policy hybrid`) | `12.05 s` (`9.4 s` engine) | `20.35` / `203.0` | `22.59` / `12.7` (`1980` reused) | `19.80` / `250.3` | `17.35` / `283.4` | `15.91` / `272.6` | `25.65` (`1981`) / `18.9` (`31K`) |
| `Qwen3.8-Flash-Next Q2_0` | `strata-qwen38-q2_0.json` (`strata`, `16.14 GiB` RAM pinned + GGUF file tier, `--kv q4_0`, `4096` VRAM KV window) | `33.05 s` (`20 s` RAM pin) | `7.66` / `167.4` | `10.11` / `17.7` (`1941` reused) | `6.30` / `164.4` | `7.02` / `194.0` | `5.41` / `198.2` | `10.4–10.6` (`1946`) / `9.4` (`17.5K`, `84.4%` page cache) |

## Per-Model Telemetry Details

### 1. Clover-35B-A3B APEX-I-NANOPLUS
- Loaded `897 of 10240` routed experts in VRAM (`0.9 GiB`), `6` CPU threads.
- **Zero host KV spill across all depths (`0 MiB` RAM up to `30,807` tokens).**

| Depth ID | Tokens (`reused+read`) | Seg | Prefill (`tok/s`, `ms`) | Decode (`tok/s`, `ms`) | Gen | Drafts | VRAM Hit | KV (`VRAM/RAM MiB`) | Needles | Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `chat_1_9k` | `1904` (`0+1904`) | `1` | `491.2` (`3876 ms`) | `32.58` (`3929 ms`) | `128` | `56/93` | `68.2%` | `44 / 0` | `—` | `7.82 s` |
| `chat_1_9k_warm` | `1904` (`1903+1`) | `1` | `16.9` (`59 ms`) | `38.54` (`3321 ms`) | `128` | `31/39` | `77.8%` | `44 / 0` | `—` | `3.39 s` |
| `ctx_4k` | `4116` (`0+4116`) | `2` | `685.7` (`6003 ms`) | `33.09` (`36.2 / 29.3`) | `162` | `44/75` | `61.4%` | `86 / 0` | `3/3` | `11.52 s` |
| `ctx_16k` | `16391` (`0+16391`) | `2` | `875.5` (`18721 ms`) | `32.65` (`38.3 / 27.2`) | `170` | `63/103` | `65.3%` | `214 / 0` | `3/3` | `25.05 s` |
| `ctx_31k` | `30807` (`0+30807`) | `2` | `869.4` (`35436 ms`) | `30.39` (`30.1 / 30.7`) | `173` | `34/68` | `68.5%` | `340 / 0` | `3/3` | `41.68 s` |

### 2. Gemma 4 26B-A4B QAT-UD-Q4_K_XL
- Loaded `162 of 3840` routed experts in VRAM (`0.5 GiB`), `6` CPU threads, with `--draft-model` (`mtp-gemma-4-26B-A4B-it-Q8_0.gguf`).
- Fits KV in VRAM through `16K` (`400/0 MiB`), then **spills `144 MiB` KV to RAM at `31K` (`496/144 MiB`)**, dropping decode from `21.59` -> `11.74 tok/s` and prefill from `706.2` -> `423.2 tok/s`.

| Depth ID | Tokens (`reused+read`) | Seg | Prefill (`tok/s`, `ms`) | Decode (`tok/s`, `ms`) | Gen | Drafts | VRAM Hit | KV (`VRAM/RAM MiB`) | Needles | Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `chat_1_9k` | `1921` (`0+1921`) | `1` | `416.6` (`4611 ms`) | `27.38` (`4675 ms`) | `128` | `98/106` | `48.3%` | `80 / 0` | `—` | `9.31 s` |
| `chat_1_9k_warm` | `1921` (`1920+1`) | `1` | `10.5` (`96 ms`) | `28.26` (`4530 ms`) | `128` | `85/98` | `57.1%` | `80 / 0` | `—` | `4.63 s` |
| `ctx_4k` | `4109` (`0+4109`) | `2` | `573.5` (`7165 ms`) | `22.83` (`21.7 / 26.5`) | `136` | `91/128` | `36.8%` | `160 / 0` | `3/3` | `14.73 s` |
| `ctx_16k` | `16386` (`0+16386`) | `2` | `706.2` (`23204 ms`) | `21.59` (`21.2 / 22.7`) | `135` | `94/120` | `42.9%` | `400 / 0` | `3/3` | `30.82 s` |
| `ctx_31k` | `30807` (`0+30807`) | `2` | `423.2` (`72790 ms`) | `11.74` (`11.6 / 12.2`) | `135` | `81/105` | `40.4%` | `496 / 144` | `3/3` | `85.99 s` |

### 3. Inkling 2 Mini UD-Q3_K_XL
- Loaded `334 of 3072` routed experts in VRAM (`1.3 GiB`), `6` CPU threads, `--kv fp8 --kv-policy hybrid`.
- **Zero host KV spill up to `31K` (`544/0 MiB`)** and smooth decode scaling (`20.35` -> `15.91 tok/s`).

| Depth ID | Tokens (`reused+read`) | Seg | Prefill (`tok/s`, `ms`) | Decode (`tok/s`, `ms`) | Gen | VRAM Hit | KV (`VRAM/RAM MiB`) | Needles | Wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `chat_1_9k` | `1981` (`0+1981`) | `1` | `203.0` (`9759 ms`) | `20.35` (`6290 ms`) | `128` | `79.7%` | `96 / 0` | `—` | `16.06 s` |
| `chat_1_9k_warm` | `1981` (`1980+1`) | `1` | `12.7` (`79 ms`) | `22.59` (`5665 ms`) | `128` | `86.5%` | `96 / 0` | `—` | `5.75 s` |
| `ctx_4k` | `4088` (`0+4088`) | `1` | `250.3` (`16335 ms`) | `19.80` (`10052 ms`) | `199` | `79.8%` | `160 / 0` | `3/3` | `26.40 s` |
| `ctx_16k` | `16400` (`0+16400`) | `1` | `283.4` (`57873 ms`) | `17.35` (`11702 ms`) | `203` | `76.2%` | `352 / 0` | `3/3` | `69.61 s` |
| `ctx_31k` | `30802` (`0+30802`) | `1` | `272.6` (`113014 ms`) | `15.91` (`12757 ms`) | `203` | `78.9%` | `544 / 0` | `3/3` | `126.00 s` |

### 4. Qwen3.8-Flash-Next Q2_0
- Engine `build-dev/strata`, `16.14 GiB` resident pinned experts (`12,346` of `31.34 GiB` outside VRAM) + remaining blobs read from the 2-shard GGUF file tier; `4096`-cell VRAM KV window (`--kv q4_0`), rest streamed from RAM.
- Cold file-tier decode spends `~50–64%` of generation time waiting on storage/page-cache fetches (`9.5–14.9 s`); warm chat with `84.7%` page-cache hit recovers to `10.11 tok/s`. At `30K` context (`29,991` tok), VRAM KV hit falls to `88.66%` (`380.1 MiB` RAM KV read) and VRAM expert hit falls to `8.6%`, yielding `5.41 tok/s`.

| Depth ID | Tokens (`reused+read`) | Effort / MaxTok | Prefill (`tok/s`) | Decode (`tok/s`) | Drafts | VRAM Hit | KV VRAM Hit / RAM Read | OS Read / Tok (`PageCache%`) | Needles (any / content) | Wall |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `chat_1_9k` | `1946` (`0+1946`) | `None / 128` | `167.4` | `7.66` | `18/27` | `9.7%` | `99.27%` / `25.1 MiB` | `289.92 MB/tok` (`0.0%`) | `—` | `28.34 s` |
| `chat_1_9k_warm` | `1946` (`1941+5`) | `None / 128` | `17.7` | `10.11` | `—` | `9.8%` | `99.62%` / `25.1 MiB` | `12.65 MB/tok` (`84.7%`) | `—` | `12.95 s` |
| `ctx_4k` | `4110` (`0+4110`) | `low / 160` | `164.4` | `6.30` | `45/57` | `11.1%` | `98.82%` / `51.5 MiB` | `213.69 MB/tok` (`24.6%`) | `3/3` / `2/3` (`length`) | `50.42 s` |
| `ctx_16k` | `16012` (`0+16012`) | `low / 160` | `194.0` | `7.02` | `36/55` | `11.0%` | `91.62%` / `380.6 MiB` | `497.38 MB/tok` (`12.4%`) | `3/3` / `1/3` (`length`) | `105.37 s` |
| `ctx_30k` | `29991` (`0+29991`) | `none / 96` | `198.2` | `5.41` | `18/51` | `8.6%` | `88.66%` / `380.1 MiB` | `1396.58 MB/tok` (`8.4%`) | `2/3` / `2/3` (`length` at `96`) | `169.15 s` |
