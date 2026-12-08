# v0.2.0 Release Benchmarks — Active 4 GB Models (`2026-12-09`)

- **Machine & envelope:** NVIDIA GeForce RTX 3050 Laptop 4 GB (`sm_86`, `60 W`), AMD Ryzen 5 5500U (6C/12T, `performance` CPU governor), 30 GiB RAM, Ubuntu 26.04, CUDA 13.3, quiet hardware before each run (`38 MiB` VRAM, `0%` GPU util).
- **Workload:** Saved Russian historical narrative prompt (`prompt_history_ru.txt`, `4,057` tokens on Gemma 4 / `4,117` tokens on Qwen4), HTTP streaming `/v1/chat/completions`, `131K` context (`--max-context 131072`), `max_tokens=6000`, `reasoning_budget_tokens=4096`.
- **Note:** Measured in the `60 W` GPU / `performance` CPU envelope; do not mix directly with `40 W` / `powersave` rows.

| Model | Engine & Config | Prefill | Decode Ramp (`early → warmed` / `avg`) | Generated / Drafts | Overflow |
| --- | --- | ---: | --- | --- | ---: |
| **Gemma 4 26B-A4B QAT-UD-Q4_K_XL** | `strata-fourgbvram` `v0.2.0` (`326da5e2…`), `131K`, lossless `FP16` KV, `--kv-policy hybrid`, MTP `Q8_0`, CPU vision | **`687.3 tok/s`** (`5.90 s`) | **`29.8 → 38.6 tok/s`** (`avg 34.15 tok/s`, Monitor peak `49.0`) | `4,815` (`stop`), `2804/4486` | `0` |
| **Qwen4-35B-A3B GSQ-RCO IQ3_XXS + BF16** | `engine-qwen4/strata` `v0.2.0` `q4_lite` (`7883d5e1…`), `131K`, `--expert-cache 280`, `--prefill 512` (`256` chunk), `--spec 4` host-RAM MTP, `--mtp-q4 head`, CPU vision | **`313.6 tok/s`** (`13.13 s`) | **`31.4 → 37.3 tok/s`** (`seg-2 34.9`, `avg 33.07 tok/s`, Monitor peak `45.6`) | `5,982` (`length`), `3293/4191` | `0` |
| **Qwen4-35B-A3B UD-Q3_K_XL + BF16** | `engine-qwen4/strata` `v0.2.0` `q4_lite` (`7883d5e1…`), `131K`, `--expert-cache 240`, `--prefill 512` (`256` chunk), `--spec 4` host-RAM MTP, `--mtp-q4 head`, CPU vision | **`195.1 tok/s`** (`21.10 s`) | **`22.2 → 36.4 tok/s`** (`seg-2 34.0`, `avg 30.67 tok/s`, Monitor peak `44.5`) | `5,983` (`length`), `3414/4858` | `0` |
