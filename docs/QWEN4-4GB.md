# Qwen4-35B-A3B on 4 GB: implementation map

Status: Phase 0/1 complete, Phase 2 tools + G1/G2 complete, the first real Q4_K_XL
generation done 2026-12-04, and setup integration (`--family qwen4`, UD-Q3_K_XL on a 4 GB
card) done 2026-12-05. This page is the working contract for adding Qwen4 without changing
the existing Qwen3.8 (`flash_next`) engine.

## 1. Decision: a second shape build, not a second source tree

The `strata` engine is parameterised by `kCompiledGeometry` and the configure-time
`-DSTRATA_GEOMETRY=<name>` switch (`cmake/strata_geometry.cmake`). Qwen4-35B-A3B is the
existing `qwen4exp` family at the `q4_lite` shape:

| Field | Qwen4-35B-A3B | `q4_lite.hpp` |
|---|---:|---:|
| hidden | 2048 | 2048 |
| trunk layers | 40 (+1 MTP) | 40 |
| heads Q/KV | 16 / 2 | 16 / 2 |
| GDN value heads | 32 | 32 |
| experts / top-k | 256 / 8 | 256 / 8 |
| expert FF | 512 | 512 |
| hyper-connection rank | 256 | 256 |

`q4_lite` compiles the 40-layer trunk. The extra MTP block (`blk.40`) is a runtime property
of the model file, not part of `kCompiledGeometry`; Phase 2 reads `nextn_predict_layers` and
keeps it out of the trunk. `q4_lite.n_mtp_layers` is currently 0 by design.

Therefore the implementation keeps one source tree and produces a separate artifact:

```
build-qwen4/strata            # configured with STRATA_GEOMETRY=q4_lite
build-dev/strata-qwen4        # copied, runnable
build-dev/strata              # untouched: flash_next / Qwen3.8
build-dev/strata-fourgbvram   # untouched: Clover, Gemma 4, Inkling 2 Mini, Hy-MT3
```

A source copy would duplicate more than a hundred files and make future donor syncs
(Strata/4gbVramStrata) impractical. The build/artifact split gives the same isolation without
a source fork.

## 2. Baseline and Phase 1 artifacts

Frozen before any Qwen4 code is added; the Phase 1 rows are the new artifact only.

| Artifact | SHA-256 | Notes |
|---|---|---|
| `engine-fourgbvram/strata-fourgbvram` | `c35a23c3aa37a7124123590ebdc9c1e2ac383aef267a0492dea162ec37162d53` | frozen `v0.1.67` release |
| `build-dev/strata-fourgbvram` | `354be8073969f4f855f957042cc201462fd3e8a74a1027453d3767c94f1c3498` | dev, 2026-12-03 |
| `build-dev/strata` | `e57b53e77c5f1fcf1fea0d4ebee586fa0d79a3ed2b3e36b58312a67de5570a43` | dev, `flash_next` / Qwen3.8 |
| `build-dev/strata --geometry` | `flash_next` | verified before and after the Qwen4 build |
| `build-dev/strata --version` | `0.1.67` | verified before and after the Qwen4 build |
| `build-dev/strata-qwen4` | `9046047242da8685bb187be7b280754b5171aecf448c44ab3e4b10f3cc144fb0` | Phase 1, `q4_lite` |
| `build-dev/strata-qwen4 --geometry` | `q4_lite` | Phase 1 acceptance |
| `build-dev/strata-qwen4 --version` | `0.1.67` | Phase 1 acceptance |
| `build-dev/strata` (Phase 2) | `005c7b5b19981e1ee9da4eef0af126759232f6395fe3f63ecdf688d7adf86ce9` | G1/G2 nextn patch, still `flash_next` |
| `build-dev/strata-qwen4` (Phase 2) | `f9f8ef6fa4d6052fce94beb6ad6e09287523131c49da66c22f1a5e08d26a5f58` | G1/G2 nextn patch, still `q4_lite` |

The regression firewall is the pair of the old hashes plus the Qwen3.8 speed and 22-prompt
quality rows in `bench/baselines/REGISTRY.json`. They are not rewritten by this work.
After the build, `build-dev/strata` still has `e57b53e7…` and `--geometry` still prints
`flash_next`; only `build-dev/strata-qwen4` is new.

Toolchain for the recorded Phase 1 build: nvcc `V13.3.73` (`/usr/local/cuda-13.3/bin/nvcc`),
GNU C++ `15.3.0`, CMake `4.4.3`, Ninja `1.13.2`, `CMAKE_BUILD_TYPE=Release`. The source
state is recorded by the `git diff` SHA-256 in `bench/baselines/QWEN4-PHASE0.json`; the
tree was dirty, so the HEAD commit alone is not a reproducible source pin.

`tools/build_qwen4.sh` asserts the acceptance values: copied binary hash equals
`build-qwen4/strata`, `--geometry` equals `q4_lite`, and `build-dev/strata` keeps its
pre-build hash. A wrong shape or a touched old binary fails the script.

## 2b. Target model pack

Primary: **`unsloth/Qwen4-35B-A3B-GGUF` @ `85a51187d937d87d799be9a10fa30732ee31432c`**,
quant **UD-Q4_K_XL**:

| Part | Bytes | Use |
|---|---:|---|
| `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | 24,719,106,144 | trunk/experts, `--native` |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | 11,520,258,240 | PLE table, `--ple-gguf` |
| `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` | 2,006,805,984 | drafter, `tools/mtp_qwen4_rt.py` |

`UD-Q4_K_XL` is the largest quant that leaves the 30.7 GiB host usable: ~24.7 GiB of
experts/dense plus the 11.5 GiB PLE table, with the PLE on SSD/mmap. `UD-IQ3_XXS` stays
the speed reference; `UD-Q5_K_XL` and above exceed the host once the PLE table is counted.

## 2c. First real run (smoke, not a benchmark)

`build-dev/strata-qwen4` (`f9f8ef6fa4d6052f…`, `q4_lite`), pack from the Q4_K_XL files above:

- `--resident-budget-gib 18`, `--ple-io direct`, `--prefill 256`, `--spec 2`, `--max-context 8192`.
- Prompt: ChatML `What is the capital of France?`, 14 tokens.
- Output decoded: `<think>The user is asking a simple factual question: "What is the capital of France?" The answer is Paris. I…`
- 8 generated tokens: **4.24 tok/s** decode, **18.13 tok/s** prefill, TTFT 21.2 s.
- 16.58 GiB of experts in RAM, 58 VRAM slots, 800 expert blobs read from the file.
- A 12 GiB resident run gave 3.99 tok/s decode / 11.6 tok/s prefill; 18 GiB is the better starting point.
- MTP (`mtp/rt`, `--mtp-hnorm stream --spec 4`) loads and runs, but accepted 0 of 21 drafts in the smoke run and decoded at 2.06 tok/s; the base path is the current baseline.

This proves load, PLE, native experts/trunk, tokenizer and generation. It is not a
benchmark: the engine was not quiet and the prompt is short. The separate Q3 quality
gate is recorded in [QUALITY-4GB.md](QUALITY-4GB.md); it does not turn this smoke run
into a speed result.

### 2d. Tuning probes (single 8-token runs, not publication numbers)

All rows use `build-dev/strata-qwen4` `f9f8ef6f…` (`q4_lite`), the UD-Q4_K_XL pack,
`--spec 2`, `--ple-io direct`, GPU 0, and 8 generated tokens. They predate the
prompt-helper fix in 2f; old and fixed binaries produced identical token ids, so
they remain comparable. Two prompts: the 14-token ChatML question, and a saved
1,893-token prompt (`/tmp/opencode/qwen4-prompt-1900.tokens`). These are exploratory:
one run per row, measured with the desktop running. Quiet interleaved runs and the
22-prompt gate are still pending.

| Run | Context | Resident / cache | Prompt | Prefill | Decode | Notes |
|---|---|---|---|---|---|---|
| 18 GiB, 8K | 8192 | 16.58 GiB / 58 slots, reserve 480 | 14 tok | 18.13 tok/s | 4.24 tok/s | TTFT 21.2 s; 800 file blobs |
| 18 GiB, 8K | 8192 | 18.00 GiB / 35 slots, reserve 480 | 1,893 tok | **264.6 tok/s** | **5.43 tok/s** | TTFT 29.3 s; 455 file blobs, 115 ms/round reading |
| 20 GiB, 8K | 8192 | 19.81 GiB pinned / 58 slots, reserve 480 | 14 tok | 21.33 tok/s | **12.94 tok/s** | TTFT 22.4 s; **0 file reads** |
| 18 GiB, 32K | 32768 | 18.00 GiB / 16 slots, reserve 240 | 1,893 tok | **269.3 tok/s** | 5.20 tok/s | TTFT 26.6 s; 463 file blobs, 117.5 ms/round |
| 20 GiB, 32K | 32768 | 19.89 GiB pinned / 19 slots, reserve 240 | 1,893 tok | 187.8 tok/s | **9.85 tok/s** | TTFT 31.3 s; **0 file reads** |
| 18 GiB, 32K | 32768 | 18.00 GiB / 16 slots, reserve 240 | 14 tok | 20.87 tok/s | 5.89 tok/s | TTFT 23.1 s |

The 32K rows use `--kv-resident 4096 --vram-reserve-mib 240 --lookup-max-t 4
--expert-cache 16 --prefill 512`; at 20 GiB the cache auto-enlarges 16 → 19 slots and
4096 of 32768 KV cells stay in VRAM, with 0.63 GiB of K/V in pinned RAM.

What the rows say:

- Pinning **all** experts (20 GiB, `STRATA_RESIDENT_HEADROOM_GIB=1.5`) removes the file
  tier and is the dominant win: 8K 4.24 → 12.94 tok/s, 32K 5.20 → 9.85 tok/s.
- The price is RAM for the prefill path. At 20 GiB only 2.2 GiB is free, so the default
  CPU prefill share is not armed: 32K prefill falls 269 → 188 tok/s. The 18 GiB shape
  keeps the CPU share (0.67–0.71) and reads the missing experts from files during decode.
- `--prefill auto` still picks 1024 and fails (prompt buffers need 150 MB, 46–148 MB
  free); `--prefill 512` works. This needs the cache-lending change, not a flag.
- Auto KV at 32K allocates 8192 cells and leaves the 51 MiB verify arena nowhere to go.
- The 8K/14-token row is not a 32K number, and none of these rows is a benchmark: use
  `bench/` with the fixed prompt and interleaved A/B before publishing.

### 2e. 32K window check (preliminary, 28.6K prompt)

One run per depth, same 20 GiB/32K settings as above, plus `--lookup-max-t 0
--suffix-draft 0`. `--stop-eos` was omitted in these runs, so generation continued
after the answer; retrieval is scored from the first line:

| Needle depth | Prompt tokens | Prefill | Decode | Answer |
|---:|---:|---:|---:|---|
| 0% | 28,651 | 155.9 tok/s (183.8 s) | 11.42 tok/s | `velvet-velvet-562` — found |
| 50% | 28,653 | 156.5 tok/s (183.1 s) | 11.78 tok/s | `saffron-harbor-923` — found |
| 100% | 28,651 | 156.5 tok/s (183.1 s) | 11.82 tok/s | `ember-harbor-196` — found |

This is the first evidence that the beginning, middle and end of the 32K window are
usable, not just that a short prompt fits a 32K allocation. It is still one run per
depth with the desktop running; the 22-prompt gate and quiet repeats are owed.

The 11.4–11.8 tok/s here is higher than the 9.85 tok/s in the 1.9K/32K row above.
The difference is the drafter setting: the 1.9K row had `--lookup-max-t 4`, this one
has lookup off, and the lookup rounds accepted 0 drafts. That makes the lookup
drafter a candidate for a quiet A/B rather than a default on this model.

### 2f. Shape audit and the prompt-helper fix

The q4_lite build was audited against the real GGUF metadata and the pack. The
geometry is correct: 2048 hidden, 40 trunk layers, 16/2 heads with head_dim 256,
32 GDN value heads, 256 experts top-8, FF 512, HC rank 256, indexer 4×128 top-k
2048. The pack's expert blobs match `native_fmt(..., 2048, 512, ...)` exactly, and
the CPU pool derives H/FF/NE from `kCompiledGeometry`. Basalt #1279's 2560-row
stride is not present.

One real leak was found and fixed: `src/prefill/kernels.cu`'s `split_q_kernel` and
`gate_attn_kernel` were written for Flash-Next's 24×256 and hardcoded it. In the
q4_lite build `gate_attn` is called on the prompt path (gdb confirmed T=14,
`ld16=0`), so it wrote `T*24*256` elements into a `T*16*256` buffer: a 4 KB/token
overrun past `m.attn_h` (2,048 `uint16_t`). The fix uses `kCompiledGeometry.n_head` / `head_dim`;
`flash_next` compiles to the same 24/256 constants.

Why the old kernel still produced the right text: 24×256 = 1.5 × 16×256 and the
Qf row is 2 × 16×256 = 8192, so the old 24-head linear walk aliases exactly onto
the correct 16-head sequence for the first 16×256 elements of each token. The
only difference was the tail overrun, which landed past `m.attn_h`. Old and fixed
binaries produced identical token ids on the 14-token prompt, the 1.9K prompt and
the 28.6K needle prompt; the fix removes the overrun without changing outputs.
`STRATA_QSA_FUSE_NR=0` (the `split_q` path) was identical for the same reason.

Audit results that are deliberately not changed yet:

| Item | State | Why it is not in this patch |
|---|---|---|
| G12 PLE EOS | compiled `248044`; file carries `qwen4exp.ple.eos_token_id=248044` | latent for a variant with another EOS; needs a `PleConsts` field and test |
| G15 router 256/8 | kernel exists, callers still gate on 512/10 | opt-in `--native-router` only; needs a parity test and a quiet A/B |
| optional geometry keys | `geometry_from_gguf` starts from `ModelGeometry{}`, so an omitted `expert_shared_feed_forward_length` is refused after the guard accepted it | current file carries every key; seeding from `kCompiledGeometry` is the fix |
| Q6_K head reservation | `generate.cpp` prices 176 B/256 weights (Q5_K), the file's head is Q6_K at 210 B/256 | startup loads the 398 MiB head; audit suspects ~65 MiB under-reserve in tight-VRAM walks |
| `native_flash_attn` / `qsa_pattn` | 12-head and G=12 opt-in paths | fail closed on q4_lite today; do not relax without G=8 kernels |
| serve dialect | `qwen4exp` still displays as Qwen3.8-Flash-Next | Phase 5 work; the CLI path is what these numbers use |

The step-down for `--prefill auto` already exists in `strata serve`
(`kStepChunks` 6144…512); it is the CLI `strata generate` path that stops at
1024. For engine probes use `--prefill 512`; for the server, the step-down should
take 1024 → 512 by itself.

## 2g. Setup (v0.1.68+)

`setup.py` now offers Qwen4-35B-A3B as `--family qwen4` and in the model menu after the Qwen3.6 entry.
The size recommendation uses both the RAM estimate and the VRAM floor: a 4 GB card is not offered
Q4/Q6/Q8, an 8 GB card with 32 GB of RAM gets Q4, a 12 GB / 40 GB PC Q6, a 24 GB / 48 GB PC Q8.
`--check` prints every size's verdict.

What setup does:

1. builds `engine-qwen4/strata` with `STRATA_GEOMETRY=q4_lite` (CMake, CUDA 13 or 12). The default
   `strata` (`flash_next`) and `strata-fourgbvram` are not reconfigured; `tools/build_qwen4.sh` remains the
   manual equivalent;
2. downloads the pinned Unsloth shards (`unsloth/Qwen4-35B-A3B-GGUF` at `742bc191…`) and checks their size
   and SHA-256;
3. writes the 40-layer trunk view from shard 1 with `tools/qwen4_split_gguf.py`;
4. packs it with `tools/iq_pack.py --compat-bf16` (the small non-native projections become BF16; the experts
   stay native in the GGUF). For UD-Q3_K_XL it copies the measured routing trace
   (`data/qwen4-expert-profile-trace.bin`); the larger sizes get `tools/make_profile.py --no-base --n-layer 40
   --n-expert 256`;
5. writes the tokenizer from shard 1 and the run config.

The config is the measured 4 GB fast path: `--expert-cache 400 --expert-cache-per-layer --prefill 512
--spec 2 --resident-budget-gib <RAM> --max-context <context> --kv-resident 4096 --ple-io direct`, with
`STRATA_HC_Q8=1` (Q8_0 is above the UD-Q3_K_XL source's Q4_K, so the file's precision is not lowered),
`STRATA_RESIDENT_HEADROOM_GIB=1.5`, `STRATA_IO_PREFETCH=1`, `STRATA_COLD_OVERLAP=4`,
`STRATA_PF_HC_REGION=1`, `STRATA_EMB_REUSE_ACCOUNT=1`, and `STRATA_TOOL_GUIDANCE=1` (the opt-in server
line that keeps a multi-step tool plan as separate calls). The cache, RAM budget and context scale with the
card; the 4 GB row is the measured one.

    ./setup.sh --family qwen4 --yes
    # or: ./setup.sh, then choose Qwen4-35B-A3B

| Size | Download | RAM estimate | VRAM before experts | On a 4 GB card |
|---|---:|---:|---:|---|
| UD-IQ2_XS | 24.5 GB | 16 GB | 3.4 GB | starts with a small cache |
| UD-Q2_K_XL | 27.7 GB | 20 GB | 3.5 GB | starts with a small cache |
| **UD-Q3_K_XL** | **30.9 GB** | **24 GB** | **3.8 GB** | **measured** (232 MiB free at 32K, 400 slots) |
| UD-IQ4_XS | 32.0 GB | 24 GB | 4.1 GB | no (needs 4.1 GB before experts) |
| UD-Q4_K_XL | 36.2 GB | 32 GB | 4.2 GB | no |
| UD-Q6_K_XL | 52.2 GB | 40 GB | 4.6 GB | no |
| UD-Q8_K_XL | 62.3 GB | 48 GB | 5.5 GB | no |

Q3 is measured here; the other rows are setup's estimates and are labelled `estimated` in the menu. Disk:
the two shards plus the trunk view (about shard 1's size) plus the pack, roughly **50 GB for Q3** and
**110 GB for Q8**. The measured fast path and the 22-prompt gate (21/22) are in
`bench/results/archive/2026-12-05-qwen4-lend-keep16/`; re-measure before publishing a release number.
The `tool_loop` plan is a near-tie: `STRATA_TOOL_GUIDANCE=1` raises it (12/12 on a fresh process) but does
not make it deterministic after a long gate (1/2; 8/12 with `--adapt-swaps 0`).

Not yet in the default setup:

- the MTP sidecar (`--mtp mtp/rt`) is not downloaded or packed; the config uses the measured `--spec 2`
  path. `tools/mtp_qwen4_rt.py` remains the manual route;
- images are not wired for Qwen4 in this fork (text only);
- HIP is not built (the q4_lite engine is CUDA-only so far); Windows is EXPERIMENTAL: the CMake build and
  the Python pack tools are cross-platform, but this model has not been measured there.

## 3. Build recipe (Phase 1)

`tools/build_qwen4.sh` configures and builds `build-qwen4` only:

```sh
./tools/build_qwen4.sh
# -> build-qwen4/strata
# -> build-dev/strata-qwen4
```

Equivalent manual command:

```sh
cmake -S . -B build-qwen4 -G Ninja \
  -DCMAKE_MAKE_PROGRAM="$PWD/.venv/bin/ninja" \
  -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_POLY=OFF \
  -DSTRATA_BUILD_TESTS=OFF \
  -DSTRATA_GEOMETRY=q4_lite \
  -DCMAKE_CUDA_ARCHITECTURES=86 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.3/bin/nvcc \
  -DSTRATA_Q6K_EXPERTS=ON \
  -DSTRATA_NATIVE_EXPERTS=ON \
  -DSTRATA_OWN_CPU_QUANT=ON
ninja -C build-qwen4 strata
cp build-qwen4/strata build-dev/strata-qwen4
```

Acceptance for Phase 1:

1. `build-dev/strata --geometry` still prints `flash_next` and its SHA-256 is unchanged.
2. `build-dev/strata-qwen4 --geometry` prints `q4_lite`.
3. Both binaries report the same version.
4. The old `build-dev/strata` is not rebuilt by the Qwen4 script.

## 4. Work phases

| Phase | Deliverable | Main donor references |
|---|---|---|
| 0 | baseline hashes, this page, roadmap line | — |
| 1 | `build-dev/strata-qwen4` from `q4_lite` | Strata shape-engine pattern |
| 2 | **tools + G1/G2 done 2026-12-04:** `nextn_predict_layers` for `qwen4exp`, fused-tensor splitter, `qwen4` tokenizer, MTP `blk.40` pack; real GGUF/sidecar still to load | Strata #7774, #7790, #7779, #7786, #7784 |
| 3 | parity: 128/128 greedy vs llama.cpp, PLE/MTP identity, splitter row parity | Strata #7774/#7790; Basalt #1263 as reference |
| 4 | shape kernels: QSA `G=8`, 16-head decode merge, router 256/8, HC-down; CPU/PCIe expert path | Strata #7795, #7796, #7812, #7817 |
| 5 | Qwen4 serve dialect, effort map, XML tools, config, Web UI | Strata #7782 |
| 6 | speed, 22-prompt gate, 131K needle, archive/HISTORY/BENCH, separate release | `docs/TESTING-METHODOLOGY.md` |

## 5. Files expected to change

Phase 2 contract for `nextn`:

- `kCompiledGeometry` is the **trunk only**: `q4_lite.n_layers = 40`, `n_mtp_layers = 0`.
- `qwen4exp.nextn_predict_layers` is a file property. The loader reads it, computes
  `trunk = block_count - nextn`, and does **not** compare `n_mtp_layers` against the
  compiled geometry. Both a raw 41-block Qwen4 GGUF and a 40-block trunk-view GGUF load;
  `blk.40` is consumed by the MTP packer, not by the trunk kernels.
- Consequently, remove `n_mtp_layers` from the compiled-vs-file mismatch check (or make it
  a runtime value), while keeping it in the layout for the MTP packer.

Phase 2 gap register (from the tree audit; exact source locations are in the audit log):

| # | Gap | Where | Fix | Order |
|---|---|---|---|---|
| G1 | `qwen4exp.nextn_predict_layers` not read; 41 blocks become 41 trunk layers | `family_layout.hpp`, `gguf_reader.hpp` | read optional key, subtract, refuse >1; remove `n_mtp_layers` from compiled mismatch | 2 |
| G2 | `attention.compress_ratios` checked against trunk `n_layers`, vendor may write 41 entries | `gguf_reader.hpp` | check length against `block_count`, validate trunk entries only | 2 |
| G3 | per-layer `attention.head_count` arrays refused for qwen4exp | `gguf_reader.hpp`, `family_layout.hpp` | reuse the qwen35 per-layer helper | 2 |
| G4 | `attn_qkv_gate` absent | canonical layout, `iq_pack.py` | split at `ssm_conv_channels` into `attn_qkv` + `attn_gate` | 1 (packer) |
| G5 | `ssm_beta_alpha` absent | canonical layout, `iq_pack.py` | slice at `ssm_v_heads` into `ssm_beta` + `ssm_alpha` | 1 (packer) |
| G6 | `hc_*_down_inject` absent | canonical layout, `iq_pack.py` | slice at `hc_lr` into `hc_*_down` + `hc_*_inject` | 1 (packer) |
| G8 | `iq_pack` counts `blk.40` as a 41st trunk layer | `tools/iq_pack.py` | exclude `l >= trunk_layers` from `native_experts.txt` | 1 (packer) |
| G9 | no in-file `blk.40` MTP packing | `tools/mtp_rt.py` | add `tools/mtp_qwen4_rt.py`; map `eh_proj`, `hc_head`, norms, 256-expert blobs | 1 (packer) |
| G11 | `qwen4` tokenizer pre missing | `tools/strata_tokenizer.py` | add `qwen4` + `ignore_merges`, round-trip/oracle test | 1 (tool) |
| G12 | PLE EOS is compile-time 248044 | `ngram.hpp`, `ngram.cpp`, `PleConsts` | read `ple.eos_token_id`, default 248044 for Flash-Next | 3 |
| G15 | main/MTP router 256/8 uses generic path | `layer.cpp`, `mtp.cpp`, `verify.cpp` | gated `native_router_topk` 256/8 branch | 4 |

Phase 2 implemented on 2026-12-04: G1, G2, G4, G5, G6, G8, G9, G11.
Still pending: G3 (no donor PR found), G12 (PLE EOS), G15 (router 256/8), and validation
on a real Qwen4 GGUF/sidecar.

Tool commands (the order the real pack takes):

```sh
python tools/qwen4_split_gguf.py --gguf Qwen4-...-00001-of-00002.gguf --out qwen4-trunk40.gguf
python tools/iq_pack.py --gguf qwen4-trunk40.gguf --out packs/qwen4-35b-a3b
python tools/mtp_qwen4_rt.py --gguf mtp-Qwen4-35B-A3B-Q8_0.gguf --out packs/qwen4-35b-a3b/mtp/rt
python tools/make_profile.py --no-base --n-layer 40 --n-expert 256 --out packs/qwen4-35b-a3b/expert-profile.bin
```

Use the original shard 1 as `--native` and the original shard 2 as `--ple-gguf`; the trunk view
is the dense/tensor source for `--native-dense-gguf`.

Validated in this phase: `tools.test_qwen4_split_gguf` (1/1), `tools.test_iq_pack` (24/24),
`tools.test_strata_tokenizer.Qwen4IgnoreMerges` (3/3), and `qwen4_nextn_test` in both the
`flash_next` and `q4_lite` builds. The real GGUF and MTP sidecar are still to be loaded.

Remaining order:

1. **G3, only if the real file needs it:** per-layer `attention.head_count` arrays;
   no donor PR found yet, so do not add it speculatively.
2. **G12:** PLE `eos_token_id` from metadata, default 248044 for Flash-Next.
3. **G15:** router 256/8 gated fast path, parity first.
4. **Serve dialect:** `serve/models.py`, `serve/server.py`, `serve/frontend.py`.
5. **Parity and release:** 128/128 greedy vs llama.cpp, PLE/MTP identity, 22-prompt gate.

Silent-failure risks to validate explicitly: `ssm_beta_alpha` beta/alpha order,
`hc_*_down_inject` orientation, `nextn.eh_proj` embedding/hidden split, wrong `qwen4`
pre-tokenizer, and PLE EOS. Validate with row/oracle parity, not by "it loads".

Phase 3/4 (only after the pack loads):

- `src/core/native_dense.cpp` / `include/strata/core/native_dense.hpp`: fused tensor views
  as the long-term alternative to the splitter.
- `src/core/layer.cpp`, `src/core/mtp.cpp`, `src/core/verify.cpp`, `src/prefill/prefill.cpp`:
  shape gates for 2048 / 40 / 16 heads / G=8 / router 256/8.
- `serve/frontend.py`, `serve/models.py`, `serve/server.py`: Qwen4 dialect and catalog.

## 6. Verification notes for the shape build

Phase 1 runs with `STRATA_BUILD_TESTS=OFF`; the acceptance is the build and the geometry
report. In a tests-enabled `build-qwen4-tests`, these tests are **shape-specific to
Flash-Next** and are expected to fail on `q4_lite`, so they are not regressions:
`gguf_geometry_test`, `model_family_test`, `ple_parity`, `s2_expert_grouped_parity`,
`gr_parity`, `prefill_expert_paths_bench`.

`qwen4_nextn_test` is shape-aware and passes in both builds: it reads 41 blocks / 40 trunk /
1 MTP, accepts 40- and 41-entry `compress_ratios`, and refuses 39 entries.

The shape-independent set that should pass on `q4_lite` includes `ple_iq4nl_dequant_test`,
`ple_reader_selftest`, `ple_reader_stress`, `ple_residency_test`, `native_dense_ple_key_test`,
`native_dense_price_test`, `native_dense_hc_default_test`, `native_dense_parity`,
`native_dense_types_parity`, `mtp_head_rule_test`, `coupled_draft_test`, `batch_rows_test`,
`q36_metadata_test`, `q36_hybrid_fit_test`, `q36_context_fit_test`, `q36_expert_info_test`,
`q36_prompt_route_test`, `qwen35_sampling_test`, `prefill_fused_iq_test`,
`prefill_fused_moe_test`, `prefill_fused_q36_test`, `native_moe_gated_test`, `gdn_parity`.

## 7. Firewall: do not break Qwen3.8 or the 4 GB engine

1. `flash_next.hpp` is not edited; new constants live only in `q4_lite` (or a later
   `q4_35b` alias).
2. New engine branches are gated by `g.family == Qwen4Exp && g.n_embd == 2048 &&
   g.n_layers == 40`, or by `if constexpr (kCompiledGeometry.n_embd == 2048)`.
3. Fused tensors are first handled by the packer, not by generic kernels.
4. `nextn_predict_layers` is additive: Qwen3.8 carries no such key, so its value stays 0.
5. The `qwen4` tokenizer is a new `pre` name; `qwen4exp`/`qwen35` tokenizers are unchanged.
6. `strata-fourgbvram` and its configs are not touched; Qwen4 belongs to the `strata`
   engine's `qwen4exp` path.
7. CI builds both geometries: `.github/workflows/backends.yml` job `geometry-compile`
   matrix `[flash_next, q4_lite]` builds the full `strata` executable for each and checks
   `--geometry`; the default `flash_next` build remains the shipped one.

## 8. Non-goals for the first implementation

- No source-tree copy.
- No change to `strata-fourgbvram`, Clover, Gemma 4, Inkling 2 Mini or Hy-MT3.
- No lossy KV/weight changes without explicit owner approval.
- No Blackwell-only optimizations (Basalt #1263, Strata #7813) in the sm_86 path.
- No performance work before 128/128 parity and the 22-prompt gate.
