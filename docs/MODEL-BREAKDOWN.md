# Model size and tier breakdown (2026-12-05)

Units: file and GGUF tensor sizes are decimal **GB** (1e9 bytes); runtime allocations are **GiB**
(1024^3), as the engine logs them. Every number below is read from the installed file, its GGUF
header, its pack, or the engine log named beside it. Anything not installed is marked.

## Master table

| Model | File(s) on disk | Routed experts | Dense trunk | Output head | Token emb | Other | Runtime hot set |
|---|---:|---:|---:|---:|---:|---:|---|
| Qwen4-35B-A3B UD-Q4_K_XL | 36.239 GB (2 shards) + 2.007 GB MTP sidecar | 21.391 GB (trunk) + 0.554 GB MTP | 1.844 GB | 0.417 GB Q6_K | 0.286 GB IQ4_NL | PLE 11.520 GB + 0.042 GB; shared 0.134 GB; MTP 0.594 GB | 18 slots = 0.03 GiB, 2.5–4.3% |
| Clover-35B-A3B APEX-I-NANOPLUS | 12.557 GB | 10.805 GB | 0.967 GB | 0.417 GB Q6_K | 0.286 GB Q4_K | shared 0.071 GB | 896/10,240 = 0.9 GiB, 78.1% |
| Gemma 4 26B-A4B QAT-UD-Q4_K_XL | 14.249 GB + 0.462 GB MTP | 12.846 GB | 0.972 GB | tied: 0.415 GB token emb | 0.415 GB Q4_0 | output_norm 11 KB | 166/3,840 = 0.5 GiB, 59.1% |
| Inkling 2 Mini UD-Q3_K_XL | 13.632 GB | 12.199 GB | 0.784 GB | 0.318 GB Q5_K | 0.318 GB Q5_K | — | 333/3,072 = 1.3 GiB, 85.2% |
| Qwen3.8-Flash-Next Q2_0 | **model files missing**; pack 1.486 GB dense + 33.974 GB experts | 33.974 GB (pack) | 1.486 GB (pack) | not measurable | not measurable | — | 213–235 slots = 0.27–0.30 GiB, 1.3–1.4% |
| Hy-MT3 30B-A3B Q4_K_M | **model missing**; pack 4.4 MB only | not measurable | not measurable | not measurable | not measurable | — | not runnable |

The Qwen4 numbers use `qwen4-trunk40.gguf` for the trunk; the original shard 1 is 24.719 GB and
contains `blk.40` (MTP) as well. The PLE table is shard 2, 11.520 GB.

The setup's 4 GB default is **UD-Q3_K_XL**, not the Q4_K_XL below: shard 1 is 19.361 GB, the PLE
shard 11.520 GB, the trunk view 18.874 GB, and the pack is about 0.9 GB without the MTP sidecar.
Its measured split is 16.141 GB of routed experts and 2.72 GB of dense weights. The Q4_K_XL table
below remains the measurement of the 32 GB-card pack; the old 2.7 GB pack figure includes
`mtp/rt` (2.007 GB), which the setup does not install by default.

## Qwen4-35B-A3B UD-Q4_K_XL

| Part | Bytes | GB | Notes |
|---|---:|---:|---|
| Routed experts, 40 trunk layers | 21,390,950,400 | 21.391 | 256 experts/layer, blob 1,900,544 B; gate/up Q4_K, down Q5_K |
| Dense trunk (attention, GDN, router, HC, norms) | 1,843,892,736 | 1.844 | 40 layers |
| Output head | 417,177,600 | 0.417 | Q6_K, VRAM-resident |
| Token embedding | 286,064,640 | 0.286 | IQ4_NL, mapped host |
| Shared expert | 134,021,120 | 0.134 | 40 layers |
| PLE per-layer small tensors | 42,106,880 | 0.042 | `blk.*.ple_*` |
| PLE table | 11,520,258,048 | 11.520 | IQ4_NL, shard 2 |
| MTP block `blk.40` (in shard 1) | 593,886,208 | 0.594 | 0.554 experts + 0.031 dense + 0.009 nextn |
| **Original shard 1 + PLE** | **36,239,364,384** | **36.239** | the 36.2 GB row in 4gbVramStrata's table |

Pack (`packs/qwen4-35b-a3b`, 2.7 GB): `dense.bin` 0.810 GB, `mtp/rt` 2.007 GB, tokenizer ~9.1 MB,
profiles/traces ~0.2 MB. The pack does not copy the experts; `native_experts.txt` points into the GGUF.

MTP sidecar (`mtp/rt`): `dense.bin` 1.148 GB of which `token_embd` 0.540 GB + `output` 0.540 GB
(duplicates of the main model), `experts.bin` 0.856 GB Q8_0. The actual MTP block already in shard 1
is 0.594 GB. The sidecar is **not loaded** in the current runs.

### Runtime at 32K, 20 GiB resident, trace profile

| Tier | What | Size |
|---|---|---:|
| GPU | NativeDense single slab | 1,423.75 MiB |
| GPU | Q6_K output head | 397.9 MiB |
| GPU | KV: 4,096 of 32,768 cells × 10 QSA layers | ~80 MiB |
| GPU | Expert cache: 18 slots | ~37 MiB |
| GPU | Verify window + graphs | 43.5 MiB + graphs |
| GPU | Prompt path own 512-token buffers | allocated per prefill |
| GPU | cuBLAS workspace + CUDA context | remainder |
| **GPU total** | `nvidia-smi` during decode | **3,746 MiB used, 77 MiB free** |
| RAM | Pinned expert complement | 19.89 GiB (18–19 GiB page-locked) |
| RAM/SSD | PLE table | 11.52 GB mmap/page cache |
| SSD | Model | 36.239 GB |
| SSD | Expert file tier at 20 GiB | 0 blobs; all 19.89 GiB fit |
| SSD | Expert file tier at 18 GiB, trace profile | 203 blobs / 425 MB per 32 tokens |
| SSD | Expert file tier at 18 GiB, old profile | 1,936 blobs / 4,085 MB per 32 tokens |

Hot zone (trace profile built from a 1.9K routing trace):

| Top pairs | Share of routed expert uses |
|---:|---:|
| 19 | 4.27% |
| 58 | 10.81% |
| 100 | 16.86% |
| 500 | 51.72% |
| 1,000 | 72.50% |

Old profile: top 19 = 0.14%, top 58 = 0.60%. The old profile ranked `(layer, expert 0)` first.

## Clover-35B-A3B APEX-I-NANOPLUS

| Part | Bytes | GB |
|---|---:|---:|
| Routed experts | 10,804,527,104 | 10.805 |
| Dense trunk | 967,489,280 | 0.967 |
| Output head Q6_K | 417,185,792 | 0.417 |
| Token embedding Q4_K | 286,064,640 | 0.286 |
| Shared expert | 71,106,560 | 0.071 |
| **File** | **12,557,370,304** | **12.557** |

Runtime (32K, `--kv q8_0 --kv-policy hybrid --tail-skip 6 --no-graphs`):

- 896 of 10,240 experts in VRAM = 0.9 GiB; 9,993 outside in 10.2 GiB pinned RAM.
- VRAM expert hit 78.1% (3,010,615/3,853,001); CPU experts 7.3 ms/tok; router wait 7.8 ms/tok.
- KV: 44 MiB at 1.9K, 340 MiB at 31K, 0 MiB in RAM (the hybrid policy keeps it in VRAM).
- Conversation cache 3,840 MiB; 6 CPU threads; decode 36.96 tok/s at 31K.

## Gemma 4 26B-A4B QAT-UD-Q4_K_XL

| Part | Bytes | GB |
|---|---:|---:|
| Routed experts (128/layer, 30 layers) | 12,846,366,720 | 12.846 |
| Dense trunk | 971,608,184 | 0.972 |
| Token embedding Q4_0 (tied output head) | 415,236,096 | 0.415 |
| Output norm | 11,264 | 0.000 |
| MTP drafter Q8_0 (separate file) | 461,785,600 | 0.462 |
| **File** | **14,249,047,104** | **14.249** |

There is no separate `output.weight`: Gemma 4 ties the output head to `token_embd`.

Runtime (32K, fp16 KV, hybrid, MTP):

- 166 of 3,840 experts in VRAM = 0.5 GiB; 3,840 outside in 12.2 GiB pinned RAM.
- VRAM expert hit 59.1% (755,162/1,278,816); CPU 16.5 ms/tok; router 4.8 ms/tok.
- KV: 80 MiB at 1.9K, 640 MiB at 31K, 0 MiB in RAM.
- Decode 37.1 tok/s at 31K; drafts accepted 2,941/3,724 in the logged run.

## Inkling 2 Mini UD-Q3_K_XL

| Part | Bytes | GB |
|---|---:|---:|
| Routed experts (128/layer, 24 layers) | 12,198,739,968 | 12.199 |
| Dense trunk | 784,206,080 | 0.784 |
| Output head Q5_K | 318,431,232 | 0.318 |
| Token embedding Q5_K | 318,422,016 | 0.318 |
| **File** | **13,631,779,296** | **13.632** |

Runtime (32K, `--kv fp8 --kv-policy hybrid --tail-skip 4 --attn-requant q5_k --loop-bf16`):

- 333 of 3,072 experts in VRAM = 1.3 GiB; 3,072 outside in 11.6 GiB pinned RAM.
- VRAM expert hit 85.2% (4,824,007/5,661,977); CPU 13.0 ms/tok; router 0.1 ms/tok.
- KV: 96 MiB at 1.9K, 544 MiB at 31K, 0 MiB in RAM.
- Decode 16.53 tok/s at 31K.

## Qwen3.8-Flash-Next Q2_0

**The model GGUF files are not present** under
`models/qwen3.8-flash-next-Q2_0/`; only the pack and tokenizer exist. The selector should mark it
unavailable until the shards are restored.

Pack data:

| Part | Bytes | GB |
|---|---:|---:|
| `dense.bin` | 1,485,606,400 | 1.486 |
| `native_experts.txt` total (512 experts/layer) | 33,973,862,400 | 33.974 |
| Profiles | 196,632 ×2 | small |

Old runtime log (model present at the time): 14.69 GiB of experts in RAM; GPU expert hit 1.3–1.4%;
17.5–18.2% of routed experts over PCIe; 897,616 expert blobs read from files, 1.10 TB read; KV
streaming 99.9% of block reads hit VRAM; 32K decode 9.0–9.3 tok/s, prefill 158 tok/s.

## Hy-MT3 30B-A3B Q4_K_M

The model GGUF is missing (`models/hymt3-30b-a3b-Q4_K_M/Hy-MT3-30B-A3B-Q4_K_M.gguf`); only a 4.4 MB
pack/tokenizer exists. It cannot run until the model is restored.

## What the distribution says

| Model | Expert VRAM budget | VRAM hit | CPU per token | KV at 31–32K |
|---|---:|---:|---:|---:|
| Clover | 0.9 GiB / 896 experts | 78.1% | 7.3 ms | 340 MiB VRAM |
| Gemma 4 | 0.5 GiB / 166 experts | 59.1% | 16.5 ms | 640 MiB VRAM |
| Inkling 2 Mini | 1.3 GiB / 333 experts | 85.2% | 13.0 ms | 544 MiB VRAM |
| Qwen4 | 0.03 GiB / 18 experts | 2.5% (4.27% profile) | 52 ms | 80 MiB VRAM + 0.63 GiB RAM |
| Qwen3.8 | 0.27–0.30 GiB / 213–235 | 1.3–1.4% | — | 99.9% KV VRAM hit |

The three `strata-fourgbvram` models keep a **0.5–1.3 GiB** expert hot zone and hit it 59–85% of the
time. Qwen4 keeps **0.03 GiB** (18 slots) because its 21.4 GB of Q4_K_XL experts are 2 MB each and
the rest of the 4 GB card is dense slab, head, KV and verify/prompt buffers. Its hot zone covers
2.5–4.3% of routes, so most expert rows are read from host RAM by the CPU pool. That is the measured
distribution difference, not a speed verdict.
