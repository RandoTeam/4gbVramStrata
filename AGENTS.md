# AGENTS.md — how to work in this repository

**`RandoTeam/4gbVramStrata`**, public, a fork of [Strata](https://github.com/Niko1221/Strata). It runs large
mixture-of-experts models on a 4 GB laptop. The current release is **`4gbVramStrata v0.1.67`** (tracking
[PolyStrata](https://github.com/VecSzn/PolyStrata) `v0.2.20-poly.7` subset + [Basalt](https://github.com/jesdga95/basalt)
`#593` doorbell + Issue `#27` topology-aware CPU pool + 5 Basalt optimizations including AVX2 multi-token kernels,
adaptive PCIe miss split, CPU activation prequant, `sm_86` occupancy tuning, opt-in `--kv-policy hybrid`, and opt-in
`--kv k8v5`), built for CUDA 13 (`sm_75`–`sm_120`). The plan is `.local/ROADMAP.md` (git-ignored, never published); this
file is the contract.

## The machine, and the models this fork is about

**This repository runs on both platforms from one tree** (Ubuntu 26.04, CUDA 13.3, driver 595 here; Windows 10/11 on
the same laptop when it was the reference). The hardware is the same either way: RTX 3050 Laptop 4 GB (`sm_86`),
Ryzen 5 5500U (6 cores, 12 threads), 30 GB usable RAM. Commands in this file are the Linux ones; the Windows entry
point is `START-HERE.bat`, which runs the same `setup.py` (the launcher is the only platform-specific file).

The engine is cross-platform in its own source, not through a shim: `_WIN32` branches in `engine.cpp` (page locking,
`/proc` and cgroup reads, the NUMA probe), `spill.cpp` (the SSD expert tier) and `main.cpp`, and MSVC in `CMakeLists.txt`.
This fork's own patches use CUDA and the C++ standard library only. What is Windows-specific is the launcher, the
ready-made `.exe` in a release, and the fact that **Windows has not been re-measured since the poly.10 update** — say so
rather than implying parity.

| Model | File | Chat, tokens/s (`4gbVramStrata v0.1.66`) | Reads the prompt | What setup writes |
| --- | ---: | ---: | ---: | --- |
| Clover-35B-A3B-Preview APEX-I-NANOPLUS | 12.6 GB | **39.2** Linux (`v0.1.66`) · 43.2 `poly.10` · 38.1 Win | 542 Linux / 449 Win tokens/s | `--tail-skip 6 --no-graphs`, `--kv q8_0` on cards of 6 GB or less |
| Gemma 4 26B-A4B QAT-UD-Q4_K_XL | 14.7 GB | **31.3** Linux (`v0.1.66`) · 39.0 `poly.10` | 471 (`v0.1.66`) / 524 tokens/s | `--max-context 32768 --draft-model`, no `--no-graphs` |
| Inkling 2 Mini UD-Q4_K_XL | 17 GB | **24.1** Linux (`v0.1.66`) · 25.1 `v0.2.19-poly.1` | 214 tokens/s | `--attn-requant q5_k` (was `q5_0` in `v0.1.66`) `--loop-bf16 --tail-skip 4 --kv fp8` |
| Flint 40B-A2.5B UD-Q3_K_XL | 17.2 GB | **21.9** Windows (history) | 331 tokens/s | `--prompt-batch 512 --expert-swaps 32 --no-graphs` |

Windows numbers measured 2026-11-03 on the saved prompt `bench/speed/prompt.txt` (about 1,900 tokens, a question at the
end), 8 runs, quiet machine, engine `a37654f5f940047f…`. The `4gbVramStrata v0.1.66` 8-run Linux numbers (`39.2` Clover,
`31.25` Gemma 4, `24.05` Inkling 2 Mini) were measured 2026-11-23 on engine `45a9f28d13f90494…` (`bench/speed/results/`);
the subsequent portable rebuild on `009b2bf1f` (`780e2f7b4a07e9dd…`, `BUILD.json` `src: ab30946605188513`) adopts
`v0.2.20-poly.2` + main PRs 264/278/266/`#181` + `sm_86` IQ lane parity + Basalt `#593` + null-slot MMVQ early exit
and passed all five GPU unit tests (`iq3_lanes`, `iq_slot_lanes`, `bell`, `fattn`, `ink_flash`) as well as hardware smoke
checks on `8cb86071445a885e…`. Earlier Linux `poly.10` (`cf0e29415ce7b486…`, 43.2 / 39.0), `poly.7` (`285f20e579b6bc19…`,
44.5 over 11 runs), and `v0.2.19-poly.1` rows are preserved side by side in `docs/BENCH-4GB.md`; the full 32K suite is
`bench/results/`. The marginal cost of a token is 32.9 ms (Clover) and 46.2 ms (Flint) — that is what a long answer
pays.

**A 32K context is not a 32K prompt.** The headline chat row uses a ~1,900-token prompt with the context set to 32768;
the depth test is `./bench.sh --long`, which reads ~32,000 tokens and answers 24. Never call the first one a 32K test.

**`docs/BENCH-4GB.md` is the only page where this fork's speed numbers live.** Numbers on other hardware (RTX 5090, an
8 GB laptop, AMD, Intel, Mac) are inherited from the donors: useful for how the engine works, not evidence for this
laptop.

## Run it, the way a user does

    .venv/bin/python serve/server.py --engine strata --config strata-clover-apex-i-nanoplus.json --port 8080
    # or: ./run-clover-apex-i-nanoplus.sh
    # then http://127.0.0.1:8080/ ; Ctrl+C (or SIGTERM) stops the engine

`run-clover.sh` and `run-flint.sh` are local conveniences for the same command and are git-ignored, as are the
`strata-*.json` run configs: a fresh clone gets its config from setup, not from git. Start one model at a time — both
use port 8080 and the same card. On Linux the engine is this server's child; `./setup.sh` and the run script stop it
with the server. If a run is killed with `SIGKILL`, remove the orphan engine (`pkill -f engine-fourgbvram/strata-fourgbvram`)
before the next start.

Every reply appends one line to `strata-<model>.log`: prompt tokens read, at what speed, answer tokens written, at what
speed, and how many draft guesses were kept. Over the API, a small `max_tokens` is spent on the reasoning block before
the visible answer starts: use 2000 and up.

## Measure it — the only accepted way

    .venv/bin/python bench/speed/run.py --config strata-clover-apex-i-nanoplus.json --model clover --task chat --runs 8
    ./bench.sh --long --runs 3                                  # the full suite: 4K, 16K and a 32,000-token prompt
    .venv/bin/python bench/quality/run.py --model local --repeat 2   # the 22-prompt gate; server already running

- **`chat` is a request through the server; `raw` is the engine continuing the text.** Different tasks, different
  speeds. Never mix them into one number, and never publish `raw` as the answer speed.
- A comparison is **interleaved, in one session, on the binary that ships, with the expert profile fixed**.
- **Never measure while a build or another heavy job runs.** The same gate read 27.5 tokens/s quiet and 15.9 during a
  CUDA build; that mistake cost a day and a false regression report.
- **Never delete or truncate a log.** `bench/speed/runs.log` is append-only; the server logs are evidence.
- **Keep one continuous append-only progression:** Every verified optimization phase MUST save its artifacts in its own dated folder under `bench/results/archive/<YYYY-MM-DD>-<tag>/`, append (never edit or delete) records to `bench/baselines/HISTORY.jsonl`, and append a new dated comparison block in `docs/BENCH-4GB.md` anchored to the frozen release baselines in `bench/baselines/REGISTRY.json`. Never mix HTTP vs CLI tasks, different prompts, or `powersave` vs `performance` governors in the same comparison column.
- **Report briefly after every step:** Break multi-step optimization phases into short, independently verifiable steps (~15–20 min each) and send a concise interim report to the user after each step (what changed, 1–3 concrete before/after numbers, pass/fail) rather than running large opaque test batches.
- Every number names its prompt, binary, settings, number of runs and task. A number that did not reproduce is marked
  "not reproduced" beside the number that replaced it, never quietly rewritten.

## Build, test, release

    ./setup.sh                                # normal engine: builds strata-fourgbvram for this card with CUDA
    ./tools/build_dev.sh                      # dev engine: CUDA, sm_86 (detected), into build-dev
    ninja -C build-dev strata-fourgbvram      # incremental, with .venv/bin/ninja
    .venv/bin/python tools/make_fourgbvram_release.py OUT_DIR   # portable engine; needs a clean tree
    .venv/bin/python -m unittest discover -s tools -p "test_setup_*.py"   # setup tests, no GPU and no downloads
    .venv/bin/python tools/brand_names.py --check
    .venv/bin/python tools/package_release.py --platform linux-x64   # release tarball; --check verifies allowlist

**`docs/RELEASE.md` is the release contract** and outranks convenience: which platforms we build, what an asset must
contain, the order of work, and what is deliberately not shipped. Two rules from it, because they are the ones broken
first: an asset is published only for a platform this project has started on, and the tag names the commit that was
built. Two workflows, and both are green since 2026-11-21:
- `.github/workflows/checks.yml` — the part of the gate that needs no card: the setup tests, both name checks, the
  release sources, the docs' links. Linux for Python 3.10 and 3.12 and Windows for 3.12, the first time this fork's
  suite ran on Windows.
- `.github/workflows/backends.yml` — six jobs: CUDA 13, CUDA 12, HIP, aarch64, Metal, and Windows (MSVC with no GPU
  backend: 40 host executables built, 36 tests run, 4 skipped for a missing AVX-512). A compile is not a run, so it
  never licenses a speed or a platform claim; what it does is make a kernel or an API that only one backend has fail in
  CI, and it found six such defects in its first hours, all real: a CUDA-only constant in the 4 GB host-KV fallback
  that HIP does not define, an `MTLGPUFamilyMetal4` name only the macOS 26 SDK has, the Metal tree needing a llama.cpp
  checkout a fresh clone lacks, two unconditional `<immintrin.h>` includes (this fork's engine, then four files of the
  donor's core) that made an aarch64 build impossible, and a Windows run step that had never existed to be wrong.
  `docs/PLATFORMS.md` is every platform in one table, with the three states kept apart: compiles in CI, started on
  hardware, ships as a download.

The release notes' table moves with `docs/BENCH-4GB.md`, and the tarball is rebuilt from the commit that changed a number.

## Speed only ships with quality

A speed change goes out only with the 22-prompt gate (`bench/quality/`): arithmetic, logic, code that must run, a
three-call tool loop, Russian/German/Spanish, instruction-following, and three facts across about 18K tokens. Current:
**Clover 22/22, Flint 21/22** — the one failure is the Russian instruction, which is unstable in Flint itself (four
different behaviours across four runs, recorded in `docs/QUALITY-4GB.md`). **Gemma 4 QAT-UD-Q4_K_XL 21/22** on
2026-11-20: the one failure is `tool_loop`, where it folds `read_file` into `grep` and returns two calls instead of
the three the prompt asks for.

## The work, in order

1. **Lendable prompt scratch.** The batch scratch is 429 MiB at `--prompt-batch 1024` and 88 MiB at 64; lending it to
   the expert cache between requests is the measured prize: +13% decode at a short context. Engine change, no quality
   loss, and the biggest single lever left.
2. **Per-layer overhead.** 32.9 ms for 40 layers is about 0.8 ms a layer, far more than the maths costs. Profile before
   optimizing; CUDA graphs were tried and were slower here.
3. **Flint.** No 8-bit KV path and no flash-attention / tensor-core decode kernels (Clover has both), and its expert hit
   rate is 19% against Clover's 29%. That is where its 46 ms per token goes.
4. **Qwen3.8-Flash-Next Q2_0** only after these two are where they should be.

## Design harness (auxiliary, not the engine)

`tools/build_scene.py` generates the single-file Three.js underwater pod used as the design test:
plan → five zone calls that fill named slots with JSON → deterministic compile → headless-Firefox
gate. The model writes no HTML, CSS or JS; `tools/scene_layout.py` owns the slot geometry,
`assets/chunks.js` owns the 37 props, `assets/scene.js` compiles them. `designs/` is git-ignored.
None of this changes the engine, the configs or the numbers above.

## Donors

`VecSzn/PolyStrata` (upstream donor) is the line the engine comes from; `Niko1221/Strata` is the lab where ideas appear first; `jesdga95/basalt` is method only (Blackwell NVFP4, cannot build for `sm_86`). Our repo has `origin` (`RandoTeam/4gbVramStrata-Linux`) and `windows` (`RandoTeam/4gbVramStrata`).
At the start of a session run `gh release list` for each, take **mechanisms rather than numbers**, and never present a
donor's platform win (Linux, several cards, Blackwell, 128 GB) as ours. A candidate goes into `.local/ROADMAP.md` as
one line — mechanism, expected effect, how it would be measured — before any code is written.

## Do not

- **Do not lower KV-cache or model weight precision without explicit owner approval and proven necessity.** Do not propose or enable lossy KV quantization (`--kv int8`, `--kv k8v5`, `--kv q4_0`) or lower weight quants on models that already fit cleanly (e.g., Gemma 4 `FP16` KV or Inkling `FP8` KV): small local models lose reasoning and long-context fidelity under extra quantization. Prioritize mathematically lossless optimizations (kernels, staging, memory layout, CPU-GPU overlap, scheduling).
- Do not port Strata 0.2.x (multi-GPU, Mac) or add DFlash2 on 4 GB: 0.7 GB of drafter is about 660 expert slots.
- Do not quote inherited pages (`docs/DETAILS.md`, `docs/BACKENDS.md`, `docs/AMD_HIP.md`, `docs/INTEL.md`, …) as
  evidence for this laptop; their numbers were measured on a 5090, an 8 GB laptop, AMD, Intel or Mac.
- Do not call a change an improvement without the gate and a saved-prompt measurement.
- Do not edit a published number in place — mark it as not reproduced and put the new one beside it.
