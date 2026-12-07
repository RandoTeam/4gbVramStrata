# Development handbook

This is the day-to-day operations guide for the shared Linux/Windows source tree.
Repository policy and benchmark evidence rules are in [AGENTS.md](../AGENTS.md) and
[TESTING-METHODOLOGY.md](TESTING-METHODOLOGY.md); release publication is governed by
[RELEASE.md](RELEASE.md).

## Repository layout and ownership

| Area | Owns |
| --- | --- |
| `src/fourgbvram/` | `strata-fourgbvram`, the reference 4 GB CUDA engine |
| `src/program/`, `src/core/`, `src/quant/`, `src/kernels/` | `strata` program/runtime and shared core, quantization, and kernel code; geometries include `flash_next` and `q4_lite` |
| `src/vision/`, `tools/vision/` | `strata-vision` image encoder |
| `serve/` | HTTP/API server, MCP, GBNF, telemetry, and web application |
| `serve/web/`, `serve/web-classic/` | Basalt UI and classic UI, respectively |
| `serve/web_tools.py` | Opt-in web tools exposed by the server |
| `setup.py`, `setup.sh`, `START-HERE.bat` | Shared installer/build logic and Linux/Windows launch entry points |
| `tools/`, `tests/` | Setup/packaging/check utilities and C++ host, GPU, and parity tests |
| `bench/` | Frozen prompts, benchmark harnesses, append-only evidence and dated result archives |
| `docs/` | User, development, release, platform, and measurement documentation |

Keep changes with the owning module. Do not mix unrelated cleanup into engine, UI, setup, or release commits.

## Remotes and the single-tree workflow

The Linux project remote is `origin` (`RandoTeam/4gbVramStrata-Linux`); the Windows project remote is
`windows` (`RandoTeam/4gbVramStrata`). They track one shared source tree, not separate platform forks. Keep `main` and
release tags synchronized across both when the owner approves a push. The configured read-only donor URLs are
`https://github.com/VecSzn/PolyStrata.git` and the simplexai-labs donor project (inspect its URL with `git remote -v`).
Never push to a donor, create a release tag, or push a tag without explicit owner approval.

`.gitattributes` keeps shell scripts LF and Windows batch files CRLF, and marks frozen prompts and byte-checked fixtures
as non-text so Git does not rewrite their bytes. Preserve those rules; do not normalize prompt/test fixture contents.
Use scoped branches and atomic commits, and inspect `git status -s` before staging. Never include unrelated existing
changes. Do not create a tag or push without explicit user approval.

## Commit hygiene and artifact storage

| Content | Location/state | Rule |
| --- | --- | --- |
| Source, tests, docs, small deterministic fixtures | Git | Commit only the files needed for the scoped change |
| Verified benchmark summaries and structured records | `bench/results/archive/<YYYY-MM-DD>-<tag>/` | Tracked, dated, append-only campaign evidence |
| Historical benchmark ledger | `bench/baselines/HISTORY.jsonl` | Append only; never edit or truncate old rows |
| Frozen release baseline | `bench/baselines/REGISTRY.json` | Immutable; add a release baseline only with its verified release evidence |
| Local planning and heavy/raw browser artifacts | `.local/` | Ignored; never publish |
| Profiles, traces, generated tokens/features/logs/PIDs | ignored local paths | Never commit `*.trace`, `*.tok`, `*.feat`, `*.log`, `*.pid`, or `/bench/profile-traces*/` |
| Local configs, run scripts, build trees, engines and distributions | ignored local paths | Never commit `strata-*.json`, `run-*.sh`, `build*/`, `engine*/`, `dist/`, `.local/`, `.opencode/`, or `4gbvramstrata.totals*.json` |

`docs/TESTING-METHODOLOGY.md` defines the archive structure and the evidence required before calling a result verified.
Do not delete or truncate logs or artifacts to make a run appear clean.

## Anti-regression verification matrix

Run the applicable rows for every change. Broader changes run all rows; no check may be skipped, weakened, or deleted to
make a patch pass.

| Change surface | Verification |
| --- | --- |
| Setup behavior, offline and without model downloads | `.venv/bin/python -m unittest discover -s tools -p "test_setup_*.py"` |
| Server/UI Python contracts | `.venv/bin/python -m unittest serve.test_web_sampling serve.test_chat_ui_fixes serve.test_mcp` |
| UI JavaScript syntax | `node --check serve/web/app.js && node --check serve/web/chat.js` |
| Product naming and moved paths | `.venv/bin/python tools/brand_names.py --check` and `.venv/bin/python tools/rename_fourgbvram.py --check` |
| Release allowlist and required files | `.venv/bin/python tools/package_release.py --check` with the local engine; CI's source-only check is `--check --no-engine` |
| C++ host and quant parity | Configure a GPU-free CMake build with tests enabled, build it, then run `ctest --test-dir build-host --output-on-failure` |
| GPU/CUDA parity | `./tools/build_dev.sh`, then build the relevant test targets with `.venv/bin/ninja`; run the GPU unit/parity executables on the reference card |
| Speed-sensitive engine or serving changes | Quiet-GPU check, same-session interleaved A/B on the same binary/settings/prompt, then windowed `bench/prompts/ru_html_room.txt` profile and the 22-prompt quality gate |
| Generated HTML, JavaScript, or WebGL behavior | Run the headless Firefox `html-gate` and inspect a live browser session; `node --check` is syntax-only, not browser evidence |

For the complete numerical/archival contract and power-envelope requirements, see
[TESTING-METHODOLOGY.md](TESTING-METHODOLOGY.md).

## Build and release runbook

### Linux

For the normal local engine, use `./setup.sh`. For development, run `./tools/build_dev.sh`, then incrementally build
with `.venv/bin/ninja -C build-dev strata-fourgbvram` (or the relevant `strata` geometry target). A portable engine
archive is built with:

```sh
.venv/bin/python tools/make_fourgbvram_release.py OUT_DIR
.venv/bin/python tools/package_release.py --check
.venv/bin/python tools/package_release.py --platform linux-x64
```

The full package check expects the compiled engine; source-only CI uses `--no-engine`. Start a release only from a
clean, verified tree, and follow [RELEASE.md](RELEASE.md). Do not publish a tag or push without explicit approval.

### Windows

The shared Windows entry point is `START-HERE.bat`; it invokes the same `setup.py` logic. Release binaries are built by
`.github/workflows/release-windows.yml` on `windows-2022`, using CUDA 13.0.2 and MSVC. The workflow compiles and packages
the release artifacts; it does not run models on a GPU. A successful compile is not a hardware measurement or a speed
claim. Windows performance remains subject to a separate, documented hardware run.

The three CI workflows have separate purposes:

| Workflow | Role |
| --- | --- |
| `.github/workflows/checks.yml` | Offline setup/server checks, naming, release-source, and documentation checks |
| `.github/workflows/backends.yml` | Eight jobs / nine matrix runs for CUDA 13, `flash_next`/`q4_lite`, CUDA 12, HIP, Linux and Windows host tests, aarch64, and Metal |
| `.github/workflows/release-windows.yml` | Windows CUDA 13.0.2 + MSVC release build and packaging |

CUDA 13 architecture coverage is `sm_75`, `sm_80`, `sm_86`, `sm_89`, and `sm_120`. Check
[PLATFORMS.md](PLATFORMS.md) for what each compile does and does not establish.

## Donor integration protocol

At session start, inspect current releases on the project and donor remotes with `gh release list`. Read donor changes
for mechanisms, not their measured speeds or platform outcomes. Record any candidate in `.local/ROADMAP.md` before
code, with its mechanism, expected effect, and a falsifiable measurement plan. Exclude Blackwell-only mechanisms that
cannot build for `sm_86`, multi-GPU ports outside the project's target, and lossy KV/model precision changes without
explicit owner approval. Prioritize mathematically lossless changes.

## Orchestrator and subagent playbook

The main agent plans, decomposes, and accepts work. Give each worker a self-contained scope and a disjoint file set;
allow at most two concurrent workers. Protect test contracts (including `test_web_sampling.py` slice-between markers
and `test_mcp.py`). The main agent directly reviews every resulting diff and runs the required unit, host/GPU CTest
parity, naming, and packaging checks before accepting it. Never weaken or skip tests. Report each verified checkpoint
concisely: changed files, the exact check and outcome, and the next step.

### Fast-Model Execution Discipline (OpenCode / DeepSeek 4.1 Flash)

For `opencode-go/deepseek-v4.1-flash` and other fast OpenCode models, read the full surrounding function, its callers,
and sibling Windows/Linux branches before editing; verify names and paths in the repository instead of guessing. Check
error handling, edge cases, and both UIs when relevant—not only the happy path. After the final edit, report exact
verification commands, exit codes, and pass/skip/fail counts; checks that could not run are unverified, not passed.
Parallel workers must have disjoint file ownership. After staging or committing new files, run
`.venv/bin/python tools/brand_names.py --check` and `.venv/bin/python tools/rename_fourgbvram.py --check` against the
tracked tree; never weaken tests or skip a failing gate.
