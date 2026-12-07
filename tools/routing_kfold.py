#!/usr/bin/env python3
"""K-fold validation of an expert profile on routing traces.

Each trace is one prompt.  The folds split prompts, not lookups, so a profile
is always scored on prompts it has never seen.  The metric is routing coverage:
the share of held-out lookups whose (layer, expert) pair is inside the top-K
of the trained ranking.  VRAM is the per-layer top-`--per-layer` prefix, which
is what `--expert-cache-per-layer` pins.
"""
from __future__ import annotations

import argparse
import json
import random
import struct
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_profile import read_trace  # noqa: E402


def read_profile_pairs(path: Path) -> tuple[list[tuple[int, int]], int, int]:
    blob = path.read_bytes()
    if blob[:4] != b"STRP":
        raise ValueError(f"{path}: not a 4gbVramStrata profile")
    _ver, nl, ne, _slots, n = struct.unpack_from("<5I", blob, 4)
    pairs = [struct.unpack_from("<HH", blob, 24 + 4 * i) for i in range(n)]
    return pairs, nl, ne


def rank(freq: dict[tuple[int, int], int]) -> list[tuple[int, int]]:
    return [p for p, _ in sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))]


def coverage(ranked: list[tuple[int, int]], test: dict[tuple[int, int], int],
             k: int) -> float:
    top = set(ranked[:k])
    hit = sum(c for p, c in test.items() if p in top)
    total = sum(test.values())
    return hit / total if total else 0.0


def per_layer_prefix(ranked: list[tuple[int, int]], per_layer: int,
                     n_layer: int) -> list[tuple[int, int]]:
    out: list[tuple[int, int]] = []
    seen = [0] * n_layer
    for layer, expert in ranked:
        if seen[layer] < per_layer:
            out.append((layer, expert))
            seen[layer] += 1
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--old-profile", type=Path, required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ks", default="400,1000,2000,4000,6000")
    ap.add_argument("--per-layer", type=int, default=10,
                    help="VRAM prefix per layer (10 = 400 slots over 40 layers)")
    ap.add_argument("--json", type=Path, default=None)
    a = ap.parse_args(argv)

    ks = [int(x) for x in a.ks.split(",")]
    paths = [Path(t) for t in a.traces]
    freqs = [read_trace(str(p), 256) for p in paths]
    old_pairs, nl, ne = read_profile_pairs(a.old_profile)
    if (nl, ne) != (40, 256):
        raise SystemExit(f"{a.old_profile}: {nl}x{ne}, expected 40x256")

    order = list(range(len(paths)))
    random.Random(a.seed).shuffle(order)
    folds: list[list[int]] = [[] for _ in range(a.folds)]
    for i, idx in enumerate(order):
        folds[i % a.folds].append(idx)

    rows = []
    for f, test_idx in enumerate(folds):
        test_set = set(test_idx)
        train = defaultdict(int)
        test = defaultdict(int)
        for i in range(len(paths)):
            target = test if i in test_set else train
            for p, c in freqs[i].items():
                target[p] += c
        ranked = rank(train)
        row = {
            "fold": f,
            "test_prompts": len(test_idx),
            "test_lookups": sum(test.values()),
            "pairs_train": len(ranked),
        }
        for k in ks:
            row[f"new_top{k}"] = coverage(ranked, test, k)
        for k in (400, 2000, 6000):
            row[f"old_top{k}"] = coverage(old_pairs, test, k)
        pl = per_layer_prefix(ranked, a.per_layer, nl)
        row["new_perlayer"] = coverage(pl, test, len(pl))
        row["vram_prefix_pairs"] = len(pl)
        rows.append(row)
        print(f"fold {f}: test {len(test_idx)} prompts / {sum(test.values())} lookups")
        for k in ks:
            print(f"  top{k:<5} new {row[f'new_top{k}']:.4f}  old {row.get(f'old_top{k}', float('nan')):.4f}"
                  if f"old_top{k}" in row else
                  f"  top{k:<5} new {row[f'new_top{k}']:.4f}")
        print(f"  per-layer {a.per_layer} ({len(pl)} pairs): {row['new_perlayer']:.4f}")

    summary = {}
    for key in rows[0]:
        if key in ("fold", "test_prompts", "test_lookups", "pairs_train", "vram_prefix_pairs"):
            continue
        vals = [r[key] for r in rows]
        summary[key] = {"mean": sum(vals) / len(vals), "min": min(vals), "max": max(vals)}
    print("summary:")
    for key, s in summary.items():
        print(f"  {key:<16} mean {s['mean']:.4f}  min {s['min']:.4f}  max {s['max']:.4f}")

    out = {"n_prompts": len(paths), "folds": a.folds, "seed": a.seed, "ks": ks,
           "per_layer": a.per_layer, "rows": rows, "summary": summary}
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
