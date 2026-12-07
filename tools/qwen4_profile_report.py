#!/usr/bin/env python3
"""Coverage report for an STRP expert profile (Qwen4 q4_lite).

The profile stores the measured routing counts per (layer, expert), so the
question "how much RAM buys how much of the traffic" has an exact answer:
sort the 10,240 pairs by count and read the cumulative curve.  The same file
also stores the engine's priority order, so the report checks whether that
order agrees with the measured frequency.

    python tools/qwen4_profile_report.py \
        --profile .../packs/qwen4-ud-q5_k_xl/expert-profile.bin \
        --native-experts .../packs/qwen4-ud-q5_k_xl/native_experts.txt
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path

MAGIC = b"STRP"
VERSION = 1
DEFAULT_BLOBS = {**{i: 2_301_952 for i in range(32)},
                 **{i: 2_580_480 for i in range(32, 40)}}


def read_profile(path: Path) -> tuple[int, int, list[tuple[int, int]], list[list[int]]]:
    data = path.read_bytes()
    if len(data) < 24 or data[:4] != MAGIC:
        raise ValueError(f"{path}: not an STRP profile")
    version, n_layer, n_expert, n_pairs, n_pairs2 = struct.unpack_from("<5I", data, 4)
    if version != VERSION:
        raise ValueError(f"{path}: version {version}, expected {VERSION}")
    if n_pairs != n_pairs2:
        raise ValueError(f"{path}: {n_pairs} != {n_pairs2} ranked pairs")
    want = 24 + 4 * n_pairs + 4 * n_layer * n_expert
    if len(data) != want:
        raise ValueError(f"{path}: {len(data)} B, expected {want} B")
    off = 24
    pairs = [struct.unpack_from("<HH", data, off + 4 * i) for i in range(n_pairs)]
    off += 4 * n_pairs
    counts: list[list[int]] = []
    for layer in range(n_layer):
        row = struct.unpack_from(f"<{n_expert}i", data, off + 4 * layer * n_expert)
        counts.append(list(row))
    for layer, expert in pairs:
        if layer >= n_layer or expert >= n_expert:
            raise ValueError(f"{path}: pair ({layer},{expert}) outside the table")
    return n_layer, n_expert, pairs, counts


def read_blobs(path: Path | None) -> dict[int, int]:
    if not path:
        return dict(DEFAULT_BLOBS)
    blobs: dict[int, int] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) >= 5:
            blobs[int(parts[0])] = int(parts[4])
    return blobs


def cumulative(order: list[int], values: list[int], total: int,
               thresholds: list[float], bytes_: list[int] | None = None):
    out = []
    cum = 0
    nb = 0
    for rank, i in enumerate(order, 1):
        cum += values[i]
        if bytes_ is not None:
            nb += bytes_[i]
        if thresholds and cum / total >= thresholds[0]:
            frac = thresholds.pop(0)
            out.append((frac, rank, cum / total, nb))
        elif not thresholds:
            break
    return out


def gini(values: list[int]) -> float:
    xs = sorted(v for v in values if v >= 0)
    n = len(xs)
    if n == 0 or sum(xs) == 0:
        return 0.0
    s = sum((2 * i - n + 1) * v for i, v in enumerate(xs))
    return s / (n * sum(xs))


def topk_need(row: list[int], total: int, frac: float) -> int:
    if total <= 0:
        return 0
    cum = 0
    for k, v in enumerate(sorted(row, reverse=True), 1):
        cum += v
        if cum / total >= frac:
            return k
    return len(row)


def build(path: Path, native_experts: Path | None, top: int) -> dict:
    n_layer, n_expert, pairs, counts = read_profile(path)
    blobs = read_blobs(native_experts)
    flat = [(layer, e, counts[layer][e]) for layer in range(n_layer) for e in range(n_expert)]
    total = sum(c for _, _, c in flat)
    vals = [c for _, _, c in flat]
    bytes_ = [blobs.get(layer, 0) for layer, _, _ in flat]
    n = len(flat)
    order = sorted(range(n), key=lambda i: vals[i], reverse=True)

    global_cov = []
    for frac in (0.50, 0.80, 0.90, 0.95, 0.99):
        cum = 0
        nb = 0
        rank = 0
        for i in order:
            cum += vals[i]
            nb += bytes_[i]
            rank += 1
            if total and cum / total >= frac:
                break
        global_cov.append({"coverage": frac, "pairs": rank, "share": rank / n,
                           "bytes": nb, "gib": nb / 1024 ** 3,
                           "achieved": cum / total if total else 0.0})

    per_layer = []
    for layer in range(n_layer):
        row = counts[layer]
        lt = sum(row)
        per_layer.append({
            "layer": layer,
            "total": lt,
            "top8": sum(sorted(row, reverse=True)[:8]) / lt if lt else 0.0,
            "top16": sum(sorted(row, reverse=True)[:16]) / lt if lt else 0.0,
            "top32": sum(sorted(row, reverse=True)[:32]) / lt if lt else 0.0,
            "top64": sum(sorted(row, reverse=True)[:64]) / lt if lt else 0.0,
            "k80": topk_need(row, lt, 0.80),
            "k90": topk_need(row, lt, 0.90),
            "k95": topk_need(row, lt, 0.95),
            "zero": sum(1 for c in row if c == 0),
        })

    def avg(key):
        return sum(x[key] for x in per_layer) / n_layer

    top_pairs = []
    for i in order[:top]:
        layer, expert, count = flat[i]
        top_pairs.append({"layer": layer, "expert": expert, "count": count,
                          "share": count / total if total else 0.0,
                          "mib": blobs.get(layer, 0) / 1024 ** 2})

    # Does the engine's priority order agree with measured frequency?
    rank_pairs = pairs[:100]
    freq_pairs = [(flat[i][0], flat[i][1]) for i in order[:100]]
    overlap = len(set(rank_pairs) & set(freq_pairs))

    return {
        "profile": str(path),
        "layers": n_layer,
        "experts": n_expert,
        "pairs": n,
        "total_events": total,
        "zero_count_pairs": sum(1 for v in vals if v == 0),
        "gini": gini(vals),
        "global_coverage": global_cov,
        "per_layer_avg": {k: avg(k) for k in ("top8", "top16", "top32", "top64", "k80", "k90", "k95")},
        "per_layer_min": {k: min(x[k] for x in per_layer) for k in ("top8", "top16", "top32", "k90")},
        "per_layer_max": {k: max(x[k] for x in per_layer) for k in ("top8", "top16", "top32", "k90")},
        "rank_vs_freq_top100": overlap,
        "top_pairs": top_pairs,
        "per_layer": per_layer,
    }


def report(r: dict) -> str:
    lines = [
        f"profile: {r['profile']}",
        f"shape:   {r['layers']} layers x {r['experts']} experts = {r['pairs']} pairs",
        f"events:  {r['total_events']:,}; zero-count pairs {r['zero_count_pairs']}; "
        f"Gini {r['gini']:.3f}; rank-vs-freq top-100 overlap {r['rank_vs_freq_top100']}/100",
        "",
        "Global coverage (pairs sorted by measured count):",
        "  cover   pairs   share    GiB",
    ]
    for c in r["global_coverage"]:
        lines.append(f"  {c['coverage'] * 100:5.0f}%  {c['pairs']:5d}  "
                     f"{c['share'] * 100:5.1f}%  {c['gib']:5.2f}")
    a = r["per_layer_avg"]
    lo = r["per_layer_min"]
    hi = r["per_layer_max"]
    lines += [
        "",
        "Per-layer top-k average coverage:",
        f"  top 8:  {a['top8'] * 100:5.1f}%  (min {lo['top8'] * 100:.1f}, max {hi['top8'] * 100:.1f})",
        f"  top 16: {a['top16'] * 100:5.1f}%  (min {lo['top16'] * 100:.1f}, max {hi['top16'] * 100:.1f})",
        f"  top 32: {a['top32'] * 100:5.1f}%  (min {lo['top32'] * 100:.1f}, max {hi['top32'] * 100:.1f})",
        f"  top 64: {a['top64'] * 100:5.1f}%",
        f"  k needed for 80/90/95%: {a['k80']:.1f} / {a['k90']:.1f} / {a['k95']:.1f}",
        "",
        "Hottest pairs:",
    ]
    for p in r["top_pairs"]:
        lines.append(f"  layer {p['layer']:2d} expert {p['expert']:3d}  "
                     f"{p['count']:10d}  {p['share'] * 100:5.2f}%  {p['mib']:.2f} MiB")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--profile", required=True, type=Path)
    ap.add_argument("--native-experts", type=Path, default=None)
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--json", type=Path, default=None)
    args = ap.parse_args(argv)
    r = build(args.profile, args.native_experts, args.top)
    print(report(r))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(r, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
