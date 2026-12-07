#!/usr/bin/env python3
"""Expert importance report for a Qwen4 q4_lite routing trace.

Reads the `--dump-routing` traces collected by tools/collect_profile_traces.py
and answers three questions with measured numbers:

  * how often is each (layer, expert) pair used, and how many pairs are needed
    for 50/80/90/95/99 % of all lookups;
  * which pairs are generalists (used by every domain) and which are
    specialists (almost all use in one domain);
  * how a VRAM tier of N pairs plus a RAM tier of M pairs covers the workload,
    and what is left for SSD.

The domain label is the corpus `d` field and is a proxy for "what the expert is
for": the model has no semantic labels per expert, but a routed expert that is
hot for code and cold for poetry is a code-leaning expert in a measurable sense.

    python tools/qwen4_expert_report.py --traces bench/profile-traces-... \
        --corpus bench/profile_corpus.json --experts .../native_experts.txt \
        --vram-pairs 400 --ram-pairs 2000 --json out.json
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench_eviction as BE  # noqa: E402
import make_profile as MP    # noqa: E402

GIB = 1024 ** 3
TOP_K = 8
LOOKUPS_PER_TOKEN = 40 * TOP_K


def read_strp_pairs(path: Path) -> list[tuple[int, int]]:
    """The ranked (layer, expert) pairs of a STRP profile, without read_profile's 48x512 assumption."""
    blob = path.read_bytes()
    if len(blob) < 24 or blob[:4] != b"STRP":
        raise ValueError(f"{path}: not a STRP profile")
    version, n_layer, n_expert, n_ranked, n_ranked2 = struct.unpack_from("<5I", blob, 4)
    if version != 1 or n_ranked != n_ranked2:
        raise ValueError(f"{path}: header {version}/{n_layer}/{n_expert}/{n_ranked}/{n_ranked2}")
    off = 24
    pairs = []
    for _ in range(n_ranked):
        layer, expert = struct.unpack_from("<HH", blob, off)
        off += 4
        pairs.append((layer, expert))
    return pairs


def layer_blobs(path: Path) -> dict[int, int]:
    blobs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        p = s.split()
        blobs[int(p[0])] = int(p[4])
    return blobs


def top_k_coverage(counts: list[int], k: int) -> float:
    total = sum(counts)
    if not total:
        return 0.0
    return sum(sorted(counts, reverse=True)[:k]) / total


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--traces", required=True, type=Path)
    ap.add_argument("--corpus", type=Path, default=Path("bench/profile_corpus.json"))
    ap.add_argument("--experts", type=Path, default=None,
                    help="native_experts.txt: per-layer blob bytes for the GiB column")
    ap.add_argument("--profile", type=Path, default=None, help="STRP profile for rank overlap")
    ap.add_argument("--n-layers", type=int, default=40)
    ap.add_argument("--n-expert", type=int, default=256)
    ap.add_argument("--vram-pairs", type=int, default=400)
    ap.add_argument("--ram-pairs", type=int, default=2000)
    ap.add_argument("--general-min-labels", type=int, default=10)
    ap.add_argument("--special-min-count", type=int, default=50)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--csv", type=Path, default=None,
                    help="per-pair total and per-domain counts, one row per (layer, expert)")
    args = ap.parse_args(argv)

    corpus = json.loads(args.corpus.read_text(encoding="utf-8")) if args.corpus.exists() else []
    blobs = layer_blobs(args.experts) if args.experts else {}
    avg_blob = (sum(blobs.values()) / len(blobs)) if blobs else 2.36e6

    counts: Counter[tuple[int, int]] = Counter()
    by_label: dict[str, Counter] = defaultdict(Counter)
    traces = sorted(args.traces.glob("c*.trace"))
    if not traces:
        print(f"{args.traces}: no c*.trace", file=sys.stderr)
        return 1
    for path in traces:
        codes = BE.read_trace(path, n_expert=args.n_expert, n_layers=args.n_layers)
        try:
            idx = int(path.stem[1:])
            label = corpus[idx]["d"] if idx < len(corpus) else "?"
        except (ValueError, KeyError):
            label = "?"
        for code in codes:
            pair = BE.decode(code)
            counts[pair] += 1
            by_label[label][pair] += 1
    total = sum(counts.values())
    if not total:
        print("no lookups in the traces", file=sys.stderr)
        return 1

    ranked = counts.most_common()
    prefix = []
    cum = 0
    for pair, n in ranked:
        cum += n
        prefix.append((pair, n, cum / total))
    def at(k):
        pair, n, cov = prefix[min(k, len(prefix)) - 1]
        pairs = prefix[:k]
        gb = sum(blobs.get(p[0], avg_blob) for p, _, _ in pairs) / GIB
        return {"pairs": k, "coverage": cov, "gib": gb}
    curve = [at(k) for k in (100, 200, 400, 600, 800, 1000, 1500, 2000, 3000, 4000, 5000, 6000, 8000, 10000)]

    per_layer = {}
    for layer in range(args.n_layers):
        row = [counts.get((layer, e), 0) for e in range(args.n_expert)]
        per_layer[layer] = {
            "lookups": sum(row),
            "top8": top_k_coverage(row, 8),
            "top16": top_k_coverage(row, 16),
            "top32": top_k_coverage(row, 32),
            "top64": top_k_coverage(row, 64),
            "top128": top_k_coverage(row, 128),
        }
    layer_avg = {k: sum(v[k] for v in per_layer.values()) / args.n_layers
                 for k in ("top8", "top16", "top32", "top64", "top128")}

    domain_top = {}
    for label, c in sorted(by_label.items(), key=lambda kv: -sum(kv[1].values())):
        domain_top[label] = {
            "lookups": sum(c.values()),
            "top": [{"layer": p[0], "expert": p[1], "count": n, "share": n / sum(c.values())}
                    for p, n in c.most_common(8)],
        }
    labels = [l for l in domain_top if l != "?"]
    domain_curve = {}
    for label in labels:
        c = by_label[label]
        ranked_l = c.most_common()
        total_l = sum(c.values())
        rows = []
        for k in (100, 200, 400, 600, 800, 1000, 1500, 2000):
            pairs = ranked_l[:k]
            rows.append({
                "pairs": k,
                "coverage": sum(n for _, n in pairs) / total_l,
                "gib": sum(blobs.get(p[0], avg_blob) for p, _ in pairs) / GIB,
            })
        domain_curve[label] = rows
    union_curve = []
    for k in (50, 100, 200, 400, 800):
        union = set()
        for label in labels:
            union |= {p for p, _ in by_label[label].most_common(k)}
        union_curve.append({
            "top_per_domain": k,
            "pairs": len(union),
            "gib": sum(blobs.get(p[0], avg_blob) for p in union) / GIB,
            "coverage": sum(counts[p] for p in union) / total,
        })
    sets = {l: {p for p, _ in by_label[l].most_common(20)} for l in labels}
    jaccard = {}
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            inter = len(sets[a] & sets[b])
            union = len(sets[a] | sets[b])
            jaccard[f"{a}|{b}"] = inter / union if union else 0.0

    pair_labels = {p: 0 for p in counts}
    for label, c in by_label.items():
        if label == "?":
            continue
        for p in c:
            pair_labels[p] += 1
    generalists = [{"layer": p[0], "expert": p[1], "labels": pair_labels[p], "count": n}
                   for p, n in ranked if pair_labels[p] >= args.general_min_labels][:15]
    specialists = []
    for p, n in ranked:
        if n < args.special_min_count:
            continue
        best = max((by_label[l].get(p, 0) for l in labels), default=0)
        if best / n >= 0.6:
            specialists.append({"layer": p[0], "expert": p[1], "count": n,
                                "share": best / n,
                                "label": max(labels, key=lambda l: by_label[l].get(p, 0))})
        if len(specialists) >= 15:
            break

    vram = at(args.vram_pairs)
    both = at(args.vram_pairs + args.ram_pairs)
    miss = 1.0 - both["coverage"]
    ssd_mb_per_token = miss * LOOKUPS_PER_TOKEN * avg_blob / 1e6

    profile_overlap = None
    if args.profile:
        prof = read_strp_pairs(args.profile)
        top = {p for p, _ in ranked[:args.vram_pairs]}
        profile_overlap = {
            "profile_pairs": len(prof),
            "top_vram_overlap": len(set(prof[:args.vram_pairs]) & top),
            "top_vram_overlap_frac": len(set(prof[:args.vram_pairs]) & top) / args.vram_pairs,
        }

    report = {
        "traces": len(traces),
        "lookups": total,
        "distinct_pairs": len(counts),
        "curve": curve,
        "vram": vram,
        "vram_ram": both,
        "ssd_miss": miss,
        "ssd_mb_per_token": ssd_mb_per_token,
        "layer_top_avg": layer_avg,
        "per_layer": per_layer,
        "domains": domain_top,
        "domain_curve": domain_curve,
        "union_curve": union_curve,
        "jaccard": jaccard,
        "generalists": generalists,
        "specialists": specialists,
        "profile_overlap": profile_overlap,
    }
    if args.csv:
        cols = ["layer", "expert", "total"] + labels
        lines = [",".join(cols)]
        for (layer, expert), n in ranked:
            row = [str(layer), str(expert), str(n)] + [
                str(by_label[l].get((layer, expert), 0)) for l in labels]
            lines.append(",".join(row))
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        args.csv.write_text("\n".join(lines) + "\n", encoding="utf-8")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"traces: {len(traces)}  lookups: {total:,}  distinct pairs: {len(counts):,}/{args.n_layers * args.n_expert:,}")
    print("coverage of the global frequency order:")
    print("  pairs      GiB   coverage")
    for row in curve:
        print(f"  {row['pairs']:5d}  {row['gib']:7.2f}  {row['coverage'] * 100:8.2f}%")
    print(f"per-layer top-k avg: 8 {layer_avg['top8']*100:.1f}%  16 {layer_avg['top16']*100:.1f}%  "
          f"32 {layer_avg['top32']*100:.1f}%  64 {layer_avg['top64']*100:.1f}%  128 {layer_avg['top128']*100:.1f}%")
    print(f"tiering: VRAM {vram['pairs']} ({vram['gib']:.2f} GiB) {vram['coverage']*100:.1f}% + "
          f"RAM {args.ram_pairs} ({args.ram_pairs and (both['gib']-vram['gib']):.2f} GiB) -> "
          f"{both['coverage']*100:.1f}%, SSD {miss*100:.1f}% = {ssd_mb_per_token:.1f} MB/token")
    print("domains (top pair, share):")
    for label, d in list(domain_top.items())[:12]:
        t = d["top"][0]
        print(f"  {label:10s} {d['lookups']:7,}  L{t['layer']:02d}E{t['expert']:03d} {t['share']*100:5.1f}%")
    print("domain coverage (top-K pairs: % of that domain / GiB):")
    for label in labels[:12]:
        rows = {r["pairs"]: r for r in domain_curve[label]}
        print(f"  {label:10s} " + "  ".join(
            f"{k}:{rows[k]['coverage']*100:.0f}%/{rows[k]['gib']:.1f}G"
            for k in (100, 400, 1000, 2000)))
    print("union of per-domain top-K (global coverage / GiB / pairs):")
    for u in union_curve:
        print(f"  K={u['top_per_domain']:3d}  {u['coverage']*100:6.2f}%  "
              f"{u['gib']:6.2f} GiB  {u['pairs']} pairs")
    print("generalists:", ", ".join(f"L{g['layer']}E{g['expert']}({g['labels']})" for g in generalists[:8]) or "none")
    print("specialists:", ", ".join(f"L{s['layer']}E{s['expert']}->{s['label']}({s['share']*100:.0f}%)" for s in specialists[:8]) or "none")
    if profile_overlap:
        print(f"profile top-{args.vram_pairs} overlap with measured top: "
              f"{profile_overlap['top_vram_overlap']} ({profile_overlap['top_vram_overlap_frac']*100:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
