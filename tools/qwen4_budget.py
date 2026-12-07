#!/usr/bin/env python3
"""Byte ledger for a Qwen4 q4_lite pack: VRAM, RAM and SSD.

The pack tells us the expert blobs exactly (`native_experts.txt`) and the
dense pool exactly (`index.txt`); the GGUF headers tell us the head, the
token embedding and the PLE table.  The few constants that come from a run
log rather than a file are named and can be overridden: the dense slab and
the workspace residual were measured on the Q3 pack, whose dense pool is
byte-identical to the Q5 pack's.

    python tools/qwen4_budget.py --pack .../packs/qwen4-ud-q5_k_xl \
        --native .../qwen4-trunk40-ud-q5_k_xl.gguf \
        --ple .../engram/Qwen4-35B-A3B-engram-BF16.gguf --slots 400 --check

`--check` exits non-zero when a sum disagrees with the files or when the
configuration does not fit the card or the RAM budget.  It never runs the
engine and never reads tensor data; it only parses headers.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path

MIB = 1024 ** 2
GIB = 1024 ** 3
GB = 10 ** 9

QSA_LAYERS = 10          # full-attention layers in q4_lite (3,7,...,39)
KV_HEADS = 2
HEAD_DIM = 256
KV_BYTES = 2             # FP16 K/V
PLE_HEADS = 16

try:  # running as a script from tools/
    from gguf_reader import GGUFFile
except ImportError:  # imported as tools.qwen4_budget
    from tools.gguf_reader import GGUFFile


@dataclass
class NativeExperts:
    n_expert: int
    total: int
    blobs: dict[int, int]   # layer -> bytes of one expert blob


@dataclass
class PackIndex:
    align: int
    pool: int
    tensors: int


def parse_native_experts(path: Path) -> NativeExperts:
    text = path.read_text(encoding="utf-8")
    m_exp = re.search(r"n_expert\s+(\d+)", text)
    m_total = re.search(r"total\s+(\d+)", text)
    if not m_exp:
        raise ValueError(f"{path}: no 'n_expert' in the header")
    n_expert = int(m_exp.group(1))
    blobs: dict[int, int] = {}
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        if len(parts) < 5:
            raise ValueError(f"{path}: short expert row: {line!r}")
        layer, blob = int(parts[0]), int(parts[4])
        if layer in blobs:
            raise ValueError(f"{path}: layer {layer} appears twice")
        if blob <= 0:
            raise ValueError(f"{path}: layer {layer} has blob {blob}")
        blobs[layer] = blob
    if not blobs:
        raise ValueError(f"{path}: no expert rows")
    total = sum(blobs.values()) * n_expert
    if m_total and int(m_total.group(1)) != total:
        raise ValueError(
            f"{path}: header total {m_total.group(1)} != {total} from the rows")
    return NativeExperts(n_expert=n_expert, total=total, blobs=blobs)


def parse_index(path: Path) -> PackIndex:
    text = path.read_text(encoding="utf-8")
    m = re.search(r"#\s*align\s+(\d+)\s+pool\s+(\d+)\s+tensors\s+(\d+)", text)
    if not m:
        raise ValueError(f"{path}: no arm 'align/pool/tensors' header")
    return PackIndex(align=int(m.group(1)), pool=int(m.group(2)),
                     tensors=int(m.group(3)))


def gguf_tensor_bytes(path: Path, name: str) -> tuple[int, str, list[int]]:
    f = GGUFFile(path)
    hits = [t for t in f.tensors if t.name == name]
    if not hits:
        raise ValueError(f"{path}: no tensor {name!r}")
    if len(hits) > 1:
        raise ValueError(f"{path}: {len(hits)} tensors named {name!r}")
    t = hits[0]
    n = t.expected_bytes()
    if n is None:
        raise ValueError(f"{path}: {name} has type {t.type_name}, no block geometry")
    return n, t.type_name, list(t.shape)


def table_shape(path: Path) -> tuple[int, int, int, str]:
    """(bytes, rows, row_bytes, type) for the PLE table."""
    n, typ, shape = gguf_tensor_bytes(path, "per_layer_token_embd.weight")
    rows = max(shape) if shape else 0
    if rows <= 0 or n % rows:
        raise ValueError(f"{path}: table shape {shape} does not divide its {n} bytes")
    return n, rows, n // rows, typ


def kv_bytes(cells: int) -> int:
    return QSA_LAYERS * cells * 2 * KV_HEADS * HEAD_DIM * KV_BYTES


def slot_bytes(experts: NativeExperts, slots: int, per_layer: bool) -> tuple[int, int]:
    """(bytes, slots per layer or 0 for global)."""
    n_layer = len(experts.blobs)
    if per_layer:
        if slots % n_layer:
            raise ValueError(f"{slots} slots do not divide by {n_layer} layers")
        per = slots // n_layer
        return per * sum(experts.blobs.values()), per
    return slots * max(experts.blobs.values()), 0


def build(args: argparse.Namespace) -> dict:
    pack = Path(args.pack)
    native = Path(args.native)
    experts = parse_native_experts(pack / "native_experts.txt")
    index = parse_index(pack / "index.txt")

    head_bytes, head_type, _ = gguf_tensor_bytes(native, "output.weight")
    embed_bytes, embed_type, _ = gguf_tensor_bytes(native, "token_embd.weight")

    table_bytes = table_rows = table_row_bytes = 0
    table_type = "none"
    if args.ple:
        table_bytes, table_rows, table_row_bytes, table_type = table_shape(Path(args.ple))

    slot_b, per_layer = slot_bytes(experts, args.slots, not args.global_slots)
    slot_mib = slot_b / MIB
    head_mib = head_bytes / MIB
    embed_mib = embed_bytes / MIB
    slab_mib = args.slab_mib
    kv_vram_mib = kv_bytes(args.kv_cells) / MIB
    workspace_mib = args.workspace_mib
    base_mib = slab_mib + head_mib + kv_vram_mib + workspace_mib
    hc_mib = args.hc_mib if args.hc_q8 else 0.0
    mtp_mib = args.mtp_mib
    vram_mib = base_mib + slot_mib + hc_mib + mtp_mib

    budget_mib = args.budget_mib
    if budget_mib is None:
        budget_mib = args.card_mib - args.reserve_mib - args.driver_mib
    free_mib = budget_mib - vram_mib

    full_kv_mib = kv_bytes(args.context) / MIB
    kv_ram_mib = max(0.0, full_kv_mib - kv_vram_mib)
    # The GPU cache holds slot_b bytes of experts; only the complement is pinned
    # in RAM.  The Q3 log states this the same way: "9840 of the 14.44 GiB of
    # experts the GPU cache does not hold".
    ram_experts_gib = max(0.0, experts.total - slot_b) / GIB
    ram_gib = (ram_experts_gib + kv_ram_mib / 1024 + embed_mib / 1024
               + args.prefill_gib + args.os_gib + args.headroom_gib)
    ssd_gb = (table_bytes + native.stat().st_size) / GB
    ple_ms = PLE_HEADS / args.probe_rows_s * 1000.0 if args.probe_rows_s else 0.0
    per_token = PLE_HEADS * table_row_bytes

    dense_file = pack / "dense.bin"
    dense_mib = dense_file.stat().st_size / MIB if dense_file.exists() else 0.0
    profile = pack / "expert-profile.bin"
    profile_expect = 24 + 2 * 4 * len(experts.blobs) * experts.n_expert

    return {
        "pack": str(pack),
        "native": str(native),
        "ple": str(args.ple) if args.ple else None,
        "layers": len(experts.blobs),
        "experts": experts.n_expert,
        "expert_pairs": len(experts.blobs) * experts.n_expert,
        "expert_bytes": experts.total,
        "expert_gib": experts.total / GIB,
        "ram_experts_gib": ram_experts_gib,
        "dense_pool_bytes": index.pool,
        "dense_file_mib": dense_mib,
        "dense_tensors": index.tensors,
        "head_type": head_type,
        "head_mib": head_mib,
        "embed_type": embed_type,
        "embed_mib": embed_mib,
        "slots": args.slots,
        "slots_per_layer": per_layer,
        "slot_bytes": slot_b,
        "slot_mib": slot_mib,
        "slab_mib": slab_mib,
        "kv_cells": args.kv_cells,
        "kv_vram_mib": kv_vram_mib,
        "workspace_mib": workspace_mib,
        "base_mib": base_mib,
        "hc_mib": hc_mib,
        "mtp_mib": mtp_mib,
        "vram_mib": vram_mib,
        "budget_mib": budget_mib,
        "free_mib": free_mib,
        "context": args.context,
        "kv_ram_mib": kv_ram_mib,
        "ram_gib": ram_gib,
        "ram_limit_gib": args.ram_gib,
        "table_type": table_type,
        "table_bytes": table_bytes,
        "table_rows": table_rows,
        "table_row_bytes": table_row_bytes,
        "table_gb": table_bytes / GB,
        "ple_per_token_bytes": per_token,
        "ple_ms_per_token": ple_ms,
        "ssd_gb": ssd_gb,
        "profile_bytes": profile.stat().st_size if profile.exists() else 0,
        "profile_expect": profile_expect,
    }


def report(b: dict) -> str:
    lines = [
        "# Qwen4 budget",
        f"pack:     {b['pack']}",
        f"experts:  {b['expert_pairs']} pairs, {b['layers']} layers, "
        f"{b['expert_gib']:.2f} GiB ({b['expert_bytes']} B)",
        f"dense:    {b['dense_file_mib']:.1f} MiB on disk, pool {b['dense_pool_bytes']} B, "
        f"{b['dense_tensors']} tensors",
        f"head:     {b['head_type']} {b['head_mib']:.1f} MiB",
        f"embed:    {b['embed_type']} {b['embed_mib']:.1f} MiB (host-mapped)",
        f"slots:    {b['slots']}"
        + (f" ({b['slots_per_layer']}/layer)" if b['slots_per_layer'] else " (global)")
        + f", {b['slot_mib']:.1f} MiB",
        f"VRAM:     {b['base_mib']:.1f} base + {b['slot_mib']:.1f} slots + "
        f"{b['hc_mib']:.1f} HC + {b['mtp_mib']:.1f} MTP = {b['vram_mib']:.1f} MiB "
        f"/ {b['budget_mib']} MiB, free {b['free_mib']:.1f} MiB",
        f"RAM:      {b['ram_experts_gib']:.2f} experts (of {b['expert_gib']:.2f}, minus GPU slots) + "
        f"{b['kv_ram_mib'] / 1024:.2f} KV + {b['embed_mib'] / 1024:.2f} embed + "
        f"{b['ram_gib'] - b['ram_experts_gib'] - b['kv_ram_mib'] / 1024 - b['embed_mib'] / 1024:.2f} other = "
        f"{b['ram_gib']:.2f} / {b['ram_limit_gib']:.2f} GiB",
        f"SSD:      {b['table_type']} table {b['table_gb']:.2f} GB, "
        f"{b['ple_per_token_bytes']} B/token at {PLE_HEADS} rows, {b['ple_ms_per_token']:.2f} ms/token; "
        f"trunk+table {b['ssd_gb']:.1f} GB",
    ]
    if b["profile_bytes"]:
        lines.append(f"profile:  {b['profile_bytes']} B (expected {b['profile_expect']})")
    return "\n".join(lines)


def check(b: dict, args: argparse.Namespace) -> list[str]:
    errs: list[str] = []
    if b["free_mib"] < args.min_free_mib:
        errs.append(f"VRAM free {b['free_mib']:.1f} MiB < {args.min_free_mib} MiB")
    if b["ram_gib"] > b["ram_limit_gib"]:
        errs.append(f"RAM {b['ram_gib']:.2f} GiB > {b['ram_limit_gib']:.2f} GiB")
    if b["profile_bytes"] and b["profile_bytes"] != b["profile_expect"]:
        errs.append(f"profile {b['profile_bytes']} B != expected {b['profile_expect']} B")
    if args.ple and not b["table_bytes"]:
        errs.append("PLE table has no bytes")
    if b["dense_pool_bytes"] <= 0:
        errs.append("index pool is empty")
    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pack", required=True, type=Path)
    ap.add_argument("--native", required=True, type=Path)
    ap.add_argument("--ple", type=Path, default=None)
    ap.add_argument("--slots", type=int, default=400)
    ap.add_argument("--global-slots", action="store_true",
                    help="uniform slots sized by the largest blob instead of per-layer")
    ap.add_argument("--card-mib", type=int, default=4096)
    ap.add_argument("--reserve-mib", type=int, default=240)
    ap.add_argument("--driver-mib", type=int, default=293,
                    help="card overhead outside the engine budget (measured on this laptop)")
    ap.add_argument("--budget-mib", type=int, default=None,
                    help="override the engine VRAM budget (MiB)")
    ap.add_argument("--slab-mib", type=float, default=1813.0,
                    help="measured dense slab (Q3 log: 1770.66 MiB at 492 matrices)")
    ap.add_argument("--workspace-mib", type=float, default=83.0)
    ap.add_argument("--hc-q8", action="store_true")
    ap.add_argument("--hc-mib", type=float, default=348.0)
    ap.add_argument("--mtp-mib", type=float, default=0.0)
    ap.add_argument("--kv-cells", type=int, default=4096)
    ap.add_argument("--context", type=int, default=32768)
    ap.add_argument("--ram-gib", type=float, default=30.7)
    ap.add_argument("--os-gib", type=float, default=3.0)
    ap.add_argument("--headroom-gib", type=float, default=1.5)
    ap.add_argument("--prefill-gib", type=float, default=0.27)
    ap.add_argument("--probe-rows-s", type=float, default=51005.0)
    ap.add_argument("--min-free-mib", type=float, default=64.0)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args(argv)

    b = build(args)
    print(report(b))
    errs = check(b, args) if args.check else []
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps({"budget": b, "errors": errs}, indent=2) + "\n",
                             encoding="utf-8")
    if errs:
        for e in errs:
            print(f"CHECK FAIL: {e}", file=sys.stderr)
        return 1
    if args.check:
        print("CHECK OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
