"""tools/mtp_qwen4_rt.py - the published Qwen4-35B-A3B MTP sidecar as a Strata drafter runtime.

The sidecar (`MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf`, 2.0 GB) is a 41-block qwen4exp file: `blk.40.*` (a full attention
block with hyper-connections and a Q8_0 shared expert), `blk.40.nextn.*` (eh_proj / enorm / hnorm and the hc head),
`token_embd` and `output`.  The engine's drafter runtime (`core/mtp.cpp`) is Flash-Next's `fc_*` layout.  The two
are the same computation written differently:

  fc_embedding  = eh_proj[:, :N]      (the token-embedding half)      applied to enorm(e)
  fc_hidden     = eh_proj[:, N:]      (the hidden half)               applied per hc stream to hnorm(h)
  hyper_connection_mixer.*            <- nextn.hc_head_* (the low-rank head)
  attn_hyper_connection.*             <- hc_attn_* (down+inject fused in the sidecar)
  mlp_hyper_connection.*              <- hc_ffn_*
  self_attn.*                         <- attn_*
  mlp.shared_expert.*                 <- ffn_*_shexp

Dense tensors are Q8_0 (or F32/1-D norms, BF16 for the hyper-connection projections), matching what
tools/mtp_rt.py writes; a projector that ships as another quant type is dequantized and re-encoded to Q8_0 so the
`dense.txt` label is always truthful.  The routed experts keep the GGUF's native quantization - Q8_0, Q4_K, Q5_K or
Q6_K gate/up and down (the two may differ, e.g. Q4_K gate/up with a Q6_K down) - and are sliced per expert into the
engine's `[gate rows | up rows | down rows]` blob.

`token_embd.weight` and `output.weight` are dead in the drafter: `MtpDrafter` reads the trunk's `token_embd.weight`
and the `NativeHead` directly.  They are skipped by default (~1,080 MB of VRAM saved); pass `--include-embed-head`
only for a standalone/runtime experiment that really needs them.

    python tools/mtp_qwen4_rt.py --gguf mtp-Qwen4-35B-A3B-Q8_0.gguf --out mtp/rt
    python tools/mtp_qwen4_rt.py --gguf mtp-Qwen4-35B-A3B-Q4_K.gguf --out mtp/rt-q4k

Then run the engine with `--mtp mtp/rt --spec 4`.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()
Q = gguf.GGMLQuantizationType

# Native expert block geometry (values per block, bytes per block), matching `iq_row_bytes` in
# src/kernels/cuda/iq_kernels.cu / include/strata/quant/strata-quant-common.h.
EXPERT_BLOCK = {
    int(Q.Q8_0): (32, 34),
    int(Q.Q4_K): (256, 144),
    int(Q.Q5_K): (256, 176),
    int(Q.Q6_K): (256, 210),
}
EXPERT_NAME = {8: "Q8_0", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K"}


def expert_rows(gu_type: int, d_type: int, n_embd: int, n_ff: int) -> tuple[int, int, int]:
    """Return ``(gu_row, d_row, blob_bytes)`` for the native ``[gate | up | down]`` expert blob."""
    gu_qk, gu_bsize = EXPERT_BLOCK[gu_type]
    d_qk, d_bsize = EXPERT_BLOCK[d_type]
    gu_row = (n_embd // gu_qk) * gu_bsize
    d_row = (n_ff // d_qk) * d_bsize
    return gu_row, d_row, 2 * n_ff * gu_row + n_embd * d_row


def q8_0(values: np.ndarray) -> bytes:
    return gguf.quants.quantize(np.ascontiguousarray(values, dtype=np.float32).reshape(-1), Q.Q8_0).tobytes()


def bf16(values: np.ndarray) -> bytes:
    return gguf.quants.quantize(np.ascontiguousarray(values, dtype=np.float32).reshape(-1), Q.BF16).tobytes()


def f32(values: np.ndarray) -> bytes:
    return np.ascontiguousarray(values, dtype="<f4").reshape(-1).tobytes()


class Out:
    def __init__(self, path: Path):
        self.path = path
        self.lines: list[str] = []
        self.off = 0
        self.f = open(path / "dense.bin", "wb")

    def add(self, name: str, kind: str, rows: int, cols: int, raw: bytes) -> None:
        pad = (-self.off) % 256
        if pad:
            self.f.write(b"\0" * pad)
            self.off += pad
        self.f.write(raw)
        self.lines.append(f"{name} {kind} {rows} {cols} {self.off} {len(raw)}")
        self.off += len(raw)

    def close(self) -> int:
        self.f.close()
        (self.path / "dense.txt").write_text("\n".join(self.lines) + "\n", encoding="utf-8")
        return self.off


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--plus-one-norms", action="store_true",
                    help="GemmaRMSNorm weights are stored as w-1: add 1 before writing (the Flash-Next checkpoint's convention)")
    ap.add_argument("--include-embed-head", action="store_true",
                    help="also write token_embd.weight and output.weight (dead for MtpDrafter: it reads the trunk's "
                         "embedding and the NativeHead; including them costs ~1,080 MB of VRAM)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = gguf.GGUFReader(a.gguf)
    T = {t.name: t for t in r.tensors}

    def vals(name: str) -> np.ndarray:
        t = T[name]
        return gguf.quants.dequantize(np.asarray(t.data).reshape(-1), t.tensor_type).astype(np.float32)

    def mat(name: str) -> np.ndarray:
        """numpy [out, in] float32."""
        t = T[name]
        ne0 = int(t.shape[0])
        ne1 = int(t.shape[1]) if len(t.shape) > 1 else 1
        return vals(name).reshape(ne1, ne0)

    def raw_bytes(name: str) -> bytes:
        return np.ascontiguousarray(T[name].data).tobytes()

    def q8_proj(name: str) -> bytes:
        """Q8_0 bytes for a dense projection, losslessly copied when the source is already Q8_0.

        A Q4_K/Q5_K/Q6_K (or F32/BF16) source is dequantized and re-encoded: the runtime's `q8_0` tensors are read
        as 34-byte blocks, so the label must match the bytes.
        """
        t = T[name]
        return raw_bytes(name) if int(t.tensor_type) == int(Q.Q8_0) else q8_0(mat(name))

    def norm_values(name: str) -> np.ndarray:
        v = vals(name)
        return v + 1.0 if a.plus_one_norms else v

    o = Out(out)
    # ---- input branches: eh_proj -> fc_embedding | fc_hidden (columns 0..N-1 = embedding, N..2N-1 = hidden)
    eh = mat("blk.40.nextn.eh_proj.weight")
    n = 2048
    assert eh.shape == (n, 2 * n), eh.shape
    o.add("fc_embedding.weight", "q8_0", n, n, q8_0(eh[:, :n]))
    o.add("fc_hidden.weight", "q8_0", n, n, q8_0(eh[:, n:]))
    o.add("pre_fc_norm_embedding.weight", "f32", 1, n, f32(norm_values("blk.40.nextn.enorm.weight")))
    hn = norm_values("blk.40.nextn.hnorm.weight")
    o.add("pre_fc_norm_hidden.weight", "f32", 1, hn.size, f32(hn))

    # ---- the hc head (the mixer after the MTP block)
    hm = mat("blk.40.nextn.hc_head_down.weight")     # [hc_lr, hc_dim]
    hu = mat("blk.40.nextn.hc_head_up.weight")       # [hc_dim, hc_lr]
    o.add("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", hm.shape[0], hm.shape[1], bf16(hm))
    o.add("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", hu.shape[0], hu.shape[1], bf16(hu))
    hc_norm = norm_values("blk.40.nextn.hc_head_norm.weight")
    o.add("hyper_connection_mixer.hc_norm.weight", "f32", 1, hc_norm.size, f32(hc_norm))

    # ---- attention / FFN hyper-connections: the sidecar fuses down+inject in one [hc_dim, hc_lr+hc] tensor
    def hc_pair(prefix: str, down_inject: str, up: str, norm: str) -> None:
        x = mat(down_inject)                          # [hc_lr + hc, hc_dim]
        lr = x.shape[0] - 4
        o.add(prefix + ".input_mix_weight_down.weight", "bf16", lr, x.shape[1], bf16(x[:lr]))
        o.add(prefix + ".block_inject_weight.weight", "bf16", 4, x.shape[1], bf16(x[lr:]))
        u = mat(up)
        o.add(prefix + ".input_mix_weight_up.weight", "bf16", u.shape[0], u.shape[1], bf16(u))
        g = norm_values(norm)
        o.add(prefix + ".hc_norm.weight", "f32", 1, g.size, f32(g))

    hc_pair("attn_hyper_connection", "blk.40.hc_attn_down_inject.weight", "blk.40.hc_attn_up.weight",
            "blk.40.hc_attn_norm.weight")
    hc_pair("mlp_hyper_connection", "blk.40.hc_ffn_down_inject.weight", "blk.40.hc_ffn_up.weight",
            "blk.40.hc_ffn_norm.weight")

    # ---- attention projections (Q8_0 in the Q8_0 file; normalized to Q8_0 from Q4_K/Q5_K/Q6_K) and their norms
    for src, dst in (("blk.40.attn_q.weight", "self_attn.q_proj.weight"),
                     ("blk.40.attn_k.weight", "self_attn.k_proj.weight"),
                     ("blk.40.attn_v.weight", "self_attn.v_proj.weight"),
                     ("blk.40.attn_output.weight", "self_attn.o_proj.weight")):
        t = T[src]
        o.add(dst, "q8_0", int(t.shape[1]), int(t.shape[0]), q8_proj(src))
    for src, dst in (("blk.40.attn_q_norm.weight", "self_attn.q_norm.weight"),
                     ("blk.40.attn_k_norm.weight", "self_attn.k_norm.weight")):
        g = norm_values(src)
        o.add(dst, "f32", 1, g.size, f32(g))

    # ---- the shared expert, its gate, and the router
    for src, dst in (("blk.40.ffn_gate_shexp.weight", "mlp.shared_expert.gate_proj.weight"),
                     ("blk.40.ffn_up_shexp.weight", "mlp.shared_expert.up_proj.weight")):
        t = T[src]
        o.add(dst, "q8_0", int(t.shape[1]), int(t.shape[0]), q8_proj(src))
    t = T["blk.40.ffn_down_shexp.weight"]
    o.add("mlp.shared_expert.down_proj.weight", "q8_0", int(t.shape[1]), int(t.shape[0]),
          q8_proj("blk.40.ffn_down_shexp.weight"))
    # the runtime reads both of these through bf16(): the router scores and the shared-expert gate are BF16
    rg = mat("blk.40.ffn_gate_inp.weight")
    o.add("mlp.gate.weight", "bf16", rg.shape[0], rg.shape[1], bf16(rg))
    sg = vals("blk.40.ffn_gate_inp_shexp.weight")
    o.add("mlp.shared_expert_gate.weight", "bf16", 1, sg.size, bf16(sg))

    # ---- embedding / head (dead for MtpDrafter: it reads the trunk's token_embd and the NativeHead)
    if a.include_embed_head:
        for src in ("token_embd.weight", "output.weight"):
            t = T[src]
            o.add(src, "q8_0", int(t.shape[1]), int(t.shape[0]), q8_proj(src))

    dense_bytes = o.close()

    # ---- routed experts: gate/up/down per expert -> the native [gate | up | down] blob, bytes kept in the GGUF's
    # own quantization (Q8_0/Q4_K/Q5_K/Q6_K; gate/up and down may differ), which the engine's kernels read directly.
    gt, ut, dt = T["blk.40.ffn_gate_exps.weight"], T["blk.40.ffn_up_exps.weight"], T["blk.40.ffn_down_exps.weight"]
    gu_type, d_type = int(gt.tensor_type), int(dt.tensor_type)
    if int(ut.tensor_type) != gu_type:
        raise SystemExit(f"gate experts are {EXPERT_NAME.get(gu_type, gu_type)}, up experts are "
                         f"{EXPERT_NAME.get(int(ut.tensor_type), int(ut.tensor_type))}")
    for name, ty in (("gate/up", gu_type), ("down", d_type)):
        if ty not in EXPERT_BLOCK:
            raise SystemExit(f"{name} experts are {EXPERT_NAME.get(ty, ty)}; supported: "
                             + ", ".join(EXPERT_NAME[t] for t in EXPERT_BLOCK))
    ne = int(gt.shape[2])
    h, ff = int(gt.shape[0]), int(gt.shape[1])
    gu_row, d_row, blob = expert_rows(gu_type, d_type, h, ff)
    assert gt.data.nbytes == ne * ff * gu_row, (gt.data.nbytes, ne, ff, gu_row)
    assert ut.data.nbytes == ne * ff * gu_row, (ut.data.nbytes, ne, ff, gu_row)
    assert dt.data.nbytes == ne * h * d_row, (dt.data.nbytes, ne, h, d_row)
    gbytes = np.ascontiguousarray(gt.data).reshape(ne, ff, gu_row)
    ubytes = np.ascontiguousarray(ut.data).reshape(ne, ff, gu_row)
    dbytes = np.ascontiguousarray(dt.data).reshape(ne, h, d_row)
    with open(out / "experts.bin", "wb") as f:
        for e in range(ne):
            f.write(gbytes[e].tobytes())
            f.write(ubytes[e].tobytes())
            f.write(dbytes[e].tobytes())
    (out / "experts.txt").write_text(
        "format native\n"
        f"gu_type {gu_type}\n"
        f"d_type {d_type}\n"
        f"n_expert {ne}\n"
        f"n_embd {h}\n"
        f"n_ff {ff}\n"
        f"blob_bytes {blob}\n",
        encoding="utf-8")
    print(f"wrote {out}: dense.bin {dense_bytes} B ({len(o.lines)} tensors), experts.bin {ne * blob} B "
          f"({ne} x {blob} B {EXPERT_NAME[gu_type]}/{EXPERT_NAME[d_type]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
