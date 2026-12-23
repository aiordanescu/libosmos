#!/usr/bin/env python3
"""tools/convert/ds4_liberated_overlay.py - a DeepSeek V4.1 pack's liberated overlay (DESIGN.md, "DeepSeek-1214
liberated"): a published rank-one refusal-direction adapter applied to deepseek-ai's own dense weights, in one overlay with
the stock Q5_K one's other tensors (the engine takes one).

    GGML_LIB=<libggml-base.so> python3 tools/convert/ds4_liberated_overlay.py <pack first shard> <stock overlay> \
        <adapter.gguf> <out.gguf> --scale S --originals a.safetensors [...]

every attn_output_b, ffn_down_shexp and engram_kv the pack has: W + S * (B outer A), W the FP8 original decoded exactly
(ds4_ref_dense.py), rounded once to the type the stock setup runs - the stock overlay's where it has the tensor, else
the pack's. the adapter's routed-expert pairs (ffn_down_exps) are not applied. every other tensor of the stock overlay
keeps its bytes. <out.gguf>.json: the inputs, the scale, each tensor's SHA-256, each edit measured. refused, nothing
written: an adapter not made from these weights, a matrix without its pair, a pair or a stock tensor the pack lacks.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import struct
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds4_ref_dense as R  # noqa: E402  (gguf-py's path too)
from gguf import GGMLQuantizationType, quants  # noqa: E402
import gguf_assemble as A  # noqa: E402
import ggml_quant  # noqa: E402
from qtypes import NAMES  # noqa: E402

ROLES = ("attn_output_b", "ffn_down_shexp", "engram_kv")
NOT_APPLIED = "ffn_down_exps"  # the routed experts, 1- and 2-bit in these packs: AtomicChat's own builds skip them too
F32 = 0
FIT_MIN = 0.99  # the cosine of A and -u'W: 0.99998 at the least over the 1214 adapter's 82 pairs, ~0 on other weights


def role(name):
    m = re.fullmatch(r"blk\.(\d+)\.(\w+)\.weight", name)
    return (int(m[1]), m[2]) if m else (None, None)


def tensors(path):
    return {t[0]: (path, *t[1:]) for t in A.read_shard(path)[4]}  # name: path, dims, type, offset, bytes


def read(t):
    path, _, _, off, nb = t
    with open(path, "rb") as f:
        f.seek(off)
        raw = f.read(nb)
    if len(raw) != nb:
        raise SystemExit(f"{path}: {len(raw)} bytes at {off}, not {nb}: truncated")
    return raw


def sha_file(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def pairs(path):
    """{tensor: (A, B)} of the adapter's applied pairs, B times its alpha / rank"""
    kv = dict(A.read_kv(path))
    if "adapter.lora_alpha" not in kv:
        raise SystemExit(f"{path}: no adapter.lora_alpha: not a LoRA")
    alpha = struct.unpack("<f", kv["adapter.lora_alpha"][-4:])[0]
    ts, out = tensors(path), {}
    for full in ts:
        name, _, half = full.rpartition(".lora_")
        if half not in ("a", "b"):
            raise SystemExit(f"{full}: not a lora_a or a lora_b")
        if role(name)[1] == NOT_APPLIED:
            continue
        ab = [ts.get(f"{name}.lora_{h}") for h in "ab"]
        for h, t in zip("ab", ab):
            if t is None:
                raise SystemExit(f"{name}: its lora_{h} is missing")
            if t[2] != F32 or len(t[1]) != 2 or t[1]["ba".index(h)] != 1:
                raise SystemExit(f"{name}.lora_{h}: type {t[2]}, dims {t[1]}: not one F32 vector (rank one)")
        a, b = (np.frombuffer(read(t), "<f4") for t in ab)
        out[name] = (a, b * np.float32(alpha))
    return out


def plan(pack, stock, edits, src):
    """[(tensor, original, rows, cols, type)], every matrix of ROLES the pack has: checked, before anything is written"""
    for n, t in stock.items():
        if n not in pack or pack[n][1] != t[1]:
            raise SystemExit(f"{n}: the stock overlay's, not the pack's (dims {t[1]})")
    originals = {R.gguf_name(k): k for k in src.local}
    sites = sorted((n for n in pack if role(n)[1] in ROLES), key=role)
    for n in edits:
        if n not in sites:
            raise SystemExit(f"{n}: the adapter's, not a matrix of the pack's this edits")
    out = []
    for n in sites:
        cols, rows = pack[n][1]
        if n not in edits:
            raise SystemExit(f"{n}: the adapter has no pair for it")
        if (len(edits[n][0]), len(edits[n][1])) != (cols, rows):
            raise SystemExit(f"{n}: a pair of {len(edits[n][1])} x {len(edits[n][0])}, the matrix {rows} x {cols}")
        k = originals.get(n)
        if k is None or k[:-len("weight")] + "scale" not in src.local:
            raise SystemExit(f"{n}: its original (weight and scale) is not given")
        if src.meta(k)["shape"] != [rows, cols]:
            raise SystemExit(f"{k}: {src.meta(k)['shape']}, the pack's {rows} x {cols}")
        out.append((n, k, rows, cols, stock.get(n, pack[n])[2]))
    return out


def edit(w, a, b, scale, ty):
    """W + scale * (b outer a) in ty, and what it did: the adapter's fit (a against -u'W, u = b / |b|), and after the
    rounding the share of u'W kept (1 - scale, if a is -u'W) and the whole change against |W|"""
    bb = float(b @ b)
    own = b @ w / bb  # u'W / |b|: what a is the negative of
    fit = float(a @ -own / (np.linalg.norm(a) * np.linalg.norm(own)))
    rows, cols = w.shape
    raw = ggml_quant.quantize(ty, rows, cols, lambda r0, r1: w[r0:r1] + np.float32(scale) * np.outer(b[r0:r1], a))
    got = quants.dequantize(np.frombuffer(raw, np.uint8).reshape(rows, -1), GGMLQuantizationType(ty))
    left = b @ got / bb
    n = float(np.linalg.norm(w))
    return raw, {"fit_cosine": fit, "fit_norm_ratio": float(np.linalg.norm(a) / np.linalg.norm(own)),
                 "kept": float(left @ own / (own @ own)), "left_norm_ratio": float(np.linalg.norm(left) / np.linalg.norm(own)),
                 "edit_over_weight": abs(scale) * float(np.linalg.norm(a)) * bb ** 0.5 / n,
                 "change_over_weight": float(np.linalg.norm(got - w)) / n}


def write_edits(path, sites, edits, src, scale, log):
    """the edited tensors' bytes in one scratch file, each at a 4,096-byte boundary: ({name: tensors()'s shape}, {name: record})"""
    at, made, rec = 0, {}, {}
    with open(path, "wb") as f:
        for n, k, rows, cols, ty in sites:
            raw, m = edit(R.fp8_values(src, k, rows, cols), *edits[n], scale, ty)
            if not np.isfinite(m["fit_cosine"]) or m["fit_cosine"] < FIT_MIN:
                raise SystemExit(f"{n}: cosine {m['fit_cosine']:.4f} of the adapter's A and -u'W: not made from these weights")
            f.seek(at)
            f.write(raw)
            made[n] = (path, (cols, rows), ty, at, len(raw))
            rec[n] = {"from": k, "type": NAMES[ty], "sha256": hashlib.sha256(raw).hexdigest(), **m}
            at = (at + len(raw) + A.BLOCK - 1) // A.BLOCK * A.BLOCK
            log(f"{n} {NAMES[ty]}: fit {m['fit_cosine']:.5f}, kept {m['kept']:+.4f}")
    return made, rec


def assemble(out, stock_path, note, order, rec):
    """order's tensors as one GGUF under the stock overlay's metadata and note, read back against their SHA-256s"""
    kvs = [(k, raw) for k, raw in A.read_kv(stock_path) if k != "osmos.patch"]
    kvs.append(("osmos.patch", A.s("osmos.patch") + struct.pack("<I", 8) + A.s(note)))
    ver, _, _, align, _ = A.read_shard(stock_path)
    A.write_cloned_gguf(out, ver, len(kvs), b"".join(raw for _, raw in kvs), align,
                        [(n, dims, ty, p, off, nb) for n, (p, dims, ty, off, nb) in order])
    got = tensors(out)
    for n, (_, dims, ty, _, nb) in order:
        if (got[n][1], got[n][2], got[n][4]) != (dims, ty, nb) or hashlib.sha256(read(got[n])).hexdigest() != rec[n]["sha256"]:
            raise SystemExit(f"{out}: {n} did not read back")


def build(first, stock_path, adapter, originals, scale, out, log=print):
    if not np.isfinite(scale):
        raise SystemExit(f"--scale must be finite (got {scale})")
    pack = {}
    for p in sorted(glob.glob(first.replace("-00001-of-", "-?????-of-"))):
        pack.update(tensors(p))
    stock, edits, src = tensors(stock_path), pairs(adapter), R.Source({}, originals, None)
    sites = plan(pack, stock, edits, src)
    scratch, part = out + ".edits", out + ".part"
    try:
        made, rec = write_edits(scratch, sites, edits, src, scale, log)
        order = [(n, made.get(n, t)) for n, t in stock.items()] + [(n, made[n]) for n, *_ in sites if n not in stock]
        for n, t in order:
            if n not in made:
                rec[n] = {"from": "stock", "type": NAMES[t[2]], "sha256": hashlib.sha256(read(t)).hexdigest()}
        inputs = {what: {"file": os.path.basename(p), "bytes": os.path.getsize(p), "sha256": sha_file(p)}
                  for what, p in [("pack_first_shard", first), ("stock_overlay", stock_path), ("adapter", adapter)]
                  + [(f"originals_{i}", p) for i, p in enumerate(originals)]}
        note = f"ds4_liberated_overlay.py: scale {scale}, adapter SHA-256 {inputs['adapter']['sha256']}"
        assemble(part, stock_path, note, order, rec)
        record = {"file": os.path.basename(out), "bytes": os.path.getsize(part), "sha256": sha_file(part), "scale": scale,
                  "inputs": inputs, "tensors": {n: rec[n] for n, _ in order}}
        with open(out + ".json.part", "w") as f:
            json.dump(record, f, indent=1)
            f.write("\n")
        os.replace(part, out)
        os.replace(out + ".json.part", out + ".json")
    finally:
        for p in (scratch, part, out + ".json.part"):
            if os.path.exists(p):
                os.remove(p)
    log(f"{out}: {len(order)} tensors, {len(sites)} edited at scale {scale}, {record['bytes'] / 1e9:.2f} GB, {record['sha256']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for x in ("pack", "stock", "adapter", "out"):
        ap.add_argument(x)
    ap.add_argument("--scale", type=float, required=True)
    ap.add_argument("--originals", nargs="+", required=True)
    a = ap.parse_args()
    build(a.pack, a.stock, a.adapter, a.originals, a.scale, a.out)


if __name__ == "__main__":
    main()
