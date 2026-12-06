"""recur_cases.py - reference cases for the recur module's GPU ops (include/osmos/gpu/recur_ops.h; #93's
ds4_loop_cases.py, moved): R5-A's under <out>/r5a, each run
through the reference's own math (jasontitus/dsv41-loop-eval, MIT: vllm_loop/dsv41_loop/math_ops.py - entry_apply,
loop_cd, lora_delta, grouped_wo_a_lora_delta) on the CPU in F32, at DeepSeek-V4.1-Flash's sizes, with the adapter's
own weights (sliderforthewin/Looped-DeepSeek-V4.1-Flash) where it has them.

    python tools/convert/recur_cases.py --ref <dsv41-loop-eval>/vllm_loop --adapter <Looped-DeepSeek-V4.1-Flash> \
        [--out ~/osmos-oracle/recur-cases]

Every array a QDMP file (tests/gpu/q4x_ref.h's ref_read: "QDMP", u32 dims, 4 x i64 ne, F32 values) named
r5a/<case>/<array>.bin, ne GGUF's order (the innermost first: torch's shape reversed). The streams are F32 (osmos's), so
the reference's rounding to the anchor's dtype is the identity here: the cases hold the formulas, not BF16.

  entry       WorkspaceEntry of 5 tokens x 4 streams x 5120: the adapter's entry.p1 (gs, gm, a [10240, 128],
              b [128, 5120]); anchor and s of different scales (the prelude's output and a pass's)
  entry_p2    the same, entry.p2's weights, s a pass further (its scale again)
  cd_0.3      LoopCD-Hidden, omega 0.3 (the low-bit checkpoint's), 20 rows of 5120
  cd_0.5      omega 0.5
  lora_<site> each site of layer 24's adapter at its real shape, 6 tokens: x, and delta = lora_delta(x, a, b, 2.0)
              (wo_a: grouped_wo_a_lora_delta over its 8 groups, x rounded to f16 as wo_a's own input is)

and a mutation of each - the formula each kernel must not compute - for the test to see it fail:
  entry/mut_swap   the pair's halves swapped ([anchor, s] for [s, anchor])
  cd_0.3/mut_sign  omega's sign flipped
  lora_*/mut_scale the scale 1, not alpha / rank
"""
from __future__ import annotations

import argparse
import json
import os
import struct
import sys

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--ref", required=True, help="dsv41-loop-eval's vllm_loop directory (its dsv41_loop package)")
ap.add_argument("--adapter", required=True, help="the adapter's root (loop.json, entry.safetensors, core/, coda/)")
ap.add_argument("--out", default=os.path.expanduser("~/osmos-oracle/recur-cases"))
args = ap.parse_args()
sys.path.insert(0, args.ref)
from dsv41_loop import math_ops as M  # noqa: E402

TOKENS = 5
LORA_TOKENS = 6
LAYER = 24
torch.manual_seed(1017)
manifest: dict = {}


def dump(case, name, t):
    t = t.detach().to(torch.float32).contiguous()
    assert t.dim() <= 4, (case, name, t.shape)
    ne = list(reversed(t.shape)) + [1] * (4 - t.dim())
    d = os.path.join(args.out, "r5a", case)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name + ".bin"), "wb") as f:
        f.write(b"QDMP" + struct.pack("<I", t.dim()) + struct.pack("<4q", *ne))
        f.write(t.numpy().tobytes())
    manifest.setdefault(case, {"arrays": {}, "scalars": {}})["arrays"][name] = ne[: t.dim()]


def scalars(case, **kv):
    manifest.setdefault(case, {"arrays": {}, "scalars": {}})["scalars"].update(kv)


bundle = M.load_loop_bundle(args.adapter)
hc, D = bundle.hc_mult, bundle.hidden_size


def entry_case(case, q, s_scale):
    e = bundle.entries[q]
    anchor = torch.randn(TOKENS, hc, D) * 0.8
    s = torch.randn(TOKENS, hc, D) * s_scale + 0.3 * anchor
    out = M.entry_apply(anchor, s, e.gs, e.gm, e.a, e.b)
    for name, t in (("anchor", anchor), ("s", s), ("gs", e.gs), ("gm", e.gm), ("a", e.a), ("b", e.b), ("out", out)):
        dump(case, name, t)
    if q == 1:  # the mutation: the pair's halves swapped
        a_sw = torch.cat((e.a[D:], e.a[:D]), 0)
        dump(case, "mut_swap", M.entry_apply(anchor, s, e.gs, e.gm, a_sw, e.b))
    scalars(case, hc=hc, d=D, rank=int(e.a.shape[1]), zero=bool(e.is_zero))


entry_case("entry", 1, 1.7)
entry_case("entry_p2", 2, 2.9)

for omega in (0.3, 0.5):
    case = f"cd_{omega}"
    fin = torch.randn(4 * TOKENS, D) * 1.3
    ref = 0.7 * fin + 0.4 * torch.randn(4 * TOKENS, D)
    dump(case, "fin", fin), dump(case, "ref", ref), dump(case, "out", M.loop_cd(fin, ref, omega))
    if omega == 0.3:
        dump(case, "mut_sign", M.loop_cd(fin, ref, -omega))
    scalars(case, omega=omega)

layer = bundle.core_lora[LAYER]
scale = bundle.lora_scale
for site in ("wq_a", "wkv", "wq_b", "wo_a", "wo_b", "w1", "w3", "w2"):
    a, b = getattr(layer, site)
    case = f"lora_{site}"
    if site == "wo_a":  # [8, 4096, r], [8, r, 1024]: x [T, 8, 4096] as wo_a's f16 input
        g, gin = a.shape[0], a.shape[1]
        x = (torch.randn(LORA_TOKENS, g, gin) * 0.05).half().float()
        delta = M.grouped_wo_a_lora_delta(x, a, b, scale, torch.float32)
        mut = M.grouped_wo_a_lora_delta(x, a, b, 1.0, torch.float32)
        dump(case, "x", x.reshape(LORA_TOKENS, g * gin)), dump(case, "a", a), dump(case, "b", b)
        dump(case, "delta", delta.reshape(LORA_TOKENS, -1)), dump(case, "mut_scale", mut.reshape(LORA_TOKENS, -1))
        scalars(case, groups=int(g), x16=True)
    else:
        x = torch.randn(LORA_TOKENS, a.shape[0])
        dump(case, "x", x), dump(case, "a", a), dump(case, "b", b)
        dump(case, "delta", M.lora_delta(x, a, b, scale, torch.float32))
        dump(case, "mut_scale", M.lora_delta(x, a, b, 1.0, torch.float32))
        scalars(case, groups=1, x16=False)
    scalars(case, scale=scale)

with open(os.path.join(args.out, "r5a", "cases.json"), "w") as f:
    json.dump(manifest, f, indent=1, sort_keys=True)
print(f"recur_cases: {len(manifest)} R5-A cases -> {args.out}/r5a")
