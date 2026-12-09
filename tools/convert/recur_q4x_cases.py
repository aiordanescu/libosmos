"""recur_q4x_cases.py - reference cases for the q4x loop adapters' ops (include/osmos/gpu/recur_bridge_ops.h,
recur_ops.h; their CPU reference include/osmos/recur/ref.h), computed on the CPU in F32 by the references' own
modules, fixed seeds:

  alesha-v3   jasontitus/loopedqwen-next (MIT) src/looped_qwen_next/loop_math.py: LoopNextConfig.from_dict (the pass
              slots), FourStreamWorkspaceEntry, GroupedCrossPassMixer, HorizonLoRALinear (fp32 eval),
              apply_loop_cd_hidden
  Loop4-HC    0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B (Apache-2.0) loop4hc/modules.py: DepthAttnResWorkspaceEntry,
              DepthAttnResCrossPassMixer, apply_loop_cd_hidden

    python3 tools/convert/recur_q4x_cases.py --v3-ref <loopedqwen-next>/src/looped_qwen_next/loop_math.py \\
        --l4hc-ref <Loop4-HC>/loop4hc/modules.py [--real <dir: titus/, xupremix/, loop4hc/>] \\
        [--out ~/osmos-oracle/recur-cases]

Each case runs an adapter FILE through the osmos side (loader, fold, op), so the cases hold the loaders' pass slots,
the fold's gates and value-head order, and the ops at once. Two kinds of adapter:
  synthetic   written here at Qwen4-35B-A3B's widths (4 streams of 2048, rank 128, 32 value heads over 16 key heads)
              with every parameter random (so every term shows): v3_titus (rms_match, delta_rms_match,
              max_trained_passes 3), v3_alesha (mul_ref_rms, no delta RMS match, no cap), l4hc (two mixers)
  real        (--real) Titus's ckpt_best_alesha_v3, xupremix's ckpt_final, Loop4-HC's FP32 and BF16 exports: their
              own weights, the inputs random

Files: <out>/cases.txt, a line a case (kind, dir, adapter, what, T, p; tests/recur_cases.h reads it), the adapters
under <out>/adapters/ (a real one "@real/<path>": OSMOS_TEST_RECUR's), and each array a QDMP file
(tests/gpu/q4x_ref.h's: "QDMP", u32 dims, 4 x i64 ne innermost first, F32 values) <case>/<array>.bin. Each case has a
mutation (mut.bin: the formula a kernel must not compute) for the tests to see one fail: the entry's input halves
swapped, the mixer's gates swapped, Loop4-HC's slot biases all the anchor's, a LoRA's scale 1, LoopCD's omega negated.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import struct
import sys

import torch
from safetensors.torch import load_file, save_file

ap = argparse.ArgumentParser()
ap.add_argument("--v3-ref", required=True, help="loopedqwen-next's src/looped_qwen_next/loop_math.py")
ap.add_argument("--l4hc-ref", required=True, help="Loop4-HC's loop4hc/modules.py")
ap.add_argument("--real", default=None, help="the real adapters' root: titus/, xupremix/, loop4hc/")
ap.add_argument("--out", default=os.path.expanduser("~/osmos-oracle/recur-cases"))
args = ap.parse_args()


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m  # dataclasses look their module up
    spec.loader.exec_module(m)
    return m


V3 = module(args.v3_ref, "loop_math")
L4 = module(args.l4hc_ref, "loop4hc_modules")
torch.set_grad_enabled(False)

HC, DIM, RANK, ROWS = 4, 2048, 128, 7
D = HC * DIM
KH, VH, KDIM, VDIM = 16, 32, 128, 128  # Qwen4-35B-A3B's Gated DeltaNet: key heads, value heads, their dims
TOKENS, LORA_TOKENS = 5, 6
lines: list[str] = []


def dump(case, name, t):
    t = t.detach().to(torch.float32).contiguous()
    ne = list(reversed(t.shape)) + [1] * (4 - t.dim())
    d = os.path.join(args.out, case)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, name + ".bin"), "wb") as f:
        f.write(b"QDMP" + struct.pack("<I", t.dim()) + struct.pack("<4q", *ne))
        f.write(t.numpy().tobytes())


def tiled_rows(t, row0, dv):
    """llama.cpp's v-head reorder of rows [row0, row0 + VH dv): grouped (k R + r) to tiled (r K + k)"""
    blk = t[row0:row0 + VH * dv]
    rest = blk.shape[1:]
    blk = blk.reshape(KH, VH // KH, dv, *rest).transpose(0, 1).reshape(VH * dv, *rest)
    return torch.cat([t[:row0], blk, t[row0 + VH * dv:]], 0)


# ------------------------------------------------------------------ alesha-v3

def v3_cfg(side):
    return V3.LoopNextConfig.from_dict(side)


def v3_entry(st, side):
    cfg = v3_cfg(side)
    e = V3.FourStreamWorkspaceEntry(HC, DIM, RANK, max_extra_passes=st["workspace_entry.g_state_pass"].shape[0],
                                    per_pass_conditioning=True, s_hat_mode=cfg.s_hat_mode,
                                    delta_rms_match=cfg.delta_rms_match)
    p = "workspace_entry."
    e.norm_s.weight.copy_(st[p + "norm_s.weight"].float().reshape(HC, DIM) - 1.0)
    e.norm_a.weight.copy_(st[p + "norm_a.weight"].float().reshape(HC, DIM) - 1.0)
    e.entry_a.copy_(st[p + "entry_a"].float())
    e.entry_b.copy_(st[p + "entry_b"].float())
    for g in ("g_state", "g_mix"):
        getattr(e, g + "_base").copy_(st[p + g + "_base"].float().reshape(HC, DIM))
        for k in ("pass", "rem"):
            getattr(e, f"{g}_{k}").copy_(st[f"{p}{g}_{k}"].float().reshape(-1, HC, DIM))
    return cfg, e.eval()


def v3_mixer(st, side, step):
    cfg = v3_cfg(side)
    p = f"core_steps.{step}.mixer."
    m = V3.GroupedCrossPassMixer(HC, DIM, RANK, max_extra_passes=st[p + "gamma_pass"].shape[0],
                                 per_pass_conditioning=True, delta_rms_match=cfg.delta_rms_match)
    m.norm.weight.copy_(st[p + "norm.weight"].float().reshape(HC, DIM) - 1.0)
    m.mix_a.copy_(st[p + "mix_a"].float())
    m.mix_b.copy_(st[p + "mix_b"].float())
    m.gamma.copy_(st[p + "gamma"].float().reshape(HC, DIM))
    m.delta_kappa.copy_(st[p + "delta_kappa"].float().reshape(HC, DIM))
    for a, b in (("gamma_pass", "gamma_pass"), ("gamma_rem", "gamma_rem"), ("dkappa_pass", "dkappa_pass"),
                 ("dkappa_rem", "dkappa_rem")):
        getattr(m, a).copy_(st[p + b].float().reshape(-1, HC, DIM))
    return cfg, m.eval()


def case_v3_entry(name, path, st, side, T, p):
    cfg, e = v3_entry(st, side)
    pe, re_ = cfg.pass_indices(p, T)
    anchor = torch.randn(TOKENS, D)
    s = torch.randn(TOKENS, D) * 1.7 + 0.4 * anchor
    out = e(anchor, s, pe, re_)
    dump(name, "anchor", anchor), dump(name, "s", s), dump(name, "out", out)
    half = e.entry_a.shape[1] // 2
    e.entry_a.copy_(torch.cat([e.entry_a[:, half:], e.entry_a[:, :half]], 1))
    dump(name, "mut", e(anchor, s, pe, re_))
    lines.append(f"v3_entry {name} {path} 0 {T} {p}")


def case_v3_mixer(name, path, st, side, step, bridge, T, p):
    cfg, m = v3_mixer(st, side, step)
    pe, re_ = cfg.pass_indices(p, T)
    x = torch.randn(TOKENS, D)
    mp = torch.randn(TOKENS, D) * 0.6 + 0.5 * x
    out = m(x, mp, pe, re_)
    dump(name, "x", x), dump(name, "m", mp), dump(name, "out", out)
    g, dk = m.gamma.clone(), m.delta_kappa.clone()
    m.gamma.copy_(dk), m.delta_kappa.copy_(g)
    gp, dp, gr, dr = m.gamma_pass.clone(), m.dkappa_pass.clone(), m.gamma_rem.clone(), m.dkappa_rem.clone()
    m.gamma_pass.copy_(dp), m.dkappa_pass.copy_(gp), m.gamma_rem.copy_(dr), m.dkappa_rem.copy_(gr)
    dump(name, "mut", m(x, mp, pe, re_))
    lines.append(f"v3_mixer {name} {path} {bridge} {T} {p}")


SITES = {  # osmos's canonical name: (HF path, value-head rows (row0, dv) or "in" for out_proj's input, or None)
    "lin.qkv": ("linear_attn.in_proj_qkv", (2 * KH * KDIM, VDIM)),
    "lin.z": ("linear_attn.in_proj_z", (0, VDIM)),
    "lin.a": ("linear_attn.in_proj_a", (0, 1)),
    "lin.b": ("linear_attn.in_proj_b", (0, 1)),
    "lin.out": ("linear_attn.out_proj", "in"),
    "attn.q": ("self_attn.q_proj", None),
    "attn.k": ("self_attn.k_proj", None),
    "attn.v": ("self_attn.v_proj", None),
    "attn.o": ("self_attn.o_proj", None),
    "moe.router": ("mlp.gate", None),
    "shexp.gate": ("mlp.shared_expert.gate_proj", None),
    "shexp.up": ("mlp.shared_expert.up_proj", None),
    "shexp.down": ("mlp.shared_expert.down_proj", None),
}


def case_lora(name, path, st, side, layer, site, T, p):
    cfg = v3_cfg(side)
    core = cfg.core_start <= layer < cfg.core_end
    pfx = (f"core_steps.{layer - cfg.core_start}.layer." if core else f"coda.{layer - cfg.core_end}.") + SITES[site][0]
    a, b = st[pfx + ".lora_a"].float(), st[pfx + ".lora_b"].float()
    rank, n_in, n_out = a.shape[0], a.shape[1], b.shape[0]

    def run(alpha):
        base = torch.nn.Linear(n_in, n_out, bias=False)
        base.weight.zero_()
        lin = V3.HorizonLoRALinear(base, rank, alpha=alpha, max_extra_passes=ROWS if core else 0,
                                   per_pass_conditioning=core, fp32_eval=True)
        lin.lora_a.copy_(a), lin.lora_b.copy_(b)
        if core:
            lin.pass_delta.copy_(st[pfx + ".pass_delta"].float()), lin.rem_delta.copy_(st[pfx + ".rem_delta"].float())
            lin.set_context(True, *cfg.pass_indices(p, T))
        else:
            lin.set_context(True, None, None)
        return lin.eval()(x)

    x = torch.randn(LORA_TOKENS, n_in)
    y, mut = run(cfg.lora_alpha), run(float(rank))
    vh = SITES[site][1]
    if vh == "in":  # the GGUF's input order: the same values, its columns tiled
        x = tiled_rows(x.t(), 0, VDIM).t()
    elif vh is not None:
        y, mut = tiled_rows(y.t(), *vh).t(), tiled_rows(mut.t(), *vh).t()
    dump(name, "x", x), dump(name, "out", y), dump(name, "mut", mut)
    lines.append(f"lora {name} {path} {layer}:{site} {T if core else 0} {p if core else 0}")


def case_cd(name, mod, omega, rms_mode):
    fin = torch.randn(TOKENS, D)
    ref = fin * 0.7 + torch.randn(TOKENS, D) * 0.5
    if mod is V3:
        out = V3.apply_loop_cd_hidden(fin, ref, omega, hc_count=HC, rms_mode=rms_mode)
        mut = V3.apply_loop_cd_hidden(fin, ref, -omega, hc_count=HC, rms_mode=rms_mode)
    else:
        out, mut = L4.apply_loop_cd_hidden(fin, ref, omega, hc_count=HC), L4.apply_loop_cd_hidden(fin, ref, -omega, hc_count=HC)
    dump(name, "fin", fin), dump(name, "ref", ref), dump(name, "out", out), dump(name, "mut", mut)
    lines.append(f"cd {name} - {'global' if rms_mode == 'global' else 'stream'} 0 0 {omega!r}")


# ------------------------------------------------------------------ Loop4-HC

def l4_bridge(st, side, prefix, entry):
    E = side["max_trained_passes"] - 1
    cls = L4.DepthAttnResWorkspaceEntry if entry else L4.DepthAttnResCrossPassMixer
    m = cls(HC, DIM, rank=side["entry_rank" if entry else "mixer_rank"], query_dim=64, max_extra_passes=E, eps=1e-6)
    for k, prm in m.named_parameters():
        prm.copy_(st[prefix + k].float())
    return m.eval()


def case_hist(name, path, st, side, bridge, layer, T, p):
    entry = layer is None
    m = l4_bridge(st, side, "workspace_entry." if entry else f"cross_pass_mixers.{layer}.", entry)
    base = torch.randn(TOKENS, D)
    prev = [torch.randn(TOKENS, D) * (0.5 + 0.4 * j) + 0.3 * base for j in range(p)]
    out = m(base, prev, p_idx=p - 1, rem_idx=T - 1 - p)
    dump(name, "base", base), dump(name, "out", out)
    for j, t in enumerate(prev):
        dump(name, f"prev{j}", t)
    b0 = m.anchor_logit_bias if entry else m.self_logit_bias
    m.slot_bias.copy_(b0.unsqueeze(0).expand_as(m.slot_bias))
    dump(name, "mut", m(base, prev, p_idx=p - 1, rem_idx=T - 1 - p))
    lines.append(f"hist {name} {path} {bridge} {T} {p}")


# ------------------------------------------------------------------ synthetic adapters

def rnd(*shape, s=1.0):
    return torch.randn(*shape) * s


def write(rel, tensors, side):
    path = os.path.join(args.out, "adapters", rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    save_file({k: v.contiguous() for k, v in tensors.items()}, path)
    with open(path[: -len(".safetensors")] + ".json", "w") as f:
        json.dump(side, f, indent=2)
    return "adapters/" + rel, tensors


def v3_synthetic(rel, titus):
    t = {}
    p = "workspace_entry."
    t[p + "norm_s.weight"] = 1.0 + rnd(D, s=0.2)
    t[p + "norm_a.weight"] = 1.0 + rnd(D, s=0.2)
    t[p + "entry_a"] = rnd(RANK, 2 * D, s=(2 * D) ** -0.5)
    t[p + "entry_b"] = rnd(D, RANK, s=RANK ** -0.5)
    for g in ("g_state", "g_mix"):
        t[p + g + "_base"] = rnd(D, s=0.5)
        t[p + g + "_pass"], t[p + g + "_rem"] = rnd(ROWS, D, s=0.5), rnd(ROWS, D, s=0.5)
    m = "core_steps.3.mixer."  # layer 15
    t[m + "norm.weight"] = 1.0 + rnd(D, s=0.2)
    t[m + "mix_a"], t[m + "mix_b"] = rnd(RANK, D, s=D ** -0.5), rnd(D, RANK, s=RANK ** -0.5)
    for g in ("gamma", "delta_kappa"):
        t[m + g] = rnd(D, s=0.4)
    for g in ("gamma_pass", "gamma_rem", "dkappa_pass", "dkappa_rem"):
        t[m + g] = rnd(ROWS, D, s=0.4)
    loras = [("core_steps.0.layer.", ["lin.qkv", "lin.z", "lin.a", "lin.b", "lin.out", "moe.router", "shexp.down"]),
             ("core_steps.3.layer.", ["attn.q", "attn.o"]), ("coda.0.", ["lin.qkv", "lin.out"])]
    dims = {"lin.qkv": (DIM, 2 * KH * KDIM + VH * VDIM), "lin.z": (DIM, VH * VDIM), "lin.a": (DIM, VH),
            "lin.b": (DIM, VH), "lin.out": (VH * VDIM, DIM), "attn.q": (DIM, 2 * 16 * 256), "attn.o": (16 * 256, DIM),
            "moe.router": (DIM, 256), "shexp.down": (512, DIM)}
    for pfx, sites in loras:
        for s in sites:
            n_in, n_out = dims[s]
            q = pfx + SITES[s][0]
            t[q + ".lora_a"], t[q + ".lora_b"] = rnd(16, n_in, s=n_in ** -0.5), rnd(n_out, 16, s=0.05)
            if pfx.startswith("core"):
                t[q + ".pass_delta"], t[q + ".rem_delta"] = rnd(ROWS, 16, s=0.3), rnd(ROWS, 16, s=0.3)
    lc = {"mode": "gated_workspace", "core_start": 12, "core_end": 28, "num_passes": 3, "max_passes": 8,
          "hc_count": HC, "hidden_size": DIM, "entry_rank": RANK, "mixer_rank": RANK, "lora_rank": 16,
          "coda_lora_rank": 16, "router_lora_rank": 16, "lora_alpha": 32.0, "coda_lora_layers": 8,
          "per_pass_conditioning": True, "mixer_layers": [15], "mixer_source": "core_exit",
          "loop_cd_omega": 0.15, "loop_cd_ref": "prev"}
    if titus:
        lc.update({"max_trained_passes": 3, "s_hat_mode": "rms_match", "delta_rms_match": True,
                   "loop_cd_rms_mode": "per_stream"})
    side = {"version": 3, "arch": "qwen4_exp", "loop_config": lc, "num_tensors": len(t)}
    path, _ = write(rel, t, side)
    return path, t, side


def l4_synthetic(rel):
    t = {}
    E = 3

    def common(p, entry):
        t[p + "q_proj"], t[p + "k_proj"] = rnd(HC, DIM, 64, s=DIM ** -0.5), rnd(HC, DIM, 64, s=DIM ** -0.5)
        t[p + "q_pass_emb"], t[p + "q_rem_emb"] = rnd(E, HC, 64, s=0.5), rnd(E, HC, 64, s=0.5)
        t[p + ("anchor_logit_bias" if entry else "self_logit_bias")] = rnd(HC, s=0.8)
        t[p + "slot_bias"] = rnd(E, HC, s=0.8)
        for g in (("g_open", "g_mix") if entry else ("g_state", "gamma")):
            t[p + g + "_base"], t[p + g + "_pass"], t[p + g + "_rem"] = rnd(HC, DIM, s=0.5), rnd(E, HC, DIM, s=0.5), rnd(E, HC, DIM, s=0.5)

    common("workspace_entry.", True)
    t["workspace_entry.norm_s.weight"], t["workspace_entry.norm_a.weight"] = rnd(HC, DIM, s=0.2), rnd(HC, DIM, s=0.2)
    t["workspace_entry.entry_a"], t["workspace_entry.entry_b"] = rnd(RANK, 2 * D, s=(2 * D) ** -0.5), rnd(D, RANK, s=RANK ** -0.5)
    for l in (15, 27):
        p = f"cross_pass_mixers.{l}."
        common(p, False)
        t[p + "norm.weight"] = rnd(HC, DIM, s=0.2)
        t[p + "mix_a"], t[p + "mix_b"] = rnd(RANK, D, s=D ** -0.5), rnd(D, RANK, s=RANK ** -0.5)
    side = {"version": "loop4-hc-v3.0-zero-lora", "base_model_id": "Qwen/Qwen4-35B-A3B", "num_hidden_layers": 40,
            "hidden_size": DIM, "hc_count": HC, "num_experts": 256, "core_start": 12, "core_end": 28,
            "coda_lora_layers": 8, "mixer_layers": [15, 27], "entry_rank": RANK, "mixer_rank": RANK, "query_dim": 64,
            "max_trained_passes": 4, "anchor_logit_init": -1.1, "lora_rank": 0, "lora_alpha": 32.0,
            "coda_lora_rank": 0, "router_lora_rank": 0, "router_lora_alpha": 16.0, "per_pass_conditioning": True,
            "rms_eps": 1e-06}
    path, _ = write(rel, t, side)
    return path, t, side


def side_of(path):
    with open(path[: -len(".safetensors")] + ".json") as f:
        return json.load(f)


torch.manual_seed(4135)
for rel, titus in (("v3_titus/ckpt.safetensors", True), ("v3_alesha/ckpt.safetensors", False)):
    path, st, side = v3_synthetic(rel, titus)
    tag = "v3t" if titus else "v3a"
    case_v3_entry(f"{tag}_entry_T3p1", path, st, side, 3, 1)
    case_v3_entry(f"{tag}_entry_T3p2", path, st, side, 3, 2)
    case_v3_entry(f"{tag}_entry_T8p7", path, st, side, 8, 7)
    case_v3_mixer(f"{tag}_mixer15_T3p2", path, st, side, 3, 1, 3, 2)
    case_v3_mixer(f"{tag}_mixer15_T8p6", path, st, side, 3, 1, 8, 6)
    for layer, site in ((12, "lin.qkv"), (12, "lin.z"), (12, "lin.a"), (12, "lin.b"), (12, "lin.out"),
                        (12, "moe.router"), (12, "shexp.down"), (15, "attn.q"), (15, "attn.o"), (28, "lin.qkv"),
                        (28, "lin.out")):
        case_lora(f"{tag}_lora{layer}_{site}", path, st, side, layer, site, 3, 2)
path, st, side = l4_synthetic("l4hc/l4.safetensors")
for T, p in ((4, 1), (4, 2), (4, 3), (8, 7)):
    case_hist(f"l4_entry_T{T}p{p}", path, st, side, 0, None, T, p)
case_hist("l4_mixer15_T4p3", path, st, side, 1, 15, 4, 3)
case_hist("l4_mixer27_T2p1", path, st, side, 2, 27, 2, 1)
case_hist("l4_mixer27_T8p7", path, st, side, 2, 27, 8, 7)
case_cd("cd_v3_global", V3, 0.15, "global")
case_cd("cd_v3_stream", V3, 0.3, "per_stream")
case_cd("cd_l4hc", L4, 0.15, "per_stream")

if args.real:
    R = args.real
    tp = "titus/ckpt_best_alesha_v3.safetensors"
    st, side = load_file(os.path.join(R, tp)), side_of(os.path.join(R, tp))
    case_v3_entry("real_titus_entry_T3p1", "@real/" + tp, st, side, 3, 1)
    case_v3_entry("real_titus_entry_T3p2", "@real/" + tp, st, side, 3, 2)
    case_v3_mixer("real_titus_mixer15_T3p2", "@real/" + tp, st, side, 3, 1, 3, 2)
    xp = "xupremix/ckpt_final.safetensors"
    st, side = load_file(os.path.join(R, xp)), side_of(os.path.join(R, xp))
    case_v3_entry("real_xup_entry_T4p1", "@real/" + xp, st, side, 4, 1)
    case_v3_mixer("real_xup_mixer12_T2p1", "@real/" + xp, st, side, 0, 1, 2, 1)
    for layer, site, T, p in ((12, "lin.qkv", 4, 2), (12, "lin.z", 4, 2), (12, "lin.a", 4, 2), (12, "lin.b", 4, 2),
                              (12, "lin.out", 4, 2), (12, "moe.router", 3, 1), (12, "shexp.down", 3, 1),
                              (15, "attn.q", 3, 1), (15, "attn.o", 3, 1), (28, "lin.z", 0, 0), (31, "attn.k", 0, 0),
                              (28, "moe.router", 0, 0)):
        case_lora(f"real_xup_lora{layer}_{site}", "@real/" + xp, st, side, layer, site, T, p)
    for prec, T, p, layer, bridge in (("fp32", 3, 2, None, 0), ("fp32", 3, 1, 15, 1), ("bf16", 4, 3, None, 0)):
        lp = f"loop4hc/loop4hc_v30_qwen4_35b_zero_lora_{prec}.safetensors"
        st, side = load_file(os.path.join(R, lp)), side_of(os.path.join(R, lp))
        case_hist(f"real_l4_{prec}_{'entry' if layer is None else f'mixer{layer}'}_T{T}p{p}", "@real/" + lp, st, side,
                  bridge, layer, T, p)

with open(os.path.join(args.out, "cases.txt"), "w") as f:
    f.write("\n".join(lines) + "\n")
print(f"{len(lines)} cases in {args.out}")
