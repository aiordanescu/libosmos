"""DFlash2's reference drafts on Qwen3.8-Flash-Next (tests/gpu/test_q4x_dflash_gpu.hip's fixture, ~/osmos-oracle/
dflash2-chat): z-lab/dflash's model (model.py's DFlash2DraftModel, dflash_generate's greedy loop) in torch, F32, on the
drafter's weights (the converted Q8_0 GGUF dequantized: the test's; or the release's BF16 safetensors) - Qwen's own
Q6_K embedding and output head - fed the target's own taps along a greedy path (oracle/q4x_dflash_capture.hip: layers
5 / 15 / 25 / 35 / 45, the hc streams' mean, captured with the int8 decode off, OSMOS_Q8=0, as the test runs).

a round: the anchor (the last accepted token) and 7 masks embedded, the context's features since the last round
through fc and hidden_norm into each layer's cached K/V, the 5 layers (conv, attention over context + block within the
window, conv; conv, MLP, conv), the norm, the head's logits at the block's positions 1.., the selector's greedy path.
accepted: the drafts matching the path's next tokens; produced accepted + 1; the context then the round's produced
tokens' features. written: rounds.txt (each round's start, produced and drafts), conf.txt (each draft's probability),
hid_r0.bin / hid_r10.bin (those rounds' final hidden, QDMP), ids.txt, prompt.txt, margin.txt (each draft's
selector score lead over the runner-up at its place).

    PYTHONPATH=<llama.cpp>/gguf-py python3 q4x_dflash.py <capture prefix> <P> <Qwen first shard> <drafter> <out dir>

<drafter>: dflash2-Q8_0.gguf (tools/convert/dflash2_gguf.py's) or model.safetensors. the target's taps change with
its numerics (0.26.1: fa256_d4's attention) - the capture and this rerun then, the test's bounds left alone.

another drafter (Qwen4-35B-A3B's DFlash2, test_q4x_dflash_qwen4_gpu's fixture ~/osmos-oracle/dflash2-qwen4): its shape
from its GGUF's dflash2.* keys (or the safetensors' config.json beside it) - width, heads, layers, taps, rope base,
window - and dflash2.attention.causal (config is_causal): causal, a block place attends the context within its own
window and the block's places up to itself (SpecForge's masks.py: qp >= kp and |qp - kp| < window; sglang's DFlash
worker the same, a DECODER extend; llama.cpp's and gufo's dflash the same inside the block); else both ways."""
import json
import os
import struct
import sys

import numpy as np
import torch

from gguf import GGUFReader  # (PYTHONPATH: llama.cpp's gguf-py)
from gguf.quants import dequantize

torch.set_num_threads(16)
DEV = "cuda" if torch.cuda.is_available() else "cpu"  # this torch's ROCm: the Radeon
torch.backends.cuda.matmul.allow_tf32 = False  # f32 as written
if len(sys.argv) != 6:
    sys.exit(__doc__)
pre, P, shard, drafter, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5]
# Qwen3.8-Flash-Next's DFlash2 (the fixture's), unless the drafter's file says otherwise
D, H, KV, HD, FF, EPS, WIN = 2560, 32, 8, 128, 7680, 1e-6, 2048
GROUP, KS, TOPK, MASK = 16, 2, 16, 248077
NL, NT, BASE, CAUSAL = 5, 5, 10000.0, False


def geometry():
    global D, H, KV, HD, FF, EPS, WIN, GROUP, KS, TOPK, MASK, NL, NT, BASE, CAUSAL
    if drafter.endswith(".gguf"):
        r = GGUFReader(drafter)

        def val(k, default=None):
            f = r.fields.get("dflash2." + k)
            if f is None:
                return default
            v = f.parts[f.data[0]] if len(f.data) == 1 else [f.parts[i][0] for i in f.data]
            return v.tolist()[0] if hasattr(v, "tolist") and len(f.data) == 1 else v

        D, H, KV, HD, FF = (int(val(k)) for k in ("embedding_length", "attention.head_count",
                                                  "attention.head_count_kv", "attention.key_length",
                                                  "feed_forward_length"))
        EPS, WIN, BASE = float(val("attention.layer_norm_rms_epsilon")), int(val("attention.sliding_window")), \
            float(val("rope.freq_base"))
        GROUP, KS, TOPK, MASK = (int(val(k)) for k in ("conv.group", "conv.kernel", "selector.top_k", "mask_token_id"))
        NL, NT, CAUSAL = int(val("block_count")), len(val("target_layers")), bool(val("attention.causal", False))
    else:
        c = json.load(open(os.path.join(os.path.dirname(os.path.abspath(drafter)), "config.json")))
        dc = c["dflash_config"]
        D, H, KV, HD, FF, EPS, WIN = (c[k] for k in ("hidden_size", "num_attention_heads", "num_key_value_heads",
                                                     "head_dim", "intermediate_size", "rms_norm_eps", "sliding_window"))
        GROUP, KS, TOPK, MASK = dc["conv_group_size"], dc["conv_kernel_size"], dc["selector_top_k"], dc["mask_token_id"]
        NL, NT, CAUSAL = c["num_hidden_layers"], len(dc["target_layer_ids"]), bool(c.get("is_causal"))
        BASE = float(c["rope_parameters"]["rope_theta"])


geometry()
print(f"drafter: D {D}, {H} / {KV} heads, ff {FF}, {NL} layers, {NT} taps, window {WIN}, rope {BASE:g}, "
      f"{'causal' if CAUSAL else 'both ways'}", flush=True)
ids = [int(x) for x in open(pre + ".ids").read().strip().split(",")]
feat = torch.from_numpy(np.fromfile(pre + ".feat", dtype=np.float32).reshape(-1, NT * D)).to(DEV)
N = feat.shape[0]


def safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
        base = 8 + n
        out = {}
        for k, v in h.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            f.seek(base + a)
            raw = bytearray(f.read(b - a))
            assert v["dtype"] == "BF16"
            out[k] = torch.frombuffer(raw, dtype=torch.bfloat16).reshape(v["shape"]).float().to(DEV)
        return out


import glob  # noqa: E402
import time  # noqa: E402
T0 = time.time()


def mark(what):
    print(f"  [{time.time() - T0:7.1f} s] {what}", flush=True)


def from_gguf(path):  # the converted drafter's (dflash2_gguf.py) weights, dequantized, under the HF names
    names = {"fc.weight": "fc.weight", "hidden_norm.weight": "hidden_norm.weight", "output_norm.weight": "norm.weight",
             "sel_proj.weight": "candidate_selector.hidden_projection.weight",
             "sel_pred.weight": "candidate_selector.predecessor_codebook",
             "sel_succ.weight": "candidate_selector.successor_codebook"}
    per = {"attn_norm": "input_layernorm.weight", "attn_q": "self_attn.q_proj.weight", "attn_k": "self_attn.k_proj.weight",
           "attn_v": "self_attn.v_proj.weight", "attn_output": "self_attn.o_proj.weight",
           "attn_q_norm": "self_attn.q_norm.weight", "attn_k_norm": "self_attn.k_norm.weight",
           "ffn_norm": "post_attention_layernorm.weight", "ffn_gate": "mlp.gate_proj.weight", "ffn_up": "mlp.up_proj.weight",
           "ffn_down": "mlp.down_proj.weight", "attn_conv": "attention_conv.base_kernel",
           "attn_conv_proj": "attention_conv.kernel_projection.weight", "ffn_conv": "mlp_conv.base_kernel",
           "ffn_conv_proj": "mlp_conv.kernel_projection.weight"}
    out = {}
    for t in GGUFReader(path).tensors:
        if t.name.startswith("blk."):
            _, i, rest = t.name.split(".", 2)
            hf = f"layers.{i}." + per[rest[: -len(".weight")]]
        else:
            hf = names[t.name]
        shape = [int(x) for x in reversed(t.shape)]
        out[hf] = torch.from_numpy(np.ascontiguousarray(dequantize(t.data, t.tensor_type)).reshape(shape).astype(np.float32)).to(DEV)
    return out


W = from_gguf(drafter) if drafter.endswith(".gguf") else safetensors(drafter)
mark("the drafter's weights")
CACHE = os.path.join(os.path.dirname(os.path.abspath(pre)), "qwen-embd-head.npz")  # the dequantized tables, once
if os.path.exists(CACHE):
    z = np.load(CACHE)
    emb, head = torch.from_numpy(z["emb"].astype(np.float32)), torch.from_numpy(z["head"].astype(np.float32))
else:
    emb = head = None
    for p in sorted(glob.glob(shard.replace("00001-of", "0000*-of"))):
        for t in GGUFReader(p).tensors:
            if t.name in ("token_embd.weight", "output.weight"):
                mark(f"dequantizing {t.name} ({t.tensor_type.name})")
                m = torch.from_numpy(dequantize(t.data, t.tensor_type).reshape(-1, D).astype(np.float32))
                if t.name == "token_embd.weight":
                    emb = m
                else:
                    head = m
    np.savez(CACHE, emb=emb.numpy(), head=head.numpy())
emb, head = emb.to(DEV), head.to(DEV)
mark("Qwen's embedding and head")
assert emb is not None and head is not None and emb.shape[0] == 248320 and emb.shape[1] == D


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


inv_freq = (1.0 / (BASE ** (torch.arange(0, HD, 2).float() / HD))).to(DEV)


def rope(x, pos):  # x [L, heads, HD], pos [L]
    f = pos.float()[:, None] * inv_freq[None]
    emb_ = torch.cat([f, f], -1)
    cos, sin = emb_.cos()[:, None], emb_.sin()[:, None]
    x1, x2 = x[..., : HD // 2], x[..., HD // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


def conv(x, dyn, base):  # x [L, D], dyn [L, KS, groups], base [KS, D]: _grouped_dynamic_convolve
    L = x.shape[0]
    g = D // GROUP
    blocks = x.view(L, g, GROUP)
    out = torch.zeros_like(blocks)
    for off in range(KS):
        vals = blocks if off == 0 else torch.cat([torch.zeros(off, g, GROUP, device=x.device), blocks[:-off]], 0)
        out = out + base[off].view(1, g, GROUP) * vals + dyn[:, off].view(L, g, 1) * vals
    return out.view(L, D)


def dynamic(x, li, which):
    w = W[f"layers.{li}.{which}.kernel_projection.weight"]
    return (x @ w.T).view(x.shape[0], 2, KS, D // GROUP)


class Draft:
    def __init__(self):
        self.k = [torch.zeros(0, KV, HD, device=DEV) for _ in range(NL)]
        self.v = [torch.zeros(0, KV, HD, device=DEV) for _ in range(NL)]
        self.kpos = torch.zeros(0, dtype=torch.long, device=DEV)

    def context(self, f, pos):  # the context's new features [n, NT D] at positions pos
        th = rms(f @ W["fc.weight"].T, W["hidden_norm.weight"])
        for li in range(NL):
            k = (th @ W[f"layers.{li}.self_attn.k_proj.weight"].T).view(-1, KV, HD)
            v = (th @ W[f"layers.{li}.self_attn.v_proj.weight"].T).view(-1, KV, HD)
            k = rope(rms(k, W[f"layers.{li}.self_attn.k_norm.weight"]), pos)
            self.k[li], self.v[li] = torch.cat([self.k[li], k]), torch.cat([self.v[li], v])
        self.kpos = torch.cat([self.kpos, pos])

    def block(self, toks, pos):  # the block's hidden at its positions [L, D]
        h = emb[torch.tensor(toks, device=DEV)]
        L = h.shape[0]
        for li in range(NL):
            pre = f"layers.{li}."
            r = h
            x = rms(h, W[pre + "input_layernorm.weight"])
            dy = dynamic(x, li, "attention_conv")
            x = conv(x, dy[:, 0], W[pre + "attention_conv.base_kernel"][0])
            q = rope(rms((x @ W[pre + "self_attn.q_proj.weight"].T).view(L, H, HD), W[pre + "self_attn.q_norm.weight"]), pos)
            kn = rope(rms((x @ W[pre + "self_attn.k_proj.weight"].T).view(L, KV, HD), W[pre + "self_attn.k_norm.weight"]), pos)
            vn = (x @ W[pre + "self_attn.v_proj.weight"].T).view(L, KV, HD)
            k, v = torch.cat([self.k[li], kn]), torch.cat([self.v[li], vn])
            kp = torch.cat([self.kpos, pos])
            dist = pos[:, None] - kp[None]
            vis = (dist >= 0) & (dist < WIN) if CAUSAL else dist.abs() < WIN  # causal: up to itself; else both ways
            k, v = k.repeat_interleave(H // KV, 1), v.repeat_interleave(H // KV, 1)
            s = torch.einsum("qhd,khd->hqk", q, k) * HD ** -0.5
            s = s.masked_fill(~vis[None], float("-inf"))
            a = torch.einsum("hqk,khd->qhd", s.softmax(-1), v).reshape(L, H * HD)
            a = a @ W[pre + "self_attn.o_proj.weight"].T
            a = conv(a, dy[:, 1], W[pre + "attention_conv.base_kernel"][1])
            h = r + a
            r = h
            x = rms(h, W[pre + "post_attention_layernorm.weight"])
            dy = dynamic(x, li, "mlp_conv")
            x = conv(x, dy[:, 0], W[pre + "mlp_conv.base_kernel"][0])
            m = torch.nn.functional.silu(x @ W[pre + "mlp.gate_proj.weight"].T) * (x @ W[pre + "mlp.up_proj.weight"].T)
            m = m @ W[pre + "mlp.down_proj.weight"].T
            m = conv(m, dy[:, 1], W[pre + "mlp_conv.base_kernel"][1])
            h = r + m
        return rms(h, W["norm.weight"])


def select(hidden, logits, anchor, margins=None):  # CandidateSelector.select, greedy
    unary, cand = torch.topk(logits, TOPK, dim=-1, sorted=False)
    hp = hidden @ W["candidate_selector.hidden_projection.weight"].T
    pred, path = anchor, []
    for j in range(hidden.shape[0]):
        sc = unary[j] + (W["candidate_selector.predecessor_codebook"][pred] * hp[j]) @ W["candidate_selector.successor_codebook"][cand[j]].T
        if margins is not None:  # the pick's lead over the runner-up (a near tie: a draft another engine may flip)
            top2 = torch.topk(sc, 2).values
            margins.append(float(top2[0] - top2[1]))
        pred = int(cand[j][int(sc.argmax())])
        path.append(pred)
    return path


os.makedirs(OUT, exist_ok=True)
HID_ROUNDS = (0, 10)  # the rounds whose final hidden (all 8 positions, normed) is dumped


def qdmp(name, t):
    a = t.detach().float().cpu().numpy().astype(np.float32)
    ne = list(reversed(a.shape)) + [1] * (4 - a.ndim)
    with open(os.path.join(OUT, name + ".bin"), "wb") as f:
        f.write(b"QDMP" + struct.pack("<I", a.ndim) + struct.pack("<4q", *ne) + a.tobytes())


def run(bs, upto):
    d = Draft()
    d.context(feat[:P], torch.arange(P, device=DEV))
    start, rounds, lines, confs, margins = P, 0, [], [], []
    while start + bs <= upto:
        toks = [ids[start]] + [MASK] * (bs - 1)
        pos = torch.arange(start, start + bs, device=DEV)
        full = d.block(toks, pos)
        if rounds in HID_ROUNDS:
            qdmp(f"hid_r{rounds}", full)
        hid = full[1:]
        lg = hid @ head.T
        mg = []
        drafts = select(hid, lg, ids[start], mg)
        margins.append(" ".join(f"{m:.6g}" for m in mg))
        pr = torch.softmax(lg, -1)
        confs.append(" ".join(f"{float(pr[j, drafts[j]]):.9g}" for j in range(bs - 1)))
        acc = 0
        while acc < bs - 1 and drafts[acc] == ids[start + 1 + acc]:
            acc += 1
        produced = acc + 1
        lines.append(f"{start} {produced} " + " ".join(map(str, drafts)))
        d.context(feat[start:start + produced], torch.arange(start, start + produced, device=DEV))
        start += produced
        rounds += 1
    open(os.path.join(OUT, "rounds.txt"), "w").write("\n".join(lines) + "\n")
    open(os.path.join(OUT, "conf.txt"), "w").write("\n".join(confs) + "\n")
    open(os.path.join(OUT, "margin.txt"), "w").write("\n".join(margins) + "\n")  # (each place's, as conf.txt)
    open(os.path.join(OUT, "ids.txt"), "w").write(",".join(map(str, ids[:N])) + "\n")
    open(os.path.join(OUT, "prompt.txt"), "w").write(f"{P}\n")
    made = [int(l.split()[1]) for l in lines]
    print(f"{rounds} rounds, {sum(made)} tokens, {sum(made) / rounds:.2f} a round", flush=True)


with torch.no_grad():
    run(8, N)
