"""Independent short-prompt FP32 check of mixed Cascade GGUF logits.

Equations follow NVIDIA modeling_nemotron_h.py at
69f8b672dd1512d2c3025183798d2276ef400c52, using converted GGUF A and D.
Run with MODEL IDS LOGITS. Only loads selected experts and the last output row
of activations. Intended for deterministic test inputs, not serving.
"""
import sys
import gguf
import numpy as np

model, ids, dump = sys.argv[1:]
tensors = {t.name: t for t in gguf.GGUFReader(model).tensors}
tokens = np.loadtxt(ids, dtype=int, ndmin=1)
assert 0 < len(tokens) <= 32
prefix = ""


def w(name, rows=slice(None)):
    t = tensors[prefix + name]
    return gguf.dequantize(t.data[rows], t.tensor_type)


def norm(x):
    return x / np.sqrt(np.mean(x*x, axis=-1, keepdims=True) + 1e-5)


def silu(x):
    return x / (1 + np.exp(-x))


def mamba(x):
    z, u, dt = np.split(x @ w("ssm_in.weight").T, [4096, 10240], axis=-1)
    window = np.lib.stride_tricks.sliding_window_view(np.pad(u, ((3, 0), (0, 0))), 4, axis=0)
    u = silu((window * w("ssm_conv1d.weight")).sum(-1) + w("ssm_conv1d.bias"))
    a, b, c = np.split(u, [4096, 5120], axis=-1)
    dt = np.logaddexp(0, dt + w("ssm_dt.bias"))
    s = np.zeros((64, 64, 128), np.float32)
    out = []
    for i, step in enumerate(dt):
        vec = a[i].reshape(64, 64)
        left, right = [part[i].reshape(8, 128).repeat(8, axis=0) for part in (b, c)]
        s *= np.exp(step * w("ssm_a").ravel())[:, None, None]
        s += np.einsum("h,hd,hn->hdn", step, vec, left)
        out.append(np.einsum("hdn,hn->hd", s, right) + vec * w("ssm_d").reshape(-1, 1))
    gated = np.array(out).reshape(z.shape) * silu(z)
    return (norm(gated.reshape(-1, 8, 512)) * w("ssm_norm.weight")).reshape(z.shape) @ w("ssm_out.weight").T


def moe(x):
    p = 1 / (1 + np.exp(-(x @ w("ffn_gate_inp.weight").T)))
    chosen = np.argsort(-(p + w("exp_probs_b.bias")))[:, :6]
    coeff = np.take_along_axis(p, chosen, axis=1)
    coeff *= 2.5 / coeff.sum(axis=1, keepdims=True)
    out = np.maximum(x @ w("ffn_up_shexp.weight").T, 0)**2 @ w("ffn_down_shexp.weight").T
    for e in np.unique(chosen):
        i, j = np.where(chosen == e)
        mid = np.maximum(x[i] @ w("ffn_up_exps.weight", e).T, 0)**2
        out[i] += coeff[i, j, None] * (mid @ w("ffn_down_exps.weight", e).T)
    return out


def attention(x):
    q, k, v = [(x @ w("attn_" + key + ".weight").T).reshape(len(x), -1, 128)
               for key in "qkv"]
    scores = np.einsum("thd,shd->hts", q, k.repeat(16, axis=1)) / np.sqrt(np.float32(128))
    scores[:, *np.triu_indices(len(x), 1)] = -np.inf
    p = np.exp(scores - scores.max(axis=-1, keepdims=True))
    p /= p.sum(axis=-1, keepdims=True)
    y = np.einsum("hts,shd->thd", p, v.repeat(16, axis=1))
    return y.reshape(len(x), -1) @ w("attn_output.weight").T


x = w("token_embd.weight", tokens)
for layer in range(52):
    prefix = f"blk.{layer}."
    op = mamba if prefix+"ssm_a" in tensors else attention if prefix+"attn_q.weight" in tensors else moe
    x += op(norm(x) * w("attn_norm.weight"))
prefix = ""
last = norm(x[-1]) * w("output_norm.weight")
ref = np.concatenate([w("output.weight", slice(i, i+4096)) @ last for i in range(0, 131072, 4096)])
got = np.fromfile(dump, dtype=np.float32)
assert ref.shape == got.shape and np.isfinite(got).all()
print("argmax", ref.argmax(), got.argmax(), "max_abs", abs(ref-got).max(),
      "rms", np.sqrt(np.mean((ref-got)**2)))
assert ref.argmax() == got.argmax()
np.testing.assert_allclose(got, ref, rtol=0, atol=0.01)
