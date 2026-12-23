"""a Muse-Glimmer-1.5 refusal-direction LoRA turned into the residual-direction adapter the engine reads (osmos-serve's
--adapter: include/osmos/model/adapter.h).

such a LoRA takes one direction r of the residual stream out of every matrix that writes into it: the token embedding,
and each layer's attention output and FFN down. its B is r at the embedding, and r p / |r p| at a layer's site, p that
site's post-norm weights; its A is -(B' W), W the matrix. so r is all it says, and the engine takes r out of what a site
writes instead of editing W. convert() reads r off the embedding's pair and refuses a LoRA that is anything else: a pair
missing or besides, a B that is not r's at its site, or an A that is not -(r . row) on the embedding's first rows. the
standard library alone, the same bytes for the same inputs (so its SHA-256 can be pinned like a download's).

    python3 tools/install/adapter_mg.py <lora.gguf> <model.gguf> <strength> <out.gguf>"""
import array
import math
import os
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_scan import DEFAULT_ALIGN, GgufScanError, STRING, scan_header  # noqa: E402

ARCH = "muse-glimmer"
KIND = "residual-direction"
STRENGTH_MAX = 2.0  # osmos/model/adapter.h's OSMOS_ADAPTER_STRENGTH_MAX
F32, Q4_K = 0, 12
SITES = (("attn_output", "post_attention_norm"), ("ffn_down", "post_ffw_norm"))
B_MIN = 0.9999   # a B against r's at its site: 0.999996 at the least over AtomicChat's 104, F32 on both sides
A_MIN = 0.9      # the embedding's A against -(r . row): 0.98 on Meta's INT4 weights (the LoRA's are the BF16 ones)
A_SCALE = (0.8, 1.25)  # and their lengths' ratio (0.98 there): r taken out once, not added or taken twice
A_ROWS = 64
_FLOAT = 6
_HEAD = 1 << 26


class AdapterError(Exception):
    pass


class _File:
    """a GGUF v3's string values and tensors ({name: (dims, type, offset)})"""

    def __init__(self, path):
        self.path, self.texts = path, {}
        try:
            _, self.start, self.tensors = scan_header(path, max_head=_HEAD, need_tensors=True, on_kv=self._kv)
        except GgufScanError as e:
            raise AdapterError(str(e)) from None

    def _kv(self, k, ty, off, b):
        if ty == STRING and off + 8 <= len(b):
            n = struct.unpack_from("<Q", b, off)[0]
            if off + 8 + n <= len(b):
                self.texts[k] = b[off + 8:off + 8 + n].decode("utf-8", "replace")

    def raw(self, name, n):
        with open(self.path, "rb") as f:
            f.seek(self.start + self.tensors[name][2])
            b = f.read(n)
        if len(b) != n:
            raise AdapterError(f"{self.path}: {name} past the file's end")
        return b

    def floats(self, name, n, first=None):
        """its n values (the first of them alone, given that), F32"""
        if name not in self.tensors:
            raise AdapterError(f"{self.path}: no {name}")
        dims, ty, _ = self.tensors[name]
        if ty != F32 or math.prod(dims) != n:
            raise AdapterError(f"{self.path}: {name} is type {ty} of {list(dims)}, not F32 of {n} values")
        a = array.array("f", self.raw(name, 4 * (first or n)))
        if sys.byteorder == "big":
            a.byteswap()
        if not all(map(math.isfinite, a)):
            raise AdapterError(f"{self.path}: {name}: a value not finite")
        return a


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def _unit(v, what):
    n = math.sqrt(_dot(v, v))
    if not n > 0:
        raise AdapterError(f"{what}: of no length")
    return [x / n for x in v]


def _q4k(b):
    """a Q4_K block's 256 values"""
    d, dm = struct.unpack_from("<2e", b)
    s = b[4:16]
    scale = [x & 63 for x in s[:4]] + [(s[8 + i] & 15) | (s[i] >> 6 << 4) for i in range(4)]
    least = [x & 63 for x in s[4:8]] + [(s[8 + i] >> 4) | (s[4 + i] >> 6 << 4) for i in range(4)]
    return [d * scale[g] * ((b[16 + g // 2 * 32 + i] >> 4 * (g & 1)) & 15) - dm * least[g]
            for g in range(8) for i in range(32)]


def _check_a(lora, model, r, vocab):
    dims, ty, _ = model.tensors["token_embd.weight"]
    if ty != Q4_K:
        raise AdapterError(f"{model.path}: token_embd.weight is type {ty}, not Q4_K")
    rows, nb = min(A_ROWS, vocab), len(r) // 256
    raw = model.raw("token_embd.weight", rows * nb * 144)
    a = lora.floats("token_embd.weight.lora_a", vocab, rows)
    want = [-_dot(r, [v for b in range(nb) for v in _q4k(raw[(t * nb + b) * 144:(t * nb + b + 1) * 144])])
            for t in range(rows)]
    la, lw = math.sqrt(_dot(a, a)), math.sqrt(_dot(want, want))
    if not la > 0 or not lw > 0 or _dot(a, want) < A_MIN * la * lw or not A_SCALE[0] <= la / lw <= A_SCALE[1]:
        raise AdapterError(f"{lora.path}: its embedding's A is not this model's rows along the direction")


def direction(lora_path, model_path):
    """the LoRA's direction r (unit, a list of the model's width), or AdapterError with what it is not"""
    lora, model = _File(lora_path), _File(model_path)
    if model.texts.get("general.architecture") != ARCH:
        raise AdapterError(f"{model_path}: architecture {model.texts.get('general.architecture')}, not {ARCH}")
    if (lora.texts.get("general.architecture"), lora.texts.get("general.type"), lora.texts.get("adapter.type")) != \
            (ARCH, "adapter", "lora"):
        raise AdapterError(f"{lora_path}: not a {ARCH} LoRA adapter")
    if "token_embd.weight" not in model.tensors:
        raise AdapterError(f"{model_path}: no token_embd.weight")
    width, vocab = model.tensors["token_embd.weight"][0]
    layers = 1 + max((int(m[1]) for m in (re.match(r"blk\.(\d+)\.", n) for n in model.tensors) if m), default=-1)
    sites = {f"blk.{l}.{w}.weight": f"blk.{l}.{p}.weight" for l in range(layers) for w, p in SITES}
    want = {f"{n}.lora_{s}" for n in ["token_embd.weight", *sites] for s in "ab"}
    if set(lora.tensors) != want:
        odd = sorted(set(lora.tensors) ^ want)
        raise AdapterError(f"{lora_path}: not a pair for each matrix writing the residual ({len(odd)} off, {odd[0]})")
    r = _unit(lora.floats("token_embd.weight.lora_b", width), "token_embd.weight.lora_b")
    for n, p in sites.items():
        u = _unit([x * y for x, y in zip(r, model.floats(p, width))], p)
        b = _unit(lora.floats(n + ".lora_b", width), n + ".lora_b")
        if abs(_dot(u, b)) < B_MIN:
            raise AdapterError(f"{lora_path}: {n}'s B is not the embedding's direction through {p}")
    _check_a(lora, model, r, vocab)
    return r, lora.texts.get("general.name", "")


def convert(lora_path, model_path, strength, out):
    """the adapter written to `out` (its temp first, renamed: a refusal leaves nothing)"""
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not 0 < strength <= STRENGTH_MAX:
        raise AdapterError(f"strength {strength!r}: not above 0 and at most {STRENGTH_MAX:g}")
    r, name = direction(lora_path, model_path)

    def s(t):
        b = t.encode()
        return struct.pack("<Q", len(b)) + b

    def text(k, v):
        return s(k) + struct.pack("<I", STRING) + s(v)
    kv = [text("general.architecture", ARCH), text("general.type", "adapter"), text("general.name", name),
          text("adapter.type", KIND), s("adapter.strength") + struct.pack("<If", _FLOAT, strength)]
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, len(kv)) + b"".join(kv)
    head += s("direction") + struct.pack("<IQIQ", 1, len(r), F32, 0)
    tmp = out + ".part"
    try:
        with open(tmp, "wb") as f:
            f.write(head + b"\0" * (-len(head) % DEFAULT_ALIGN) + struct.pack(f"<{len(r)}f", *r))
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


if __name__ == "__main__":
    if len(sys.argv) != 5:
        sys.exit(__doc__)
    try:
        convert(sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4])
    except (AdapterError, ValueError, OSError) as e:
        sys.exit(f"adapter_mg: {e}")
