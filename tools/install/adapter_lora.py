"""Convert a refusal-direction LoRA GGUF for any Osmos model family into the compact runtime
residual-direction adapter GGUF loaded by libosmos (--adapter: include/osmos/model/adapter.h).

Supports all 8 Osmos families (muse-glimmer, deepseek41, mistral5, qwen4exp, minicpm5_moe, lfm3,
hy_v4_flash, inkling2 / inkling2_loop), ranks 1..8, shared or per-layer directions, 3D routed-expert
stacks (ffn_down_exps), Engram value-slice projections (engram_kv / engram_wkv / ple_value), and post-norm folding
verification when a base model GGUF is supplied.

Pure Python standard library with deterministic byte-for-byte output so generated adapters can be
SHA-256 pinned in tools/install/packs.json.

    python3 tools/install/adapter_lora.py <lora.gguf> <out.gguf> [options]
      --model <model.gguf>    optional base model shard (required for post-norm architectures)
      --strength <float>      adapter.strength in (0, 2.0] (default: 1.0)
      --sites <csv>           override adapter.sites (default: auto-detected from LoRA tensors)
      --layers <lo:hi>        override active layer range [lo, hi)
"""
import argparse
import array
import math
import os
import re
import struct
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gguf_scan import DEFAULT_ALIGN, GgufScanError, STRING, scan_header  # noqa: E402

KIND = "residual-direction"
STRENGTH_MAX = 2.0
MAX_RANK = 8
F32 = 0
_UINT32 = 4
_FLOAT = 6
_HEAD = 1 << 26
B_MIN = 0.999  # minimum subspace cosine agreement across sites / experts
ENGRAM_KEY_MAX = 1e-4  # max relative norm in Engram key slices 0..hc-1

POST_NORMS = {
    "muse-glimmer": ("post_attention_norm.weight", "post_ffw_norm.weight"),
    "lfm3": ("post_attention_norm.weight", "post_ffw_norm.weight"),
    "hy_v4_flash": ("post_attention_norm.weight", "post_ffw_norm.weight"),
}

_ATTN_BASES = {
    "attn_output.weight",
    "attn_output_b.weight",
    "attn_out.weight",
    "ssm_out.weight",
    "shortconv.out_proj.weight",
    "gdp_out.weight",
}
_FFN_BASES = {"ffn_down.weight", "ffn_down_exps.weight", "ffn_routed_up.weight", "ffn_lat_up.weight"}
_SHEXP_BASES = {"ffn_down_shexp.weight"}
_ENGRAM_BASES = {"engram_kv.weight", "engram_wkv.weight", "ple_value.weight"}
_BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")
_CANON_SITES = ("embed", "attn", "ffn", "ffn_shexp", "engram")
_DEFAULT_SITES = ("embed", "attn", "ffn")


class AdapterError(Exception):
    pass


class _Gguf:
    """GGUF v3 header reader (strings, uint32s, and tensor directory; optionally merges sibling shards)."""

    _SHARD_RE = re.compile(r"^(.*-)(\d{5})-of-(\d{5})(\.gguf)$")

    def __init__(self, path, multi_shard=False):
        self.path, self.texts, self.ints = path, {}, {}
        self.tensors = {}  # name -> (dims, ty, off)
        self._loc = {}     # name -> (shard_path, shard_start, off)
        try:
            _, start, tensors = scan_header(path, max_head=_HEAD, need_tensors=True, on_kv=self._kv)
        except GgufScanError as e:
            raise AdapterError(str(e)) from None
        self.start = start
        for name, entry in tensors.items():
            self.tensors[name] = entry
            self._loc[name] = (path, start, entry[2])
        if multi_shard:
            m = self._SHARD_RE.match(path)
            if m:
                prefix, cur_idx, total_s, suffix = m.groups()
                total = int(total_s)
                for idx in range(1, total + 1):
                    if idx == int(cur_idx):
                        continue
                    sp = f"{prefix}{idx:05d}-of-{total:05d}{suffix}"
                    if not os.path.isfile(sp):
                        continue
                    try:
                        _, s_start, s_tensors = scan_header(sp, max_head=_HEAD, need_tensors=True)
                    except GgufScanError as e:
                        raise AdapterError(str(e)) from None
                    for name, entry in s_tensors.items():
                        if name not in self.tensors:
                            self.tensors[name] = entry
                            self._loc[name] = (sp, s_start, entry[2])

    def _kv(self, k, ty, off, b):
        if ty == STRING and off + 8 <= len(b):
            n = struct.unpack_from("<Q", b, off)[0]
            if off + 8 + n <= len(b):
                self.texts[k] = b[off + 8:off + 8 + n].decode("utf-8", "replace")
        elif ty == _UINT32 and off + 4 <= len(b):
            self.ints[k] = struct.unpack_from("<I", b, off)[0]

    def raw_slice(self, name, byte_off, byte_len):
        if name not in self._loc:
            raise AdapterError(f"{self.path}: missing tensor {name}")
        sp, s_start, t_off = self._loc[name]
        with open(sp, "rb") as f:
            f.seek(s_start + t_off + byte_off)
            b = f.read(byte_len)
        if len(b) != byte_len:
            raise AdapterError(f"{sp}: {name} truncated past EOF")
        return b

    def floats(self, name, count=None, byte_off=0):
        if name not in self.tensors:
            raise AdapterError(f"{self.path}: missing tensor {name}")
        dims, ty, _ = self.tensors[name]
        if ty != F32:
            raise AdapterError(f"{self.path}: {name} has type {ty}, expected F32")
        n = math.prod(dims) if count is None else count
        a = array.array("f")
        a.frombytes(self.raw_slice(name, byte_off, 4 * n))
        if sys.byteorder == "big":
            a.byteswap()
        if not all(map(math.isfinite, a)):
            raise AdapterError(f"{self.path}: {name} contains non-finite values")
        return a


def _dot(a, b):
    return math.fsum(x * y for x, y in zip(a, b))


def _norm(v):
    return math.sqrt(_dot(v, v))


def _orthonormalize(vecs, what):
    """Prefix-nested Modified Gram-Schmidt in float64 -> list of unit float vectors."""
    out = []
    for idx, v in enumerate(vecs):
        w = list(v)
        for u in out:
            c = _dot(w, u)
            w = [x - c * y for x, y in zip(w, u)]
        n = _norm(w)
        if not n > 1e-12:
            raise AdapterError(f"{what}: direction {idx} is degenerate (norm {n:.3g})")
        out.append([x / n for x in w])
    return out


def _subspace_cos(basis_a, basis_b):
    """Minimum cosine of any vector in orthonormal basis_a projected onto orthonormal basis_b."""
    worst = 1.0
    for u in basis_a:
        proj_sq = math.fsum(_dot(u, v) ** 2 for v in basis_b)
        c = math.sqrt(min(1.0, max(0.0, proj_sq)))
        if c < worst:
            worst = c
    return worst


def _scale_basis(basis, weights, invert, what):
    """Apply diag(weights) (or diag(weights)^-1) and re-orthonormalize."""
    vecs = []
    for v in basis:
        if invert:
            if any(abs(w) < 1e-12 for w in weights):
                raise AdapterError(f"{what}: post-norm has zero entry; cannot invert")
            vecs.append([x / w for x, w in zip(v, weights)])
        else:
            vecs.append([x * w for x, w in zip(v, weights)])
    return _orthonormalize(vecs, what)


def _unpack_lora_b(vals, rank, width):
    """Unpack GGUF [rank, width] (row-major [width][rank]) into `rank` vectors of length `width`."""
    if rank == 1:
        return [list(vals)]
    return [[vals[d * rank + r] for d in range(width)] for r in range(rank)]


def _classify_base(base):
    if base == "token_embd.weight":
        return "embed", -1
    m = _BLK_RE.match(base)
    if not m:
        return None, -1
    layer, suffix = int(m.group(1)), m.group(2)
    if suffix in _ATTN_BASES:
        return "attn", layer
    if suffix in _FFN_BASES:
        return "ffn", layer
    if suffix in _SHEXP_BASES:
        return "ffn_shexp", layer
    if suffix in _ENGRAM_BASES:
        return "engram", layer
    return None, -1


def _extract_site_basis(lora, name, site, width, rank):
    """Read lora_b tensor `name` and return orthonormal [rank][width] basis (verifying all 3D experts / Engram slices)."""
    dims, ty, _ = lora.tensors[name]
    if ty != F32:
        raise AdapterError(f"{lora.path}: {name} is type {ty}, expected F32")
    if len(dims) not in (2, 3) or dims[0] != rank:
        raise AdapterError(f"{lora.path}: {name} has shape {list(dims)}, expected [{rank}, out_dim(, n_experts)]")
    out_dim = dims[1]
    if site == "engram" and out_dim != width:
        if out_dim < 2 * width or out_dim % width != 0:
            raise AdapterError(f"{lora.path}: {name} width {out_dim} is not a multiple of n_embd {width}")
        if len(dims) != 2:
            raise AdapterError(f"{lora.path}: {name} unexpected 3D Engram tensor")
        hc = out_dim // width - 1
        raw = lora.floats(name)
        v_off = hc * width * rank
        v_vecs = _unpack_lora_b(raw[v_off:v_off + width * rank], rank, width)
        v_norm = math.sqrt(math.fsum(_dot(v, v) for v in v_vecs))
        if not v_norm > 0:
            raise AdapterError(f"{lora.path}: {name} value slice is zero")
        k_sq = math.fsum(x * x for x in raw[:v_off])
        if math.sqrt(k_sq) > ENGRAM_KEY_MAX * v_norm:
            raise AdapterError(f"{lora.path}: {name} has non-zero key slices 0..{hc - 1} (not a value-only Engram LoRA)")
        return _orthonormalize(v_vecs, name)

    if out_dim != width:
        raise AdapterError(f"{lora.path}: {name} width {out_dim} != n_embd {width}")
    if len(dims) == 2:
        return _orthonormalize(_unpack_lora_b(lora.floats(name), rank, width), name)

    # 3D routed expert stack [rank, width, n_experts]: verify slice 0 and fast-check identical slices via memcmp.
    n_exp = dims[2]
    slice_bytes = 4 * rank * width
    all_bytes = lora.raw_slice(name, 0, slice_bytes * n_exp)
    mv = memoryview(all_bytes)
    first_bytes = mv[:slice_bytes]
    a0 = array.array("f")
    a0.frombytes(first_bytes)
    if sys.byteorder == "big":
        a0.byteswap()
    if not all(map(math.isfinite, a0)):
        raise AdapterError(f"{lora.path}: {name} expert 0 has non-finite values")
    ref = _orthonormalize(_unpack_lora_b(a0, rank, width), f"{name}[0]")
    for e in range(1, n_exp):
        sl = mv[e * slice_bytes:(e + 1) * slice_bytes]
        if sl == first_bytes:
            continue
        ae = array.array("f")
        ae.frombytes(sl)
        if sys.byteorder == "big":
            ae.byteswap()
        if not all(map(math.isfinite, ae)):
            raise AdapterError(f"{lora.path}: {name} expert {e} has non-finite values")
        be = _orthonormalize(_unpack_lora_b(ae, rank, width), f"{name}[{e}]")
        if _subspace_cos(be, ref) < B_MIN:
            raise AdapterError(f"{lora.path}: {name} expert {e} diverges from expert 0 (cos < {B_MIN})")
    return ref


def _parse_sites(spec):
    if not spec:
        return None
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    bad = [p for p in parts if p not in _CANON_SITES]
    if bad or not parts:
        raise AdapterError(f"sites {spec!r}: expected comma-separated subset of {', '.join(_CANON_SITES)}")
    if "ffn" in parts and "ffn_shexp" in parts:
        raise AdapterError("sites: cannot combine ffn and ffn_shexp")
    return tuple(s for s in _CANON_SITES if s in parts)


def _parse_layers(spec, n_layers):
    m = re.fullmatch(r"(\d+):(\d+)", spec.strip())
    if not m:
        raise AdapterError(f"layers {spec!r}: expected lo:hi")
    lo, hi = int(m.group(1)), int(m.group(2))
    if lo < 0 or lo >= hi or (n_layers and hi > n_layers):
        raise AdapterError(f"layers {spec!r}: must satisfy 0 <= lo < hi <= {n_layers}")
    return lo, hi


def _infer_width_and_rank(lora, pairs):
    rank = None
    width = None
    for base, (site, _) in pairs.items():
        tb = base + ".lora_b"
        dims, ty, _ = lora.tensors[tb]
        if ty != F32 or len(dims) not in (2, 3):
            raise AdapterError(f"{lora.path}: {tb} has unsupported shape {list(dims)} or type {ty}")
        r = dims[0]
        if not 1 <= r <= MAX_RANK:
            raise AdapterError(f"{lora.path}: {tb} rank {r} outside 1..{MAX_RANK}")
        if rank is None:
            rank = r
        elif r != rank:
            raise AdapterError(f"{lora.path}: mixed ranks ({rank} vs {r} at {tb})")
        if site != "engram":
            if width is None:
                width = dims[1]
            elif dims[1] != width:
                raise AdapterError(f"{lora.path}: mixed widths ({width} vs {dims[1]} at {tb})")
    if width is None or rank is None:
        raise AdapterError(f"{lora.path}: could not infer n_embd and rank from lora_b tensors")
    return width, rank


def extract(lora_path, model_path=None):
    """Validate LoRA GGUF and return dict: {arch, name, width, rank, n_layers, sites, layer_start, layer_end,
    per_layer, direction, directions, embed_direction}."""
    lora = _Gguf(lora_path)
    arch = lora.texts.get("general.architecture")
    if not arch or lora.texts.get("general.type") != "adapter" or lora.texts.get("adapter.type") != "lora":
        raise AdapterError(f"{lora_path}: not a GGUF LoRA adapter")

    model = _Gguf(model_path, multi_shard=True) if model_path else None
    if model and model.texts.get("general.architecture") != arch:
        raise AdapterError(f"{model_path}: architecture {model.texts.get('general.architecture')!r} != LoRA {arch!r}")

    if arch in POST_NORMS and model is None:
        raise AdapterError(f"{lora_path}: architecture {arch!r} uses post-norms; pass --model <model.gguf>")

    # Group paired lora_a / lora_b tensors and refuse unknown residual targets.
    bases = {}
    for tname in lora.tensors:
        if tname.endswith(".lora_a"):
            bases.setdefault(tname[:-7], set()).add("a")
        elif tname.endswith(".lora_b"):
            bases.setdefault(tname[:-7], set()).add("b")
        else:
            raise AdapterError(f"{lora_path}: unexpected non-LoRA tensor {tname}")
    if not bases:
        raise AdapterError(f"{lora_path}: no LoRA tensor pairs found")

    pairs = {}
    for base, halves in sorted(bases.items()):
        if halves != {"a", "b"}:
            raise AdapterError(f"{lora_path}: unpaired LoRA tensor {base}")
        site, layer = _classify_base(base)
        if site is None:
            raise AdapterError(f"{lora_path}: unsupported LoRA target {base} (not a residual-write site)")
        pairs[base] = (site, layer)

    width, rank = _infer_width_and_rank(lora, pairs)
    # Fail-closed check on lora_a tensors: F32, matching rank axis, and finite sample values.
    for base, (site, _) in pairs.items():
        ta = base + ".lora_a"
        adims, aty, _ = lora.tensors[ta]
        if aty != F32 or len(adims) not in (2, 3):
            raise AdapterError(f"{lora.path}: {ta} has unsupported shape {list(adims)} or type {aty}")
        if site == "embed":
            # llama.cpp writes token_embd.weight.lora_a as [rank, vocab]; adapter_mg / older tools write [vocab, rank].
            if len(adims) != 2 or (adims[0] != rank and adims[1] != rank):
                raise AdapterError(f"{lora.path}: {ta} shape {list(adims)} does not match lora_b rank {rank}")
        elif adims[1] != rank:
            raise AdapterError(f"{lora.path}: {ta} rank {adims[1]} != lora_b rank {rank}")
        sample_n = min(1024, math.prod(adims))
        lora.floats(ta, count=sample_n)
    if model and "token_embd.weight" in model.tensors:
        m_width = model.tensors["token_embd.weight"][0][0]
        if m_width != width:
            raise AdapterError(f"{lora_path}: width {width} != model n_embd {m_width}")

    max_lora_layer = max((ly for _, ly in pairs.values() if ly >= 0), default=-1)
    if model:
        n_layers = model.ints.get(f"{arch}.block_count", 0)
        if n_layers:
            if arch in ("qwen4exp", "hy_v4_flash"):
                nextn = model.ints.get(f"{arch}.nextn_predict_layers", 0)
                if 0 < nextn < n_layers:
                    n_layers -= nextn
            elif arch == "inkling2":
                passes = model.ints.get("inkling2.num_loops", 0)
                ls = model.ints.get("inkling2.loop.core_start", 0)
                le = model.ints.get("inkling2.loop.core_end", 0)
                if passes >= 2 and le > ls:
                    more = (passes - 1) * (le - ls)
                    if 0 < more < n_layers:
                        n_layers -= more
        else:
            n_layers = 1 + max((int(m[1]) for m in (_BLK_RE.match(n) for n in model.tensors) if m), default=-1)
    else:
        n_layers = lora.ints.get(f"{arch}.block_count", max_lora_layer + 1)
    if max_lora_layer >= n_layers:
        raise AdapterError(f"{lora_path}: layer {max_lora_layer} past model layer count {n_layers}")

    # Extract residual-space orthonormal basis for every site (unfolding post-norms where applicable).
    # Process token_embd.weight first so post-norm sites verify directly against embed_basis without division.
    post_attn_name, post_ffn_name = POST_NORMS.get(arch, (None, None))
    embed_basis = None
    per_layer_sites = {}  # layer -> list of (base, site, basis)
    seen_sites = set()

    ordered_pairs = sorted(pairs.items(), key=lambda kv: (0 if kv[1][0] == "embed" else 1, kv[0]))
    for base, (site, layer) in ordered_pairs:
        basis = _extract_site_basis(lora, base + ".lora_b", site, width, rank)
        seen_sites.add(site)
        if site == "embed":
            embed_basis = basis
            continue
        if arch in POST_NORMS and site in ("attn", "ffn", "ffn_shexp"):
            pname = f"blk.{layer}.{post_attn_name if site == 'attn' else post_ffn_name}"
            pw = model.floats(pname, width)
            if embed_basis is not None:
                expected = _scale_basis(embed_basis, pw, False, pname)
                if _subspace_cos(basis, expected) >= B_MIN:
                    basis = embed_basis
                else:
                    basis = _scale_basis(basis, pw, True, pname)
            else:
                basis = _scale_basis(basis, pw, True, pname)
        per_layer_sites.setdefault(layer, []).append((base, site, basis))

    # Determine canonical sites list (collapse ffn_shexp into ffn when ffn is also present).
    if "ffn" in seen_sites:
        seen_sites.discard("ffn_shexp")
    sites = tuple(s for s in _CANON_SITES if s in seen_sites)

    # Check within-layer agreement across attn / ffn / engram sites.
    layer_bases = {}
    for layer, entries in sorted(per_layer_sites.items()):
        ref_base, _, ref = entries[0]
        for base, _, b in entries[1:]:
            if _subspace_cos(b, ref) < B_MIN:
                raise AdapterError(f"{lora_path}: layer {layer} {base} disagrees with {ref_base} (cos < {B_MIN})")
        layer_bases[layer] = ref

    # Determine active layer range (must be contiguous for non-engram sites).
    non_engram_layers = sorted(ly for ly, entries in per_layer_sites.items()
                               if any(s != "engram" for _, s, _ in entries))
    if non_engram_layers:
        lo, hi = non_engram_layers[0], non_engram_layers[-1] + 1
        if len(non_engram_layers) != hi - lo:
            raise AdapterError(f"{lora_path}: non-contiguous active layers ({non_engram_layers[0]}..{hi - 1})")
        outside = [ly for ly in sorted(layer_bases) if ly < lo or ly >= hi]
        if outside:
            raise AdapterError(f"{lora_path}: engram layer {outside[0]} falls outside active range {lo}:{hi}")
    elif layer_bases:
        lo, hi = min(layer_bases), max(layer_bases) + 1
    else:
        lo, hi = 0, n_layers

    # Check if all layers (and embed) share one global direction subspace.
    ref_global = embed_basis if embed_basis is not None else layer_bases[lo]
    all_shared = True
    for layer, b in layer_bases.items():
        if _subspace_cos(b, ref_global) < B_MIN:
            all_shared = False
            break

    if all_shared:
        return {
            "arch": arch,
            "name": lora.texts.get("general.name", ""),
            "width": width,
            "rank": rank,
            "n_layers": n_layers,
            "sites": sites,
            "layer_start": lo,
            "layer_end": hi,
            "per_layer": False,
            "direction": ref_global,
            "directions": None,
            "embed_direction": None,
        }

    # Per-layer mode: fill inactive layers outside [lo, hi) with ref_global (never applied outside [lo, hi)).
    full_layers = [layer_bases.get(l, ref_global) for l in range(n_layers)]
    return {
        "arch": arch,
        "name": lora.texts.get("general.name", ""),
        "width": width,
        "rank": rank,
        "n_layers": n_layers,
        "sites": sites,
        "layer_start": lo,
        "layer_end": hi,
        "per_layer": True,
        "direction": None,
        "directions": full_layers,
        "embed_direction": embed_basis if embed_basis is not None else (ref_global if "embed" in sites else None),
    }


def write_adapter(out, arch, name, strength, width, rank, sites=None, layer_start=0, layer_end=0, n_layers=0,
                  direction=None, directions=None, embed_direction=None):
    """Write a deterministic GGUF v3 residual-direction adapter file atomically."""
    if isinstance(strength, bool) or not isinstance(strength, (int, float)) or not 0 < strength <= STRENGTH_MAX:
        raise AdapterError(f"strength {strength!r}: must be in (0, {STRENGTH_MAX:g}]")
    if not 1 <= rank <= MAX_RANK:
        raise AdapterError(f"rank {rank}: must be in 1..{MAX_RANK}")

    def s(t):
        b = t.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def kv_str(k, v):
        return s(k) + struct.pack("<I", STRING) + s(v)

    def kv_f32(k, v):
        return s(k) + struct.pack("<If", _FLOAT, float(v))

    def kv_u32(k, v):
        return s(k) + struct.pack("<II", _UINT32, int(v))

    kv = [
        kv_str("general.architecture", arch),
        kv_str("general.type", "adapter"),
        kv_str("general.name", name or ""),
        kv_str("adapter.type", KIND),
        kv_f32("adapter.strength", strength),
    ]
    if sites is not None and tuple(sites) != _DEFAULT_SITES:
        kv.append(kv_str("adapter.sites", ",".join(sites)))
    if n_layers and (layer_start > 0 or (layer_end and layer_end < n_layers)):
        kv.append(kv_u32("adapter.layer_start", layer_start))
        kv.append(kv_u32("adapter.layer_end", layer_end))

    tensors = []
    if direction is not None:
        dims = [width] if rank == 1 else [width, rank]
        flat = [x for row in direction for x in row]
        tensors.append(("direction", dims, flat))
    else:
        if directions is None:
            raise AdapterError("write_adapter: need direction or directions")
        nl = len(directions)
        dims = [width, nl] if rank == 1 else [width, rank, nl]
        flat = [x for layer_b in directions for row in layer_b for x in row]
        tensors.append(("directions", dims, flat))
        if embed_direction is not None:
            edims = [width] if rank == 1 else [width, rank]
            eflat = [x for row in embed_direction for x in row]
            tensors.append(("embed_direction", edims, eflat))

    tinfo = []
    blobs = []
    offset = 0
    for tname, dims, flat in tensors:
        raw = struct.pack(f"<{len(flat)}f", *flat)
        pad = (-len(raw)) % DEFAULT_ALIGN
        tinfo.append(s(tname) + struct.pack("<I", len(dims)) +
                     b"".join(struct.pack("<Q", d) for d in dims) +
                     struct.pack("<IQ", F32, offset))
        blobs.append(raw + b"\0" * pad)
        offset += len(raw) + pad

    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(kv) + b"".join(tinfo)
    head_pad = b"\0" * (-len(head) % DEFAULT_ALIGN)
    # Trim trailing alignment padding after the last tensor for exact canonical byte size.
    if blobs:
        last_len = 4 * len(tensors[-1][2])
        blobs[-1] = blobs[-1][:last_len]

    tmp = out + ".part"
    try:
        with open(tmp, "wb") as f:
            f.write(head + head_pad + b"".join(blobs))
        os.replace(tmp, out)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def convert(lora_path, out, strength=1.0, model_path=None, sites=None, layers=None):
    """Convert a LoRA GGUF to a residual-direction adapter GGUF at `out`; returns extracted metadata dict."""
    info = extract(lora_path, model_path=model_path)
    use_sites = _parse_sites(sites) if sites else info["sites"]
    lo, hi = _parse_layers(layers, info["n_layers"]) if layers else (info["layer_start"], info["layer_end"])
    emb = info["embed_direction"]
    if info["per_layer"] and "embed" in use_sites and emb is None:
        emb = info["directions"][lo]
    if info["per_layer"] and "embed" not in use_sites:
        emb = None
    write_adapter(
        out,
        arch=info["arch"],
        name=info["name"],
        strength=strength,
        width=info["width"],
        rank=info["rank"],
        sites=use_sites,
        layer_start=lo,
        layer_end=hi,
        n_layers=info["n_layers"],
        direction=info["direction"],
        directions=info["directions"],
        embed_direction=emb,
    )
    return dict(info, sites=use_sites, layer_start=lo, layer_end=hi, strength=strength)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Convert a refusal-direction LoRA GGUF to an Osmos runtime adapter GGUF.")
    ap.add_argument("lora", help="input LoRA GGUF path")
    ap.add_argument("out", help="output residual-direction adapter GGUF path")
    ap.add_argument("--model", default=None, help="base model GGUF shard (required for post-norm architectures)")
    ap.add_argument("--strength", type=float, default=1.0, help="adapter.strength in (0, 2.0] (default: 1.0)")
    ap.add_argument("--sites", default=None, help="override adapter.sites (comma-separated)")
    ap.add_argument("--layers", default=None, help="override active layer range lo:hi")
    args = ap.parse_args(argv)
    try:
        info = convert(args.lora, args.out, strength=args.strength, model_path=args.model,
                       sites=args.sites, layers=args.layers)
        kind = "per-layer" if info["per_layer"] else "shared"
        print(f"adapter_lora: wrote {args.out} ({os.path.getsize(args.out)} bytes) — "
              f"arch={info['arch']} rank={info['rank']} {kind} sites={','.join(info['sites'])} "
              f"layers={info['layer_start']}:{info['layer_end']} strength={info['strength']:g}")
    except (AdapterError, ValueError, OSError) as e:
        sys.exit(f"adapter_lora: {e}")


if __name__ == "__main__":
    main()
