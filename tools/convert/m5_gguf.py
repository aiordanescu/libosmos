#!/usr/bin/env python3
"""tools/convert/m5_gguf.py - standalone Mistral 5 (NemoChonk Nano/Flash) safetensors -> sharded GGUF v3 + mmproj + Q8_0 overlay converter.

    python3 tools/convert/m5_gguf.py --src ~/Models/nemochonk-nano-95b --out ~/Models/nemochonk-nano-95b-gguf/m5-nano \\
        [--mmproj-out ~/Models/nemochonk-nano-95b-gguf/mmproj-m5-nano-bf16.gguf] \\
        [--overlay-q8 ~/Models/nemochonk-nano-95b-gguf/m5-nano-dense-q8.gguf] [--bf16-dense] [--split-gb 16] [--check]

    python3 tools/convert/m5_gguf.py --hf-repo mistralai/NemoChonk-Flash-422B-A24B-Preview \\
        --out ~/Models/nemochonk-flash-422b-gguf/m5-flash --split-gb 32 \\
        [--mmproj-out ...] [--overlay-q8 ...] [--cache-dir ...]

    python3 tools/convert/m5_gguf.py --from-gguf ~/Models/nemochonk-nano-95b-gguf/m5-nano-00001-of-00004.gguf \\
        --overlay-q8 ~/Models/nemochonk-nano-95b-gguf/m5-nano-dense-q8.gguf

Conversions (verified against params.json, tekken.json, and MistralLarge5 reference):
  - Routed experts (trunk + MTP, 512 x {w1, w2}): lossless OCP MXFP4 (adjacent nibbles, UE8M0) -> GGML MXFP4 (39).
  - qscale_weight linear layers (when present, e.g. Nano DSA attn, dense FFN, shared experts, MTP linear/attn/shared):
      default: quantized via checkpoint's exact UE8M0 qscale_weight -> GGML MXFP8 (43) (matches vLLM default).
      --bf16-dense (or checkpoints without qscale_weight, e.g. Flash): stored verbatim as BF16 (30).
  - GDP layers, latent down/up, router gates, embeddings, LM head, norms: BF16 (30) / F32 (0).
    GDP q/k/v stacked into blk.N.gdp_qkv.weight and q/k/v conv1d into blk.N.gdp_qkv_conv.weight.
  - Wide-residual logits & GDP A_log/dt_bias: stored as F32 (converted once from BF16, matching reference FP32 parameters).
  - Tokenizer: Tekken v15 (262,144 tokens = 1,000 specials + 261,144 GPT-2 byte-encoded rank-BPE tokens, pre="tekken-num3").
  - Optional --mmproj-out: standalone Pixtral 30-layer vision GGUF (BF16 matrices, F32 norms/patch_embd, patch_merger
    columns permuted (D,4)->(4,D) for group=4 tiling, attn_q/k permuted to NeoX half-split 2D RoPE, plus
    v.token_embd.img_break / img_end).
  - Optional --overlay-q8: standalone Q8_0 overlay quantizing the bulk 2D BF16 projections (gdp_qkv, gdp_o_gate,
    output.weight, plus BF16 DSA attn/dense/shared/MTP-linear on BF16-dense checkpoints like Flash; keeps GDP
    state-boundary projections {gdp_decay, gdp_beta, gdp_out}, MoE latent bottleneck {ffn_lat_down, ffn_lat_up},
    embeddings, routers, DSA indexers, convs, MXFP8 layers, and 1D norms/biases lossless in the base GGUF).
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
import ctypes
import glob
import json
import os
import shutil
import struct
import sys
import tempfile
import time

import numpy as np

from qtypes import SIZES

F32, Q8_0, Q5_K, BF16, MXFP4, MXFP8 = 0, 8, 13, 30, 39, 43
BLOCK = 32
ALIGN = 4096

_Q8_OVERLAY_SUFFIXES = (
    ".gdp_qkv.weight",
    ".gdp_o_gate.weight",
    ".attn_q.weight",
    ".attn_k.weight",
    ".attn_v.weight",
    ".attn_output.weight",
    ".ffn_up.weight",
    ".ffn_down.weight",
    ".ffn_up_shexp.weight",
    ".ffn_down_shexp.weight",
)


def is_q8_overlay_tensor(name: str) -> bool:
    """Bulk 2D BF16 projections quantized in --overlay-q8/--overlay-q5k.

    Keeps GDP state-boundary projections (gdp_decay, gdp_beta, gdp_out) and MoE latent bottleneck
    projections (ffn_lat_down, ffn_lat_up) lossless in BF16 alongside embeddings, routers, indexers,
    convs, and 1D norms.
    """
    return name in ("output.weight", "mtp.linear.weight") or name.endswith(_Q8_OVERLAY_SUFFIXES)


def model_names(p: dict, blocks: list[dict]) -> tuple[str, str]:
    """Return (gguf_name, mmproj_name) for a Mistral 5 checkpoint."""
    dim = int(p["dim"])
    nb = len(blocks)
    if dim == 3072 and nb == 40:
        return "Mistral-5-Nano-NemoChonk-95B", "Mistral-5-Nano-Pixtral-mmproj"
    if dim == 5632 and nb == 52:
        return "Mistral-5-Flash-NemoChonk-422B", "Mistral-5-Flash-Pixtral-mmproj"
    tag = f"Mistral-5-{nb}L-d{dim}"
    return tag, f"{tag}-Pixtral-mmproj"


def overlay_label(gguf_name: str, mode: str = "q8") -> str:
    tag = "Q5_K" if mode == "q5k" else "Q8_0"
    return f"{gguf_name} {tag} dense/GDP/latent/lm_head overlay"

GGUF_T_UINT8 = 0
GGUF_T_UINT16 = 2
GGUF_T_UINT32 = 4
GGUF_T_INT32 = 5
GGUF_T_FLOAT32 = 6
GGUF_T_BOOL = 7
GGUF_T_STRING = 8
GGUF_T_ARRAY = 9

TOK_NORMAL = 1
TOK_UNKNOWN = 2
TOK_CONTROL = 3
TOK_USER = 4

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def kv_u16(k: str, v: int) -> bytes:
    return _gguf_str(k) + struct.pack("<IH", GGUF_T_UINT16, v)


def kv_u32(k: str, v: int) -> bytes:
    return _gguf_str(k) + struct.pack("<II", GGUF_T_UINT32, v)


def kv_i32(k: str, v: int) -> bytes:
    return _gguf_str(k) + struct.pack("<Ii", GGUF_T_INT32, v)


def kv_f32(k: str, v: float) -> bytes:
    return _gguf_str(k) + struct.pack("<If", GGUF_T_FLOAT32, v)


def kv_bool(k: str, v: bool) -> bytes:
    return _gguf_str(k) + struct.pack("<IB", GGUF_T_BOOL, 1 if v else 0)


def kv_str(k: str, v: str) -> bytes:
    return _gguf_str(k) + struct.pack("<I", GGUF_T_STRING) + _gguf_str(v)


def kv_arr_str(k: str, vals: list[str]) -> bytes:
    head = _gguf_str(k) + struct.pack("<IIQ", GGUF_T_ARRAY, GGUF_T_STRING, len(vals))
    return head + b"".join(_gguf_str(v) for v in vals)


def kv_arr_i32(k: str, vals: list[int]) -> bytes:
    return (_gguf_str(k) + struct.pack("<IIQ", GGUF_T_ARRAY, GGUF_T_INT32, len(vals))
            + np.asarray(vals, dtype="<i4").tobytes())


def kv_arr_f32(k: str, vals: tuple[float, ...] | list[float]) -> bytes:
    return (_gguf_str(k) + struct.pack("<IIQ", GGUF_T_ARRAY, GGUF_T_FLOAT32, len(vals))
            + np.asarray(vals, dtype="<f4").tobytes())


def gguf_header(kvs: list[bytes], specs: list[tuple[str, tuple[int, ...], int, int]]) -> bytes:
    """Build aligned GGUF v3 header for specs = [(name, gguf_dims, qtype, nbytes)]."""
    out = bytearray(b"GGUF" + struct.pack("<IQQ", 3, len(specs), len(kvs)))
    for kv in kvs:
        out += kv
    off = 0
    for name, dims, qtype, nbytes in specs:
        out += _gguf_str(name) + struct.pack("<I", len(dims))
        out += struct.pack(f"<{len(dims)}Q", *dims)
        out += struct.pack("<IQ", qtype, off)
        off += (nbytes + ALIGN - 1) // ALIGN * ALIGN
    pad = (-len(out)) % ALIGN
    if pad:
        out += b"\x00" * pad
    return bytes(out)


def bf16_to_f32(raw: bytes) -> np.ndarray:
    u16 = np.frombuffer(raw, dtype="<u2")
    u32 = u16.astype("<u4") << 16
    return u32.view("<f4")


def f32_to_e4m3fn(x: np.ndarray) -> np.ndarray:
    """Exact IEEE-754 F32 -> FP8 E4M3FN (round-to-nearest-even, clamp to +-448.0, zero NaN/Inf)."""
    v = np.clip(x.astype(np.float32, copy=False), -448.0, 448.0)
    bits = v.view(np.uint32)
    sign = ((bits >> 24) & np.uint32(0x80)).astype(np.uint8)
    abits = bits & np.uint32(0x7FFFFFFF)
    out = np.zeros(v.shape, dtype=np.uint8)

    # Normal E4M3FN range: >= 2^-6 (0x3C800000); biased exp in 1..15 (e_f32 - 120)
    norm = abits >= np.uint32(0x3C800000)
    if np.any(norm):
        nb = abits[norm]
        # Shift 23-bit mantissa down to 3-bit mantissa (shift 20) with RTNE
        lsb = (nb >> np.uint32(20)) & np.uint32(1)
        rounded = nb + np.uint32(0x7FFFF) + lsb
        e_unb = (rounded >> np.uint32(23)).astype(np.int32) - 120
        m3 = ((rounded >> np.uint32(20)) & np.uint32(7)).astype(np.uint8)
        code = ((e_unb.astype(np.uint8)) << np.uint8(3)) | m3
        # Clamp max finite E4M3FN = 0x7E (448.0; 0x7F is NaN!)
        code = np.minimum(code, np.uint8(0x7E))
        out[norm] = code

    sub = (~norm) & (abits > np.uint32(0))
    if np.any(sub):
        # Subnormal value = m * 2^-9 for m in 0..7; q == 8 is normal code 0x08 (2^-6)
        sv = abits[sub].view(np.float32) * np.float32(512.0)
        q = np.rint(sv).astype(np.uint8)  # NumPy rint uses IEEE round-to-nearest-even
        out[sub] = q

    return sign | out


def e4m3fn_to_f32(codes: np.ndarray) -> np.ndarray:
    """Decode FP8 E4M3FN uint8 array to F32."""
    c = codes.astype(np.uint32)
    sign = np.where((c & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    exp = ((c >> 3) & 0x0F).astype(np.int32)
    mant = (c & 0x07).astype(np.float32)
    val = np.where(exp == 0, mant * np.float32(2.0 ** -9),
                   (np.float32(1.0) + mant * np.float32(0.125)) * np.exp2((exp - 7).astype(np.float32)))
    return sign * val


def repack_mxfp4(weight_raw: bytes, scale_raw: bytes, rows: int, cols: int) -> bytes:
    """Lossless OCP MXFP4 ([rows, cols/2] adjacent nibbles + [rows, cols/32] UE8M0) -> GGML MXFP4 (39)."""
    w = np.frombuffer(weight_raw, np.uint8).reshape(rows, cols // 2)
    e = np.frombuffer(scale_raw, np.uint8).reshape(rows, cols // BLOCK)
    codes = np.empty((rows, cols), np.uint8)
    codes[:, 0::2] = w & 0x0F
    codes[:, 1::2] = w >> 4
    codes = codes.reshape(rows, cols // BLOCK, BLOCK)
    qs = codes[:, :, :16] | (codes[:, :, 16:] << 4)
    return np.concatenate([e[:, :, None], qs], axis=2).tobytes()


def quantize_mxfp8(weight_bf16_raw: bytes, qscale_f32_raw: bytes, rows: int, cols: int) -> bytes:
    """Quantize unscaled BF16 [rows, cols] + exact power-of-2 F32 qscale [rows, cols/32] -> GGML MXFP8 (43)."""
    w = bf16_to_f32(weight_bf16_raw).reshape(rows, cols // BLOCK, BLOCK)
    s = np.frombuffer(qscale_f32_raw, dtype="<f4").reshape(rows, cols // BLOCK)
    sbits = s.view(np.uint32)
    bad = (sbits & np.uint32(0x807FFFFF)) != 0
    if np.any(bad) and np.any(s[bad] != 0.0):
        raise ValueError("qscale_weight contains non-power-of-two or negative scale")
    e8m0 = ((sbits >> np.uint32(23)) & np.uint32(0xFF)).astype(np.uint8)
    inv_s = np.divide(np.float32(1.0), s, out=np.zeros_like(s), where=s > 0.0)
    q = f32_to_e4m3fn(w * inv_s[:, :, None])
    return np.concatenate([e8m0[:, :, None], q], axis=2).tobytes()


def quantize_q8_0(bf16_raw: bytes, rows: int, cols: int) -> bytes:
    """Quantize BF16 [rows, cols] -> GGML Q8_0 (8): 2-byte f16 scale d + 32 int8 qs per 32-value block (34 bytes)."""
    if cols % BLOCK != 0:
        raise ValueError(f"Q8_0 cols={cols} not divisible by {BLOCK}")
    nb = cols // BLOCK
    row_bytes = nb * 34
    out = bytearray(rows * row_bytes)
    u16 = np.frombuffer(bf16_raw, dtype="<u2").reshape(rows, cols)
    chunk = 8192
    for r0 in range(0, rows, chunk):
        r1 = min(r0 + chunk, rows)
        w = (u16[r0:r1].astype("<u4") << 16).view("<f4").reshape(r1 - r0, nb, BLOCK)
        amax = np.max(np.abs(w), axis=-1)
        d16 = np.minimum(amax / np.float32(127.0), np.float32(65504.0)).astype("<f2")
        d32 = d16.astype(np.float32)
        inv = np.divide(np.float32(1.0), d32, out=np.zeros_like(d32), where=d32 > 0.0)
        q = np.clip(np.rint(w * inv[:, :, None]), -127.0, 127.0).astype(np.int8)
        blk = np.empty((r1 - r0, nb, 34), dtype=np.uint8)
        blk[:, :, :2] = d16.view(np.uint8).reshape(r1 - r0, nb, 2)
        blk[:, :, 2:] = q.view(np.uint8)
        out[r0 * row_bytes:r1 * row_bytes] = blk.tobytes()
    return bytes(out)


def dequantize_q8_0(q8_raw: bytes, rows: int, cols: int) -> np.ndarray:
    """Decode GGML Q8_0 [rows, cols] bytes back to F32."""
    nb = cols // BLOCK
    arr = np.frombuffer(q8_raw, dtype=np.uint8).reshape(rows, nb, 34)
    d = np.ascontiguousarray(arr[:, :, :2]).view("<f2").reshape(rows, nb).astype(np.float32)
    q = arr[:, :, 2:].view(np.int8).astype(np.float32)
    return (d[:, :, None] * q).reshape(rows, cols)


_GGML_LIB = None


def _load_ggml_q5k():
    global _GGML_LIB
    if _GGML_LIB is not None:
        return _GGML_LIB
    path = os.environ.get("GGML_LIB", os.path.expanduser("~/Projects/llama.cpp/build-hip/bin/libggml-base.so"))
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"libggml-base.so not found at {path} (set GGML_LIB to your llama.cpp libggml-base.so for --overlay-q5k)")
    lib = ctypes.CDLL(path)
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
    ]
    lib.ggml_row_size.restype = ctypes.c_size_t
    lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    lib.ggml_quantize_init.argtypes = [ctypes.c_int]
    lib.ggml_quantize_init(Q5_K)
    _GGML_LIB = lib
    return lib


def quantize_q5_k(bf16_raw: bytes, rows: int, cols: int) -> bytes:
    """Quantize BF16 [rows, cols] -> GGML Q5_K (13) via libggml-base (176 bytes per 256-value super-block)."""
    if cols % 256 != 0:
        raise ValueError(f"Q5_K cols={cols} not divisible by 256")
    lib = _load_ggml_q5k()
    row_bytes = int(lib.ggml_row_size(Q5_K, cols))
    if row_bytes != (cols // 256) * 176:
        raise RuntimeError(f"unexpected ggml Q5_K row_size {row_bytes} for cols={cols}")
    out = bytearray(rows * row_bytes)
    u16 = np.frombuffer(bf16_raw, dtype="<u2").reshape(rows, cols)

    def _run_slice(r0: int, r1: int) -> tuple[int, int, bytes]:
        nr = r1 - r0
        w = np.ascontiguousarray((u16[r0:r1].astype("<u4") << 16).view("<f4"))
        buf = ctypes.create_string_buffer(nr * row_bytes)
        wrote = int(lib.ggml_quantize_chunk(Q5_K, w.ctypes.data, buf, 0, nr, cols, None))
        if wrote != nr * row_bytes:
            raise RuntimeError(f"ggml_quantize_chunk(Q5_K) wrote {wrote} != {nr * row_bytes}")
        return r0, r1, buf.raw

    workers = min(16, max(1, os.cpu_count() or 1))
    if rows <= 256 or workers == 1:
        _, _, raw = _run_slice(0, rows)
        return raw
    slice_rows = max(64, min(1024, (rows + workers - 1) // workers))
    ranges = [(r0, min(r0 + slice_rows, rows)) for r0 in range(0, rows, slice_rows)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r0, r1, raw in ex.map(lambda ab: _run_slice(ab[0], ab[1]), ranges):
            out[r0 * row_bytes:r1 * row_bytes] = raw
    return bytes(out)


def parse_blocks(pattern: str) -> list[dict]:
    """Parse Mistral hybrid_layer_pattern into ordered blocks with exact safetensors sublayer indices."""
    blocks = []
    i, n = 0, len(pattern)
    while i < n:
        c = pattern[i]
        if c not in ("M", "*"):
            raise ValueError(f"pattern[{i}]={c!r}: expected mixer M or *")
        blk = {"idx": len(blocks), "mixer": c, "mixer_sub": i, "ffn": ".", "ffn_sub": -1}
        i += 1
        if i < n and pattern[i] in ("-", "E"):
            blk["ffn"] = pattern[i]
            # Critical safetensors quirk: shortcut MoE ('E') tensors live under mixer_sub, dense ('-') under ffn_sub.
            blk["ffn_sub"] = i if pattern[i] == "-" else blk["mixer_sub"]
            i += 1
        blocks.append(blk)
    return blocks


def gpt2_bytes_to_unicode() -> list[str]:
    bs = [b for b in range(256) if (33 <= b <= 126) or (161 <= b <= 172) or (174 <= b <= 255)]
    out = [""] * 256
    extra = 0
    for b in range(256):
        if b in bs:
            out[b] = chr(b)
        else:
            out[b] = chr(256 + extra)
            extra += 1
    return out


def build_tekken_kvs(tekken_path: str) -> list[bytes]:
    """Build tokenizer.ggml.* KVs for Tekken v15 (direct rank-BPE, no merges array needed)."""
    with open(tekken_path, encoding="utf-8") as f:
        tk = json.load(f)
    cfg = tk["config"]
    n_spec = int(cfg["default_num_special_tokens"])
    n_total = int(cfg["default_vocab_size"])
    specials = tk["special_tokens"]
    vocab = tk["vocab"]
    if len(specials) != n_spec or len(specials) + len(vocab) != n_total:
        raise ValueError(f"tekken.json counts mismatch: {len(specials)} + {len(vocab)} != {n_total}")
    b2u = gpt2_bytes_to_unicode()
    tokens = [""] * n_total
    ttypes = [0] * n_total
    for s in specials:
        r = int(s["rank"])
        tokens[r] = s["token_str"]
        # All special tokens 1..999 (including [THINK]=34, [/THINK]=35) are TOK_CONTROL so
        # parse_special=false never emits specials from user text (matching Tekken & Qwen4).
        ttypes[r] = TOK_UNKNOWN if r == 0 else TOK_CONTROL
    for v in vocab:
        r = int(v["rank"])
        tid = r + n_spec
        raw = base64.b64decode(v["token_bytes"])
        tokens[tid] = "".join(b2u[b] for b in raw)
        ttypes[tid] = TOK_NORMAL
    return [
        kv_str("tokenizer.ggml.model", "gpt2"),
        kv_str("tokenizer.ggml.pre", "tekken-num3"),
        kv_arr_str("tokenizer.ggml.tokens", tokens),
        kv_arr_i32("tokenizer.ggml.token_type", ttypes),
        kv_u32("tokenizer.ggml.bos_token_id", 1),
        kv_u32("tokenizer.ggml.eos_token_id", 2),
        kv_u32("tokenizer.ggml.unknown_token_id", 0),
        kv_u32("tokenizer.ggml.padding_token_id", 11),
    ]


class SafetensorsDir:
    """Lazy reader over a sharded safetensors directory (local or streaming from a Hugging Face repo)."""

    def __init__(self, src_dir: str, hf_repo: str = "", hf_rev: str | None = None):
        self.src_dir = src_dir
        self.hf_repo = hf_repo
        self.hf_rev = hf_rev
        self.streaming = bool(hf_repo)
        self._downloaded: set[str] = set()
        if self.streaming:
            os.makedirs(src_dir, exist_ok=True)
            for fname in ("params.json", "tekken.json", "consolidated.safetensors.index.json"):
                self._fetch_file(fname)
        idx_path = os.path.join(src_dir, "consolidated.safetensors.index.json")
        with open(idx_path, encoding="utf-8") as f:
            self.weight_map: dict[str, str] = json.load(f)["weight_map"]
        self.shards = sorted(set(self.weight_map.values()))
        self.meta: dict[str, tuple[str, str, list[int], int, int]] = {}
        self.fds: dict[str, int] = {}
        if not self.streaming:
            for sh in self.shards:
                self._open_shard(sh)

    def _fetch_file(self, filename: str) -> str:
        dst = os.path.join(self.src_dir, filename)
        if os.path.exists(dst):
            return dst
        from huggingface_hub import hf_hub_download
        t0 = time.time()
        print(f"  fetching {self.hf_repo}/{filename}...", flush=True)
        hf_hub_download(repo_id=self.hf_repo, filename=filename, revision=self.hf_rev, local_dir=self.src_dir)
        self._downloaded.add(filename)
        if filename.endswith(".safetensors"):
            sz = os.path.getsize(dst)
            print(f"  fetched {filename} ({sz / (1 << 30):.2f} GiB in {time.time() - t0:.1f}s)", flush=True)
        return dst

    def _open_shard(self, sh: str) -> None:
        if sh in self.fds:
            return
        p = self._fetch_file(sh) if self.streaming else os.path.join(self.src_dir, sh)
        fd = os.open(p, os.O_RDONLY)
        self.fds[sh] = fd
        hlen = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
        hdr = json.loads(os.pread(fd, hlen, 8))
        base = 8 + hlen
        for k, v in hdr.items():
            if k == "__metadata__":
                continue
            a, b = v["data_offsets"]
            self.meta[k] = (sh, v["dtype"], v["shape"], base + a, b - a)

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def all_keys(self) -> set[str]:
        return set(self.weight_map.keys())

    def shard_of(self, name: str) -> str:
        return self.weight_map[name]

    def evict_unused(self, keep_shards: set[str]) -> None:
        """In streaming --hf-repo mode, close and delete downloaded safetensors shards no longer needed."""
        if not self.streaming:
            return
        for sh in list(self.fds.keys()):
            if sh in keep_shards:
                continue
            os.close(self.fds.pop(sh))
            if sh in self._downloaded:
                p = os.path.join(self.src_dir, sh)
                if os.path.exists(p):
                    os.unlink(p)
                    print(f"  evicted cached shard {sh}", flush=True)
                self._downloaded.discard(sh)

    def close(self) -> None:
        for fd in self.fds.values():
            os.close(fd)
        self.fds.clear()

    def shape_dtype(self, name: str) -> tuple[str, list[int]]:
        if name not in self.meta:
            self._open_shard(self.weight_map[name])
        _, dt, sh, _, _ = self.meta[name]
        return dt, sh

    @staticmethod
    def _pread_all(fd: int, n: int, off: int) -> bytes:
        # Linux caps a single pread(2) at MAX_RW_COUNT (0x7ffff000 = 2 GiB - 4 KiB);
        # loop for large tensors like Flash-422B tok_embeddings / output (2.75 GiB).
        if n <= (1 << 30):
            data = os.pread(fd, n, off)
            if len(data) == n:
                return data
            if not data:
                return data
            chunks = [data]
            got = len(data)
        else:
            chunks = []
            got = 0
        while got < n:
            part = os.pread(fd, min(n - got, 1 << 30), off + got)
            if not part:
                break
            chunks.append(part)
            got += len(part)
        return b"".join(chunks)

    def read(self, name: str) -> bytes:
        if name not in self.meta:
            self._open_shard(self.weight_map[name])
        sh, _, _, off, n = self.meta[name]
        if sh not in self.fds:
            self._open_shard(sh)
        data = self._pread_all(self.fds[sh], n, off)
        if len(data) != n:
            raise IOError(f"{sh}: short read for {name}: {len(data)} != {n}")
        return data

    def read_slice(self, name: str, rel_off: int, nbytes: int) -> bytes:
        if name not in self.meta:
            self._open_shard(self.weight_map[name])
        sh, _, _, off, n = self.meta[name]
        if rel_off < 0 or rel_off + nbytes > n:
            raise ValueError(f"{name}: slice [{rel_off}, {rel_off + nbytes}) past {n}")
        if sh not in self.fds:
            self._open_shard(sh)
        data = self._pread_all(self.fds[sh], nbytes, off + rel_off)
        if len(data) != nbytes:
            raise IOError(f"{sh}: short slice read for {name}: {len(data)} != {nbytes}")
        return data


def permute_pixtral_qk_neox(bf16_raw: bytes, n_heads: int, head_dim: int, cols: int) -> bytes:
    """Permute Mistral adjacent complex pairs (H: 0..63, W: 64..127) -> NeoX half-split (re=[H,W], im=[H,W])."""
    w = np.frombuffer(bf16_raw, dtype="<u2").reshape(n_heads, head_dim, cols)
    half = head_dim // 2  # 64
    qtr = half // 2       # 32
    idx = np.empty(head_dim, dtype=np.int32)
    idx[0:qtr] = np.arange(0, half, 2)            # re_H
    idx[qtr:half] = np.arange(half, head_dim, 2)  # re_W
    idx[half:half + qtr] = np.arange(1, half, 2)  # im_H
    idx[half + qtr:head_dim] = np.arange(half + 1, head_dim, 2)  # im_W
    return np.ascontiguousarray(w[:, idx, :]).tobytes()


def permute_patch_merger(bf16_raw: bytes, out_dim: int, in_dim: int) -> bytes:
    """Permute patch_merger [out_dim, in_dim*4] from channel-major (in_dim, 4) -> patch-major (4, in_dim)."""
    w = np.frombuffer(bf16_raw, dtype="<u2").reshape(out_dim, in_dim, 4)
    return np.ascontiguousarray(np.transpose(w, (0, 2, 1))).tobytes()


def qtype_nbytes(qtype: int, dims: tuple[int, ...]) -> int:
    ne0 = dims[0]
    rows = 1
    for d in dims[1:]:
        rows *= d
    bv, bb = SIZES[qtype]
    if ne0 % bv != 0:
        raise ValueError(f"ne0={ne0} not divisible by block values {bv} for qtype {qtype}")
    return rows * (ne0 // bv) * bb


def write_gguf_file(path: str, kvs: list[bytes],
                    entries: list[tuple[str, tuple[int, ...], int, object]]) -> None:
    """Write a single GGUF shard atomically via .part; entry[3] is a callable returning exact bytes."""
    specs = []
    for name, dims, qtype, _ in entries:
        nb = qtype_nbytes(qtype, dims)
        specs.append((name, dims, qtype, nb))
    hdr = gguf_header(kvs, specs)
    part = path + ".part"
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(part, "wb") as f:
        f.write(hdr)
        for (name, dims, qtype, nb), (_, _, _, producer) in zip(specs, entries):
            data = producer()
            if len(data) != nb:
                raise ValueError(f"{name}: produced {len(data)} bytes, expected {nb}")
            f.write(data)
            pad = (-nb) % ALIGN
            if pad:
                f.write(b"\x00" * pad)
    os.replace(part, path)


def build_model_kvs(p: dict, blocks: list[dict], tekken_path: str, mtp_shortcut_moe: bool = True) -> list[bytes]:
    d = p["dim"]
    gdp = p["gdp"]
    dsa = p["dsa"]
    moe = p["moe"]
    wr = p["residual"]["wide_residual"]
    mtp = p["mtp"]
    gguf_name, _ = model_names(p, blocks)
    mixer_str = "".join(b["mixer"] for b in blocks)
    ffn_str = "".join(b["ffn"] for b in blocks)
    decay_cfg = gdp.get("decay")
    decay_lb = decay_cfg.get("lower_bound") if isinstance(decay_cfg, dict) else None
    router_bias_space = str(moe.get("router_bias_space", "score"))
    kvs = [
        kv_u32("general.alignment", ALIGN),
        kv_str("general.architecture", "mistral5"),
        kv_str("general.name", gguf_name),
        kv_u32("mistral5.block_count", len(blocks)),
        kv_u32("mistral5.embedding_length", d),
        kv_u32("mistral5.context_length", int(p["max_position_embeddings"])),
        kv_u32("mistral5.vocab_size", int(p["vocab_size"])),
        kv_str("mistral5.block_mixer", mixer_str),
        kv_str("mistral5.block_ffn", ffn_str),
        kv_u32("mistral5.attention.head_count", int(p["n_heads"])),
        kv_u32("mistral5.attention.head_count_kv", int(p["n_kv_heads"])),
        kv_u32("mistral5.attention.key_length", int(p["head_dim"])),
        kv_u32("mistral5.attention.value_length", int(p["head_dim"])),
        kv_f32("mistral5.attention.layer_norm_rms_epsilon", float(p["norm_eps"])),
        kv_u32("mistral5.dsa.topk", int(dsa["topk"])),
        kv_u32("mistral5.dsa.head_count", int(dsa["n_heads"])),
        kv_u32("mistral5.dsa.head_dim", int(dsa["head_dim"])),
        kv_f32("mistral5.dsa.norm_eps", float(dsa["norm_eps"])),
        kv_bool("mistral5.dsa.fp8_kv_cache", bool(dsa["fp8_kv_cache"])),
        kv_u32("mistral5.gdp.qk_head_count", int(gdp["n_qk_heads"])),
        kv_u32("mistral5.gdp.v_head_count", int(gdp["n_v_heads"])),
        kv_u32("mistral5.gdp.qk_head_dim", int(gdp["qk_head_dim"])),
        kv_u32("mistral5.gdp.v_head_dim", int(gdp["v_head_dim"])),
        kv_u32("mistral5.gdp.conv_kernel", int(gdp["conv_kernel_size"])),
        kv_u32("mistral5.gdp.num_householder", int(gdp["num_householder"])),
        kv_u32("mistral5.feed_forward_length", int(p["hidden_dim"])),
        kv_f32("mistral5.ffn.clamp_scale", float(p["squared_relu_tanh_clamp_scale"])),
        kv_u32("mistral5.expert_count", int(moe["num_experts"])),
        kv_u32("mistral5.expert_used_count", int(moe["num_experts_per_tok"])),
        kv_u32("mistral5.expert_feed_forward_length", int(moe["expert_hidden_dim"])),
        kv_u32("mistral5.expert_shared_count", int(moe["num_shared_experts"])),
        kv_u32("mistral5.expert_latent_dim", int(moe["expert_latent_dim"])),
        kv_f32("mistral5.expert_weights_scale", float(moe["routed_scale"])),
        kv_str("mistral5.moe.router_bias_space", router_bias_space),
        kv_u32("mistral5.wide_residual.streams", int(wr["num_residuals"])),
        kv_f32("mistral5.wide_residual.max_forget", float(wr["retention"]["max_forget"])),
        kv_u32("mistral5.mtp.layer_count", int(mtp["n_layers"])),
        kv_u32("mistral5.mtp.depth", int(mtp["depth"])),
        kv_bool("mistral5.mtp.dsa.fp8_kv_cache", bool(mtp["dsa"]["fp8_kv_cache"])),
        kv_bool("mistral5.mtp.shortcut_moe", mtp_shortcut_moe),
    ]
    if decay_lb is not None:
        kvs.append(kv_f32("mistral5.gdp.decay_lower_bound", float(decay_lb)))
    kvs.extend(build_tekken_kvs(tekken_path))
    return kvs


def make_entries(src: SafetensorsDir, p: dict, blocks: list[dict], bf16_dense: bool,
                 claimed: set[str], entry_shards: dict[str, set[str]] | None = None) -> tuple[list, list[list]]:
    """Build (global_and_mtp_entries, per_block_entries) and record every consumed safetensors key."""
    D = int(p["dim"])
    V = int(p["vocab_size"])
    FF = int(p["hidden_dim"])
    E = int(p["moe"]["num_experts"])
    EL = int(p["moe"]["expert_latent_dim"])
    EFF = int(p["moe"]["expert_hidden_dim"])
    HQ = int(p["n_heads"])
    HKV = int(p["n_kv_heads"])
    HD = int(p["head_dim"])
    IXH = int(p["dsa"]["n_heads"])
    IXD = int(p["dsa"]["head_dim"])
    GQK = int(p["gdp"]["n_qk_heads"]) * int(p["gdp"]["qk_head_dim"])
    GV = int(p["gdp"]["n_v_heads"]) * int(p["gdp"]["v_head_dim"])
    PH = int(p["gdp"]["num_householder"])
    CK = int(p["gdp"]["conv_kernel_size"])
    S = int(p["residual"]["wide_residual"]["num_residuals"])
    pending_shards: set[str] = set()

    def claim(k: str) -> str:
        if not src.has(k):
            raise KeyError(f"missing expected safetensors key: {k}")
        claimed.add(k)
        pending_shards.add(src.shard_of(k))
        return k

    def emit(out: list, name: str, dims: tuple[int, ...], qt: int, fn) -> None:
        out.append((name, dims, qt, fn))
        if entry_shards is not None:
            entry_shards[name] = set(pending_shards)
        pending_shards.clear()

    def bf16_raw(k: str):
        claim(k)
        return lambda k=k: src.read(k)

    def f32_from_bf16(k: str):
        claim(k)
        return lambda k=k: bf16_to_f32(src.read(k)).tobytes()

    def f32_raw(k: str):
        claim(k)
        return lambda k=k: src.read(k)

    def scaled_mat(prefix: str, rows: int, cols: int):
        wk = claim(f"{prefix}.weight")
        sk_name = f"{prefix}.qscale_weight"
        if not src.has(sk_name):
            return BF16, (lambda wk=wk: src.read(wk))
        sk = claim(sk_name)
        if bf16_dense:
            return BF16, (lambda wk=wk: src.read(wk))
        return MXFP8, (lambda wk=wk, sk=sk, r=rows, c=cols: quantize_mxfp8(src.read(wk), src.read(sk), r, c))

    def stacked_bf16(keys: list[str]):
        for k in keys:
            claim(k)
        return lambda keys=keys: b"".join(src.read(k) for k in keys)

    def expert_stack(prefix: str, which: str, rows: int, cols: int):
        ws = [claim(f"{prefix}.experts.{e}.{which}.weight") for e in range(E)]
        ss = [claim(f"{prefix}.experts.{e}.{which}.weight_scale") for e in range(E)]

        def build():
            parts = [repack_mxfp4(src.read(wk), src.read(sk), rows, cols) for wk, sk in zip(ws, ss)]
            return b"".join(parts)

        return build

    def add_dsa(out: list, spfx: str, gpfx: str):
        for gn, sn, rows, cols in (("attn_q", "wq", HQ * HD, D), ("attn_k", "wk", HKV * HD, D),
                                   ("attn_v", "wv", HKV * HD, D), ("attn_output", "wo", D, HQ * HD)):
            qt, fn = scaled_mat(f"{spfx}.attention.{sn}", rows, cols)
            emit(out, f"{gpfx}.{gn}.weight", (cols, rows), qt, fn)
        emit(out, f"{gpfx}.idx_q_norm.weight", (D,), BF16, bf16_raw(f"{spfx}.attention.indexer.q_input_norm.weight"))
        emit(out, f"{gpfx}.idx_q_norm.bias", (D,), BF16, bf16_raw(f"{spfx}.attention.indexer.q_input_norm.bias"))
        qt, fn = scaled_mat(f"{spfx}.attention.indexer.wq_b", IXH * IXD, D)
        emit(out, f"{gpfx}.idx_q.weight", (D, IXH * IXD), qt, fn)
        emit(out, f"{gpfx}.idx_k.weight", (D, IXD), BF16, bf16_raw(f"{spfx}.attention.indexer.wk.weight"))
        emit(out, f"{gpfx}.idx_k_norm.weight", (IXD,), BF16, bf16_raw(f"{spfx}.attention.indexer.k_norm.weight"))
        emit(out, f"{gpfx}.idx_k_norm.bias", (IXD,), BF16, bf16_raw(f"{spfx}.attention.indexer.k_norm.bias"))
        emit(out, f"{gpfx}.idx_w.weight", (D, IXH), BF16, bf16_raw(f"{spfx}.attention.indexer.weights_proj.weight"))

    def add_moe(out: list, spfx: str, gpfx: str, has_wide: bool, has_shortcut: bool = True):
        emit(out, f"{gpfx}.ffn_norm.weight", (D,), BF16, bf16_raw(f"{spfx}.ffn_norm.weight"))
        if has_wide:
            emit(out, f"{gpfx}.ffn_res_read", (S,), F32, f32_from_bf16(f"{spfx}.ffn_connection.reader.read_logit"))
            emit(out, f"{gpfx}.ffn_res_write", (S,), F32, f32_from_bf16(f"{spfx}.ffn_connection.writer.write_logit"))
            emit(out, f"{gpfx}.ffn_res_ret", (S,), F32,
                 f32_from_bf16(f"{spfx}.ffn_connection.writer.discount.retention_logit"))
            emit(out, f"{gpfx}.sc_moe_res_read", (S,), F32,
                 f32_from_bf16(f"{spfx}.shortcut_moe_reader.read_logit"))
        if has_shortcut:
            emit(out, f"{gpfx}.sc_moe_norm.weight", (D,), BF16, bf16_raw(f"{spfx}.shortcut_moe_pre_norm.weight"))
        emit(out, f"{gpfx}.ffn_gate_inp.weight", (D, E), BF16, bf16_raw(f"{spfx}.gate.weight"))
        emit(out, f"{gpfx}.exp_probs_b.bias", (E,), F32, f32_raw(f"{spfx}.router_biases"))
        emit(out, f"{gpfx}.ffn_lat_down.weight", (D, EL), BF16, bf16_raw(f"{spfx}.routed_expert_down_proj.weight"))
        emit(out, f"{gpfx}.ffn_lat_norm.weight", (EL,), BF16, bf16_raw(f"{spfx}.routed_expert_norm.weight"))
        emit(out, f"{gpfx}.ffn_lat_up.weight", (EL, D), BF16, bf16_raw(f"{spfx}.routed_expert_up_proj.weight"))
        emit(out, f"{gpfx}.ffn_up_exps.weight", (EL, EFF, E), MXFP4, expert_stack(spfx, "w1", EFF, EL))
        emit(out, f"{gpfx}.ffn_down_exps.weight", (EFF, EL, E), MXFP4, expert_stack(spfx, "w2", EL, EFF))
        qt1, fn1 = scaled_mat(f"{spfx}.shared_experts.w1", EFF, D)
        emit(out, f"{gpfx}.ffn_up_shexp.weight", (D, EFF), qt1, fn1)
        qt2, fn2 = scaled_mat(f"{spfx}.shared_experts.w2", D, EFF)
        emit(out, f"{gpfx}.ffn_down_shexp.weight", (EFF, D), qt2, fn2)

    # Global tensors + MTP
    head_entries: list = []
    emit(head_entries, "token_embd.weight", (D, V), BF16, bf16_raw("tok_embeddings.weight"))
    emit(head_entries, "output_norm.weight", (D,), BF16, bf16_raw("norm.weight"))
    emit(head_entries, "output_res_read", (S,), F32, f32_from_bf16("wide_residual_readout.read_logit"))
    emit(head_entries, "output.weight", (D, V), BF16, bf16_raw("output.weight"))
    emit(head_entries, "mtp.norm_e.weight", (D,), BF16, bf16_raw("mtp_norm_e.weight"))
    emit(head_entries, "mtp.norm_h.weight", (D,), BF16, bf16_raw("mtp_norm_h.weight"))
    emit(head_entries, "mtp.output_norm.weight", (D,), BF16, bf16_raw("mtp_norm.weight"))
    qtl, fnl = scaled_mat("mtp_linear", D, 2 * D)
    emit(head_entries, "mtp.linear.weight", (2 * D, D), qtl, fnl)
    emit(head_entries, "mtp.blk.0.attn_norm.weight", (D,), BF16, bf16_raw("mtp_layers.0.attention_norm.weight"))
    add_dsa(head_entries, "mtp_layers.0", "mtp.blk.0")
    mtp_has_shortcut = src.has("mtp_layers.0.shortcut_moe_pre_norm.weight")
    add_moe(head_entries, "mtp_layers.0", "mtp.blk.0", has_wide=False, has_shortcut=mtp_has_shortcut)

    # Decoder blocks
    blk_entries: list[list] = []
    for b in blocks:
        bi = b["idx"]
        ms = b["mixer_sub"]
        spfx = f"layers.{ms}"
        gpfx = f"blk.{bi}"
        ent: list = []
        emit(ent, f"{gpfx}.attn_norm.weight", (D,), BF16, bf16_raw(f"{spfx}.attention_norm.weight"))
        emit(ent, f"{gpfx}.attn_res_read", (S,), F32, f32_from_bf16(f"{spfx}.attention_connection.reader.read_logit"))
        emit(ent, f"{gpfx}.attn_res_write", (S,), F32, f32_from_bf16(f"{spfx}.attention_connection.writer.write_logit"))
        emit(ent, f"{gpfx}.attn_res_ret", (S,), F32,
             f32_from_bf16(f"{spfx}.attention_connection.writer.discount.retention_logit"))
        if b["mixer"] == "M":
            d_conv = GQK + GQK * PH + GV * PH
            emit(ent, f"{gpfx}.gdp_qkv.weight", (D, d_conv), BF16,
                 stacked_bf16([f"{spfx}.attention.wq.weight", f"{spfx}.attention.wk.weight",
                               f"{spfx}.attention.wv.weight"]))
            emit(ent, f"{gpfx}.gdp_qkv_conv.weight", (CK, d_conv), BF16,
                 stacked_bf16([f"{spfx}.attention.q_conv1d.weight", f"{spfx}.attention.k_conv1d.weight",
                               f"{spfx}.attention.v_conv1d.weight"]))
            emit(ent, f"{gpfx}.gdp_o_gate.weight", (D, GV), BF16, bf16_raw(f"{spfx}.attention.wo_gate.weight"))
            emit(ent, f"{gpfx}.gdp_decay.weight", (D, int(p["gdp"]["n_v_heads"])), BF16,
                 bf16_raw(f"{spfx}.attention.w_decay.weight"))
            emit(ent, f"{gpfx}.gdp_beta.weight", (D, int(p["gdp"]["n_v_heads"]) * PH), BF16,
                 bf16_raw(f"{spfx}.attention.w_beta.weight"))
            emit(ent, f"{gpfx}.gdp_a_log", (int(p["gdp"]["n_v_heads"]),), F32,
                 f32_from_bf16(f"{spfx}.attention.decay.A_log"))
            emit(ent, f"{gpfx}.gdp_dt_bias", (int(p["gdp"]["n_v_heads"]),), F32,
                 f32_from_bf16(f"{spfx}.attention.decay.dt_bias"))
            emit(ent, f"{gpfx}.gdp_o_norm.weight", (GV,), BF16, bf16_raw(f"{spfx}.attention.o_norm.weight"))
            emit(ent, f"{gpfx}.gdp_out.weight", (GV, D), BF16, bf16_raw(f"{spfx}.attention.wo.weight"))
        else:
            add_dsa(ent, spfx, gpfx)

        if b["ffn"] == "-":
            fpfx = f"layers.{b['ffn_sub']}"
            emit(ent, f"{gpfx}.ffn_norm.weight", (D,), BF16, bf16_raw(f"{fpfx}.ffn_norm.weight"))
            emit(ent, f"{gpfx}.ffn_res_read", (S,), F32, f32_from_bf16(f"{fpfx}.ffn_connection.reader.read_logit"))
            emit(ent, f"{gpfx}.ffn_res_write", (S,), F32, f32_from_bf16(f"{fpfx}.ffn_connection.writer.write_logit"))
            emit(ent, f"{gpfx}.ffn_res_ret", (S,), F32,
                 f32_from_bf16(f"{fpfx}.ffn_connection.writer.discount.retention_logit"))
            qt1, fn1 = scaled_mat(f"{fpfx}.ffn.ffn.w1", FF, D)
            emit(ent, f"{gpfx}.ffn_up.weight", (D, FF), qt1, fn1)
            qt2, fn2 = scaled_mat(f"{fpfx}.ffn.ffn.w2", D, FF)
            emit(ent, f"{gpfx}.ffn_down.weight", (FF, D), qt2, fn2)
        elif b["ffn"] == "E":
            add_moe(ent, spfx, gpfx, has_wide=True, has_shortcut=True)
        blk_entries.append(ent)

    return head_entries, blk_entries


def make_mmproj_entries(src: SafetensorsDir, p: dict, blocks: list[dict], claimed: set[str],
                        mm_shards: set[str] | None = None) -> tuple[list[bytes], list]:
    """Build Pixtral 30L mmproj GGUF KVs and tensor entries, claiming every vision safetensors key."""
    ve = p["vision_encoder"]
    D = int(ve["hidden_size"])           # 2048
    FF = int(ve["intermediate_size"])    # 6144
    NL = int(ve["num_hidden_layers"])    # 30
    NH = int(ve["num_attention_heads"])  # 16
    HD = D // NH                         # 128
    PS = int(ve["patch_size"])           # 14
    MG = int(ve["spatial_merge_size"])   # 2
    PD = int(p["dim"])
    IMG_BREAK_ID = int(ve["image_break_token_id"])  # 12
    IMG_END_ID = int(ve["image_end_token_id"])      # 13
    _, mm_name = model_names(p, blocks)

    def claim(k: str) -> str:
        if not src.has(k):
            raise KeyError(f"missing vision key: {k}")
        claimed.add(k)
        if mm_shards is not None:
            mm_shards.add(src.shard_of(k))
        return k

    def f32_from_bf16(k: str):
        claim(k)
        return lambda k=k: bf16_to_f32(src.read(k)).tobytes()

    def bf16_raw(k: str):
        claim(k)
        return lambda k=k: src.read(k)

    def embed_row(tid: int):
        if mm_shards is not None:
            mm_shards.add(src.shard_of("tok_embeddings.weight"))
        row_b = PD * 2
        return lambda tid=tid, row_b=row_b: src.read_slice("tok_embeddings.weight", tid * row_b, row_b)

    kvs = [
        kv_u32("general.alignment", ALIGN),
        kv_str("general.architecture", "clip"),
        kv_str("general.name", mm_name),
        kv_bool("clip.has_vision_encoder", True),
        kv_str("clip.projector_type", "pixtral"),
        kv_bool("clip.use_gelu", True),
        kv_u32("clip.vision.embedding_length", D),
        kv_u32("clip.vision.feed_forward_length", FF),
        kv_u32("clip.vision.block_count", NL),
        kv_u32("clip.vision.attention.head_count", NH),
        kv_u32("clip.vision.patch_size", PS),
        kv_u32("clip.vision.image_size", int(ve["max_image_size"])),
        kv_u32("clip.vision.spatial_merge_size", MG),
        kv_u32("clip.vision.projection_dim", PD),
        kv_f32("clip.vision.attention.layer_norm_epsilon", float(p["norm_eps"])),
        kv_f32("clip.vision.rope.freq_base", float(ve["rope_theta"])),
        kv_arr_f32("clip.vision.image_mean", CLIP_MEAN),
        kv_arr_f32("clip.vision.image_std", CLIP_STD),
    ]

    entries = [
        ("v.patch_embd.weight", (PS, PS, 3, D), F32, f32_from_bf16("vision_encoder.patch_conv.weight")),
        ("v.pre_ln.weight", (D,), F32, f32_from_bf16("vision_encoder.ln_pre.weight")),
    ]
    for i in range(NL):
        sp = f"vision_encoder.transformer.layers.{i}"
        gp = f"v.blk.{i}"
        qk_keys = (claim(f"{sp}.attention.wq.weight"), claim(f"{sp}.attention.wk.weight"),
                   claim(f"{sp}.attention.wv.weight"))

        def qkv_pack(ks=qk_keys):
            return (permute_pixtral_qk_neox(src.read(ks[0]), NH, HD, D)
                    + permute_pixtral_qk_neox(src.read(ks[1]), NH, HD, D)
                    + src.read(ks[2]))

        entries.extend([
            (f"{gp}.ln1.weight", (D,), F32, f32_from_bf16(f"{sp}.attention_norm.weight")),
            (f"{gp}.attn_qkv.weight", (D, 3 * D), BF16, qkv_pack),
            (f"{gp}.attn_out.weight", (D, D), BF16, bf16_raw(f"{sp}.attention.wo.weight")),
            (f"{gp}.ln2.weight", (D,), F32, f32_from_bf16(f"{sp}.ffn_norm.weight")),
            (f"{gp}.ffn_gate.weight", (D, FF), BF16, bf16_raw(f"{sp}.feed_forward.w1.weight")),
            (f"{gp}.ffn_up.weight", (D, FF), BF16, bf16_raw(f"{sp}.feed_forward.w3.weight")),
            (f"{gp}.ffn_down.weight", (FF, D), BF16, bf16_raw(f"{sp}.feed_forward.w2.weight")),
        ])
    pm_key = claim("patch_merger.merging_layer.weight")
    entries.extend([
        ("v.post_ln.weight", (D,), F32, f32_from_bf16("pre_mm_projector_norm.weight")),
        ("mm.patch_merger.weight", (4 * D, D), BF16,
         lambda k=pm_key: permute_patch_merger(src.read(k), D, D)),
        ("mm.0.weight", (D, PD), BF16, bf16_raw("vision_language_adapter.w_in.weight")),
        ("mm.2.weight", (PD, PD), BF16, bf16_raw("vision_language_adapter.w_out.weight")),
        ("v.token_embd.img_break", (PD,), BF16, embed_row(IMG_BREAK_ID)),
        ("v.token_embd.img_end", (PD,), BF16, embed_row(IMG_END_ID)),
    ])
    return kvs, entries


def export_mmproj(src: SafetensorsDir, p: dict, blocks: list[dict], out_path: str, claimed: set[str]) -> None:
    """Export standalone Pixtral 30L mmproj GGUF (F32 norms/patch_embd, BF16 linear weights + img_break)."""
    kvs, entries = make_mmproj_entries(src, p, blocks, claimed)
    t0 = time.time()
    write_gguf_file(out_path, kvs, entries)
    sz = os.path.getsize(out_path)
    print(f"  wrote {out_path} ({sz / (1 << 30):.2f} GiB, {len(entries)} tensors, {time.time() - t0:.1f}s)")


def _read_gguf_shard_index(path: str) -> tuple[int, str, list[tuple[str, tuple[int, ...], int, int, int]]]:
    """Read (alignment, general.name, [(name, dims, qtype, file_offset, nbytes)]) from one GGUF v3 shard."""
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        if ver != 3:
            raise ValueError(f"{path}: unsupported GGUF version {ver}")

        def rstr() -> str:
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8")

        def skip_val(vt: int) -> object:
            if vt in (0, 1, 7):
                return f.read(1)[0]
            if vt in (2, 3):
                return struct.unpack("<H", f.read(2))[0]
            if vt in (4, 5, 6):
                return struct.unpack("<I", f.read(4))[0]
            if vt in (10, 11, 12):
                return struct.unpack("<Q", f.read(8))[0]
            if vt == 8:
                return rstr()
            if vt == 9:
                it, cnt = struct.unpack("<IQ", f.read(12))
                fixed = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}
                if it in fixed:
                    f.seek(fixed[it] * cnt, os.SEEK_CUR)
                else:
                    for _ in range(cnt):
                        skip_val(it)
                return None
            raise ValueError(f"{path}: unknown GGUF kv type {vt}")

        align = 32
        gname = ""
        for _ in range(nkv):
            k = rstr()
            vt = struct.unpack("<I", f.read(4))[0]
            v = skip_val(vt)
            if k == "general.alignment" and isinstance(v, int) and v > 0:
                align = v
            elif k == "general.name" and isinstance(v, str):
                gname = v
        raw_t = []
        for _ in range(nt):
            name = rstr()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            qt, off = struct.unpack("<IQ", f.read(12))
            raw_t.append((name, dims, qt, off))
        pos = f.tell()
        base = (pos + align - 1) // align * align
        out = [(name, dims, qt, base + off, qtype_nbytes(qt, dims)) for name, dims, qt, off in raw_t]
        return align, gname, out


def export_overlay_entries(all_entries: list, out_path: str, mode: str = "q8", label: str = "") -> None:
    """Write standalone Q8_0 or Q5_K overlay GGUF from an ordered list of (name, dims, qtype, producer)."""
    if mode not in ("q8", "q5k"):
        raise ValueError(f"unknown overlay mode {mode!r}")
    if mode == "q5k":
        _load_ggml_q5k()
    ov_entries = []
    n_q5k, n_q8 = 0, 0
    for name, dims, qt, prod in all_entries:
        if not is_q8_overlay_tensor(name) or qt != BF16:
            continue
        if len(dims) != 2:
            raise ValueError(f"{name}: expected 2D BF16 for {mode} overlay, got dims={dims} qtype={qt}")
        cols, rows = dims
        if mode == "q5k" and rows % 16 == 0 and cols % 256 == 0:
            ov_entries.append((name, dims, Q5_K, lambda p=prod, r=rows, c=cols: quantize_q5_k(p(), r, c)))
            n_q5k += 1
        else:
            ov_entries.append((name, dims, Q8_0, lambda p=prod, r=rows, c=cols: quantize_q8_0(p(), r, c)))
            n_q8 += 1
    if not ov_entries:
        raise ValueError(f"no matching BF16 tensors found for {mode} overlay")
    if not label:
        label = overlay_label("Mistral-5", mode)
    kvs = [
        kv_u32("general.alignment", ALIGN),
        kv_str("osmos.overlay", label),
    ]
    t0 = time.time()
    write_gguf_file(out_path, kvs, ov_entries)
    sz = os.path.getsize(out_path)
    desc = f"{n_q5k} Q5_K + {n_q8} Q8_0" if mode == "q5k" else f"{n_q8} Q8_0"
    print(f"  wrote {out_path} ({sz / (1 << 30):.2f} GiB, {desc} tensors, {time.time() - t0:.1f}s)", flush=True)


def export_overlay_q8_entries(all_entries: list, out_path: str,
                              label: str = "Mistral-5 Q8_0 dense/GDP/latent/lm_head overlay") -> None:
    export_overlay_entries(all_entries, out_path, mode="q8", label=label)


def export_overlay_from_gguf(first_shard: str, out_path: str, mode: str = "q8", label: str = "") -> None:
    """Build Q8_0 or Q5_K overlay GGUF directly from an existing sharded (or single-file) lossless m5 GGUF."""
    if "-00001-of-" in first_shard:
        pat = first_shard.replace("-00001-of-", "-*-of-")
        shards = sorted(glob.glob(pat))
    else:
        shards = [first_shard]
    if not shards:
        raise FileNotFoundError(f"no GGUF shards matched {first_shard}")
    entries = []
    gname = ""
    for sh in shards:
        _, sh_name, ts = _read_gguf_shard_index(sh)
        if not gname and sh_name:
            gname = sh_name
        for name, dims, qt, off, nb in ts:
            if not is_q8_overlay_tensor(name) or qt != BF16:
                continue
            def _read(p=sh, o=off, n=nb):
                with open(p, "rb") as f:
                    f.seek(o)
                    b = f.read(n)
                if len(b) != n:
                    raise IOError(f"{p}: short read ({len(b)} != {n})")
                return b
            entries.append((name, dims, qt, _read))
    if not label:
        label = overlay_label(gname or "Mistral-5", mode)
    export_overlay_entries(entries, out_path, mode=mode, label=label)


def export_overlay_q8_from_gguf(first_shard: str, out_path: str, label: str = "") -> None:
    export_overlay_from_gguf(first_shard, out_path, mode="q8", label=label)


def check_conversions(src: SafetensorsDir, p: dict, blocks: list[dict]) -> None:
    """Self-verify MXFP4 repack, optional MXFP8 quantization, Pixtral RoPE permutation, and patch_merger permutation."""
    e2m1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                     -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
    D = int(p["dim"])
    EL = int(p["moe"]["expert_latent_dim"])
    EFF = int(p["moe"]["expert_hidden_dim"])
    HQ = int(p["n_heads"])
    HD = int(p["head_dim"])
    moe_sub = next(b["mixer_sub"] for b in blocks if b["ffn"] == "E")
    dsa_sub = next(b["mixer_sub"] for b in blocks if b["mixer"] == "*")

    # 1. MXFP4 lossless repack check on first MoE block expert 0 w1 (EFF x EL)
    wraw = src.read(f"layers.{moe_sub}.experts.0.w1.weight")
    sraw = src.read(f"layers.{moe_sub}.experts.0.w1.weight_scale")
    packed = repack_mxfp4(wraw, sraw, EFF, EL)
    nb_el = EL // BLOCK
    w = np.frombuffer(wraw, np.uint8).reshape(EFF, EL // 2)
    sc = np.frombuffer(sraw, np.uint8).reshape(EFF, nb_el)
    sc_f = (sc.astype(np.uint32) << 23).view(np.float32)
    ref = np.empty((EFF, EL), np.float32)
    ref[:, 0::2] = e2m1[w & 0x0F]
    ref[:, 1::2] = e2m1[w >> 4]
    ref = (ref.reshape(EFF, nb_el, BLOCK) * sc_f[:, :, None]).reshape(EFF, EL)
    pk = np.frombuffer(packed, np.uint8).reshape(EFF, nb_el, 17)
    ge = pk[:, :, 0].astype(np.int32)
    gqs = pk[:, :, 1:]
    got = np.empty((EFF, nb_el, BLOCK), np.float32)
    got[:, :, :16] = e2m1[gqs & 0x0F] * 2.0
    got[:, :, 16:] = e2m1[gqs >> 4] * 2.0
    got = (got * np.exp2((ge - 128).astype(np.float32))[:, :, None]).reshape(EFF, EL)
    assert np.array_equal(ref, got), "MXFP4 repack bit mismatch!"

    # 2. Optional MXFP8 quantization check on first DSA block wq (when qscale_weight present)
    qs_key = f"layers.{dsa_sub}.attention.wq.qscale_weight"
    if src.has(qs_key):
        wq = src.read(f"layers.{dsa_sub}.attention.wq.weight")
        qs = src.read(qs_key)
        m8 = quantize_mxfp8(wq, qs, HQ * HD, D)
        m8_arr = np.frombuffer(m8, np.uint8).reshape(HQ * HD, D // BLOCK, 33)
        s_got = (m8_arr[:, :, 0].astype(np.uint32) << 23).view(np.float32)
        w_deq = (e4m3fn_to_f32(m8_arr[:, :, 1:]) * s_got[:, :, None]).reshape(HQ * HD, D)
        w_ref = bf16_to_f32(wq).reshape(HQ * HD, D)
        rel = float(np.linalg.norm(w_deq - w_ref) / np.linalg.norm(w_ref))
        assert rel < 0.03, f"MXFP8 quantization rel error too large: {rel}"
        dense_msg = f"MXFP8 rel_l2={rel:.5f}"
    else:
        dense_msg = "dense=BF16"

    # 3. Pixtral RoPE permutation algebra check on vision layer 0
    ve = p["vision_encoder"]
    VD = int(ve["hidden_size"])
    VNH = int(ve["num_attention_heads"])
    VHD = VD // VNH
    theta = float(ve["rope_theta"])
    vq = src.read("vision_encoder.transformer.layers.0.attention.wq.weight")
    vk = src.read("vision_encoder.transformer.layers.0.attention.wk.weight")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((4, VD)).astype(np.float32)
    r_pos, c_pos = np.array([0, 1, 2, 3], np.float32), np.array([1, 0, 3, 2], np.float32)
    freqs = 1.0 / (theta ** (2.0 * np.arange(VHD // 2, dtype=np.float32) / float(VHD)))
    fh, fw = freqs[0::2], freqs[1::2]
    qn = (x @ bf16_to_f32(vq).reshape(VD, VD).T).reshape(4, VNH, VHD)
    kn = (x @ bf16_to_f32(vk).reshape(VD, VD).T).reshape(4, VNH, VHD)
    ang_n = np.concatenate([r_pos[:, None] * fh[None, :], c_pos[:, None] * fw[None, :]], axis=1)
    cn, sn = np.cos(ang_n)[:, None, :], np.sin(ang_n)[:, None, :]
    qnr = np.empty_like(qn)
    knr = np.empty_like(kn)
    qnr[:, :, 0::2] = qn[:, :, 0::2] * cn - qn[:, :, 1::2] * sn
    qnr[:, :, 1::2] = qn[:, :, 0::2] * sn + qn[:, :, 1::2] * cn
    knr[:, :, 0::2] = kn[:, :, 0::2] * cn - kn[:, :, 1::2] * sn
    knr[:, :, 1::2] = kn[:, :, 0::2] * sn + kn[:, :, 1::2] * cn
    dots_n = np.einsum("thd,shd->hts", qnr, knr)
    qp = (x @ bf16_to_f32(permute_pixtral_qk_neox(vq, VNH, VHD, VD)).reshape(VD, VD).T).reshape(4, VNH, VHD)
    kp = (x @ bf16_to_f32(permute_pixtral_qk_neox(vk, VNH, VHD, VD)).reshape(VD, VD).T).reshape(4, VNH, VHD)
    half = VHD // 2
    qpr = np.concatenate([qp[:, :, :half] * cn - qp[:, :, half:] * sn,
                          qp[:, :, :half] * sn + qp[:, :, half:] * cn], axis=-1)
    kpr = np.concatenate([kp[:, :, :half] * cn - kp[:, :, half:] * sn,
                          kp[:, :, :half] * sn + kp[:, :, half:] * cn], axis=-1)
    dots_p = np.einsum("thd,shd->hts", qpr, kpr)
    max_diff = float(np.max(np.abs(dots_n - dots_p)))
    assert max_diff < 1e-4, f"Pixtral RoPE permutation mismatch: {max_diff}"

    # 4. PatchMerger column permutation check
    pm = src.read("patch_merger.merging_layer.weight")
    feat = rng.standard_normal((4, VD)).astype(np.float32)  # 4 patches in 2x2 block
    y_ch = feat.T.reshape(4 * VD) @ bf16_to_f32(pm).reshape(VD, 4 * VD).T
    y_pt = feat.reshape(4 * VD) @ bf16_to_f32(permute_patch_merger(pm, VD, VD)).reshape(VD, 4 * VD).T
    pm_diff = float(np.max(np.abs(y_ch - y_pt)))
    assert pm_diff < 1e-4, f"PatchMerger permutation mismatch: {pm_diff}"
    print(f"  --check ok: MXFP4 bit-exact, {dense_msg}, Pixtral RoPE diff={max_diff:.2e}, PatchMerger diff={pm_diff:.2e}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Mistral 5 (NemoChonk Nano/Flash) safetensors to sharded GGUF v3")
    ap.add_argument("--src", default="", help="Local checkpoint dir with params.json, tekken.json, consolidated-*.safetensors")
    ap.add_argument("--hf-repo", default="", help="Stream safetensors shards on demand from HF repo (evicts shards after use)")
    ap.add_argument("--hf-rev", default=None, help="Optional git revision/commit for --hf-repo")
    ap.add_argument("--cache-dir", default="", help="Working download cache dir for --hf-repo (default: temp dir)")
    ap.add_argument("--from-gguf", default="", help="Existing lossless m5 GGUF (first shard) to build overlays from")
    ap.add_argument("--out", default="", help="Output prefix: <out>-0000k-of-0000N.gguf")
    ap.add_argument("--mmproj-out", default="", help="Optional standalone Pixtral mmproj GGUF output path")
    ap.add_argument("--overlay-q8", default="", help="Optional standalone Q8_0 dense/GDP/latent/lm_head overlay GGUF output path")
    ap.add_argument("--overlay-q5k", default="", help="Optional standalone Q5_K (Q5_KR on GPU) dense/GDP/latent/lm_head overlay GGUF output path")
    ap.add_argument("--bf16-dense", action="store_true", help="Keep qscale_weight layers in BF16 instead of MXFP8")
    ap.add_argument("--split-gb", type=float, default=16.0, help="Target shard size in GiB (default: 16)")
    ap.add_argument("--check", action="store_true", help="Run mathematical self-checks on live checkpoint weights")
    args = ap.parse_args()

    if args.from_gguf:
        if not args.overlay_q8 and not args.overlay_q5k:
            ap.error("--from-gguf requires --overlay-q8 and/or --overlay-q5k")
        if args.src or args.hf_repo or args.out or args.mmproj_out:
            ap.error("--from-gguf cannot be combined with --src, --hf-repo, --out, or --mmproj-out")
        if args.overlay_q8:
            export_overlay_from_gguf(args.from_gguf, args.overlay_q8, mode="q8")
        if args.overlay_q5k:
            export_overlay_from_gguf(args.from_gguf, args.overlay_q5k, mode="q5k")
        return
    if bool(args.src) == bool(args.hf_repo):
        ap.error("provide exactly one of --src or --hf-repo (or use --from-gguf with --overlay-q8/--overlay-q5k)")

    temp_cache = ""
    if args.hf_repo:
        src_dir = args.cache_dir or tempfile.mkdtemp(prefix="m5_stream_")
        if not args.cache_dir:
            temp_cache = src_dir
    else:
        src_dir = args.src

    src = SafetensorsDir(src_dir, hf_repo=args.hf_repo, hf_rev=args.hf_rev)
    try:
        with open(os.path.join(src_dir, "params.json"), encoding="utf-8") as f:
            p = json.load(f)
        blocks = parse_blocks(p["hybrid_layer_pattern"])
        gguf_name, _ = model_names(p, blocks)
        mtp_has_shortcut = src.has("mtp_layers.0.shortcut_moe_pre_norm.weight")
        has_qscale = any(k.endswith(".qscale_weight") for k in src.all_keys())

        if args.check:
            check_conversions(src, p, blocks)
        claimed: set[str] = set()
        entry_shards: dict[str, set[str]] = {}
        head_entries, blk_entries = make_entries(src, p, blocks, args.bf16_dense, claimed, entry_shards)

        mm_kvs: list[bytes] = []
        mm_entries: list = []
        mm_shards: set[str] = set()
        if args.mmproj_out or args.check:
            mm_kvs, mm_entries = make_mmproj_entries(src, p, blocks, claimed, mm_shards)
            if args.check and not args.mmproj_out:
                mm_bytes = sum(qtype_nbytes(qt, dims) for _, dims, qt, _ in mm_entries)
                print(f"  --check mmproj: {len(mm_entries)} tensors ({mm_bytes / (1 << 30):.2f} GiB)")
        else:
            for k in src.all_keys():
                if k.startswith(("vision_", "patch_merger.", "pre_mm_projector_norm.")):
                    claimed.add(k)

        missing = src.all_keys() - claimed
        if missing:
            raise RuntimeError(f"Unclaimed safetensors keys ({len(missing)}): {sorted(missing)[:10]}")

        if args.check:
            n_llm = len(head_entries) + sum(len(b) for b in blk_entries)
            llm_bytes = (sum(qtype_nbytes(qt, dims) for _, dims, qt, _ in head_entries)
                         + sum(qtype_nbytes(qt, dims) for b in blk_entries for _, dims, qt, _ in b))
            print(f"  --check completeness: all {len(claimed)}/{len(src.all_keys())} safetensors keys claimed "
                  f"({n_llm} LLM tensors, {llm_bytes / (1 << 30):.2f} GiB)")
            if not args.out and not args.mmproj_out and not args.overlay_q8 and not args.overlay_q5k:
                return

        # Pre-partition GGUF shards so streaming mode knows exact future shard dependencies for eviction.
        shards: list[list] = []
        shard_deps: list[set[str]] = []
        if args.out:
            split_bytes = int(args.split_gb * (1 << 30))
            shards = [list(head_entries)]
            cur_bytes = sum(qtype_nbytes(qt, dims) for _, dims, qt, _ in head_entries)
            for ent in blk_entries:
                eb = sum(qtype_nbytes(qt, dims) for _, dims, qt, _ in ent)
                if cur_bytes + eb > split_bytes and len(shards[-1]) > 0:
                    shards.append([])
                    cur_bytes = 0
                shards[-1].extend(ent)
                cur_bytes += eb
            for sh_ent in shards:
                deps: set[str] = set()
                for name, _, _, _ in sh_ent:
                    deps |= entry_shards.get(name, set())
                shard_deps.append(deps)

        ov_from_src = bool((args.overlay_q8 or args.overlay_q5k) and not args.out)
        ov_deps: set[str] = set()
        if ov_from_src:
            for name, _, qt, _ in list(head_entries) + [e for b in blk_entries for e in b]:
                if is_q8_overlay_tensor(name) and qt == BF16:
                    ov_deps |= entry_shards.get(name, set())

        if args.mmproj_out:
            t0 = time.time()
            write_gguf_file(args.mmproj_out, mm_kvs, mm_entries)
            sz = os.path.getsize(args.mmproj_out)
            print(f"  wrote {args.mmproj_out} ({sz / (1 << 30):.2f} GiB, {len(mm_entries)} tensors, {time.time() - t0:.1f}s)",
                  flush=True)
            keep = set(ov_deps)
            for d in shard_deps:
                keep |= d
            src.evict_unused(keep)

        if args.out:
            n_shards = len(shards)
            total_tensors = sum(len(s) for s in shards)
            base_kvs = build_model_kvs(p, blocks, os.path.join(src_dir, "tekken.json"),
                                       mtp_shortcut_moe=mtp_has_shortcut)
            dense_desc = "BF16" if (args.bf16_dense or not has_qscale) else "MXFP8"
            print(f"Converting {args.hf_repo or args.src} -> {n_shards} shards ({total_tensors} tensors, "
                  f"dense={dense_desc})...", flush=True)
            for si, ent in enumerate(shards):
                path = f"{args.out}-{si + 1:05d}-of-{n_shards:05d}.gguf"
                if os.path.exists(path):
                    print(f"  skip existing {path}", flush=True)
                else:
                    kvs = list(base_kvs) if si == 0 else [
                        kv_u32("general.alignment", ALIGN),
                        kv_str("general.architecture", "mistral5"),
                        kv_str("general.name", gguf_name),
                    ]
                    kvs.extend([
                        kv_u16("split.no", si),
                        kv_u16("split.count", n_shards),
                        kv_i32("split.tensors.count", total_tensors),
                    ])
                    t0 = time.time()
                    write_gguf_file(path, kvs, ent)
                    sz = os.path.getsize(path)
                    print(f"  shard {si + 1}/{n_shards}: {path} ({sz / (1 << 30):.2f} GiB, {len(ent)} tensors, {time.time() - t0:.1f}s)",
                          flush=True)
                keep = set(ov_deps)
                for rem in shard_deps[si + 1:]:
                    keep |= rem
                src.evict_unused(keep)

        for mode, ov_path in (("q8", args.overlay_q8), ("q5k", args.overlay_q5k)):
            if not ov_path:
                continue
            lbl = overlay_label(gguf_name, mode)
            if args.out:
                first_sh = f"{args.out}-00001-of-{len(shards):05d}.gguf"
                export_overlay_from_gguf(first_sh, ov_path, mode=mode, label=lbl)
            else:
                all_entries = list(head_entries) + [e for b in blk_entries for e in b]
                export_overlay_entries(all_entries, ov_path, mode=mode, label=lbl)
    finally:
        src.close()
        if temp_cache and os.path.isdir(temp_cache):
            shutil.rmtree(temp_cache, ignore_errors=True)


if __name__ == "__main__":
    main()
