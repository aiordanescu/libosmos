#!/usr/bin/env python3
"""hy4_int4_gguf.py - lossless conversion of tencent/Hy4.1-flash-INT4 to 2-shard split osmos GGUF.

Every weight value in the official mixed-precision checkpoint is preserved with zero requantization loss
(except the four tiny MLA/indexer Q8_0 tensors required by osmos's absorbed MLA kernels):
  - Dense projections, embeddings, lm_head, L0 attention & dense FFN, shared experts, routed_down/up,
    engram_kv, indexer q_b/k/proj: verbatim BF16 (ggml 30).
  - L1..41 attention (q_b_proj, linear_gate, o_proj): lossless FP8_128 (osmos type 60, 1x128 blocks:
    4-byte F32 scale from the checkpoint's 128x128 BF16 weight_scale + 128 E4M3FN codes).
  - L1..41 routed experts (41 x 512 x 3): lossless Q4_128 (osmos type 61, 1x128 blocks: 4-byte F32 scale
    from the checkpoint's BF16 group-128 scale + 4x16 B Q4_0 split-nibble sub-blocks).
  - Absorbed MLA kv_b_proj (split into attn_k_b [nope, kv_lora, H] and attn_v_b [kv_lora, v_dim, H]) and
    sparse indexer key_value/key_gate compressors: Q8_0 (ggml 8, exact ggml quantize_row_q8_0_ref).
  - Norms, routers, iHC (fn, base, scale), sinks, indexer APE, Engram biases/scales/norms, and
    engram_gate (norm_key * norm_query): F32 (ggml 0).
  - Engram table (4 layers x ~165M x 96 BF16 = 660,006,416 rows, 118.02 GiB): verbatim BF16 in shard 2
    (Hy4.1-flash-INT4-00002-of-00002.gguf), streamed in parallel 64 MiB Range chunks straight to os.pwrite
    with zero temporary shard file on disk.

Streaming & tight-disk safety:
  - Model shards (126 shards, ~700 MB avg) are converted one shard at a time (optional 1-shard background
    prefetch), written directly via os.pwrite, and deleted when --delete-source is set.
  - Engram shards (4 shards, ~31.7 GB each) stream via 64 MiB chunks directly to shard 2 with chunk-level
    resume state in <file>.part.progress.json and zero scratch file on disk.
  - A .part becomes its final name only once every byte of every tensor has been written and fsynced.

Usage:
  python3 tools/convert/hy4_int4_gguf.py --out-dir <out-dir> --delete-source
  python3 tools/convert/hy4_int4_gguf.py --out-dir <out-dir> --spot-check [--src <hf dir>]
  python3 tools/convert/hy4_int4_gguf.py --out-dir <out-dir> --check [--src <hf dir>]
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
import hashlib
import json
import math
import os
import re
import struct
import sys
import time
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from qtypes import SIZES as QTYPE_SIZES  # noqa: E402

DEFAULT_REPO = "tencent/Hy4.1-flash-INT4"
DEFAULT_REV = "511b3709fccd1889fbc2f5abb8b957fbdbaf1872"
SOURCE_STAMP = "source.json"  # (in .meta: the repo and revision an output folder is of)
MODEL_FILENAME = "Hy4.1-flash-INT4-00001-of-00002.gguf"
ENGRAM_FILENAME = "Hy4.1-flash-INT4-00002-of-00002.gguf"
ENGRAM_TENSOR = "per_layer_token_embd.weight"

# GGUF v3 constants
GGUF_MAGIC = 0x46554747
GGUF_VERSION = 3
GGUF_ALIGN = 32

GGUF_T_UINT8 = 0
GGUF_T_INT8 = 1
GGUF_T_UINT16 = 2
GGUF_T_INT16 = 3
GGUF_T_UINT32 = 4
GGUF_T_INT32 = 5
GGUF_T_FLOAT32 = 6
GGUF_T_BOOL = 7
GGUF_T_STRING = 8
GGUF_T_ARRAY = 9
GGUF_T_UINT64 = 10
GGUF_T_INT64 = 11
GGUF_T_FLOAT64 = 12

# GGML / osmos tensor type IDs (block sizes always read from include/osmos/model/qtype.h via qtypes.py)
GGML_F32 = 0
GGML_Q8_0 = 8
GGML_BF16 = 30
GGML_FP8_128 = 60
GGML_Q4_128 = 61

F16_MAX = 65504.0
INT64_MAX = (1 << 63) - 1
ENGRAM_CHUNK_BYTES = 64 << 20  # 64 MiB streaming chunks for Engram shard 2
Q4_EXPERT_CHUNK = 64  # experts per chunk to cap RAM usage

RE_LAYER = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
RE_EG_KEY_W = re.compile(r"^engram_layer\.key_projs\.(\d+)\.weight$")
RE_EG_KEY_B = re.compile(r"^engram_layer\.key_projs\.(\d+)\.bias$")
RE_EG_LNORM = re.compile(r"^engram_layer\.lookup_per_head_norms\.(\d+)\.weight$")
RE_EG_NKEY = re.compile(r"^engram_layer\.norm_key\.(\d+)\.weight$")
RE_EG_NQUERY = re.compile(r"^engram_layer\.norm_query\.(\d+)\.weight$")
RE_EG_HCSCALE = re.compile(r"^engram_layer\.unified_per_hc_scales\.(\d+)$")


def align_up(x: int, a: int = GGUF_ALIGN) -> int:
    return (x + a - 1) // a * a


def tensor_nbytes(dims: list[int], ttype: int) -> int:
    n = 1
    for d in dims:
        n *= d
    bs, tb = QTYPE_SIZES[ttype]
    assert n % bs == 0, f"values {n} not divisible by block size {bs} for type {ttype}"
    return (n // bs) * tb


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def pack_kv_scalar(key: str, vtype: int, val) -> bytes:
    out = pack_str(key) + struct.pack("<I", vtype)
    if vtype == GGUF_T_STRING:
        return out + pack_str(val)
    if vtype == GGUF_T_BOOL:
        return out + struct.pack("<?", bool(val))
    fmts = {
        GGUF_T_UINT8: "<B", GGUF_T_INT8: "<b", GGUF_T_UINT16: "<H", GGUF_T_INT16: "<h",
        GGUF_T_UINT32: "<I", GGUF_T_INT32: "<i", GGUF_T_FLOAT32: "<f",
        GGUF_T_UINT64: "<Q", GGUF_T_INT64: "<q", GGUF_T_FLOAT64: "<d",
    }
    return out + struct.pack(fmts[vtype], val)


def pack_kv_array(key: str, elem_type: int, vals) -> bytes:
    out = bytearray(pack_str(key))
    out += struct.pack("<IIQ", GGUF_T_ARRAY, elem_type, len(vals))
    if elem_type == GGUF_T_STRING:
        for v in vals:
            out += pack_str(v)
    elif elem_type == GGUF_T_BOOL:
        out += struct.pack(f"<{len(vals)}?", *[bool(v) for v in vals])
    else:
        dtypes = {
            GGUF_T_UINT32: "<u4", GGUF_T_INT32: "<i4", GGUF_T_INT64: "<i8",
            GGUF_T_UINT64: "<u8", GGUF_T_FLOAT32: "<f4",
        }
        out += np.asarray(vals, dtype=dtypes[elem_type]).tobytes()
    return bytes(out)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def e4m3_u8_to_f32(u8: np.ndarray) -> np.ndarray:
    s = np.where((u8 & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    e = ((u8 >> 3) & 0x0F).astype(np.int32)
    m = (u8 & 0x07).astype(np.float32)
    mag = np.where(e == 0, m * np.float32(2.0 ** -9),
                   (np.float32(1.0) + m / np.float32(8.0)) * np.ldexp(np.ones_like(m), e - 7))
    out = (s * mag).astype(np.float32)
    return np.where((u8 & 0x7F) == 0x7F, np.float32(np.nan), out)


def draw_hash_multipliers(seed: int, layer_id: int, n_gram: int, compressed: int) -> list[int]:
    """Exact match to HYV4FlashEngramLayer.draw_hash_multipliers (oracle/hy4_engram_rows.py)."""
    half_bound = max(1, INT64_MAX // compressed // 2)
    drawn = np.random.default_rng(seed + 10007 * layer_id).integers(0, half_bound, size=n_gram, dtype=np.int64)
    return [int(x) for x in (drawn * 2 + 1).tolist()]


def check_bf16_finite(u16: np.ndarray, name: str, limit_f16: bool = True) -> float:
    assert not np.any((u16 & 0x7F80) == 0x7F80), f"{name}: non-finite BF16 value"
    mx_u16 = int(np.max(u16 & 0x7FFF)) if u16.size else 0
    mx = float(bf16_u16_to_f32(np.array([mx_u16], dtype=np.uint16))[0])
    if limit_f16:
        assert mx <= F16_MAX, f"{name}: BF16 value {mx} exceeds F16 max {F16_MAX}"
    return mx


def check_f32_finite(arr: np.ndarray, name: str) -> float:
    assert np.all(np.isfinite(arr)), f"{name}: non-finite F32 value"
    return float(np.max(np.abs(arr))) if arr.size else 0.0


def pwrite_all(fd: int, data: bytes | memoryview, offset: int) -> None:
    mv = memoryview(data)
    written = 0
    total = len(mv)
    while written < total:
        n = os.pwrite(fd, mv[written:], offset + written)
        if n <= 0:
            raise OSError(f"short pwrite at offset {offset + written}")
        written += n


def pread_all(fd: int, length: int, offset: int) -> bytes:
    buf = bytearray(length)
    mv = memoryview(buf)
    got = 0
    while got < length:
        chunk = os.pread(fd, min(64 << 20, length - got), offset + got)
        if not chunk:
            raise EOFError(f"short pread at offset {offset + got} (want {length}, got {got})")
        mv[got:got + len(chunk)] = chunk
        got += len(chunk)
    return bytes(buf)


def hf_auth_headers() -> dict[str, str]:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or ""
    return {"Authorization": f"Bearer {tok}"} if tok else {}


def fetch_url_range(url: str, start: int, length: int, retries: int = 8) -> bytes:
    last_err = None
    hdrs = hf_auth_headers()
    hdrs["Range"] = f"bytes={start}-{start + length - 1}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) != length:
                raise IOError(f"range length mismatch: got {len(data)} want {length}")
            return data
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** attempt, 20))
    raise RuntimeError(f"failed fetching {url} [{start}:{start + length}]: {last_err}")


def fetch_url_bytes(url: str, retries: int = 6) -> bytes:
    last_err = None
    hdrs = hf_auth_headers()
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** attempt, 15))
    raise RuntimeError(f"failed fetching {url}: {last_err}")


class SafeTensorsFile:
    """Minimal zero-dependency safetensors reader."""

    def __init__(self, path: str):
        self.path = path
        self.fd = os.open(path, os.O_RDONLY)
        hdr_len = struct.unpack("<Q", pread_all(self.fd, 8, 0))[0]
        self.data0 = 8 + hdr_len
        self.header = json.loads(pread_all(self.fd, hdr_len, 8))

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def meta(self, key: str) -> tuple[str, list[int]]:
        t = self.header[key]
        return t["dtype"], list(t["shape"])

    def read_raw(self, key: str, start: int = 0, length: int | None = None) -> bytes:
        t = self.header[key]
        s, e = t["data_offsets"]
        n = (e - s - start) if length is None else length
        assert 0 <= start and start + n <= e - s, (key, start, n, e - s)
        return pread_all(self.fd, n, self.data0 + s + start)

    def read_array(self, key: str) -> tuple[str, list[int], np.ndarray]:
        dt, shape = self.meta(key)
        raw = self.read_raw(key)
        dtypes = {"BF16": "<u2", "F32": "<f4", "F8_E4M3": "u1", "I32": "<i4", "I64": "<i8"}
        if dt not in dtypes:
            raise ValueError(f"unsupported safetensors dtype {dt} for {key}")
        return dt, shape, np.frombuffer(raw, dtype=dtypes[dt]).reshape(shape)


def quantize_q8_0_f32(w_f32: np.ndarray) -> bytes:
    """Exact ggml quantize_row_q8_0_ref (32-value blocks: 2B f16 d + 32B int8 qs, round-half-away-from-zero)."""
    assert w_f32.shape[-1] % 32 == 0, f"Q8_0 cols {w_f32.shape} not divisible by 32"
    x = np.ascontiguousarray(w_f32, dtype=np.float32).reshape(-1, 32)
    assert np.all(np.isfinite(x)), "non-finite value in Q8_0 input"
    amax = np.max(np.abs(x), axis=1)
    d = np.minimum(amax / np.float32(127.0), np.float32(F16_MAX)).astype(np.float32)
    nz = d != np.float32(0.0)
    safe_d = np.where(nz, d, np.float32(1.0))
    inv_d = np.where(nz, np.float32(1.0) / safe_d, np.float32(0.0))
    inv_d = np.where(np.isfinite(inv_d), inv_d, np.float32(0.0))
    s = np.clip(x * inv_d[:, None], np.float32(-127.0), np.float32(127.0))
    # C roundf(): round half away from zero
    q = (np.sign(s) * np.floor(np.abs(s) + np.float32(0.5))).astype(np.int8)
    d_f16 = np.where(inv_d != np.float32(0.0), d, np.float32(0.0)).astype("<f2").view(np.uint8).reshape(-1, 2)
    out = np.empty((x.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d_f16
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def pack_fp8_128_2d(w_u8: np.ndarray, scale_f32: np.ndarray) -> tuple[bytes, float]:
    """Pack [R, K] F8_E4M3 + [R//128, K//128] F32 scale into lossless FP8_128 [R, (K//128)*132] bytes."""
    R, K = w_u8.shape
    assert R % 128 == 0 and K % 128 == 0, f"bad FP8_128 shape {w_u8.shape}"
    assert scale_f32.shape == (R // 128, K // 128), f"scale shape {scale_f32.shape} vs weight {w_u8.shape}"
    assert np.all(np.isfinite(scale_f32)), "non-finite FP8 scale"
    assert not np.any((w_u8 & 0x7F) == 0x7F), "E4M3 NaN code in weight"
    max_s = float(np.max(np.abs(scale_f32))) if scale_f32.size else 0.0
    max_abs = max_s * 448.0
    if max_abs > F16_MAX:
        exact = float(np.max(np.abs(
            e4m3_u8_to_f32(w_u8) * np.repeat(np.repeat(scale_f32, 128, axis=0), 128, axis=1)
        )))
        assert exact <= F16_MAX, f"FP8_128 weight exceeds F16 max: {exact}"
        max_abs = exact
    nb = K // 128
    s_rep = np.ascontiguousarray(np.repeat(scale_f32, 128, axis=0), dtype="<f4")
    out = np.empty((R, nb, 132), dtype=np.uint8)
    out[:, :, :4] = s_rep.view(np.uint8).reshape(R, nb, 4)
    out[:, :, 4:] = w_u8.reshape(R, nb, 128)
    return out.tobytes(), max_abs


def pack_q4_128_chunk(packed_i32: np.ndarray, scale_f32: np.ndarray) -> tuple[bytes, float]:
    """Pack [C, R, K//8] packed symmetric-int4 (nibble-8) + [C, R, K//128] F32 scale into lossless Q4_128.

    Layout per 128-value block (68 bytes, matching kernels/quant.h & quant_f16.h):
      - bytes [0..3]:   float32 scale d
      - bytes [4..67]:  4 x 16-byte Q4_0 split-nibble sub-blocks (values 0..15 in low nibbles, 16..31 in high nibbles).
    """
    C, R, w32_cols = packed_i32.shape
    K = w32_cols * 8
    assert K % 128 == 0, f"bad Q4_128 K={K}"
    nb = K // 128
    assert scale_f32.shape == (C, R, nb), f"Q4_128 scale shape {scale_f32.shape} vs {(C, R, nb)}"
    assert np.all(np.isfinite(scale_f32)), "non-finite Q4_128 scale"
    max_abs = float(np.max(np.abs(scale_f32))) * 8.0 if scale_f32.size else 0.0
    assert max_abs <= F16_MAX, f"Q4_128 weight bound {max_abs} exceeds F16 max"
    raw_u8 = np.ascontiguousarray(packed_i32, dtype="<i4").view(np.uint8).reshape(C, R, nb, 4, 16)
    out = np.empty((C, R, nb, 68), dtype=np.uint8)
    out[..., :4] = np.ascontiguousarray(scale_f32, dtype="<f4").view(np.uint8).reshape(C, R, nb, 4)
    q_sub = out[..., 4:].reshape(C, R, nb, 4, 16)
    q_sub[..., 0::2] = (raw_u8[..., :8] & 0x0F) | ((raw_u8[..., 8:] & 0x0F) << 4)
    q_sub[..., 1::2] = (raw_u8[..., :8] >> 4) | (raw_u8[..., 8:] & 0xF0)
    return out.tobytes(), max_abs


def decode_q4_128_bytes(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Independent reference decoder for Q4_128 matching kernels/quant.h decode<kQ4_128>."""
    K = shape[-1]
    assert K % 128 == 0
    nb = K // 128
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(*shape[:-1], nb, 68)
    d = np.ascontiguousarray(blocks[..., :4]).view("<f4")  # [..., nb, 1]
    qs = blocks[..., 4:].reshape(*shape[:-1], nb, 4, 16)
    lo = (qs & 0x0F).astype(np.float32) - np.float32(8.0)
    hi = (qs >> 4).astype(np.float32) - np.float32(8.0)
    vals = np.concatenate([lo, hi], axis=-1).reshape(*shape[:-1], nb, 128)
    return (vals * d).reshape(shape).astype(np.float32)


def decode_q8_0_bytes(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Independent reference decoder for Q8_0 matching kernels/quant.h."""
    K = shape[-1]
    assert K % 32 == 0
    blocks = np.frombuffer(raw, dtype=np.uint8).reshape(*shape[:-1], K // 32, 34)
    d = np.ascontiguousarray(blocks[..., :2]).view("<f2").astype(np.float32)
    q = blocks[..., 2:].view(np.int8).astype(np.float32)
    return (d * q).reshape(shape).astype(np.float32)


def build_tokenizer_kvs(tok_json: dict, tok_cfg: dict, chat_template: str, tc: dict) -> list[bytes]:
    """Build complete tokenizer.ggml.* + tokenizer.chat_template KVs directly from HF tokenizer files."""
    vocab_size = int(tc["vocab_size"])
    hf_vocab = tok_json["model"]["vocab"]
    added = tok_json.get("added_tokens", [])
    tokens = [""] * vocab_size
    ttypes = [1] * vocab_size  # TOK_TYPE_NORMAL = 1
    seen = [False] * vocab_size
    for s, tid in hf_vocab.items():
        assert 0 <= tid < vocab_size, f"vocab id {tid} out of range {vocab_size}"
        tokens[tid] = s
        seen[tid] = True
    for a in added:
        tid = int(a["id"])
        assert 0 <= tid < vocab_size, f"added_token id {tid} out of range {vocab_size}"
        tokens[tid] = a["content"]
        ttypes[tid] = 3 if a.get("special", False) else 4  # 3=CONTROL, 4=USER
        seen[tid] = True
    missing = [i for i, ok in enumerate(seen) if not ok]
    assert not missing, f"vocab gaps in tokenizer.json ({len(missing)}, first {missing[:5]})"

    raw_merges = tok_json["model"]["merges"]
    merges = [m if isinstance(m, str) else f"{m[0]} {m[1]}" for m in raw_merges]

    bos_id = int(tc["bos_token_id"])
    eos_id = int(tc["eos_token_id"])
    pad_id = int(tc["pad_token_id"])
    for nm, tid, cfg_k in [("bos", bos_id, "bos_token"), ("eos", eos_id, "eos_token"), ("pad", pad_id, "pad_token")]:
        want = tok_cfg.get(cfg_k)
        if isinstance(want, dict):
            want = want.get("content")
        if want:
            assert tokens[tid] == want, f"{nm}_token_id {tid} text {tokens[tid]!r} != tokenizer_config {want!r}"

    clean_spaces = bool(tok_cfg.get("clean_up_tokenization_spaces", False))
    return [
        pack_kv_scalar("tokenizer.ggml.model", GGUF_T_STRING, "gpt2"),
        pack_kv_scalar("tokenizer.ggml.pre", GGUF_T_STRING, "hy_v4"),
        pack_kv_array("tokenizer.ggml.tokens", GGUF_T_STRING, tokens),
        pack_kv_array("tokenizer.ggml.token_type", GGUF_T_INT32, ttypes),
        pack_kv_array("tokenizer.ggml.merges", GGUF_T_STRING, merges),
        pack_kv_scalar("tokenizer.ggml.bos_token_id", GGUF_T_UINT32, bos_id),
        pack_kv_scalar("tokenizer.ggml.eos_token_id", GGUF_T_UINT32, eos_id),
        pack_kv_scalar("tokenizer.ggml.padding_token_id", GGUF_T_UINT32, pad_id),
        pack_kv_scalar("tokenizer.ggml.add_bos_token", GGUF_T_BOOL, False),
        pack_kv_scalar("tokenizer.ggml.add_eos_token", GGUF_T_BOOL, False),
        pack_kv_scalar("tokenizer.ggml.clean_spaces", GGUF_T_BOOL, clean_spaces),
        pack_kv_scalar("tokenizer.chat_template", GGUF_T_STRING, chat_template),
    ]


def read_vocab_kvs(gguf_path: str, tokenizer_json: dict, vocab_size: int) -> list[bytes]:
    """Optional: extract raw tokenizer.* KVs from --vocab-from after verifying against HF tokenizer.json."""
    raw_kvs: list[bytes] = []
    tokens: list[str] | None = None
    with open(gguf_path, "rb") as f:
        assert f.read(4) == b"GGUF", f"{gguf_path}: not GGUF"
        ver, _nt, nkv = struct.unpack("<IQQ", f.read(20))
        assert ver == 3, f"{gguf_path}: version {ver}"

        def rstr() -> str:
            n, = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8")

        def skip_val(t: int):
            sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            if t == GGUF_T_STRING:
                f.seek(struct.unpack("<Q", f.read(8))[0], os.SEEK_CUR)
                return
            if t == GGUF_T_ARRAY:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et == GGUF_T_STRING:
                    for _ in range(cnt):
                        f.seek(struct.unpack("<Q", f.read(8))[0], os.SEEK_CUR)
                else:
                    f.seek(cnt * sz[et], os.SEEK_CUR)
                return
            f.seek(sz[t], os.SEEK_CUR)

        for _ in range(nkv):
            p0 = f.tell()
            key = rstr()
            vt, = struct.unpack("<I", f.read(4))
            if key == "tokenizer.ggml.tokens":
                assert vt == GGUF_T_ARRAY
                et, cnt = struct.unpack("<IQ", f.read(12))
                assert et == GGUF_T_STRING
                tokens = [rstr() for _ in range(cnt)]
            else:
                skip_val(vt)
            p1 = f.tell()
            if key.startswith("tokenizer."):
                f.seek(p0)
                raw_kvs.append(f.read(p1 - p0))
                assert f.tell() == p1

    assert tokens is not None and len(tokens) == vocab_size
    hf_vocab = tokenizer_json["model"]["vocab"]
    bad = [(t, i, tokens[i]) for t, i in hf_vocab.items() if tokens[i] != t]
    assert not bad, f"{len(bad)} HF vocab tokens mismatch --vocab-from (first: {bad[:3]})"
    for at in tokenizer_json.get("added_tokens", []):
        tid, content = at["id"], at["content"]
        if tid < len(tokens):
            assert tokens[tid] == content, f"added token {tid} mismatch: {tokens[tid]!r} vs {content!r}"
    return raw_kvs


def build_model_plan(tc: dict, weight_map: dict[str, str]) -> list[tuple[str, list[int], int]]:
    """Return ordered list of (gguf_tensor_name, gguf_dims, ggml_type) for shard 1 (matches src/hy4/weights.c)."""
    L = int(tc["num_hidden_layers"])
    D = int(tc["hidden_size"])
    V = int(tc["vocab_size"])
    hc = int(tc["hc_mult"])
    hc_flat = hc * D
    ql = int(tc["q_lora_rank"])
    kvl = int(tc["kv_lora_rank"])
    nope = int(tc["qk_nope_head_dim"])
    rope = int(tc["qk_rope_head_dim"])
    vd = int(tc["v_head_dim"])
    ix_h = int(tc["compressed_indexer_num_attention_heads"])
    ix_d = int(tc["compressed_indexer_head_dim"])
    ix_pool = int(tc["compressed_indexer_compress_ratio"])
    n_dense = int(tc["first_k_dense_replace"])
    ff = int(tc["intermediate_size"])
    E = int(tc["n_routed_experts"])
    ff_exp = int(tc["moe_intermediate_size"])
    lat = int(tc["routed_expert_hidden_size"])
    ff_sh = ff_exp * int(tc["n_shared_experts"])
    swa = [bool(x) for x in tc["swa_pattern"]]
    assert len(swa) == L
    eg_layers = {int(lid) - 1 for lid in tc["engram_layer_ids"]}
    eg_cols = (int(tc["engram_max_ngram_size"]) - 1) * int(tc["engram_n_head_per_ngram"])
    eg_dim = int(tc["engram_n_embed_per_ngram"]) // int(tc["engram_n_head_per_ngram"])
    assert eg_dim * int(tc["engram_n_head_per_ngram"]) == int(tc["engram_n_embed_per_ngram"])

    plan: list[tuple[str, list[int], int]] = [
        ("token_embd.weight", [D, V], GGML_BF16),
        ("output_norm.weight", [D], GGML_F32),
        ("output.weight", [D, V], GGML_BF16),
        ("output_hc_fn.weight", [hc_flat, hc], GGML_F32),
        ("output_hc_base.weight", [hc], GGML_F32),
        ("output_hc_scale.weight", [1], GGML_F32),
    ]

    for l in range(L):
        sw = swa[l]
        H = int(tc["swa_num_attention_heads"]) if sw else int(tc["num_attention_heads"])
        qb_t = GGML_FP8_128 if f"model.layers.{l}.self_attn.q_b_proj.weight_scale" in weight_map else GGML_BF16
        gt_t = GGML_FP8_128 if f"model.layers.{l}.self_attn.linear_gate.weight_scale" in weight_map else GGML_BF16
        op_t = GGML_FP8_128 if f"model.layers.{l}.self_attn.o_proj.weight_scale" in weight_map else GGML_BF16
        plan += [
            (f"blk.{l}.hc_attn_fn.weight", [hc_flat, 2 * hc], GGML_F32),
            (f"blk.{l}.hc_attn_base.weight", [2 * hc], GGML_F32),
            (f"blk.{l}.hc_attn_scale.weight", [2], GGML_F32),
            (f"blk.{l}.hc_ffn_fn.weight", [hc_flat, 2 * hc], GGML_F32),
            (f"blk.{l}.hc_ffn_base.weight", [2 * hc], GGML_F32),
            (f"blk.{l}.hc_ffn_scale.weight", [2], GGML_F32),
            (f"blk.{l}.attn_norm.weight", [D], GGML_F32),
            (f"blk.{l}.attn_q_a.weight", [D, ql], GGML_BF16),
            (f"blk.{l}.attn_q_a_norm.weight", [ql], GGML_F32),
            (f"blk.{l}.attn_q_b.weight", [ql, H * (nope + rope)], qb_t),
            (f"blk.{l}.attn_kv_a_mqa.weight", [D, kvl + rope], GGML_BF16),
            (f"blk.{l}.attn_kv_a_norm.weight", [kvl], GGML_F32),
            (f"blk.{l}.attn_k_b.weight", [nope, kvl, H], GGML_Q8_0),
            (f"blk.{l}.attn_v_b.weight", [kvl, vd, H], GGML_Q8_0),
            (f"blk.{l}.attn_gate.weight", [D, H * vd], gt_t),
            (f"blk.{l}.attn_output.weight", [H * vd, D], op_t),
            (f"blk.{l}.attn_sinks.weight", [H], GGML_F32),
            (f"blk.{l}.post_attention_norm.weight", [D], GGML_F32),
        ]
        if not sw:
            plan += [
                (f"blk.{l}.indexer.attn_q_b.weight", [ql, ix_h * ix_d], GGML_BF16),
                (f"blk.{l}.indexer.attn_k.weight", [D, ix_d], GGML_BF16),
                (f"blk.{l}.indexer.k_norm.weight", [ix_d], GGML_F32),
                (f"blk.{l}.indexer.proj.weight", [D, ix_h], GGML_BF16),
                (f"blk.{l}.indexer_compressor_value.weight", [ix_d, ix_d], GGML_Q8_0),
                (f"blk.{l}.indexer_compressor_gate.weight", [ix_d, ix_d], GGML_Q8_0),
                (f"blk.{l}.indexer_compressor_ape.weight", [ix_d, ix_pool], GGML_F32),
                (f"blk.{l}.indexer_compressor_norm.weight", [ix_d], GGML_F32),
            ]
        plan += [
            (f"blk.{l}.ffn_norm.weight", [D], GGML_F32),
            (f"blk.{l}.post_ffw_norm.weight", [D], GGML_F32),
        ]
        if l < n_dense:
            plan += [
                (f"blk.{l}.ffn_gate.weight", [D, ff], GGML_BF16),
                (f"blk.{l}.ffn_up.weight", [D, ff], GGML_BF16),
                (f"blk.{l}.ffn_down.weight", [ff, D], GGML_BF16),
            ]
        else:
            plan += [
                (f"blk.{l}.ffn_gate_inp.weight", [D, E], GGML_F32),
                (f"blk.{l}.exp_probs_b.bias", [E], GGML_F32),
                (f"blk.{l}.ffn_gate_exps.weight", [lat, ff_exp, E], GGML_Q4_128),
                (f"blk.{l}.ffn_up_exps.weight", [lat, ff_exp, E], GGML_Q4_128),
                (f"blk.{l}.ffn_down_exps.weight", [ff_exp, lat, E], GGML_Q4_128),
                (f"blk.{l}.ffn_routed_down.weight", [D, lat], GGML_BF16),
                (f"blk.{l}.ffn_routed_up.weight", [lat, D], GGML_BF16),
                (f"blk.{l}.ffn_gate_shexp.weight", [D, ff_sh], GGML_BF16),
                (f"blk.{l}.ffn_up_shexp.weight", [D, ff_sh], GGML_BF16),
                (f"blk.{l}.ffn_down_shexp.weight", [ff_sh, D], GGML_BF16),
            ]
        if l in eg_layers:
            plan += [
                (f"blk.{l}.engram_kv.weight", [eg_cols * eg_dim, (hc + 1) * D], GGML_BF16),
                (f"blk.{l}.engram_kv_b.weight", [D, hc + 1], GGML_F32),
                (f"blk.{l}.engram_gate.weight", [D, hc], GGML_F32),
                (f"blk.{l}.engram_lookup_norm.weight", [eg_dim, eg_cols], GGML_F32),
                (f"blk.{l}.engram_pre_gamma.weight", [D], GGML_F32),
                (f"blk.{l}.engram_hc_scale.weight", [D, hc], GGML_F32),
            ]
    return plan


def build_model_kvs(cfg: dict, eg_meta: dict, tok_kvs: list[bytes], total_tensors: int,
                    repo: str, rev: str) -> list[bytes]:
    tc = cfg["text_config"]
    L = int(tc["num_hidden_layers"])
    swa = [bool(x) for x in tc["swa_pattern"]]
    heads = [int(tc["swa_num_attention_heads"]) if s else int(tc["num_attention_heads"]) for s in swa]
    indexed = [not s for s in swa]
    kvl = int(tc["kv_lora_rank"])
    nope = int(tc["qk_nope_head_dim"])
    rope = int(tc["qk_rope_head_dim"])
    vd = int(tc["v_head_dim"])
    assert tc.get("moe_router_use_sigmoid", True), "expected sigmoid MoE router"
    eg_dim = int(tc["engram_n_embed_per_ngram"]) // int(tc["engram_n_head_per_ngram"])
    rope_p = tc["rope_parameters"]
    freq_sparse = float(rope_p["deepseek_sparse_attention"]["rope_theta"])
    freq_swa = float(rope_p["sliding_attention"]["rope_theta"])

    kvs = [
        pack_kv_scalar("general.architecture", GGUF_T_STRING, "hy_v4_flash"),
        pack_kv_scalar("general.type", GGUF_T_STRING, "model"),
        pack_kv_scalar("general.name", GGUF_T_STRING,
                       "Hy4.1-flash-INT4 (lossless: original BF16 + FP8_128 + Q4_128 + Q8_0 MLA)"),
        pack_kv_scalar("general.quantized_by", GGUF_T_STRING, "osmos hy4_int4_gguf.py: lossless"),
        pack_kv_scalar("general.sampling.top_k", GGUF_T_INT32, -1),
        pack_kv_scalar("general.sampling.top_p", GGUF_T_FLOAT32, 1.0),
        pack_kv_scalar("general.sampling.temp", GGUF_T_FLOAT32, 0.9),
        pack_kv_scalar("hy_v4_flash.block_count", GGUF_T_UINT32, L),
        pack_kv_scalar("hy_v4_flash.nextn_predict_layers", GGUF_T_UINT32, 0),
        pack_kv_scalar("hy_v4_flash.context_length", GGUF_T_UINT32, int(tc["max_position_embeddings"])),
        pack_kv_scalar("hy_v4_flash.embedding_length", GGUF_T_UINT32, int(tc["hidden_size"])),
        pack_kv_scalar("hy_v4_flash.feed_forward_length", GGUF_T_UINT32, int(tc["intermediate_size"])),
        pack_kv_scalar("hy_v4_flash.vocab_size", GGUF_T_UINT32, int(tc["vocab_size"])),
        pack_kv_array("hy_v4_flash.attention.head_count", GGUF_T_INT32, heads),
        pack_kv_scalar("hy_v4_flash.attention.head_count_kv", GGUF_T_UINT32, 1),
        pack_kv_scalar("hy_v4_flash.attention.key_length", GGUF_T_UINT32, kvl + rope),
        pack_kv_scalar("hy_v4_flash.attention.value_length", GGUF_T_UINT32, kvl),
        pack_kv_scalar("hy_v4_flash.attention.q_lora_rank", GGUF_T_UINT32, int(tc["q_lora_rank"])),
        pack_kv_scalar("hy_v4_flash.attention.kv_lora_rank", GGUF_T_UINT32, kvl),
        pack_kv_scalar("hy_v4_flash.attention.key_length_mla", GGUF_T_UINT32, nope + rope),
        pack_kv_scalar("hy_v4_flash.attention.value_length_mla", GGUF_T_UINT32, vd),
        pack_kv_scalar("hy_v4_flash.attention.layer_norm_rms_epsilon", GGUF_T_FLOAT32, float(tc["rms_norm_eps"])),
        pack_kv_scalar("hy_v4_flash.attention.sliding_window", GGUF_T_UINT32, int(tc["sliding_window"])),
        pack_kv_array("hy_v4_flash.attention.sliding_window_pattern", GGUF_T_BOOL, swa),
        pack_kv_scalar("hy_v4_flash.attention.indexer.head_count", GGUF_T_UINT32,
                       int(tc["compressed_indexer_num_attention_heads"])),
        pack_kv_scalar("hy_v4_flash.attention.indexer.key_length", GGUF_T_UINT32,
                       int(tc["compressed_indexer_head_dim"])),
        pack_kv_scalar("hy_v4_flash.attention.indexer.top_k", GGUF_T_UINT32,
                       int(tc["compressed_indexer_candidate_topk"])),
        pack_kv_scalar("hy_v4_flash.attention.indexer.kpool", GGUF_T_UINT32,
                       int(tc["compressed_indexer_compress_ratio"])),
        pack_kv_scalar("hy_v4_flash.attention.indexer.kpool_select_tail", GGUF_T_BOOL, True),
        pack_kv_array("hy_v4_flash.attention.indexer.types", GGUF_T_BOOL, indexed),
        pack_kv_scalar("hy_v4_flash.rope.dimension_count", GGUF_T_UINT32, rope),
        pack_kv_scalar("hy_v4_flash.rope.freq_base", GGUF_T_FLOAT32, freq_sparse),
        pack_kv_scalar("hy_v4_flash.rope.freq_base_swa", GGUF_T_FLOAT32, freq_swa),
        pack_kv_scalar("hy_v4_flash.hyper_connection.count", GGUF_T_UINT32, int(tc["hc_mult"])),
        pack_kv_scalar("hy_v4_flash.hyper_connection.epsilon", GGUF_T_FLOAT32, float(tc["hc_eps"])),
        pack_kv_scalar("hy_v4_flash.hyper_connection.magnitude", GGUF_T_FLOAT32, float(tc["hc_magnitude"])),
        pack_kv_scalar("hy_v4_flash.leading_dense_block_count", GGUF_T_UINT32, int(tc["first_k_dense_replace"])),
        pack_kv_scalar("hy_v4_flash.expert_count", GGUF_T_UINT32, int(tc["n_routed_experts"])),
        pack_kv_scalar("hy_v4_flash.expert_used_count", GGUF_T_UINT32, int(tc["num_experts_per_tok"])),
        pack_kv_scalar("hy_v4_flash.expert_feed_forward_length", GGUF_T_UINT32, int(tc["moe_intermediate_size"])),
        pack_kv_scalar("hy_v4_flash.expert_latent_length", GGUF_T_UINT32, int(tc["routed_expert_hidden_size"])),
        pack_kv_scalar("hy_v4_flash.expert_shared_count", GGUF_T_UINT32, int(tc["n_shared_experts"])),
        pack_kv_scalar("hy_v4_flash.expert_gating_func", GGUF_T_UINT32, 2),
        pack_kv_scalar("hy_v4_flash.expert_weights_norm", GGUF_T_BOOL, bool(tc["norm_topk_prob"])),
        pack_kv_scalar("hy_v4_flash.expert_weights_scale", GGUF_T_FLOAT32, float(tc["routed_scaling_factor"])),
        pack_kv_array("hy_v4_flash.swiglu_clamp_exp", GGUF_T_FLOAT32, [float(tc["swiglu_limit"])] * L),
        pack_kv_array("hy_v4_flash.ple.layers", GGUF_T_INT32, eg_meta["ple_layers"]),
        pack_kv_scalar("hy_v4_flash.ple.ngram_size", GGUF_T_UINT32, int(tc["engram_max_ngram_size"])),
        pack_kv_scalar("hy_v4_flash.ple.heads_per_ngram", GGUF_T_UINT32, int(tc["engram_n_head_per_ngram"])),
        pack_kv_scalar("hy_v4_flash.embedding_length_per_layer_input", GGUF_T_UINT32, eg_dim),
        pack_kv_array("hy_v4_flash.ple.layer_multipliers", GGUF_T_UINT64, eg_meta["layer_multipliers"]),
        pack_kv_array("hy_v4_flash.ple.head_offsets", GGUF_T_UINT64, eg_meta["head_offsets"]),
        pack_kv_array("hy_v4_flash.ple.head_vocab_sizes", GGUF_T_UINT64, eg_meta["head_vocab_sizes"]),
        pack_kv_scalar("hy_v4_flash.engram.pad_token_id", GGUF_T_UINT32, int(tc["engram_pad_id"])),
        pack_kv_array("hy_v4_flash.engram.token_map", GGUF_T_INT32, eg_meta["token_map"]),
        pack_kv_scalar("hy_v4_flash.source_repo", GGUF_T_STRING, repo),
        pack_kv_scalar("hy_v4_flash.source_revision", GGUF_T_STRING, rev),
        pack_kv_scalar("split.no", GGUF_T_UINT16, 0),
        pack_kv_scalar("split.count", GGUF_T_UINT16, 2),
        pack_kv_scalar("split.tensors.count", GGUF_T_INT32, total_tensors),
    ]
    kvs.extend(tok_kvs)
    return kvs


def build_gguf_header(kvs: list[bytes], plan: list[tuple[str, list[int], int]]) -> tuple[bytes, dict[str, tuple[int, int, list[int], int]], int]:
    """(header bytes padded to data start, {name: (abs_off, nbytes, dims, ttype)}, total file size)."""
    hdr = bytearray()
    hdr += struct.pack("<IIQQ", GGUF_MAGIC, GGUF_VERSION, len(plan), len(kvs))
    for kv in kvs:
        hdr += kv
    rel_off = 0
    rel_offsets: list[tuple[str, int, int, list[int], int]] = []
    for name, dims, ttype in plan:
        nb = tensor_nbytes(dims, ttype)
        hdr += pack_str(name)
        hdr += struct.pack("<I", len(dims))
        for d in dims:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", ttype, rel_off)
        rel_offsets.append((name, rel_off, nb, dims, ttype))
        rel_off = align_up(rel_off + nb)

    data0 = align_up(len(hdr))
    hdr += bytes(data0 - len(hdr))
    layout = {name: (data0 + ro, nb, dims, ttype) for name, ro, nb, dims, ttype in rel_offsets}
    return bytes(hdr), layout, data0 + rel_off


class Layout:
    """Header bytes and {name: (abs_off, nbytes, dims, ttype)} for one GGUF output shard."""

    def __init__(self, kvs: list[bytes], plan: list[tuple[str, list[int], int]]):
        self.plan = plan
        self.header, self.tensors, self.total = build_gguf_header(kvs, plan)


def init_gguf_file(path: str, lay: Layout) -> bool:
    """Create pre-sized .part (True) or reopen existing matching .part (False)."""
    if not os.path.exists(path):
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
        try:
            pwrite_all(fd, lay.header, 0)
            os.ftruncate(fd, lay.total)
        finally:
            os.close(fd)
        return True
    st = os.stat(path)
    assert st.st_size == lay.total, f"existing {path} size {st.st_size} != expected {lay.total}"
    with open(path, "rb") as f:
        assert f.read(len(lay.header)) == lay.header, f"existing {path}: header differs from this run's (delete it)"
    return False


def fetch_url_size(url: str, retries: int = 6) -> int:
    """Resolve exact byte length of a remote file via a 1-byte Range request (follows HF CDN redirects)."""
    last_err = None
    hdrs = hf_auth_headers()
    hdrs["Range"] = "bytes=0-0"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=60) as r:
                cr = r.headers.get("Content-Range", "")
                r.read()
            if "/" in cr:
                return int(cr.rsplit("/", 1)[1])
            cl = r.headers.get("Content-Length")
            if cl is not None:
                return int(cl)
            raise IOError(f"missing Content-Range/Content-Length for {url}")
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** attempt, 15))
    raise RuntimeError(f"failed probing size of {url}: {last_err}")


def download_url_parallel(url: str, dst: str, workers: int = 4, chunk_bytes: int = 32 << 20) -> int:
    """Download url to dst using bounded parallel HTTP Range chunks (atomic .part -> dst rename)."""
    total = fetch_url_size(url)
    part = dst + ".part"
    fd = os.open(part, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o644)
    try:
        os.ftruncate(fd, total)
        spans = [(off, min(chunk_bytes, total - off)) for off in range(0, total, chunk_bytes)]
        max_w = max(1, min(workers, len(spans)))

        def get_one(off: int, ln: int) -> tuple[int, bytes]:
            return off, fetch_url_range(url, off, ln)

        with ThreadPoolExecutor(max_workers=max_w) as ex:
            inflight: list[Future] = []
            idx = 0
            while idx < len(spans) and len(inflight) < max_w:
                inflight.append(ex.submit(get_one, *spans[idx]))
                idx += 1
            while inflight:
                fut = inflight.pop(0)
                off, data = fut.result()
                if idx < len(spans):
                    inflight.append(ex.submit(get_one, *spans[idx]))
                    idx += 1
                pwrite_all(fd, data, off)
                del data
    except BaseException:
        os.close(fd)
        if os.path.exists(part):
            os.remove(part)
        raise
    os.close(fd)
    assert os.path.getsize(part) == total, f"downloaded {part} size mismatch"
    os.rename(part, dst)
    return total


def ensure_shard(shard: str, src_dir: str | None, tmp_dir: str, repo: str, rev: str,
                 dl_workers: int = 4) -> tuple[str, bool]:
    """Return (local_shard_path, is_temp_download)."""
    if src_dir:
        p = os.path.join(src_dir, shard)
        if os.path.exists(p):
            return p, False
    p = os.path.join(tmp_dir, shard)
    if not os.path.exists(p):
        os.makedirs(tmp_dir, exist_ok=True)
        url = f"https://huggingface.co/{repo}/resolve/{rev}/{shard}"
        t0 = time.time()
        print(f"[dl] {shard} ...", file=sys.stderr, flush=True)
        total = download_url_parallel(url, p, workers=dl_workers)
        dt = time.time() - t0
        sz_mb = total / 1e6
        print(f"[dl] {shard}: {sz_mb:.1f} MB in {dt:.1f}s ({sz_mb / max(dt, 0.01):.0f} MB/s)",
              file=sys.stderr, flush=True)
    return p, True


def cleanup_temp_shard(tmp_dir: str, shard: str) -> None:
    for fn in (shard, shard + ".part"):
        p = os.path.join(tmp_dir, fn)
        if os.path.exists(p):
            os.remove(p)


def claim_out_dir(args: argparse.Namespace) -> None:
    """The output folder this repo's and revision's alone, or SystemExit: its caches, downloads, and parts hold no
    name of their source (the Engram file's header neither), so a second one would be mixed into them."""
    if not args.src and not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise SystemExit(f"--revision {args.revision}: a full commit hash is needed (a branch can move under a resume)")
    meta_dir = os.path.join(args.out_dir, ".meta")
    stamp = os.path.join(meta_dir, SOURCE_STAMP)
    want = {"repo": args.repo, "revision": args.revision}
    model, engram = (os.path.join(args.out_dir, f) for f in (MODEL_FILENAME, ENGRAM_FILENAME))
    has = None
    if os.path.exists(stamp):
        with open(stamp) as f:
            has = json.load(f)
    else:  # (a folder from before the stamp: the model's header names its source)
        named = next((p for p in (model, model + ".part") if os.path.exists(p)), None)
        if named:
            kvs, _ = open_gguf_index(named)
            has = {k: kvs.get(f"hy_v4_flash.source_{k}") for k in want}
        else:
            dirs = [meta_dir, *(os.path.join(args.out_dir, d) for d in (".tmp_shards", ".check_shards"))]
            left = [p for p in (engram, engram + ".part") if os.path.exists(p)]
            left += [d for d in dirs if os.path.isdir(d) and os.listdir(d)]
            if left:
                raise SystemExit(f"{left[0]} does not say which repo and revision it is of: "
                                 "use another --out-dir, or delete it")
    if has is not None and has != want:
        raise SystemExit(f"{args.out_dir} holds {has.get('repo')}@{has.get('revision')}, not "
                         f"{args.repo}@{args.revision}: use another --out-dir")
    if not os.path.exists(stamp):
        os.makedirs(meta_dir, exist_ok=True)
        with open(stamp + ".part", "w") as f:
            json.dump(want, f)
        os.rename(stamp + ".part", stamp)


class Source:
    """Checkpoint config, weight map, tokenizer files, and cached Engram metadata (local --src or HF .meta cache)."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.base_url = f"https://huggingface.co/{args.repo}/resolve/{args.revision}"
        claim_out_dir(args)
        self.meta_dir = os.path.join(args.out_dir, ".meta")
        # (what is derived from a local checkpoint is that directory's: another --src reads its own)
        self.derived = "" if not args.src else \
            f"src-{hashlib.sha256(os.path.realpath(args.src).encode()).hexdigest()[:16]}-"
        self.cfg = self.load_json("config.json")
        self.idx = self.load_json("model.safetensors.index.json")["weight_map"]
        self.tok_json = self.load_json("tokenizer.json")
        self.tok_cfg = self.load_json("tokenizer_config.json")
        self.chat_template = self.load_text("chat_template.jinja")
        self.tc = self.cfg["text_config"]
        self.hdr_cache: dict[str, tuple[int, dict]] = {}
        self.eg_meta = self.load_engram_meta()
        self.norm_queries = self.load_norm_queries()

    def local(self, rel: str) -> str | None:
        p = os.path.join(self.args.src, rel) if self.args.src else None
        return p if p and os.path.exists(p) else None

    def load_text(self, fname: str) -> str:
        lp = self.local(fname)
        if lp:
            with open(lp, encoding="utf-8") as f:
                return f.read()
        cached = os.path.join(self.meta_dir, os.path.basename(fname))
        if not os.path.exists(cached):
            data = fetch_url_bytes(f"{self.base_url}/{fname}")
            with open(cached + ".part", "wb") as f:
                f.write(data)
            os.rename(cached + ".part", cached)
        with open(cached, encoding="utf-8") as f:
            return f.read()

    def load_json(self, fname: str) -> dict:
        return json.loads(self.load_text(fname))

    def shard_header(self, shard: str) -> tuple[int, dict]:
        if shard not in self.hdr_cache:
            lp = self.local(shard)
            if lp:
                with SafeTensorsFile(lp) as sf:
                    self.hdr_cache[shard] = (sf.data0, sf.header)
            else:
                url = f"{self.base_url}/{shard}"
                hlen = struct.unpack("<Q", fetch_url_range(url, 0, 8))[0]
                self.hdr_cache[shard] = (8 + hlen, json.loads(fetch_url_range(url, 8, hlen)))
        return self.hdr_cache[shard]

    def read_range(self, key: str, start: int, length: int) -> bytes:
        shard = self.idx[key]
        d0, hdr = self.shard_header(shard)
        s, e = hdr[key]["data_offsets"]
        assert 0 <= start and start + length <= e - s, (key, start, length, e - s)
        lp = self.local(shard)
        if lp:
            fd = os.open(lp, os.O_RDONLY)
            try:
                return pread_all(fd, length, d0 + s + start)
            finally:
                os.close(fd)
        return fetch_url_range(f"{self.base_url}/{shard}", d0 + s + start, length)

    def read_tensor(self, key: str) -> tuple[str, list[int], bytes]:
        _, hdr = self.shard_header(self.idx[key])
        t = hdr[key]
        s, e = t["data_offsets"]
        return t["dtype"], list(t["shape"]), self.read_range(key, 0, e - s)

    def load_engram_meta(self) -> dict:
        cache = os.path.join(self.meta_dir, self.derived + "engram_meta.json")
        if os.path.exists(cache):
            with open(cache) as f:
                return json.load(f)
        tc = self.tc
        layer_ids = sorted(int(x) for x in tc["engram_layer_ids"])
        ple_layers = [lid - 1 for lid in layer_ids]
        n_gram = int(tc["engram_max_ngram_size"])
        seed = int(tc.get("engram_seed", 0))
        vocab = int(tc["vocab_size"])
        eg_dim = int(tc["engram_n_embed_per_ngram"]) // int(tc["engram_n_head_per_ngram"])

        # Read lookup_table from first Engram layer (verified identical across all Engram layers during conversion)
        lt_key = f"model.layers.{ple_layers[0]}.engram_layer.lookup_table"
        dt, shp, raw = self.read_tensor(lt_key)
        assert dt == "I32" and len(shp) == 1, (lt_key, dt, shp)
        table = np.frombuffer(raw, dtype="<i4")
        assert len(table) <= vocab, (len(table), vocab)
        compressed = int(table.max()) + 1
        token_map = table.tolist() + list(range(len(table), vocab))
        assert len(token_map) == vocab

        head_vocab_sizes: list[int] = []
        head_offsets: list[int] = []
        layer_multipliers: list[int] = []
        layer_row_offsets: dict[str, int] = {}
        layer_row_counts: dict[str, int] = {}
        cur_off = 0
        for lid, l in zip(layer_ids, ple_layers):
            sizes = [int(s) for order in tc["engram_layer_head_vocab_sizes"][str(lid)] for s in order]
            emb_key = f"model.layers.{l}.engram_layer.multi_head_embedding.embedding.weight"
            _, hdr = self.shard_header(self.idx[emb_key])
            t = hdr[emb_key]
            assert t["dtype"] == "BF16" and t["shape"] == [sum(sizes), eg_dim], (emb_key, t)
            layer_row_offsets[str(l)] = cur_off
            layer_row_counts[str(l)] = sum(sizes)
            for s in sizes:
                head_offsets.append(cur_off)
                head_vocab_sizes.append(s)
                cur_off += s
            layer_multipliers.extend(draw_hash_multipliers(seed, lid, n_gram, compressed))

        meta = {
            "ple_layers": ple_layers,
            "compressed": compressed,
            "lookup_table_len": int(len(table)),
            "token_map": token_map,
            "layer_multipliers": layer_multipliers,
            "head_offsets": head_offsets,
            "head_vocab_sizes": head_vocab_sizes,
            "layer_row_offsets": layer_row_offsets,
            "layer_row_counts": layer_row_counts,
            "total_rows": cur_off,
            "engram_dim": eg_dim,
        }
        with open(cache + ".part", "w") as f:
            json.dump(meta, f)
        os.rename(cache + ".part", cache)
        return meta

    def load_norm_queries(self) -> dict[str, np.ndarray]:
        """Preload tiny engram_layer.norm_query.{0..hc-1}.weight vectors (96 KB total) so cross-shard norm_key *
        norm_query works cleanly even under --delete-source."""
        cache = os.path.join(self.meta_dir, self.derived + "engram_norm_query.npz")
        hc = int(self.tc["hc_mult"])
        D = int(self.tc["hidden_size"])
        want = [f"model.layers.{l}.engram_layer.norm_query.{c}.weight"
                for l in self.eg_meta["ple_layers"] for c in range(hc)]
        if os.path.exists(cache):
            with np.load(cache) as z:
                if set(z.files) == set(want):
                    return {k: z[k].copy() for k in want}
        out: dict[str, np.ndarray] = {}
        for k in want:
            dt, shp, raw = self.read_tensor(k)
            assert shp == [D], (k, shp)
            if dt == "BF16":
                arr = bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2"))
            elif dt == "F32":
                arr = np.frombuffer(raw, dtype="<f4").copy()
            else:
                raise ValueError(f"unexpected dtype {dt} for {k}")
            check_f32_finite(arr, k)
            out[k] = arr
        np.savez(cache + ".tmp.npz", **out)
        os.rename(cache + ".tmp.npz", cache)
        return out

    def categorized_shards(self) -> tuple[dict[str, list[str]], list[tuple[int, str, str]]]:
        """Return (model_shards: {shard: sorted keys}, engram_entries: [(layer_idx, key, shard)])."""
        by_shard: dict[str, list[str]] = defaultdict(list)
        engram_entries: list[tuple[int, str, str]] = []
        for k, sh in self.idx.items():
            if k.startswith("vit.") or k.startswith("model.dfly_layers."):
                continue
            if k.endswith(".engram_layer.multi_head_embedding.embedding.weight"):
                ml = RE_LAYER.match(k)
                assert ml, k
                engram_entries.append((int(ml.group(1)), k, sh))
            else:
                by_shard[sh].append(k)
        engram_entries.sort(key=lambda x: x[0])
        model_shards = {sh: sorted(by_shard[sh]) for sh in sorted(by_shard)}
        return model_shards, engram_entries


def model_layout(args: argparse.Namespace, src: Source) -> Layout:
    plan = build_model_plan(src.tc, src.idx)
    if args.vocab_from:
        tok_kvs = read_vocab_kvs(args.vocab_from, src.tok_json, int(src.tc["vocab_size"]))
    else:
        tok_kvs = build_tokenizer_kvs(src.tok_json, src.tok_cfg, src.chat_template, src.tc)
    kvs = build_model_kvs(src.cfg, src.eg_meta, tok_kvs, len(plan) + 1, args.repo, args.revision)
    return Layout(kvs, plan)


def engram_layout(args: argparse.Namespace, src: Source) -> Layout:
    plan_len = len(build_model_plan(src.tc, src.idx))
    rows = int(src.eg_meta["total_rows"])
    eg_dim = int(src.eg_meta["engram_dim"])
    kvs = [
        pack_kv_scalar("split.no", GGUF_T_UINT16, 1),
        pack_kv_scalar("split.count", GGUF_T_UINT16, 2),
        pack_kv_scalar("split.tensors.count", GGUF_T_INT32, plan_len + 1),
    ]
    return Layout(kvs, [(ENGRAM_TENSOR, [eg_dim, rows], GGML_BF16)])


class ShardContext:
    """Checkpoint dimensions and cached lookup/norm_query tables for convert_keys."""

    def __init__(self, src: Source):
        tc = src.tc
        self.D = int(tc["hidden_size"])
        self.hc = int(tc["hc_mult"])
        self.kvl = int(tc["kv_lora_rank"])
        self.nope = int(tc["qk_nope_head_dim"])
        self.vd = int(tc["v_head_dim"])
        self.swa = [bool(x) for x in tc["swa_pattern"]]
        self.n_heads = [int(tc["swa_num_attention_heads"]) if s else int(tc["num_attention_heads"]) for s in self.swa]
        self.n_dense = int(tc["first_k_dense_replace"])
        self.E = int(tc["n_routed_experts"])
        self.ff_exp = int(tc["moe_intermediate_size"])
        self.lat = int(tc["routed_expert_hidden_size"])
        self.eg_dim = int(src.eg_meta["engram_dim"])
        self.eg_cols = (int(tc["engram_max_ngram_size"]) - 1) * int(tc["engram_n_head_per_ngram"])
        self.lookup_ref = np.array(src.eg_meta["token_map"][:src.eg_meta["lookup_table_len"]], dtype="<i4")
        self.norm_queries = src.norm_queries
        self.idx = src.idx


def read_as_f32(sf: SafeTensorsFile, key: str) -> np.ndarray:
    dt, _, arr = sf.read_array(key)
    if dt == "BF16":
        out = bf16_u16_to_f32(arr)
    elif dt == "F32":
        out = arr.astype(np.float32, copy=False)
    else:
        raise ValueError(f"expected BF16/F32 for {key}, got {dt}")
    check_f32_finite(out, key)
    return np.ascontiguousarray(out, dtype="<f4")


def convert_keys(sf: SafeTensorsFile, keys: list[str], cx: ShardContext, emit_model, stats: dict) -> None:
    """The one HF -> GGUF transform for shard 1 tensors. Writes via emit_model(gguf_name, data, sub_off)."""
    D, hc = cx.D, cx.hc
    for k in keys:
        # Skip scale tensors directly (handled alongside their paired weight/packed tensor)
        if k.endswith(".weight_scale") or k.endswith("_proj_scale"):
            continue
        # Skip norm_query (already multiplied into engram_gate when norm_key is processed)
        if ".engram_layer.norm_query." in k:
            continue

        # Top-level tensors
        if k == "model.embed_tokens.weight":
            dt, _, arr = sf.read_array(k)
            assert dt == "BF16"
            stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
            emit_model("token_embd.weight", arr.tobytes())
            continue
        if k == "lm_head.weight":
            dt, _, arr = sf.read_array(k)
            assert dt == "BF16"
            stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
            emit_model("output.weight", arr.tobytes())
            continue
        if k == "model.norm.weight":
            emit_model("output_norm.weight", read_as_f32(sf, k).tobytes())
            continue
        if k == "model.hc_head.hc_head_fn":
            emit_model("output_hc_fn.weight", read_as_f32(sf, k).tobytes())
            continue
        if k == "model.hc_head.hc_head_base":
            emit_model("output_hc_base.weight", read_as_f32(sf, k).tobytes())
            continue
        if k == "model.hc_head.hc_head_scale":
            emit_model("output_hc_scale.weight", read_as_f32(sf, k).tobytes())
            continue

        ml = RE_LAYER.match(k)
        if not ml:
            raise KeyError(f"unmapped HF tensor key: {k}")
        l = int(ml.group(1))
        sub = ml.group(2)

        # Verify lookup_table matches cached engram_meta
        if sub == "engram_layer.lookup_table":
            dt, _, arr = sf.read_array(k)
            assert dt == "I32" and np.array_equal(arr, cx.lookup_ref), f"{k} differs from cached lookup_table"
            continue

        # Engram multi-part tensors
        m = RE_EG_KEY_W.match(sub)
        if m:
            c = int(m.group(1))
            dt, shp, arr = sf.read_array(k)
            assert dt == "BF16" and shp == [D, cx.eg_cols * cx.eg_dim], (k, dt, shp)
            stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
            emit_model(f"blk.{l}.engram_kv.weight", arr.tobytes(), sub_off=c * arr.nbytes)
            continue
        if sub == "engram_layer.value_proj.weight":
            dt, shp, arr = sf.read_array(k)
            assert dt == "BF16" and shp == [D, cx.eg_cols * cx.eg_dim], (k, dt, shp)
            stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
            emit_model(f"blk.{l}.engram_kv.weight", arr.tobytes(), sub_off=hc * arr.nbytes)
            continue
        m = RE_EG_KEY_B.match(sub)
        if m:
            c = int(m.group(1))
            f32 = read_as_f32(sf, k)
            assert f32.shape == (D,), (k, f32.shape)
            emit_model(f"blk.{l}.engram_kv_b.weight", f32.tobytes(), sub_off=c * D * 4)
            continue
        if sub == "engram_layer.value_proj.bias":
            f32 = read_as_f32(sf, k)
            assert f32.shape == (D,), (k, f32.shape)
            emit_model(f"blk.{l}.engram_kv_b.weight", f32.tobytes(), sub_off=hc * D * 4)
            continue
        m = RE_EG_LNORM.match(sub)
        if m:
            col = int(m.group(1))
            f32 = read_as_f32(sf, k)
            assert f32.shape == (cx.eg_dim,), (k, f32.shape)
            emit_model(f"blk.{l}.engram_lookup_norm.weight", f32.tobytes(), sub_off=col * cx.eg_dim * 4)
            continue
        m = RE_EG_NKEY.match(sub)
        if m:
            c = int(m.group(1))
            nk = read_as_f32(sf, k)
            nq = cx.norm_queries[f"model.layers.{l}.engram_layer.norm_query.{c}.weight"]
            gate = np.ascontiguousarray(nk * nq, dtype="<f4")
            check_f32_finite(gate, k)
            emit_model(f"blk.{l}.engram_gate.weight", gate.tobytes(), sub_off=c * D * 4)
            continue
        m = RE_EG_HCSCALE.match(sub)
        if m:
            c = int(m.group(1))
            f32 = read_as_f32(sf, k)
            assert f32.shape == (D,), (k, f32.shape)
            emit_model(f"blk.{l}.engram_hc_scale.weight", f32.tobytes(), sub_off=c * D * 4)
            continue
        if sub == "engram_layer.unified_pre_gamma":
            f32 = read_as_f32(sf, k)
            assert f32.shape == (D,), (k, f32.shape)
            emit_model(f"blk.{l}.engram_pre_gamma.weight", f32.tobytes())
            continue

        # Routed experts (Q4_128, chunked across experts to cap peak RAM)
        if sub == "mlp.experts.down_proj_packed":
            sk = f"model.layers.{l}.mlp.experts.down_proj_scale"
            dt, shp, p_i32 = sf.read_array(k)
            dts, shps, s_arr = sf.read_array(sk)
            assert dt == "I32" and shp == [cx.E, cx.lat, cx.ff_exp // 8], (k, dt, shp)
            assert shps == [cx.E, cx.lat, cx.ff_exp // 128], (sk, dts, shps)
            s_f32 = bf16_u16_to_f32(s_arr) if dts == "BF16" else s_arr.astype(np.float32)
            exp_bytes = cx.lat * (cx.ff_exp // 128) * 68
            for e0 in range(0, cx.E, Q4_EXPERT_CHUNK):
                e1 = min(e0 + Q4_EXPERT_CHUNK, cx.E)
                chunk, mx = pack_q4_128_chunk(p_i32[e0:e1], s_f32[e0:e1])
                stats["max_q4"] = max(stats["max_q4"], mx)
                emit_model(f"blk.{l}.ffn_down_exps.weight", chunk, sub_off=e0 * exp_bytes)
            continue
        if sub == "mlp.experts.gate_up_proj_packed":
            sk = f"model.layers.{l}.mlp.experts.gate_up_proj_scale"
            dt, shp, p_i32 = sf.read_array(k)
            dts, shps, s_arr = sf.read_array(sk)
            assert dt == "I32" and shp == [cx.E, 2 * cx.ff_exp, cx.lat // 8], (k, dt, shp)
            assert shps == [cx.E, 2 * cx.ff_exp, cx.lat // 128], (sk, dts, shps)
            s_f32 = bf16_u16_to_f32(s_arr) if dts == "BF16" else s_arr.astype(np.float32)
            exp_bytes = cx.ff_exp * (cx.lat // 128) * 68
            for e0 in range(0, cx.E, Q4_EXPERT_CHUNK):
                e1 = min(e0 + Q4_EXPERT_CHUNK, cx.E)
                g_chunk, mx_g = pack_q4_128_chunk(p_i32[e0:e1, :cx.ff_exp, :], s_f32[e0:e1, :cx.ff_exp, :])
                u_chunk, mx_u = pack_q4_128_chunk(p_i32[e0:e1, cx.ff_exp:, :], s_f32[e0:e1, cx.ff_exp:, :])
                stats["max_q4"] = max(stats["max_q4"], mx_g, mx_u)
                emit_model(f"blk.{l}.ffn_gate_exps.weight", g_chunk, sub_off=e0 * exp_bytes)
                emit_model(f"blk.{l}.ffn_up_exps.weight", u_chunk, sub_off=e0 * exp_bytes)
            continue

        # Attention projections that may be FP8_128 (L1..41) or BF16 (L0)
        attn_fp8_map = {
            "self_attn.q_b_proj.weight": f"blk.{l}.attn_q_b.weight",
            "self_attn.linear_gate.weight": f"blk.{l}.attn_gate.weight",
            "self_attn.o_proj.weight": f"blk.{l}.attn_output.weight",
        }
        if sub in attn_fp8_map:
            gname = attn_fp8_map[sub]
            sk = k + "_scale"
            if sk in cx.idx:
                dt, _, w_u8 = sf.read_array(k)
                dts, _, s_arr = sf.read_array(sk)
                assert dt == "F8_E4M3", (k, dt)
                s_f32 = bf16_u16_to_f32(s_arr) if dts == "BF16" else s_arr.astype(np.float32)
                packed, mx = pack_fp8_128_2d(w_u8, s_f32)
                stats["max_fp8"] = max(stats["max_fp8"], mx)
                emit_model(gname, packed)
            else:
                dt, _, arr = sf.read_array(k)
                assert dt == "BF16", (k, dt)
                stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
                emit_model(gname, arr.tobytes())
            continue

        # Absorbed MLA kv_b_proj -> Q8_0 attn_k_b [H, kvl, nope] & attn_v_b [H, vd, kvl]
        if sub == "self_attn.kv_b_proj.weight":
            H = cx.n_heads[l]
            f32 = read_as_f32(sf, k)
            assert f32.shape == (H * (cx.nope + cx.vd), cx.kvl), (k, f32.shape)
            kv = f32.reshape(H, cx.nope + cx.vd, cx.kvl)
            k_b = np.ascontiguousarray(kv[:, :cx.nope, :].transpose(0, 2, 1))  # [H, kvl, nope]
            v_b = np.ascontiguousarray(kv[:, cx.nope:, :])  # [H, vd, kvl]
            emit_model(f"blk.{l}.attn_k_b.weight", quantize_q8_0_f32(k_b))
            emit_model(f"blk.{l}.attn_v_b.weight", quantize_q8_0_f32(v_b))
            continue

        # Sparse indexer compressor Q8_0 matrices
        if sub == "self_attn.compressed_indexer.key_value_projection.weight":
            emit_model(f"blk.{l}.indexer_compressor_value.weight", quantize_q8_0_f32(read_as_f32(sf, k)))
            continue
        if sub == "self_attn.compressed_indexer.key_gate_projection.weight":
            emit_model(f"blk.{l}.indexer_compressor_gate.weight", quantize_q8_0_f32(read_as_f32(sf, k)))
            continue

        # Direct F32 tensors (norms, iHC, sinks, router, router_bias, indexer APE/norms)
        direct_f32 = {
            "hc_attn_layer.hc_pre.hc_fn": f"blk.{l}.hc_attn_fn.weight",
            "hc_attn_layer.hc_pre.hc_base": f"blk.{l}.hc_attn_base.weight",
            "hc_attn_layer.hc_pre.hc_scale": f"blk.{l}.hc_attn_scale.weight",
            "hc_mlp_layer.hc_pre.hc_fn": f"blk.{l}.hc_ffn_fn.weight",
            "hc_mlp_layer.hc_pre.hc_base": f"blk.{l}.hc_ffn_base.weight",
            "hc_mlp_layer.hc_pre.hc_scale": f"blk.{l}.hc_ffn_scale.weight",
            "input_layernorm.weight": f"blk.{l}.attn_norm.weight",
            "self_attn.q_a_layernorm.weight": f"blk.{l}.attn_q_a_norm.weight",
            "self_attn.kv_a_layernorm.weight": f"blk.{l}.attn_kv_a_norm.weight",
            "self_attn.learnable_sink_param": f"blk.{l}.attn_sinks.weight",
            "self_attn.post_proj_norm.weight": f"blk.{l}.post_attention_norm.weight",
            "self_attn.compressed_indexer.token_key_norm.weight": f"blk.{l}.indexer.k_norm.weight",
            "self_attn.compressed_indexer.key_norm.weight": f"blk.{l}.indexer_compressor_norm.weight",
            "self_attn.compressed_indexer.intra_group_ape": f"blk.{l}.indexer_compressor_ape.weight",
            "post_attention_layernorm.weight": f"blk.{l}.ffn_norm.weight",
            "mlp.post_fc2_norm.weight": f"blk.{l}.post_ffw_norm.weight",
            "mlp.combine_output_norm.weight": f"blk.{l}.post_ffw_norm.weight",
            "mlp.gate.weight": f"blk.{l}.ffn_gate_inp.weight",
            "mlp.gate.e_score_correction_bias": f"blk.{l}.exp_probs_b.bias",
        }
        if sub in direct_f32:
            emit_model(direct_f32[sub], read_as_f32(sf, k).tobytes())
            continue

        # Direct verbatim BF16 matrices
        direct_bf16 = {
            "self_attn.q_a_proj.weight": f"blk.{l}.attn_q_a.weight",
            "self_attn.kv_a_proj_with_mqa.weight": f"blk.{l}.attn_kv_a_mqa.weight",
            "self_attn.compressed_indexer.query_projection.weight": f"blk.{l}.indexer.attn_q_b.weight",
            "self_attn.compressed_indexer.token_key_projection.weight": f"blk.{l}.indexer.attn_k.weight",
            "self_attn.compressed_indexer.head_weight_projection.weight": f"blk.{l}.indexer.proj.weight",
            "mlp.gate_proj.weight": f"blk.{l}.ffn_gate.weight",
            "mlp.up_proj.weight": f"blk.{l}.ffn_up.weight",
            "mlp.down_proj.weight": f"blk.{l}.ffn_down.weight",
            "mlp.routed_expert_down_proj.weight": f"blk.{l}.ffn_routed_down.weight",
            "mlp.routed_expert_up_proj.weight": f"blk.{l}.ffn_routed_up.weight",
            "mlp.shared_experts.gate_proj.weight": f"blk.{l}.ffn_gate_shexp.weight",
            "mlp.shared_experts.up_proj.weight": f"blk.{l}.ffn_up_shexp.weight",
            "mlp.shared_experts.down_proj.weight": f"blk.{l}.ffn_down_shexp.weight",
        }
        if sub in direct_bf16:
            dt, _, arr = sf.read_array(k)
            assert dt == "BF16", (k, dt)
            stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
            emit_model(direct_bf16[sub], arr.tobytes())
            continue

        raise KeyError(f"unhandled layer key: {k} (sub={sub})")


def progress_path(part: str) -> str:
    return part + ".progress.json"


def load_progress(part: str, created: bool, fresh: dict) -> dict:
    pp = progress_path(part)
    if created and os.path.exists(pp):
        os.remove(pp)
    if not os.path.exists(pp):
        return fresh
    with open(pp) as f:
        prog = json.load(f)
    assert set(prog) == set(fresh), f"{pp}: unexpected keys {sorted(prog)}"
    return prog


def save_progress(part: str, prog: dict) -> None:
    pp = progress_path(part)
    with open(pp + ".part", "w") as f:
        json.dump(prog, f)
    os.rename(pp + ".part", pp)


def stream_engram_layer(src: Source, layer_idx: int, key: str, shard: str, engram_fd: int,
                        table_abs_off: int, engram_part: str, eprog: dict,
                        workers: int, chunk_bytes: int = ENGRAM_CHUNK_BYTES) -> None:
    """Stream one Engram BF16 shard directly into shard 2 via os.pwrite with chunk-level resume and zero temp file."""
    row_off = int(src.eg_meta["layer_row_offsets"][str(layer_idx)])
    row_cnt = int(src.eg_meta["layer_row_counts"][str(layer_idx)])
    eg_dim = int(src.eg_meta["engram_dim"])
    row_bytes = eg_dim * 2
    total_bytes = row_cnt * row_bytes
    dst_base = table_abs_off + row_off * row_bytes

    d0, hdr = src.shard_header(shard)
    s, e = hdr[key]["data_offsets"]
    assert hdr[key]["dtype"] == "BF16" and e - s == total_bytes, (key, hdr[key], total_bytes)

    # Align chunk_bytes to row_bytes
    chunk_bytes = max(row_bytes, (chunk_bytes // row_bytes) * row_bytes)
    n_chunks = (total_bytes + chunk_bytes - 1) // chunk_bytes
    done_set = set(eprog["done_chunks"].get(str(layer_idx), []))
    todo = [ci for ci in range(n_chunks) if ci not in done_set]
    if not todo:
        print(f"[engram L{layer_idx}] {shard}: all {n_chunks} chunks already written", file=sys.stderr, flush=True)
        return

    lp = src.local(shard)
    url = f"{src.base_url}/{shard}"
    t0 = time.time()
    bytes_done = 0

    def fetch_and_check(ci: int) -> tuple[int, int, bytes, float]:
        off = ci * chunk_bytes
        ln = min(chunk_bytes, total_bytes - off)
        if lp:
            fd = os.open(lp, os.O_RDONLY)
            try:
                raw = pread_all(fd, ln, d0 + s + off)
            finally:
                os.close(fd)
        else:
            raw = fetch_url_range(url, d0 + s + off, ln)
        u16 = np.frombuffer(raw, dtype="<u2")
        mx = check_bf16_finite(u16, f"{key}[chunk {ci}]", limit_f16=False)
        return ci, off, raw, mx

    print(f"[engram L{layer_idx}] streaming {shard}: {total_bytes / 1e9:.2f} GB "
          f"({len(todo)}/{n_chunks} chunks, workers={workers}, {'local' if lp else 'HF Range'}) ...",
          file=sys.stderr, flush=True)

    # Bounded in-flight queue so RAM stays <= (workers + 1) * chunk_bytes
    max_w = max(1, workers)
    inflight: list[Future] = []
    idx_todo = 0
    with ThreadPoolExecutor(max_workers=max_w) as ex:
        while idx_todo < len(todo) and len(inflight) < max_w:
            inflight.append(ex.submit(fetch_and_check, todo[idx_todo]))
            idx_todo += 1
        completed_since_save = 0
        while inflight:
            fut = inflight.pop(0)
            ci, off, raw, mx = fut.result()
            if idx_todo < len(todo):
                inflight.append(ex.submit(fetch_and_check, todo[idx_todo]))
                idx_todo += 1
            pwrite_all(engram_fd, raw, dst_base + off)
            del raw
            done_set.add(ci)
            bytes_done += min(chunk_bytes, total_bytes - off)
            eprog["max_bf16"] = max(float(eprog["max_bf16"]), mx)
            completed_since_save += 1
            if completed_since_save >= 8 or not inflight:
                os.fsync(engram_fd)
                eprog["done_chunks"][str(layer_idx)] = sorted(done_set)
                save_progress(engram_part, eprog)
                completed_since_save = 0
                dt = time.time() - t0
                mbps = bytes_done / 1e6 / max(dt, 0.01)
                print(f"[engram L{layer_idx}] {len(done_set)}/{n_chunks} chunks "
                      f"({len(done_set) * 100.0 / n_chunks:.1f}%, {mbps:.0f} MB/s)",
                      file=sys.stderr, flush=True)

    os.fsync(engram_fd)
    assert len(done_set) == n_chunks
    eprog["done_layers"] = sorted(set(eprog["done_layers"]) | {layer_idx})
    save_progress(engram_part, eprog)
    print(f"[engram L{layer_idx}] done in {time.time() - t0:.1f}s (max_bf16={eprog['max_bf16']:.3f})",
          file=sys.stderr, flush=True)


def run_convert(args: argparse.Namespace) -> None:
    src = Source(args)
    cx = ShardContext(src)
    print(f"[meta] Hy4.1-flash-INT4: {len(src.eg_meta['ple_layers'])} Engram layers, "
          f"{src.eg_meta['total_rows']:,} BF16 rows ({src.eg_meta['total_rows'] * cx.eg_dim * 2 / (1 << 30):.2f} GiB)",
          file=sys.stderr, flush=True)

    do_model = not args.engram_only
    do_engram = not args.model_only
    model_final = os.path.join(args.out_dir, MODEL_FILENAME)
    engram_final = os.path.join(args.out_dir, ENGRAM_FILENAME)
    model_part = model_final + ".part"
    engram_part = engram_final + ".part"
    if do_model and os.path.exists(model_final):
        print(f"[skip] {model_final} already exists", file=sys.stderr, flush=True)
        do_model = False
    if do_engram and os.path.exists(engram_final):
        print(f"[skip] {engram_final} already exists", file=sys.stderr, flush=True)
        do_engram = False
    if not do_model and not do_engram:
        print("[done] the selected outputs already exist", file=sys.stderr, flush=True)
        return

    model_shards, engram_entries = src.categorized_shards()

    # Step 1: Model shard 1
    if do_model:
        mlay = model_layout(args, src)
        mprog = load_progress(model_part, init_gguf_file(model_part, mlay),
                              {"done_shards": [], "written_model": {}, "max_bf16": 0.0, "max_fp8": 0.0, "max_q4": 0.0})
        print(f"[init] {model_part}: {len(mlay.plan)} tensors, {mlay.total / 1e9:.2f} GB "
              f"({mlay.total / (1 << 30):.2f} GiB), {len(mprog['done_shards'])}/{len(model_shards)} shards done",
              file=sys.stderr, flush=True)
        model_done = set(mprog["done_shards"])
        written_model: dict[str, int] = dict(mprog["written_model"])
        stats = {
            "max_bf16": float(mprog["max_bf16"]),
            "max_fp8": float(mprog["max_fp8"]),
            "max_q4": float(mprog["max_q4"]),
        }
        model_fd = os.open(model_part, os.O_RDWR)
        tmp_dir = os.path.join(args.out_dir, ".tmp_shards")

        def write_model(name: str, data: bytes, sub_off: int = 0) -> None:
            abs_off, nb, _dims, _tt = mlay.tensors[name]
            assert sub_off + len(data) <= nb, f"{name}: write [{sub_off}:{sub_off + len(data)}] > {nb}"
            pwrite_all(model_fd, data, abs_off + sub_off)
            written_model[name] = written_model.get(name, 0) + len(data)

        pending = [(sh, keys) for sh, keys in model_shards.items() if sh not in model_done]
        t_start = time.time()
        try:
            if args.prefetch > 0 and len(pending) > 1:
                with ThreadPoolExecutor(max_workers=1) as dl_ex:
                    next_fut: Future | None = dl_ex.submit(
                        ensure_shard, pending[0][0], args.src, tmp_dir, args.repo, args.revision, args.dl_workers)
                    for idx_p, (sh, keys) in enumerate(pending):
                        sh_path, is_tmp = next_fut.result()
                        if idx_p + 1 < len(pending):
                            next_fut = dl_ex.submit(
                                ensure_shard, pending[idx_p + 1][0], args.src, tmp_dir, args.repo, args.revision,
                                args.dl_workers)
                        else:
                            next_fut = None
                        t_proc = time.time()
                        with SafeTensorsFile(sh_path) as sf:
                            convert_keys(sf, keys, cx, write_model, stats)
                        os.fsync(model_fd)
                        model_done.add(sh)
                        save_progress(model_part, {
                            "done_shards": sorted(model_done), "written_model": written_model,
                            "max_bf16": stats["max_bf16"], "max_fp8": stats["max_fp8"], "max_q4": stats["max_q4"],
                        })
                        if args.delete_source and is_tmp:
                            cleanup_temp_shard(tmp_dir, sh)
                        print(f"[shard {len(model_done):3d}/{len(model_shards)}] {sh}: "
                              f"{time.time() - t_proc:.1f}s (elapsed {time.time() - t_start:.0f}s, "
                              f"bf16={stats['max_bf16']:.2f} fp8={stats['max_fp8']:.2f} q4={stats['max_q4']:.2f})",
                              file=sys.stderr, flush=True)
            else:
                for sh, keys in pending:
                    sh_path, is_tmp = ensure_shard(sh, args.src, tmp_dir, args.repo, args.revision, args.dl_workers)
                    t_proc = time.time()
                    with SafeTensorsFile(sh_path) as sf:
                        convert_keys(sf, keys, cx, write_model, stats)
                    os.fsync(model_fd)
                    model_done.add(sh)
                    save_progress(model_part, {
                        "done_shards": sorted(model_done), "written_model": written_model,
                        "max_bf16": stats["max_bf16"], "max_fp8": stats["max_fp8"], "max_q4": stats["max_q4"],
                    })
                    if args.delete_source and is_tmp:
                        cleanup_temp_shard(tmp_dir, sh)
                    print(f"[shard {len(model_done):3d}/{len(model_shards)}] {sh}: {time.time() - t_proc:.1f}s",
                          file=sys.stderr, flush=True)
        finally:
            os.close(model_fd)

        missing = [(nm, nb, written_model.get(nm, 0)) for nm, (_, nb, _, _) in mlay.tensors.items()
                   if written_model.get(nm, 0) != nb]
        assert not missing, f"incomplete model tensors ({len(missing)}): {missing[:5]}"
        os.rename(model_part, model_final)
        if os.path.exists(progress_path(model_part)):
            os.remove(progress_path(model_part))
        if os.path.isdir(tmp_dir) and not os.listdir(tmp_dir):
            os.rmdir(tmp_dir)
        print(f"[ok] wrote {model_final} ({len(mlay.tensors)} tensors, {mlay.total / (1 << 30):.2f} GiB, "
              f"bf16={stats['max_bf16']:.3f} fp8={stats['max_fp8']:.3f} q4={stats['max_q4']:.3f})",
              file=sys.stderr, flush=True)

    # Step 2: Engram shard 2 (zero-scratch streaming)
    if do_engram:
        elay = engram_layout(args, src)
        eprog = load_progress(engram_part, init_gguf_file(engram_part, elay),
                              {"done_layers": [], "done_chunks": {}, "max_bf16": 0.0})
        print(f"[init] {engram_part}: 1 tensor, {elay.total / 1e9:.2f} GB ({elay.total / (1 << 30):.2f} GiB), "
              f"{len(eprog['done_layers'])}/{len(engram_entries)} layers done",
              file=sys.stderr, flush=True)
        engram_fd = os.open(engram_part, os.O_RDWR)
        table_abs_off, _nb, _dims, _tt = elay.tensors[ENGRAM_TENSOR]
        try:
            for l_idx, key, sh in engram_entries:
                if l_idx in eprog["done_layers"]:
                    print(f"[engram L{l_idx}] {sh}: already complete, skipped", file=sys.stderr, flush=True)
                    continue
                stream_engram_layer(src, l_idx, key, sh, engram_fd, table_abs_off, engram_part, eprog,
                                    workers=args.engram_workers)
        finally:
            os.close(engram_fd)
        assert sorted(eprog["done_layers"]) == [x[0] for x in engram_entries], \
            f"incomplete engram layers: {eprog['done_layers']}"
        os.rename(engram_part, engram_final)
        if os.path.exists(progress_path(engram_part)):
            os.remove(progress_path(engram_part))
        print(f"[ok] wrote {engram_final} ({len(engram_entries)} layers, {elay.total / (1 << 30):.2f} GiB BF16)",
              file=sys.stderr, flush=True)


def open_gguf_index(path: str) -> tuple[dict, dict[str, tuple[int, list[int], int]]]:
    """(kvs, {name: (abs_off, dims, ttype)} in tensor order)."""
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", f"{path}: not GGUF"
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        assert ver == 3

        def rstr() -> str:
            n, = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def rval(t: int):
            fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
                    10: "<Q", 11: "<q", 12: "<d"}
            if t == GGUF_T_STRING:
                return rstr()
            if t == GGUF_T_ARRAY:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if cnt > 64:
                    if et == GGUF_T_STRING:
                        for _ in range(cnt):
                            f.seek(struct.unpack("<Q", f.read(8))[0], os.SEEK_CUR)
                    else:
                        f.seek(cnt * struct.calcsize(fmts[et]), os.SEEK_CUR)
                    return f"<array:{et}:{cnt}>"
                return [rval(et) for _ in range(cnt)]
            fmt = fmts[t]
            return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]

        kvs = {}
        for _ in range(nkv):
            k = rstr()
            vt, = struct.unpack("<I", f.read(4))
            kvs[k] = rval(vt)
        ts = []
        for _ in range(nt):
            nm = rstr()
            nd, = struct.unpack("<I", f.read(4))
            dims = list(struct.unpack(f"<{nd}Q", f.read(8 * nd)))
            tt, off = struct.unpack("<IQ", f.read(12))
            ts.append((nm, dims, tt, off))
        data0 = align_up(f.tell())
        return kvs, {nm: (data0 + off, dims, tt) for nm, dims, tt, off in ts}


class FileChecker:
    """Compares bytes conversion would write with an output GGUF and verifies exact 1x coverage of every tensor byte."""

    def __init__(self, path: str):
        self.path = path
        self.kvs, self.index = open_gguf_index(path)
        self.fd = os.open(path, os.O_RDONLY)
        self.spans: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.compared = 0

    def close(self) -> None:
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def read(self, off: int, n: int) -> bytes:
        return pread_all(self.fd, n, off)

    def emit(self, name: str, data: bytes, sub_off: int = 0) -> None:
        assert name in self.index, f"{self.path}: no tensor {name}"
        off, dims, tt = self.index[name]
        assert sub_off + len(data) <= tensor_nbytes(dims, tt), f"{name}: [{sub_off}:{sub_off + len(data)}] past end"
        got = self.read(off + sub_off, len(data))
        if got != data:
            a, b = np.frombuffer(got, dtype=np.uint8), np.frombuffer(data, dtype=np.uint8)
            at = int(np.flatnonzero(a != b)[0])
            raise AssertionError(
                f"{self.path}: {name} byte {sub_off + at} is {a[at]:#04x}, conversion writes {b[at]:#04x}")
        self.spans[name].append((sub_off, len(data)))
        self.compared += len(data)

    def assert_complete(self) -> None:
        bad = []
        for nm, (_off, dims, tt) in self.index.items():
            at = 0
            for s, n in sorted(self.spans.get(nm, [])):
                if s != at:
                    break
                at += n
            if at != tensor_nbytes(dims, tt) or sum(n for _, n in self.spans.get(nm, [])) != at:
                bad.append(nm)
        assert not bad, f"{self.path}: {len(bad)} tensors not compared exactly once in full (first: {bad[:5]})"


def check_header(chk: FileChecker, lay: Layout) -> str:
    got = [(nm, dims, tt) for nm, (_, dims, tt) in chk.index.items()]
    assert got == [(nm, list(d), tt) for nm, d, tt in lay.plan], f"{chk.path}: tensor list differs from plan"
    size = os.path.getsize(chk.path)
    assert size == lay.total, f"{chk.path}: size {size} != {lay.total}"
    assert chk.read(0, len(lay.header)) == lay.header, f"{chk.path}: header differs from conversion's"
    return f"header + tensor list identical ({len(lay.plan)} tensors, {len(lay.header)} header bytes)"


def spot_checks(src: Source, model: FileChecker | None, engram: FileChecker | None) -> int:
    """Independent of convert_keys: decode checkpoint vs GGUF values across all tensor families."""
    tc = src.tc
    L = int(tc["num_hidden_layers"])
    D = int(tc["hidden_size"])
    hc = int(tc["hc_mult"])
    kvl = int(tc["kv_lora_rank"])
    nope = int(tc["qk_nope_head_dim"])
    vd = int(tc["v_head_dim"])
    ff_exp = int(tc["moe_intermediate_size"])
    lat = int(tc["routed_expert_hidden_size"])
    E = int(tc["n_routed_experts"])
    eg_layers = src.eg_meta["ple_layers"]
    eg_dim = int(src.eg_meta["engram_dim"])
    n_dense = int(tc["first_k_dense_replace"])
    n = 0

    def gg(chk: FileChecker, name: str, sub_off: int = 0, nbytes: int | None = None) -> bytes:
        off, dims, tt = chk.index[name]
        return chk.read(off + sub_off, tensor_nbytes(dims, tt) if nbytes is None else nbytes)

    if model:
        # 1. Norms & iHC
        norm_pairs = [
            ("output_norm.weight", "model.norm.weight"),
            ("output_hc_fn.weight", "model.hc_head.hc_head_fn"),
            ("output_hc_base.weight", "model.hc_head.hc_head_base"),
            ("output_hc_scale.weight", "model.hc_head.hc_head_scale"),
            ("blk.0.attn_norm.weight", "model.layers.0.input_layernorm.weight"),
            ("blk.0.post_ffw_norm.weight", "model.layers.0.mlp.post_fc2_norm.weight"),
            (f"blk.{L - 1}.post_attention_norm.weight", f"model.layers.{L - 1}.self_attn.post_proj_norm.weight"),
        ]
        if n_dense < L:
            norm_pairs.append((f"blk.{n_dense}.post_ffw_norm.weight",
                               f"model.layers.{n_dense}.mlp.combine_output_norm.weight"))
        for gnm, hkey in norm_pairs:
            dt, _, raw = src.read_tensor(hkey)
            ref = bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2")) if dt == "BF16" else np.frombuffer(raw, dtype="<f4")
            got = np.frombuffer(gg(model, gnm), dtype="<f4")
            assert np.array_equal(ref.view(np.uint32), got.view(np.uint32)), f"{gnm} bit mismatch"
            n += 1

        # 2. Engram gate (cross-shard norm_key * norm_query) + engram_kv / engram_kv_b
        eg_l = eg_layers[0]
        for c in (0, hc - 1):
            dtk, _, rk = src.read_tensor(f"model.layers.{eg_l}.engram_layer.norm_key.{c}.weight")
            dtq, _, rq = src.read_tensor(f"model.layers.{eg_l}.engram_layer.norm_query.{c}.weight")
            fk = bf16_u16_to_f32(np.frombuffer(rk, dtype="<u2")) if dtk == "BF16" else np.frombuffer(rk, dtype="<f4")
            fq = bf16_u16_to_f32(np.frombuffer(rq, dtype="<u2")) if dtq == "BF16" else np.frombuffer(rq, dtype="<f4")
            ref = (fk * fq).astype(np.float32)
            got = np.frombuffer(gg(model, f"blk.{eg_l}.engram_gate.weight", c * D * 4, D * 4), dtype="<f4")
            assert np.array_equal(ref.view(np.uint32), got.view(np.uint32)), f"blk.{eg_l}.engram_gate[{c}] mismatch"
            n += 1

        # 3. kv_b_proj split + Q8_0 round-trip
        for l in sorted({0, L - 1}):
            dt, shp, raw = src.read_tensor(f"model.layers.{l}.self_attn.kv_b_proj.weight")
            H = int(tc["swa_num_attention_heads"]) if tc["swa_pattern"][l] else int(tc["num_attention_heads"])
            kv = (bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2")) if dt == "BF16"
                  else np.frombuffer(raw, dtype="<f4")).reshape(H, nope + vd, kvl)
            kb_ref = kv[:, :nope, :].transpose(0, 2, 1)
            vb_ref = kv[:, nope:, :]
            kb_got = decode_q8_0_bytes(gg(model, f"blk.{l}.attn_k_b.weight"), (H, kvl, nope))
            vb_got = decode_q8_0_bytes(gg(model, f"blk.{l}.attn_v_b.weight"), (H, vd, kvl))
            for tag, a, b in [("k_b", kb_ref, kb_got), ("v_b", vb_ref, vb_got)]:
                cos = float(np.dot(a.ravel().astype(np.float64), b.ravel().astype(np.float64)) /
                            (np.linalg.norm(a.ravel().astype(np.float64)) *
                             np.linalg.norm(b.ravel().astype(np.float64)) + 1e-30))
                assert cos > 0.9999, f"blk.{l}.{tag} Q8_0 cosine {cos:.6f}"
                n += 1

        # 4. FP8_128 exact F32 decode
        fp8_layers = [l for l in range(L) if f"model.layers.{l}.self_attn.q_b_proj.weight_scale" in src.idx]
        if fp8_layers:
            for l in sorted({fp8_layers[0], fp8_layers[-1]}):
                for hsub, gsub in [("q_b_proj", "attn_q_b"), ("o_proj", "attn_output")]:
                    wk = f"model.layers.{l}.self_attn.{hsub}.weight"
                    _, shp, rw = src.read_tensor(wk)
                    dts, shps, rs = src.read_tensor(wk + "_scale")
                    w_u8 = np.frombuffer(rw, dtype=np.uint8).reshape(shp)
                    s_f32 = (bf16_u16_to_f32(np.frombuffer(rs, dtype="<u2")) if dts == "BF16"
                             else np.frombuffer(rs, dtype="<f4")).reshape(shps)
                    ref_f32 = e4m3_u8_to_f32(w_u8) * np.repeat(np.repeat(s_f32, 128, axis=0), 128, axis=1)
                    got_raw = np.frombuffer(gg(model, f"blk.{l}.{gsub}.weight"),
                                            dtype=np.uint8).reshape(shp[0], shp[1] // 128, 132)
                    got_s = np.ascontiguousarray(got_raw[:, :, :4]).view("<f4")
                    got_f32 = (e4m3_u8_to_f32(got_raw[:, :, 4:]) * got_s).reshape(shp)
                    assert np.array_equal(ref_f32.view(np.uint32), got_f32.view(np.uint32)), \
                        f"blk.{l}.{gsub} FP8_128 bit mismatch"
                    n += 1

        # 5. Q4_128 routed experts exact F32 decode (spot experts via Range reads!)
        if n_dense < L:
            check_ls = sorted({n_dense, L - 1})
            check_es = sorted({0, E // 2, E - 1})
            for l in check_ls:
                for e in check_es:
                    # down_proj
                    dp_k = f"model.layers.{l}.mlp.experts.down_proj_packed"
                    ds_k = f"model.layers.{l}.mlp.experts.down_proj_scale"
                    p_nb = lat * (ff_exp // 8) * 4
                    dts = src.shard_header(src.idx[ds_k])[1][ds_k]["dtype"]
                    s_elem = 2 if dts == "BF16" else 4
                    s_nb = lat * (ff_exp // 128) * s_elem
                    p_raw = src.read_range(dp_k, e * p_nb, p_nb)
                    s_raw = src.read_range(ds_k, e * s_nb, s_nb)
                    w32 = np.frombuffer(p_raw, dtype="<u4").reshape(lat, ff_exp // 8)
                    sc = (bf16_u16_to_f32(np.frombuffer(s_raw, dtype="<u2")) if dts == "BF16"
                          else np.frombuffer(s_raw, dtype="<f4")).reshape(lat, ff_exp // 128)
                    ref = np.empty((lat, ff_exp), dtype=np.float32)
                    for b in range(8):
                        ref[:, b::8] = ((w32 >> (4 * b)) & 0xF).astype(np.float32) - np.float32(8.0)
                    ref *= np.repeat(sc, 128, axis=1)
                    eb = lat * (ff_exp // 128) * 68
                    got = decode_q4_128_bytes(gg(model, f"blk.{l}.ffn_down_exps.weight", e * eb, eb), (lat, ff_exp))
                    assert np.array_equal(ref.view(np.uint32), got.view(np.uint32)), f"blk.{l} e={e} down Q4_128 mismatch"
                    n += 1

                    # gate_up_proj
                    gp_k = f"model.layers.{l}.mlp.experts.gate_up_proj_packed"
                    gs_k = f"model.layers.{l}.mlp.experts.gate_up_proj_scale"
                    p_nb2 = 2 * ff_exp * (lat // 8) * 4
                    dts2 = src.shard_header(src.idx[gs_k])[1][gs_k]["dtype"]
                    s_elem2 = 2 if dts2 == "BF16" else 4
                    s_nb2 = 2 * ff_exp * (lat // 128) * s_elem2
                    p_raw2 = src.read_range(gp_k, e * p_nb2, p_nb2)
                    s_raw2 = src.read_range(gs_k, e * s_nb2, s_nb2)
                    w32_2 = np.frombuffer(p_raw2, dtype="<u4").reshape(2 * ff_exp, lat // 8)
                    sc2 = (bf16_u16_to_f32(np.frombuffer(s_raw2, dtype="<u2")) if dts2 == "BF16"
                           else np.frombuffer(s_raw2, dtype="<f4")).reshape(2 * ff_exp, lat // 128)
                    ref2 = np.empty((2 * ff_exp, lat), dtype=np.float32)
                    for b in range(8):
                        ref2[:, b::8] = ((w32_2 >> (4 * b)) & 0xF).astype(np.float32) - np.float32(8.0)
                    ref2 *= np.repeat(sc2, 128, axis=1)
                    eb2 = ff_exp * (lat // 128) * 68
                    got_g = decode_q4_128_bytes(gg(model, f"blk.{l}.ffn_gate_exps.weight", e * eb2, eb2), (ff_exp, lat))
                    got_u = decode_q4_128_bytes(gg(model, f"blk.{l}.ffn_up_exps.weight", e * eb2, eb2), (ff_exp, lat))
                    assert np.array_equal(ref2[:ff_exp].view(np.uint32), got_g.view(np.uint32)), \
                        f"blk.{l} e={e} gate Q4_128 mismatch"
                    assert np.array_equal(ref2[ff_exp:].view(np.uint32), got_u.view(np.uint32)), \
                        f"blk.{l} e={e} up Q4_128 mismatch"
                    n += 2

    if engram:
        row_bytes = eg_dim * 2
        for l in eg_layers:
            key = f"model.layers.{l}.engram_layer.multi_head_embedding.embedding.weight"
            r_off = int(src.eg_meta["layer_row_offsets"][str(l)])
            r_cnt = int(src.eg_meta["layer_row_counts"][str(l)])
            for r_local in sorted({0, r_cnt // 2, r_cnt - 1}):
                ref_raw = src.read_range(key, r_local * row_bytes, row_bytes)
                got_raw = gg(engram, ENGRAM_TENSOR, (r_off + r_local) * row_bytes, row_bytes)
                assert got_raw == ref_raw, f"engram L{l} row {r_local} BF16 mismatch"
                n += 1
    return n


def run_check(args: argparse.Namespace, full_bytes: bool) -> None:
    src = Source(args)
    cx = ShardContext(src)
    model = FileChecker(os.path.join(args.out_dir, MODEL_FILENAME)) if not args.engram_only else None
    engram = FileChecker(os.path.join(args.out_dir, ENGRAM_FILENAME)) if not args.model_only else None
    tmp_dir = os.path.join(args.out_dir, ".check_shards")
    said = []
    try:
        if model:
            mlay = model_layout(args, src)
            said.append(f"model {check_header(model, mlay)}")
        if engram:
            elay = engram_layout(args, src)
            said.append(f"engram {check_header(engram, elay)}")
        if full_bytes:
            model_shards, engram_entries = src.categorized_shards()
            if model:
                for i, (sh, keys) in enumerate(model_shards.items(), 1):
                    t0 = time.time()
                    sh_path, is_tmp = ensure_shard(sh, args.src, tmp_dir, args.repo, args.revision)
                    try:
                        with SafeTensorsFile(sh_path) as sf:
                            convert_keys(sf, keys, cx, model.emit, {"max_bf16": 0.0, "max_fp8": 0.0, "max_q4": 0.0})
                    finally:
                        if is_tmp:
                            cleanup_temp_shard(tmp_dir, sh)
                    print(f"[check {i:3d}/{len(model_shards)}] {sh}: {time.time() - t0:.1f}s",
                          file=sys.stderr, flush=True)
                model.assert_complete()
                said.append(f"every byte of {MODEL_FILENAME}'s {len(model.index)} tensors "
                            f"({model.compared / 1e9:.2f} GB) matches fresh conversion")
            if engram:
                eg_dim = int(src.eg_meta["engram_dim"])
                row_bytes = eg_dim * 2
                for l_idx, key, sh in engram_entries:
                    r_off = int(src.eg_meta["layer_row_offsets"][str(l_idx)])
                    r_cnt = int(src.eg_meta["layer_row_counts"][str(l_idx)])
                    tot = r_cnt * row_bytes
                    cb = max(row_bytes, (ENGRAM_CHUNK_BYTES // row_bytes) * row_bytes)
                    for off in range(0, tot, cb):
                        ln = min(cb, tot - off)
                        raw = src.read_range(key, off, ln)
                        engram.emit(ENGRAM_TENSOR, raw, sub_off=r_off * row_bytes + off)
                engram.assert_complete()
                said.append(f"every byte of {ENGRAM_FILENAME} ({engram.compared / 1e9:.2f} GB) matches checkpoint")
        said.append(f"{spot_checks(src, model, engram)} independent decode spot checks match checkpoint")
    finally:
        for chk in (model, engram):
            if chk:
                chk.close()
        if os.path.isdir(tmp_dir) and not os.listdir(tmp_dir):
            os.rmdir(tmp_dir)
    print("[check] passed: " + "; ".join(said), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Convert tencent/Hy4.1-flash-INT4 losslessly to 2-shard osmos GGUF (BF16 + FP8_128 + Q4_128 + BF16 Engram)")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--revision", default=DEFAULT_REV)
    ap.add_argument("--src", default=None, help="optional local HF checkpoint dir (else stream from HF)")
    ap.add_argument("--vocab-from", default="", help="optional existing Hy4 GGUF to copy verified tokenizer.* from "
                                                     "(default: build directly from checkpoint tokenizer.json + chat_template.jinja)")
    ap.add_argument("--out-dir", required=True, help="output directory for split GGUFs")
    ap.add_argument("--delete-source", action="store_true",
                    help="delete each model shard immediately after writing")
    ap.add_argument("--model-only", action="store_true")
    ap.add_argument("--engram-only", action="store_true")
    ap.add_argument("--prefetch", type=int, default=1, help="prefetch next model shard in background (0 or 1)")
    ap.add_argument("--dl-workers", type=int, default=4, help="parallel Range chunk workers per model shard download")
    ap.add_argument("--engram-workers", type=int, default=6, help="parallel Range chunk workers for Engram shard 2")
    ap.add_argument("--check", action="store_true",
                    help="verify every byte of every tensor against a fresh conversion + independent spot checks")
    ap.add_argument("--spot-check", action="store_true",
                    help="fast verify: full headers + tensor lists + independent decode spot checks via Range reads")
    args = ap.parse_args()
    assert not (args.model_only and args.engram_only), "--model-only and --engram-only exclude each other"
    assert not (args.check and args.spot_check), "--check and --spot-check exclude each other"
    if args.check:
        run_check(args, full_bytes=True)
    elif args.spot_check:
        run_check(args, full_bytes=False)
    else:
        run_convert(args)


if __name__ == "__main__":
    main()
