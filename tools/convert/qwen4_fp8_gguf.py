#!/usr/bin/env python3
"""qwen4_fp8_gguf.py - lossless conversion of Qwen/Qwen4-35B-A3B-FP8 to osmos GGUF + external FP8_128 Engram.

Every weight value in the official FP8 checkpoint is preserved with zero requantization loss:
  - Dense BF16 projections, embeddings, lm_head, router, shared experts, ple_conv1d: verbatim BF16 (ggml 30).
  - Routed experts (40 backbone + 1 inline MTP = 41 x 256 x 3): lossless FP8_128 (osmos type 60, 1x128 blocks:
    4-byte F32 scale_inv replicated from the checkpoint's 128x128 blocks + 128 E4M3FN codes).
  - External PLE Engram table (128 shards x 1,250,028 x 128 F8_E4M3 + global BF16 weight_scale): lossless FP8_128
    (132 bytes/row, 19.67 GiB total) in Qwen4-35B-A3B-engram-FP8.gguf_file.
  - Norms: zero-centered (+1.0f, BF16->F32) except linear_attn.norm.weight (ssm_norm.weight: direct BF16->F32).
  - DeltaNet V-heads (32 heads over 16 K-heads): permuted by perm[h] = (h % 16) * 2 + (h // 16) so llama.cpp /
    osmos's kg = h % k_heads pairs each V-head with PyTorch's repeat_interleave K-head (A_log -> -exp(A_log[perm]),
    dt_bias, conv1d V channels 4096..8191, in_proj_a, in_proj_b, in_proj_qkv V rows 4096..8191, in_proj_z, and
    out_proj columns).
  - Attention indexer.index_qk_proj [640, 2048] split into indexer.q_proj [:512] and indexer.k_proj [512:].
  - MTP mtp.fc_embedding + mtp.fc_hidden concatenated along columns into blk.40.nextn.eh_proj.weight [2048, 4096].
  - Vision tower (model.visual.*) omitted (text pack).

Streaming & tight-disk safety:
  Each HF safetensors shard (~1.8-2.0 GB) is processed independently and written directly at its precomputed GGUF
  offset via os.pwrite, then deleted when --delete-source is set. Peak disk overhead above final outputs is ~2 GB.
  Each output keeps its own progress beside its .part (<file>.part.progress.json: the shards written into it), valid
  only for that .part: a .part made fresh starts over, and a run of --model-only / --engram-only advances only its
  output's progress. A .part becomes its final name only once every byte of every tensor was written.

Verification (--check):
  Re-runs the one per-key transform (convert_keys) over every shard and compares each byte it would write with the
  files, requiring every byte of every tensor to be compared exactly once; checks the tensor list against the plan
  (and, with --vocab-from, the whole model header); then runs independent decode spot checks of the mapping.

Usage:
  python3 tools/convert/qwen4_fp8_gguf.py \\
      --vocab-from <path/to/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf> \\
      --out-dir <out-dir> --delete-source
  python3 tools/convert/qwen4_fp8_gguf.py --vocab-from <same GGUF> --out-dir <out-dir> --check [--src <hf dir>]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
from collections import defaultdict

import numpy as np

DEFAULT_REPO = "Qwen/Qwen4-35B-A3B-FP8"
DEFAULT_REV = "4d35041fcd017a5608bd83bb65388757919d029c"
MODEL_FILENAME = "Qwen4-35B-A3B-FP8.gguf"
ENGRAM_FILENAME = "Qwen4-35B-A3B-engram-FP8.gguf_file"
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

# GGML / osmos tensor type IDs
GGML_F32 = 0
GGML_BF16 = 30
GGML_FP8_128 = 60

TYPE_BLOCK = {
    GGML_F32: (1, 4),
    GGML_BF16: (1, 2),
    GGML_FP8_128: (128, 132),
}

F16_MAX = 65504.0

RE_LAYER = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
RE_MTP_LAYER = re.compile(r"^mtp\.layers\.0\.(.+)$")
RE_EXP = re.compile(r"^mlp\.experts\.(\d+)\.(gate|up|down)_proj\.(weight|weight_scale_inv)$")
RE_PLE_SH = re.compile(r"^ple\.ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$")


def align_up(x: int, a: int = GGUF_ALIGN) -> int:
    return (x + a - 1) // a * a


def tensor_nbytes(dims: list[int], ttype: int) -> int:
    n = 1
    for d in dims:
        n *= d
    bs, tb = TYPE_BLOCK[ttype]
    assert n % bs == 0, f"values {n} not divisible by block size {bs}"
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


def pack_kv_array(key: str, elem_type: int, vals: list) -> bytes:
    out = bytearray(pack_str(key))
    out += struct.pack("<IIQ", GGUF_T_ARRAY, elem_type, len(vals))
    if elem_type == GGUF_T_STRING:
        for v in vals:
            out += pack_str(v)
    elif elem_type == GGUF_T_BOOL:
        out += struct.pack(f"<{len(vals)}?", *[bool(v) for v in vals])
    else:
        fmts = {
            GGUF_T_UINT32: "<I", GGUF_T_INT32: "<i", GGUF_T_INT64: "<q",
            GGUF_T_UINT64: "<Q", GGUF_T_FLOAT32: "<f",
        }
        fmt = fmts[elem_type]
        for v in vals:
            out += struct.pack(fmt, v)
    return bytes(out)


def bf16_u16_to_f32(u16: np.ndarray) -> np.ndarray:
    return (u16.astype(np.uint32) << 16).view(np.float32)


def e4m3_u8_to_f32(u8: np.ndarray) -> np.ndarray:
    s = np.where((u8 & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    e = ((u8 >> 3) & 0x0F).astype(np.int32)
    m = (u8 & 0x07).astype(np.float32)
    mag = np.where(e == 0, m * (2.0 ** -9), (1.0 + m / 8.0) * np.ldexp(np.ones_like(m), e - 7))
    out = (s * mag).astype(np.float32)
    out = np.where((u8 & 0x7F) == 0x7F, np.nan, out)
    return out


def pwrite_all(fd: int, data: bytes | memoryview, offset: int) -> None:
    mv = memoryview(data)
    written = 0
    total = len(mv)
    while written < total:
        n = os.pwrite(fd, mv[written:], offset + written)
        if n <= 0:
            raise OSError(f"short pwrite at offset {offset + written}")
        written += n


def fetch_url_range(url: str, start: int, length: int, retries: int = 5) -> bytes:
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={start}-{start + length - 1}"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) != length:
                raise IOError(f"range length mismatch: got {len(data)} want {length}")
            return data
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"failed fetching {url} [{start}:{start + length}]: {last_err}")


def fetch_url_text(url: str, retries: int = 5) -> str:
    last_err = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return r.read().decode("utf-8")
        except Exception as e:
            last_err = e
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"failed fetching {url}: {last_err}")


class SafeTensorsFile:
    """Minimal zero-dependency safetensors reader."""

    def __init__(self, path: str):
        self.path = path
        self.fd = os.open(path, os.O_RDONLY)
        hdr_len = struct.unpack("<Q", os.pread(self.fd, 8, 0))[0]
        self.data0 = 8 + hdr_len
        self.header = json.loads(os.pread(self.fd, hdr_len, 8))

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

    def read_raw(self, key: str) -> bytes:
        t = self.header[key]
        s, e = t["data_offsets"]
        n = e - s
        buf = bytearray(n)
        mv = memoryview(buf)
        got = 0
        while got < n:
            chunk = os.pread(self.fd, min(64 << 20, n - got), self.data0 + s + got)
            if not chunk:
                raise EOFError(f"truncated safetensors {self.path} tensor {key}")
            mv[got:got + len(chunk)] = chunk
            got += len(chunk)
        return bytes(buf)

    def read_array(self, key: str) -> tuple[str, list[int], np.ndarray]:
        dt, shape = self.meta(key)
        raw = self.read_raw(key)
        if dt == "BF16":
            arr = np.frombuffer(raw, dtype=np.uint16).reshape(shape)
        elif dt == "F32":
            arr = np.frombuffer(raw, dtype=np.float32).reshape(shape)
        elif dt == "F8_E4M3":
            arr = np.frombuffer(raw, dtype=np.uint8).reshape(shape)
        elif dt == "I64":
            arr = np.frombuffer(raw, dtype=np.int64).reshape(shape)
        else:
            raise ValueError(f"unsupported safetensors dtype {dt} for {key}")
        return dt, shape, arr


def read_vocab_kvs(gguf_path: str, tokenizer_json: dict, vocab_size: int) -> list[bytes]:
    """Extract raw GGUF KV entries for tokenizer.* from --vocab-from after verifying against HF tokenizer.json."""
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
                n, = struct.unpack("<Q", f.read(8))
                f.seek(n, os.SEEK_CUR)
                return
            if t == GGUF_T_ARRAY:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et == GGUF_T_STRING:
                    for _ in range(cnt):
                        n, = struct.unpack("<Q", f.read(8))
                        f.seek(n, os.SEEK_CUR)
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

    assert tokens is not None, f"{gguf_path}: missing tokenizer.ggml.tokens"
    assert len(tokens) == vocab_size, f"vocab len {len(tokens)} != config vocab_size {vocab_size}"
    hf_vocab = tokenizer_json["model"]["vocab"]
    bad = [(t, i, tokens[i]) for t, i in hf_vocab.items() if tokens[i] != t]
    assert not bad, f"{len(bad)} HF vocab tokens mismatch --vocab-from (first: {bad[:3]})"
    for at in tokenizer_json.get("added_tokens", []):
        tid, content = at["id"], at["content"]
        if tid < len(tokens):
            assert tokens[tid] == content, f"added token {tid} mismatch: {tokens[tid]!r} vs {content!r}"
    print(f"[vocab] verified {len(hf_vocab)} BPE + {len(tokenizer_json.get('added_tokens', []))} added tokens "
          f"against {len(tokens)} GGUF tokens ({len(raw_kvs)} tokenizer KVs)", file=sys.stderr, flush=True)
    return raw_kvs


def read_remote_st_tensor(base_url: str, weight_map: dict[str, str], key: str, hdr_cache: dict) -> tuple[str, list[int], bytes]:
    sh = weight_map[key]
    if sh not in hdr_cache:
        url = f"{base_url}/{sh}"
        hlen = struct.unpack("<Q", fetch_url_range(url, 0, 8))[0]
        hdr = json.loads(fetch_url_range(url, 8, hlen))
        hdr_cache[sh] = (8 + hlen, hdr)
    d0, hdr = hdr_cache[sh]
    t = hdr[key]
    s, e = t["data_offsets"]
    raw = fetch_url_range(f"{base_url}/{sh}", d0 + s, e - s)
    return t["dtype"], list(t["shape"]), raw


def build_model_plan(tc: dict) -> list[tuple[str, list[int], int]]:
    """Return ordered list of (gguf_tensor_name, gguf_dims, ggml_type) for Qwen4-35B-A3B-FP8.gguf."""
    L = tc["num_hidden_layers"]
    assert L == 40 and tc["mtp_num_hidden_layers"] == 1
    D = tc["hidden_size"]
    V = tc["vocab_size"]
    hc = tc["hc_count"]
    hd = hc * D
    hcr = tc["hc_lowrank"]
    nh = tc["num_attention_heads"]
    nkvh = tc["num_key_value_heads"]
    hdim = tc["head_dim"]
    qdim = nh * hdim
    kvdim = nkvh * hdim
    ix_h = tc["indexer_n_heads"]
    ix_d = tc["indexer_head_dim"]
    kh = tc["linear_num_key_heads"]
    vh = tc["linear_num_value_heads"]
    sd = tc["linear_key_head_dim"]
    assert sd == tc["linear_value_head_dim"] == 128
    ssm_in = vh * sd
    qkv = 2 * kh * sd + ssm_in
    sconv = tc["linear_conv_kernel_dim"]
    pconv = tc["ple_conv_kernel_size"]
    ple_layer = tc["ple_layer_ids"][0] - 1  # 1-based -> 0-based
    E = tc["num_experts"]
    ff = tc["moe_intermediate_size"]
    sff = tc["shared_expert_intermediate_size"]
    interval = tc["full_attention_interval"]

    plan: list[tuple[str, list[int], int]] = [
        ("token_embd.weight", [D, V], GGML_BF16),
        ("output.weight", [D, V], GGML_BF16),
        ("output_hc_norm.weight", [hd], GGML_F32),
        ("output_hc_down.weight", [hd, hcr], GGML_BF16),
        ("output_hc_up.weight", [hcr, hd], GGML_BF16),
    ]

    for l in range(L + 1):
        is_mtp = (l == L)
        is_attn = is_mtp or ((l + 1) % interval == 0)
        plan += [
            (f"blk.{l}.hc_attn_norm.weight", [hd], GGML_F32),
            (f"blk.{l}.hc_attn_down.weight", [hd, hcr], GGML_BF16),
            (f"blk.{l}.hc_attn_inject.weight", [hd, hc], GGML_BF16),
            (f"blk.{l}.hc_attn_up.weight", [hcr, hd], GGML_BF16),
            (f"blk.{l}.hc_ffn_norm.weight", [hd], GGML_F32),
            (f"blk.{l}.hc_ffn_down.weight", [hd, hcr], GGML_BF16),
            (f"blk.{l}.hc_ffn_inject.weight", [hd, hc], GGML_BF16),
            (f"blk.{l}.hc_ffn_up.weight", [hcr, hd], GGML_BF16),
        ]
        if is_attn:
            plan += [
                (f"blk.{l}.attn_q.weight", [D, 2 * qdim], GGML_BF16),
                (f"blk.{l}.attn_k.weight", [D, kvdim], GGML_BF16),
                (f"blk.{l}.attn_v.weight", [D, kvdim], GGML_BF16),
                (f"blk.{l}.attn_output.weight", [qdim, D], GGML_BF16),
                (f"blk.{l}.attn_q_norm.weight", [hdim], GGML_F32),
                (f"blk.{l}.attn_k_norm.weight", [hdim], GGML_F32),
                (f"blk.{l}.indexer.q_proj.weight", [D, ix_h * ix_d], GGML_BF16),
                (f"blk.{l}.indexer.k_proj.weight", [D, ix_d], GGML_BF16),
                (f"blk.{l}.indexer.q_norm.weight", [ix_d], GGML_F32),
                (f"blk.{l}.indexer.k_norm.weight", [ix_d], GGML_F32),
            ]
        else:
            plan += [
                (f"blk.{l}.attn_qkv.weight", [D, qkv], GGML_BF16),
                (f"blk.{l}.attn_gate.weight", [D, ssm_in], GGML_BF16),
                (f"blk.{l}.ssm_alpha.weight", [D, vh], GGML_BF16),
                (f"blk.{l}.ssm_beta.weight", [D, vh], GGML_BF16),
                (f"blk.{l}.ssm_conv1d.weight", [sconv, qkv], GGML_F32),
                (f"blk.{l}.ssm_dt.bias", [vh], GGML_F32),
                (f"blk.{l}.ssm_a", [vh], GGML_F32),
                (f"blk.{l}.ssm_norm.weight", [sd], GGML_F32),
                (f"blk.{l}.ssm_out.weight", [ssm_in, D], GGML_BF16),
            ]
        if l == ple_layer:
            plan += [
                (f"blk.{l}.ple_key.weight", [D, hd], GGML_BF16),
                (f"blk.{l}.ple_value.weight", [D, D], GGML_BF16),
                (f"blk.{l}.ple_norm_key.weight", [hd], GGML_F32),
                (f"blk.{l}.ple_norm_query.weight", [hd], GGML_F32),
                (f"blk.{l}.ple_norm_conv.weight", [hd], GGML_F32),
                (f"blk.{l}.ple_conv1d.weight", [pconv, hd], GGML_BF16),
            ]
        plan += [
            (f"blk.{l}.ffn_gate_inp.weight", [D, E], GGML_BF16),
            (f"blk.{l}.ffn_gate_exps.weight", [D, ff, E], GGML_FP8_128),
            (f"blk.{l}.ffn_up_exps.weight", [D, ff, E], GGML_FP8_128),
            (f"blk.{l}.ffn_down_exps.weight", [ff, D, E], GGML_FP8_128),
            (f"blk.{l}.ffn_gate_inp_shexp.weight", [D], GGML_F32),
            (f"blk.{l}.ffn_gate_shexp.weight", [D, sff], GGML_BF16),
            (f"blk.{l}.ffn_up_shexp.weight", [D, sff], GGML_BF16),
            (f"blk.{l}.ffn_down_shexp.weight", [sff, D], GGML_BF16),
        ]
        if is_mtp:
            plan += [
                (f"blk.{l}.nextn.eh_proj.weight", [2 * D, D], GGML_BF16),
                (f"blk.{l}.nextn.enorm.weight", [D], GGML_F32),
                (f"blk.{l}.nextn.hnorm.weight", [hd], GGML_F32),
                (f"blk.{l}.nextn.hc_head_norm.weight", [hd], GGML_F32),
                (f"blk.{l}.nextn.hc_head_down.weight", [hd, hcr], GGML_BF16),
                (f"blk.{l}.nextn.hc_head_up.weight", [hcr, hd], GGML_BF16),
            ]
    return plan


def build_model_kvs(cfg: dict, ple_meta: dict, vocab_kvs: list[bytes], repo: str, rev: str) -> list[bytes]:
    tc = cfg["text_config"]
    L = tc["num_hidden_layers"]
    nextn = tc["mtp_num_hidden_layers"]
    blocks = L + nextn
    interval = tc["full_attention_interval"]
    ratio = tc["indexer_compress_ratio"]
    ple_layers = [int(x) - 1 for x in tc["ple_layer_ids"]]
    ng = tc["ngram_size"]
    hpn = tc["heads_per_ngram"]
    ple_heads = (ng - 1) * hpn
    ple_dim = tc["ple_embed_dim"] // ple_heads
    assert ple_dim * ple_heads == tc["ple_embed_dim"]
    rope_dim = int(round(tc["head_dim"] * tc["partial_rotary_factor"]))
    sections = list(tc["rope_parameters"]["mrope_section"])
    while len(sections) < 4:
        sections.append(0)
    assert 2 * sum(sections) == rope_dim
    recurrent = [((l + 1) % interval != 0) for l in range(L)] + [False] * nextn
    comp = [0 if r else ratio for r in recurrent]

    kvs = [
        pack_kv_scalar("general.architecture", GGUF_T_STRING, "qwen4exp"),
        pack_kv_scalar("general.type", GGUF_T_STRING, "model"),
        pack_kv_scalar("general.name", GGUF_T_STRING, "Qwen4-35B-A3B-FP8 (lossless: original BF16 + FP8_128)"),
        pack_kv_scalar("general.license", GGUF_T_STRING, "apache-2.0"),
        pack_kv_scalar("general.quantized_by", GGUF_T_STRING, "osmos qwen4_fp8_gguf.py: lossless"),
        pack_kv_scalar("general.sampling.top_k", GGUF_T_INT32, 20),
        pack_kv_scalar("general.sampling.top_p", GGUF_T_FLOAT32, 0.95),
        pack_kv_scalar("general.sampling.temp", GGUF_T_FLOAT32, 1.0),
        pack_kv_scalar("qwen4exp.block_count", GGUF_T_UINT32, blocks),
        pack_kv_scalar("qwen4exp.nextn_predict_layers", GGUF_T_UINT32, nextn),
        pack_kv_scalar("qwen4exp.nextn_shared_target_tensors", GGUF_T_BOOL, True),
        pack_kv_scalar("qwen4exp.context_length", GGUF_T_UINT32, tc["max_position_embeddings"]),
        pack_kv_scalar("qwen4exp.embedding_length", GGUF_T_UINT32, tc["hidden_size"]),
        pack_kv_scalar("qwen4exp.attention.head_count", GGUF_T_UINT32, tc["num_attention_heads"]),
        pack_kv_scalar("qwen4exp.attention.head_count_kv", GGUF_T_UINT32, tc["num_key_value_heads"]),
        pack_kv_scalar("qwen4exp.attention.key_length", GGUF_T_UINT32, tc["head_dim"]),
        pack_kv_scalar("qwen4exp.attention.value_length", GGUF_T_UINT32, tc["head_dim"]),
        pack_kv_scalar("qwen4exp.attention.layer_norm_rms_epsilon", GGUF_T_FLOAT32, tc["rms_norm_eps"]),
        pack_kv_scalar("qwen4exp.rope.dimension_count", GGUF_T_UINT32, rope_dim),
        pack_kv_array("qwen4exp.rope.dimension_sections", GGUF_T_INT32, sections),
        pack_kv_scalar("qwen4exp.rope.freq_base", GGUF_T_FLOAT32, float(tc["rope_parameters"]["rope_theta"])),
        pack_kv_scalar("qwen4exp.hyper_connection.count", GGUF_T_UINT32, tc["hc_count"]),
        pack_kv_scalar("qwen4exp.hyper_connection.low_rank", GGUF_T_UINT32, tc["hc_lowrank"]),
        pack_kv_scalar("qwen4exp.full_attention_interval", GGUF_T_UINT32, interval),
        pack_kv_array("qwen4exp.attention.recurrent_layers", GGUF_T_BOOL, recurrent),
        pack_kv_array("qwen4exp.attention.compress_ratios", GGUF_T_UINT32, comp),
        pack_kv_scalar("qwen4exp.attention.indexer.head_count", GGUF_T_UINT32, tc["indexer_n_heads"]),
        pack_kv_scalar("qwen4exp.attention.indexer.key_length", GGUF_T_UINT32, tc["indexer_head_dim"]),
        pack_kv_scalar("qwen4exp.attention.indexer.top_k", GGUF_T_UINT32, tc["indexer_budget"]),
        pack_kv_scalar("qwen4exp.ssm.conv_kernel", GGUF_T_UINT32, tc["linear_conv_kernel_dim"]),
        pack_kv_scalar("qwen4exp.ssm.state_size", GGUF_T_UINT32, tc["linear_key_head_dim"]),
        pack_kv_scalar("qwen4exp.ssm.group_count", GGUF_T_UINT32, tc["linear_num_key_heads"]),
        pack_kv_scalar("qwen4exp.ssm.time_step_rank", GGUF_T_UINT32, tc["linear_num_value_heads"]),
        pack_kv_scalar("qwen4exp.ssm.inner_size", GGUF_T_UINT32,
                       tc["linear_num_value_heads"] * tc["linear_value_head_dim"]),
        pack_kv_scalar("qwen4exp.expert_count", GGUF_T_UINT32, tc["num_experts"]),
        pack_kv_scalar("qwen4exp.expert_used_count", GGUF_T_UINT32, tc["num_experts_per_tok"]),
        pack_kv_scalar("qwen4exp.expert_feed_forward_length", GGUF_T_UINT32, tc["moe_intermediate_size"]),
        pack_kv_scalar("qwen4exp.expert_shared_feed_forward_length", GGUF_T_UINT32,
                       tc["shared_expert_intermediate_size"]),
        pack_kv_array("qwen4exp.ple.layers", GGUF_T_UINT32, ple_layers),
        pack_kv_scalar("qwen4exp.ple.ngram_size", GGUF_T_UINT32, ng),
        pack_kv_scalar("qwen4exp.ple.heads_per_ngram", GGUF_T_UINT32, hpn),
        pack_kv_scalar("qwen4exp.ple.conv_kernel", GGUF_T_UINT32, tc["ple_conv_kernel_size"]),
        pack_kv_scalar("qwen4exp.embedding_length_per_layer_input", GGUF_T_UINT32, ple_dim),
        pack_kv_scalar("qwen4exp.ple.eos_token_id", GGUF_T_UINT32, tc["eos_token_id"]),
        pack_kv_scalar("qwen4exp.ple.image_token_id", GGUF_T_UINT32, cfg["image_token_id"]),
        pack_kv_array("qwen4exp.ple.layer_multipliers", GGUF_T_INT64, ple_meta["layer_multipliers"]),
        pack_kv_array("qwen4exp.ple.head_offsets", GGUF_T_INT64, ple_meta["head_offsets"]),
        pack_kv_array("qwen4exp.ple.head_vocab_sizes", GGUF_T_INT64, ple_meta["head_vocab_sizes"]),
        pack_kv_scalar("qwen4exp.source_repo", GGUF_T_STRING, repo),
        pack_kv_scalar("qwen4exp.source_revision", GGUF_T_STRING, rev),
        pack_kv_scalar("qwen4exp.text_config.json", GGUF_T_STRING, json.dumps(tc)),
    ]
    kvs.extend(vocab_kvs)
    return kvs


def build_gguf_header(kvs: list[bytes], plan: list[tuple[str, list[int], int]]) -> tuple[bytes, dict[str, tuple[int, int, list[int], int]], int]:
    """(header bytes padded to the data start, {name: (abs_off, nbytes, dims, ttype)}, total file size)."""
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


def init_gguf_file(path: str, lay: "Layout") -> bool:
    """Create the pre-sized .part (True) or reopen one whose header is conversion's (False)."""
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


def pack_fp8_128_2d(w_u8: np.ndarray, scale_f32: np.ndarray) -> tuple[bytes, float]:
    """Pack [R, K] F8_E4M3 + [R//128, K//128] F32 scale_inv into lossless FP8_128 [R, (K//128)*132] bytes."""
    R, K = w_u8.shape
    assert R % 128 == 0 and K % 128 == 0, f"bad shape {w_u8.shape}"
    assert scale_f32.shape == (R // 128, K // 128), f"scale shape {scale_f32.shape} vs weight {w_u8.shape}"
    assert np.all(np.isfinite(scale_f32)), "non-finite FP8 scale_inv"
    assert not np.any((w_u8 & 0x7F) == 0x7F), "E4M3 NaN code in weight"
    # Check max(|w|) <= 448 * max(|scale|) or exact max
    max_s = float(np.max(np.abs(scale_f32)))
    max_abs = max_s * 448.0
    if max_abs > F16_MAX:
        # Compute exact max only if loose bound exceeds F16_MAX
        exact = float(np.max(np.abs(e4m3_u8_to_f32(w_u8) * np.repeat(np.repeat(scale_f32, 128, axis=0), 128, axis=1))))
        assert exact <= F16_MAX, f"FP8_128 weight exceeds F16 max: {exact}"
        max_abs = exact
    nb = K // 128
    s_rep = np.ascontiguousarray(np.repeat(scale_f32, 128, axis=0), dtype="<f4")  # [R, nb]
    s_bytes = s_rep.view(np.uint8).reshape(R, nb, 4)
    q_bytes = w_u8.reshape(R, nb, 128)
    out = np.ascontiguousarray(np.concatenate([s_bytes, q_bytes], axis=2))  # [R, nb, 132]
    return out.tobytes(), max_abs


def check_bf16_finite(u16: np.ndarray, name: str) -> float:
    f32 = bf16_u16_to_f32(u16)
    assert np.all(np.isfinite(f32)), f"{name}: non-finite BF16 value"
    mx = float(np.max(np.abs(f32)))
    assert mx <= F16_MAX, f"{name}: BF16 value {mx} exceeds F16 max {F16_MAX}"
    return mx


def check_f32_finite(arr: np.ndarray, name: str) -> float:
    assert np.all(np.isfinite(arr)), f"{name}: non-finite F32 value"
    return float(np.max(np.abs(arr)))


def ensure_shard(shard: str, src_dir: str | None, tmp_dir: str, repo: str, rev: str) -> tuple[str, bool]:
    """Return (local_shard_path, is_temp_download)."""
    if src_dir:
        p = os.path.join(src_dir, shard)
        if os.path.exists(p):
            return p, False
    p = os.path.join(tmp_dir, shard)
    if not os.path.exists(p):
        os.makedirs(tmp_dir, exist_ok=True)
        cmd = ["hf", "download", repo, shard, "--revision", rev, "--local-dir", tmp_dir, "--quiet"]
        env = dict(os.environ)
        env["HF_HUB_DISABLE_XET"] = "1"  # (Xet's client grows RSS with every byte downloaded)
        env["HF_XET_CHUNK_CACHE_SIZE_BYTES"] = "0"
        t0 = time.time()
        print(f"[dl] {shard} ...", file=sys.stderr, flush=True)
        subprocess.run(cmd, check=True, env=env)
        sz_gb = os.path.getsize(p) / 1e9
        dt = time.time() - t0
        print(f"[dl] {shard}: {sz_gb:.2f} GB in {dt:.1f}s ({sz_gb * 1000 / max(dt, 0.01):.0f} MB/s)",
              file=sys.stderr, flush=True)
    return p, True


def cleanup_temp_shard(tmp_dir: str, shard: str) -> None:
    p = os.path.join(tmp_dir, shard)
    if os.path.exists(p):
        os.remove(p)
    # hf download --local-dir keeps small metadata under .cache/huggingface/download
    cdir = os.path.join(tmp_dir, ".cache")
    if os.path.isdir(cdir):
        shutil.rmtree(cdir, ignore_errors=True)


class Source:
    """The checkpoint's config, weight map, tokenizer and PLE metadata: from --src when it has them, else cached in
    <out-dir>/.meta from HF. Shared by conversion and --check so both read the same inputs."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.base_url = f"https://huggingface.co/{args.repo}/resolve/{args.revision}"
        self.meta_dir = os.path.join(args.out_dir, ".meta")
        os.makedirs(self.meta_dir, exist_ok=True)
        self.cfg = self.load_json("config.json")
        self.idx = self.load_json("model.safetensors.index.json")["weight_map"]
        self.tok_json = self.load_json("tokenizer-compat/tokenizer.json")
        self.tc = self.cfg["text_config"]
        self.hdr_cache: dict = {}
        self.ple_meta = self.load_ple_meta()

    def local(self, shard: str) -> str | None:
        p = os.path.join(self.args.src, shard) if self.args.src else None
        return p if p and os.path.exists(p) else None

    def load_json(self, fname: str) -> dict:
        if self.args.src and os.path.exists(os.path.join(self.args.src, fname)):
            return json.load(open(os.path.join(self.args.src, fname), encoding="utf-8"))
        cached = os.path.join(self.meta_dir, os.path.basename(fname))
        if not os.path.exists(cached):
            txt = fetch_url_text(f"{self.base_url}/{fname}")
            with open(cached + ".part", "w", encoding="utf-8") as f:
                f.write(txt)
            os.rename(cached + ".part", cached)
        return json.load(open(cached, encoding="utf-8"))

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
        """`length` bytes of tensor `key` from byte `start` of its data: the local shard, else an HF Range request."""
        shard = self.idx[key]
        d0, hdr = self.shard_header(shard)
        s, e = hdr[key]["data_offsets"]
        assert 0 <= start and start + length <= e - s, (key, start, length)
        lp = self.local(shard)
        if lp:
            with open(lp, "rb") as f:
                f.seek(d0 + s + start)
                data = f.read(length)
            assert len(data) == length, f"truncated {lp} reading {key}"
            return data
        return fetch_url_range(f"{self.base_url}/{shard}", d0 + s + start, length)

    def read_tensor(self, key: str) -> tuple[str, list[int], bytes]:
        _, hdr = self.shard_header(self.idx[key])
        t = hdr[key]
        s, e = t["data_offsets"]
        return t["dtype"], list(t["shape"]), self.read_range(key, 0, e - s)

    def load_ple_meta(self) -> dict:
        cache = os.path.join(self.meta_dir, "ple_meta.json")
        if os.path.exists(cache):
            return json.load(open(cache))
        ple_layer = self.tc["ple_layer_ids"][0] - 1
        pfx = f"model.language_model.layers.{ple_layer}.ple.ple_embedding."
        meta = {}
        for dst, src_k in [("layer_multipliers", "layer_multipliers"), ("head_offsets", "ngram_heads_offsets"),
                           ("head_vocab_sizes", "ngram_heads_vocab_sizes")]:
            dt, shp, raw = self.read_tensor(pfx + src_k)
            assert dt == "I64", (src_k, dt)
            meta[dst] = [int(x) for x in np.frombuffer(raw, dtype=np.int64).reshape(shp).reshape(-1).tolist()]
        dt, _, raw = self.read_tensor(pfx + "ngram_embedding.weight_scale")
        if dt == "BF16":
            scale_f32 = float(bf16_u16_to_f32(np.frombuffer(raw, dtype=np.uint16))[0])
        else:
            assert dt == "F32", dt
            scale_f32 = float(np.frombuffer(raw, dtype=np.float32)[0])
        assert math.isfinite(scale_f32) and scale_f32 > 0
        meta["weight_scale_f32"] = scale_f32
        s0k = pfx + "ngram_embedding.shard_0.weight"
        t0 = self.shard_header(self.idx[s0k])[1][s0k]
        assert t0["dtype"] == "F8_E4M3" and t0["shape"][1] == 128, t0
        meta["shard_rows"] = int(t0["shape"][0])
        meta["n_shards"] = int(self.tc["split_ngram_parts"])
        with open(cache + ".part", "w") as f:
            json.dump(meta, f, indent=2)
        os.rename(cache + ".part", cache)
        return meta

    def text_shards(self) -> dict[str, list[str]]:
        """{shard: sorted keys} for every non-vision tensor, shards in name order."""
        by_shard: dict[str, list[str]] = defaultdict(list)
        for k, sh in self.idx.items():
            if not k.startswith("model.visual."):
                by_shard[sh].append(k)
        return {sh: sorted(by_shard[sh]) for sh in sorted(by_shard)}


def shard_roles(keys: list[str]) -> tuple[bool, bool]:
    """(has model tensors, has engram rows) of one shard's keys."""
    has_engram = any("ngram_embedding.shard_" in k for k in keys)
    has_model = any(("ngram_embedding." not in k and "ple_embedding.layer_multipliers" not in k
                     and "ple_embedding.ngram_heads_" not in k) for k in keys)
    return has_model, has_engram


class Layout:
    """What conversion writes for one output: its header bytes and {name: (abs_off, nbytes, dims, ttype)}."""

    def __init__(self, kvs: list[bytes], plan: list[tuple[str, list[int], int]]):
        self.plan = plan
        self.header, self.tensors, self.total = build_gguf_header(kvs, plan)


def model_layout(args: argparse.Namespace, src: Source) -> Layout:
    vocab_kvs = read_vocab_kvs(args.vocab_from, src.tok_json, src.tc["vocab_size"])
    return Layout(build_model_kvs(src.cfg, src.ple_meta, vocab_kvs, args.repo, args.revision), build_model_plan(src.tc))


def engram_layout(args: argparse.Namespace, src: Source) -> Layout:
    rows = int(src.ple_meta["shard_rows"]) * int(src.ple_meta["n_shards"])
    kvs = [
        pack_kv_scalar("general.name", GGUF_T_STRING, "Qwen4-35B-A3B-FP8 Engram (lossless FP8_128)"),
        pack_kv_scalar("general.quantized_by", GGUF_T_STRING, "osmos qwen4_fp8_gguf.py: lossless"),
        pack_kv_scalar("qwen4exp.source_repo", GGUF_T_STRING, args.repo),
        pack_kv_scalar("qwen4exp.source_revision", GGUF_T_STRING, args.revision),
    ]
    return Layout(kvs, [(ENGRAM_TENSOR, [128, rows], GGML_FP8_128)])


class ShardContext:
    """The per-checkpoint values the per-key transform needs."""

    def __init__(self, src: Source):
        tc = src.tc
        assert tc["ple_layer_ids"][0] - 1 == 1
        kh, self.vh = tc["linear_num_key_heads"], tc["linear_num_value_heads"]
        assert self.vh // kh == 2 and kh == 16 and self.vh == 32
        self.v_perm = np.array([(h % kh) * (self.vh // kh) + (h // kh) for h in range(self.vh)], dtype=np.int64)
        self.engram_scale_f32 = np.float32(src.ple_meta["weight_scale_f32"])
        self.engram_scale_bytes = struct.pack("<f", float(self.engram_scale_f32))
        self.engram_shard_rows = int(src.ple_meta["shard_rows"])


def convert_keys(sf: SafeTensorsFile, keys: list[str], cx: ShardContext, want_model: bool, want_engram: bool,
                 emit_model, emit_engram, stats: dict) -> None:
    """The one HF -> GGUF transform: every output byte of one shard's keys, handed to emit_model / emit_engram as
    (gguf_name, data, sub_off). Conversion writes what it is handed; --check compares it with the file."""
    v_perm, vh = cx.v_perm, cx.vh
    engram_scale_f32, engram_scale_bytes, engram_shard_rows = cx.engram_scale_f32, cx.engram_scale_bytes, cx.engram_shard_rows
    # Track MTP fc_embedding/fc_hidden pair in shard 32
    mtp_fc: dict[str, np.ndarray] = {}
    for k in keys:
        # Skip metadata-only tensors already captured in ple_meta
        if (k.endswith("ple_embedding.layer_multipliers")
                or k.endswith("ple_embedding.ngram_heads_offsets")
                or k.endswith("ple_embedding.ngram_heads_vocab_sizes")
                or k.endswith("ngram_embedding.weight_scale")):
            continue

        # Skip scale_inv directly (handled with its paired .weight)
        if k.endswith(".weight_scale_inv"):
            continue

        # Top-level non-layer tensors
        if k == "model.language_model.embed_tokens.weight":
            if want_model:
                dt, _, arr = sf.read_array(k)
                assert dt == "BF16"
                stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
                emit_model("token_embd.weight", arr.tobytes())
            continue
        if k == "lm_head.weight":
            if want_model:
                dt, _, arr = sf.read_array(k)
                assert dt == "BF16"
                stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
                emit_model("output.weight", arr.tobytes())
            continue
        if k == "model.language_model.hyper_connection_mixer.hc_norm.weight":
            if want_model:
                dt, _, arr = sf.read_array(k)
                f32 = (bf16_u16_to_f32(arr) if dt == "BF16" else arr.astype(np.float32)) + np.float32(1.0)
                check_f32_finite(f32, k)
                emit_model("output_hc_norm.weight", np.ascontiguousarray(f32, dtype="<f4").tobytes())
            continue
        if k == "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight":
            if want_model:
                dt, _, arr = sf.read_array(k)
                assert dt == "BF16"
                stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
                emit_model("output_hc_down.weight", arr.tobytes())
            continue
        if k == "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight":
            if want_model:
                dt, _, arr = sf.read_array(k)
                assert dt == "BF16"
                stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
                emit_model("output_hc_up.weight", arr.tobytes())
            continue

        # MTP top-level tensors (layer 40 nextn.*)
        if k in ("mtp.fc_embedding.weight", "mtp.fc_hidden.weight"):
            if want_model:
                dt, _, arr = sf.read_array(k)
                assert dt == "BF16" and arr.shape == (2048, 2048)
                stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
                mtp_fc[k] = arr.copy()
                if len(mtp_fc) == 2:
                    eh = np.ascontiguousarray(
                        np.concatenate([mtp_fc["mtp.fc_embedding.weight"], mtp_fc["mtp.fc_hidden.weight"]], axis=1)
                    )
                    emit_model("blk.40.nextn.eh_proj.weight", eh.tobytes())
            continue
        if k == "mtp.pre_fc_norm_embedding.weight":
            if want_model:
                dt, _, arr = sf.read_array(k)
                f32 = (bf16_u16_to_f32(arr) if dt == "BF16" else arr.astype(np.float32)) + np.float32(1.0)
                check_f32_finite(f32, k)
                emit_model("blk.40.nextn.enorm.weight", np.ascontiguousarray(f32, dtype="<f4").tobytes())
            continue
        if k == "mtp.pre_fc_norm_hidden.weight":
            if want_model:
                dt, _, arr = sf.read_array(k)
                f32 = (bf16_u16_to_f32(arr) if dt == "BF16" else arr.astype(np.float32)) + np.float32(1.0)
                check_f32_finite(f32, k)
                emit_model("blk.40.nextn.hnorm.weight", np.ascontiguousarray(f32, dtype="<f4").tobytes())
            continue
        if k == "mtp.hyper_connection_mixer.hc_norm.weight":
            if want_model:
                dt, _, arr = sf.read_array(k)
                f32 = (bf16_u16_to_f32(arr) if dt == "BF16" else arr.astype(np.float32)) + np.float32(1.0)
                check_f32_finite(f32, k)
                emit_model("blk.40.nextn.hc_head_norm.weight", np.ascontiguousarray(f32, dtype="<f4").tobytes())
            continue
        if k == "mtp.hyper_connection_mixer.input_mix_weight_down.weight":
            if want_model:
                dt, _, arr = sf.read_array(k)
                assert dt == "BF16"
                stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
                emit_model("blk.40.nextn.hc_head_down.weight", arr.tobytes())
            continue
        if k == "mtp.hyper_connection_mixer.input_mix_weight_up.weight":
            if want_model:
                dt, _, arr = sf.read_array(k)
                assert dt == "BF16"
                stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
                emit_model("blk.40.nextn.hc_head_up.weight", arr.tobytes())
            continue

        # Layer tensors (0..39 backbone, or 40 inline MTP)
        ml = RE_LAYER.match(k)
        mm = RE_MTP_LAYER.match(k)
        if ml:
            l = int(ml.group(1))
            sub = ml.group(2)
        elif mm:
            l = 40
            sub = mm.group(1)
        else:
            raise KeyError(f"unmapped HF tensor key: {k}")

        # Engram shard
        mp = RE_PLE_SH.match(sub)
        if mp:
            if want_engram:
                s_id = int(mp.group(1))
                dt, shp, w_u8 = sf.read_array(k)
                assert dt == "F8_E4M3" and shp == [engram_shard_rows, 128], (k, dt, shp)
                assert not np.any((w_u8 & 0x7F) == 0x7F), f"{k}: E4M3 NaN"
                stats["max_fp8"] = max(stats["max_fp8"], float(engram_scale_f32) * 448.0)
                # Pack 132-byte FP8_128 rows: [4B scale, 128B E4M3]
                out = np.empty((engram_shard_rows, 132), dtype=np.uint8)
                out[:, :4] = np.frombuffer(engram_scale_bytes, dtype=np.uint8)
                out[:, 4:] = w_u8
                emit_engram(ENGRAM_TENSOR, out.tobytes(), s_id * engram_shard_rows * TYPE_BLOCK[GGML_FP8_128][1])
            continue

        if not want_model:
            continue

        # Routed experts (FP8_128)
        me = RE_EXP.match(sub)
        if me:
            e_id = int(me.group(1))
            proj = me.group(2)
            assert me.group(3) == "weight"
            dt, shp, w_u8 = sf.read_array(k)
            dts, shps, s_f32 = sf.read_array(k + "_scale_inv")
            assert dt == "F8_E4M3" and dts == "F32", (k, dt, dts)
            packed, mx = pack_fp8_128_2d(w_u8, s_f32)
            stats["max_fp8"] = max(stats["max_fp8"], mx)
            gname = f"blk.{l}.ffn_{proj}_exps.weight"
            emit_model(gname, packed, sub_off=e_id * len(packed))
            continue

        # Indexer QK split
        if sub == "self_attn.indexer.index_qk_proj.weight":
            dt, shp, arr = sf.read_array(k)
            assert dt == "BF16" and shp == [640, 2048], (k, dt, shp)
            stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
            emit_model(f"blk.{l}.indexer.q_proj.weight", np.ascontiguousarray(arr[:512]).tobytes())
            emit_model(f"blk.{l}.indexer.k_proj.weight", np.ascontiguousarray(arr[512:]).tobytes())
            continue

        # Zero-centered (+1.0f) norms -> F32
        plus1_norms = {
            "attn_hyper_connection.hc_norm.weight": f"blk.{l}.hc_attn_norm.weight",
            "mlp_hyper_connection.hc_norm.weight": f"blk.{l}.hc_ffn_norm.weight",
            "self_attn.q_norm.weight": f"blk.{l}.attn_q_norm.weight",
            "self_attn.k_norm.weight": f"blk.{l}.attn_k_norm.weight",
            "self_attn.indexer.q_layernorm.weight": f"blk.{l}.indexer.q_norm.weight",
            "self_attn.indexer.k_layernorm.weight": f"blk.{l}.indexer.k_norm.weight",
            "ple.norm_key.weight": f"blk.{l}.ple_norm_key.weight",
            "ple.norm_query.weight": f"blk.{l}.ple_norm_query.weight",
            "ple.norm_conv.weight": f"blk.{l}.ple_norm_conv.weight",
        }
        if sub in plus1_norms:
            dt, _, arr = sf.read_array(k)
            f32 = (bf16_u16_to_f32(arr) if dt == "BF16" else arr.astype(np.float32)) + np.float32(1.0)
            check_f32_finite(f32, k)
            emit_model(plus1_norms[sub], np.ascontiguousarray(f32, dtype="<f4").tobytes())
            continue

        # Direct (NO +1) norm: ssm_norm.weight
        if sub == "linear_attn.norm.weight":
            dt, _, arr = sf.read_array(k)
            f32 = bf16_u16_to_f32(arr) if dt == "BF16" else arr.astype(np.float32)
            check_f32_finite(f32, k)
            emit_model(f"blk.{l}.ssm_norm.weight", np.ascontiguousarray(f32, dtype="<f4").tobytes())
            continue

        # DeltaNet V-head permuted tensors
        if sub == "linear_attn.A_log":
            dt, _, arr = sf.read_array(k)
            f32 = bf16_u16_to_f32(arr) if dt == "BF16" else arr.astype(np.float32)
            out = -np.exp(f32[v_perm]).astype(np.float32)
            check_f32_finite(out, k)
            emit_model(f"blk.{l}.ssm_a", np.ascontiguousarray(out, dtype="<f4").tobytes())
            continue
        if sub == "linear_attn.dt_bias":
            dt, _, arr = sf.read_array(k)
            f32 = bf16_u16_to_f32(arr) if dt == "BF16" else arr.astype(np.float32)
            out = f32[v_perm]
            check_f32_finite(out, k)
            emit_model(f"blk.{l}.ssm_dt.bias", np.ascontiguousarray(out, dtype="<f4").tobytes())
            continue
        if sub == "linear_attn.conv1d.weight":
            dt, shp, arr = sf.read_array(k)
            assert shp == [8192, 1, 4], (k, shp)
            f32 = (bf16_u16_to_f32(arr) if dt == "BF16" else arr.astype(np.float32))[:, 0, :].copy()
            v_part = f32[4096:].reshape(vh, 128, 4)[v_perm].reshape(4096, 4)
            f32[4096:] = v_part
            check_f32_finite(f32, k)
            emit_model(f"blk.{l}.ssm_conv1d.weight", np.ascontiguousarray(f32, dtype="<f4").tobytes())
            continue
        if sub == "linear_attn.in_proj_a.weight":
            dt, shp, arr = sf.read_array(k)
            assert dt == "BF16" and shp == [32, 2048]
            stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
            out = np.ascontiguousarray(arr[v_perm])
            emit_model(f"blk.{l}.ssm_alpha.weight", out.tobytes())
            continue
        if sub == "linear_attn.in_proj_b.weight":
            dt, shp, arr = sf.read_array(k)
            assert dt == "BF16" and shp == [32, 2048]
            stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
            out = np.ascontiguousarray(arr[v_perm])
            emit_model(f"blk.{l}.ssm_beta.weight", out.tobytes())
            continue
        if sub == "linear_attn.in_proj_qkv.weight":
            dt, shp, arr = sf.read_array(k)
            assert dt == "BF16" and shp == [8192, 2048]
            stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
            out = arr.copy()
            out[4096:] = out[4096:].reshape(vh, 128, 2048)[v_perm].reshape(4096, 2048)
            emit_model(f"blk.{l}.attn_qkv.weight", np.ascontiguousarray(out).tobytes())
            continue
        if sub == "linear_attn.in_proj_z.weight":
            dt, shp, arr = sf.read_array(k)
            assert dt == "BF16" and shp == [4096, 2048]
            stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
            out = np.ascontiguousarray(arr.reshape(vh, 128, 2048)[v_perm].reshape(4096, 2048))
            emit_model(f"blk.{l}.attn_gate.weight", out.tobytes())
            continue
        if sub == "linear_attn.out_proj.weight":
            dt, shp, arr = sf.read_array(k)
            assert dt == "BF16" and shp == [2048, 4096]
            stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
            out = np.ascontiguousarray(arr.reshape(2048, vh, 128)[:, v_perm, :].reshape(2048, 4096))
            emit_model(f"blk.{l}.ssm_out.weight", out.tobytes())
            continue

        # Squeeze [1, 2048] -> [2048] F32
        if sub == "mlp.shared_expert_gate.weight":
            dt, shp, arr = sf.read_array(k)
            assert shp == [1, 2048]
            f32 = (bf16_u16_to_f32(arr) if dt == "BF16" else arr.astype(np.float32)).reshape(2048)
            check_f32_finite(f32, k)
            emit_model(f"blk.{l}.ffn_gate_inp_shexp.weight", np.ascontiguousarray(f32, dtype="<f4").tobytes())
            continue

        # PLE conv1d [8192, 1, 4] -> [8192, 4] BF16
        if sub == "ple.conv1d.weight":
            dt, shp, arr = sf.read_array(k)
            assert dt == "BF16" and shp == [8192, 1, 4]
            stats["max_bf16"] = max(stats["max_bf16"], check_bf16_finite(arr, k))
            emit_model(f"blk.{l}.ple_conv1d.weight", np.ascontiguousarray(arr[:, 0, :]).tobytes())
            continue

        # Direct verbatim BF16 matrices
        direct_bf16 = {
            "attn_hyper_connection.input_mix_weight_down.weight": f"blk.{l}.hc_attn_down.weight",
            "attn_hyper_connection.block_inject_weight.weight": f"blk.{l}.hc_attn_inject.weight",
            "attn_hyper_connection.input_mix_weight_up.weight": f"blk.{l}.hc_attn_up.weight",
            "mlp_hyper_connection.input_mix_weight_down.weight": f"blk.{l}.hc_ffn_down.weight",
            "mlp_hyper_connection.block_inject_weight.weight": f"blk.{l}.hc_ffn_inject.weight",
            "mlp_hyper_connection.input_mix_weight_up.weight": f"blk.{l}.hc_ffn_up.weight",
            "self_attn.q_proj.weight": f"blk.{l}.attn_q.weight",
            "self_attn.k_proj.weight": f"blk.{l}.attn_k.weight",
            "self_attn.v_proj.weight": f"blk.{l}.attn_v.weight",
            "self_attn.o_proj.weight": f"blk.{l}.attn_output.weight",
            "ple.key_proj.weight": f"blk.{l}.ple_key.weight",
            "ple.value_proj.weight": f"blk.{l}.ple_value.weight",
            "mlp.gate.weight": f"blk.{l}.ffn_gate_inp.weight",
            "mlp.shared_expert.gate_proj.weight": f"blk.{l}.ffn_gate_shexp.weight",
            "mlp.shared_expert.up_proj.weight": f"blk.{l}.ffn_up_shexp.weight",
            "mlp.shared_expert.down_proj.weight": f"blk.{l}.ffn_down_shexp.weight",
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
    """An output's resume state: valid only beside the .part it describes (a fresh .part starts from none)."""
    pp = progress_path(part)
    if created and os.path.exists(pp):
        os.remove(pp)
    if not os.path.exists(pp):
        return fresh
    prog = json.load(open(pp))
    assert set(prog) == set(fresh), f"{pp}: unexpected keys {sorted(prog)}"
    return prog


def save_progress(part: str, prog: dict) -> None:
    pp = progress_path(part)
    with open(pp + ".part", "w") as f:
        json.dump(prog, f)
    os.rename(pp + ".part", pp)


def run_convert(args: argparse.Namespace) -> None:
    os.makedirs(args.out_dir, exist_ok=True)
    src = Source(args)
    cx = ShardContext(src)
    engram_n_shards = int(src.ple_meta["n_shards"])
    print(f"[meta] engram: {engram_n_shards} shards x {cx.engram_shard_rows} rows, "
          f"scale={float(cx.engram_scale_f32):.10f}", file=sys.stderr, flush=True)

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

    mlay = elay = None
    mprog = {"done_shards": [], "written_model": {}, "max_bf16": 0.0, "max_fp8": 0.0}
    eprog = {"done_shards": [], "written_engram_shards": [], "max_fp8": 0.0}
    if do_model:
        assert args.vocab_from, "--vocab-from is required to write the model GGUF"
        mlay = model_layout(args, src)
        mprog = load_progress(model_part, init_gguf_file(model_part, mlay), mprog)
        print(f"[init] {model_part}: {len(mlay.plan)} tensors, {mlay.total / 1e9:.2f} GB ({mlay.total / (1 << 30):.2f} GiB), "
              f"{len(mprog['done_shards'])} shards done", file=sys.stderr, flush=True)
    if do_engram:
        elay = engram_layout(args, src)
        eprog = load_progress(engram_part, init_gguf_file(engram_part, elay), eprog)
        print(f"[init] {engram_part}: 1 tensor, {elay.total / 1e9:.2f} GB ({elay.total / (1 << 30):.2f} GiB), "
              f"{len(eprog['done_shards'])} shards done", file=sys.stderr, flush=True)

    model_done, engram_done = set(mprog["done_shards"]), set(eprog["done_shards"])
    written_model: dict[str, int] = dict(mprog["written_model"])  # gguf_name -> bytes written
    written_engram_shards: set[int] = set(eprog["written_engram_shards"])
    stats = {"max_bf16": float(mprog["max_bf16"]), "max_fp8": max(float(mprog["max_fp8"]), float(eprog["max_fp8"]))}
    engram_shard_bytes = cx.engram_shard_rows * TYPE_BLOCK[GGML_FP8_128][1]

    model_fd = os.open(model_part, os.O_RDWR) if do_model else -1
    engram_fd = os.open(engram_part, os.O_RDWR) if do_engram else -1
    tmp_dir = os.path.join(args.out_dir, ".tmp_shards")

    def write_model(name: str, data: bytes, sub_off: int = 0) -> None:
        abs_off, nb, _dims, _tt = mlay.tensors[name]
        assert sub_off + len(data) <= nb, f"{name}: write [{sub_off}:{sub_off + len(data)}] > {nb}"
        pwrite_all(model_fd, data, abs_off + sub_off)
        written_model[name] = written_model.get(name, 0) + len(data)

    def write_engram(name: str, data: bytes, sub_off: int = 0) -> None:
        abs_off, nb, _dims, _tt = elay.tensors[name]
        assert sub_off % engram_shard_bytes == 0 and len(data) == engram_shard_bytes and sub_off + len(data) <= nb
        pwrite_all(engram_fd, data, abs_off + sub_off)
        written_engram_shards.add(sub_off // engram_shard_bytes)

    try:
        shards = src.text_shards()
        for sh_idx, (sh, keys) in enumerate(shards.items(), 1):
            has_model, has_engram = shard_roles(keys)
            want_model = do_model and has_model and sh not in model_done
            want_engram = do_engram and has_engram and sh not in engram_done
            if not (want_model or want_engram):
                print(f"[shard {sh_idx:2d}/{len(shards)}] {sh}: nothing to write, skipped", file=sys.stderr, flush=True)
                continue
            sh_path, is_tmp = ensure_shard(sh, args.src, tmp_dir, args.repo, args.revision)
            t_proc = time.time()
            with SafeTensorsFile(sh_path) as sf:
                convert_keys(sf, keys, cx, want_model, want_engram, write_model, write_engram, stats)
            if want_model:
                os.fsync(model_fd)
                model_done.add(sh)
                save_progress(model_part, {"done_shards": sorted(model_done), "written_model": written_model,
                                           "max_bf16": stats["max_bf16"], "max_fp8": stats["max_fp8"]})
            if want_engram:
                os.fsync(engram_fd)
                engram_done.add(sh)
                save_progress(engram_part, {"done_shards": sorted(engram_done),
                                            "written_engram_shards": sorted(written_engram_shards),
                                            "max_fp8": stats["max_fp8"]})
            if args.delete_source and is_tmp:
                cleanup_temp_shard(tmp_dir, sh)
            print(f"[shard {sh_idx:2d}/{len(shards)}] {sh}: processed in {time.time() - t_proc:.1f}s "
                  f"(max_bf16={stats['max_bf16']:.3f}, max_fp8={stats['max_fp8']:.3f})", file=sys.stderr, flush=True)
    finally:
        if model_fd >= 0:
            os.close(model_fd)
        if engram_fd >= 0:
            os.close(engram_fd)

    # every byte of every tensor written before a .part becomes its final name
    if do_model:
        missing = [(nm, nb, written_model.get(nm, 0)) for nm, (_, nb, _, _) in mlay.tensors.items()
                   if written_model.get(nm, 0) != nb]
        assert not missing, f"incomplete model tensors ({len(missing)}): {missing[:5]}"
        os.rename(model_part, model_final)
        os.remove(progress_path(model_part))
        print(f"[ok] wrote {model_final} ({len(mlay.tensors)} tensors, max_bf16={stats['max_bf16']:.4f}, "
              f"max_fp8={stats['max_fp8']:.4f})", file=sys.stderr, flush=True)
    if do_engram:
        assert written_engram_shards == set(range(engram_n_shards)), \
            f"engram shards written {len(written_engram_shards)} != {engram_n_shards}"
        os.rename(engram_part, engram_final)
        os.remove(progress_path(engram_part))
        print(f"[ok] wrote {engram_final} ({engram_n_shards} shards, FP8_128)", file=sys.stderr, flush=True)
    if os.path.isdir(tmp_dir) and not os.listdir(tmp_dir):
        os.rmdir(tmp_dir)


def open_gguf_index(path: str) -> tuple[dict, dict[str, tuple[int, list[int], int]]]:
    """(kvs, {name: (abs_off, dims, ttype)} in the file's tensor order)."""
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", f"{path}: not GGUF"
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        assert ver == 3

        def rstr() -> str:
            n, = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def rval(t: int):
            fmts = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
            if t == GGUF_T_STRING:
                return rstr()
            if t == GGUF_T_ARRAY:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if cnt > 64:
                    for _ in range(cnt):
                        rval(et)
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
    """Compares the bytes conversion would write with one output file, recording which bytes of which tensor were
    compared so the check can require every byte of every tensor exactly once."""

    def __init__(self, path: str):
        self.path = path
        self.kvs, self.index = open_gguf_index(path)
        self.fd = os.open(path, os.O_RDONLY)
        self.spans: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.compared = 0

    def close(self) -> None:
        os.close(self.fd)

    def read(self, off: int, n: int) -> bytes:
        data = os.pread(self.fd, n, off)
        assert len(data) == n, f"{self.path}: short read at {off}"
        return data

    def emit(self, name: str, data: bytes, sub_off: int = 0) -> None:
        assert name in self.index, f"{self.path}: no tensor {name}"
        off, dims, tt = self.index[name]
        assert sub_off + len(data) <= tensor_nbytes(dims, tt), f"{name}: [{sub_off}:{sub_off + len(data)}] past its end"
        got = self.read(off + sub_off, len(data))
        if got != data:
            a, b = np.frombuffer(got, dtype=np.uint8), np.frombuffer(data, dtype=np.uint8)
            at = int(np.flatnonzero(a != b)[0])
            raise AssertionError(f"{self.path}: {name} byte {sub_off + at} is {a[at]:#04x}, conversion writes {b[at]:#04x}")
        self.spans[name].append((sub_off, len(data)))
        self.compared += len(data)

    def uncovered(self, names) -> list[str]:
        """Of `names`, those whose bytes were not each compared exactly once."""
        bad = []
        for nm in names:
            off, dims, tt = self.index[nm]
            at = 0
            for s, n in sorted(self.spans.get(nm, [])):
                if s != at:
                    break
                at += n
            if at != tensor_nbytes(dims, tt) or sum(n for _, n in self.spans.get(nm, [])) != at:
                bad.append(nm)
        return bad

    def assert_complete(self) -> None:
        bad = self.uncovered(self.index)
        assert not bad, f"{self.path}: {len(bad)} tensors not compared exactly once in full (first: {bad[:5]})"


def check_header(chk: FileChecker, lay: Layout | None, plan: list[tuple[str, list[int], int]]) -> str:
    """The file's tensor list against the plan, and its whole header against conversion's when `lay` is known."""
    got = [(nm, dims, tt) for nm, (_, dims, tt) in chk.index.items()]
    assert got == [(nm, list(d), tt) for nm, d, tt in plan], f"{chk.path}: tensor list differs from the plan"
    size = os.path.getsize(chk.path)
    if lay is None:
        last, (off, dims, tt) = next(reversed(chk.index.items()))
        assert size == align_up(off + tensor_nbytes(dims, tt)), f"{chk.path}: size {size} disagrees with its tensors"
        return f"tensor list = plan ({len(plan)})"
    assert size == lay.total, f"{chk.path}: size {size} != {lay.total}"
    assert chk.read(0, len(lay.header)) == lay.header, f"{chk.path}: header differs from conversion's"
    return f"header + tensor list identical ({len(plan)} tensors, {len(lay.header)} header bytes)"


def spot_checks(src: Source, model: FileChecker | None, engram: FileChecker | None) -> int:
    """Independent of convert_keys: decode the file's values and the checkpoint's, compare bits. Returns the count."""
    v_perm = ShardContext(src).v_perm
    n = 0

    def gg(chk: FileChecker, name: str, sub_off: int = 0, nbytes: int | None = None) -> bytes:
        off, dims, tt = chk.index[name]
        return chk.read(off + sub_off, tensor_nbytes(dims, tt) if nbytes is None else nbytes)

    if model:
        for gname, hkey, plus1 in [
            ("output_hc_norm.weight", "model.language_model.hyper_connection_mixer.hc_norm.weight", True),
            ("blk.0.hc_attn_norm.weight", "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight", True),
            ("blk.0.ssm_norm.weight", "model.language_model.layers.0.linear_attn.norm.weight", False),
            ("blk.3.attn_q_norm.weight", "model.language_model.layers.3.self_attn.q_norm.weight", True),
            ("blk.40.nextn.enorm.weight", "mtp.pre_fc_norm_embedding.weight", True),
        ]:
            dt, _, raw = src.read_tensor(hkey)
            ref = bf16_u16_to_f32(np.frombuffer(raw, dtype=np.uint16)) if dt == "BF16" else np.frombuffer(raw, dtype=np.float32)
            if plus1:
                ref = ref + np.float32(1.0)
            got = np.frombuffer(gg(model, gname), dtype=np.float32)
            assert np.array_equal(ref.view(np.uint32), got.view(np.uint32)), f"{gname} bit mismatch"
            n += 1

        for l in (0, 38):
            dt_a, _, raw_a = src.read_tensor(f"model.language_model.layers.{l}.linear_attn.A_log")
            a_f32 = bf16_u16_to_f32(np.frombuffer(raw_a, dtype=np.uint16)) if dt_a == "BF16" else np.frombuffer(raw_a, dtype=np.float32)
            ref_a = -np.exp(a_f32[v_perm]).astype(np.float32)
            got_a = np.frombuffer(gg(model, f"blk.{l}.ssm_a"), dtype=np.float32)
            assert np.array_equal(ref_a.view(np.uint32), got_a.view(np.uint32)), f"blk.{l}.ssm_a mismatch"
            _, _, raw_b = src.read_tensor(f"model.language_model.layers.{l}.linear_attn.in_proj_b.weight")
            ref_b = np.frombuffer(raw_b, dtype=np.uint16).reshape(32, 2048)[v_perm]
            got_b = np.frombuffer(gg(model, f"blk.{l}.ssm_beta.weight"), dtype=np.uint16).reshape(32, 2048)
            assert np.array_equal(ref_b, got_b), f"blk.{l}.ssm_beta mismatch"
            _, _, raw_o = src.read_tensor(f"model.language_model.layers.{l}.linear_attn.out_proj.weight")
            ref_o = np.frombuffer(raw_o, dtype=np.uint16).reshape(2048, 32, 128)[:, v_perm, :].reshape(2048, 4096)
            got_o = np.frombuffer(gg(model, f"blk.{l}.ssm_out.weight"), dtype=np.uint16).reshape(2048, 4096)
            assert np.array_equal(ref_o, got_o), f"blk.{l}.ssm_out mismatch"
            n += 3

        _, _, raw_iqk = src.read_tensor("model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight")
        arr_iqk = np.frombuffer(raw_iqk, dtype=np.uint16).reshape(640, 2048)
        assert np.array_equal(arr_iqk[:512], np.frombuffer(gg(model, "blk.3.indexer.q_proj.weight"), dtype=np.uint16).reshape(512, 2048))
        assert np.array_equal(arr_iqk[512:], np.frombuffer(gg(model, "blk.3.indexer.k_proj.weight"), dtype=np.uint16).reshape(128, 2048))
        _, _, raw_fe = src.read_tensor("mtp.fc_embedding.weight")
        _, _, raw_fh = src.read_tensor("mtp.fc_hidden.weight")
        ref_eh = np.concatenate([np.frombuffer(raw_fe, dtype=np.uint16).reshape(2048, 2048),
                                 np.frombuffer(raw_fh, dtype=np.uint16).reshape(2048, 2048)], axis=1)
        got_eh = np.frombuffer(gg(model, "blk.40.nextn.eh_proj.weight"), dtype=np.uint16).reshape(2048, 4096)
        assert np.array_equal(ref_eh, got_eh), "blk.40.nextn.eh_proj mismatch"
        n += 3

        for l, e, proj in [(0, 0, "gate"), (0, 255, "down"), (19, 73, "up"), (39, 128, "down"), (40, 42, "gate")]:
            pfx = "mtp.layers.0" if l == 40 else f"model.language_model.layers.{l}"
            wk = f"{pfx}.mlp.experts.{e}.{proj}_proj.weight"
            _, shp, raw_w = src.read_tensor(wk)
            _, shps, raw_s = src.read_tensor(wk + "_scale_inv")
            w_u8 = np.frombuffer(raw_w, dtype=np.uint8).reshape(shp)
            s_f32 = np.frombuffer(raw_s, dtype=np.float32).reshape(shps)
            ref_f32 = e4m3_u8_to_f32(w_u8) * np.repeat(np.repeat(s_f32, 128, axis=0), 128, axis=1)
            ebytes = (shp[0] * shp[1] // 128) * 132
            got_raw = np.frombuffer(gg(model, f"blk.{l}.ffn_{proj}_exps.weight", e * ebytes, ebytes),
                                    dtype=np.uint8).reshape(shp[0], shp[1] // 128, 132)
            got_s = np.ascontiguousarray(got_raw[:, :, :4]).view(np.float32)
            got_f32 = (e4m3_u8_to_f32(got_raw[:, :, 4:]) * got_s).reshape(shp)
            assert np.array_equal(ref_f32.view(np.uint32), got_f32.view(np.uint32)), f"blk.{l} e={e} {proj} FP8_128 mismatch"
            n += 1

    if engram:
        s_engram = np.float32(src.ple_meta["weight_scale_f32"])
        sh_rows = int(src.ple_meta["shard_rows"])
        for s_id, r_local in [(0, 0), (0, 12345), (63, 500000), (127, sh_rows - 1)]:
            key = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{s_id}.weight"
            ref_row = e4m3_u8_to_f32(np.frombuffer(src.read_range(key, r_local * 128, 128), dtype=np.uint8)) * s_engram
            got_raw = np.frombuffer(gg(engram, ENGRAM_TENSOR, (s_id * sh_rows + r_local) * 132, 132), dtype=np.uint8)
            got_row = e4m3_u8_to_f32(got_raw[4:]) * np.frombuffer(got_raw[:4], dtype=np.float32)[0]
            assert np.array_equal(ref_row.view(np.uint32), got_row.view(np.uint32)), f"engram shard {s_id} row {r_local} mismatch"
            n += 1
    return n


def check_shard(src: Source, cx: ShardContext, sh: str, keys: list[str], model: FileChecker | None,
                engram: FileChecker | None, tmp_dir: str) -> None:
    """Re-run conversion of one shard, comparing every byte it would write with the files."""
    has_model, has_engram = shard_roles(keys)
    want_model, want_engram = bool(model) and has_model, bool(engram) and has_engram
    if not (want_model or want_engram):
        return
    sh_path, is_tmp = ensure_shard(sh, src.args.src, tmp_dir, src.args.repo, src.args.revision)
    try:
        with SafeTensorsFile(sh_path) as sf:
            convert_keys(sf, keys, cx, want_model, want_engram, model.emit if model else None,
                         engram.emit if engram else None, {"max_bf16": 0.0, "max_fp8": 0.0})
    finally:
        if is_tmp:
            cleanup_temp_shard(tmp_dir, sh)


def run_check(args: argparse.Namespace) -> None:
    """Verify the outputs against the checkpoint: every byte of every tensor against a fresh conversion of every
    shard (one transform, convert_keys), the tensor list against the plan and, with --vocab-from, the whole header;
    then independent decode spot checks of the mapping (permutations, splits, +1 norms, FP8_128 values)."""
    src = Source(args)
    cx = ShardContext(src)
    model = FileChecker(os.path.join(args.out_dir, MODEL_FILENAME)) if not args.engram_only else None
    engram = FileChecker(os.path.join(args.out_dir, ENGRAM_FILENAME)) if not args.model_only else None
    tmp_dir = os.path.join(args.out_dir, ".check_shards")
    said = []
    try:
        if model:
            lay = model_layout(args, src) if args.vocab_from else None
            said.append(f"model {check_header(model, lay, build_model_plan(src.tc))}")
        if engram:
            elay = engram_layout(args, src)
            said.append(f"engram {check_header(engram, elay, elay.plan)}")
        shards = src.text_shards()
        for i, (sh, keys) in enumerate(shards.items(), 1):
            t0 = time.time()
            check_shard(src, cx, sh, keys, model, engram, tmp_dir)
            print(f"[check {i:2d}/{len(shards)}] {sh}: {time.time() - t0:.1f}s", file=sys.stderr, flush=True)
        for chk in (model, engram):
            if chk:
                chk.assert_complete()
                said.append(f"every byte of {os.path.basename(chk.path)}'s {len(chk.index)} tensors "
                            f"({chk.compared / 1e9:.2f} GB) matches a fresh conversion")
        said.append(f"{spot_checks(src, model, engram)} independent decode spot checks match the checkpoint")
    finally:
        for chk in (model, engram):
            if chk:
                chk.close()
        if os.path.isdir(tmp_dir) and not os.listdir(tmp_dir):
            os.rmdir(tmp_dir)
    print("[check] passed: " + "; ".join(said), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert Qwen/Qwen4-35B-A3B-FP8 losslessly to osmos GGUF + FP8_128 Engram")
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--revision", default=DEFAULT_REV)
    ap.add_argument("--src", default=None, help="optional local HF checkpoint dir (else stream per-shard via hf download)")
    ap.add_argument("--vocab-from", default="", help="existing Qwen4 GGUF to copy verified tokenizer.ggml.* from "
                                                     "(with --check: also compare the model's whole header)")
    ap.add_argument("--out-dir", required=True, help="output directory for Qwen4-35B-A3B-FP8.gguf and engram")
    ap.add_argument("--delete-source", action="store_true", help="delete each downloaded HF shard immediately after writing")
    ap.add_argument("--model-only", action="store_true")
    ap.add_argument("--engram-only", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="verify the outputs: every tensor byte against a fresh conversion of every shard, plus "
                         "independent decode spot checks (downloads each shard not in --src, then deletes it)")
    args = ap.parse_args()
    assert not (args.model_only and args.engram_only), "--model-only and --engram-only exclude each other"
    if args.check:
        run_check(args)
    else:
        run_convert(args)


if __name__ == "__main__":
    main()
