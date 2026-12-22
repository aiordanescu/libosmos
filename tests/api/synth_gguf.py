"""Minimal hermetic GGUF v3 generator for osmos-api tests (zero external model shards required).

Produces tiny (~25 KB) valid GGUF v3 files with byte-level GPT-2 BPE vocabularies, dialect special tokens,
and optional minimal tensors so osmos-api's tokenizer, dialect, vision, quant-report, and HTTP tests run
without multi-gigabyte local weight shards.
"""
import os
import struct

GGUF_UINT32 = 4
GGUF_INT32 = 5
GGUF_STRING = 8
GGUF_ARRAY = 9

QTYPE_F32 = 0
QTYPE_Q8_0 = 8
QTYPE_IQ4_NL = 20


def _gpt2_byte_tokens():
    out = []
    nxt = 256
    for b in range(256):
        direct = (33 <= b <= 126) or (161 <= b <= 172) or (174 <= b <= 255)
        cp = b if direct else nxt
        if not direct:
            nxt += 1
        out.append(chr(cp))
    return out


def _pstr(s):
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def write_synth_gguf(path, arch, pre, specials, extra_kvs=None, tensors=None, file_type=None):
    """Write a minimal GGUF v3 file with a valid byte-level BPE tokenizer and optional tensors."""
    tokens = _gpt2_byte_tokens() + ["ab"] + list(specials)
    types = [1] * 257 + [3] * len(specials)  # NORMAL=1, CONTROL=3
    merges = ["a b"]

    kvs = [
        ("general.architecture", GGUF_STRING, arch),
        ("tokenizer.ggml.model", GGUF_STRING, "gpt2"),
        ("tokenizer.ggml.pre", GGUF_STRING, pre),
        ("tokenizer.ggml.tokens", (GGUF_ARRAY, GGUF_STRING), tokens),
        ("tokenizer.ggml.token_type", (GGUF_ARRAY, GGUF_INT32), types),
        ("tokenizer.ggml.merges", (GGUF_ARRAY, GGUF_STRING), merges),
    ]
    if file_type is not None:
        kvs.append(("general.file_type", GGUF_UINT32, file_type))
    if extra_kvs:
        kvs.extend(extra_kvs)

    tensors = list(tensors or [])
    buf = bytearray()
    buf += b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for k, ty, val in kvs:
        buf += _pstr(k)
        if isinstance(ty, tuple):
            _, ety = ty
            buf += struct.pack("<IIQ", GGUF_ARRAY, ety, len(val))
            if ety == GGUF_STRING:
                for x in val:
                    buf += _pstr(x)
            elif ety == GGUF_INT32:
                for x in val:
                    buf += struct.pack("<i", x)
            else:
                raise ValueError(f"unsupported array elem type {ety}")
        elif ty == GGUF_STRING:
            buf += struct.pack("<I", GGUF_STRING) + _pstr(val)
        elif ty == GGUF_UINT32:
            buf += struct.pack("<II", GGUF_UINT32, val)
        else:
            raise ValueError(f"unsupported kv type {ty}")

    data = bytearray()
    for name, dims, qtype, raw in tensors:
        buf += _pstr(name) + struct.pack("<I", len(dims))
        for d in dims:
            buf += struct.pack("<Q", d)
        buf += struct.pack("<IQ", qtype, len(data))
        data += raw
        pad = (-len(data)) % 32
        if pad:
            data += b"\0" * pad

    pad = (-len(buf)) % 32
    if pad:
        buf += b"\0" * pad
    buf += data

    with open(path, "wb") as f:
        f.write(buf)
    return path


DS4_SPECIALS = [
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<｜System｜>",
    "<｜latest_reminder｜>",
    "<｜deepseek_image｜>",
    "<think>",
    "</think>",
    "<｜DSML｜ calls>",
    "</｜DSML｜ calls>",
    "<｜DSML｜ invoke",
    "</｜DSML｜ invoke>",
    "<｜DSML｜ parameter",
    "</｜DSML｜ parameter>",
]

QWEN38_SPECIALS = [
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
    "<|image_pad|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|video_pad|>",
]

HY4_TAG = "opensource"
HY4_TEMPLATE = (
    "{%- set HYTK = ':" + HY4_TAG + "' -%}"
    "{%- if reasoning_effort not in ['no_think', 'high', 'max'] -%}{%- endif -%}"
)
HY4_SPECIALS = [
    f"<｜hy_start:{HY4_TAG}｜>",
    f"<｜hy_middle:{HY4_TAG}｜>",
    f"<｜hy_end:{HY4_TAG}｜>",
    f"<｜reasoning_mode:{HY4_TAG}｜>",
    f"<think:{HY4_TAG}>",
    f"</think:{HY4_TAG}>",
    f"<tool_calls:{HY4_TAG}>",
    f"</tool_calls:{HY4_TAG}>",
    f"<tool_call:{HY4_TAG}>",
    f"</tool_call:{HY4_TAG}>",
    f"<arg_key:{HY4_TAG}>",
    f"</arg_key:{HY4_TAG}>",
    f"<arg_value:{HY4_TAG}>",
    f"</arg_value:{HY4_TAG}>",
    f"<tool_response:{HY4_TAG}>",
    f"</tool_response:{HY4_TAG}>",
    "<｜hy_place▁holder▁no▁2｜>",
]

LFM3_SPECIALS = [
    "<|startoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<think>",
    "</think>",
    "<tool_call>",
    "</tool_call>",
    "<tool_response>",
    "</tool_response>",
]

M5_SPECIALS = [
    "<unk>",
    "<s>",
    "</s>",
    "[INST]",
    "[/INST]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
    "[TOOL_CALLS]",
    "[IMG]",
    "[IMG_BREAK]",
    "[IMG_END]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[MODEL_SETTINGS]",
    "[/MODEL_SETTINGS]",
    "[ARGS]",
    "[CALL_ID]",
    "[TOOL_CONTENT]",
    "[THINK]",
    "[/THINK]",
]


def ensure_ds4_whole(dirpath):
    p = os.path.join(dirpath, "synth-ds4-whole.gguf")
    if not os.path.exists(p):
        tensors = [
            ("blk.0.attn_norm.weight", [64], QTYPE_F32, b"\0" * (64 * 4)),
            ("blk.0.attn_q.weight", [64, 64], QTYPE_Q8_0, b"\0" * ((64 * 64 // 32) * 34)),
            ("per_layer_token_embd.weight", [64, 4], QTYPE_IQ4_NL, b"\0" * ((64 * 4 // 32) * 18)),
        ]
        write_synth_gguf(p, "deepseek41", "deepseek-v3", DS4_SPECIALS, tensors=tensors, file_type=7)
    return p


def ensure_ds4_shard1(dirpath):
    p = os.path.join(dirpath, "synth-ds4-00001-of-00002.gguf")
    if not os.path.exists(p):
        write_synth_gguf(p, "deepseek41", "deepseek-v3", DS4_SPECIALS, file_type=7)
    return p


def ensure_qwen38(dirpath):
    p = os.path.join(dirpath, "synth-qwen38.gguf")
    if not os.path.exists(p):
        write_synth_gguf(p, "qwen4exp", "qwen35", QWEN38_SPECIALS)
    return p


def ensure_hy4(dirpath):
    p = os.path.join(dirpath, "synth-hy4.gguf")
    if not os.path.exists(p):
        write_synth_gguf(
            p, "hy_v4_flash", "deepseek-v3", HY4_SPECIALS,
            extra_kvs=[("tokenizer.chat_template", GGUF_STRING, HY4_TEMPLATE)],
        )
    return p


def ensure_lfm3_q8(dirpath):
    p = os.path.join(dirpath, "synth-lfm3-q8.gguf")
    if not os.path.exists(p):
        tensors = [
            ("blk.0.attn_norm.weight", [64], QTYPE_F32, b"\0" * (64 * 4)),
            ("blk.0.attn_q.weight", [64, 64], QTYPE_Q8_0, b"\0" * ((64 * 64 // 32) * 34)),
        ]
        write_synth_gguf(p, "lfm3", "lfm2", LFM3_SPECIALS, tensors=tensors, file_type=7)
    return p


def ensure_m5(dirpath):
    p = os.path.join(dirpath, "synth-m5.gguf")
    if not os.path.exists(p):
        write_synth_gguf(
            p, "mistral5", "tekken-num3", M5_SPECIALS,
            extra_kvs=[
                ("tokenizer.ggml.bos_token_id", GGUF_UINT32, 258),
                ("tokenizer.ggml.eos_token_id", GGUF_UINT32, 259),
            ],
        )
    return p
