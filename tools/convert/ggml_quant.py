"""ggml_quant.py - rows of floats in a ggml type, by ggml's own reference quantizer (libggml-base.so through ctypes): the
K-quants gguf-py reads and cannot write.

    GGML_LIB=<libggml-base.so>
"""
from concurrent.futures import ThreadPoolExecutor
import ctypes
import os

import numpy as np

from qtypes import NAMES, SIZES

_LIB = None
_INITED = set()


def load():
    global _LIB
    if _LIB is not None:
        return _LIB
    path = os.environ.get("GGML_LIB", os.path.expanduser("~/Projects/llama.cpp/build-hip/bin/libggml-base.so"))
    if not os.path.exists(path):
        raise FileNotFoundError(f"libggml-base.so not found at {path} (set GGML_LIB to your llama.cpp libggml-base.so)")
    lib = ctypes.CDLL(path)
    lib.ggml_quantize_chunk.restype = ctypes.c_size_t
    lib.ggml_quantize_chunk.argtypes = [
        ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p,
    ]
    lib.ggml_row_size.restype = ctypes.c_size_t
    lib.ggml_row_size.argtypes = [ctypes.c_int, ctypes.c_int64]
    if hasattr(lib, "ggml_quantize_init"):
        lib.ggml_quantize_init.argtypes = [ctypes.c_int]
    _LIB = lib
    return lib


def quantize(ty, rows, cols, read_rows):
    """[rows, cols] in ggml type ty, no importance matrix: read_rows(r0, r1) its rows as float32, a slice at a time"""
    per, size = SIZES[ty]
    if cols % per != 0:
        raise ValueError(f"{NAMES[ty]} cols={cols} not divisible by {per}")
    lib = load()
    if ty not in _INITED and hasattr(lib, "ggml_quantize_init"):
        lib.ggml_quantize_init(ty)
        _INITED.add(ty)
    row_bytes = int(lib.ggml_row_size(ty, cols))
    if row_bytes != cols // per * size:
        raise RuntimeError(f"unexpected ggml {NAMES[ty]} row_size {row_bytes} for cols={cols}")
    out = bytearray(rows * row_bytes)

    def _run_slice(r0, r1):
        nr = r1 - r0
        w = np.ascontiguousarray(read_rows(r0, r1), dtype="<f4")
        buf = ctypes.create_string_buffer(nr * row_bytes)
        wrote = int(lib.ggml_quantize_chunk(ty, w.ctypes.data, buf, 0, nr, cols, None))
        if wrote != nr * row_bytes:
            raise RuntimeError(f"ggml_quantize_chunk({NAMES[ty]}) wrote {wrote} != {nr * row_bytes}")
        return r0, r1, buf.raw

    workers = min(16, max(1, os.cpu_count() or 1))
    if rows <= 256 or workers == 1:
        return _run_slice(0, rows)[2]
    slice_rows = max(64, min(1024, (rows + workers - 1) // workers))
    ranges = [(r0, min(r0 + slice_rows, rows)) for r0 in range(0, rows, slice_rows)]
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for r0, r1, raw in ex.map(lambda ab: _run_slice(*ab), ranges):
            out[r0 * row_bytes:r1 * row_bytes] = raw
    return bytes(out)
