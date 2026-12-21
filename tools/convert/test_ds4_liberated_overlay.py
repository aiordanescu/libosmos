#!/usr/bin/env python3
"""test_ds4_liberated_overlay.py - ds4_liberated_overlay.py on a made-up pack: one block's three edited matrices, a
stock overlay that holds one of them and a tensor of its own, the adapter -u'W of the FP8 originals. the overlay: the
stock's order then the new ones, the types the stock setup runs, the direction's component flipped (2.0) or gone (1.0),
every other tensor's bytes the stock's. refused, nothing written: an adapter of other weights, a site without its pair,
an original not given, a matrix the adapter does not edit, a stock tensor the pack lacks.

    PYTHONPATH=<llama.cpp>/gguf-py [GGML_LIB=<libggml-base.so>] python tools/convert/test_ds4_liberated_overlay.py

without GGML_LIB the rounding is gguf-py's Q8_0 (every type Q8_0); with it, also Q5_K and Q6_K by ggml's.
"""
import hashlib
import json
import os
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
from gguf import GGMLQuantizationType as T, quants

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds4_liberated_overlay as L  # noqa: E402
import ds4_ref_dense as R  # noqa: E402
import gguf_assemble as A  # noqa: E402

Q5_K, Q8_0, Q6_K = 13, 8, 14
SITES = {"blk.1.attn_output_b.weight": ("layers.1.attn.wo_b.weight", 64, 256),
         "blk.1.ffn_down_shexp.weight": ("layers.1.ffn.shared_experts.w2.weight", 64, 512),
         "blk.1.engram_kv.weight": ("layers.1.engram.wkv.weight", 96, 256)}
ATTN, SHEXP, ENGRAM = SITES
KV = "blk.1.attn_kv.weight"  # the stock overlay's own, never edited


def gguf(path, kv, tensors):
    """a GGUF v3 at alignment 32: kv [(key, its type, the value's bytes)], tensors [(name, ne, type, bytes)]"""
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv))
    head += b"".join(A.s(k) + struct.pack("<I", t) + v for k, t, v in kv)
    data = b""
    for name, ne, ty, raw in tensors:
        head += A.s(name) + struct.pack("<I", len(ne)) + struct.pack(f"<{len(ne)}Q", *ne)
        head += struct.pack("<IQ", ty, len(data))
        data += raw + b"\0" * (-len(raw) % 32)
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32) + data)


def gguf_py_q8(ty, rows, cols, read_rows):
    assert ty == Q8_0
    return quants.quantize(read_rows(0, rows), T.Q8_0).tobytes()


class Overlay(unittest.TestCase):
    types = {ATTN: Q8_0, SHEXP: Q8_0, ENGRAM: Q8_0}  # what the stock setup runs: ATTN by its overlay
    pack_attn = Q8_0

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d, rng = tmp.name, np.random.default_rng(1214)
        if self.pack_attn == Q8_0:
            p = mock.patch.object(L.ggml_quant, "quantize", gguf_py_q8)
            p.start()
            self.addCleanup(p.stop)
        self.path = lambda n: os.path.join(self.d, n)
        st, self.pairs, self.w = {}, {}, {}
        for g, (k, rows, cols) in SITES.items():
            u = rng.standard_normal(rows)
            u = (u / np.linalg.norm(u)).astype(np.float32)
            codes = (rng.integers(40, 64, (rows, cols)) | (rng.integers(0, 2, (rows, cols)) << 7)).astype(np.uint8)
            codes[u > 0] &= 0x7F  # rows that lean one way: a component along u worth removing
            scale = rng.integers(118, 121, (rows // 32, cols // 32)).astype(np.uint8)
            st[k] = ("F8_E4M3", codes)
            st[k[:-len("weight")] + "scale"] = ("F8_E8M0", scale)
            w = R.E4[codes] * np.exp2(np.kron(scale.astype(np.float32) - 127, np.ones((32, 32), np.float32)))
            self.w[g], self.pairs[g] = w.astype(np.float32), (-(u @ w).astype(np.float32), u)
        self.originals(st)
        raw = lambda ty, rows, cols: rng.integers(0, 256, rows * cols // A.TYPES[ty][0] * A.TYPES[ty][1],  # noqa: E731
                                                  np.uint8).tobytes()
        pack = [(g, (c, r), self.pack_attn if g == ATTN else self.types[g],
                 raw(self.pack_attn if g == ATTN else self.types[g], r, c)) for g, (_, r, c) in SITES.items()]
        pack.append((KV, (256, 32), Q8_0, raw(Q8_0, 32, 256)))
        gguf(self.path("m-00001-of-00002.gguf"), [], pack[:2])
        gguf(self.path("m-00002-of-00002.gguf"), [], pack[2:])
        self.kv_raw = raw(Q5_K, 32, 256)
        self.stock = [(KV, (256, 32), Q5_K, self.kv_raw), (ATTN, (256, 64), self.types[ATTN], raw(self.types[ATTN], 64, 256))]
        self.write_stock()
        self.write_adapter()

    def originals(self, st):
        head, data = {}, b""
        for k, (dtype, a) in st.items():
            head[k] = {"dtype": dtype, "shape": list(a.shape), "data_offsets": [len(data), len(data) + a.nbytes]}
            data += a.tobytes()
        h = json.dumps(head).encode()
        with open(self.path("o.safetensors"), "wb") as f:
            f.write(struct.pack("<Q", len(h)) + h + data)

    def write_stock(self):
        gguf(self.path("stock.gguf"), [("general.alignment", 4, struct.pack("<I", 32))], self.stock)

    def write_adapter(self, skip=()):
        ts = [("blk.1.ffn_down_exps.weight.lora_a", (512, 1, 2), 0, b"\1" * 4096),
              ("blk.1.ffn_down_exps.weight.lora_b", (1, 64, 2), 0, b"\1" * 512)]
        for g, (a, b) in self.pairs.items():
            ts += [(g + ".lora_a", (len(a), 1), 0, a.tobytes()), (g + ".lora_b", (1, len(b)), 0, b.tobytes())]
        gguf(self.path("lora.gguf"), [("adapter.lora_alpha", 6, struct.pack("<f", 1.0))], [t for t in ts if t[0] not in skip])

    def build(self, scale):
        L.build(self.path("m-00001-of-00002.gguf"), self.path("stock.gguf"), self.path("lora.gguf"),
                [self.path("o.safetensors")], scale, self.path("out.gguf"), log=lambda *_: None)
        got = {t[0]: t for t in A.read_shard(self.path("out.gguf"))[4]}
        with open(self.path("out.gguf"), "rb") as f:
            blob = f.read()
        with open(self.path("out.gguf.json")) as f:
            return got, {n: blob[t[3]:t[3] + t[4]] for n, t in got.items()}, json.load(f)

    def test_edits_land_and_the_rest_is_the_stocks(self):
        for scale, kept in ((2.0, -1.0), (1.0, 0.0), (0.0, 1.0)):
            got, raw, rec = self.build(scale)
            self.assertEqual(list(got), [KV, ATTN, ENGRAM, SHEXP])
            self.assertEqual(raw[KV], self.kv_raw)
            for g, (_, rows, cols) in SITES.items():
                self.assertEqual((got[g][1], got[g][2]), ((cols, rows), self.types[g]))
                a, u = self.pairs[g]
                q = quants.dequantize(np.frombuffer(raw[g], np.uint8).reshape(rows, -1), T(self.types[g]))
                self.assertAlmostEqual(float(u @ q @ -a / (a @ a)), kept, delta=0.02)
                off_u = lambda x: x - np.outer(u, u @ x)  # noqa: E731 - all but the component: only rounding moved it
                self.assertLess(np.linalg.norm(off_u(q) - off_u(self.w[g])), 0.05 * np.linalg.norm(self.w[g]))
                self.assertAlmostEqual(rec["tensors"][g]["kept"], kept, delta=0.02)
                self.assertGreater(rec["tensors"][g]["fit_cosine"], 0.999)
            self.assertEqual(rec["scale"], scale)
            self.assertEqual({n: t["sha256"] for n, t in rec["tensors"].items()},
                             {n: hashlib.sha256(b).hexdigest() for n, b in raw.items()})
            self.assertEqual([n for n, t in rec["tensors"].items() if t["from"] == "stock"], [KV])
            self.assertNotIn(self.d, json.dumps(rec))  # names, never the builder's paths

    def refused(self, why):
        with self.assertRaisesRegex(SystemExit, why):
            self.build(2.0)
        self.assertEqual([n for n in os.listdir(self.d) if n.startswith("out")], [])

    def test_refuses_an_adapter_of_other_weights(self):
        a, u = self.pairs[SHEXP]
        self.pairs[SHEXP] = (np.roll(a, 1) * np.where(np.arange(len(a)) % 2, 1, -1).astype(np.float32), u)
        self.write_adapter()
        self.refused(SHEXP + ".*not made from these weights")

    def test_refuses_half_a_pair(self):
        self.write_adapter(skip=(ATTN + ".lora_b",))
        self.refused(ATTN + ".*lora_b")

    def test_refuses_a_matrix_left_unedited(self):
        self.write_adapter(skip=(ENGRAM + ".lora_a", ENGRAM + ".lora_b"))
        self.refused(ENGRAM + ".*no pair")

    def test_refuses_an_original_not_given(self):
        k, rows, cols = SITES[ENGRAM]
        self.originals({k: ("F8_E4M3", np.zeros((rows, cols), np.uint8))})
        self.refused("original.*not given")

    def test_refuses_a_stock_tensor_the_pack_lacks(self):
        self.stock.append(("blk.9.attn_kv.weight", (256, 32), Q5_K, self.kv_raw))
        self.write_stock()
        self.refused("blk.9.attn_kv.weight.*pack")


@unittest.skipUnless(os.environ.get("GGML_LIB"), "GGML_LIB: Q5_K and Q6_K are ggml's to write")
class OverlayGgml(Overlay):
    types = {ATTN: Q5_K, SHEXP: Q8_0, ENGRAM: Q6_K}
    pack_attn = Q6_K


if __name__ == "__main__":
    unittest.main()
