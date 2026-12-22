#!/usr/bin/env python3
"""Unit tests for tools/convert/m5_gguf.py (MXFP4/MXFP8 math, Tekken v15 KVs, Pixtral perms, synthetic GGUF round-trip)."""
from __future__ import annotations

import base64
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m5_gguf as m5  # noqa: E402


def _f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    return ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype("<u2").tobytes()


def _write_safetensors(path: str, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    hdr = {}
    body = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        start = len(body)
        body += raw
        hdr[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [start, len(body)]}
    hbytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        f.write(body)


def _read_gguf_header(path: str) -> tuple[dict, dict]:
    with open(path, "rb") as f:
        data = f.read()
    assert data[:4] == b"GGUF"
    ver, nt, nkv = struct.unpack_from("<IQQ", data, 4)
    assert ver == 3
    pos = 24

    def rstr():
        nonlocal pos
        n = struct.unpack_from("<Q", data, pos)[0]
        pos += 8
        s = data[pos:pos + n].decode("utf-8")
        pos += n
        return s

    def rval(vt):
        nonlocal pos
        if vt == 0:
            v = data[pos]; pos += 1; return v
        if vt == 2:
            v = struct.unpack_from("<H", data, pos)[0]; pos += 2; return v
        if vt == 4:
            v = struct.unpack_from("<I", data, pos)[0]; pos += 4; return v
        if vt == 5:
            v = struct.unpack_from("<i", data, pos)[0]; pos += 4; return v
        if vt == 6:
            v = struct.unpack_from("<f", data, pos)[0]; pos += 4; return v
        if vt == 7:
            v = bool(data[pos]); pos += 1; return v
        if vt == 8:
            return rstr()
        if vt == 9:
            it, cnt = struct.unpack_from("<IQ", data, pos); pos += 12
            return [rval(it) for _ in range(cnt)]
        raise AssertionError(f"unexpected gguf vt {vt}")

    kvs = {}
    for _ in range(nkv):
        k = rstr()
        vt = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        kvs[k] = rval(vt)
    tensors = {}
    for _ in range(nt):
        name = rstr()
        nd = struct.unpack_from("<I", data, pos)[0]
        pos += 4
        dims = struct.unpack_from(f"<{nd}Q", data, pos)
        pos += 8 * nd
        qt, off = struct.unpack_from("<IQ", data, pos)
        pos += 12
        tensors[name] = (dims, qt, off)
    return kvs, tensors


class TestM5Gguf(unittest.TestCase):
    def test_mxfp4_repack_exact(self) -> None:
        rng = np.random.default_rng(7)
        rows, cols = 8, 64
        w = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
        e = rng.integers(115, 135, size=(rows, cols // 32), dtype=np.uint8)
        packed = m5.repack_mxfp4(w.tobytes(), e.tobytes(), rows, cols)
        e2m1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
                         -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=np.float32)
        ref = np.empty((rows, cols), np.float32)
        ref[:, 0::2] = e2m1[w & 0x0F]
        ref[:, 1::2] = e2m1[w >> 4]
        ref = (ref.reshape(rows, cols // 32, 32) * (e.astype(np.uint32) << 23).view(np.float32)[:, :, None]).reshape(rows, cols)

        pk = np.frombuffer(packed, np.uint8).reshape(rows, cols // 32, 17)
        ge = pk[:, :, 0].astype(np.int32)
        gqs = pk[:, :, 1:]
        got = np.empty((rows, cols // 32, 32), np.float32)
        got[:, :, :16] = e2m1[gqs & 0x0F] * 2.0
        got[:, :, 16:] = e2m1[gqs >> 4] * 2.0
        got = (got * np.exp2((ge - 128).astype(np.float32))[:, :, None]).reshape(rows, cols)
        np.testing.assert_array_equal(ref, got)

    def test_mxfp8_quant_and_reject_bad_scale(self) -> None:
        rng = np.random.default_rng(11)
        rows, cols = 4, 64
        w = rng.standard_normal((rows, cols)).astype(np.float32)
        w_bf16 = _f32_to_bf16_bytes(w)
        # Compute valid upward power-of-two UE8M0 scales from block amax / 448
        amax = np.max(np.abs(w.reshape(rows, cols // 32, 32)), axis=-1)
        sc_raw = (amax / np.float32(448.0)).view(np.uint32)
        exps = (((sc_raw + np.uint32(0x007FFFFF)) & np.uint32(0x7F800000)) >> np.uint32(23))
        scales = (exps << np.uint32(23)).view(np.float32)
        out = m5.quantize_mxfp8(w_bf16, scales.tobytes(), rows, cols)
        arr = np.frombuffer(out, np.uint8).reshape(rows, cols // 32, 33)
        np.testing.assert_array_equal(arr[:, :, 0], exps.astype(np.uint8))
        deq = (m5.e4m3fn_to_f32(arr[:, :, 1:]) * scales[:, :, None]).reshape(rows, cols)
        ref = m5.bf16_to_f32(w_bf16).reshape(rows, cols)
        rel = float(np.linalg.norm(deq - ref) / np.linalg.norm(ref))
        self.assertLess(rel, 0.05)

        # Non-power-of-two scale must fail closed
        bad_scales = scales.copy()
        bad_scales[0, 0] = 0.3
        with self.assertRaises(ValueError):
            m5.quantize_mxfp8(w_bf16, bad_scales.tobytes(), rows, cols)

    def test_f32_to_e4m3fn_subnormal_normal_boundary(self) -> None:
        # Subnormal max is 7*2^-9 (0x07), smallest normal is 8*2^-9 = 2^-6 (0x08).
        # Midpoint is 7.5*2^-9 (0x3C700000); round-to-nearest-even sends midpoint and above to 0x08!
        mid = np.float32(7.5 * (2.0 ** -9))
        below = np.nextafter(mid, np.float32(0.0))
        above = np.nextafter(mid, np.float32(1.0))
        qtr = np.float32(7.75 * (2.0 ** -9))
        norm0 = np.float32(8.0 * (2.0 ** -9))
        vals = np.array([below, mid, above, qtr, norm0, -below, -mid, -above, -qtr, -norm0], dtype=np.float32)
        got = m5.f32_to_e4m3fn(vals)
        want = np.array([0x07, 0x08, 0x08, 0x08, 0x08, 0x87, 0x88, 0x88, 0x88, 0x88], dtype=np.uint8)
        np.testing.assert_array_equal(got, want)
        # Exhaustive check over every F32 value in [0, 2^-5] against nearest-even E4M3FN code
        tbl = m5.e4m3fn_to_f32(np.arange(127, dtype=np.uint8))  # 0x00..0x7E
        sample = np.linspace(0.0, 2.0 ** -5, 4097, dtype=np.float32)
        codes = m5.f32_to_e4m3fn(sample)
        for v, c in zip(sample, codes):
            dists = np.abs(tbl - v)
            best = np.min(dists)
            self.assertAlmostEqual(float(dists[c]), float(best), places=10, msg=f"v={v!r} got={c:#x}")

    def test_q8_0_quant_roundtrip_and_zero_block(self) -> None:
        rng = np.random.default_rng(19)
        rows, cols = 6, 96
        w = rng.standard_normal((rows, cols)).astype(np.float32) * 0.5
        w[2, 32:64] = 0.0  # all-zero block must produce zero scale and zero codes (no NaN)
        w_bf16 = _f32_to_bf16_bytes(w)
        q8 = m5.quantize_q8_0(w_bf16, rows, cols)
        self.assertEqual(len(q8), rows * (cols // 32) * 34)
        deq = m5.dequantize_q8_0(q8, rows, cols)
        ref = m5.bf16_to_f32(w_bf16).reshape(rows, cols)
        self.assertTrue(np.all(np.isfinite(deq)))
        np.testing.assert_array_equal(deq[2, 32:64], 0.0)
        rel = float(np.linalg.norm(deq - ref) / np.linalg.norm(ref))
        self.assertLess(rel, 0.006)
        with self.assertRaises(ValueError):
            m5.quantize_q8_0(w_bf16, rows, 30)

    def test_parse_blocks(self) -> None:
        pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        blks = m5.parse_blocks(pat)
        self.assertEqual(len(blks), 40)
        self.assertEqual(sum(1 for b in blks if b["mixer"] == "M"), 32)
        self.assertEqual(sum(1 for b in blks if b["mixer"] == "*"), 8)
        self.assertEqual(sum(1 for b in blks if b["ffn"] == "-"), 4)
        self.assertEqual(sum(1 for b in blks if b["ffn"] == "E"), 28)
        self.assertEqual(sum(1 for b in blks if b["ffn"] == "."), 8)
        # Check Flash-422B 52-block hybrid pattern too!
        pat_flash = (
            "M-M-M*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM"
            "*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEM-M-"
        )
        blks_f = m5.parse_blocks(pat_flash)
        self.assertEqual(len(blks_f), 52)
        self.assertEqual(sum(1 for b in blks_f if b["mixer"] == "M"), 40)
        self.assertEqual(sum(1 for b in blks_f if b["mixer"] == "*"), 12)
        self.assertEqual(sum(1 for b in blks_f if b["ffn"] == "-"), 4)
        self.assertEqual(sum(1 for b in blks_f if b["ffn"] == "E"), 36)
        self.assertEqual(sum(1 for b in blks_f if b["ffn"] == "."), 12)
        self.assertEqual((blks_f[51]["mixer_sub"], blks_f[51]["ffn_sub"]), (90, 91))

    def test_synthetic_flash_bf16_logit_bias_and_no_mtp_shortcut(self) -> None:
        # Tiny Flash-style model: no qscale_weight (BF16 dense), router_bias_space="logit",
        # gdp.decay.lower_bound=-20.0, MTP without shortcut_moe_pre_norm!
        D, V, FF, E, EL, EFF = 32, 260, 64, 2, 32, 32
        HQ, HKV, HD = 2, 1, 32
        IXH, IXD = 2, 32
        GQK_H, GV_H, GQK_D, GV_D, PH, CK = 2, 2, 16, 16, 2, 4
        VD, VFF, VNH, VPS = 32, 64, 2, 4
        S = 3
        rng = np.random.default_rng(99)

        def bf16(shape):
            a = (rng.standard_normal(shape) * 0.1).astype(np.float32)
            return ("BF16", shape, _f32_to_bf16_bytes(a))

        def f32(shape):
            a = (rng.standard_normal(shape) * 0.1).astype(np.float32)
            return ("F32", shape, a.astype("<f4").tobytes())

        def mxfp4(rows, cols):
            w = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
            s = np.full((rows, cols // 32), 126, dtype=np.uint8)
            return ("U8", (rows, cols // 2), w.tobytes()), ("U8", (rows, cols // 32), s.tobytes())

        params = {
            "dim": D, "n_layers": 5, "head_dim": HD, "hidden_dim": FF,
            "n_heads": HQ, "n_kv_heads": HKV, "norm_eps": 1e-5, "vocab_size": V,
            "max_position_embeddings": 4096, "hybrid_layer_pattern": "M-M*E",
            "squared_relu_tanh_clamp_scale": 16.0,
            "dsa": {"topk": 16, "n_heads": IXH, "head_dim": IXD, "norm_eps": 1e-6, "fp8_kv_cache": True},
            "gdp": {"n_qk_heads": GQK_H, "n_v_heads": GV_H, "qk_head_dim": GQK_D, "v_head_dim": GV_D,
                    "conv_kernel_size": CK, "num_householder": PH, "decay": {"lower_bound": -20.0}},
            "moe": {"num_experts": E, "num_experts_per_tok": 2, "expert_hidden_dim": EFF,
                    "num_shared_experts": 1, "expert_latent_dim": EL, "routed_scale": 3.16,
                    "router_bias_space": "logit"},
            "residual": {"wide_residual": {"num_residuals": S, "retention": {"max_forget": 0.1}}},
            "mtp": {"n_layers": 1, "depth": 3, "dsa": {"fp8_kv_cache": False}},
            "vision_encoder": {"hidden_size": VD, "intermediate_size": VFF, "num_hidden_layers": 1,
                               "num_attention_heads": VNH, "patch_size": VPS, "max_image_size": 32,
                               "spatial_merge_size": 2, "rope_theta": 10000.0, "image_break_token_id": 2,
                               "image_end_token_id": 3},
        }
        tekken = {
            "config": {"default_num_special_tokens": 4, "default_vocab_size": V},
            "special_tokens": [
                {"rank": 0, "token_str": "<unk>", "is_control": True},
                {"rank": 1, "token_str": "<s>", "is_control": True},
                {"rank": 2, "token_str": "[IMG_BREAK]", "is_control": True},
                {"rank": 3, "token_str": "[THINK]", "is_control": False},
            ],
            "vocab": [{"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode("ascii")} for i in range(256)],
        }
        tensors = {
            "tok_embeddings.weight": bf16((V, D)),
            "norm.weight": bf16((D,)),
            "wide_residual_readout.read_logit": bf16((S,)),
            "output.weight": bf16((V, D)),
            "mtp_norm_e.weight": bf16((D,)),
            "mtp_norm_h.weight": bf16((D,)),
            "mtp_norm.weight": bf16((D,)),
            "mtp_linear.weight": bf16((D, 2 * D)),
        }

        def add_dsa(pfx):
            for nm, r, c in (("wq", HQ * HD, D), ("wk", HKV * HD, D), ("wv", HKV * HD, D), ("wo", D, HQ * HD)):
                tensors[f"{pfx}.attention.{nm}.weight"] = bf16((r, c))
            tensors[f"{pfx}.attention.indexer.q_input_norm.weight"] = bf16((D,))
            tensors[f"{pfx}.attention.indexer.q_input_norm.bias"] = bf16((D,))
            tensors[f"{pfx}.attention.indexer.wq_b.weight"] = bf16((IXH * IXD, D))
            tensors[f"{pfx}.attention.indexer.wk.weight"] = bf16((IXD, D))
            tensors[f"{pfx}.attention.indexer.k_norm.weight"] = bf16((IXD,))
            tensors[f"{pfx}.attention.indexer.k_norm.bias"] = bf16((IXD,))
            tensors[f"{pfx}.attention.indexer.weights_proj.weight"] = bf16((IXH, D))

        def add_moe(pfx, has_wide, has_shortcut):
            tensors[f"{pfx}.ffn_norm.weight"] = bf16((D,))
            if has_wide:
                tensors[f"{pfx}.ffn_connection.reader.read_logit"] = bf16((S,))
                tensors[f"{pfx}.ffn_connection.writer.write_logit"] = bf16((S,))
                tensors[f"{pfx}.ffn_connection.writer.discount.retention_logit"] = bf16((S,))
                tensors[f"{pfx}.shortcut_moe_reader.read_logit"] = bf16((S,))
            if has_shortcut:
                tensors[f"{pfx}.shortcut_moe_pre_norm.weight"] = bf16((D,))
            tensors[f"{pfx}.gate.weight"] = bf16((E, D))
            tensors[f"{pfx}.router_biases"] = f32((E,))
            tensors[f"{pfx}.routed_expert_down_proj.weight"] = bf16((EL, D))
            tensors[f"{pfx}.routed_expert_norm.weight"] = bf16((EL,))
            tensors[f"{pfx}.routed_expert_up_proj.weight"] = bf16((D, EL))
            for e in range(E):
                w1, s1 = mxfp4(EFF, EL)
                w2, s2 = mxfp4(EL, EFF)
                tensors[f"{pfx}.experts.{e}.w1.weight"] = w1
                tensors[f"{pfx}.experts.{e}.w1.weight_scale"] = s1
                tensors[f"{pfx}.experts.{e}.w2.weight"] = w2
                tensors[f"{pfx}.experts.{e}.w2.weight_scale"] = s2
            tensors[f"{pfx}.shared_experts.w1.weight"] = bf16((EFF, D))
            tensors[f"{pfx}.shared_experts.w2.weight"] = bf16((D, EFF))

        def add_gdp(pfx):
            gqk = GQK_H * GQK_D
            gv = GV_H * GV_D
            tensors[f"{pfx}.attention.wq.weight"] = bf16((gqk, D))
            tensors[f"{pfx}.attention.wk.weight"] = bf16((gqk * PH, D))
            tensors[f"{pfx}.attention.wv.weight"] = bf16((gv * PH, D))
            tensors[f"{pfx}.attention.q_conv1d.weight"] = bf16((gqk, 1, CK))
            tensors[f"{pfx}.attention.k_conv1d.weight"] = bf16((gqk * PH, 1, CK))
            tensors[f"{pfx}.attention.v_conv1d.weight"] = bf16((gv * PH, 1, CK))
            tensors[f"{pfx}.attention.wo_gate.weight"] = bf16((gv, D))
            tensors[f"{pfx}.attention.w_decay.weight"] = bf16((GV_H, D))
            tensors[f"{pfx}.attention.w_beta.weight"] = bf16((GV_H * PH, D))
            tensors[f"{pfx}.attention.decay.A_log"] = bf16((GV_H,))
            tensors[f"{pfx}.attention.decay.dt_bias"] = bf16((GV_H,))
            tensors[f"{pfx}.attention.o_norm.weight"] = bf16((gv,))
            tensors[f"{pfx}.attention.wo.weight"] = bf16((D, gv))

        tensors["mtp_layers.0.attention_norm.weight"] = bf16((D,))
        add_dsa("mtp_layers.0")
        add_moe("mtp_layers.0", has_wide=False, has_shortcut=False)
        for ms in (0, 2, 3):
            tensors[f"layers.{ms}.attention_norm.weight"] = bf16((D,))
            tensors[f"layers.{ms}.attention_connection.reader.read_logit"] = bf16((S,))
            tensors[f"layers.{ms}.attention_connection.writer.write_logit"] = bf16((S,))
            tensors[f"layers.{ms}.attention_connection.writer.discount.retention_logit"] = bf16((S,))
        add_gdp("layers.0")
        tensors["layers.1.ffn_norm.weight"] = bf16((D,))
        tensors["layers.1.ffn_connection.reader.read_logit"] = bf16((S,))
        tensors["layers.1.ffn_connection.writer.write_logit"] = bf16((S,))
        tensors["layers.1.ffn_connection.writer.discount.retention_logit"] = bf16((S,))
        tensors["layers.1.ffn.ffn.w1.weight"] = bf16((FF, D))
        tensors["layers.1.ffn.ffn.w2.weight"] = bf16((D, FF))
        add_gdp("layers.2")
        add_dsa("layers.3")
        add_moe("layers.3", has_wide=True, has_shortcut=True)
        tensors["vision_encoder.patch_conv.weight"] = bf16((VD, 3, VPS, VPS))
        tensors["vision_encoder.ln_pre.weight"] = bf16((VD,))
        vp = "vision_encoder.transformer.layers.0"
        tensors[f"{vp}.attention_norm.weight"] = bf16((VD,))
        tensors[f"{vp}.attention.wq.weight"] = bf16((VD, VD))
        tensors[f"{vp}.attention.wk.weight"] = bf16((VD, VD))
        tensors[f"{vp}.attention.wv.weight"] = bf16((VD, VD))
        tensors[f"{vp}.attention.wo.weight"] = bf16((VD, VD))
        tensors[f"{vp}.ffn_norm.weight"] = bf16((VD,))
        tensors[f"{vp}.feed_forward.w1.weight"] = bf16((VFF, VD))
        tensors[f"{vp}.feed_forward.w2.weight"] = bf16((VD, VFF))
        tensors[f"{vp}.feed_forward.w3.weight"] = bf16((VFF, VD))
        tensors["pre_mm_projector_norm.weight"] = bf16((VD,))
        tensors["patch_merger.merging_layer.weight"] = bf16((VD, 4 * VD))
        tensors["vision_language_adapter.w_in.weight"] = bf16((D, VD))
        tensors["vision_language_adapter.w_out.weight"] = bf16((D, D))

        with tempfile.TemporaryDirectory() as td:
            st_path = os.path.join(td, "consolidated-00001-of-00001.safetensors")
            _write_safetensors(st_path, tensors)
            with open(os.path.join(td, "consolidated.safetensors.index.json"), "w") as f:
                json.dump({"weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in tensors}}, f)
            with open(os.path.join(td, "params.json"), "w") as f:
                json.dump(params, f)
            with open(os.path.join(td, "tekken.json"), "w") as f:
                json.dump(tekken, f)

            out_pfx = os.path.join(td, "tiny-flash")
            ov_path = os.path.join(td, "tiny-flash-q8.gguf")
            script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "m5_gguf.py")
            res = subprocess.run([sys.executable, script, "--src", td, "--out", out_pfx,
                                  "--overlay-q8", ov_path, "--check"],
                                 capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)
            kvs, gts = _read_gguf_header(f"{out_pfx}-00001-of-00001.gguf")
            self.assertEqual(kvs["mistral5.moe.router_bias_space"], "logit")
            self.assertAlmostEqual(kvs["mistral5.gdp.decay_lower_bound"], -20.0, places=5)
            self.assertEqual(kvs["mistral5.mtp.shortcut_moe"], False)
            self.assertNotIn("mtp.blk.0.sc_moe_norm.weight", gts)
            self.assertIn("blk.2.sc_moe_norm.weight", gts)
            # Without qscale_weight, dense/attn/shared/mtp.linear stay BF16 in base GGUF
            self.assertEqual(gts["blk.2.attn_q.weight"][1], m5.BF16)
            self.assertEqual(gts["blk.0.ffn_up.weight"][1], m5.BF16)
            self.assertEqual(gts["mtp.linear.weight"][1], m5.BF16)
            # And --overlay-q8 quantizes bulk BF16 dense/attn/shared/gdp_qkv/gdp_o_gate/lm_head/mtp.linear,
            # while keeping GDP state-boundary (decay/beta/out) and MoE latent (lat_down/lat_up) lossless in BF16!
            _, ogts = _read_gguf_header(ov_path)
            self.assertIn("blk.2.attn_q.weight", ogts)
            self.assertIn("blk.0.ffn_up.weight", ogts)
            self.assertIn("blk.2.ffn_up_shexp.weight", ogts)
            self.assertIn("mtp.linear.weight", ogts)
            self.assertNotIn("blk.0.gdp_decay.weight", ogts)
            self.assertNotIn("blk.0.gdp_beta.weight", ogts)
            self.assertNotIn("blk.0.gdp_out.weight", ogts)
            self.assertNotIn("blk.2.ffn_lat_down.weight", ogts)
            self.assertNotIn("blk.2.ffn_lat_up.weight", ogts)
            self.assertNotIn("blk.2.idx_q.weight", ogts)
            self.assertNotIn("token_embd.weight", ogts)
            # 5 (2*2 GDP qkv/o_gate + output) + 2*4 (DSA attn) + 2 (dense FFN) + 2*2 (shared) + 1 (mtp.linear) = 20
            self.assertEqual(len(ogts), 20)

    def test_synthetic_end_to_end_and_unclaimed_refusal(self) -> None:
        # Tiny 3-block model ("M-M*E") + 1 MTP + 1-layer Pixtral vision
        D, V, FF, E, EL, EFF = 32, 260, 64, 2, 32, 32
        HQ, HKV, HD = 2, 1, 32
        IXH, IXD = 2, 32
        GQK_H, GV_H, GQK_D, GV_D, PH, CK = 2, 2, 16, 16, 2, 4
        VD, VFF, VNH, VPS = 32, 64, 2, 4
        S = 3
        rng = np.random.default_rng(42)

        def bf16(shape):
            a = (rng.standard_normal(shape) * 0.1).astype(np.float32)
            return ("BF16", shape, _f32_to_bf16_bytes(a))

        def f32(shape):
            a = (rng.standard_normal(shape) * 0.1).astype(np.float32)
            return ("F32", shape, a.astype("<f4").tobytes())

        def qscale(rows, cols):
            e = np.full((rows, cols // 32), 120, dtype=np.uint32)
            return ("F32", (rows, cols // 32), (e << 23).view("<f4").tobytes())

        def mxfp4(rows, cols):
            w = rng.integers(0, 256, size=(rows, cols // 2), dtype=np.uint8)
            s = np.full((rows, cols // 32), 126, dtype=np.uint8)
            return ("U8", (rows, cols // 2), w.tobytes()), ("U8", (rows, cols // 32), s.tobytes())

        params = {
            "dim": D, "n_layers": 5, "head_dim": HD, "hidden_dim": FF,
            "n_heads": HQ, "n_kv_heads": HKV, "norm_eps": 1e-5, "vocab_size": V,
            "max_position_embeddings": 4096, "hybrid_layer_pattern": "M-M*E",
            "squared_relu_tanh_clamp_scale": 16.0,
            "dsa": {"topk": 16, "n_heads": IXH, "head_dim": IXD, "norm_eps": 1e-6, "fp8_kv_cache": True},
            "gdp": {"n_qk_heads": GQK_H, "n_v_heads": GV_H, "qk_head_dim": GQK_D, "v_head_dim": GV_D,
                    "conv_kernel_size": CK, "num_householder": PH},
            "moe": {"num_experts": E, "num_experts_per_tok": 2, "expert_hidden_dim": EFF,
                    "num_shared_experts": 1, "expert_latent_dim": EL, "routed_scale": 3.16},
            "residual": {"wide_residual": {"num_residuals": S, "retention": {"max_forget": 0.1}}},
            "mtp": {"n_layers": 1, "depth": 3, "dsa": {"fp8_kv_cache": False}},
            "vision_encoder": {"hidden_size": VD, "intermediate_size": VFF, "num_hidden_layers": 1,
                               "num_attention_heads": VNH, "patch_size": VPS, "max_image_size": 32,
                               "spatial_merge_size": 2, "rope_theta": 10000.0, "image_break_token_id": 2,
                               "image_end_token_id": 3},
        }
        # Tekken: 4 specials + 256 single-byte tokens = 260
        tekken = {
            "config": {"default_num_special_tokens": 4, "default_vocab_size": V},
            "special_tokens": [
                {"rank": 0, "token_str": "<unk>", "is_control": True},
                {"rank": 1, "token_str": "<s>", "is_control": True},
                {"rank": 2, "token_str": "[IMG_BREAK]", "is_control": True},
                {"rank": 3, "token_str": "[THINK]", "is_control": False},
            ],
            "vocab": [{"rank": i, "token_bytes": base64.b64encode(bytes([i])).decode("ascii")} for i in range(256)],
        }

        tensors = {
            "tok_embeddings.weight": bf16((V, D)),
            "norm.weight": bf16((D,)),
            "wide_residual_readout.read_logit": bf16((S,)),
            "output.weight": bf16((V, D)),
            "mtp_norm_e.weight": bf16((D,)),
            "mtp_norm_h.weight": bf16((D,)),
            "mtp_norm.weight": bf16((D,)),
            "mtp_linear.weight": bf16((D, 2 * D)),
            "mtp_linear.qscale_weight": qscale(D, 2 * D),
        }

        def add_dsa(pfx):
            for nm, r, c in (("wq", HQ * HD, D), ("wk", HKV * HD, D), ("wv", HKV * HD, D), ("wo", D, HQ * HD)):
                tensors[f"{pfx}.attention.{nm}.weight"] = bf16((r, c))
                tensors[f"{pfx}.attention.{nm}.qscale_weight"] = qscale(r, c)
            tensors[f"{pfx}.attention.indexer.q_input_norm.weight"] = bf16((D,))
            tensors[f"{pfx}.attention.indexer.q_input_norm.bias"] = bf16((D,))
            tensors[f"{pfx}.attention.indexer.wq_b.weight"] = bf16((IXH * IXD, D))
            tensors[f"{pfx}.attention.indexer.wq_b.qscale_weight"] = qscale(IXH * IXD, D)
            tensors[f"{pfx}.attention.indexer.wk.weight"] = bf16((IXD, D))
            tensors[f"{pfx}.attention.indexer.k_norm.weight"] = bf16((IXD,))
            tensors[f"{pfx}.attention.indexer.k_norm.bias"] = bf16((IXD,))
            tensors[f"{pfx}.attention.indexer.weights_proj.weight"] = bf16((IXH, D))

        def add_moe(pfx, has_wide):
            tensors[f"{pfx}.ffn_norm.weight"] = bf16((D,))
            if has_wide:
                tensors[f"{pfx}.ffn_connection.reader.read_logit"] = bf16((S,))
                tensors[f"{pfx}.ffn_connection.writer.write_logit"] = bf16((S,))
                tensors[f"{pfx}.ffn_connection.writer.discount.retention_logit"] = bf16((S,))
                tensors[f"{pfx}.shortcut_moe_reader.read_logit"] = bf16((S,))
            tensors[f"{pfx}.shortcut_moe_pre_norm.weight"] = bf16((D,))
            tensors[f"{pfx}.gate.weight"] = bf16((E, D))
            tensors[f"{pfx}.router_biases"] = f32((E,))
            tensors[f"{pfx}.routed_expert_down_proj.weight"] = bf16((EL, D))
            tensors[f"{pfx}.routed_expert_norm.weight"] = bf16((EL,))
            tensors[f"{pfx}.routed_expert_up_proj.weight"] = bf16((D, EL))
            for e in range(E):
                w1, s1 = mxfp4(EFF, EL)
                w2, s2 = mxfp4(EL, EFF)
                tensors[f"{pfx}.experts.{e}.w1.weight"] = w1
                tensors[f"{pfx}.experts.{e}.w1.weight_scale"] = s1
                tensors[f"{pfx}.experts.{e}.w2.weight"] = w2
                tensors[f"{pfx}.experts.{e}.w2.weight_scale"] = s2
            tensors[f"{pfx}.shared_experts.w1.weight"] = bf16((EFF, D))
            tensors[f"{pfx}.shared_experts.w1.qscale_weight"] = qscale(EFF, D)
            tensors[f"{pfx}.shared_experts.w2.weight"] = bf16((D, EFF))
            tensors[f"{pfx}.shared_experts.w2.qscale_weight"] = qscale(D, EFF)

        def add_gdp(pfx):
            gqk = GQK_H * GQK_D
            gv = GV_H * GV_D
            tensors[f"{pfx}.attention.wq.weight"] = bf16((gqk, D))
            tensors[f"{pfx}.attention.wk.weight"] = bf16((gqk * PH, D))
            tensors[f"{pfx}.attention.wv.weight"] = bf16((gv * PH, D))
            tensors[f"{pfx}.attention.q_conv1d.weight"] = bf16((gqk, 1, CK))
            tensors[f"{pfx}.attention.k_conv1d.weight"] = bf16((gqk * PH, 1, CK))
            tensors[f"{pfx}.attention.v_conv1d.weight"] = bf16((gv * PH, 1, CK))
            tensors[f"{pfx}.attention.wo_gate.weight"] = bf16((gv, D))
            tensors[f"{pfx}.attention.w_decay.weight"] = bf16((GV_H, D))
            tensors[f"{pfx}.attention.w_beta.weight"] = bf16((GV_H * PH, D))
            tensors[f"{pfx}.attention.decay.A_log"] = bf16((GV_H,))
            tensors[f"{pfx}.attention.decay.dt_bias"] = bf16((GV_H,))
            tensors[f"{pfx}.attention.o_norm.weight"] = bf16((gv,))
            tensors[f"{pfx}.attention.wo.weight"] = bf16((D, gv))

        # MTP
        tensors["mtp_layers.0.attention_norm.weight"] = bf16((D,))
        add_dsa("mtp_layers.0")
        add_moe("mtp_layers.0", has_wide=False)

        # 3 blocks: M- (0,1), M (2), *E (3)
        for ms in (0, 2, 3):
            tensors[f"layers.{ms}.attention_norm.weight"] = bf16((D,))
            tensors[f"layers.{ms}.attention_connection.reader.read_logit"] = bf16((S,))
            tensors[f"layers.{ms}.attention_connection.writer.write_logit"] = bf16((S,))
            tensors[f"layers.{ms}.attention_connection.writer.discount.retention_logit"] = bf16((S,))
        add_gdp("layers.0")
        tensors["layers.1.ffn_norm.weight"] = bf16((D,))
        tensors["layers.1.ffn_connection.reader.read_logit"] = bf16((S,))
        tensors["layers.1.ffn_connection.writer.write_logit"] = bf16((S,))
        tensors["layers.1.ffn_connection.writer.discount.retention_logit"] = bf16((S,))
        tensors["layers.1.ffn.ffn.w1.weight"] = bf16((FF, D))
        tensors["layers.1.ffn.ffn.w1.qscale_weight"] = qscale(FF, D)
        tensors["layers.1.ffn.ffn.w2.weight"] = bf16((D, FF))
        tensors["layers.1.ffn.ffn.w2.qscale_weight"] = qscale(D, FF)
        add_gdp("layers.2")
        add_dsa("layers.3")
        add_moe("layers.3", has_wide=True)

        # 1-layer Pixtral vision
        tensors["vision_encoder.patch_conv.weight"] = bf16((VD, 3, VPS, VPS))
        tensors["vision_encoder.ln_pre.weight"] = bf16((VD,))
        vp = "vision_encoder.transformer.layers.0"
        tensors[f"{vp}.attention_norm.weight"] = bf16((VD,))
        tensors[f"{vp}.attention.wq.weight"] = bf16((VD, VD))
        tensors[f"{vp}.attention.wk.weight"] = bf16((VD, VD))
        tensors[f"{vp}.attention.wv.weight"] = bf16((VD, VD))
        tensors[f"{vp}.attention.wo.weight"] = bf16((VD, VD))
        tensors[f"{vp}.ffn_norm.weight"] = bf16((VD,))
        tensors[f"{vp}.feed_forward.w1.weight"] = bf16((VFF, VD))
        tensors[f"{vp}.feed_forward.w2.weight"] = bf16((VD, VFF))
        tensors[f"{vp}.feed_forward.w3.weight"] = bf16((VFF, VD))
        tensors["pre_mm_projector_norm.weight"] = bf16((VD,))
        tensors["patch_merger.merging_layer.weight"] = bf16((VD, 4 * VD))
        tensors["vision_language_adapter.w_in.weight"] = bf16((D, VD))
        tensors["vision_language_adapter.w_out.weight"] = bf16((D, D))

        with tempfile.TemporaryDirectory() as td:
            st_path = os.path.join(td, "consolidated-00001-of-00001.safetensors")
            _write_safetensors(st_path, tensors)
            with open(os.path.join(td, "consolidated.safetensors.index.json"), "w") as f:
                json.dump({"weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in tensors}}, f)
            with open(os.path.join(td, "params.json"), "w") as f:
                json.dump(params, f)
            with open(os.path.join(td, "tekken.json"), "w") as f:
                json.dump(tekken, f)

            out_pfx = os.path.join(td, "tiny-m5")
            mm_path = os.path.join(td, "tiny-mmproj.gguf")
            ov_src_path = os.path.join(td, "tiny-ov-src.gguf")
            ov_gguf_path = os.path.join(td, "tiny-ov-gguf.gguf")
            script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "m5_gguf.py")
            res = subprocess.run([sys.executable, script, "--src", td, "--out", out_pfx,
                                  "--mmproj-out", mm_path, "--overlay-q8", ov_src_path],
                                 capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr + res.stdout)

            # Building --overlay-q8 from the generated GGUF must produce byte-identical output!
            res_ov = subprocess.run([sys.executable, script, "--from-gguf", f"{out_pfx}-00001-of-00001.gguf",
                                     "--overlay-q8", ov_gguf_path],
                                    capture_output=True, text=True)
            self.assertEqual(res_ov.returncode, 0, res_ov.stderr + res_ov.stdout)
            with open(ov_src_path, "rb") as f1, open(ov_gguf_path, "rb") as f2:
                self.assertEqual(f1.read(), f2.read())

            okvs, ogts = _read_gguf_header(ov_src_path)
            self.assertIn("osmos.overlay", okvs)
            # Tiny model has 2 GDP blocks (2*2=4: qkv + o_gate) + output.weight (1) = 5 tensors
            # (gdp_decay/gdp_beta/gdp_out and ffn_lat_down/ffn_lat_up stay lossless BF16 in base GGUF)
            self.assertEqual(len(ogts), 5)
            for name, (_, qt, _) in ogts.items():
                self.assertEqual(qt, m5.Q8_0, name)
            self.assertIn("output.weight", ogts)
            self.assertIn("blk.0.gdp_qkv.weight", ogts)
            self.assertIn("blk.0.gdp_o_gate.weight", ogts)
            self.assertNotIn("blk.0.gdp_decay.weight", ogts)
            self.assertNotIn("blk.0.gdp_beta.weight", ogts)
            self.assertNotIn("blk.0.gdp_out.weight", ogts)
            self.assertNotIn("blk.2.ffn_lat_down.weight", ogts)
            self.assertNotIn("mtp.blk.0.ffn_lat_up.weight", ogts)
            self.assertNotIn("token_embd.weight", ogts)
            self.assertNotIn("blk.2.ffn_gate_inp.weight", ogts)
            self.assertNotIn("blk.0.gdp_qkv_conv.weight", ogts)

            kvs, gts = _read_gguf_header(f"{out_pfx}-00001-of-00001.gguf")
            self.assertEqual(kvs["general.architecture"], "mistral5")
            self.assertEqual(kvs["mistral5.block_mixer"], "MM*")
            self.assertEqual(kvs["mistral5.block_ffn"], "-.E")
            self.assertEqual(kvs["tokenizer.ggml.pre"], "tekken-num3")
            # Token 3 ([THINK]) must be TOK_CONTROL (3), token 0 TOK_UNKNOWN (2), normal TOK_NORMAL (1)
            self.assertEqual(kvs["tokenizer.ggml.token_type"][:5], [2, 3, 3, 3, 1])
            self.assertEqual(gts["blk.2.ffn_up_exps.weight"][1], m5.MXFP4)
            self.assertEqual(gts["blk.2.attn_q.weight"][1], m5.MXFP8)
            self.assertEqual(gts["blk.0.gdp_qkv.weight"][1], m5.BF16)

            mkvs, mgts = _read_gguf_header(mm_path)
            self.assertEqual(mkvs["clip.projector_type"], "pixtral")
            self.assertIn("v.token_embd.img_break", mgts)
            self.assertIn("v.token_embd.img_end", mgts)
            self.assertIn("mm.patch_merger.weight", mgts)

            # Adding an unexpected safetensors key must fail closed
            tensors["stray.unknown.weight"] = bf16((4,))
            _write_safetensors(st_path, tensors)
            with open(os.path.join(td, "consolidated.safetensors.index.json"), "w") as f:
                json.dump({"weight_map": {k: "consolidated-00001-of-00001.safetensors" for k in tensors}}, f)
            res2 = subprocess.run([sys.executable, script, "--src", td, "--out", out_pfx + "_bad"],
                                  capture_output=True, text=True)
            self.assertNotEqual(res2.returncode, 0)
            self.assertIn("Unclaimed safetensors keys", res2.stderr)

    def test_overlay_q5k_selection_and_roundtrip(self) -> None:
        lib_path = os.environ.get("GGML_LIB", os.path.expanduser("~/Projects/llama.cpp/build-hip/bin/libggml-base.so"))
        if not os.path.exists(lib_path):
            self.skipTest(f"libggml-base.so not present at {lib_path}")
        rng = np.random.default_rng(123)
        w_big = rng.standard_normal((32, 256), dtype=np.float32) * 0.2
        w_gate = rng.standard_normal((8, 256), dtype=np.float32) * 0.2  # rows%16 != 0 -> Q8_0 fallback
        entries = [
            ("blk.0.gdp_qkv.weight", (256, 32), m5.BF16, lambda: _f32_to_bf16_bytes(w_big)),
            ("blk.0.gdp_o_gate.weight", (256, 8), m5.BF16, lambda: _f32_to_bf16_bytes(w_gate)),
            ("blk.0.gdp_decay.weight", (256, 8), m5.BF16, lambda: _f32_to_bf16_bytes(w_gate)),  # excluded (BF16)
            ("blk.0.gdp_out.weight", (256, 32), m5.BF16, lambda: _f32_to_bf16_bytes(w_big)),  # excluded (BF16)
            ("token_embd.weight", (256, 32), m5.BF16, lambda: _f32_to_bf16_bytes(w_big)),  # excluded
        ]
        with tempfile.TemporaryDirectory() as td:
            out_p = os.path.join(td, "ov-q5k.gguf")
            m5.export_overlay_entries(entries, out_p, mode="q5k", label="test-q5k")
            okvs, ogts = _read_gguf_header(out_p)
            self.assertEqual(okvs["osmos.overlay"], "test-q5k")
            self.assertEqual(set(ogts.keys()), {"blk.0.gdp_qkv.weight", "blk.0.gdp_o_gate.weight"})
            self.assertEqual(ogts["blk.0.gdp_qkv.weight"][1], m5.Q5_K)
            self.assertEqual(ogts["blk.0.gdp_o_gate.weight"][1], m5.Q8_0)

    def test_pread_all_handles_short_reads(self) -> None:
        # Simulate Linux MAX_RW_COUNT (0x7ffff000) partial pread returns when reading >2 GiB tensors.
        payload = bytes(range(256)) * 100
        orig_pread = os.pread
        calls = []

        def fake_pread(fd, n, off):
            calls.append((n, off))
            return orig_pread(fd, min(n, 7000), off)

        with tempfile.TemporaryFile() as f:
            f.write(payload)
            f.flush()
            os.pread = fake_pread
            try:
                got = m5.SafetensorsDir._pread_all(f.fileno(), len(payload), 0)
            finally:
                os.pread = orig_pread
        self.assertEqual(got, payload)
        self.assertGreaterEqual(len(calls), 4)


if __name__ == "__main__":
    unittest.main()
