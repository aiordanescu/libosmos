#!/usr/bin/env python3
"""Unit tests for tools/convert/hy4_int4_gguf.py (Q4_128/FP8_128/Q8_0 packing, cross-shard Engram, resume, --check)."""
import argparse
import filecmp
import json
import os
import shutil
import struct
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hy4_int4_gguf as C  # noqa: E402


def f32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    return (u32 >> 16).astype("<u2")


def write_safetensors(path: str, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write minimal safetensors file: {name: (dtype_str, ndarray)}."""
    hdr = {}
    blobs = []
    off = 0
    for k in sorted(tensors):
        dt, arr = tensors[k]
        raw = np.ascontiguousarray(arr).tobytes()
        hdr[k] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(raw)]}
        blobs.append(raw)
        off += len(raw)
    hbytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hbytes)))
        f.write(hbytes)
        for b in blobs:
            f.write(b)


def make_mini_checkpoint(root: str) -> dict:
    """Build a valid multi-shard synthetic Hy4.1-INT4 checkpoint:
      - L0: dense + sparse (BF16 attention, BF16 dense FFN, sparse indexer)
      - L1: MoE + sparse + Engram (FP8_128 attention, Q4_128 experts, sparse indexer, cross-shard Engram)
      - L2: MoE + sliding (FP8_128 attention, Q4_128 experts, sliding window)
    Also includes vit.* and model.dfly_layers.* tensors that must be skipped cleanly.
    """
    os.makedirs(root, exist_ok=True)
    rng = np.random.default_rng(12345)

    D = 128
    V = 64
    hc = 4
    ql = 128
    kvl = 64
    nope = 32
    rope = 32
    vd = 32
    H_sp = 4
    H_sw = 4
    ix_h = 4
    ix_d = 32
    ix_pool = 4
    ff = 256
    E = 4
    ff_exp = 128
    lat = 128
    eg_dim = 16
    eg_heads = 2
    eg_ng = 3
    eg_cols = (eg_ng - 1) * eg_heads  # 4
    eg_sizes = [[11, 13], [17, 19]]
    eg_rows = sum(sum(x) for x in eg_sizes)  # 60

    cfg = {
        "model_type": "hy_v4_flash",
        "text_config": {
            "num_hidden_layers": 3,
            "hidden_size": D,
            "vocab_size": V,
            "intermediate_size": ff,
            "max_position_embeddings": 2048,
            "rms_norm_eps": 1e-5,
            "hc_mult": hc,
            "hc_eps": 1e-6,
            "hc_magnitude": 2.0,
            "q_lora_rank": ql,
            "kv_lora_rank": kvl,
            "qk_nope_head_dim": nope,
            "qk_rope_head_dim": rope,
            "v_head_dim": vd,
            "num_attention_heads": H_sp,
            "swa_num_attention_heads": H_sw,
            "swa_pattern": [0, 0, 1],
            "sliding_window": 32,
            "rope_parameters": {
                "deepseek_sparse_attention": {"rope_theta": 10000000.0},
                "sliding_attention": {"rope_theta": 10000.0},
            },
            "compressed_indexer_num_attention_heads": ix_h,
            "compressed_indexer_head_dim": ix_d,
            "compressed_indexer_candidate_topk": 16,
            "compressed_indexer_compress_ratio": ix_pool,
            "first_k_dense_replace": 1,
            "n_routed_experts": E,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": ff_exp,
            "routed_expert_hidden_size": lat,
            "n_shared_experts": 1,
            "moe_router_use_sigmoid": True,
            "norm_topk_prob": True,
            "routed_scaling_factor": 3.998,
            "swiglu_limit": 10.0,
            "engram_layer_ids": [2],  # 1-based -> layer 1
            "engram_max_ngram_size": eg_ng,
            "engram_n_head_per_ngram": eg_heads,
            "engram_n_embed_per_ngram": eg_heads * eg_dim,
            "engram_pad_id": 60,
            "engram_seed": 0,
            "engram_layer_head_vocab_sizes": {"2": eg_sizes},
            "bos_token_id": 58,
            "eos_token_id": 59,
            "pad_token_id": 60,
        },
    }
    with open(os.path.join(root, "config.json"), "w") as f:
        json.dump(cfg, f)

    # Minimal valid GPT-2 BPE tokenizer.json + tokenizer_config.json + chat_template.jinja
    vocab = {chr(ord("a") + i) if i < 26 else f"t{i}": i for i in range(56)}
    added = [
        {"id": 56, "content": "<think:opensource>", "special": False},
        {"id": 57, "content": "</think:opensource>", "special": False},
        {"id": 58, "content": "<｜hy_start:opensource｜>", "special": True},
        {"id": 59, "content": "<｜hy_end:opensource｜>", "special": True},
        {"id": 60, "content": "<｜hy_pad:opensource｜>", "special": True},
        {"id": 61, "content": "<｜hy_middle:opensource｜>", "special": True},
        {"id": 62, "content": "<tool_call:opensource>", "special": False},
        {"id": 63, "content": "</tool_call:opensource>", "special": False},
    ]
    tok_json = {
        "model": {"vocab": vocab, "merges": ["a b", "c d"]},
        "added_tokens": added,
    }
    with open(os.path.join(root, "tokenizer.json"), "w") as f:
        json.dump(tok_json, f)
    tok_cfg = {
        "bos_token": "<｜hy_start:opensource｜>",
        "eos_token": "<｜hy_end:opensource｜>",
        "pad_token": "<｜hy_pad:opensource｜>",
        "clean_up_tokenization_spaces": False,
    }
    with open(os.path.join(root, "tokenizer_config.json"), "w") as f:
        json.dump(tok_cfg, f)
    with open(os.path.join(root, "chat_template.jinja"), "w") as f:
        f.write(
            "{%- set HYTK = ':opensource' %}\n{%- if reasoning_effort not in ['no_think', 'high'] %}{%- endif %}\n"
        )

    def rbf16(*shape):
        return ("BF16", f32_to_bf16_u16(rng.normal(0.0, 0.2, size=shape).astype(np.float32)))

    def rf32(*shape):
        return ("F32", rng.normal(0.0, 0.2, size=shape).astype("<f4"))

    def rfp8(r, k):
        u8 = rng.integers(0, 256, size=(r, k), dtype=np.uint8)
        u8[(u8 & 0x7F) == 0x7F] = 0x7E
        sc = f32_to_bf16_u16(rng.uniform(0.01, 0.1, size=(r // 128, k // 128)).astype(np.float32))
        return ("F8_E4M3", u8), ("BF16", sc)

    def rq4(e, r, k):
        # Pack random nibbles 0..15 into little-endian I32
        p = rng.integers(0, 1 << 31, size=(e, r, k // 8), dtype=np.int32)
        sc = f32_to_bf16_u16(rng.uniform(0.005, 0.05, size=(e, r, k // 128)).astype(np.float32))
        return ("I32", p), ("BF16", sc)

    # Distribute tensors across 4 shards (+ 1 engram shard + 1 skipped vit/dfly shard)
    # Deliberately put norm_key and norm_query in DIFFERENT shards!
    shards: dict[str, dict[str, tuple[str, np.ndarray]]] = {
        "model-00001-of-00006.safetensors": {},
        "model-00002-of-00006.safetensors": {},
        "model-00003-of-00006.safetensors": {},
        "model-00004-of-00006.safetensors": {},
        "model-00005-of-00006.safetensors": {},  # Engram only
        "model-00006-of-00006.safetensors": {},  # vit + dfly only (skipped)
    }

    s1 = shards["model-00001-of-00006.safetensors"]
    s2 = shards["model-00002-of-00006.safetensors"]
    s3 = shards["model-00003-of-00006.safetensors"]
    s4 = shards["model-00004-of-00006.safetensors"]
    s5 = shards["model-00005-of-00006.safetensors"]
    s6 = shards["model-00006-of-00006.safetensors"]

    s1["model.embed_tokens.weight"] = rbf16(V, D)
    s1["lm_head.weight"] = rbf16(V, D)
    s1["model.norm.weight"] = rbf16(D)
    s1["model.hc_head.hc_head_fn"] = rf32(hc, hc * D)
    s1["model.hc_head.hc_head_base"] = rf32(hc)
    s1["model.hc_head.hc_head_scale"] = rf32(1)

    for l, target_sh in [(0, s1), (1, s2), (2, s3)]:
        sw = bool(cfg["text_config"]["swa_pattern"][l])
        H = H_sw if sw else H_sp
        p = f"model.layers.{l}."
        target_sh[p + "hc_attn_layer.hc_pre.hc_fn"] = rf32(2 * hc, hc * D)
        target_sh[p + "hc_attn_layer.hc_pre.hc_base"] = rf32(2 * hc)
        target_sh[p + "hc_attn_layer.hc_pre.hc_scale"] = rf32(2)
        target_sh[p + "hc_mlp_layer.hc_pre.hc_fn"] = rf32(2 * hc, hc * D)
        target_sh[p + "hc_mlp_layer.hc_pre.hc_base"] = rf32(2 * hc)
        target_sh[p + "hc_mlp_layer.hc_pre.hc_scale"] = rf32(2)
        target_sh[p + "input_layernorm.weight"] = rbf16(D)
        target_sh[p + "self_attn.q_a_proj.weight"] = rbf16(ql, D)
        target_sh[p + "self_attn.q_a_layernorm.weight"] = rbf16(ql)
        target_sh[p + "self_attn.kv_a_proj_with_mqa.weight"] = rbf16(kvl + rope, D)
        target_sh[p + "self_attn.kv_a_layernorm.weight"] = rbf16(kvl)
        target_sh[p + "self_attn.kv_b_proj.weight"] = rbf16(H * (nope + vd), kvl)
        target_sh[p + "self_attn.learnable_sink_param"] = rf32(H)
        target_sh[p + "self_attn.post_proj_norm.weight"] = rbf16(D)
        if l == 0:
            target_sh[p + "self_attn.q_b_proj.weight"] = rbf16(H * (nope + rope), ql)
            target_sh[p + "self_attn.linear_gate.weight"] = rbf16(H * vd, D)
            target_sh[p + "self_attn.o_proj.weight"] = rbf16(D, H * vd)
        else:
            w, s = rfp8(H * (nope + rope), ql)
            target_sh[p + "self_attn.q_b_proj.weight"] = w
            target_sh[p + "self_attn.q_b_proj.weight_scale"] = s
            w, s = rfp8(H * vd, D)
            target_sh[p + "self_attn.linear_gate.weight"] = w
            target_sh[p + "self_attn.linear_gate.weight_scale"] = s
            w, s = rfp8(D, H * vd)
            target_sh[p + "self_attn.o_proj.weight"] = w
            target_sh[p + "self_attn.o_proj.weight_scale"] = s
        if not sw:
            target_sh[p + "self_attn.compressed_indexer.query_projection.weight"] = rbf16(ix_h * ix_d, ql)
            target_sh[p + "self_attn.compressed_indexer.token_key_projection.weight"] = rbf16(ix_d, D)
            target_sh[p + "self_attn.compressed_indexer.token_key_norm.weight"] = rbf16(ix_d)
            target_sh[p + "self_attn.compressed_indexer.head_weight_projection.weight"] = rbf16(ix_h, D)
            target_sh[p + "self_attn.compressed_indexer.key_value_projection.weight"] = rf32(ix_d, ix_d)
            target_sh[p + "self_attn.compressed_indexer.key_gate_projection.weight"] = rf32(ix_d, ix_d)
            target_sh[p + "self_attn.compressed_indexer.intra_group_ape"] = rf32(ix_pool, ix_d)
            target_sh[p + "self_attn.compressed_indexer.key_norm.weight"] = rf32(ix_d)
        target_sh[p + "post_attention_layernorm.weight"] = rbf16(D)
        if l == 0:
            target_sh[p + "mlp.post_fc2_norm.weight"] = rbf16(D)
            target_sh[p + "mlp.gate_proj.weight"] = rbf16(ff, D)
            target_sh[p + "mlp.up_proj.weight"] = rbf16(ff, D)
            target_sh[p + "mlp.down_proj.weight"] = rbf16(D, ff)
        else:
            target_sh[p + "mlp.combine_output_norm.weight"] = rbf16(D)
            target_sh[p + "mlp.gate.weight"] = rbf16(E, D)
            target_sh[p + "mlp.gate.e_score_correction_bias"] = rf32(E)
            pk, sc = rq4(E, 2 * ff_exp, lat)
            target_sh[p + "mlp.experts.gate_up_proj_packed"] = pk
            target_sh[p + "mlp.experts.gate_up_proj_scale"] = sc
            pk, sc = rq4(E, lat, ff_exp)
            target_sh[p + "mlp.experts.down_proj_packed"] = pk
            target_sh[p + "mlp.experts.down_proj_scale"] = sc
            target_sh[p + "mlp.routed_expert_down_proj.weight"] = rbf16(lat, D)
            target_sh[p + "mlp.routed_expert_up_proj.weight"] = rbf16(D, lat)
            target_sh[p + "mlp.shared_experts.gate_proj.weight"] = rbf16(ff_exp, D)
            target_sh[p + "mlp.shared_experts.up_proj.weight"] = rbf16(ff_exp, D)
            target_sh[p + "mlp.shared_experts.down_proj.weight"] = rbf16(D, ff_exp)

    # Layer 1 Engram tensors spread across s2 and s4 (cross-shard norm_key vs norm_query!)
    ep = "model.layers.1.engram_layer."
    lt = np.arange(V - 2, dtype="<i4") % 40
    s2[ep + "lookup_table"] = ("I32", lt)
    s2[ep + "unified_pre_gamma"] = rbf16(D)
    s4[ep + "value_proj.weight"] = rbf16(D, eg_cols * eg_dim)
    s4[ep + "value_proj.bias"] = rbf16(D)
    for c in range(hc):
        (s2 if c % 2 == 0 else s4)[ep + f"key_projs.{c}.weight"] = rbf16(D, eg_cols * eg_dim)
        (s4 if c % 2 == 0 else s2)[ep + f"key_projs.{c}.bias"] = rbf16(D)
        s2[ep + f"norm_key.{c}.weight"] = rbf16(D)
        s4[ep + f"norm_query.{c}.weight"] = rbf16(D)  # intentionally in a different shard!
        s4[ep + f"unified_per_hc_scales.{c}"] = rbf16(D)
    for col in range(eg_cols):
        (s2 if col < 2 else s4)[ep + f"lookup_per_head_norms.{col}.weight"] = rbf16(eg_dim)

    # Shard 5: Engram table only
    s5[ep + "multi_head_embedding.embedding.weight"] = rbf16(eg_rows, eg_dim)
    # Shard 6: vit + dfly only (must be skipped cleanly)
    s6["vit.patch_embed.weight"] = rbf16(16, 16)
    s6["model.dfly_layers.0.self_attn.q_a_proj.weight"] = rbf16(16, 16)

    weight_map = {}
    for sh, tmap in shards.items():
        write_safetensors(os.path.join(root, sh), tmap)
        for k in tmap:
            weight_map[k] = sh
    with open(os.path.join(root, "model.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {}, "weight_map": weight_map}, f)
    return cfg


class TestHy4Int4Gguf(unittest.TestCase):
    def test_q4_128_pack_bit_exact(self):
        rng = np.random.default_rng(7)
        E, R, K = 3, 16, 256
        # Include all 16 nibble values 0..15 explicitly in row 0
        nibs = rng.integers(0, 16, size=(E, R, K), dtype=np.uint32)
        nibs[0, 0, :16] = np.arange(16, dtype=np.uint32)
        packed = np.zeros((E, R, K // 8), dtype=np.uint32)
        for b in range(8):
            packed |= nibs[:, :, b::8] << (4 * b)
        p_i32 = packed.view(np.int32)
        s_bf16 = f32_to_bf16_u16(rng.uniform(-0.5, 0.5, size=(E, R, K // 128)).astype(np.float32))
        s_f32 = C.bf16_u16_to_f32(s_bf16)

        ref = (nibs.astype(np.float32) - np.float32(8.0)) * np.repeat(s_f32, 128, axis=2)
        raw, _ = C.pack_q4_128_chunk(p_i32, s_f32)
        self.assertEqual(len(raw), E * R * (K // 128) * 68)
        got = C.decode_q4_128_bytes(raw, (E, R, K))
        np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))

    def test_fp8_128_pack_bit_exact_and_nan_refused(self):
        rng = np.random.default_rng(11)
        R, K = 128, 256
        w_u8 = rng.integers(0, 256, size=(R, K), dtype=np.uint8)
        w_u8[(w_u8 & 0x7F) == 0x7F] = 0x7E
        s_f32 = C.bf16_u16_to_f32(f32_to_bf16_u16(rng.uniform(0.01, 0.2, size=(R // 128, K // 128)).astype(np.float32)))
        ref = C.e4m3_u8_to_f32(w_u8) * np.repeat(np.repeat(s_f32, 128, axis=0), 128, axis=1)
        raw, _ = C.pack_fp8_128_2d(w_u8, s_f32)
        self.assertEqual(len(raw), R * (K // 128) * 132)
        arr = np.frombuffer(raw, dtype=np.uint8).reshape(R, K // 128, 132)
        got = (C.e4m3_u8_to_f32(arr[:, :, 4:]) * np.ascontiguousarray(arr[:, :, :4]).view("<f4")).reshape(R, K)
        np.testing.assert_array_equal(got.view(np.uint32), ref.view(np.uint32))
        w_bad = w_u8.copy()
        w_bad[0, 0] = 0x7F
        with self.assertRaises(AssertionError):
            C.pack_fp8_128_2d(w_bad, s_f32)

    def test_q8_0_round_half_away_from_zero(self):
        # Verify ties round half-away-from-zero (matching C roundf / kernels/quant_pack.hip)
        x = np.zeros((2, 32), dtype=np.float32)
        x[0, 0] = 127.0
        x[0, 1] = 2.5
        x[0, 2] = -2.5
        x[0, 3] = 3.5
        x[0, 4] = -3.5
        # row 1 all zeros -> scale 0, codes 0
        raw = C.quantize_q8_0_f32(x)
        self.assertEqual(len(raw), 2 * 34)
        a = np.frombuffer(raw, dtype=np.uint8).reshape(2, 34)
        q0 = a[0, 2:].view(np.int8)
        self.assertEqual(int(q0[0]), 127)
        self.assertEqual(int(q0[1]), 3)   # +2.5 -> +3 (not banker's 2)
        self.assertEqual(int(q0[2]), -3)  # -2.5 -> -3
        self.assertEqual(int(q0[3]), 4)
        self.assertEqual(int(q0[4]), -4)
        self.assertTrue(np.all(a[1] == 0))

    def test_end_to_end_convert_check_resume_and_delete_source(self):
        with tempfile.TemporaryDirectory() as td:
            ckpt = os.path.join(td, "ckpt")
            out_a = os.path.join(td, "out_a")
            out_b = os.path.join(td, "out_b")
            make_mini_checkpoint(ckpt)

            def mk_args(out_dir, src=ckpt, **kw):
                d = dict(repo=C.DEFAULT_REPO, revision=C.DEFAULT_REV, src=src, vocab_from="",
                         out_dir=out_dir, delete_source=False, model_only=False, engram_only=False,
                         prefetch=1, dl_workers=4, engram_workers=2, check=False, spot_check=False)
                d.update(kw)
                return argparse.Namespace(**d)

            # 1. Full conversion + full --check + --spot-check
            C.run_convert(mk_args(out_a))
            m_a = os.path.join(out_a, C.MODEL_FILENAME)
            e_a = os.path.join(out_a, C.ENGRAM_FILENAME)
            self.assertTrue(os.path.exists(m_a))
            self.assertTrue(os.path.exists(e_a))
            C.run_check(mk_args(out_a, check=True), full_bytes=True)
            C.run_check(mk_args(out_a, spot_check=True), full_bytes=False)

            # 2. Verify --vocab-from parity produces byte-identical model shard
            out_v = os.path.join(td, "out_v")
            C.run_convert(mk_args(out_v, vocab_from=m_a, model_only=True))
            self.assertTrue(filecmp.cmp(m_a, os.path.join(out_v, C.MODEL_FILENAME), shallow=False))

            # 3. Verify simulated remote streaming + --delete-source + mid-stream interrupt & resume!
            # Copy shards on demand into tmp_dir via mocked ensure_shard and chunked engram stream
            os.makedirs(out_b, exist_ok=True)
            real_ensure = C.ensure_shard
            dl_calls = []

            def fake_ensure(shard, src_dir, tmp_dir, repo, rev, dl_workers=4):
                dl_calls.append(shard)
                os.makedirs(tmp_dir, exist_ok=True)
                dst = os.path.join(tmp_dir, shard)
                if not os.path.exists(dst):
                    shutil.copy2(os.path.join(ckpt, shard), dst)
                return dst, True

            # Pre-seed .meta from ckpt so Source works with src=None completely offline
            shutil.copytree(os.path.join(out_a, ".meta"), os.path.join(out_b, ".meta"))
            for meta_fn in ("config.json", "model.safetensors.index.json", "tokenizer.json",
                            "tokenizer_config.json", "chat_template.jinja"):
                shutil.copy2(os.path.join(ckpt, meta_fn), os.path.join(out_b, ".meta", meta_fn))
            for fn in os.listdir(os.path.join(out_b, ".meta")):  # (derived from --src there: a download's names here)
                if fn.startswith("src-"):
                    os.rename(os.path.join(out_b, ".meta", fn), os.path.join(out_b, ".meta", fn.split("-", 2)[2]))
            # Interrupt after 2 shards on model conversion, then resume
            real_convert_keys = C.convert_keys
            seen_shards = [0]

            def interrupt_after_2(*a, **kw):
                if seen_shards[0] == 2:
                    raise RuntimeError("simulated mid-run crash")
                seen_shards[0] += 1
                return real_convert_keys(*a, **kw)

            with mock.patch.object(C, "ensure_shard", side_effect=fake_ensure), \
                    mock.patch.object(C, "convert_keys", side_effect=interrupt_after_2):
                with self.assertRaisesRegex(RuntimeError, "simulated mid-run crash"):
                    C.run_convert(mk_args(out_b, src=None, delete_source=True, model_only=True, prefetch=0))

            # Progress file must exist with 2 done shards, and tmp_shards must have deleted the 2 finished shards
            with open(os.path.join(out_b, C.MODEL_FILENAME + ".part.progress.json")) as f:
                prog = json.load(f)
            self.assertEqual(len(prog["done_shards"]), 2)
            # Resume model conversion
            with mock.patch.object(C, "ensure_shard", side_effect=fake_ensure):
                C.run_convert(mk_args(out_b, src=None, delete_source=True, model_only=True, prefetch=0))
            self.assertTrue(filecmp.cmp(m_a, os.path.join(out_b, C.MODEL_FILENAME), shallow=False))
            self.assertFalse(os.path.exists(os.path.join(out_b, ".tmp_shards")))

            # Test chunk-level Engram interrupt + resume with small chunk_bytes (256 bytes -> 8 chunks)
            src_obj = C.Source(mk_args(out_b, src=ckpt))
            elay = C.engram_layout(mk_args(out_b, src=ckpt), src_obj)
            epart = os.path.join(out_b, C.ENGRAM_FILENAME + ".part")
            eprog = C.load_progress(epart, C.init_gguf_file(epart, elay),
                                    {"done_layers": [], "done_chunks": {}, "max_bf16": 0.0})
            _, engram_entries = src_obj.categorized_shards()
            l_idx, key, sh = engram_entries[0]
            tab_off = elay.tensors[C.ENGRAM_TENSOR][0]
            # Write first 3 chunks manually and persist progress, then resume rest
            d0, hdr = src_obj.shard_header(sh)
            s_off, e_off = hdr[key]["data_offsets"]
            cb = 256
            efd = os.open(epart, os.O_RDWR)
            try:
                with open(os.path.join(ckpt, sh), "rb") as sf:
                    for ci in (0, 2, 4):
                        sf.seek(d0 + s_off + ci * cb)
                        C.pwrite_all(efd, sf.read(cb), tab_off + ci * cb)
                eprog["done_chunks"][str(l_idx)] = [0, 2, 4]
                C.save_progress(epart, eprog)
                eprog2 = C.load_progress(epart, C.init_gguf_file(epart, elay),
                                         {"done_layers": [], "done_chunks": {}, "max_bf16": 0.0})
                self.assertEqual(eprog2["done_chunks"][str(l_idx)], [0, 2, 4])
                C.stream_engram_layer(src_obj, l_idx, key, sh, efd, tab_off, epart, eprog2, workers=2, chunk_bytes=cb)
            finally:
                os.close(efd)
            os.rename(epart, os.path.join(out_b, C.ENGRAM_FILENAME))
            self.assertTrue(filecmp.cmp(e_a, os.path.join(out_b, C.ENGRAM_FILENAME), shallow=False))

            # Verify no corrupted byte slips past --check
            with open(os.path.join(out_b, C.MODEL_FILENAME), "r+b") as f:
                _, idx = C.open_gguf_index(os.path.join(out_b, C.MODEL_FILENAME))
                off = idx["blk.1.ffn_gate_exps.weight"][0]
                f.seek(off + 10)
                b = f.read(1)
                f.seek(off + 10)
                f.write(bytes([b[0] ^ 0xFF]))
            with self.assertRaises(AssertionError):
                C.run_check(mk_args(out_b, src=ckpt, check=True), full_bytes=True)

    def test_out_dir_keeps_one_source(self):
        """a second repo or revision into an output folder refused, whatever is there: its caches, parts or outputs"""
        A, B = "a" * 40, "b" * 40
        with tempfile.TemporaryDirectory() as td:
            ckpt = os.path.join(td, "ckpt")
            make_mini_checkpoint(ckpt)

            def args(out, rev=A, repo="r/one", src=ckpt, **kw):
                d = dict(repo=repo, revision=rev, src=src, vocab_from="", out_dir=os.path.join(td, out),
                         delete_source=False, model_only=False, engram_only=False, prefetch=0, dl_workers=1,
                         engram_workers=1, check=False, spot_check=False)
                return argparse.Namespace(**{**d, **kw})

            C.run_convert(args("full"))
            C.run_convert(args("full"))  # its own again: nothing to do
            C.run_check(args("full"), full_bytes=True)
            for other in (dict(rev=B), dict(repo="r/two")):
                for run in (C.run_convert, lambda a: C.run_check(a, full_bytes=True)):
                    with self.assertRaisesRegex(SystemExit, "r/one@" + A):
                        run(args("full", **other))

            # made before the stamp: the model's header names its source; without a model nothing does
            stamp = os.path.join(td, "full", ".meta", C.SOURCE_STAMP)
            os.remove(stamp)
            with self.assertRaisesRegex(SystemExit, "r/one@" + A):
                C.run_convert(args("full", rev=B))
            self.assertFalse(os.path.exists(stamp))
            C.run_convert(args("full"))
            self.assertTrue(os.path.exists(stamp))
            os.remove(stamp)
            os.rename(os.path.join(td, "full", C.MODEL_FILENAME), os.path.join(td, "full", C.MODEL_FILENAME + ".part"))
            with self.assertRaisesRegex(SystemExit, "r/one@" + A):
                C.run_convert(args("full", rev=B))
            for left in (C.ENGRAM_FILENAME, C.ENGRAM_FILENAME + ".part", ".meta/config.json", ".tmp_shards/x"):
                d = os.path.join(td, "left-" + os.path.basename(left))
                os.makedirs(os.path.dirname(os.path.join(d, left)))
                open(os.path.join(d, left), "w").close()
                with self.assertRaisesRegex(SystemExit, "does not say which"):
                    C.run_convert(args(d))

            with self.assertRaisesRegex(SystemExit, "commit"):  # a branch moves under a resume
                C.run_convert(args("main", rev="main", src=None))
            self.assertFalse(os.path.exists(os.path.join(td, "main")))

    def test_local_checkpoints_do_not_share_caches(self):
        """another --src under one repo and revision: its own Engram metadata and norm_query, not the first's"""
        with tempfile.TemporaryDirectory() as td:
            q = []
            for n in ("one", "two"):
                make_mini_checkpoint(os.path.join(td, n))
            for fn in os.listdir(os.path.join(td, "two")):
                if not fn.endswith(".safetensors"):
                    continue
                p = os.path.join(td, "two", fn)
                with C.SafeTensorsFile(p) as sf:
                    hit = [(sf.data0 + v["data_offsets"][0], v["data_offsets"][1] - v["data_offsets"][0])
                           for k, v in sf.header.items() if ".norm_query." in k]
                with open(p, "r+b") as f:
                    for off, n in hit:
                        f.seek(off)
                        f.write(bytes(n))
            for n in ("one", "two", "one"):
                a = argparse.Namespace(repo="r/x", revision="a" * 40, src=os.path.join(td, n),
                                       out_dir=os.path.join(td, "out"))
                q.append(np.concatenate(list(C.Source(a).norm_queries.values())))
            self.assertTrue(np.any(q[0]) and not np.any(q[1]))
            self.assertTrue(np.array_equal(q[0], q[2]))


if __name__ == "__main__":
    unittest.main()
