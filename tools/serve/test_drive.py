#!/usr/bin/env python3
"""drive.py's pack-config helpers: a drafter given in place of the pack's carries no feature of the pack's drafter
(osmos-serve refuses --drafter-feature beside inline MTP or another file)"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drive import Multi, drop_flag, override_flag, pack_serve_args, with_drafter  # noqa: E402

PACK = {"model": "/m.gguf", "drafter": "/df2.gguf", "drafter_feature": "hc_mixed"}


class DrafterOverride(unittest.TestCase):
    def test_pack_drafter_keeps_its_feature(self):
        self.assertEqual(pack_serve_args(PACK), ["--model", "/m.gguf", "--dspark", "/df2.gguf",
                                                 "--drafter-feature", "hc_mixed"])

    def test_int4_forwarded(self):
        self.assertIn("--int4", pack_serve_args({"model": "/m.gguf", "int4": True}))
        self.assertNotIn("--int4", pack_serve_args({"model": "/m.gguf", "int4": False}))
        dense = pack_serve_args({"model": "/m.gguf", "int4": "dense"})
        self.assertIn("--int4-dense", dense)
        self.assertNotIn("--int4", dense)

    def test_kv_q4_devices_cpu_threads_forwarded(self):
        args = pack_serve_args({"model": "/m.gguf", "kv_q4": True, "devices": "0,1", "cpu_threads": 24})
        self.assertEqual(args, ["--model", "/m.gguf", "--kv-q4", "--devices", "0,1", "--cpu-threads", "24"])
        off = pack_serve_args({"model": "/m.gguf", "kv_q4": False, "devices": "", "cpu_threads": 0})
        self.assertEqual(off, ["--model", "/m.gguf"])

    def test_with_drafter_drops_the_feature(self):
        cfg = with_drafter(PACK, "inline")
        self.assertEqual(pack_serve_args(cfg), ["--model", "/m.gguf", "--dspark", "inline"])
        self.assertEqual(PACK["drafter_feature"], "hc_mixed")  # the pack's own config untouched

    def test_override_dspark_drops_the_feature(self):
        self.assertEqual(override_flag(pack_serve_args(PACK), "--dspark", "inline"),
                         ["--model", "/m.gguf", "--dspark", "inline"])
        self.assertEqual(override_flag(["--picks", "a"], "--picks", "b"), ["--picks", "b"])

    def test_drop_and_override_equals_form(self):
        args = ["--model=/m.gguf", "--dspark=/df2.gguf", "--drafter-feature=hc_mixed", "--kv-q8"]
        self.assertEqual(drop_flag(args, "--dspark", "--drafter-feature"), ["--model=/m.gguf", "--kv-q8"])
        self.assertEqual(override_flag(args, "--dspark", "inline"),
                         ["--model=/m.gguf", "--kv-q8", "--dspark", "inline"])

    def test_multi_wait_img_fails_fast_on_err(self):
        fake = (
            "import sys\n"
            "print('READY 4096 stop multi=2', flush=True)\n"
            "for line in sys.stdin:\n"
            "    s = line.strip()\n"
            "    if s == 'QUIT': break\n"
            "    if s.startswith('IMG rid='):\n"
            "        rid = s.split()[1].split('=', 1)[1]\n"
            "        print(f'ERR {rid} image unreadable', flush=True)\n"
        )
        with Multi(sys.executable, ["-u", "-c", fake]) as m:
            m.send_img(7, "0123456789abcdef", "/nope.png")
            with self.assertRaises(RuntimeError) as cm:
                m.wait_img(7, "0123456789abcdef", timeout=5)
            self.assertIn("image unreadable", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
