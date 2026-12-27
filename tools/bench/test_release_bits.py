#!/usr/bin/env python3
"""release_bits.py's verdicts, its runs stood in for (no GPU)."""
import contextlib
import io
import os
import stat
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import release_bits as rb  # noqa: E402


class ReleaseBits(unittest.TestCase):
    def go(self, moved=(), failed=(), expect=()):
        a = rb.parse(["--base", "old", "--new", "new", "--ids", "i", *[f"--expect={e}" for e in expect], "a=A", "b=B"])
        lines = []

        def runner(tree, pack, step, n, read):
            shard = pack[0]
            if (tree, shard, read) in failed:
                return None
            return (shard, step, n, read, tree if (shard, read) in moved else "")
        return rb.compare(a, runner, lines.append), lines

    def test_same(self):
        self.assertEqual(self.go(), (0, ["a: prompt same, decode same", "b: prompt same, decode same"]))

    def test_one_phase_moved(self):
        for read, line in ((True, "b: prompt CHANGED, decode same"), (False, "b: prompt same, decode CHANGED")):
            rc, lines = self.go(moved={("B", read)})
            self.assertEqual((rc, lines[1]), (1, line))

    def test_expected(self):
        rc, lines = self.go(moved={("B", True)}, expect=["b"])
        self.assertEqual((rc, lines[1]), (0, "b: prompt changed (expected), decode same"))
        rc, lines = self.go(moved={("A", True)}, expect=["b"])  # another's change is not covered
        self.assertEqual((rc, lines[1]), (1, "b: prompt same, decode same, (--expect: nothing changed)"))

    def test_failed_never_passes(self):
        for expect in ((), ("b",)):
            self.assertEqual(self.go(failed={("old", "B", True), ("new", "B", True)}, expect=expect)[0], 1)

    def test_arguments(self):
        for bad in (["a"], ["a="], ["a=A", "a=B"], ["--expect=c", "a=A"], ["a=A,x=1"], ["a=A,engram"], ["a=,engram=E"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                rb.parse(["--base", "o", "--ids", "i", *bad])

    def test_extras(self):
        a = rb.parse(["--base", "o", "--ids", "i", "a=A,drafter=D,engram=E", "b=B"])
        self.assertEqual(a.packs, [("a", ("A", {"DRAFTER": "D", "ENGRAM": "E"})), ("b", ("B", {}))])

    def test_run(self):
        """the prompt's run by READ alone, a caller's REF kept out; a failed or empty run no hash"""
        with tempfile.TemporaryDirectory() as d:
            exe = os.path.join(d, "x")
            with open(exe, "w") as f:
                f.write('#!/bin/sh\n[ "$1" = bad ] && { echo no >&2; exit 1; }\n[ "$1" = empty ] && { : > "$REF_OUT"; exit 0; }\n'
                        'echo "$READ/$REF/$DRAFTER/$*" > "$REF_OUT"\n')
            os.chmod(exe, os.stat(exe).st_mode | stat.S_IXUSR)
            os.environ["REF"] = "x"
            try:
                with contextlib.redirect_stderr(io.StringIO()):
                    h = [rb.run(exe, (s, x), "i", 4, 8, r, d) for s, x, r in (("m", {}, True), ("m", {}, True), ("m", {}, False), ("bad", {}, True),
                                                                    ("empty", {}, True), ("m", {"DRAFTER": "D"}, True))]
            finally:
                del os.environ["REF"]
            self.assertTrue(h[0] and h[0] == h[1] and h[2] and h[2] != h[0])
            self.assertEqual(h[3:5], [None, None])
            self.assertTrue(h[5] and h[5] != h[0])  # a pack's extra files reach the run
            self.assertEqual(os.listdir(d), ["x"])


if __name__ == "__main__":
    unittest.main()
