#!/usr/bin/env python3
"""tools/serve/keep_test.py - --keep (0.26.0: a pruned build, DeepSeek's) through osmos-serve.

  --keep 0 | -3 | 2.5 | x | auto | 2^32  refused before any model is read: a whole count of experts a layer
  --keep 288 without --picks             refused before any model is read: the experts ranked by nothing
  --keep 288 (a DeepSeek pack's picks)    ready; its NOTE says 288 a layer kept; a GEN answers
  --keep 385 | 5                          refused before a build is sized: the model's 6 to 384 a layer

    python tools/serve/keep_test.py [--model <first shard> --picks <file>] [--exe bin/osmos-serve]

without --model the refusals alone. exit 0: every check passed; 1: a check failed.
"""
import argparse
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drive import Engine  # noqa: E402

failed = []


def check(what, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        failed.append(what)


def refused(exe, args, why):
    """a start that never reads a model: its exit and its stderr"""
    p = subprocess.run([exe, *args], capture_output=True, text=True, timeout=60)
    return p.returncode != 0 and why in p.stderr, p.stderr.strip().splitlines()[-1:] if p.stderr else []


def kept(notes):
    m = [re.search(r"keep: (\d+) of (\d+) experts a layer", n) for n in notes]
    m = [x for x in m if x]
    return (int(m[-1].group(1)), int(m[-1].group(2))) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", default="bin/osmos-serve")
    ap.add_argument("--model")
    ap.add_argument("--picks")
    a = ap.parse_args()
    for v in ["0", "-3", "2.5", "x", "auto", "4294967296"]:
        ok, last = refused(a.exe, ["--model", "/nonexistent.gguf", "--keep", v], "--keep takes")
        check(f"--keep {v} refused before a model is read {last}", ok)
    ok, last = refused(a.exe, ["--model", "/nonexistent.gguf", "--keep", "288"], "--keep needs --picks")
    check(f"--keep without --picks refused before a model is read {last}", ok)
    if not a.model:
        return finish()
    base = ["--model", a.model, "--picks", a.picks, "--max-context", "8192", "--no-slots", "--no-fit-hint"]
    e = Engine(a.exe, base + ["--keep", "288"])
    k = kept(e.notes)
    check(f"--keep 288: ready, its NOTE {k}", k == (288, k[1] if k else 0) and k[1] > 288)
    r = e.gen([0] + list(range(1000, 1064)), 8)
    check(f"--keep 288: a GEN answers ({len(r.get('tokens', []))} tokens)", "err" not in r and len(r["tokens"]) == 8)
    e.quit()
    for v in ["385", "5"]:  # the model's bounds (its facts): refused before any build is sized
        ok, last = refused(a.exe, base + ["--keep", v], "a layer keeps 6 to 384")
        check(f"--keep {v} refused before sizing, the model's bounds said {last}", ok and "does not fit" not in last[0])
    return finish()


def finish():
    print(f"keep_test: {'FAILED ' + str(len(failed)) if failed else 'ok'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
