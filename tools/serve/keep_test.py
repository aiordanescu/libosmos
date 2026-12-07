#!/usr/bin/env python3
"""tools/serve/keep_test.py - --keep (0.26.0: a pruned build, DeepSeek's) through osmos-serve.

  --keep 0 | -3 | 2.5 | x | 4294967295   refused before any model is read: a whole count of 1 or more, or auto
  --keep 288 without --picks             refused before any model is read: the experts ranked by nothing
  --keep 288 (a DeepSeek pack's picks)    ready; its NOTE says 288 a layer kept; a GEN answers
  --keep auto                             ready; its NOTE says the experts a layer kept: half a layer's or more, under
                                          all of them when the model's experts do not fit whole - the GPU filled to
                                          the sizing's window; the next start the same keep, frozen in the sizing hint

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
    for v in ["0", "-3", "2.5", "x", "4294967295"]:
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
    hinted = ["--model", a.model, "--picks", a.picks, "--max-context", "8192", "--no-slots", "--keep", "auto"]
    e = Engine(a.exe, hinted)
    k = kept(e.notes)
    left = [float(x) for n in e.notes for x in re.findall(r"sized to this GPU: [\d.]+ GiB \(([\d.]+) GiB left free", n)]
    check(f"--keep auto: ready, its NOTE {k}", k is not None and 2 * k[0] >= k[1] and k[0] < k[1])
    check(f"--keep auto fills the GPU: {left} GiB left free (the headroom's 1 and a slack's 0.5 at most)",
          len(left) == 1 and left[0] <= 1.5 + 0.5)  # (a keep a layer more: ~0.37 GB - within the window's step)
    e.quit()
    e = Engine(a.exe, hinted)  # the next start: the first's keep, frozen in the sizing hint - the same model
    k2, frozen = kept(e.notes), [n for n in e.notes if "frozen" in n]
    check(f"--keep auto again: the first start's {k} frozen {k2} ({frozen[:1]})", k2 == k and len(frozen) == 1)
    e.quit()
    return finish()


def finish():
    print(f"keep_test: {'FAILED ' + str(len(failed)) if failed else 'ok'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
