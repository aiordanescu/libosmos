#!/usr/bin/env python3
"""tools/bench/release_bits.py - every pack's log-probs, the last release against this tree, bit for bit.

    python3 tools/bench/release_bits.py --base <last release's tree, built> --ids <ids.txt> \\
        [--new <tree>] [--expect NAME ...] NAME=<first shard>[,engram=<file>][,drafter=<file>] ...

The other tests hold a build against itself (its token counts, its streams, its drafts); a kernel shared by the
families can move one's bits and pass them all. This holds each pack against the last release: its prompt's kernels
(osmos_read, 256 tokens a step) and its decode's (osmos_batch, 4 a step), this tree's ekld built on each tree's
libraries. A pack that is meant to change is named by --expect: a difference there is told, and its absence too.
Exit 0: every pack as expected; 1: not, or a run failed. One GPU run at a time.
"""
import argparse
import hashlib
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PHASES = (("prompt", 256, 512, True), ("decode", 4, 64, False))  # name, tokens a step, tokens, by osmos_read


def verdict(base, new, expected):
    """(ok, word) for a phase's two hashes (None: the run failed)"""
    if base is None or new is None:
        return False, "FAILED"
    if base == new:
        return True, "same"
    return (True, "changed (expected)") if expected else (False, "CHANGED")


def build(tree, out):
    rocm = os.environ.get("ROCM", "/opt/rocm")
    subprocess.run([f"{rocm}/bin/hipcc", "-O2", f"-I{tree}/include", "--offload-arch=gfx1151",
                    f"{HERE}/tools/bench/ekld.hip", f"-L{tree}/lib", "-losmos_hip", "-losmos", "-lhsa-runtime64",
                    "-lpthread", "-lm", "-o", out], check=True)


def run(exe, pack, ids, step, n, read, tmp):
    """a run's log-probs' sha256, or None with the engine's last line on stderr"""
    ref = os.path.join(tmp, "logp.bin")
    env = {k: v for k, v in os.environ.items() if k not in ("REF", "DUMP", "READ", "ENGRAM", "DRAFTER")}
    env.update({"REF_OUT": ref}, **({"READ": "1"} if read else {}), **pack[1])
    p = subprocess.run([exe, pack[0], ids, str(step), str(n)], env=env, capture_output=True, text=True)
    try:
        if p.returncode or not os.path.getsize(ref):
            print((p.stderr.strip().splitlines() or [f"exit {p.returncode}"])[-1], file=sys.stderr)
            return None
        with open(ref, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()
    finally:
        if os.path.exists(ref):
            os.remove(ref)


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--new", default=HERE)
    ap.add_argument("--ids", required=True, help="token ids, comma separated, under every pack's vocabulary")
    ap.add_argument("--expect", action="append", default=[], metavar="NAME")
    ap.add_argument("packs", nargs="+", metavar="NAME=SHARD")
    a = ap.parse_args(argv)
    bad = [p for p in a.packs if not all(p.partition("="))]
    if bad:
        ap.error(f"not NAME=SHARD: {bad[0]}")
    packs = []
    for p in a.packs:
        name, spec = p.split("=", 1)
        shard, *extra = spec.split(",")
        env = dict(e.partition("=")[::2] for e in extra)
        if not shard or set(env) - {"engram", "drafter"} or not all(env.values()):
            ap.error(f"not a first shard[,engram=<file>][,drafter=<file>]: {spec}")
        packs.append((name, (shard, {k.upper(): v for k, v in env.items()})))
    a.packs = packs
    names = [n for n, _ in a.packs]
    if len(set(names)) != len(names):
        ap.error("a pack named twice")
    stray = set(a.expect) - set(names)
    if stray:
        ap.error(f"--expect {sorted(stray)[0]}: no such pack")
    return a


def compare(a, runner, out=print):
    """0 or 1, a line a pack; runner(tree, pack, step, n, read) -> hash or None"""
    rc = 0
    for name, pack in a.packs:
        words, moved = [], False
        for phase, step, n, read in PHASES:
            b, c = runner(a.base, pack, step, n, read), runner(a.new, pack, step, n, read)
            ok, word = verdict(b, c, name in a.expect)
            moved |= b != c
            rc |= not ok
            words.append(f"{phase} {word}")
        if name in a.expect and not moved:
            words.append("(--expect: nothing changed)")
        out(f"{name}: {', '.join(words)}")
    return int(rc)


def main(argv=None):
    a = parse(argv)
    with tempfile.TemporaryDirectory(dir=os.environ.get("TMPDIR", os.path.expanduser("~/.cache"))) as tmp:
        exes = {t: os.path.join(tmp, f"ekld{i}") for i, t in enumerate(dict.fromkeys((a.base, a.new)))}
        for tree, exe in exes.items():
            build(tree, exe)
        return compare(a, lambda tree, *r: run(exes[tree], r[0], a.ids, *r[1:], tmp),
                       lambda s: print(s, flush=True))


if __name__ == "__main__":
    sys.exit(main())
