#!/usr/bin/env python3
"""tools/serve/slot_test.py - the kept conversations (osmos-serve's slots, --no-slots / --slot-*; maya #356's slot_keep_test.py, ported):
a request that does not continue the conversation in the engine takes back the kept one it continues, so A, B, A's
next turn reads only A's new tokens - and answers with the bits of A never set aside (the answers' token hashes
compared; maya's test compared greedy tokens). a turn read from token 0 is another computation: its answer tokens
then go through a prompt step's experts (WMMA), not the decode's (the lane) - the same in both engines.

    python3 tools/serve/slot_test.py (--config <osmos.json> | --model <first shard>) [--picks <file>]
        [--drafter <dir|inline>] [--exe bin/osmos-serve]

  reference A, its next turn in place, B, the turn again  slots off: the turn continues A in place (the bits a
                                                        conversation never set aside answers with); after B, the
                                                        turn reads from token 0
  in-run   A, B, A's next turn, one process             the turn reuses A's point (all but A's last token: a kept
                                                        conversation its prompt's, 0.7.5), the reference's bits
  kept     A, B, then QUIT                              the folder keeps both (2 .bin + 2 .meta) under its default cap
  restart  A's next turn alone, a new process           the same reuse, from the folder; the same bits (greedy and,
                                                        with --dspark/--drafter, drafted)
  evict    A, B, C into a folder capped at A+B's bytes   the least recently used (A) gone, B and C kept

  shared   A, then two others that start as A does       the first reads its start whole and keeps it, the second
                                                        reuses it: its answer the bits of one read from token 0
                                                        (greedy and, with --dspark/--drafter, drafted)

the prompts are real text (the bench's token files: ~/bench/osmos-prompts), A and B different texts from their
second token. exit 0: every check passed; 1: a check failed; 2: the engine did not start or bad arguments.
"""
import argparse
import os
import shutil
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drive import (  # noqa: E402
    Checker,
    Engine,
    hash_tokens,
    install_signal_cleanup,
    load_pack_config,
    override_flag,
    pack_serve_args,
    read_ids,
)


def files(d, ext):
    return sorted(f for f in os.listdir(d) if f.startswith("slot-") and f.endswith(ext))


def main():
    install_signal_cleanup()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="osmos.json (or pack dir) supplying model/drafter/flags")
    ap.add_argument("--model")
    ap.add_argument("--picks")
    ap.add_argument("--dspark", "--drafter", dest="dspark")
    ap.add_argument("--exe", default="bin/osmos-serve")
    ap.add_argument("--prompts", default=os.path.expanduser("~/bench/osmos-prompts"))
    ap.add_argument("--b-file", help="B's and the turn's text (default: the prompts' p8192.txt)")
    ap.add_argument("--ram-gb", help="--slot-ram-gb: 0 sets every conversation aside streamed to the folder")
    ap.add_argument("--budget", help="GiB (a streaming family's; default: its own sizing)")
    ap.add_argument("--osmos-flag", action="append", default=[], help="extra osmos-serve flag (repeatable)")
    a = ap.parse_args()

    model_args = []
    has_drafter = bool(a.dspark)
    if a.config:
        cfg, _ = load_pack_config(a.config)
        model_args = pack_serve_args(cfg, include_drafter=True)
        has_drafter = has_drafter or bool(cfg.get("drafter"))
    if a.model:
        model_args = override_flag(model_args, "--model", a.model)
    if a.picks:
        model_args = override_flag(model_args, "--picks", a.picks)
    if a.dspark:
        model_args = override_flag(model_args, "--dspark", a.dspark)
    if "--model" not in model_args:
        print("slot_test: --model or --config with 'model' is required", file=sys.stderr)
        return 2

    chk = Checker("slot_test")
    calib, gpl = read_ids(f"{a.prompts}/calib16k.txt"), read_ids(a.b_file or f"{a.prompts}/p8192.txt")
    A, B, C = calib[:12000], gpl[:8000], calib[12000:16000]
    shared = next((i for i, (x, y) in enumerate(zip(A, B)) if x != y), min(len(A), len(B)))
    if shared > 1:  # the checks hold only for texts apart from their second token
        print(f"A and B share their first {shared} tokens: the texts overlap (--b-file another)", file=sys.stderr)
        return 2
    new = gpl[8000:8064]  # A's next turn: its prompt, its answer, then these
    args = model_args + ["--max-tokens", "2048", "--max-context", "65536", "--no-fit-hint"] + \
        (["--budget", a.budget] if a.budget else []) + a.osmos_flag

    def engine(keep, d, gb=None, shared=False):
        flags = ["--slot-dir", d] + ([] if keep else ["--no-slots"])
        if shared:
            flags += ["--slot-shared"]
        if gb is not None:
            flags += ["--slot-gb", str(gb)]
        if a.ram_gb is not None:
            flags += ["--slot-ram-gb", a.ram_gb]
        return Engine(a.exe, args + flags, dict(os.environ))

    with tempfile.TemporaryDirectory(prefix="osmos-slots-") as tmp:
        print("reference: A, its next turn continued in place, then B and the turn again (slots off)", flush=True)
        with engine(False, f"{tmp}/none") as e:
            ra = e.gen(A, 32)
            turn = A + ra["tokens"] + new
            apart = any(n.startswith("NOTE reads apart") for n in e.notes)
            held = len(A) - 1 if apart else len(A) + len(ra["tokens"]) - 1
            point = len(A) - 1
            rt = e.gen(turn, 32)
            rb = e.gen(B, 32)
            r0 = e.gen(turn, 32)
        chk.check(f"reference: the turn continues A in place (reused {rt.get('reused')} of {held})",
                  "err" not in rt and rt.get("reused") == held)
        chk.check(f"reference, slots off: after B the turn reads from token 0 (reused {r0.get('reused')}, {r0['s']:.1f} s)",
                  "err" not in r0 and r0.get("reused") == 0)
        ref_a, ref_b, ref_t = (hash_tokens(r["tokens"]) for r in (ra, rb, rt))
        print(f"        A {len(A)} tok: {ref_a:016x}; B {len(B)}: {ref_b:016x}; the turn {len(turn)} tok: {ref_t:016x}"
              f" (read from token 0: {hash_tokens(r0['tokens']):016x} - a prompt step's experts, not the decode's)",
              flush=True)

        print("in-run: A, B, A's next turn, one process", flush=True)
        kept = f"{tmp}/kept"
        with engine(True, kept) as e:
            r1a, r1b = e.gen(A, 32), e.gen(B, 32)
            r1t = e.gen(turn, 32)
        chk.check("in-run: A and B answer as the reference",
                  "err" not in r1a and "err" not in r1b and
                  hash_tokens(r1a["tokens"]) == ref_a and hash_tokens(r1b["tokens"]) == ref_b)
        chk.check(f"in-run: the turn reuses A's point ({r1t.get('reused')} of {point}), in {r1t['s']:.1f} s against "
                  f"{r0['s']:.1f} read from token 0", "err" not in r1t and r1t.get("reused") == point)
        chk.check(f"in-run: the turn's answer the reference's bits ({hash_tokens(r1t['tokens']):016x})",
                  "err" not in r1t and hash_tokens(r1t["tokens"]) == ref_t)

        print("kept: A, B, then QUIT (a fresh folder)", flush=True)
        kept = f"{tmp}/kept2"
        with engine(True, kept) as e:
            e.gen(A, 32)
            e.gen(B, 32)
        bins, metas = files(kept, ".bin"), files(kept, ".meta")
        size = sum(os.path.getsize(os.path.join(kept, f)) for f in bins)
        chk.check(f"kept: the folder holds A and B ({len(bins)} .bin, {len(metas)} .meta, {size / 2**20:.1f} MiB)",
                  len(bins) == 2 and len(metas) == 2)
        chk.check("kept: the folder under the default --slot-gb (16)", size <= 16 * 2**30)

        print("restart: A's next turn alone, a new process", flush=True)
        kept_d = f"{tmp}/kept-drafted"
        shutil.copytree(kept, kept_d)
        with engine(True, kept) as e:
            note = next((n for n in e.notes if n.startswith("NOTE slots:")), "")
            r2 = e.gen(turn, 32)
        chk.check(f"restart: {note[11:]}", "2 conversations" in note)
        chk.check(f"restart: the turn reuses A from the folder ({r2.get('reused')} of {point}), in {r2['s']:.1f} s",
                  "err" not in r2 and r2.get("reused") == point)
        chk.check("restart: the turn's answer the reference's bits",
                  "err" not in r2 and hash_tokens(r2["tokens"]) == ref_t)
        if has_drafter:
            with engine(True, kept_d) as e:
                r3 = e.gen(turn, 32, spec=1)
            chk.check(f"restart, drafted: the turn reuses A ({r3.get('reused')}), its answer the reference's bits",
                      "err" not in r3 and r3.get("reused") == point and hash_tokens(r3["tokens"]) == ref_t)

        print("evict: A, B, C into a folder capped at A+B's bytes", flush=True)
        ev = f"{tmp}/evict"
        cap_gb = max(size / 2**30 * 1.02, 0.001)
        with engine(True, ev, cap_gb) as e:
            e.gen(A, 32)
            e.gen(B, 32)
            e.gen(C, 32)
        with engine(True, ev, cap_gb) as e:
            rb2 = e.gen(B + rb["tokens"] + new, 8)  # B first: A's turn read after it sets B aside
            ra2 = e.gen(turn, 8)
        for name, r in (("B's turn", rb2), ("A's turn", ra2)):
            chk.check(f"evict: {name} answered{'' if 'err' not in r else ' - ' + r['err']}", "err" not in r)
        if "err" not in ra2 and "err" not in rb2:
            chk.check(f"evict: A gone (its turn reused {ra2.get('reused')}), B kept (its turn reused {rb2.get('reused')})",
                      ra2.get("reused") == 0 and rb2.get("reused") == len(B) - 1)

        print("shared: A, then D and E that start as A does", flush=True)
        n_sh = 6000
        D, E = A[:n_sh] + B[:3000], A[:n_sh] + C[:3000]
        E_short = A[:n_sh] + C[:64]
        modes = [0, 1] if has_drafter else [0]
        whole = []
        whole_short = None
        with engine(False, f"{tmp}/none2") as e:
            for m in modes:
                if m:
                    rsep = e.gen(B, 8)
                    chk.check("shared: separator prompt before drafted reference", "err" not in rsep)
                whole.append(e.gen(E, 32, spec=m))
            if has_drafter:
                rsep = e.gen(B, 8)
                chk.check("shared: separator prompt before short-suffix drafted reference", "err" not in rsep)
                whole_short = e.gen(E_short, 32, spec=1)
        shared = []
        shared_short = None
        for m in modes:
            with engine(True, f"{tmp}/shared{m}", shared=True) as e:
                e.gen(A, 8)
                rd = e.gen(D, 8, spec=m)
                chk.check(f"shared{', drafted' if m else ''}: D reads the start whole ({rd.get('reused')} reused)",
                          "err" not in rd and rd.get("reused") == 0)
                shared.append(e.gen(E, 32, spec=m))
                if m == 1:
                    shared_short = e.gen(E_short, 32, spec=1)
        for m, r, w in zip(modes, shared, whole):
            how = ", drafted" if m else ""
            chk.check(f"shared{how}: E reuses it ({r.get('reused')} of {n_sh}), in {r['s']:.1f} s against {w['s']:.1f}",
                      "err" not in r and r.get("reused") == n_sh)
            chk.check(f"shared{how}: E's answer the bits of E read from token 0",
                      "err" not in r and "err" not in w and hash_tokens(r["tokens"]) == hash_tokens(w["tokens"]))
        if has_drafter and shared_short is not None and whole_short is not None:
            chk.check(f"shared, short-suffix drafted: reuses {shared_short.get('reused')} of {n_sh}, drafted={shared_short.get('drafted')}",
                      "err" not in shared_short and shared_short.get("reused") == n_sh and
                      (whole_short.get("drafted", 0) == 0 or shared_short.get("drafted", 0) > 0))
            chk.check("shared, short-suffix drafted: answer matches read from token 0",
                      "err" not in shared_short and "err" not in whole_short and
                      hash_tokens(shared_short["tokens"]) == hash_tokens(whole_short["tokens"]))

    return chk.exit_code()


if __name__ == "__main__":
    sys.exit(main())
