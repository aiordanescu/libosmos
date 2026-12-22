#!/usr/bin/env python3
"""tools/serve/kv_pool_test.py - 4-tier shared KV cache pool pressure & strict FIFO admission on a real model:

  tier1     --kv-tokens 2048 (4 pages), --parallel 4, slots on: two finished IDLE lanes fill the pool; a 3rd
            prompt triggers Tier 1 LRU IDLE eviction (saved to Slots), answers bit-exact, and the evicted
            conversation's follow-up turn reloads from Slots bit-exact
  tier2     --kv-tokens 2560 (5 pages), --parallel 4: strict FIFO admission - while two 2-page lanes answer, a
            2-page prompt queues at wait[0], followed by a tiny 1-page prompt at wait[1]; wait[1] does NOT jump
            ahead of wait[0] (starvation-free), and all four answers match --parallel 1 bit-exact
  tier3     --kv-tokens 2048 (4 pages), --parallel 3, --max-tokens 64: two 500-tok prompts finish reading and enter
            ANSWERING while a 1000-tok prompt is still READING (2 pages); when the decoders cross 512, Tier 3
            preempts the READING lane (0 tokens emitted) back to wait[0]; all three finish bit-exact
  tier4     --kv-tokens 1536 (3 pages), --parallel 2: two 490-tok ANSWERING lanes both cross 512 with zero IDLE or
            READING lanes; Tier 4 refuses ONLY the youngest victim with `ERR <rid> KV cache pool full` (never
            FATAL), the older sibling finishes bit-exact, and a subsequent request succeeds cleanly
  tier4_end --kv-tokens 2048 (4 pages), --parallel 2: a 490-token prompt answering 600 crosses 512 (its 3rd page
            the last free one at 1024) while a 100-token one answers 534: the younger lane's last token pends in the
            very round the older one needs its 3rd page - the ending lane is no victim: it ends whole, its pages the
            older lane's, both bit-exact (0.22.0's first cut refused it, its last token lost)
  kv_gb     --kv-gb 0.02 + oversized prompt refusal (`past the KV cache pool`)
  readers   --kv-tokens 3584 (7 pages, each prompt's whole), --parallel 3, --max-tokens 128: a 490-token prompt read
            beside 1500- and 1400-token ones (marks at 700 and 600) - admitted together, no page held for its answer,
            which crosses 512 on the readers' pages: a read whose own next piece does not fit pauses (another reads, or
            the answers go on) - never refused, nor a sibling refused for it; all three bit-exact (0.22.0's first cut
            read the piece that did not fit and refused the 1400-token lane once it answered)
  storm     --kv-tokens 3072 (6 pages), --parallel 4, --max-tokens 64: 12 prompts (some with a mark mid-prompt, their
            pieces stopping at it) in two bursts, answers crossing pages while others read: no lane is ever refused
            while reading (a read pauses, or a younger read is preempted for an older one), only answering lanes may
            take `KV cache pool full`, every answer bit-exact (a refused one's tokens a prefix of its reference)

    python3 tools/serve/kv_pool_test.py (--config <osmos.json> | --model <first shard>) [--exe bin/osmos-serve]

exit 0: every check passed; 1: a check failed; 2: the engine did not start or bad arguments.
"""
import argparse
import os
import re
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drive import (  # noqa: E402
    Checker,
    Engine,
    Multi,
    install_signal_cleanup,
    load_pack_config,
    override_flag,
    pack_serve_args,
    read_ids,
)


def main():
    install_signal_cleanup()
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="osmos.json (or pack dir) supplying model and flags")
    ap.add_argument("--model")
    ap.add_argument("--exe", default="bin/osmos-serve")
    ap.add_argument("--prompts", default=os.path.expanduser("~/bench/osmos-prompts"))
    ap.add_argument("--osmos-flag", action="append", default=[], help="extra osmos-serve flag (repeatable)")
    a = ap.parse_args()

    model_args = []
    if a.config:
        cfg, _ = load_pack_config(a.config)
        model_args = pack_serve_args(cfg, include_drafter=False)
    if a.model:
        model_args = override_flag(model_args, "--model", a.model)
    if "--model" not in model_args:
        print("kv_pool_test: --model or --config with 'model' is required", file=sys.stderr)
        return 2

    chk = Checker("kv_pool_test")
    # Keep IDs strictly within every family's vocabulary (osmos1.7b has 128000 tokens; p8192 has DS4 IDs >= 128000)
    calib = [x for x in read_ids(f"{a.prompts}/calib16k.txt") if 10 <= x < 60000]
    gpl = [x for x in read_ids(f"{a.prompts}/p8192.txt") if 10 <= x < 60000]
    if len(calib) < 12000 or len(gpl) < 6000:
        print(f"kv_pool_test: prompts too short (calib={len(calib)}, gpl={len(gpl)})", file=sys.stderr)
        return 2

    # Distinct prompts (differ from token 0) sized to hit exact page counts (page = 512 tokens)
    p0 = [101] + calib[0:899]         # 900 tok -> 2 pages
    p1 = [102] + gpl[0:899]           # 900 tok -> 2 pages
    p2 = [103] + calib[2000:2899]     # 900 tok -> 2 pages
    p3 = [104] + calib[4000:4299]     # 300 tok -> 1 page
    q0 = [105] + calib[6000:6499]     # 500 tok -> 1 page, crosses 512 at decode token 13
    q1 = [106] + gpl[2000:2499]       # 500 tok -> 1 page, crosses 512 at decode token 13
    q2 = [107] + calib[8000:8999]     # 1000 tok -> 2 pages
    s0 = [108] + calib[10000:10489]   # 490 tok -> 1 page, crosses 512 at decode token 23
    s1 = [109] + gpl[4000:4489]       # 490 tok -> 1 page, crosses 512 at decode token 23
    e1 = [109] + gpl[4000:4099]       # 100 tok -> 1 page, crosses 512 at decode token 413

    rd = [(0, [201] + calib[0:489], 60, 0), (1, [202] + calib[3000:4499], 8, 700), (2, [203] + calib[6000:7399], 8, 600)]
    storm = []  # (rid, ids, max_new, mark): lengths across 1-3 pages, decodes crossing a page while others read
    for i, (off, n, max_new, mark) in enumerate([(0, 505, 48, 0), (1000, 1100, 24, 700), (2500, 450, 80, 0),
                                                  (3200, 980, 40, 600), (4300, 300, 64, 0), (4700, 1400, 16, 900),
                                                  (6200, 510, 60, 0), (6800, 760, 32, 515), (7700, 1020, 24, 0),
                                                  (8800, 640, 72, 400), (9500, 200, 40, 0), (9800, 1300, 20, 1100)]):
        storm.append((100 + i, [110 + i] + calib[off:off + n - 1], max_new, mark))

    base = model_args + ["--max-context", "8192", "--no-fit-hint"] + a.osmos_flag
    env = dict(os.environ)

    with tempfile.TemporaryDirectory(prefix="osmos-kvpool-") as tmp:
        print("reference: baseline hashes (--parallel 1, 8192-token pool)", flush=True)
        with Engine(a.exe, base + ["--no-slots", "--max-tokens", "512"], env) as e:
            ref = {
                "p0": e.gen(p0, 32),
                "p1": e.gen(p1, 32),
                "p2": e.gen(p2, 32),
                "p3": e.gen(p3, 16),
                "q0": e.gen(q0, 32),
                "q1": e.gen(q1, 32),
                "q2": e.gen(q2, 16),
                "s0": e.gen(s0, 40),
                "s0_long": e.gen(s0, 600),
                "e1": e.gen(e1, 534),  # (its 534th token printed in the round s0, fed at 1024, needs its 3rd page)
            }
            for k, v in ref.items():
                assert "err" not in v and len(v["tokens"]) > 0, f"reference {k} failed: {v}"
            for rid, ids, max_new, mark in storm:
                ref[rid] = e.gen(ids, max_new, extra=f" mark={mark}" if mark else "")
                assert "err" not in ref[rid] and len(ref[rid]["tokens"]) > 0, f"reference {rid} failed: {ref[rid]}"
            for rid, ids, max_new, mark in rd:
                ref[f"rd{rid}"] = e.gen(ids, max_new, extra=f" mark={mark}" if mark else "")
                assert "err" not in ref[f"rd{rid}"] and len(ref[f"rd{rid}"]["tokens"]) > 0
            p0_turn = p0 + ref["p0"]["tokens"] + gpl[5000:5040]
            # reference for p0_turn from p0's prompt point (matching slot restore)
            e.gen(p0, 8)
            ref["p0_turn"] = e.gen(p0_turn, 16)
            assert "err" not in ref["p0_turn"] and len(ref["p0_turn"]["tokens"]) > 0

        # 1. Tier 1: IDLE eviction into Slots
        print("tier1: LRU IDLE eviction into Slots (--kv-tokens 2048, --parallel 4)", flush=True)
        with Multi(a.exe, base + ["--parallel", "4", "--kv-tokens", "2048", "--max-tokens", "512",
                                  "--slot-dir", f"{tmp}/slots", "--slot-min", "512"], env) as e:
            chk.check("tier1: startup NOTE reports 4-page (2048-token) pool",
                      any("NOTE kv-pool: 4 pages (2048 tokens," in n for n in e.notes))
            e.send(0, p0, 32)
            r0 = e.wait(0)
            e.send(1, p1, 32)
            r1 = e.wait(1)
            # Pool is now 4/4 full of IDLE lanes (p0 + p1); p2 (2 pages) must evict LRU idle lane (p0) into Slots
            e.send(2, p2, 32)
            r2 = e.wait(2)
            chk.check("tier1: p0, p1, p2 all bit-exact (no errors)",
                      "err" not in r0 and "err" not in r1 and "err" not in r2 and
                      r0["tokens"] == ref["p0"]["tokens"] and r1["tokens"] == ref["p1"]["tokens"] and
                      r2["tokens"] == ref["p2"]["tokens"])
            chk.check("tier1: idle lane eviction logged",
                      any("NOTE kv-pool: evicted idle lane" in n for n in e.notes))
            # Now p0's next turn should reload p0 from Slots and answer bit-exact
            e.send(3, p0_turn, 16)
            r3 = e.wait(3)
            chk.check(f"tier1: evicted p0 reloaded from Slots (reused={r3.get('reused')} of {len(p0) - 1}) and bit-exact",
                      "err" not in r3 and r3.get("reused") == len(p0) - 1 and r3["tokens"] == ref["p0_turn"]["tokens"])

        # 2. Tier 2: Strict FIFO admission (no jumping wait[0])
        print("tier2: strict FIFO admission (--kv-tokens 2560 = 5 pages, --parallel 4)", flush=True)
        with Multi(a.exe, base + ["--parallel", "4", "--kv-tokens", "2560", "--max-tokens", "512", "--no-slots"],
                   env) as e:
            e.send_many([(0, p0, 32, 0), (1, p1, 32, 0)])  # 2 + 2 = 4 pages admitted
            e.wait(0, until=lambda r: len(r["tokens"]) >= 1 or "done" in r or "err" in r)
            # While 0 & 1 are ANSWERING (4 pages used, 1 free): send 2-page rid=2 (queues at wait[0]), then 1-page rid=3
            e.send_many([(2, p2, 32, 0), (3, p3, 16, 0)])
            g0, g1, g2, g3 = e.wait(0), e.wait(1), e.wait(2), e.wait(3)
            with e.cv:
                pp2s = [t for t, k, rid in e.log if k == "PP" and rid == 2]
                pp3s = [t for t, k, rid in e.log if k == "PP" and rid == 3]
        chk.check("tier2: strict FIFO preserved (rid=2 started reading before tiny rid=3)",
                  bool(pp2s) and bool(pp3s) and min(pp2s) < min(pp3s))
        chk.check("tier2: all 4 answers bit-exact",
                  "err" not in g0 and "err" not in g1 and "err" not in g2 and "err" not in g3 and
                  g0["tokens"] == ref["p0"]["tokens"] and g1["tokens"] == ref["p1"]["tokens"] and
                  g2["tokens"] == ref["p2"]["tokens"] and g3["tokens"] == ref["p3"]["tokens"])

        # 3. Tier 3: Lossless READING preemption & bit-exact resume
        print("tier3: lossless READING preemption (--kv-tokens 2048 = 4 pages, --parallel 3, --max-tokens 64)",
              flush=True)
        with Multi(a.exe, base + ["--parallel", "3", "--kv-tokens", "2048", "--max-tokens", "64", "--no-slots"],
                   env) as e:
            # All 3 arrive in one atomic burst (2 + 1 + 1 = 4 pages <= 4) with q2 (1000 tok) oldest: SRPT advances q0
            # and q1 ahead of q2, while the anti-starvation cap gives q2 a piece so it holds a page mid-read; when q0
            # and q1 cross 512 in ANSWERING, Tier 3 losslessly preempts q2 and resumes it bit-exact
            e.send_many([(2, q2, 16, 0), (0, q0, 32, 0), (1, q1, 32, 0)])
            r0, r1, r2 = e.wait(0), e.wait(1), e.wait(2)
            notes3 = list(e.notes)
        chk.check("tier3: READING preemption triggered",
                  any("NOTE kv-pool: preempted reading lane" in n for n in notes3))
        chk.check("tier3: all 3 answers (including preempted q2) bit-exact, zero errors",
                  "err" not in r0 and "err" not in r1 and "err" not in r2 and
                  r0["tokens"] == ref["q0"]["tokens"] and r1["tokens"] == ref["q1"]["tokens"] and
                  r2["tokens"] == ref["q2"]["tokens"])

        # 4. Tier 4: Clean single-lane refusal (youngest ANSWERING victim), older sibling survives bit-exact
        print("tier4: single-lane clean refusal (--kv-tokens 1536 = 3 pages, --parallel 2)", flush=True)
        with Multi(a.exe, base + ["--parallel", "2", "--kv-tokens", "1536", "--max-tokens", "512", "--no-slots"],
                   env) as e:
            # Send both in one burst: s0 (1p) + s1 (1p) leave 1 reserve page so both enter ANSWERING; when both cross
            # 512 they need 4 total pages > 3 with zero IDLE or READING lanes -> Tier 4 refuses rid=1 alone
            e.send_many([(0, s0, 40, 0), (1, s1, 40, 0)])
            r0, r1 = e.wait(0), e.wait(1)
            chk.check(f"tier4: youngest lane (rid=1) cleanly refused ({r1.get('err', 'NO ERR')})",
                      "err" in r1 and "KV cache pool full" in r1["err"])
            chk.check("tier4: older sibling (rid=0) survived and finished bit-exact",
                      "err" not in r0 and r0["tokens"] == ref["s0"]["tokens"])
            # Engine must remain alive (NOT FATAL): oversized prompt refused cleanly, normal prompt succeeds
            e.send(2, calib[:2000], 8)
            rov = e.wait(2)
            chk.check(f"tier4: oversized prompt refused cleanly ({rov.get('err', 'NO ERR')})",
                      "err" in rov and "KV cache pool" in rov["err"])
            e.send(3, p3, 16)
            rok = e.wait(3)
            chk.check("tier4: engine still healthy after refusal (subsequent request bit-exact)",
                      "err" not in rok and rok["tokens"] == ref["p3"]["tokens"])

        # 4b. Tier 4 never refuses a lane ending this round: its pages are the stepping lanes' after it ends
        print("tier4_end: an ending lane is no victim (--kv-tokens 2048 = 4 pages, --parallel 2)", flush=True)
        with Multi(a.exe, base + ["--parallel", "2", "--kv-tokens", "2048", "--max-tokens", "512", "--no-slots"],
                   env) as e:
            e.send_many([(0, s0, 600, 0), (1, e1, 534, 0)])
            r0, r1 = e.wait(0), e.wait(1)
            notes4b = list(e.notes)
        chk.check(f"tier4_end: the ending lane (rid=1) finished whole ({r1.get('err', 'no ERR')})",
                  "err" not in r1 and r1["tokens"] == ref["e1"]["tokens"])
        chk.check(f"tier4_end: the older lane (rid=0) took its pages and finished bit-exact ({r0.get('err', 'no ERR')})",
                  "err" not in r0 and r0["tokens"] == ref["s0_long"]["tokens"])
        chk.check("tier4_end: no lane refused", not any("refusing lane" in n for n in notes4b))

        # 4c. Tier 2: a read whose next piece does not fit pauses; no lane refused for it
        print("readers: pacing reads past an answer's page (--kv-tokens 3584 = 7 pages, --parallel 3, --max-tokens 128)",
              flush=True)
        with Multi(a.exe, base + ["--parallel", "3", "--kv-tokens", "3584", "--max-tokens", "128", "--no-slots"],
                   env) as e:
            e.send_many([(rid, ids, mx, 0, f" mark={mk}" if mk else "") for rid, ids, mx, mk in rd])
            got = {rid: e.wait(rid) for rid, _, _, _ in rd}
        chk.check(f"readers: no lane refused ({[got[r].get('err') for r in got if 'err' in got[r]]})",
                  not any("err" in r for r in got.values()))
        chk.check("readers: all three bit-exact",
                  all(got[rid]["tokens"] == ref[f"rd{rid}"]["tokens"] for rid in got))

        # 5. storm: mixed reads (marks, several pages) beside answers crossing pages, a tight pool
        print("storm: 12 prompts, marks, two bursts (--kv-tokens 3072 = 6 pages, --parallel 4, --max-tokens 64)",
              flush=True)
        with Multi(a.exe, base + ["--parallel", "4", "--kv-tokens", "3072", "--max-tokens", "64", "--no-slots"],
                   env) as e:
            e.send_many([(rid, ids, max_new, 0, f" mark={mark}" if mark else "")
                         for rid, ids, max_new, mark in storm[:6]])
            e.wait(storm[0][0])
            e.send_many([(rid, ids, max_new, 0, f" mark={mark}" if mark else "")
                         for rid, ids, max_new, mark in storm[6:]])
            got = {rid: e.wait(rid) for rid, _, _, _ in storm}
            alive = e.p.poll() is None
        bad_err, read_err, wrong = [], [], []
        for rid, ids, _, _ in storm:
            r, want = got[rid], ref[rid]["tokens"]
            read_whole = any(int(f[2]) == len(ids) for f in r["pp"])
            if "err" in r:
                if "KV cache pool full" not in r["err"]:
                    bad_err.append(r["err"])
                elif not read_whole:
                    read_err.append(rid)
                if r["tokens"] != want[:len(r["tokens"])]:
                    wrong.append(rid)
            elif r["tokens"] != want:
                wrong.append(rid)
        refused = sum("err" in got[rid] for rid, _, _, _ in storm)
        chk.check(f"storm: engine alive, no error but KV cache pool full ({bad_err[:2]})", alive and not bad_err)
        chk.check(f"storm: no lane refused while reading ({read_err})", not read_err)
        chk.check(f"storm: every answer bit-exact or a refused one's prefix ({wrong}; {refused} refused)", not wrong)

        # 6. --kv-gb sizing
        print("kv_gb: --kv-gb 0.02 pool sizing", flush=True)
        with Engine(a.exe, base + ["--kv-gb", "0.02", "--no-slots", "--max-tokens", "512"], env) as e:
            note = next((n for n in e.notes if n.startswith("NOTE kv-pool:")), "")
            m = re.search(r"NOTE kv-pool: (\d+) pages \(\d+ tokens, ([\d.]+) GiB", note)
            chk.check(f"kv_gb: sized within 0.02 GiB ({note})",
                      m is not None and int(m.group(1)) >= 1 and float(m.group(2)) <= 0.021)
            rg = e.gen(p3, 16)
            chk.check("kv_gb: generation bit-exact", "err" not in rg and rg["tokens"] == ref["p3"]["tokens"])

    return chk.exit_code()


if __name__ == "__main__":
    sys.exit(main())
