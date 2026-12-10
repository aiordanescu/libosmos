#!/usr/bin/env python3
"""tools/serve/vision_test.py - images through osmos-serve (DESIGN.md, "image input"): IMG gives each image (its rows the
image source's: --vision-rows, an encoder's rows kept by each image's hash - or --mmproj, the native encoder, osmos-serve
--vision), GEN's img= places them. over the oracle's cases (oracle/qwen_vision_dump.cpp's ids.txt, images.txt) and the
rows directory oracle/vision_rows.py makes (with --mmproj each image's placeholders as many as its IMG's grid says:
the encoder's size, not the oracle's):

  pieces    each case read whole (--max-tokens 4096) and in pieces of 64 (its images cut): the same greedy tokens
  prefix    a case again after the others (its conversation set aside: a slot, kept by its keys) and again at once
            (held): its prompt reused but its last token, the same tokens; then the same text with another image of the
            same grid (its own hash): reused no further than the image's first row - then the first again, its tokens
  lanes     --parallel 4: two image cases and two text prompts at once - each the tokens it has alone
  identity  (--mmproj) a conversation kept by one encoder (its projector, its --vision-tokens) found again by a restart
            with the same, never by one with another token cap: a slot's image rows its source's
  refusals  an image named but not given, an IMG of an image the source has no rows of (the encoder: bytes not their
            hash's), a GEN whose image rows are not one placeholder, IMG without its rid on a --parallel engine (the
            encoder: a file not an image) - each an ERR, the engine going on

    python tools/serve/vision_test.py --model <first shard> (--rows <rows dir> | --mmproj <projector>)
        --cases <oracle model dir> --images <the cases' images dir> [--exe bin/osmos-serve] [--max-new 24]

exit 0: every check passed; 1: a check failed; 2: the engine did not start.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drive import Engine, Multi, hash_tokens, read_ids  # noqa: E402

failed = []


def check(what, ok):
    print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
    if not ok:
        failed.append(what)


def fnv(b):
    h = 1469598103934665603
    for x in b:
        h = ((h ^ x) * 1099511628211) & 0xffffffffffffffff
    return "%016x" % h


def case(d, images):
    """a case's prompt: its ids, its images' (at, rows, png path, hash) - the png the case file names"""
    ids = read_ids(os.path.join(d, "ids.txt"))
    names = [l.split()[1] for l in open(os.path.join(images, os.path.basename(d) + ".case")) if l.startswith("image ")]
    imgs = []
    for k, line in enumerate(open(os.path.join(d, "images.txt"))):
        at, n = (int(x) for x in line.split()[:2])
        png = os.path.join(images, os.path.basename(names[k]))
        imgs.append((at, n, png, fnv(open(png, "rb").read())))
    return ids, imgs


def img_line(e, rid, h, path):
    e.p.stdin.write(f"IMG {'' if rid is None else f'rid={rid} '}{h} {path}\n")
    e.p.stdin.flush()


def give(e, imgs):
    """IMG each image (one engine, no rid): its answer's grid rows"""
    rows = []
    for at, n, png, h in imgs:
        img_line(e, None, h, png)
        f = e.p.stdout.readline().split()
        rows.append(int(f[2]) * int(f[3]) * int(f[4]) if f[:2] == ["IMG", h] else -1)
    return rows


def regrid(cases, rows):
    """each case's prompt with each image's placeholders as many as rows[png] (its IMG's grid: the encoder's)"""
    out = {}
    for n, (ids, imgs) in cases.items():
        new, at2, last = [], [], 0
        for at, k, png, h in imgs:
            new += ids[last:at]
            at2.append((len(new), rows[png], png, h))
            new += [ids[at]] * rows[png]
            last = at + k
        out[n] = (new + ids[last:], at2)
    return out


def ask(e, ids, imgs, max_new):
    extra = " img=" + ",".join(f"{at}:{h}" for at, _, _, h in imgs) if imgs else ""
    return e.gen(ids, max_new, 0, extra)


def identity(exe, model, mmproj, extra):
    """a slot's identity its image source's: the same encoder finds a kept conversation again, another token cap none"""
    import re
    import tempfile
    d = tempfile.mkdtemp(prefix="osmos-vision-identity-")
    base = ["--model", model, "--max-context", "4096", "--slot-dir", d, "--slot-min", "16"] + extra

    def kept(flags):
        e = Engine(exe, base + flags)
        m = [re.search(r"slots: (\d+) conversations kept", n) for n in e.notes]
        e.quit()
        m = [x for x in m if x]
        return int(m[-1].group(1)) if m else -1

    e = Engine(exe, base + ["--vision", mmproj])
    r = e.gen([0] + list(range(1000, 1063)), 4)
    e.quit()
    check(f"identity: a text conversation kept by an encoder's engine ({len(r.get('tokens', []))} tokens)",
          "err" not in r)
    same, other = kept(["--vision", mmproj]), kept(["--vision", mmproj, "--vision-tokens", "512"])
    check(f"identity: the same encoder finds it again ({same} kept)", same >= 1)
    check(f"identity: another token cap finds none ({other} kept)", other == 0)
    again = kept(["--vision", mmproj])
    check(f"identity: ... and leaves it for the first ({again} kept)", again >= 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--rows")
    src.add_argument("--mmproj", help="the native encoder's projector (osmos-serve --vision)")
    ap.add_argument("--cases", required=True)
    ap.add_argument("--images", required=True)
    ap.add_argument("--exe", default="bin/osmos-serve")
    ap.add_argument("--max-new", type=int, default=24)
    ap.add_argument("--other", help="another image of the first case's grid (its rows in --rows): the prefix's miss")
    ap.add_argument("--extra", default="", help="osmos-serve's flags besides (a big model's --stream-ngram)")
    a = ap.parse_args()
    names = sorted(n for n in os.listdir(a.cases) if os.path.exists(os.path.join(a.cases, n, "images.txt")))
    cases = {n: case(os.path.join(a.cases, n), a.images) for n in names}
    cases = {n: c for n, c in cases.items() if c[1]}
    import tempfile
    slots = tempfile.mkdtemp(prefix="osmos-vision-slots-")
    base = ["--model", a.model, "--max-context", "16384", "--slot-dir", slots, "--slot-min", "16"] + \
        (["--vision-rows", a.rows] if a.rows else ["--vision", a.mmproj]) + a.extra.split()
    if a.mmproj:
        print("identity: a slot's image source", flush=True)
        identity(a.exe, a.model, a.mmproj, a.extra.split())
    if a.mmproj:  # the encoder's grids: each image given once, its placeholders as many as its rows
        e = Engine(a.exe, base)
        grid = {}
        for n, (ids, imgs) in cases.items():
            for (at, k, png, h), r in zip(imgs, give(e, imgs)):
                grid[png] = r
        e.quit()
        check(f"the encoder's grids: {sorted(set(grid.values()))} rows", all(r > 0 for r in grid.values()))
        cases = regrid(cases, grid)
    alone = {}
    print("pieces: each case whole, then in pieces of 64 (its images cut)", flush=True)
    for step in ("4096", "64"):
        e = Engine(a.exe, base + ["--max-tokens", step])
        for n, (ids, imgs) in cases.items():
            rows = give(e, imgs)
            check(f"{n} (step {step}): each IMG its grid's rows ({rows})", rows == [r for _, r, _, _ in imgs])
            r = ask(e, ids, imgs, a.max_new)
            if "err" in r:
                check(f"{n} (step {step}): {r['err']}", False)
                continue
            if step == "4096":
                alone[n] = r["tokens"]
                print(f"    {n}: {len(r['tokens'])} tokens, hash {hash_tokens(r['tokens']):016x}", flush=True)
            else:
                check(f"{n}: read in pieces of 64, the tokens read whole", r["tokens"] == alone[n])
        if step == "4096":
            print("prefix: a case again, another image of its grid, the first again", flush=True)
            n0 = names[0] if names[0] in cases else next(iter(cases))
            ids, imgs = cases[n0]
            for how in ("its slot", "held"):
                give(e, imgs)
                r = ask(e, ids, imgs, a.max_new)
                check(f"{n0} again ({how}): reused {r.get('reused')} of {len(ids)} (all but its last), the same tokens",
                      r.get("reused") == len(ids) - 1 and r.get("tokens") == alone[n0])
            if a.other:
                at, rows, _, _ = imgs[0]
                other = [(at, rows, a.other, fnv(open(a.other, "rb").read()))] + imgs[1:]
                give(e, other)
                r = ask(e, ids, other, a.max_new)
                check(f"{n0} with another image of its grid: reused {r.get('reused')}, no further than the image's "
                      f"first row ({at})", "err" not in r and r.get("reused", 1 << 30) <= at)
                give(e, imgs)
                r = ask(e, ids, imgs, a.max_new)
                check(f"{n0} once more: its own tokens", r.get("tokens") == alone[n0])
            print("refusals", flush=True)
            ids, imgs = cases[n0]
            r = ask(e, ids, imgs, a.max_new)  # (no IMG first)
            check(f"an image named but not given: ERR ({r.get('err', '')[:60]})", "err" in r)
            img_line(e, None, "00000000deadbeef", imgs[0][2])
            f = e.p.stdout.readline().strip()
            check(f"an image the source has no rows of: ERR ({f[:60]})", f.startswith("ERR"))
            if a.mmproj:
                txt = os.path.join(a.images, n0 + ".case")
                img_line(e, None, fnv(open(txt, "rb").read()), txt)
                f = e.p.stdout.readline().strip()
                check(f"a file not an image: ERR ({f[:70]})", f.startswith("ERR"))
            give(e, imgs)
            bad = list(ids)
            bad[imgs[0][0] + 1] = bad[imgs[0][0] - 1]
            r = ask(e, bad, imgs, a.max_new)
            check(f"an image's rows not one placeholder: ERR ({r.get('err', '')[:60]})", "err" in r)
            r = ask(e, ids[:imgs[0][0]] + [ids[-1]], [], 4)
            check("the engine goes on: a text prompt answered", "err" not in r and r.get("tokens"))
            picks = list(cases.items())[:2]  # (the lanes' text prompts alone: one engine at a time on the GPU)
            texts = [ids[:imgs[0][0]] + [ids[-1]] for _, (ids, imgs) in picks]
            text_alone = [ask(e, t, [], a.max_new)["tokens"] for t in texts]
        e.quit()
    print("lanes: --parallel 4, two image cases and two text prompts at once", flush=True)
    m = Multi(a.exe, base + ["--max-tokens", "4096", "--parallel", "4"])
    for rid, (n, (ids, imgs)) in enumerate(picks, start=1):
        for at, _, png, h in imgs:
            img_line(m, rid, h, png)
    m.p.stdin.write(f"IMG {picks[0][1][1][0][3]} {picks[0][1][1][0][2]}\n")  # (no rid: refused, the engine going on)
    m.p.stdin.flush()
    import time
    time.sleep(1)
    for rid, (n, (ids, imgs)) in enumerate(picks, start=1):
        m.send(rid, ids, a.max_new, 0, " img=" + ",".join(f"{at}:{h}" for at, _, _, h in imgs))
    for k, t in enumerate(texts):
        m.send(10 + k, t, a.max_new)
    for rid, (n, _) in enumerate(picks, start=1):
        r = m.wait(rid)
        check(f"{n} beside three others: its tokens alone", r.get("tokens") == alone[n])
    for k in range(len(texts)):
        r = m.wait(10 + k)
        check(f"text {k} beside three others: its tokens alone", r.get("tokens") == text_alone[k])
    m.quit()
    print(f"{'FAILED: ' + '; '.join(failed) if failed else 'all passed'}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
