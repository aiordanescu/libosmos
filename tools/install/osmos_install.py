#!/usr/bin/env python3
"""osmos-install: from a stock Strix Halo to a pack one can talk to.

    tools/install/osmos_install.py --list
    tools/install/osmos_install.py osmos-evo-1214 [qwen4-35b-a3b-fp8] [--models DIR] [--have DIR ...] [--trust-size]
                                   [--abliterated|--liberated] [--q5k-dense] [--q8-dense] [--calib IMATRIX] [--int4|--int4-dense] [--vision] [--dflash2]
                                   [--recur [CHECKPOINT] [--recur-passes T] [--recur-cd OMEGA]
                                    [--recur-prompt-split]]
                                   [--rig [--rig-default yes|no|ask]] [--serve] [--no-build] [--dry-run]
    tools/install/osmos_install.py --doctor [--models DIR]

the packs and their files: packs.json beside this (every file pinned to a commit and its SHA-256). each file taken
from the user's own (--have: any file of its bytes and hash under those directories, renamed or not) or downloaded
at its commit and checked; the engine built from this checkout; each pack laid out under --models (its shards, the
Engram table as its slot, the picks, the drafter - DSpark's directory, or Qwen's MTP head - the overlay if
--abliterated, a looped adapter if --recur, the vision projector if --vision (image input: Qwen4's and Qwen3.8's mmproj), the
DFlash2 drafter in place of the pack's own if --dflash2 (Qwen4's), osmos.json). then --rig registers it
in rig (~/.rig: a row rig launches, the default model only when asked; rig itself installed first when it is
not here - its install.sh at the manifest's pinned release, checked by SHA-256), --serve starts osmos-api. design: DESIGN.md,
"the installer"."""
import argparse
import os
import shutil
import subprocess
import sys
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import doctor  # noqa: E402
import fetch  # noqa: E402
import host  # noqa: E402
import layout  # noqa: E402
import manifest  # noqa: E402
import rig  # noqa: E402
import stamp
import userfiles  # noqa: E402
import versions  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
API = os.path.join(ROOT, "bin", "osmos-api")


def own_version(path=os.path.join(ROOT, "include", "osmos", "version.h")):
    """this checkout's osmos version (OSMOS_VERSION)"""
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.startswith("#define OSMOS_VERSION "):
                return line.split('"')[1]
    raise SystemExit(f"{path}: no OSMOS_VERSION")


def rig_target(cfg, ver, h, dev, build=lambda h, v: versions.build(h, v, versions.REPO)):
    """the osmos-api and config a new rig row names: <h>/<ver> (its release built there, or kept as it is) and the
    pack's config frozen for it (osmos.<ver>.json) - the shape --upgrade moves; dev (--rig-dev): this checkout's own
    osmos-api and osmos.json, a row no upgrade moves (a branch's, to test)"""
    if dev:
        return API, cfg
    try:
        build(h, ver)
    except versions.VersionError as x:
        raise SystemExit(f"--rig: osmos {ver} has no release to build ({x}); --rig-dev registers this checkout's own")
    return os.path.join(h, ver, "bin", "osmos-api"), versions.freeze(cfg, ver, own=True)
BUILD = [["git", "submodule", "update", "--init"],  # libevt (osmos-serve's loop)
         ["make", "-j"], ["make", "-j", "serve"], ["make", "-j", "api"]]  # the engine, osmos-serve, osmos-api


def find_rig():
    """rig on PATH, or where its install.sh lands it (RIG_BIN, else ~/.local/bin)"""
    at = os.path.join(os.environ.get("RIG_BIN") or os.path.expanduser("~/.local/bin"), "rig")
    return shutil.which("rig") or (at if os.access(at, os.X_OK) else None)


def download(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def run_sh(script, env):
    print("  rig not found: installing it with its own install.sh", flush=True)
    subprocess.run(["sh", "-s"], input=script, env=env, check=True)


def inputs(m, fid, made=lambda fid: False):
    """the published files a file takes: itself, or a derived one's inputs (the layout makes it from them) - a derived
    base's own in turn (0.8.0: evo-A's patch on evo-A's shards), none for one already made (made(fid): an install
    that has evo-A fetches the patch alone)"""
    d = m["files"][fid].get("derive")
    if not d:
        return [fid]
    if made(fid):
        return []
    if d["with"] == "gguf_assemble":
        return [i for b in d["base"] for i in inputs(m, b, made)] + manifest.deltas(d)
    if d["with"] == "adapter_mg":
        return [d["lora"], d["model"]]
    if d["with"] == "adapter_lora":
        return [d["lora"]] + ([d["model"]] if d.get("model") else [])
    return [d["patch"], d["key"]] + d["model"]


def needed(m, pids, abliterated, made=lambda fid: False, recur=None, vision=False, dflash2=False, q5k_dense=False,
           q8_dense=False, calib=None):
    ids = []
    for pid in pids:
        p = m["packs"][pid]
        if dflash2 and p.get("dflash2"):  # (its DFlash2 drafter in place of its own)
            p = manifest.with_dflash2(pid, p)
        for fid in p["shards"]:
            ids += inputs(m, fid, made)
        ids += [p["table"]["file"]] if p.get("table") else []
        ids += [p["engram"]] if p.get("engram") else []
        ids += [p["picks"]] if p.get("picks") else []
        if manifest.drafter_beside(p, recur):
            ids += p.get("drafter") or []
        ids += [p["lsa"]] if p.get("lsa") else []
        if abliterated and p.get("adapter"):
            ids += inputs(m, p["adapter"], made)
        elif abliterated and p.get("overlay"):
            ids += inputs(m, p["overlay"], made)
        lib_overlay = abliterated and not p.get("adapter") and bool(p.get("overlay"))
        if q5k_dense and p.get("dense_q5k") and not lib_overlay and not calib:
            ids += inputs(m, p["dense_q5k"], made)
        if q8_dense and p.get("dense_q8") and not lib_overlay and not calib:
            ids += inputs(m, p["dense_q8"], made)
        if recur is not None:
            ids += manifest.recur_choice(m, p, recur)[1]["files"]
        if vision and p.get("mmproj"):
            ids += [p["mmproj"]]
    return list(dict.fromkeys(ids))


def plan(m, ids, have, trust_size):
    """({id: the user's path}, [ids to fetch]) - or refused: one of ours not published and not found"""
    found, fetch_ids = {}, []
    for fid in ids:
        e = m["files"][fid]
        p = userfiles.find(e, have, trust_size) if have else None
        if p:
            found[fid] = p
            print(f"  have   {fid:16s} {p}")
        elif e.get("revision", "") is None:
            raise SystemExit(f"{fid} ({e['path']}): not published yet and not among your files (--have)")
        else:
            fetch_ids.append(fid)
            where = f"release {e['release']}" if "release" in e else e["repo"]
            print(f"  fetch  {fid:16s} {where}/{e['path']} ({e['bytes'] / 1e9:.1f} GB)")
    return found, fetch_ids


def fetch_bytes(m, fetch_ids, models):
    """the bytes the files to fetch still need on disk: each one's past what the cache holds (fetch.on_disk)"""
    return sum(m["files"][f]["bytes"] - fetch.on_disk(models, m["files"][f]) for f in fetch_ids)


def table_copy_bytes(m, packs, models, found, trust_size=False, reflink=None):
    """extra disk bytes needed for non-reflink Engram table copies under <models>/engram/ (0 when stamped in place or
    when the filesystem supports CoW reflinks)."""
    state = {}  # fid -> [src, ours, pub, cur, claimed_by_batch]
    copies = set()  # (fid, slot) already accounted for
    need = 0
    engram_dir = os.path.join(models, "engram")
    for pid in packs:
        t = m["packs"][pid].get("table")
        if not t:
            continue
        fid = t["file"]
        want = tuple(t["slot"])
        e = m["files"][fid]
        if fid not in state:
            ours = fid not in found
            src = found[fid] if not ours else os.path.join(fetch.cache(models, e), e["path"])
            pub = tuple(e["stamp"]) if "stamp" in e else None
            if os.path.exists(src):
                try:
                    cur = stamp.read(src)
                except (stamp.StampError, OSError):
                    cur = None
            else:
                cur = pub
            state[fid] = [src, ours, pub, cur, False]
        src, ours, pub, cur, batch_claimed = state[fid]
        if cur == want:
            state[fid][4] = True
            continue
        claimed = batch_claimed or (os.path.exists(src) and layout.table_claimed(models, src, exclude=(pid,)))
        if ours and pub is not None and cur == pub and not claimed:
            state[fid][3] = want
            state[fid][4] = True
            continue
        if (fid, want) in copies:
            continue
        copy = layout.table_copy_path(models, e, want)
        if os.path.exists(copy):
            try:
                if stamp.read(copy) == want and userfiles.matches(copy, e, trust_size):
                    copies.add((fid, want))
                    continue
            except (stamp.StampError, OSError):
                pass
        copies.add((fid, want))
        is_reflink = host.can_reflink(src, engram_dir) if reflink is None else reflink
        if not is_reflink:
            need += e["bytes"]
    return need


def gpu_need(m, packs):
    """the GPU memory the packs need to start (GiB): the largest of their gpu_gib, one never measured the measured
    machine's (host.GPU_GIB_MEASURED)"""
    return max(m["packs"][p].get("gpu_gib", host.GPU_GIB_MEASURED) for p in packs)


def check(ok_why):
    ok, why = ok_why
    print(f"  {'ok  ' if ok else 'FAIL'} {why}")
    return ok


def ask_default(choice, rid):
    if choice != "ask":
        return choice == "yes"
    if not sys.stdin.isatty():
        print(f"  rig's default model left as it is (not a terminal: --rig-default yes sets {rid})")
        return False
    return input(f"  make {rid} rig's default model? [y/N] ").strip().lower() in ("y", "yes")


CTX_MIN, CTX_MAX = 4096, 1 << 20  # osmos-api's --ctx bounds (tools/api/main.c)


def ctx_length(v):
    """--ctx's length: N, Nk (x 1,024) or Nm (x 1,048,576), within CTX_MIN .. CTX_MAX"""
    s = v.strip().lower()
    mul = 1024 if s.endswith("k") else 1 << 20 if s.endswith("m") else 1
    try:
        n = int(s[:-1] if mul > 1 else s) * mul
    except ValueError:
        n = 0
    if not CTX_MIN <= n <= CTX_MAX:
        raise argparse.ArgumentTypeError(f"{v}: a length from {CTX_MIN} to {CTX_MAX} (N, Nk or Nm: 524288, 512k, 1m)")
    return n


def recur_passes(v):
    """--recur-passes: the core's passes, a whole count within manifest.RECUR_PASSES (1: the stock model's bits)"""
    lo, hi = manifest.RECUR_PASSES
    try:
        n = int(v)
    except ValueError:
        n = 0
    if not lo <= n <= hi:
        raise argparse.ArgumentTypeError(f"{v}: a whole count of passes from {lo} to {hi} (1: the stock model)")
    return n


def recur_cd(v):
    """--recur-cd: LoopCD-Hidden's omega, a finite number (0: off)"""
    try:
        x = float(v)
    except ValueError:
        x = float("nan")
    if not abs(x) < 1e6:
        raise argparse.ArgumentTypeError(f"{v}: a number (LoopCD-Hidden's omega; 0 off)")
    return x


def recur_ask(m, a):
    """--recur's request ({checkpoint, passes, cd, prompt_split}, each or None for the pack's own), or None without
    --recur - refused before anything is fetched: a pack with no adapter, a checkpoint it has not, Prompt-Split for an
    adapter without it, an adapter the release --rig builds lacks, the NPU beside a looped core (T 2 or more:
    osmos-serve's builds refuse it)"""
    if a.recur is None:
        if a.recur_passes is not None or a.recur_cd is not None or a.recur_prompt_split:
            raise SystemExit("--recur-passes, --recur-cd and --recur-prompt-split are nothing without --recur")
        return None
    if not a.packs:
        raise SystemExit("--recur needs a pack name (put the pack before --recur, e.g. osmos_install.py qwen4-35b-a3b-fp8 --recur [CHECKPOINT])")
    want = {"checkpoint": a.recur or None, "passes": a.recur_passes, "cd": a.recur_cd,
            "prompt_split": True if a.recur_prompt_split else None}
    for pid in a.packs:
        try:
            _, _, passes, _, _, lid = manifest.recur_choice(m, m["packs"][pid], want)
        except manifest.ManifestError as x:
            raise SystemExit(f"--recur {pid}: {x}")
        if getattr(a, "npu", False) and passes > 1:
            raise SystemExit(f"--recur --npu {pid}: a looped core (T {passes}) runs on the GPU alone - the NPU's share of "
                             "the experts is not run under it; --npu without --recur, or --recur-passes 1")
        since = m["recur"][lid]["since"]
        if a.rig and not a.rig_dev and tuple(map(int, own_version().split("."))) < tuple(map(int, since.split("."))):
            raise SystemExit(f"--recur --rig {pid}: osmos {since} is the first release that runs the adapter (this is "
                             f"{own_version()}); --rig-dev registers this checkout's own")
    return want


def dflash2_ask(m, a, recur):
    """--dflash2 refused before anything is fetched: a pack with no DFlash2 drafter, or one beside --recur while this
    build runs none beside a looped adapter (drafter kind dflash2 not in manifest.RECUR_DRAFTERS)"""
    for pid in a.packs if a.dflash2 else []:
        p = m["packs"][pid]
        if not p.get("dflash2"):
            raise SystemExit(f"--dflash2: pack {pid} has no DFlash2 drafter (its own: {p.get('drafter_kind', 'dspark')})")
        if not manifest.drafter_beside(manifest.with_dflash2(pid, p), recur):
            raise SystemExit(f"--dflash2 --recur {pid}: this build runs no DFlash2 drafter beside a looped adapter - "
                             "one or the other")


def q5k_dense_ask(m, a):
    """--q5k-dense / --q8-dense / --calib validation before anything is fetched."""
    if a.q5k_dense and a.q8_dense:
        raise SystemExit("--q5k-dense / --q8-dense: mutually exclusive - pick one")
    if a.npu and a.q5k_dense:
        for pid in a.packs:
            if m["packs"][pid].get("npu") == "npu-lfm3":
                raise SystemExit(
                    f"--q5k-dense --npu {pid}: NPU dense kernels require Q8_0 weights - drop --q5k-dense or --npu")
    if a.calib is not None:
        if not a.calib:
            raise SystemExit("--calib: path cannot be empty")
        if not (a.q5k_dense or a.q8_dense):
            raise SystemExit("--calib requires --q5k-dense or --q8-dense")
        if not os.path.isfile(a.calib):
            raise SystemExit(f"--calib: file not found: {a.calib}")


def parser():
    ap = argparse.ArgumentParser(description="osmos-install: a pack from a stock Strix Halo, or from files you have")
    ap.add_argument("packs", nargs="*")
    ap.add_argument("--list", action="store_true", help="the packs and what each is")
    ap.add_argument("--manifest", default=os.path.join(HERE, "packs.json"))
    ap.add_argument("--models", default=os.path.expanduser("~/Models/osmos"), help="where packs are laid out")
    ap.add_argument("--have", nargs="+", action="extend", default=[], metavar="DIR",
                    help="directories of files you already have (more than one, or the flag again: each added)")
    ap.add_argument("--trust-size", action="store_true",
                    help="take your large files by bytes alone (small ones are hashed still)")
    ap.add_argument("--abliterated", "--liberated", dest="abliterated", action="store_true",
                    help="the pack's liberation / abliteration adapter or overlay (opt-in: DeepSeek-1214 & Muse-Glimmer runtime adapters compose with --q5k-dense/--int4; Qwen4 FP8 kl2 overlay)")
    ap.add_argument("--q5k-dense", dest="q5k_dense", action="store_true",
                    help="quantize eligible dense projections to tiled Q5_KR (engine-wide on-the-fly GPU quantization on all packs, or static dense_q5k overlay when available without --abliterated/--calib)")
    ap.add_argument("--q8-dense", dest="q8_dense", action="store_true",
                    help="quantize eligible dense projections to Q8_0 (engine-wide on-the-fly GPU quantization on all packs, or static dense_q8 overlay when available without --abliterated/--calib)")
    ap.add_argument("--calib", default=None, metavar="IMATRIX_GGUF",
                    help="optional llama.cpp-compatible GGUF v3 imatrix calibration file for --q5k-dense / --q8-dense (forces engine-wide dynamic dense quantization)")
    ap.add_argument("--recur", nargs="?", const="", default=None, metavar="CHECKPOINT",
                    help="the pack's looped adapter (opt-in): its checkpoint fetched and osmos.json's recur set. "
                         "DeepSeek-V4.1's R5-A (~126 MB): v41-000060, T 2, LoopCD off by default (the coda's adapters "
                         "on layers 36-37 alone: reasoning that closes where r5a-000300's sometimes never did), or "
                         "r5a-000300 (T 2, LoopCD off; ~141 MB), or r5a-000250 "
                         "(T 2, omega 0.3: tuned for sushi's STQ packs, word salad on these packs, #1). Qwen4-35B-A3B's: "
                         "the pack's first adapter's default, or loop4hc (0xBakeer's Loop4-HC v3.0, FP32 ~70 MB, T 3, "
                         "LoopCD off) or loop4hc-bf16 (~35 MB)")
    ap.add_argument("--recur-passes", type=recur_passes, default=None, metavar="T",
                    help="--recur's passes of the core, 1 to 8 (the checkpoint's own by default: 2)")
    ap.add_argument("--recur-cd", type=recur_cd, default=None, metavar="OMEGA",
                    help="--recur's LoopCD-Hidden omega (the checkpoint's own by default; 0 off)")
    ap.add_argument("--recur-prompt-split", action="store_true",
                    help="--recur's Prompt-Split (Loop4-HC's): a prompt read with every pass's bridges off, the "
                         "answer's tokens bridged (Uniform, every token bridged, by default)")
    ap.add_argument("--vision", action="store_true",
                    help="image input (opt-in): the pack's vision projector (mmproj) fetched and named in osmos.json")
    ap.add_argument("--dflash2", action="store_true",
                    help="the pack's DFlash2 block drafter (opt-in: Qwen4-35B-A3B's, unsloth's Q8_0 GGUF of RadixArk's "
                         "checkpoint) fetched and named osmos.json's drafter, in place of the inline MTP head")
    ap.add_argument("--int4", action="store_true",
                    help="opt-in whole-engine W4A4 (--int4): repack eligible dense + resident routed MoE experts to "
                         "W4H32 at load (gfx1151 iu4 WMMA; faster & lower VRAM, slight quality shift; incompatible with --npu); "
                         "osmos-serve refuses the pack if its routed experts do not fit as W4H32 (then --int4-dense)")
    ap.add_argument("--int4-dense", action="store_true",
                    help="--int4 with a MoE's routed experts kept in source precision (streamed or resident as the "
                         "budget gives): the same results on any machine, for a pack whose W4H32 experts do not fit")
    ap.add_argument("--npu", action="store_true",
                    help="the NPU beside the GPU for prompts (0.7.0, opt-in): its kernels fetched, osmos built with it")
    ap.add_argument("--ctx", type=ctx_length, default=None,
                    help="the context length, 4096 to 1M: N, Nk or Nm (the pack's own by default: DeepSeek's 1M, Qwen's 512K)")
    ap.add_argument("--rig", action="store_true", help="register each pack in rig (~/.rig/models.json), on this "
                    "version's release (built under ~/.local/share/osmos)")
    ap.add_argument("--rig-dev", action="store_true", help="with --rig: the row on this checkout's own osmos-api "
                    "(a branch's, to test; --upgrade does not move it)")
    ap.add_argument("--rig-home", default=os.environ.get("RIG_HOME", os.path.expanduser("~/.rig")))
    ap.add_argument("--rig-default", choices=("yes", "no", "ask"), default="ask")
    ap.add_argument("--serve", action="store_true", help="start osmos-api on the (first) pack")
    ap.add_argument("--port", type=int, default=None,
                    help="--serve's port (the first free one from 8091 by default: rig's rows' own may be serving)")
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--upgrade", nargs="?", const="latest", metavar="VERSION",
                    help="build osmos VERSION (the newest release by default) beside the others and move rig's rows to "
                         "it - the rows on the newest version built, or --rows (versions.py)")
    ap.add_argument("--rows", default=None, help="--upgrade's rig rows: ids, comma-separated, or all")
    ap.add_argument("--rollback", action="store_true", help="the last --upgrade's rows back where they were")
    ap.add_argument("--versions", action="store_true", help="the osmos versions built here and the rig rows on each")
    ap.add_argument("--prune", action="store_true", help="the versions no rig row runs (removed with --yes)")
    ap.add_argument("--yes", action="store_true", help="--prune: remove them")
    ap.add_argument("--dry-run", action="store_true", help="the checks and the plan, nothing written")
    ap.add_argument("--doctor", action="store_true",
                    help="the machine as osmos will run on it: every check, what to change (doctor.py)")
    return ap


def free_port(start, host="127.0.0.1"):
    """the first port from start nothing listens on (0.9.2: --serve took 8091 whatever held it - rig's first row)"""
    import socket
    for p in range(start, start + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind((host, p))
                return p
            except OSError:
                continue
    raise SystemExit(f"--serve: no free port from {start} (--port one)")


def versions_mode(a):
    """--upgrade, --rollback, --versions, --prune: osmos's versions side by side, rig's rows moved between them"""
    h = versions.home()
    try:
        if a.versions:
            print(f"osmos versions in {h} (rig's rows on each):")
            versions.report(a.rig_home, h)
        if a.upgrade:
            repo = subprocess.run(["git", "-C", ROOT, "remote", "get-url", "origin"], capture_output=True,
                                  text=True).stdout.strip() or versions.REPO
            ver = versions.latest(repo) if a.upgrade == "latest" else a.upgrade.lstrip("v")
            print(f"osmos {ver}:")
            versions.build(h, ver, repo, dry=a.dry_run)
            print("rig:")
            moved = versions.upgrade(a.rig_home, h, ver, a.rows, dry=a.dry_run)
            if a.dry_run:  # (0.12.2: --upgrade --dry-run had built the version and moved the rows)
                print(f"  {len(moved)} row(s) would move to {ver} - a dry run, nothing built or written")
            else:
                print(f"  {len(moved)} row(s) moved; rig starts them on {ver} at their next launch (a running one: "
                      f"restart it)" if moved else "  no row moved (--rows names them, or all)")
        if a.rollback:
            print("rig:")
            versions.rollback(a.rig_home, h, dry=a.dry_run)
        if a.prune:
            print(f"versions no rig row runs ({h}):")
            versions.prune(a.rig_home, h, a.yes and not a.dry_run)
    except (versions.VersionError, rig.RigError) as x:
        raise SystemExit(str(x))
    return 0


def rig_rooms(m, packs, ctx):
    """--rig: each pack's row refused before anything is fetched, where rig would refuse it after (0.11.2: a --ctx too
    small for a pack's reply reserve found once its files were down)"""
    for pid in packs:
        why = rig.room(ctx or m["packs"][pid]["settings"]["max_context"], m["packs"][pid]["rig"]["reserve"])
        if why:
            raise SystemExit(f"--rig {pid}: {why} - a larger --ctx, or none (the pack's own)")


def main():
    """the installer: a failure of a step (a download, the layout, rig, the build) one line, not a traceback (0.11.2)"""
    try:
        return run()
    except (fetch.FetchError, layout.LayoutError, rig.RigError, versions.VersionError) as x:
        raise SystemExit(f"osmos_install: {x}")
    except subprocess.CalledProcessError as x:
        raise SystemExit(f"osmos_install: the build failed ({' '.join(map(str, x.cmd))}, exit {x.returncode}) - "
                         "its output above says why; --no-build skips it")


def run():
    a = parser().parse_args()
    missing = [d for d in a.have if not os.path.isdir(d)]
    if missing:  # 0.9.2: passed over in silence - its files then fetched
        raise SystemExit("--have: no such directory: " + ", ".join(missing))
    if a.upgrade or a.rollback or a.versions or a.prune:
        return versions_mode(a)
    if a.doctor:
        checks = doctor.run(a.models)
        for level, why in checks:
            print(f"  {level:4s} {why}")
        fails = sum(level == doctor.FAIL for level, _ in checks)
        notes = sum(level == doctor.NOTE for level, _ in checks)
        print(f"{fails} to fix, {notes} to look at" if fails or notes else "as osmos was measured")
        return 1 if fails else 0
    m = manifest.load(a.manifest)
    for old in [p for p in a.packs if manifest.pack_id(m, p) != p]:
        print(f"  {old}: now {manifest.pack_id(m, old)}")
    a.packs = list(dict.fromkeys(manifest.pack_id(m, p) for p in a.packs))
    if a.list or not a.packs:
        if not a.list and (a.recur is not None or a.recur_passes is not None or a.recur_cd is not None or a.recur_prompt_split):
            recur_ask(m, a)
        for pid, p in m["packs"].items():
            print(f"{pid:12s} {p['title']}")
            if p.get("quality"):  # 0.6.6's reference (DESIGN.md): the distance from the model's own weights
                qd = p["quality"]
                print(f"{'':12s} quality: KL {qd.get('wiki_kld', '-')} on Wiki text, {qd.get('agent_kld', '-')} on agent "
                      f"traces (0 the model's own weights; lower is closer)")
            if p.get("dflash2"):  # (its DFlash2 drafter, opt-in)
                print(f"{'':12s} --dflash2: a DFlash2 block drafter ({m['files'][p['dflash2']]['path']}) in place of its "
                      f"{p.get('drafter_kind', 'dspark')} one")
            if p.get("dense_q5k"):  # (its Q5_K dense overlay, opt-in)
                print(f"{'':12s} --q5k-dense: a Q5_K dense overlay ({m['files'][p['dense_q5k']]['path']}, "
                      f"{m['files'][p['dense_q5k']]['bytes'] / 1e9:.2f} GB) for faster tiled decode and lower VRAM")
            if p.get("dense_q8"):  # (its Q8_0 dense overlay, opt-in)
                print(f"{'':12s} --q8-dense: a Q8_0 dense overlay ({m['files'][p['dense_q8']]['path']}, "
                      f"{m['files'][p['dense_q8']]['bytes'] / 1e9:.2f} GB) for faster decode and lower VRAM")
            for lid in manifest.pack_adapters(p):  # (its looped adapters, opt-in)
                l = m["recur"][lid]
                print(f"{'':12s} --recur: a looped adapter ({l['format']}), T {l['checkpoints'][l['default']]['passes']} "
                      f"({' | '.join(l['checkpoints'])})")
        return 0
    for pid in a.packs:
        if pid in m.get("deprecated", {}):
            raise SystemExit(f"pack {pid!r} is deprecated: {m['deprecated'][pid]}")
        if pid not in m["packs"]:
            raise SystemExit(f"no pack {pid!r}: --list names them")
    if a.int4 and a.int4_dense:
        raise SystemExit("--int4 --int4-dense: one or the other (--int4-dense is --int4 with source-precision experts)")
    if (a.int4 or a.int4_dense) and a.npu:
        raise SystemExit("--int4 --npu: whole-engine W4A4 runs on the GPU alone - cannot be combined with --npu")
    if a.rig:
        rig_rooms(m, a.packs, a.ctx)
    recur = recur_ask(m, a)
    print("the machine:")
    if not (check(host.gpu()) & check(host.gpu_memory(gpu_need(m, a.packs)))):
        raise SystemExit("not a machine osmos runs on as it is: the lines above say why")
    if a.npu:
        if not check(host.npu()):
            raise SystemExit("--npu: no NPU osmos can use here - the line above says why (without --npu the GPU runs it)")
        for pid in a.packs:
            if not m["packs"][pid].get("npu"):
                raise SystemExit(f"--npu: pack {pid} has no NPU kernels (the GPU alone runs it)")
    for pid in a.packs if a.vision else []:
        if not m["packs"][pid].get("mmproj"):
            raise SystemExit(f"--vision: pack {pid} has no vision projector (it reads text alone)")
    dflash2_ask(m, a, recur)
    q5k_dense_ask(m, a)
    print("the files:")
    made = lambda fid: layout.made(m, fid, a.models, a.have, a.trust_size)  # noqa: E731
    ids = list(dict.fromkeys(needed(m, a.packs, a.abliterated, made, recur=recur, vision=a.vision, dflash2=a.dflash2,
                                    q5k_dense=a.q5k_dense, q8_dense=a.q8_dense, calib=a.calib) +
                             ([m["packs"][p]["npu"] for p in a.packs] if a.npu else [])))
    found, fetch_ids = plan(m, ids, a.have, a.trust_size)
    for pid in a.packs if recur is not None else []:
        ck, _, passes, cd, split, _ = manifest.recur_choice(m, m["packs"][pid], recur)
        print(f"  recur  {pid}: {ck}, {passes} passes, LoopCD omega {cd:g}{', Prompt-Split' if split else ''}")
    copy_b = table_copy_bytes(m, a.packs, a.models, found, a.trust_size)
    if not check(host.disk(a.models, fetch_bytes(m, fetch_ids, a.models), copy_b)):
        raise SystemExit("not enough disk")
    if not check(host.tools(bool(fetch_ids), not a.no_build)):
        raise SystemExit("a tool missing: the line above says which")
    if a.dry_run:
        return 0
    if not a.no_build:
        print("the engine:")
        for cmd in BUILD:  # --npu: the HIP library and its binaries with XRT (NPU=1)
            subprocess.run(cmd + (["NPU=1"] if a.npu and cmd[0] == "make" else []), cwd=ROOT, check=True)
    get = fetch.fetcher(a.models)
    cfgs = []
    for pid in a.packs:
        print(f"the pack {pid}:")
        cfgs.append(layout.lay(m, pid, a.models, a.have, a.trust_size, a.abliterated, get, found, npu=a.npu, ctx=a.ctx,
                               recur=recur, vision=a.vision, dflash2=a.dflash2, q5k_dense=a.q5k_dense,
                               q8_dense=a.q8_dense, int4="dense" if a.int4_dense else a.int4, calib=a.calib))
        print(f"  {cfgs[-1]}")
    if a.rig:
        print("rig:")
        exe = rig.ensure(m["rig"], find_rig, download, run_sh)
        print(f"  {exe}")
        ver, h = own_version(), versions.home()
        for c in cfgs:
            cfg = layout.read_config(c)
            rid = m["packs"][cfg["pack"]]["rig"]["id"]  # (0.11.2: the prompt named 0.5.8's osmos-<pack>)
            api, cfg_path = rig_target(c, ver, h, a.rig_dev)
            row = rig.register(a.rig_home, cfg, api, cfg_path, ask_default(a.rig_default, rid), m["packs"][cfg["pack"]]["rig"])
            print(f"  {row['id']} on port {row['port']} in {a.rig_home}/models.json")
    if a.serve:
        if not os.path.exists(API):
            raise SystemExit(f"{API} is not built (make api)")
        port = a.port or free_port(rig.PORT_BASE)
        print(f"osmos-api on 127.0.0.1:{port}", flush=True)
        os.execv(API, [API, "--config", cfgs[0], "--port", str(port)])
    return 0


if __name__ == "__main__":
    sys.exit(main())
