"""a pack laid out: <models>/<pack>/ - its shards linked by their names, the Engram table as its shard slot, the
picks profile, the drafter (dspark/; an MTP head its one GGUF beside the shards), the overlay if asked, the vision
projector if asked (--vision: osmos.json's vision.mmproj), the DFlash2 drafter in place of the pack's own if asked
(--dflash2: osmos.json's drafter), osmos.json. each file the user's (found by userfiles) or
fetched at its pinned commit (`fetch(entry) -> path`); ours not yet published and not found: refused.

a table's stamp: one the installer fetched is stamped in place; a user's of another stamp than the slot is copied
(a reflink where the filesystem has them) under <models>/engram/ and the copy stamped - never a user's file written."""
import json
import shutil
import tarfile
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "convert"))
import gguf_assemble  # noqa: E402  (tools/convert: a delta's set, made where it is installed)
import overlay_q4x  # noqa: E402
import manifest  # noqa: E402  (a derived file's delta parts: manifest.deltas)
import stamp  # noqa: E402
import userfiles  # noqa: E402

_SHARD = re.compile(r"-(\d{5})-of-(\d{5})")


class LayoutError(Exception):
    pass


def _resolve(m, fid, have, trust_size, fetch, found=None):
    """(path, ours): ours - fetched by the installer (its to write). `found`: the user's files already matched (the
    plan's), by id"""
    e = m["files"][fid]
    p = (found or {}).get(fid) or (userfiles.find(e, have, trust_size) if have else None)
    if p:
        return p, False
    if e.get("revision", "") is None:
        raise LayoutError(f"{fid} ({e['path']}): not published yet and not among your files")
    if fetch is None:
        raise LayoutError(f"{fid} ({e['path']}): not among your files, and fetching is off")
    return fetch(e), True


def made(m, fid, models, have, trust_size=False):
    """a derived file already made: under <models>/derived/, or among the user's files - by the check the layout makes
    before it uses one (0.9.2: by its bytes alone, so a stale one passed the plan, failed the layout, and its inputs
    were fetched unplanned). its hash is computed once a run (userfiles._sha256)"""
    e = m["files"][fid]
    p = os.path.join(models, "derived", e["path"])
    return (os.path.exists(p) and userfiles.made_matches(p, e, trust_size)) or \
        bool(have and userfiles.find(e, have, False))


def _input(m, fid, models, have, trust_size, fetch, found):
    """an input's path: a published file's (the user's or fetched), a derived one's made (0.8.0: a patch's base)"""
    if "derive" in m["files"][fid]:
        return _derive(m, fid, models, have, trust_size, fetch, found)
    return _resolve(m, fid, have, trust_size, fetch, found)[0]


def _assemble(m, fid, models, have, trust_size, fetch, found):
    """a gguf_assemble set (tools/convert/gguf_assemble.py: a base's shards with a delta in, its shared bytes cloned
    where the filesystem has clones) made at once, every file of it under <models>/derived/ and checked against its own
    pinned SHA-256 - or refused with none of it left; fid's path"""
    d = m["files"][fid]["derive"]
    sibs = {f["derive"]["shard"]: k for k, f in m["files"].items()
            if f.get("derive", {}).get("with") == "gguf_assemble" and f["derive"]["base"] == d["base"]
            and f["derive"]["delta"] == d["delta"]}
    if sorted(sibs) != list(range(1, len(d["base"]) + 1)):
        raise LayoutError(f"{fid}: the set's files are not one for each of its base's shards")
    base = [_input(m, b, models, have, trust_size, fetch, found) for b in d["base"]]
    parts = manifest.deltas(d)
    delta = [_resolve(m, p, have, trust_size, fetch, found)[0] for p in parts]
    outs = [os.path.join(models, "derived", m["files"][sibs[i]]["path"]) for i in range(1, len(base) + 1)]
    print(f"  making {', '.join(sibs[i] for i in sorted(sibs))} from {len(base)} shards and {', '.join(parts)}",
          flush=True)
    try:
        gguf_assemble.assemble(base, outs, delta, log=lambda msg: print(f"    {msg}", flush=True))
    except (SystemExit, AssertionError, OSError) as x:
        for o in outs:
            if os.path.lexists(o):
                os.remove(o)
        raise LayoutError(f"{fid}: {x}")
    for i, o in zip(range(1, len(base) + 1), outs):
        if not userfiles.matches(o, m["files"][sibs[i]]):
            for o2 in outs:
                if os.path.lexists(o2):
                    os.remove(o2)
            raise LayoutError(f"{sibs[i]} ({m['files'][sibs[i]]['path']}): made, but not the pinned bytes and SHA-256 - "
                              "refused")
    for i, o in zip(range(1, len(base) + 1), outs):
        userfiles.stamp_made(o, m["files"][sibs[i]])
    return outs[d["shard"] - 1]


def _derive(m, fid, models, have, trust_size, fetch, found):
    """a derived file's path: the user's if they have it, else made from its inputs under <models>/derived/ - its
    bytes and SHA-256 the pinned ones, or refused with nothing of it left"""
    e = m["files"][fid]
    p = (found or {}).get(fid) or (userfiles.find(e, have, False) if have else None)  # (never checked here: hashed)
    if p:
        return p
    d = e["derive"]
    out = os.path.join(models, "derived", e["path"])
    # --trust-size: one made before was checked against its SHA-256 when made, and stamped; its bytes and a stamp of
    # the pinned SHA-256 take it again (a stale recipe's stamp, or none: hashed)
    if os.path.exists(out) and userfiles.made_matches(out, e, trust_size):
        return out
    os.makedirs(os.path.dirname(out), exist_ok=True)
    if d["with"] == "gguf_assemble":
        return _assemble(m, fid, models, have, trust_size, fetch, found)
    patch, _ = _resolve(m, d["patch"], have, trust_size, fetch, found)
    key, _ = _resolve(m, d["key"], have, trust_size, fetch, found)
    shards = [_resolve(m, s, have, trust_size, fetch, found)[0] for s in d["model"]]
    try:
        overlay_q4x.convert(shards, patch, key, d["mode"], out)
    except overlay_q4x.OverlayError as x:
        raise LayoutError(f"{fid}: {x}")
    if not userfiles.matches(out, e):
        os.remove(out)
        raise LayoutError(f"{fid} ({e['path']}): made, but not the pinned bytes and SHA-256 - refused")
    userfiles.stamp_made(out, e)
    return out


def _link(src, dst):
    if os.path.lexists(dst):
        os.remove(dst)
    os.symlink(src, dst)


def _table(m, pack, models, have, trust_size, fetch, first, found):
    t = pack["table"]
    no, count = t["slot"]
    names = _SHARD.search(first)
    if not names or int(names.group(2)) != count:
        raise LayoutError(f"the table's slot {no} of {count} is not the shards' ({first})")
    src, ours = _resolve(m, t["file"], have, trust_size, fetch, found)
    if stamp.read(src) != (no, count):
        if ours:
            stamp.write(src, no, count)
        else:
            os.makedirs(os.path.join(models, "engram"), exist_ok=True)
            base = os.path.basename(m["files"][t["file"]]["path"]).split(".gguf")[0]
            copy = os.path.join(models, "engram", f"{base}-{no}of{count}.gguf")
            if not (os.path.exists(copy) and stamp.read(copy) == (no, count) and
                    userfiles.matches(copy, m["files"][t["file"]], trust_size)):
                subprocess.run(["cp", "--reflink=auto", src, copy], check=True)
                stamp.write(copy, no, count)
            src = copy
    return src, _SHARD.sub(f"-{no:05d}-of-{count:05d}", first)


def _npu(tar, out):
    """the kernels' tarball unpacked into out (a directory a format and kind): its members plain files and directories
    under it, or refused with none of it written - no link, no absolute path, no .. """
    with tarfile.open(tar) as t:
        members = t.getmembers()
        for x in members:
            parts = x.name.split("/")
            if not (x.isfile() or x.isdir()) or x.name.startswith("/") or ".." in parts:
                raise LayoutError(f"{os.path.basename(tar)}: {x.name!r} is not a plain file under it - not unpacked")
        tmp = out + ".new"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        for x in members:
            if x.isdir():
                os.makedirs(os.path.join(tmp, x.name), exist_ok=True)
                continue
            os.makedirs(os.path.dirname(os.path.join(tmp, x.name)), exist_ok=True)
            with t.extractfile(x) as src, open(os.path.join(tmp, x.name), "wb") as dst:
                shutil.copyfileobj(src, dst)
    shutil.rmtree(out, ignore_errors=True)
    os.rename(tmp, out)


def lay(m, pid, models, have, trust_size, abliterated, fetch, found=None, npu=False, ctx=None, recur=None, vision=False,
        dflash2=False):
    """the pack's folder made; the path of its osmos.json. npu: its NPU kernels unpacked and named (0.7.0). ctx: the
    context length (--ctx, 0.7.3) in place of the pack's max_context - osmos.json's, so osmos-api and rig's row agree.
    recur: {checkpoint, passes, cd, prompt_split} (--recur; each or None for the pack's own): the looped adapter's
    checkpoint laid out under <pack>/recur/ and osmos.json's recur object naming it (its folder, or its .safetensors).
    vision: its projector (mmproj) linked beside the shards and osmos.json's vision naming it - image input, osmos-serve's
    native encoder (--vision). dflash2: its DFlash2 drafter (one GGUF) linked and osmos.json's drafter naming it, in
    place of the pack's own (--dflash2), and its dflash2_feature (if any) as osmos.json's drafter_feature"""
    pack = m["packs"][pid]
    if dflash2:
        try:
            pack = manifest.with_dflash2(pid, pack)
        except manifest.ManifestError as x:
            raise LayoutError(str(x))
    out = os.path.join(models, pid)
    os.makedirs(out, exist_ok=True)
    names = []
    for fid in pack["shards"]:  # a shard downloaded, the user's, or derived (made from its inputs)
        src = (_derive(m, fid, models, have, trust_size, fetch, found) if "derive" in m["files"][fid]
               else _resolve(m, fid, have, trust_size, fetch, found)[0])
        names.append(os.path.basename(m["files"][fid]["path"]))
        _link(src, os.path.join(out, names[-1]))
    cfg = {"pack": pid, "title": pack.get("title", pid), "model": os.path.join(out, names[0])}
    if pack.get("table"):
        src, name = _table(m, pack, models, have, trust_size, fetch, names[0], found)
        _link(src, os.path.join(out, name))
    if pack.get("engram"):  # external Engram table passed directly via --engram (no split stamping or copy)
        src, _ = _resolve(m, pack["engram"], have, trust_size, fetch, found)
        cfg["engram"] = os.path.join(out, os.path.basename(m["files"][pack["engram"]]["path"]))
        _link(src, cfg["engram"])
    if pack.get("picks"):
        src, _ = _resolve(m, pack["picks"], have, trust_size, fetch, found)
        cfg["picks"] = os.path.join(out, "osmos-picks.bin")
        _link(src, cfg["picks"])
    if manifest.drafter_beside(pack, recur):  # (with --recur: a drafter this build runs beside the adapter, or none)
        if pack.get("drafter_kind") == "inline":  # inline MTP head in the model's shard (osmos-serve --dspark inline)
            cfg["drafter"] = "inline"
        elif pack.get("drafter") and pack.get("drafter_kind", "dspark") in ("mtp", "dfly", "dflash", "dflash2"):  # one file
            fid = pack["drafter"][0]
            src, _ = _resolve(m, fid, have, trust_size, fetch, found)
            cfg["drafter"] = os.path.join(out, os.path.basename(m["files"][fid]["path"]))
            _link(src, cfg["drafter"])
            if pack.get("drafter_kind") == "dflash2" and pack.get("dflash2_feature"):  # (its file records none)
                cfg["drafter_feature"] = pack["dflash2_feature"]
        elif pack.get("drafter"):
            d = os.path.join(out, "dspark")
            os.makedirs(d, exist_ok=True)
            for fid in pack["drafter"]:
                src, _ = _resolve(m, fid, have, trust_size, fetch, found)
                _link(src, os.path.join(d, os.path.basename(m["files"][fid]["path"])))
            cfg["drafter"] = d
    if pack.get("lsa"):  # latent sparse attention's maps: osmos.json names them (osmos-serve --lsa)
        src, _ = _resolve(m, pack["lsa"], have, trust_size, fetch, found)
        cfg["lsa"] = os.path.join(out, os.path.basename(m["files"][pack["lsa"]]["path"]))
        _link(src, cfg["lsa"])
    if abliterated:
        if not pack.get("overlay"):
            raise LayoutError(f"pack {pid} has no abliteration overlay")
        oid = pack["overlay"]
        src = (_derive(m, oid, models, have, trust_size, fetch, found) if "derive" in m["files"][oid]
               else _resolve(m, oid, have, trust_size, fetch, found)[0])
        cfg["overlay"] = os.path.join(out, os.path.basename(m["files"][oid]["path"]))
        _link(src, cfg["overlay"])
    if npu:
        if not pack.get("npu"):
            raise LayoutError(f"pack {pid} has no NPU kernels (npu): the GPU alone runs it")
        src, _ = _resolve(m, pack["npu"], have, trust_size, fetch, found)
        cfg["npu"] = os.path.join(out, "npu")
        _npu(src, cfg["npu"])
    if recur is not None:
        try:
            _, c, passes, cd, split, lid = manifest.recur_choice(m, pack, recur)
        except manifest.ManifestError as x:
            raise LayoutError(f"pack {pid}: {x}")
        d = os.path.join(out, "recur")
        for fid in c["files"]:  # (the checkpoint's own tree: R5-A's loop.json, entry.safetensors, core/, coda/;
            src, _ = _resolve(m, fid, have, trust_size, fetch, found)  # alesha-v3's checkpoint and its sidecar)
            dst = os.path.join(d, m["files"][fid]["path"][len(c["root"]):])
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            _link(src, dst)
        ck = manifest.recur_checkpoint(m["recur"][lid], c, m)  # (osmos-serve --recur: the directory, or the file)
        cfg["recur"] = {"path": os.path.join(d, ck) if ck else d, "passes": passes, "cd": cd}
        if c.get("cd_ref"):  # (the adapter's own LoopCD reference: Loop4-HC's the first pass's exit)
            cfg["recur"]["cd_ref"] = c["cd_ref"]
        if split:
            cfg["recur"]["prompt_split"] = True
    if vision:
        if not pack.get("mmproj"):
            raise LayoutError(f"pack {pid} has no vision projector (mmproj): it reads text alone")
        src, _ = _resolve(m, pack["mmproj"], have, trust_size, fetch, found)
        mm = os.path.join(out, os.path.basename(m["files"][pack["mmproj"]]["path"]))
        _link(src, mm)
        cfg["vision"] = {"mmproj": mm}
    cfg.update(pack["settings"])
    if ctx:
        cfg["max_context"] = ctx
    path = os.path.join(out, "osmos.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    return path


def read_config(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
