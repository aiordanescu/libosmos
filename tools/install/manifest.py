"""packs.json: the files a pack reads and how it runs - checked whole before anything is fetched or written.

a file: repo, revision (a commit, 40 hex - or null: ours, not yet published), path, bytes, sha256 (64 hex), stamp
(optional: [no, count], the split stamp it is published with). a release asset (osmos's own GitHub release: 0.7.0's
NPU kernels): release (its tag, vX.Y.Z), path (the asset's name), bytes, sha256 - no repo nor revision. a pack: title, shards (file ids, in order), table
(null, or {file, slot: [no, count]}), picks, drafter (file ids), drafter_kind (dspark: a directory of its files - the
default; mtp: one GGUF, the model's MTP head; dfly: one safetensors, Hy4-flash's DFly2 as its release ships it; dflash:
one GGUF, a block drafter (llama.cpp's architecture dflash: MiniCPM5's DSpark); dflash2: one GGUF, the q4x family's
DFlash2 block drafter (llama.cpp's architecture dflash with its candidate selector, or dflash2_gguf.py's dflash2)), overlay (a file id or null), adapter (optional: a file id - osmos-serve's --adapter, --liberated's
where a pack has no overlay), dense_q5k (optional: a file id - opt-in Q5_K dense overlay for --q5k-dense), dense_q8 (optional: a file id - opt-in Q8_0 dense overlay for --q8-dense), lsa (optional: a file id - latent sparse
attention's maps, osmos.json's "lsa"), npu (optional: a release asset's id,
a tarball of the NPU's kernels - a directory a format and kind), mmproj (optional: a file id - the model's vision
projector, laid out with --vision: osmos.json's vision.mmproj, osmos-serve's --vision), dflash2 (optional: a file id - a
DFlash2 block drafter's one GGUF, llama.cpp's architecture dflash with its candidate selector (Qwen4-35B-A3B's), laid out
with --dflash2 as the pack's drafter, drafter_kind dflash2, in place of its own; the default stays the pack's),
dflash2_feature (optional, beside dflash2: mean or hc_mixed - the drafter's taps' feature where its file records none,
osmos.json's drafter_feature with --dflash2: the published Qwen4 Q8_0 has no target_feature, its checkpoint trained on
hc_mixed), rig (its
row's: max_tokens, reserve, efforts, effort - one of them - and aliases), settings, gpu_gib (optional: its engine's smallest build - every expert streamed,
before a conversation, measured - the installer's need; without, host.GPU_GIB_MEASURED). aliases (optional): {an old pack id: the pack it names now} - vibes1.7b, osmos1.7b-q8 since 0.31.1. deprecated (optional):
{a retired pack id: why / replacement} - not shown by --list, refused with its notice when named to install.

a derived file: made, not downloaded - derive {with: the converter, its inputs (file ids of published files), mode},
path, bytes and sha256 (its result's, pinned as a download's is), no repo nor revision. overlay_q4x's: patch, key
(huihui-ai's abliteration and its key), model (the shards it stands in for), mode (overlay_q4x.MODES). adapter_mg's: lora
(a refusal-direction LoRA), model (the one file whose weights it is checked against), strength (above 0, at most
adapter_mg.STRENGTH_MAX). adapter_lora's: lora (any family's refusal-direction LoRA), optional model (required for
post-norm architectures), strength (above 0, at most adapter_lora.STRENGTH_MAX), optional sites and layers. gguf_assemble's
(tools/convert/gguf_assemble.py): base (a set's shards, in order), delta (gguf_delta.py's file, or a list of its parts), shard (which of the
base's this file is, from 1) - every file of one base and delta made at once, each checked against its own sha256.

recur (optional): {an adapter's id: {title, format (RECUR_FORMATS: r5a, an R5-A directory; alesha-v3 and loop4hc, a
checkpoint and its sidecar), since (the osmos release that runs it), default (a checkpoint's id), checkpoints: {id:
{root (the repo folder it is under, ending /, or "" for the repo's top), files (file ids: r5a's loop.json, entry, core/
and coda/; alesha-v3's and loop4hc's <name>.safetensors and <name>.json - laid out under root), passes, cd (LoopCD's
omega; 0 off), cd_ref (optional, "prev" or "first": LoopCD's reference where the adapter fixes it - Loop4-HC's the
first pass's exit), prompt_split (optional, loop4hc's: Prompt-Split on), note}}}} - a looped adapter of a pack's model (the
recur module: osmos-serve --recur); a pack's recur: an adapter's id, or a list of them (the first's default the pack's;
their checkpoints' ids apart), opt-in (the installer's --recur)."""
import json
import re

import adapter_lora
import adapter_mg
import overlay_q4x
from host import GPU_GIB_MEASURED

VERSION = 1
DRAFTER_KINDS = ("dspark", "mtp", "dfly", "dflash", "dflash2", "inline")
DFLASH2_FEATURES = ("mean", "hc_mixed")  # a DFlash2 drafter's taps' feature (osmos.json's drafter_feature)
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class ManifestError(Exception):
    pass



def deltas(d):
    """a gguf_assemble file's delta as a list of file ids: one file, or its parts (a delta past the hub's 50 GB a file,
    split - its parts' tensors and metadata together the whole one's); [None] for none, which check refuses"""
    v = d.get("delta")
    return list(v) if isinstance(v, list) and v else [v if isinstance(v, str) else None]

def pack_id(m, pid):
    """a pack's id as asked: its own, or the pack an old id (aliases) names now"""
    return m.get("aliases", {}).get(pid, pid)


def _release(fid, f):
    if "repo" in f or "revision" in f:
        raise ManifestError(f"file {fid}: a release asset - no repo nor revision (one source, its release's)")
    if not (isinstance(f.get("release"), str) and re.fullmatch(r"v\d+\.\d+\.\d+", f["release"])):
        raise ManifestError(f"file {fid}: release {f.get('release')!r} is not a tag (vX.Y.Z)")
    if not isinstance(f.get("path"), str) or not f["path"] or "/" in f["path"]:
        raise ManifestError(f"file {fid}: no path (the asset's name)")
    if not isinstance(f.get("bytes"), int) or f["bytes"] < 0:
        raise ManifestError(f"file {fid}: no bytes")
    if not isinstance(f.get("sha256"), str) or not _HEX64.match(f["sha256"]):
        raise ManifestError(f"file {fid}: sha256 is not 64 hex")


def _file(fid, f):
    for k in ("repo", "path"):
        if not isinstance(f.get(k), str) or not f[k]:
            raise ManifestError(f"file {fid}: no {k}")
    rev = f.get("revision", "")
    if rev is not None and not (isinstance(rev, str) and _HEX40.match(rev)):
        raise ManifestError(f"file {fid}: revision {rev!r} is not a pinned commit (40 hex) nor null (unpublished)")
    if not isinstance(f.get("bytes"), int) or f["bytes"] < 0:
        raise ManifestError(f"file {fid}: no bytes")
    if not isinstance(f.get("sha256"), str) or not _HEX64.match(f["sha256"]):
        raise ManifestError(f"file {fid}: sha256 is not 64 hex")
    if "stamp" in f and not _slot(f["stamp"]):
        raise ManifestError(f"file {fid}: stamp {f['stamp']!r} is not [no, count]")


CONVERTERS = ("overlay_q4x", "gguf_assemble", "adapter_mg", "adapter_lora")


def _acyclic(m, fid, seen=()):
    """a derived file's bases, down to published ones, never through itself"""
    if fid in seen:
        raise ManifestError(f"file {fid}: derived from itself ({' <- '.join(seen + (fid,))})")
    d = m["files"].get(fid, {}).get("derive")
    for b in (d or {}).get("base") or []:
        if b in m["files"] and "derive" in m["files"][b]:
            _acyclic(m, b, seen + (fid,))


def _derived(m, fid, f):
    d = f.get("derive")
    if not isinstance(d, dict) or d.get("with") not in CONVERTERS:
        raise ManifestError(f"file {fid}: derive.with {d.get('with') if isinstance(d, dict) else None!r} is not a "
                            f"converter this installer runs ({', '.join(CONVERTERS)})")
    if "repo" in f or "revision" in f:
        raise ManifestError(f"file {fid}: derived, not downloaded - no repo nor revision")
    if d["with"] == "overlay_q4x":
        ins = [d.get("patch"), d.get("key")] + (d.get("model") if isinstance(d.get("model"), list) else [None])
        if d.get("mode") not in overlay_q4x.MODES:
            raise ManifestError(f"file {fid}: mode {d.get('mode')!r} is not one of {sorted(overlay_q4x.MODES)}")
    elif d["with"] == "adapter_mg":
        ins, st = [d.get("lora"), d.get("model")], d.get("strength")
        if isinstance(st, bool) or not isinstance(st, (int, float)) or not 0 < st <= adapter_mg.STRENGTH_MAX:
            raise ManifestError(f"file {fid}: strength {st!r} is not above 0 and at most {adapter_mg.STRENGTH_MAX:g}")
    elif d["with"] == "adapter_lora":
        ins = [d.get("lora")] + ([d["model"]] if d.get("model") is not None else [])
        st = d.get("strength")
        if isinstance(st, bool) or not isinstance(st, (int, float)) or not 0 < st <= adapter_lora.STRENGTH_MAX:
            raise ManifestError(f"file {fid}: strength {st!r} is not above 0 and at most {adapter_lora.STRENGTH_MAX:g}")
        if d.get("sites") is not None:
            if not isinstance(d["sites"], str) or not d["sites"].strip():
                raise ManifestError(f"file {fid}: sites {d['sites']!r} must be a non-empty string")
            try:
                adapter_lora._parse_sites(d["sites"])
            except adapter_lora.AdapterError as x:
                raise ManifestError(f"file {fid}: {x}")
        if d.get("layers") is not None:
            if not isinstance(d["layers"], str):
                raise ManifestError(f"file {fid}: layers {d['layers']!r} is not a string")
            try:
                adapter_lora._parse_layers(d["layers"], 0)
            except adapter_lora.AdapterError as x:
                raise ManifestError(f"file {fid}: {x}")
    else:  # gguf_assemble: base's shards with a delta in, this file the output of base's shard `shard` (from 1)
        base = d.get("base") if isinstance(d.get("base"), list) and d.get("base") else [None]
        ins = deltas(d)   # (the base's shards published, or made by another gguf_assemble set: a patch's)
        for b in base:
            if b not in m["files"] or ("derive" in m["files"][b] and m["files"][b]["derive"].get("with") != "gguf_assemble"):
                raise ManifestError(f"file {fid}: base {b!r} is neither a published file nor a gguf_assemble file")
        _acyclic(m, fid)
        if not (isinstance(d.get("shard"), int) and 1 <= d["shard"] <= len(base)):
            raise ManifestError(f"file {fid}: shard {d.get('shard')!r} is not one of the base's (1 .. {len(base)})")
    for i in ins:
        if i not in m["files"] or "derive" in m["files"][i]:
            raise ManifestError(f"file {fid}: input {i!r} is not a published file of the manifest")
    if not isinstance(f.get("path"), str) or not f["path"] or "/" in f["path"]:
        raise ManifestError(f"file {fid}: no path (a file name)")
    if not isinstance(f.get("bytes"), int) or f["bytes"] < 0:
        raise ManifestError(f"file {fid}: no bytes")
    if not isinstance(f.get("sha256"), str) or not _HEX64.match(f["sha256"]):
        raise ManifestError(f"file {fid}: sha256 is not 64 hex")


RECUR_PASSES = (1, 8)  # osmos-serve's --recur-passes (1: the stock model's bits)
RECUR_FORMATS = ("r5a", "alesha-v3", "loop4hc")  # the formats this build's loader reads (osmos/recur/spec.h) and lays out
RECUR_SPLIT = ("loop4hc",)  # the formats with Prompt-Split (the spec's prompt_split_ok)


def pack_adapters(pack):
    """a pack's looped adapters' ids, in order (its recur: one id, or a list): [] for none"""
    r = pack.get("recur")
    return [] if r is None else [r] if isinstance(r, str) else list(r)


def _recur(m):
    adapters = m.get("recur", {})
    if not isinstance(adapters, dict):
        raise ManifestError("recur: not {an adapter's id: its checkpoints}")
    for lid, l in adapters.items():
        if not (isinstance(l, dict) and isinstance(l.get("checkpoints"), dict) and l["checkpoints"]):
            raise ManifestError(f"recur {lid}: no checkpoints")
        if l.get("format") not in RECUR_FORMATS:
            raise ManifestError(f"recur {lid}: format {l.get('format')!r}: one of {', '.join(RECUR_FORMATS)}")
        if not (isinstance(l.get("since"), str) and re.fullmatch(r"\d+\.\d+\.\d+", l["since"])):
            raise ManifestError(f"recur {lid}: since is not a version (X.Y.Z)")
        if l.get("default") not in l["checkpoints"]:
            raise ManifestError(f"recur {lid}: default {l.get('default')!r} is not one of its checkpoints")
        for cid, c in l["checkpoints"].items():
            root, files = c.get("root"), c.get("files")
            if not (isinstance(root, str) and (root == "" or root.endswith("/"))):
                raise ManifestError(f"recur {lid} {cid}: root is not a folder (ending /, or \"\" for the repo's top)")
            if not (isinstance(files, list) and files):
                raise ManifestError(f"recur {lid} {cid}: no files")
            for fid in files:
                f = m["files"].get(fid)
                if not f or "derive" in f or "release" in f:
                    raise ManifestError(f"recur {lid} {cid}: {fid!r} is not a published file of the manifest")
                if not f["path"].startswith(root) or len(f["path"]) == len(root):
                    raise ManifestError(f"recur {lid} {cid}: {fid} ({f['path']}) is not under {root}")
            paths = [m["files"][fid]["path"] for fid in files]
            if l["format"] == "r5a" and root + "loop.json" not in paths:
                raise ManifestError(f"recur {lid} {cid}: no loop.json among its files (an R5-A directory's)")
            if l["format"] != "r5a" and recur_checkpoint(l, c, m) is None:
                raise ManifestError(f"recur {lid} {cid}: not one .safetensors and its .json beside it ({l['format']}'s)")
            if not (type(c.get("passes")) is int and RECUR_PASSES[0] <= c["passes"] <= RECUR_PASSES[1]):
                raise ManifestError(f"recur {lid} {cid}: passes {c.get('passes')!r}: {RECUR_PASSES[0]} .. {RECUR_PASSES[1]}")
            if not (isinstance(c.get("cd"), (int, float)) and not isinstance(c["cd"], bool) and abs(c["cd"]) < 1e6):
                raise ManifestError(f"recur {lid} {cid}: cd is not a number (LoopCD's omega; 0 off)")
            if c.get("cd_ref", "prev") not in ("prev", "first"):
                raise ManifestError(f"recur {lid} {cid}: cd_ref {c['cd_ref']!r}: prev or first")
            if not isinstance(c.get("prompt_split", False), bool):
                raise ManifestError(f"recur {lid} {cid}: prompt_split is not true or false")
            if c.get("prompt_split") and l["format"] not in RECUR_SPLIT:
                raise ManifestError(f"recur {lid} {cid}: prompt_split: not {l['format']}'s (Loop4-HC's alone)")


def recur_checkpoint(adapter, c, m):
    """an alesha-v3 or Loop4-HC checkpoint's .safetensors, its path under its root: the one of its files, with its sidecar (the
    stem's .json) beside it and nothing else - else None. an R5-A directory: "" (its root itself)"""
    if adapter["format"] == "r5a":
        return ""
    rel = [m["files"][fid]["path"][len(c["root"]):] for fid in c["files"]]
    st = [p for p in rel if p.endswith(".safetensors")]
    if len(rel) != 2 or len(st) != 1 or st[0][: -len(".safetensors")] + ".json" not in rel:
        return None
    return st[0]


# the drafter kinds this build runs beside a looped adapter (osmos-serve refuses the others by name): DeepSeek's DSpark
# (its taps outside R5-A's core, recur_taps_ok), the q4x family's MTP head, inline (Qwen4) or its own file (Qwen3.8),
# and the q4x family's DFlash2 drafter (Qwen4's, --dflash2: a tap on a core layer reads its last pass,
# docs/recur-q4x-notes.md section 4). MiniCPM5's DSpark ("dflash") has no adapter
RECUR_DRAFTERS = ("dspark", "inline", "mtp", "dflash2")


def drafter_beside(pack, recur):
    """whether a pack's drafter is laid out and fetched: always without --recur (recur None); with it, a kind this build
    runs beside a looped adapter"""
    return recur is None or pack.get("drafter_kind", "dspark") in RECUR_DRAFTERS


def with_dflash2(pid, pack):
    """the pack as --dflash2 lays it out: its DFlash2 drafter (one GGUF, drafter_kind dflash2) in place of its own drafter
    (Qwen4's inline MTP head) - ManifestError for a pack without one"""
    if not pack.get("dflash2"):
        raise ManifestError(f"pack {pid} has no DFlash2 drafter (dflash2)")
    return dict(pack, drafter=[pack["dflash2"]], drafter_kind="dflash2")


def recur_choice(m, pack, want):
    """what --recur asks of a pack: (the checkpoint's id, its entry, passes, omega, Prompt-Split, its adapter's id) -
    the pack's first adapter's default checkpoint, its passes, omega and mode unless `want` ({checkpoint, passes, cd,
    prompt_split}, each or None) names others (a checkpoint of any of the pack's adapters); ManifestError for a pack
    with no adapter, a checkpoint it has not, passes outside RECUR_PASSES, Prompt-Split for a format without it"""
    ids = pack_adapters(pack)
    if not ids:
        raise ManifestError("no recur adapter for this pack")
    ck = want.get("checkpoint") or m["recur"][ids[0]]["default"]
    lid = next((i for i in ids if ck in m["recur"][i]["checkpoints"]), None)
    if lid is None:
        raise ManifestError(f"recur checkpoint {ck!r}: one of {', '.join(k for i in ids for k in m['recur'][i]['checkpoints'])}")
    l = m["recur"][lid]
    c = l["checkpoints"][ck]
    passes = c["passes"] if want.get("passes") is None else want["passes"]
    if not RECUR_PASSES[0] <= passes <= RECUR_PASSES[1]:
        raise ManifestError(f"recur passes {passes}: {RECUR_PASSES[0]} .. {RECUR_PASSES[1]}")
    split = c.get("prompt_split", False) if want.get("prompt_split") is None else want["prompt_split"]
    if split and l["format"] not in RECUR_SPLIT:
        raise ManifestError(f"recur Prompt-Split: not {l['format']}'s (Loop4-HC's alone)")
    return ck, c, passes, c["cd"] if want.get("cd") is None else want["cd"], split, lid


def _slot(s):
    return (isinstance(s, list) and len(s) == 2 and all(isinstance(x, int) for x in s) and 1 <= s[0] <= s[1])


def _rig(pid, r):
    if not isinstance(r, dict):
        raise ManifestError(f"pack {pid}: no rig (its row's id, max_tokens, reserve, efforts, effort, aliases)")
    if not (isinstance(r.get("id"), str) and re.fullmatch(r"[a-z0-9][a-z0-9.-]*", r["id"])):
        raise ManifestError(f"pack {pid}: rig id {r.get('id')!r} is not a name rig takes (lowercase, digits, . and -)")
    for k in ("max_tokens", "reserve"):
        if not isinstance(r.get(k), int) or r[k] < 1:
            raise ManifestError(f"pack {pid}: rig {k} {r.get(k)!r} is not a positive count of tokens")
    for k in ("efforts", "aliases"):
        if not (isinstance(r.get(k), list) and r[k] and all(isinstance(x, str) and x for x in r[k])):
            raise ManifestError(f"pack {pid}: rig {k} is not a list of names")
    if r.get("effort") not in r["efforts"]:
        raise ManifestError(f"pack {pid}: rig effort {r.get('effort')!r} is not among its efforts")


def _ref(m, pid, what, fid):
    if fid not in m["files"]:
        raise ManifestError(f"pack {pid}: {what} {fid!r} is not a file of the manifest")


def check(m):
    """m as a manifest, or ManifestError naming what is not"""
    if not isinstance(m, dict) or m.get("version") != VERSION:
        raise ManifestError(f"version {m.get('version') if isinstance(m, dict) else None!r}: this installer reads "
                            f"version {VERSION}")
    if not isinstance(m.get("files"), dict) or not isinstance(m.get("packs"), dict):
        raise ManifestError("no files or no packs")
    r = m.get("rig")
    if not (isinstance(r, dict) and isinstance(r.get("repo"), str) and re.fullmatch(r"[\w.-]+/[\w.-]+", r["repo"])
            and isinstance(r.get("version"), str) and re.fullmatch(r"v\d+\.\d+\.\d+", r["version"])
            and isinstance(r.get("install_sha256"), str) and re.fullmatch(r"[0-9a-f]{64}", r["install_sha256"])):
        raise ManifestError("rig: not {repo, version (a release tag vX.Y.Z), install_sha256 (its install.sh's)}")
    for fid, f in m["files"].items():
        _derived(m, fid, f) if "derive" in f else _release(fid, f) if "release" in f else _file(fid, f)
    _recur(m)
    al = m.get("aliases", {})
    if not isinstance(al, dict):
        raise ManifestError("aliases: not {an old pack id: a pack's}")
    for old, new in al.items():
        if old in m["packs"] or new not in m["packs"]:
            raise ManifestError(f"alias {old!r} -> {new!r}: an old id must name no pack, and its target a pack")
    dep = m.get("deprecated", {})
    if not isinstance(dep, dict):
        raise ManifestError("deprecated: not {a retired pack id: notice}")
    for old, note in dep.items():
        if not isinstance(old, str) or not old or old in m["packs"] or old in al:
            raise ManifestError(f"deprecated {old!r}: must not name an active pack or alias")
        if not isinstance(note, str) or not note.strip():
            raise ManifestError(f"deprecated {old!r}: notice must be a non-empty string")
    ids = [p.get("rig", {}).get("id") for p in m["packs"].values() if isinstance(p.get("rig"), dict)]
    for i in {i for i in ids if ids.count(i) > 1}:
        raise ManifestError(f"rig id {i!r}: two packs' (rig keys a row by it)")
    for pid, p in m["packs"].items():
        qd = p.get("quality")
        if qd is not None and not (isinstance(qd, dict) and set(qd) <= {"wiki_kld", "agent_kld"} and all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 for v in qd.values())):
            raise ManifestError(f"pack {pid}: quality is not {{wiki_kld, agent_kld}} (KL divergences, 0 or more)")
        if not isinstance(p.get("shards"), list) or not p["shards"]:
            raise ManifestError(f"pack {pid}: no shards")
        for fid in p["shards"]:
            _ref(m, pid, "shard", fid)
        t = p.get("table")
        if t is not None:
            _ref(m, pid, "table", t.get("file"))
            if not _slot(t.get("slot")):
                raise ManifestError(f"pack {pid}: table slot {t.get('slot')!r} is not [no, count] with no <= count")
            if "stamp" not in m["files"][t["file"]]:
                raise ManifestError(f"pack {pid}: table {t['file']} has no published stamp")
        for k in ("picks", "overlay", "adapter", "dense_q5k", "dense_q8", "lsa", "engram", "mmproj", "dflash2"):
            if p.get(k) is not None:
                _ref(m, pid, k, p[k])
        if "vision_tokens" in p:
            if not (type(p["vision_tokens"]) is int and 64 <= p["vision_tokens"] <= 16384):
                raise ManifestError(f"pack {pid}: vision_tokens {p['vision_tokens']!r}: integer in 64 .. 16384")
            if not p.get("mmproj"):
                raise ManifestError(f"pack {pid}: vision_tokens without a vision projector (mmproj)")
        if "dflash2_feature" in p:
            if p["dflash2_feature"] not in DFLASH2_FEATURES:
                raise ManifestError(f"pack {pid}: dflash2_feature {p['dflash2_feature']!r}: mean or hc_mixed")
            if not p.get("dflash2"):
                raise ManifestError(f"pack {pid}: dflash2_feature without a DFlash2 drafter (dflash2)")
        if p.get("table") is not None and p.get("engram") is not None:
            raise ManifestError(f"pack {pid}: table and engram cannot both be set")
        r = p.get("recur")
        if r is not None and not (isinstance(r, str) or (isinstance(r, list) and r and all(isinstance(i, str) for i in r))):
            raise ManifestError(f"pack {pid}: recur {r!r}: an adapter's id, or a list of them")
        for i in pack_adapters(p):
            if i not in m.get("recur", {}):
                raise ManifestError(f"pack {pid}: recur {i!r} is not an adapter of the manifest")
        cks = [k for i in pack_adapters(p) for k in m["recur"][i]["checkpoints"]]
        if len(cks) != len(set(cks)):
            raise ManifestError(f"pack {pid}: its adapters' checkpoint ids are not apart ({', '.join(cks)})")
        if "gpu_gib" in p and not (type(p["gpu_gib"]) is int and 0 < p["gpu_gib"] <= GPU_GIB_MEASURED):
            raise ManifestError(f"pack {pid}: gpu_gib {p['gpu_gib']!r}: a measured start, 1 .. {GPU_GIB_MEASURED} GiB")
        if p.get("npu") is not None:
            _ref(m, pid, "npu", p["npu"])
            if "release" not in m["files"][p["npu"]]:
                raise ManifestError(f"pack {pid}: npu {p['npu']!r} is not a release asset (the kernels' tarball)")
        for fid in p.get("drafter") or []:
            _ref(m, pid, "drafter", fid)
        kind = p.get("drafter_kind", "dspark")
        if kind not in DRAFTER_KINDS:
            raise ManifestError(f"pack {pid}: drafter_kind {kind!r} is not one of {DRAFTER_KINDS}")
        if kind in ("mtp", "dfly", "dflash", "dflash2") and len(p.get("drafter") or []) != 1:
            raise ManifestError(f"pack {pid}: an {kind} drafter is one file (the head's GGUF; DFly2's safetensors)")
        if kind == "inline" and (p.get("drafter") or []):
            raise ManifestError(f"pack {pid}: an inline drafter lives in the model's shard (drafter must be empty)")
        _rig(pid, p.get("rig"))
        if not isinstance(p.get("settings"), dict):
            raise ManifestError(f"pack {pid}: no settings")
        if "reasoning_effort" in p["settings"]:
            re_val = p["settings"]["reasoning_effort"]
            if not isinstance(re_val, str) or re_val not in p["rig"]["efforts"]:
                raise ManifestError(f"pack {pid}: settings reasoning_effort {re_val!r} is not among its rig efforts")
    return m


def load(path):
    with open(path, encoding="utf-8") as f:
        return check(json.load(f))
