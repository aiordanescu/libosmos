#!/usr/bin/env python3
"""tools/serve/drive.py - hardened driver and shared helpers for osmos-serve's stdin/stdout protocol.

    python3 tools/serve/drive.py --exe bin/osmos-serve -- <engine args>  <  requests (one per line: max_new spec ids_file)
"""
import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time

FNV_SEED, FNV_PRIME, MASK = 1469598103934665603, 1099511628211, (1 << 64) - 1


class EngineStartError(SystemExit):
    """Engine failed to emit READY; exits with documented status 2."""

    def __init__(self, msg="the engine did not start"):
        print(f"drive: {msg}", file=sys.stderr, flush=True)
        super().__init__(2)


def hash_tokens(toks):
    h = FNV_SEED
    for t in toks:
        h = ((h ^ t) * FNV_PRIME) & MASK
    return h


def fnv_bytes(data):
    h = FNV_SEED
    for b in data:
        h = ((h ^ b) * FNV_PRIME) & MASK
    return f"{h:016x}"


def read_ids(path):
    with open(path, encoding="utf-8") as f:
        return [int(x) for x in f.read().replace("\n", ",").split(",") if x.strip()]


def pct(xs, p):
    """Percentile p in [0, 100] over non-None values."""
    s = sorted(x for x in xs if x is not None)
    if not s:
        return 0.0
    return s[min(len(s) - 1, int(round(p / 100.0 * (len(s) - 1))))]


def gpu_mib():
    """Total AMD VRAM + GTT used in MiB across the first DRM card exposing mem_info_vram_used, or -1."""
    for vram_p in sorted(glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")):
        dev = os.path.dirname(vram_p)
        gtt_p = os.path.join(dev, "mem_info_gtt_used")
        try:
            with open(vram_p, encoding="utf-8") as vf:
                vram = int(vf.read().strip())
            gtt = 0
            if os.path.exists(gtt_p):
                with open(gtt_p, encoding="utf-8") as gf:
                    gtt = int(gf.read().strip())
            return (vram + gtt) // 1048576
        except OSError:
            continue
    return -1


def install_signal_cleanup():
    """Translate SIGTERM/SIGINT into KeyboardInterrupt so context managers tear down child GPU engines."""
    def _stop(sig, _frame):
        raise KeyboardInterrupt(f"signal {sig}")

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)


def default_slot_parent(given=None):
    """Return explicit --slot-parent (creating nothing if invalid), else ~/bench if it exists, else tempdir."""
    if given:
        return os.path.expanduser(given)
    bench = os.path.expanduser("~/bench")
    return bench if os.path.isdir(bench) else tempfile.gettempdir()


def resolve_config_path(path):
    p = os.path.expanduser(path)
    return os.path.join(p, "osmos.json") if os.path.isdir(p) else p


def _abs_from(base, val):
    if not isinstance(val, str) or not val or os.path.isabs(val):
        return val
    return os.path.normpath(os.path.join(base, val))


def load_pack_config(config_path):
    """Load osmos.json (accepting a pack dir or file) and resolve all relative paths beside it."""
    path = resolve_config_path(config_path)
    base = os.path.dirname(os.path.abspath(path))
    with open(path, encoding="utf-8") as f:
        cfg = json.load(f)
    for k in ("model", "engram", "overlay", "adapter", "picks", "lsa", "npu", "calib"):
        if k in cfg:
            cfg[k] = _abs_from(base, cfg[k])
    if cfg.get("drafter") and cfg["drafter"] != "inline":
        cfg["drafter"] = _abs_from(base, cfg["drafter"])
    if isinstance(cfg.get("recur"), dict) and cfg["recur"].get("path"):
        cfg["recur"] = dict(cfg["recur"], path=_abs_from(base, cfg["recur"]["path"]))
    if isinstance(cfg.get("vision"), dict):
        v = dict(cfg["vision"])
        for k in ("mmproj", "rows"):
            if k in v:
                v[k] = _abs_from(base, v[k])
        cfg["vision"] = v
    if isinstance(cfg.get("slots"), dict) and cfg["slots"].get("dir"):
        cfg["slots"] = dict(cfg["slots"], dir=_abs_from(base, cfg["slots"]["dir"]))
    return cfg, path


def drop_flag(args, *flags):
    """Return a copy of argv list with any of `flags` (both `--flag val` and `--flag=val`) removed."""
    out, skip, flag_set = [], False, set(flags)
    prefixes = tuple(f + "=" for f in flag_set)
    for x in args:
        if skip:
            skip = False
            continue
        if x in flag_set:
            skip = True
            continue
        if x.startswith(prefixes):
            continue
        out.append(x)
    return out


def override_flag(args, flag, val):
    """Replace any existing occurrences of `flag` in `args` and append `[flag, str(val)]` (a --dspark given also drops
    the pack's --drafter-feature: its drafter's, not the one given)."""
    drop = (flag, "--drafter-feature") if flag == "--dspark" else (flag,)
    return drop_flag(args, *drop) + [flag, str(val)]


def with_drafter(cfg, drafter):
    """A copy of a pack's config with another drafter: the pack's drafter_feature (its drafter's) dropped."""
    out = {k: v for k, v in cfg.items() if k != "drafter_feature"}
    out["drafter"] = drafter
    return out


def pack_serve_args(cfg, include_drafter=True):
    """Translate a loaded osmos.json dict into base osmos-serve CLI flags (excluding context/budget/parallel/slots)."""
    args = []
    if cfg.get("model"):
        args += ["--model", str(cfg["model"])]
    if cfg.get("engram"):
        args += ["--engram", str(cfg["engram"])]
    if cfg.get("stream_ngram"):
        args.append("--stream-ngram")
    if cfg.get("picks"):
        args += ["--picks", str(cfg["picks"])]
    if include_drafter and cfg.get("drafter"):
        args += ["--dspark", str(cfg["drafter"])]
        if cfg.get("drafter_feature"):
            args += ["--drafter-feature", str(cfg["drafter_feature"])]
    if cfg.get("overlay"):
        args += ["--overlay", str(cfg["overlay"])]
    if cfg.get("adapter"):
        args += ["--adapter", str(cfg["adapter"])]
        if cfg.get("adapter_strength"):
            args += ["--adapter-strength", str(cfg["adapter_strength"])]
        if cfg.get("adapter_rank"):
            args += ["--adapter-rank", str(cfg["adapter_rank"])]
        if cfg.get("adapter_layers"):
            args += ["--adapter-layers", str(cfg["adapter_layers"])]
    if cfg.get("lsa"):
        args += ["--lsa", str(cfg["lsa"])]
    if cfg.get("no_guess"):
        args.append("--no-guess")
    if cfg.get("kv_q8"):
        args.append("--kv-q8")
    if cfg.get("kv_q4"):
        args.append("--kv-q4")
    if cfg.get("devices"):
        args += ["--devices", str(cfg["devices"])]
    if cfg.get("cpu_threads"):
        args += ["--cpu-threads", str(cfg["cpu_threads"])]
    if cfg.get("int8") is False:
        args.append("--no-int8")
    if cfg.get("int4") == "dense":
        args.append("--int4-dense")
    elif cfg.get("int4"):
        args.append("--int4")
    if cfg.get("dense_quant") == "q8":
        args.append("--q8-dense")
    elif cfg.get("dense_quant") == "q5k":
        args.append("--q5k-dense")
    if cfg.get("calib"):
        args += ["--calib", str(cfg["calib"])]
    if cfg.get("draft_depth") is False:
        args.append("--no-draft-depth")
    if cfg.get("keep"):
        args += ["--keep", str(cfg["keep"])]
    if cfg.get("draft_max"):
        args += ["--draft-max", str(cfg["draft_max"])]
    if cfg.get("draft_cum"):
        args += ["--draft-cum", str(cfg["draft_cum"])]
    if cfg.get("rope_stages"):
        args += ["--rope-stages", str(cfg["rope_stages"])]
    if cfg.get("npu"):
        args += ["--npu", str(cfg["npu"])]
        if cfg.get("npu_share"):
            args += ["--npu-share", str(cfg["npu_share"])]
    if isinstance(cfg.get("recur"), dict) and cfg["recur"].get("path"):
        rc = cfg["recur"]
        args += ["--recur", str(rc["path"]), "--recur-passes", str(rc.get("passes", 2))]
        if rc.get("cd"):
            args += ["--recur-cd", str(rc["cd"])]
        if rc.get("cd_ref"):
            args += ["--recur-cd-ref", str(rc["cd_ref"])]
        if rc.get("prompt_split"):
            args.append("--recur-prompt-split")
    return args


class Checker:
    """Shared pass/fail reporter for tools/serve/*_test.py."""

    def __init__(self, name=""):
        self.name = name
        self.failed = []

    def check(self, what, ok):
        print(f"  {'ok  ' if ok else 'FAIL'} {what}", flush=True)
        if not ok:
            self.failed.append(what)
        return ok

    def exit_code(self, ok_msg="every check passed"):
        prefix = f"[{self.name}] " if self.name else ""
        if self.failed:
            print(f"{prefix}FAILED ({len(self.failed)}): {'; '.join(self.failed)}", flush=True)
            return 1
        print(f"{prefix}{ok_msg}", flush=True)
        return 0


def _parse_int(tok):
    try:
        return int(tok)
    except ValueError:
        return None


def _parse_done(f, framed):
    off = 1 if framed else 0
    if len(f) < 9 + off:
        return {"done": f, "finish": f[5 + off] if len(f) > 5 + off else "?", "reused": 0, "accepted": 0, "drafted": 0}
    return {
        "done": f,
        "produced": int(f[1 + off]),
        "prompt_len": int(f[2 + off]),
        "prompt_ms": float(f[3 + off]),
        "decode_ms": float(f[4 + off]),
        "finish": f[5 + off],
        "accepted": int(f[6 + off]),
        "drafted": int(f[7 + off]),
        "reused": int(f[8 + off]),
    }


def _stop_proc(p, timeout=30, drain_stdout=True):
    if p is None:
        return None
    drainer = None
    try:
        if drain_stdout and p.stdout and not p.stdout.closed:
            def _drain():
                try:
                    for _ in p.stdout:
                        pass
                except (OSError, ValueError):
                    pass
            drainer = threading.Thread(target=_drain, daemon=True)
            drainer.start()
        if p.poll() is None and p.stdin and not p.stdin.closed:
            try:
                p.stdin.write("QUIT\n")
                p.stdin.flush()
            except OSError:
                pass
        if p.poll() is None:
            try:
                p.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                p.terminate()
                try:
                    p.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    p.kill()
                    p.wait(timeout=5)
    finally:
        for stream in (p.stdin, p.stdout):
            if stream and not stream.closed:
                try:
                    stream.close()
                except OSError:
                    pass
        if drainer is not None:
            drainer.join(timeout=2)
    return p.returncode


class Engine:
    """Single-conversation unframed osmos-serve driver (supports `with Engine(...) as e:`)."""

    def __init__(self, exe, args, env=None):
        self.p = subprocess.Popen(
            [exe, *args, "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self.notes = []
        self.fatal = None
        self._closed = False
        try:
            for line in self.p.stdout:
                s = line.strip()
                if s.startswith("NOTE "):
                    self.notes.append(s)
                elif s.startswith("FATAL "):
                    self.fatal = s
                elif s.startswith("READY "):
                    return
            rc = _stop_proc(self.p, timeout=5)
            self._closed = True
            detail = self.fatal or f"exit {rc}"
            raise EngineStartError(f"the engine did not start ({detail})")
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def gen(self, ids, max_new, spec=0, extra=""):
        t0 = time.monotonic()
        self.p.stdin.write(f"GEN {max_new} spec={spec}{extra} {','.join(map(str, ids))}\n")
        self.p.stdin.flush()
        out = {"tokens": [], "times": [], "pp": [], "first_s": None}
        for line in self.p.stdout:
            s = line.strip()
            f = s.split()
            if not f:
                continue
            if f[0] == "T" and len(f) >= 2:
                now = time.monotonic()
                if out["first_s"] is None:
                    out["first_s"] = now - t0
                out["tokens"].append(int(f[-1]))
                out["times"].append(now)
            elif f[0] == "PP":
                out["pp"].append(s)
            elif f[0] == "DONE":
                out.update(_parse_done(f, framed=False), s=time.monotonic() - t0)
                return out
            elif f[0] == "ERR":
                out.update(err=s, s=time.monotonic() - t0)
                return out
            elif f[0] == "FATAL":
                self.fatal = s
                out.update(err=s, fatal=s, s=time.monotonic() - t0)
                return out
            elif f[0] == "NOTE":
                self.notes.append(s)
        raise RuntimeError(f"the engine ended unexpectedly ({self.fatal or f'rc={self.p.poll()}'})")

    def img(self, h, path):
        self.p.stdin.write(f"IMG {h} {path}\n")
        self.p.stdin.flush()
        for line in self.p.stdout:
            s = line.strip()
            if s.startswith("NOTE "):
                self.notes.append(s)
                continue
            return s
        raise RuntimeError("the engine ended during IMG")

    def close(self):
        if self._closed:
            return self.p.returncode if self.p else 0
        self._closed = True
        return _stop_proc(self.p, timeout=600)

    def quit(self):
        return self.close()


class Multi:
    """Framed osmos-serve --parallel N driver (supports `with Multi(...) as m:`)."""

    def __init__(self, exe, args, env=None):
        self.p = subprocess.Popen(
            [exe, *args, "--serve"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self.notes = []
        self.req = {}
        self.imgs = {}
        self.img_errs = {}
        self.unframed_errs = []
        self.cv = threading.Condition()
        self._send_mu = threading.Lock()
        self.log = []
        self.closed = False
        self.fatal = None
        self.t = None
        self._proc_closed = False
        try:
            for line in self.p.stdout:
                s = line.strip()
                if s.startswith("NOTE "):
                    self.notes.append(s)
                elif s.startswith("FATAL "):
                    self.fatal = s
                elif s.startswith("READY "):
                    break
            else:
                rc = _stop_proc(self.p, timeout=5)
                self._proc_closed = True
                raise EngineStartError(f"the engine did not start ({self.fatal or f'exit {rc}'})")
            self.t = threading.Thread(target=self._read, daemon=True)
            self.t.start()
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False

    def _read(self):
        try:
            for line in self.p.stdout:
                s = line.strip()
                if not s:
                    continue
                if s.startswith("NOTE "):
                    with self.cv:
                        self.notes.append(s)
                        self.cv.notify_all()
                    continue
                if s.startswith("FATAL "):
                    with self.cv:
                        self.fatal = s
                        self.cv.notify_all()
                    continue
                f = s.split()
                kind = f[0]
                if kind not in ("T", "PP", "DONE", "ERR", "IMG"):
                    continue
                now = time.monotonic()
                rid = _parse_int(f[1]) if len(f) >= 2 else None
                with self.cv:
                    self.log.append((now, kind, rid if rid is not None else -1))
                    if kind == "IMG":
                        if rid is not None and len(f) >= 6:
                            self.imgs[(rid, f[2])] = (int(f[3]), int(f[4]), int(f[5]))
                        self.cv.notify_all()
                        continue
                    if kind == "ERR" and rid is None:
                        self.unframed_errs.append(s)
                        self.cv.notify_all()
                        continue
                    r = self.req.get(rid) if rid is not None else None
                    if r is None:
                        if kind == "ERR":
                            if rid is not None:
                                self.img_errs[rid] = s
                            self.unframed_errs.append(s)
                        self.cv.notify_all()
                        continue
                    if kind == "T" and len(f) >= 3:
                        r["tokens"].append(int(f[2]))
                        r["times"].append(now)
                    elif kind == "PP":
                        r["pp"].append(f)
                    elif kind == "DONE":
                        r.update(_parse_done(f, framed=True), s=now - r["t0"])
                    elif kind == "ERR":
                        r.update(err=s, s=now - r["t0"])
                    self.cv.notify_all()
        except Exception as e:  # noqa: BLE001
            with self.cv:
                self.fatal = self.fatal or f"reader error: {e}"
        finally:
            with self.cv:
                self.closed = True
                self.cv.notify_all()

    def send(self, rid, ids, max_new, spec=0, extra=""):
        line = f"GEN {max_new} rid={rid} spec={spec}{extra} {','.join(map(str, ids))}\n"
        with self._send_mu:
            now = time.monotonic()
            with self.cv:
                self.req[rid] = {"tokens": [], "times": [], "pp": [], "t0": now}
            self.p.stdin.write(line)
            self.p.stdin.flush()
            return now

    def send_many(self, items):
        """Atomically write multiple GEN lines in deterministic order before flushing."""
        lines = []
        with self._send_mu:
            now = time.monotonic()
            with self.cv:
                for it in items:
                    if len(it) == 4:
                        rid, ids, max_new, spec = it
                        extra = ""
                    else:
                        rid, ids, max_new, spec, extra = it
                    self.req[rid] = {"tokens": [], "times": [], "pp": [], "t0": now}
                    lines.append(f"GEN {max_new} rid={rid} spec={spec}{extra} {','.join(map(str, ids))}\n")
            self.p.stdin.write("".join(lines))
            self.p.stdin.flush()
            return now

    def send_img(self, rid, h, path):
        line = f"IMG {'' if rid is None else f'rid={rid} '}{h} {path}\n"
        with self._send_mu:
            if rid is not None:
                with self.cv:
                    self.img_errs.pop(rid, None)
            self.p.stdin.write(line)
            self.p.stdin.flush()

    def wait_img(self, rid, h, timeout=600):
        with self.cv:
            if not self.cv.wait_for(
                lambda: (rid, h) in self.imgs or rid in self.img_errs or self.closed or self.fatal is not None,
                timeout,
            ):
                raise RuntimeError(f"IMG rid={rid} {h}: timed out after {timeout} s")
            if (rid, h) in self.imgs:
                return self.imgs[(rid, h)]
            if rid in self.img_errs:
                raise RuntimeError(f"IMG rid={rid} {h}: {self.img_errs[rid]}")
            raise RuntimeError(f"IMG rid={rid} {h}: engine closed ({self.fatal})")

    def wait_unframed_err(self, count=1, timeout=60):
        with self.cv:
            if not self.cv.wait_for(lambda: len(self.unframed_errs) >= count or self.closed, timeout):
                raise RuntimeError(f"expected {count} unframed ERR(s), timed out")
            return list(self.unframed_errs)

    def stop(self, rid):
        with self._send_mu:
            self.p.stdin.write(f"STOP {rid}\n")
            self.p.stdin.flush()

    def wait(self, rid, until=lambda r: "done" in r or "err" in r, timeout=3600):
        with self.cv:
            ok = self.cv.wait_for(lambda: until(self.req[rid]) or self.closed or self.fatal is not None, timeout)
            if not ok:
                raise RuntimeError(f"request {rid}: no answer in {timeout} s")
            r = self.req[rid]
            if not until(r):
                raise RuntimeError(f"request {rid}: engine ended early ({self.fatal or f'rc={self.p.poll()}'})")
            return r

    def close(self):
        if self._proc_closed:
            return self.p.returncode if self.p else 0
        self._proc_closed = True
        rc = _stop_proc(self.p, timeout=600, drain_stdout=self.t is None)
        if self.t is not None:
            self.t.join(timeout=10)
        return rc

    def quit(self):
        return self.close()


if __name__ == "__main__":
    install_signal_cleanup()
    ap = argparse.ArgumentParser(description="Drive osmos-serve's single-conversation stdin/stdout protocol.")
    ap.add_argument("--exe", default="bin/osmos-serve")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    args = a.args[1:] if a.args[:1] == ["--"] else a.args
    with Engine(a.exe, args) as e:
        for req in sys.stdin:
            if not req.strip():
                continue
            max_new, spec, path = req.split()
            r = e.gen(read_ids(path), int(max_new), int(spec))
            if "err" in r:
                print(r["err"], flush=True)
                continue
            first_s = f"{r['first_s']:.2f} s" if r["first_s"] is not None else "n/a"
            dr_s = f", drafted {r['drafted']}, accepted {r['accepted']}" if r.get("drafted") else ""
            print(f"{path}: {len(r['tokens'])} tokens, hash {hash_tokens(r['tokens']):016x}, reused {r['reused']}, "
                  f"finish {r['finish']}, first token {first_s}, all {r['s']:.1f} s{dr_s}", flush=True)
