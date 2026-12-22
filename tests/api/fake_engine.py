#!/usr/bin/env python3
"""osmos-serve's protocol, scripted, for osmos-api's tests: READY after FAKE_DIR/ready appears; a GEN answered with
the ids in FAKE_DIR/reply (its first line; a second line, if any, the finish: stop by default, "exit" to die
mid-answer), a token every FAKE_DIR/pace seconds (0.01), FAKE_DIR/delay seconds (none) before the first (a long
prompt's read); a STOP ends its run (cancel); an IMG answered with the grid in FAKE_DIR/img_grid ("1 2 2" by
default), refused (ERR) when its hash is in FAKE_DIR/img_refuse, or exits if FAKE_DIR/img_exit exists - its file's
bytes' FNV-1a logged beside it; FAKE_DIR/quit_hold: never ends (a wedged engine). every line in, the argv, and whether
OSMOS_API_KEY reached it, logged to FAKE_DIR/log"""
import os
import sys
import threading
import time

D = os.environ["FAKE_DIR"]
lock = threading.Lock()
stopped = set()


def is_stopped(rid):
    with lock:
        return rid in stopped


def log(s):
    with lock:
        with open(os.path.join(D, "log"), "a") as f:
            f.write(s + "\n")


def out(s):
    with lock:
        sys.stdout.write(s + "\n")
        sys.stdout.flush()


def answer(rid, prompt_n):
    lines = open(os.path.join(D, "reply")).read().split("\n")
    ids = [int(x) for x in lines[0].split(",") if x]
    finish = lines[1] if len(lines) > 1 and lines[1] else "stop"
    pace = float(open(os.path.join(D, "pace")).read()) if os.path.exists(os.path.join(D, "pace")) else 0.01
    dp = os.path.join(D, "delay")
    delay = float(open(dp).read()) if os.path.exists(dp) else 0.0
    rp = os.path.join(D, "reused")
    reused = int(open(rp).read()) if os.path.exists(rp) else 0
    if reused > prompt_n:
        reused = prompt_n
    vp = os.path.join(D, "via")
    via = open(vp).read().strip() if os.path.exists(vp) else ("held" if reused > 0 else "none")
    cp = os.path.join(D, "chunks")
    chunks = int(open(cp).read()) if os.path.exists(cp) else 1
    t0 = time.time()
    while time.time() - t0 < delay and not is_stopped(rid):
        time.sleep(0.01)
    if delay > 0 and is_stopped(rid):
        out(f"DONE {rid} 0 {prompt_n} 0.0 0.0 cancel 0 0 0 0 0")
        return
    if chunks > 1 and prompt_n > reused + 1:
        mid = reused + max(1, (prompt_n - reused) // 2)
        out(f"PP {rid} {mid} {prompt_n} 6.0 1000.0 {reused} {via}")
        time.sleep(0.02)
    out(f"PP {rid} {prompt_n} {prompt_n} 12.5 1000.0 {reused} {via}")
    if finish == "error":
        out(f"ERR {rid} fake failure")
        return
    if finish == "kv_full":
        out(f"ERR {rid} KV cache pool full")
        return
    if finish == "wait_full":
        out(f"ERR {rid} wait queue full")
        return
    n = 0
    for t in ids:
        if is_stopped(rid):
            out(f"DONE {rid} {n} {prompt_n} 12.5 {n * 10.0} cancel 0 0 0 0 0")
            return
        if finish == "exit" and n == len(ids) // 2:
            os._exit(3)
        out(f"T {rid} {t}")
        n += 1
        time.sleep(pace)
    while finish == "hold" and not is_stopped(rid):
        time.sleep(0.01)
    out(f"DONE {rid} {n} {prompt_n} 12.5 {n * 10.0} {'cancel' if finish == 'hold' else finish} 0 0 0 0 0")


def fnv(b):
    h = 1469598103934665603
    for x in b:
        h = ((h ^ x) * 1099511628211) & 0xffffffffffffffff
    return h


def image(line):
    _, rid, hsh, path = line.split(" ", 3)
    rid = rid.split("=")[1]
    if os.path.exists(os.path.join(D, "img_exit")):
        os._exit(4)
    try:
        with open(path, "rb") as f:
            got = "%016x" % fnv(f.read())
    except OSError:
        got = "unread"
    log(f"IMGFILE {hsh} {got}")
    rp = os.path.join(D, "img_refuse")
    if os.path.exists(rp) and hsh in open(rp).read():
        out(f"ERR {rid} the image source refused it")
        return
    gp = os.path.join(D, "img_grid")
    grid = open(gp).read().strip() if os.path.exists(gp) else "1 2 2"
    out(f"IMG {rid} {hsh} {grid}")


log("ARGV " + " ".join(sys.argv[1:]))
log("ENV OSMOS_API_KEY " + ("set" if "OSMOS_API_KEY" in os.environ else "unset"))
while not os.path.exists(os.path.join(D, "ready")):
    time.sleep(0.02)
kn = os.path.join(D, "kv_note")
if os.path.exists(kn):
    out(open(kn).read().strip())
out("READY 4096 stop multi=1")
for line in sys.stdin:
    line = line.rstrip("\n")
    log(line)
    if line.startswith("GEN "):
        parts = line.split()
        rid = parts[2].split("=")[1]
        threading.Thread(target=answer, args=(rid, len(parts[-1].split(","))), daemon=True).start()
    elif line.startswith("IMG "):
        image(line)
    elif line.startswith("STOP "):
        with lock:
            stopped.add(line.split()[1])
    elif line == "QUIT":
        break
while os.path.exists(os.path.join(D, "quit_hold")):  # a wedged engine: never ends on QUIT or EOF (killed)
    time.sleep(0.05)
