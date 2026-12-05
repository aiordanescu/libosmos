#!/usr/bin/env python3
"""osmos-serve's protocol, scripted, for osmos-api's tests: READY after FAKE_DIR/ready appears; a GEN answered with
the ids in FAKE_DIR/reply (its first line; a second line, if any, the finish: stop by default, "exit" to die
mid-answer), a token every FAKE_DIR/pace seconds (0.01), FAKE_DIR/delay seconds (none) before the first (a long
prompt's read); a STOP ends its run (cancel). every line in, and the argv,
logged to FAKE_DIR/log"""
import os
import sys
import threading
import time

D = os.environ["FAKE_DIR"]
lock = threading.Lock()
stopped = set()


def log(s):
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
    while time.time() - t0 < delay and rid not in stopped:  # (a prompt's read: no token yet)
        time.sleep(0.01)
    if delay > 0 and rid in stopped:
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
    n = 0
    for t in ids:
        if rid in stopped:
            out(f"DONE {rid} {n} {prompt_n} 12.5 {n * 10.0} cancel 0 0 0 0 0")
            return
        if finish == "exit" and n == len(ids) // 2:
            os._exit(3)
        out(f"T {rid} {t}")
        n += 1
        time.sleep(pace)
    while finish == "hold" and rid not in stopped:
        time.sleep(0.01)
    out(f"DONE {rid} {n} {prompt_n} 12.5 {n * 10.0} {'cancel' if finish == 'hold' else finish} 0 0 0 0 0")


log("ARGV " + " ".join(sys.argv[1:]))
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
    elif line.startswith("STOP "):
        stopped.add(line.split()[1])
    elif line == "QUIT":
        break
