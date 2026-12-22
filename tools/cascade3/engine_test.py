"""osmos-serve-cascade3 on the real model: engine_test.py ENGINE MODEL TOKENIZER_DIR (a few minutes, one GPU),
osmos-api beside ENGINE.

  tokens     chats' text as the engine's tokenizer reads it: NVIDIA's ids
  parity     a prompt read 1, 7 and 512 tokens at a time: the first step's logits bit for bit, the same tokens
  reference  the 28-token prompt's logits against the NumPy forward (reference.py), every one within 0.01
  answers    Paris, a get_weather call, a label recalled past 900 tokens
  sessions   a kept prompt extended, replayed, evicted, RESET; one that leaves it read from the start
  cancel     a STOP during a long read ends it; the same prompt goes on from there to the answer it has uncancelled
  sampling   a seed the same tokens again, another seed others, temp=0 the greedy ones
  refusals   a context, a budget, a token or a key the engine does not take: said, and the next request answered
"""
import os
import subprocess
import sys
import tempfile

from cases import CALL, PARIS, Reference, recall, user

ENGINE, MODEL, ROOT = sys.argv[1:4]
REF = Reference(ROOT)
EOS = 11


def once(ids, chunk, new, logits):
    p = subprocess.run([ENGINE, MODEL, str(chunk), str(new)], input=" ".join(map(str, ids)), text=True, check=True,
                       capture_output=True, env=dict(os.environ, CASCADE_LOGITS=logits))
    print("  " + p.stderr.replace("\n", "  "), flush=True)
    with open(logits, "rb") as f:
        return [int(t) for t in p.stdout.split()], f.read()


class Child:
    def __init__(self, cap):
        self.p = subprocess.Popen([ENGINE, "--model", MODEL, "--max-context", str(cap)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True, bufsize=1)
        assert self.line()[:2] == ["READY", str(cap)]
        self.rid = 0

    def line(self):
        return self.p.stdout.readline().split()

    def send(self, text):
        self.p.stdin.write(text + "\n")

    def gen(self, ids, new=16, keys="", stop_after=None):
        """(tokens, reused, finish); stop_after: a STOP after that many PP or T lines"""
        self.rid += 1
        self.send(f"GEN {new} rid={self.rid} spec=0 {keys}{','.join(map(str, ids))}")
        out, reused, seen = [], None, 0
        while True:
            row = self.line()
            assert row and row[1] == str(self.rid), row
            if row[0] == "ERR":
                return " ".join(row[2:])
            if row[0] == "DONE":
                assert int(row[2]) == len(out) and int(row[3]) == len(ids), row
                return out, reused, row[6]
            seen += 1
            if seen == stop_after:
                self.send(f"STOP {self.rid}")
            if row[0] == "PP":
                assert int(row[3]) == len(ids) and int(row[2]) <= len(ids), row
                reused = int(row[6])
            else:
                out.append(int(row[2]))


def tokens():
    api = os.path.join(os.path.dirname(os.path.abspath(ENGINE)), "osmos-api")
    odd = user("In 2026, 1234567 x 0.5 = ?\n\n\tdef f(x):  return x\u00b2 # \u65e5\u672c\u8a9e \U0001f600 don't  \r\n")
    for case in (PARIS, CALL, {"messages": [odd]}, {"messages": [recall("red", 900)]}):
        text = REF.text(REF.ids(case))
        out = subprocess.run([api, "--tokenize", "--model", MODEL], input=text.encode(), stdout=subprocess.PIPE, check=True).stdout
        assert [int(t) for t in out.split(b",")] == REF.ids(case), text
    print("tokens: ok", flush=True)


def parity():
    paris, call, label = REF.ids(PARIS), REF.ids(CALL), REF.ids({"messages": [recall("red", 900)]})
    with tempfile.TemporaryDirectory() as tmp:
        for name, ids, new, want in (("paris", paris, 8, "Paris<|im_end|>"), ("call", call, 160, None),
                                     ("label", label, 12, "ORCHID<|im_end|>")):
            runs = [once(ids, chunk, new, f"{tmp}/{name}{chunk}") for chunk in (512, 7, 1)]
            assert runs[0] == runs[1] == runs[2], name + ": bits differ between chunks"
            text = REF.text(runs[0][0])
            assert text == want if want else text.count("<function=get_weather>\n<parameter=city>\nParis\n") == 1, text
        with open(f"{tmp}/ids", "w") as f:
            print(*paris, file=f)
        subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference.py"), MODEL,
                        f"{tmp}/ids", f"{tmp}/paris512"], check=True, env=dict(os.environ, OPENBLAS_NUM_THREADS="4"))
    print("parity, reference and answers: ok", flush=True)


def sessions():
    a, b = REF.ids(PARIS), REF.ids(CALL)
    long = REF.ids({"messages": [recall("blue", 8000)]})
    c = Child(16384)
    whole = c.gen(a)
    assert whole[1:] == (0, "stop")
    c.send("RESET"), c.line()
    assert c.gen(a[:14])[1] == 0
    other = c.gen(b)
    assert c.gen(a) == (whole[0], 14, "stop") and c.gen(b) == (other[0], len(b), other[2])
    assert c.gen(a) == (whole[0], len(a), "stop")
    assert c.gen(a[:-1])[1] == 0  # shorter than what is kept: read from the start
    c.send("RESET"), c.line()
    assert c.gen(a) == whole and c.gen(b) == other
    print("sessions: ok", flush=True)

    fresh = c.gen(long)
    assert REF.text(fresh[0]) == "MAPLE<|im_end|>" and fresh[1] == 0
    c.send("RESET"), c.line()
    assert c.gen(long, stop_after=3)[2] == "cancel"
    again = c.gen(long)
    assert again[0] == fresh[0] and 1024 <= again[1] < len(long) and again[1] % 512 == 0, again
    assert c.gen(b, 64, stop_after=5)[2] == "cancel" and c.gen(b) == (other[0], len(b), other[2])
    print(f"cancel: ok, went on from {again[1]} of {len(long)}", flush=True)

    story = REF.ids({"messages": [user("Write one sentence about a lighthouse.")]})
    greedy, hot = c.gen(story, 24)[0], [c.gen(story, 24, f"temp=1.5 top_p=0.95 seed={s} ")[0] for s in (1, 1, 2)]
    assert hot[0] == hot[1] != hot[2] and c.gen(story, 24, "temp=1 top_k=1 seed=3 ")[0] == greedy
    print("sampling: ok", flush=True)

    for ids, new, keys, why in ((a, 16384, "", "fit"), (long, 16384 - len(long) + 1, "", "fit"), ([1, 131072], 4, "", "vocabulary"),
                                (a, 4, "temp=-1 ", "temp"), (a, 4, "img=3:00000000000000aa ", "")):
        said = c.gen(ids, new, keys)
        assert isinstance(said, str) and why in said, said
    assert c.gen(a)[0] == whole[0]
    c.send("QUIT")
    assert c.p.wait(30) == 0
    for cap in ("0", "-1", "1048577", "8192x"):
        p = subprocess.run([ENGINE, "--model", MODEL, "--max-context", cap], stdin=subprocess.DEVNULL, capture_output=True)
        assert p.returncode and b"READY" not in p.stdout, cap
    print("refusals: ok", flush=True)


tokens()
parity()
sessions()
