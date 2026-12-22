"""Cascade 3 through osmos-api: http_test.py API MODEL [TOKENS ...] - a chat, tool calls with their results, sampling,
then for each TOKENS a label recalled after that much filler, read cold and again from the kept prompt, timed."""
import contextlib
import json
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from cases import CALL, LABELS, PARIS, RUN, recall, user


@contextlib.contextmanager
def server(api, model, cap):
    with tempfile.TemporaryDirectory() as tmp:
        with open(f"{tmp}/osmos.json", "w") as f:
            json.dump(dict(pack="cascade3", model=model, max_context=cap, parallel=1, no_guess=True), f)
        proc = subprocess.Popen([api, "--config", f"{tmp}/osmos.json", "--host", "127.0.0.1", "--port", "0",
                                 "--port-file", f"{tmp}/port"])
        try:
            port, until = "", time.monotonic() + 180
            while not port and proc.poll() is None and time.monotonic() < until:
                time.sleep(.2)
                with contextlib.suppress(FileNotFoundError), open(f"{tmp}/port") as f:
                    port = f.read().strip()

            def ask(case, **kw):
                body = dict(dict(model="osmos-cascade3", temperature=0, max_tokens=400, messages=case["messages"],
                                 chat_template_kwargs={"enable_thinking": case.get("thinking", False)}), **kw)
                if case.get("tools"):
                    body["tools"] = case["tools"]
                req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(),
                                             {"Content-Type": "application/json"})
                while True:
                    try:
                        start = time.monotonic()
                        with urllib.request.urlopen(req, timeout=3600) as r:
                            out = json.load(r)
                        return out["choices"][0]["message"], out["usage"], time.monotonic() - start
                    except urllib.error.HTTPError as e:
                        if e.code != 503 or time.monotonic() > until:  # loading
                            raise RuntimeError(e.read()) from e
                        time.sleep(1)

            yield ask
        finally:
            proc.terminate()
            proc.wait(30)


def cached(usage):
    return usage["prompt_tokens_details"]["cached_tokens"]


def main():
    api, model, lengths = sys.argv[1], sys.argv[2], [int(n) for n in sys.argv[3:]]
    with server(api, model, max(lengths + [8192]) + 4096) as ask:
        said, usage, _ = ask(PARIS)
        assert said["content"].strip().rstrip(".") == "Paris", said
        said, usage, _ = ask(CALL)
        call, = said["tool_calls"]
        assert call["function"]["name"] == "get_weather" and json.loads(call["function"]["arguments"]) == {"city": "Paris"}
        follow = dict(CALL, thinking=False, messages=CALL["messages"] + [
            said, {"role": "tool", "tool_call_id": call["id"], "content": "Sunny, 22 degrees Celsius."},
            user("What was the temperature? Reply only with the number.")])
        said, more, _ = ask(follow)
        assert "22" in said["content"] and cached(more) == usage["prompt_tokens"], (said, more)
        said, _, _ = ask({"messages": [user("Use run to do a dry run of `rm -r build` with a 30 second timeout.")],
                          "tools": [RUN], "thinking": True})
        args = json.loads(said["tool_calls"][0]["function"]["arguments"])
        print("typed arguments", args)
        assert args["dry_run"] is True and args["timeout"] == 30, args
        hot = [ask({"messages": [user("Name an unusual animal.")]}, temperature=1.2, seed=s)[0]["content"] for s in (5, 5)]
        assert hot[0] == hot[1], hot
        print("chat, tools, their results and sampling: ok", flush=True)
        for i, n in enumerate(lengths):
            key = list(LABELS)[i % len(LABELS)]
            case = {"messages": [recall(key, n)]}
            for turn in ("cold", "kept"):
                said, usage, took = ask(case)
                print(f"{turn} {usage['prompt_tokens']} tokens, {cached(usage)} kept: {said['content']!r} in {took:.2f} s", flush=True)
                assert said["content"].strip() == LABELS[key], key
            assert cached(usage) == usage["prompt_tokens"]


main()
