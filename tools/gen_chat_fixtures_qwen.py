"""tests/fixtures/chat_qwen.jsonl: Qwen3.8-Flash-Next's own chat template (tokenizer.chat_template in its GGUF) as
transformers renders it - jinja2's sandbox with trim_blocks, lstrip_blocks, loopcontrols, its tojson
(json.dumps, ensure_ascii False) - over chats chosen to cross the template's branches: system and developer messages
merged, thinking on and off, each reasoning effort, earlier reasoning kept or dropped (preserve_thinking, the last
real query), tools and their schemas, tool calls (every argument type, content before them or none, a call without
its `function` wrapper), tool results grouped into one user turn, text parts, Python's whitespace trimmed, and the
template's refusals. then completions parsed back: each assistant turn the template renders, cut at the generation
prompt, read back to its message (reasoning, content, tool calls - a parameter a string where its schema says so,
else its JSON); and completions out of the format (refused). the C port's test reads it (tests/test_chat_qwen.c).
run: python3 tools/gen_chat_fixtures_qwen.py <first shard> <llama.cpp>/gguf-py > tests/fixtures/chat_qwen.jsonl

a line a case: {"kind": "render", "messages", "tools", "thinking", "effort", "preserve", "out" | "error", "text_only"?} or
{"kind": "parse", "text", "thinking", "tools", "out" | "error"}."""
import json
import os
import sys

import jinja2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_chat_fixtures_common import EOS, RUN, TOOLS, WEATHER, call, make_template, parse_chatml  # noqa: E402


def template(shard, gguf_py):
    return make_template(shard, gguf_py)


def render(tpl, messages, tools, thinking, effort, preserve):
    kw = {"messages": messages, "add_generation_prompt": True, "enable_thinking": thinking}
    if tools is not None:
        kw["tools"] = tools
    if effort is not None:
        kw["reasoning_effort"] = effort
    if preserve is not None:
        kw["preserve_thinking"] = preserve
    return tpl.render(**kw)


def parse(text, thinking, tools):
    return parse_chatml(text, thinking, tools)


U = {"role": "user", "content": "Hello"}
A_CALLS = {"role": "assistant", "content": "", "reasoning_content": "two cities",
           "tool_calls": [call("get_weather", {"city": "Paris", "days": 3}), call("get_weather", {"city": "Tōkyō"})]}
TOOL_TURNS = [{"role": "user", "content": "Weather in Paris and Tōkyō?"}, A_CALLS,
              {"role": "tool", "tool_call_id": "c1", "content": "sun, 21°C"},
              {"role": "tool", "tool_call_id": "c2", "content": "rain"}]
HISTORY = [{"role": "user", "content": "2+2?"}, {"role": "assistant", "content": "4", "reasoning_content": " add \n"},
           {"role": "user", "content": "and 3+3?"}]

# (messages, tools, thinking, effort, preserve)
RENDER = [
    ([U], None, True, None, None),
    ([U], None, False, None, None),
    ([U], None, True, "low", None),
    ([U], None, True, "medium", None),
    ([U], None, True, "high", None),
    ([U], None, True, "xhigh", None),
    ([U], None, True, "max", None),
    ([U], None, False, "max", None),
    ([], None, True, None, None),
    ([{"role": "system", "content": "Be brief."}, U], None, True, None, None),
    ([{"role": "system", "content": "Be brief."}, U], None, False, None, None),
    ([{"role": "system", "content": "Be brief."}, {"role": "developer", "content": "  Use metric.\n"},
      {"role": "system", "content": " 　 "}, U], None, True, "low", None),
    ([{"role": "system", "content": [{"type": "text", "text": "part one "}, {"type": "text", "text": "two"}]}, U],
     None, True, None, None),
    ([{"role": "system", "content": None}, U], None, False, None, None),
    ([U, {"role": "assistant", "content": "hi"}, {"role": "system", "content": "late"}, U], None, True, None, None),
    (HISTORY, None, True, None, None),
    (HISTORY, None, True, None, False),
    (HISTORY, None, False, None, False),
    (HISTORY, None, True, None, True),
    ([{"role": "user", "content": "\x1c\x85 padded \xa0 "}], None, True, None, None),
    ([{"role": "user", "content": [{"type": "text", "text": "a "}, {"text": "b"}]}], None, True, None, None),
    ([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}], None, True, None, None),
    # images (osmos-api's vision): around text, two in a turn, a bare image part, in a later turn; a system's refused
    ([{"role": "user", "content": [{"type": "text", "text": "look: "}, {"type": "image_url", "image_url": {"url": "x"}},
                                   {"type": "text", "text": " - what is it?"}]}], None, True, None, None),
    ([{"role": "user", "content": [{"type": "image", "image": "a"}, {"type": "text", "text": "and"},
                                   {"image_url": {"url": "b"}}]}], None, False, None, None),
    ([{"role": "user", "content": [{"image": "a"}, {"type": "text", "text": "first"}]},
      {"role": "assistant", "content": "a cat", "reasoning_content": "it is a cat"},
      {"role": "user", "content": [{"type": "text", "text": "and this?"}, {"type": "image_url", "image_url": {"url": "c"}}]}],
     None, True, None, None),
    ([{"role": "system", "content": [{"type": "text", "text": "see "}, {"type": "image", "image": "s"}]}, U], None, True,
     None, None),
    ([{"role": "user", "content": [{"type": "video", "video": "x"}]}], None, True, None, None),
    ([{"role": "user", "content": [{"type": "audio"}]}], None, True, None, None),
    ([{"role": "user", "content": 3}], None, True, None, None),
    ([{"role": "critic", "content": "x"}], None, True, None, None),
    ([U], TOOLS, True, None, None),
    ([U], TOOLS, False, None, None),
    ([U], TOOLS, True, "medium", None),
    ([{"role": "system", "content": "You are helpful."}, U], TOOLS, True, None, None),
    ([{"role": "system", "content": "You are helpful."}, U], [], True, None, None),
    ([{"role": "system", "content": "You are helpful."}] + TOOL_TURNS, TOOLS, True, None, None),
    (TOOL_TURNS, TOOLS, True, None, False),
    (TOOL_TURNS + [{"role": "assistant", "content": "Paris sun, Tōkyō rain.", "reasoning_content": "both in"},
                   {"role": "user", "content": "thanks"}], TOOLS, True, None, False),
    ([{"role": "user", "content": "go"},
      {"role": "assistant", "content": " Running it. ", "tool_calls": [
          call("run", {"cmd": "ls -la\n/tmp", "env": {"A": "1", "B": [1, 2.5, None]}, "args": ["x", 2],
                       "dry": True, "rate": 0.25, "note": None}),
          call("run", {"cmd": "echo \"hi\""}, wrap=False), call("run", {"cmd": "\"quoted\"", "rate": 2})]},
      {"role": "tool", "content": "ok"}], TOOLS, True, None, None),
    ([{"role": "user", "content": "go"}, {"role": "assistant", "content": None, "tool_calls": [call("run", {})]}],
     TOOLS, False, None, None),
    ([{"role": "user", "content": "go"}, {"role": "assistant", "content": "x", "tool_calls": [call("run", "")]}],
     TOOLS, True, None, None),
    ([{"role": "user", "content": "go"},
      {"role": "assistant", "content": "x", "tool_calls": [call("run", "{\"cmd\": \"ls\"}")]}], TOOLS, True, None, None),
    ([{"role": "user", "content": "go"}, {"role": "assistant", "content": "x", "tool_calls": [call("run", [1])]}],
     TOOLS, True, None, None),
    ([{"role": "user", "content": "go"},
      {"role": "assistant", "content": "x", "tool_calls": [{"type": "function", "function": {"arguments": {}}}]}],
     TOOLS, True, None, None),
    ([{"role": "user", "content": "go"}, {"role": "assistant", "content": "x", "tool_calls": [call("run", None)]}],
     TOOLS, True, None, None),
    ([{"role": "tool", "content": "orphan"}, U], None, True, None, None),
    ([{"role": "system", "content": "s"}, {"role": "tool", "content": "after system"}], None, True, None, None),
    ([U, {"role": "assistant", "content": "a", "reasoning_content": 7}], None, True, None, None),
    ([{"role": "user", "content": "<tool_response>\nx\n</tool_response>"},
      {"role": "assistant", "content": "y", "reasoning_content": "r"}], None, True, None, False),
    ([{"role": "user", "content": "Unicode: 日本語 — ü 😀 \"quotes\" \\ back"}], TOOLS, True, None, None),
]

# completions out of the format, or at its edges: (text, thinking, tools)
PARSE = [
    ("Just text." + EOS, False, None),
    ("let me think\n</think>\n\nThe answer is 4." + EOS, True, None),
    ("no end" , False, None),
    ("no think close" + EOS, True, None),
    ("a<|im_start|>b" + EOS, False, None),
    ("</think>\n\nempty reasoning" + EOS, True, None),
    ("x\n</think>\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n3\n</parameter>\n<parameter=days>\n3"
     "\n</parameter>\n</function>\n</tool_call>" + EOS, True, TOOLS),
    ("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>\n"
     "<tool_call>\n<function=run>\n<parameter=cmd>\nls\n</parameter>\n<parameter=rate>\nNaN\n</parameter>\n"
     "<parameter=args>\n[1, \"a\"]\n</parameter>\n<parameter=extra>\n{\"k\": 1}\n</parameter>\n"
     "<parameter=x>\nnot json\n</parameter>\n</function>\n</tool_call>" + EOS, False, TOOLS),
    ("<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>" + EOS, False, None),
    ("<tool_call>\n<function=save>\n<parameter=text>\n{\"a\": 1}\n</parameter>\n<parameter=n>\n5\n</parameter>\n"
     "<parameter=tag>\nnull\n</parameter>\n<parameter=raw>\ntrue\n</parameter>\n</function>\n</tool_call>" + EOS, False,
     [{"type": "function", "function": {"name": "save", "parameters": {"type": "object", "properties": {
         "text": {"anyOf": [{"type": "string"}, {"type": "null"}]}, "n": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
         "tag": {"oneOf": [{"type": "string"}, {"type": "null"}]}, "raw": {"description": "no type"}}}}}]),
    ("<tool_call>\n<function=f>\n</function>\n</tool_call>\ntrailing" + EOS, False, None),
    ("<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n<parameter=a>\n2\n</parameter>\n</function>\n"
     "</tool_call>" + EOS, False, None),
    ("<tool_call>\n<function=f>\n<parameter=a>\n1\n</function>\n</tool_call>" + EOS, False, None),
    ("<tool_call>\n<function=>\n</function>\n</tool_call>" + EOS, False, None),
    ("<tool_call>\n<function=f>\n</function>" + EOS, False, None),
    ("text\n<tool_call>\n<function=f>\n<parameter=s>\n\n two lines \n\n</parameter>\n</function>\n</tool_call>"
     + EOS, False, None),
]


def main():
    tpl = template(sys.argv[1], sys.argv[2])
    out = []
    for messages, tools, thinking, effort, preserve in RENDER:
        case = {"kind": "render", "messages": messages, "tools": tools, "thinking": thinking, "effort": effort,
                "preserve": preserve}
        try:
            case["out"] = render(tpl, messages, tools, thinking, effort, preserve)
        except jinja2.exceptions.TemplateError as e:
            case["error"] = str(e)
        if media(messages):
            case["text_only"] = True  # rendered by the template, refused here
        out.append(case)
        # each assistant turn rendered, cut at the generation prompt: its completion, parsed back to it
        for i, m in enumerate(messages):
            if m.get("role") != "assistant" or "error" in case or preserve is False:
                continue
            calls = m.get("tool_calls") or []
            if any(not isinstance(c.get("function", c).get("arguments"), dict) for c in calls):
                continue
            out.append(roundtrip(tpl, messages, i, tools, effort))
    for text, thinking, tools in PARSE:
        case = {"kind": "parse", "text": text, "thinking": thinking, "tools": tools}
        try:
            case["out"] = parse(text, thinking, tools)
        except ValueError as e:
            case["error"] = str(e)
        out.append(case)
    sys.stdout.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in out))


def media(messages):
    """a video part: rendered by the template, refused by osmos (an image osmos renders: its vision)"""
    parts = [p for m in messages if isinstance(m.get("content"), list) for p in m["content"]]
    return any(isinstance(p, dict) and ("video" in p or p.get("type") == "video") for p in parts)


def roundtrip(tpl, messages, i, tools, effort):
    """message i (an assistant's), rendered alone after its history in thinking mode: the template's text for it
    after the generation prompt's "<think>\\n" is the completion; parsed, the message the template read"""
    head = render(tpl, messages[:i], tools, True, effort, True)
    whole = tpl.render(messages=messages[:i + 1], tools=tools, add_generation_prompt=False,
                       reasoning_effort=effort or "xhigh")
    gen = "<|im_start|>assistant\n<think>\n"
    assert head.endswith(gen) and whole.startswith(head[:-len(gen)])
    turn = whole[len(head) - len(gen):]
    assert turn.startswith(gen) and turn.endswith(EOS + "\n")
    text = turn[len(gen):-1]
    m = messages[i]
    got = parse(text, True, tools)
    calls = [c.get("function", c) for c in m.get("tool_calls") or []]
    want_calls = [{"type": "function", "function": {"name": c["name"],
                                                     "arguments": json.dumps(c["arguments"], ensure_ascii=False)}}
                  for c in calls]
    rc = m.get("reasoning_content")
    assert got == {"role": "assistant", "content": (m.get("content") or "").strip(),
                   "reasoning_content": rc.strip() if isinstance(rc, str) else "", "tool_calls": want_calls}, got
    return {"kind": "parse", "text": text, "thinking": True, "tools": tools, "out": got}


if __name__ == "__main__":
    main()
