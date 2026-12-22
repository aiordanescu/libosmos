"""tests/fixtures/chat_cascade.jsonl: Cascade 3's chat template (nvidia/Nemotron-Labs-Cascade-3-30B-A3B's
chat_template.jinja @69f8b67) as transformers renders it - jinja2's sandbox with trim_blocks and lstrip_blocks, its
tojson (json.dumps, ensure_ascii False) - over chats that cross the template's branches: with and without a system
message and tools, a schema's extra keys (a function's, its parameters' and one parameter's), a type given as a list, an
assistant's reasoning (reasoning_content, its content's own think block, neither), tool calls (every argument type,
content before them or none), tool results in one turn, a later system message, thinking off. osmos's own: text parts
joined (the template would write Python's list; "joined"), and what it refuses ("osmos_refuses").
the C port's test reads it (tests/test_chat_cascade.c).
run: python3 tools/gen_chat_fixtures_cascade.py <chat_template.jinja> > tests/fixtures/chat_cascade.jsonl

a line a case: {"messages", "tools", "thinking", "out", "osmos_refuses"?, "joined"?}."""
import json
import os
import sys

from jinja2.sandbox import ImmutableSandboxedEnvironment

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_chat_fixtures_common import RUN, TOOLS, call  # noqa: E402

STRICT = {"type": "function", "function": {
    "name": "edit", "description": "  Edit a file.\n", "strict": True,
    "parameters": {"$schema": "http://json-schema.org/draft-07/schema#", "type": "object", "additionalProperties": False,
                   "properties": {
                       "path": {"type": "string", "description": " where ", "pattern": " ^/ "},
                       "mode": {"enum": ["add", "del"], "type": "string", "default": None},
                       "limit": {"type": ["integer", "null"], "default": 10, "exclusiveMinimum": 0.5},
                       "edits": {"type": "array", "items": {"type": "object", "properties": {"a": {"type": "string"}}}},
                       "any": {"anyOf": [{"type": "string"}, {"type": "null"}]}},
                   "required": ["path", "mode"]}}}
BARE = {"name": "ping"}  # no wrapper, description or parameters
U = {"role": "user", "content": "Hello"}
SYS = {"role": "system", "content": "You are helpful."}
CALLS = {"role": "assistant", "content": "", "reasoning_content": " two cities\n",
         "tool_calls": [call("get_weather", {"city": "Paris", "days": 3}), call("get_weather", {"city": "Tōkyō"})]}
TURNS = [{"role": "user", "content": "Weather in Paris and Tōkyō?"}, CALLS,
         {"role": "tool", "tool_call_id": "c1", "content": "sun, 21°C\n"},
         {"role": "tool", "tool_call_id": "c2", "content": "rain"}]


def said(content, **kw):
    return [{"role": "user", "content": "q"}, dict({"role": "assistant", "content": content}, **kw),
            {"role": "user", "content": "q2"}]


# (messages, tools, thinking)
CASES = [
    ([U], None, True), ([U], None, False), ([SYS, U], None, True), ([SYS, U], [], True),
    ([{"role": "system", "content": "  Be brief.\n"}, U], None, False),
    ([{"role": "system", "content": ""}, U], TOOLS, True),
    ([U, {"role": "assistant", "content": "hi"}, {"role": "system", "content": "late"}, U], None, True),
    ([{"role": "user", "content": " \x1c padded \xa0 "}], None, True),
    ([{"role": "user", "content": "Unicode: 日本語 — ü 😀 \"quotes\" \\ back"}], TOOLS, True),
    ([U], TOOLS, True), ([U], TOOLS, False), ([SYS, U], TOOLS, True), ([SYS, U], [STRICT, BARE, RUN], True),
    (said("4", reasoning_content=" add \n"), None, True), (said("4", reasoning_content=" add \n"), None, False),
    (said("  4 \n", reasoning_content="  "), None, True), (said("  4 \n"), None, True), (said(None), None, True),
    (said("<think>\nr1\n</think>\n\n  final "), None, True), (said("a</think> b"), None, True),
    (said(" kept <think> as text"), None, True), (said("<think>x</think>y", reasoning_content="z"), None, True),
    ([SYS] + TURNS, TOOLS, True), (TURNS, TOOLS, False),
    (TURNS + [{"role": "assistant", "content": "Paris sun.", "reasoning_content": "both in"}, U], TOOLS, True),
    (said(" Running it. ", tool_calls=[
        call("run", {"cmd": "ls -la\n/tmp", "env": {"A": "1", "B": [1, 2.5, None]}, "args": ["x", 2], "dry": True,
                     "rate": 0.25, "note": None}),
        call("run", {"cmd": "echo \"hi\" && a<b", "dry": False}, wrap=False)]), TOOLS, True),
    (said(None, tool_calls=[call("run", {})]), TOOLS, False),
    (said("<think>why</think> now ", tool_calls=[call("run", {"cmd": "ls"})]), TOOLS, True),
    ([{"role": "tool", "content": "first"}, U], None, True),
    ([{"role": "user", "content": [{"type": "text", "text": "a "}, {"type": "text", "text": "b"}]}], None, True),
    (said([{"type": "text", "text": " x"}, {"type": "text", "text": "y "}]), None, True),
    ([U, {"role": "tool", "content": [{"type": "text", "text": "r"}]}], None, True),
]
REFUSED = [
    ([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}], None),
    ([{"role": "user", "content": None}], None), ([U, {"role": "tool", "content": {"rows": 1}}], None),
    ([{"role": "critic", "content": "x"}], None),
    (said("x", tool_calls=[call("r<un", {"cmd": "ls"})]), TOOLS), (said("x", tool_calls=[call("run", {"c\nmd": 1})]), TOOLS),
    ([U], [{"type": "function", "function": {"name": "a>b"}}]),
    ([U], [{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {"<x": {}}}}}]),
]


def joined(messages):
    out = [dict(m, content="".join(p["text"] for p in m["content"])) if isinstance(m["content"], list) else m
           for m in messages]
    return out, out != messages


def main():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    env.filters["tojson"] = lambda x: json.dumps(x, ensure_ascii=False)
    with open(sys.argv[1], encoding="utf-8") as f:
        tpl = env.from_string(f.read())
    for messages, tools, thinking in CASES:
        read, parts = joined(messages)
        kw = {} if tools is None else {"tools": tools}
        case = {"messages": messages, "tools": tools, "thinking": thinking,
                "out": tpl.render(messages=read, enable_thinking=thinking, add_generation_prompt=True, **kw)}
        if parts:
            case["joined"] = True
        print(json.dumps(case, ensure_ascii=False))
    for messages, tools in REFUSED:
        print(json.dumps({"messages": messages, "tools": tools, "thinking": True, "osmos_refuses": True}, ensure_ascii=False))


if __name__ == "__main__":
    main()
