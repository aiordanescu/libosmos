"""tests/fixtures/chat_qwen4.jsonl: Qwen4's official Python chat encoder (encoding_qwen4.py: Qwen4ChatEncoder)
over chats crossing every branch: leading effort turn (xhigh/high/low/off + default high + conflicts + invalid),
tools normalization (wrapped/semi-wrapped/bare), separate verbatim system/developer turns (beginning and mid-chat),
verbatim user turns, tight assistant turns (<think>...</think>content<tool_call>...), preserve_thinking true/false
(with and without user turns, trailing tool turns), individual tool turns (<|im_start|>tool\n...\n<|im_end|>\n),
tool result reordering by tool_call_id (reversed, duplicates, numeric ids, id fallback, unresolved runs kept intact),
argument forms (object, JSON string, list of objects, empty/null), reasoning forms (string, reasoning alias, parts),
and completion parsing round-trips via parse_chatml.

run: python3 tools/gen_chat_fixtures_qwen4.py /media/sirg/Extreme/Qwen4-35B-A3B > tests/fixtures/chat_qwen4.jsonl"""
import importlib.util
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gen_chat_fixtures_common import EOS, TOOLS, call, parse_chatml  # noqa: E402


def load_encoder(model_dir):
    path = os.path.join(model_dir, "encoding_qwen4.py")
    spec = importlib.util.spec_from_file_location("encoding_qwen4", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = mod
    spec.loader.exec_module(mod)
    return mod.Qwen4ChatEncoder(None)


U = {"role": "user", "content": "Hello"}
A_CALLS = {
    "role": "assistant",
    "content": "",
    "reasoning_content": "two cities",
    "tool_calls": [
        {"id": "c1", **call("get_weather", {"city": "Paris", "days": 3})},
        {"id": "c2", **call("get_weather", {"city": "Tōkyō"})},
    ],
}
TOOL_TURNS = [
    {"role": "user", "content": "Weather in Paris and Tōkyō?"},
    A_CALLS,
    {"role": "tool", "tool_call_id": "c1", "content": "sun, 21°C"},
    {"role": "tool", "tool_call_id": "c2", "content": "rain"},
]
TOOL_TURNS_REVERSED = [
    {"role": "user", "content": "Weather in Paris and Tōkyō?"},
    A_CALLS,
    {"role": "tool", "tool_call_id": "c2", "content": "rain"},
    {"role": "tool", "tool_call_id": "c1", "content": "sun, 21°C"},
]
TOOL_TURNS_UNRESOLVED = [
    {"role": "user", "content": "Weather in Paris and Tōkyō?"},
    A_CALLS,
    {"role": "tool", "tool_call_id": "c2", "content": "rain"},
    {"role": "tool", "tool_call_id": "unknown", "content": "snow"},
]
TOOL_TURNS_ID_FALLBACK = [
    {"role": "user", "content": "Numeric ids"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": 10, "type": "function", "function": {"name": "get_weather", "arguments": {"city": "A"}}},
            {"id": 20, "type": "function", "function": {"name": "get_weather", "arguments": {"city": "B"}}},
        ],
    },
    {"role": "tool", "id": 20, "content": "second"},
    {"role": "tool", "id": 10, "content": "first"},
]
TOOL_TURNS_DUP_IDS = [
    {"role": "user", "content": "Dup ids"},
    {
        "role": "assistant",
        "content": "",
        "tool_calls": [
            {"id": "x", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "A"}}},
            {"id": "y", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "B"}}},
            {"id": "x", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "C"}}},
        ],
    },
    {"role": "tool", "tool_call_id": "y", "content": "from-y"},
    {"role": "tool", "tool_call_id": "x", "content": "from-x1"},
    {"role": "tool", "tool_call_id": "x", "content": "from-x2"},
]
HISTORY = [
    {"role": "user", "content": "2+2?"},
    {"role": "assistant", "content": " 4 \n", "reasoning_content": " add \n"},
    {"role": "user", "content": "and 3+3?"},
]
BARE_TOOLS = [
    {"name": "ping", "description": "Ping host", "parameters": {"type": "object", "properties": {}}},
    {"function": {"name": "pong", "parameters": {"type": "object", "properties": {}}}},
]

# (messages, tools, enable_thinking, reasoning_effort, preserve_thinking)
RENDER = [
    ([U], None, True, None, None),
    ([U], None, False, None, None),
    ([U], None, True, "low", None),
    ([U], None, True, "high", None),
    ([U], None, True, "xhigh", None),
    ([U], None, False, "off", None),
    ([U], None, True, "medium", None),
    ([U], None, True, "off", None),
    ([U], None, False, "high", None),
    ([U], None, True, "max", None),
    ([{"role": "system", "content": "Be brief."}, U], None, True, None, None),
    ([{"role": "system", "content": "  Keep spaces.  "}, U], None, False, None, None),
    ([{"role": "system", "content": "Be brief."}, {"role": "developer", "content": "  Use metric.\n"}, U],
     None, True, "low", None),
    ([U, {"role": "assistant", "content": "hi"}, {"role": "system", "content": "late system"}, U],
     None, True, None, None),
    ([{"role": "system", "content": [{"type": "text", "text": "part one "}, {"type": "text", "text": "two"}]}, U],
     None, True, None, None),
    ([{"role": "system", "content": None}, U], None, False, None, None),
    (HISTORY, None, True, None, None),
    (HISTORY, None, True, None, True),
    (HISTORY, None, True, None, False),
    (HISTORY, None, False, None, False),
    ([{"role": "assistant", "content": "first", "reasoning_content": "no user turn"}], None, True, None, False),
    ([{"role": "user", "content": "  keep outer spaces  \n"}], None, True, None, None),
    ([{"role": "user", "content": ["raw ", {"type": "text", "text": "part"}]}], None, True, None, None),
    ([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}], None, True, None, None),
    # images (osmos-api's vision): around text, two in a turn, a bare image part, in a later turn, a system's and a
    # tool's (the encoder renders them in any role)
    ([{"role": "user", "content": ["look: ", {"type": "image_url", "image_url": {"url": "x"}}, " - what is it?"]}],
     None, True, None, None),
    ([{"role": "user", "content": [{"type": "image", "image": "a"}, {"type": "text", "text": "and"},
                                   {"type": "image_url", "image_url": {"url": "b"}}]}], None, False, None, None),
    ([{"role": "user", "content": [{"type": "image", "image": "a"}, "first"]},
      {"role": "assistant", "content": "a cat", "reasoning_content": "it is a cat"},
      {"role": "user", "content": [{"type": "text", "text": "and this?"}, {"type": "image_url", "image_url": {"url": "c"}}]}],
     None, True, None, None),
    ([{"role": "system", "content": [{"type": "text", "text": "see "}, {"type": "image", "image": "s"}]}, U], None, True,
     None, None),
    ([U, {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", **call("get_weather", {"city": "Paris"})}]},
      {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "chart:"}, {"type": "image", "image": "t"}]}],
     TOOLS, True, None, None),
    ([{"role": "user", "content": [{"type": "video", "video": "x"}]}], None, True, None, None),
    ([{"role": "user", "content": [{"type": "audio", "audio": "x"}]}], None, True, None, None),
    ([{"role": "user", "content": 3}], None, True, None, None),
    ([{"role": "critic", "content": "x"}], None, True, None, None),
    ([U], TOOLS, True, None, None),
    ([U], TOOLS, False, None, None),
    ([U], BARE_TOOLS, True, "xhigh", None),
    ([{"role": "system", "content": "You are helpful."}, U], TOOLS, True, None, None),
    ([{"role": "system", "content": "You are helpful."}, U], [], True, None, None),
    ([{"role": "system", "content": "You are helpful."}] + TOOL_TURNS, TOOLS, True, None, None),
    (TOOL_TURNS, TOOLS, True, None, False),
    (TOOL_TURNS_REVERSED, TOOLS, True, None, True),
    (TOOL_TURNS_UNRESOLVED, TOOLS, True, None, True),
    (TOOL_TURNS_ID_FALLBACK, TOOLS, True, None, True),
    (TOOL_TURNS_DUP_IDS, TOOLS, True, None, True),
    (TOOL_TURNS + [{"role": "assistant", "content": "Paris sun, Tōkyō rain.", "reasoning_content": "both in"},
                   {"role": "user", "content": "thanks"}], TOOLS, True, None, False),
    ([{"role": "user", "content": "go"},
      {"role": "assistant", "content": " Running it. ", "reasoning": [{"type": "text", "text": "  step 1 "}, "step 2  "],
       "tool_calls": [
           call("run", {"cmd": "ls -la\n/tmp", "env": {"A": "1", "B": [1, 2.5, None]}, "args": ["x", 2],
                        "dry": True, "rate": 0.25, "note": None}),
           call("run", {"cmd": "echo \"hi\""}, wrap=False),
           call("run", "{\"cmd\": \"quoted\", \"rate\": 2}"),
       ]},
      {"role": "tool", "content": " ok "}], TOOLS, True, None, None),
    ([{"role": "user", "content": "list args"},
      {"role": "assistant", "content": "", "tool_calls": [
          call("run", [{"cmd": "a"}, {"dry": False}])
      ]}], TOOLS, True, None, None),
    ([{"role": "user", "content": "empty args"},
      {"role": "assistant", "content": None, "tool_calls": [call("run", {}), call("run", ""), call("run", None)]}],
     TOOLS, False, None, None),
    ([{"role": "user", "content": "bad json args"},
      {"role": "assistant", "content": "x", "tool_calls": [call("run", "{not json")]}], TOOLS, True, None, None),
    ([{"role": "user", "content": "bad list args"},
      {"role": "assistant", "content": "x", "tool_calls": [call("run", [1])]}], TOOLS, True, None, None),
    ([{"role": "user", "content": "Unicode: 日本語 — ü 😀 \"quotes\" \\ back"}], TOOLS, True, None, None),
]

PARSE = [
    ("Just text." + EOS, False, None),
    ("let me think</think>The answer is 4." + EOS, True, None),
    ("</think>Direct answer with empty think." + EOS, True, None),
    ("no end", False, None),
    ("no think close" + EOS, True, None),
    ("a<|im_start|>b" + EOS, False, None),
    ("plan</think>Checking.<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
     "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>"
     "<tool_call>\n<function=get_weather>\n<parameter=city>\nTōkyō\n</parameter>\n</function>\n</tool_call>" + EOS,
     True, TOOLS),
    ("<tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>" + EOS, False, None),
    ("<tool_call>\n<function=f>\n</function>\n</tool_call>trailing" + EOS, False, None),
]


def media(messages):
    """a video or an audio part: rendered by the encoder, refused by osmos (an image osmos renders: its vision)"""
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and (
                    p.get("type") in ("video", "video_url", "audio", "audio_url")
                    or any(k in p for k in ("video", "video_url", "audio", "audio_url"))
                ):
                    return True
    return False


def roundtrip(enc, messages, i, tools, effort):
    head = enc.render_string(messages[:i], tools=tools, add_generation_prompt=True,
                             enable_thinking=True, reasoning_effort=effort, preserve_thinking=True)
    whole = enc.render_string(messages[:i + 1], tools=tools, add_generation_prompt=False,
                              enable_thinking=True, reasoning_effort=effort, preserve_thinking=True)
    gen = "<|im_start|>assistant\n<think>"
    assert head.endswith(gen) and whole.startswith(head[:-len(gen)])
    turn = whole[len(head) - len(gen):]
    assert turn.startswith(gen) and turn.endswith(EOS + "\n")
    text = turn[len(gen):-1]
    got = parse_chatml(text, True, tools)
    return {"kind": "parse", "text": text, "thinking": True, "tools": tools, "out": got}


def main():
    enc = load_encoder(sys.argv[1])
    out = []
    for messages, tools, thinking, effort, preserve in RENDER:
        case = {"kind": "render", "messages": messages, "tools": tools, "thinking": thinking, "effort": effort,
                "preserve": preserve}
        try:
            case["out"] = enc.render_string(messages, tools=tools, add_generation_prompt=True,
                                            enable_thinking=thinking, reasoning_effort=effort,
                                            preserve_thinking=preserve)
        except ValueError as e:
            case["error"] = str(e)
        if media(messages):
            case["text_only"] = True
        out.append(case)
        if "error" not in case and thinking and preserve is not False and not media(messages):
            for i, m in enumerate(messages):
                if m.get("role") != "assistant":
                    continue
                calls = m.get("tool_calls") or []
                if any(not isinstance(c.get("function", c).get("arguments"), dict) for c in calls):
                    continue
                out.append(roundtrip(enc, messages, i, tools, effort))
    for text, thinking, tools in PARSE:
        case = {"kind": "parse", "text": text, "thinking": thinking, "tools": tools}
        try:
            case["out"] = parse_chatml(text, thinking, tools)
        except ValueError as e:
            case["error"] = str(e)
        out.append(case)
    sys.stdout.write("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in out))


if __name__ == "__main__":
    main()
