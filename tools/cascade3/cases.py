"""The prompts the engine's and the server's tests share, and NVIDIA's own rendering and tokenizer over them."""
import json
import os

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

LABELS = {"red": "ORCHID", "blue": "MAPLE", "green": "LANTERN", "white": "TIGER", "gold": "COMET"}
INTRO = "Remember these secret labels for the entire conversation.\n" + "".join(
    f"The secret label for {k} is {v}.\n" for k, v in LABELS.items())
FILLER = "The following line is unrelated filler.\n"  # 7 tokens


def tool(name, description, **properties):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(properties)}}}


def user(text):
    return {"role": "user", "content": text}


def recall(key, tokens, intro=True):
    """a label given at the start, asked for after about so many tokens of filler"""
    return user((INTRO if intro else "") + FILLER * (tokens // 7) +
                f"What is the secret label for {key}? Reply only with the label.")


WEATHER = tool("get_weather", "Get current weather for a city.", city={"type": "string"})
RUN = tool("run", "Run a shell command.", cmd={"type": "string"}, dry_run={"type": "boolean"}, timeout={"type": "integer"})
PARIS = {"messages": [user("What is the capital of France? Answer in one word.")]}
CALL = {"messages": [user("Call get_weather for Paris. Use the tool now.")], "tools": [WEATHER], "thinking": True}


class Reference:
    def __init__(self, root):  # NVIDIA's tokenizer.json and chat_template.jinja
        self.tok = Tokenizer.from_file(os.path.join(root, "tokenizer.json"))
        env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
        env.filters["tojson"] = lambda x: json.dumps(x, ensure_ascii=False)
        with open(os.path.join(root, "chat_template.jinja"), encoding="utf-8") as f:
            self.template = env.from_string(f.read())

    def ids(self, case):
        text = self.template.render(messages=case["messages"], tools=case.get("tools") or [],
                                    enable_thinking=case.get("thinking", False), add_generation_prompt=True)
        return self.tok.encode(text, add_special_tokens=False).ids

    def text(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)
