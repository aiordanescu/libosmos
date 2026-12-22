# Cascade 3 on gfx1151 (experimental)

NVIDIA's Nemotron-Labs-Cascade-3-30B-A3B: 23 Mamba-2 blocks, 6 attention blocks and 23 mixture-of-experts blocks, each
its own residual. No family in `src/` has that schedule, so it runs in its own engine process,
`osmos-serve-cascade3`, which speaks `osmos-serve`'s protocol. `osmos-api` starts it when the file's architecture is
`nemotron_h_moe`. The design is in [DESIGN.md](../../DESIGN.md), the numbers in [RESULTS.md](RESULTS.md).

## Run it

On ROCm 7.2, from the repo's root:

```sh
git submodule update --init third_party/libevt
make -j8 cascade3
hf download Jpluethe/Nemotron-Labs-Cascade-3-30B-A3B-GGUF cascade-3-Q4_0-experts-Q8_0.gguf \
  --revision 9f05e941b64ea074ffef4bc4db71739ec5228a4d --local-dir .
echo "7c339b1f80e0087f77f35e75eaf4479d0970d4ee775e9390a2b93e7483548b48  cascade-3-Q4_0-experts-Q8_0.gguf" | sha256sum -c -
echo '{"pack":"cascade3","model":"cascade-3-Q4_0-experts-Q8_0.gguf","parallel":1,"max_context":131072,"no_guess":true}' > osmos.json
bin/osmos-api --config osmos.json --port 8080
```

The model's name is `osmos-cascade3`. Chats, tools and their results, thinking on or off, streaming, and temperature,
top_p, top_k, min_p and seed work as they do for the other families.

## What it does not do

- One conversation at a time (`parallel` 1), no drafter, no images.
- Only this file: Q4_0 experts, Q8_0 for the other matrices. Any other shape or type is refused at load.
- Two prompts are kept in memory, none on disk. A prompt goes on from a kept one only when it starts with all of it:
  Mamba's state cannot be rolled back.
- The context is limited by memory: 36 KiB a token for the working copy and the two kept prompts, 4.5 GiB at 131,072.

## Test it

`make tests` covers the chat template (against NVIDIA's own rendering, `tests/test_chat_cascade.c`) and the tokenizer's
splits. The rest needs the model, the GPU, and NVIDIA's tokenizer files:

```sh
hf download nvidia/Nemotron-Labs-Cascade-3-30B-A3B tokenizer.json chat_template.jinja \
  --revision 69f8b672dd1512d2c3025183798d2276ef400c52 --local-dir tokenizer
python3 -m pip install tokenizers==0.22.2 Jinja2==3.1.6 numpy==2.5.5 gguf==0.19.0
model=cascade-3-Q4_0-experts-Q8_0.gguf
bin/test_cascade3_file $model                                                        # the file's shapes, each refusal
python3 tools/cascade3/engine_test.py bin/osmos-serve-cascade3 $model tokenizer       # bits, sessions, cancel, sampling
python3 tools/cascade3/http_test.py bin/osmos-api $model 4000 32000                   # through osmos-api, timed
```

`engine_test.py` compares the first step's logits with `reference.py`, a NumPy forward written from NVIDIA's
[modeling_nemotron_h.py](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/blob/69f8b672dd1512d2c3025183798d2276ef400c52/modeling_nemotron_h.py).
