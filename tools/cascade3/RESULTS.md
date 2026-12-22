# Cascade 3 on gfx1151: checks and speed

2026-12-22, Ryzen AI Max+ 395 (128 GB), ROCm 7.2, on libosmos v0.35.3, the file and commands of [README.md](README.md).
No other model was loaded. v0.35.3 itself cannot run this model, so "first version" is this port's first draft
(on v0.35.1, 128-token chunks), measured the day before on the same machine and file.

## Speed

| | first version | now |
|---|---:|---:|
| 279-token tool prompt, time to first token | 4.06 s | 0.54-0.55 s |
| decode after it, 56 steps | 31.1-31.2 tok/s | 52.1-53.7 tok/s |
| decode after a 24-token prompt, 199 steps | | 53.4-53.9 tok/s |
| decode after a 32,021-token prompt, 199 steps | | 47.3 tok/s |

Whole requests through `osmos-api`, a label given at the start and asked for at the end, greedy:

| prompt tokens | first version | now | the same prompt again |
|---:|---:|---:|---:|
| 4,083 | | 7.99 s (511 tok/s) | 0.07 s |
| 8,283 | 117.8 s | | |
| 32,083 | | 69.9 s (459 tok/s) | 0.10 s |
| 131,084 (first version: 131,161) | 2,677.7 s (49 tok/s) | 422.6 s (310 tok/s) | 0.21 s |

Every answer was the right label. The long prompts are one cold read each.

## Correctness

| check | result |
|---|---|
| chat template against NVIDIA's rendering | 32 chats byte for byte, 8 refused (`tests/test_chat_cascade.c`) |
| token ids against NVIDIA's tokenizer | the same (`engine_test.py`, tokens) |
| first step's logits against the NumPy forward, 28 tokens | the same argmax, 131,072 logits within 4.4e-5 |
| prompts of 28, 279 and 982 tokens read 512, 7 and 1 at a time | the same logits bit for bit, the same tokens |
| the 279-token prompt's reply against the first version's | the same 57 tokens |
| a kept prompt extended, replayed, evicted, reset, left | the tokens of a fresh read |
| a read of 8,080 tokens cancelled, asked again | went on from 2,048, the fresh read's answer |
| sampling, refusals | a seed repeats; each bad request refused and the next one answered |
| the file's 401 tensor shapes and the block schedule, changed one at a time | each refused at load |
| `http_test.py`: chat, tool call, its result, typed arguments | as asked |

## Not measured

Another engine's logits, answer quality on any benchmark, prompts past 131,084 tokens, power, and any GPU but gfx1151.
The NumPy comparison is one short prompt. The long prompts are repeated filler around one fact.
