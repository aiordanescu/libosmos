# oracle

maya's DeepSeek-V4.1 references and dump tools, copied from [Project Maya](https://github.com/mw00/project-maya)
`tools/ds4/` (MIT, `LICENSE.maya`) at the bar's commit (v1.1.36 + #643 + #587). the numerics osmos is held to
(DESIGN.md, "the oracle"); a tool, never the runtime.

- `ref.py`, `ref_gguf.py`: the forward in torch (F32), over the GGUF's own blocks.
- `engram_hash.py`, `exl3_torch.py`, `st.py`: what `ref.py` imports.
- `compare.py`, `dumpcmp.py`: dumps and logits side by side (maya-ds4's record formats, which osmos writes too).

changed here (each marked `# osmos:` in the file):

- `ref_gguf.py`: Engram rows of any type gguf-py decodes (this model's are IQ4_NL), not Q6_K / MXFP8 only.
- `ref_gguf.py`: the embedding rows by their type (this model's are Q5_K), not Q8_0 only.
- `ref_gguf.py`: the Engram gate folded from `q_weight` and `k_weight` where the GGUF keeps them apart (as `ref.py`).

osmos's own references, beside maya's:

- `q4x_dflash_capture.hip`, `q4x_dflash.py`: DFlash2's drafts on Qwen3.8-Flash-Next (`test_q4x_dflash_gpu`'s
  `~/osmos-oracle/dflash2-chat`) - the target's taps along a greedy path, then the drafter in torch on them. the taps
  move with the target's numerics (0.26.1's attention): rerun both then (each file's header: how), not the test's
  bounds.

- `qwen_vision_dump.cpp`, `vision_cases.py`, `vision_rows.py`: the image path's reference (`test_q4x_vision_gpu`,
  `tools/serve/vision_test.py`) - llama.cpp's own forward of prompts with images (mtmd and the model's mmproj, master
  `a4e5552`): each image's rows (what the engine is fed), every token's M-RoPE position, the text rows' logits and a
  greedy answer's; the prompts and their images drawn by `vision_cases.py` (the same bytes on any box); the rows as
  osmos-serve's image source reads them (`--vision-rows`) by `vision_rows.py`. each file's header: how.

run in `.oracle-venv` (`python3 -m venv .oracle-venv && .oracle-venv/bin/pip install pyyaml && .oracle-venv/bin/pip install torch numpy --index-url
https://download.pytorch.org/whl/cpu`), with `PYTHONPATH=<maya>/third_party/llama.cpp/gguf-py`.
