# Changelog

## [Unreleased]: Qwen4-35B-A3B's DFlash2 drafter (opt-in)

### A causal DFlash2 drafter and the hc-mixed taps

- `Q4xDflashGeometry` gains `causal` and `feature`; GGUF keys `dflash2.attention.causal` (absent: false) and `dflash2.target_feature` (`mean` / `hc_mixed`, absent: `mean`). Every existing drafter keeps its bits (absent keys).
- The attention core's DFlash kernel (`attn_df`) masks the block causally when the drafter says so: place *i* sees the block's places 0 .. *i*; the oracle (`oracle/q4x_dflash.py`) the same. `test_q4x_dflash_qwen4_gpu` checks Qwen4's drafter against it.
- `tools/convert/dflash2_gguf.py` converts a causal drafter (RadixArk/Qwen4-35B-A3B-Dflash2): `--target-block-count` when the config has null, `--target-feature`.
- The `hc_mixed` tap (`q4x_tap_mixed`): layer `taps[i] + 1`'s `hc_attn` mix, captured per sub-batch; `test_q4x_taps_mixed_gpu`.

### A DFlash2 drafter beside a looped core

- A tap reads its layer's last visit (`RecurVisit.later`), in both feature kinds; the q4x refusal of a DFlash2 drafter beside `--recur` is lifted (DeepSeek's `recur_taps_ok` still refuses a core tap). `test_recur_q4x_taps_gpu`, `test_recur_q4x_draft` (drafted == plain at stock, T 2, T 3).

### The published Qwen4 DFlash2 GGUFs read directly & `--dflash2`

- Added a reader for llama.cpp's DFlash2 layout (`src/q4x/dflash_llama.c`, `osmos/q4x/dflash_llama.h`): architecture `dflash` with a candidate selector (`selector_hidden` / `selector_predecessor` / `selector_successor`, `enc.output_norm`, `blk.N.{attn,ffn}_conv_base`) mapped onto the house `Q4xDflash` roles. `target_layers` keep llama.cpp's `+1` (taps the checkpoint's ids, `19 .. 35` for Qwen4), `dflash.attention.causal` and gufo-org's `dflash.target_feature` (`stream_mean` or `hc_mixed`, absent `stream_mean`) are read. MiniCPM5's DSpark file (architecture `dflash`, no selector) reads as before.
- `e_create` (q4x) routes a `dflash` drafter file with a selector to it; a DSpark file on a Qwen4 model is refused naming the file. The selector reads `Q8_0` codebook rows only: unsloth's `Q8_0` file loads, the published `Q4_K_M` files (`Q4_K` codebooks) are refused naming `selector_predecessor.weight`.
- Added `--dflash2` (`osmos_install.py`): `qwen4-35b-a3b-q4`, `-fp8` and `-gsq-iq3xxs` can lay out `unsloth/Qwen4-35B-A3B-GGUF` @`3260a77d` `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf` (431 MB, SHA-256 pinned) as `osmos.json`'s drafter. The inline MTP head stays the default. `--dflash2 --recur` lays it out beside the looped adapter (drafter kind `dflash2` in `RECUR_DRAFTERS`).
- The packs state the drafter's tap feature, `"dflash2_feature": "hc_mixed"`: the pinned file records none, and its checkpoint was trained on the hc-mixed input. `--dflash2` writes it as `osmos.json`'s `drafter_feature`, which osmos-api passes as osmos-serve's `--drafter-feature` (`OsmosOptions.drafter_feature`). The llama.cpp-layout reader applies it only where the file has no `target_feature`, and refuses a file that states another. By counts on stock (3,342 tokens, one lane), hc_mixed needs 911 rounds, the streams' mean 1,267, and the inline MTP head 933.
- Not measured yet: end-to-end speed against the inline MTP head.

## [0.28.1]: Qwen4 FP8 `--liberated` overlay, GSQ-RCO packs (DeepSeek Coder & Qwen4 `IQ3_S`), and 0-ULP MoE kernel optimizations

Includes [@BillyOutlast](https://github.com/BillyOutlast)'s PR [#99](https://github.com/mrsirg97-rgb/libosmos/pull/99) (`gsq-rco-coder` & `gsq-rco-coder-uncensored`, wired onto the shared DeepSeek MXFP8 Engram and `rig.effort = "low"`) and [@aiordanescu](https://github.com/aiordanescu)'s PR [#119](https://github.com/mrsirg97-rgb/libosmos/pull/119) (`IQ3_S` quant support & `qwen4-35b-a3b-gsq-iq3xxs`), alongside the Qwen4-35B-A3B-FP8 `kl2` liberation overlay (`--liberated`) and 0-ULP bit-exact GPU MoE optimizations across `Q4_K`/`IQ3_S`/`IQ3_XXS`/`IQ2_*`/`IQ1_*`.

### Qwen4-35B-A3B-FP8 `kl2` liberation overlay & `--liberated` flag

- Added `mrsirg97-rgb/Qwen4-35B-A3B-FP8-liberated-kl2` (`Qwen4-35B-A3B-FP8-liberated-kl2-overlay.gguf`, 1.61 GiB BF16 dense-tensor overlay) as an opt-in `--liberated` / `--abliterated` overlay on `qwen4-35b-a3b-fp8` — leaves the 39.8 GB stock shard untouched and composes cleanly with `--vision` (`osmos-api` live smoke: `0.35 s` cold / `0.09 s` repeat cached) at stock FP8 decode speed.

### DeepSeek-V4.1-Flash-1017 GSQ-RCO Coder packs (PR [#99](https://github.com/mrsirg97-rgb/libosmos/pull/99))

- Added `gsq-rco-coder` (ISTA-DASLab) and `gsq-rco-coder-uncensored` (Abiray Uncensored): 72.1 GB 192-expert all-resident backbones at 1M context with `dspark-iq2xs` drafting and optional `--npu`.
- Re-wired both packs onto the shared 203 GB MXFP8 Engram (`engram`, `[6, 6]` stamp) used by every other DeepSeek pack (zero duplicate Engram download) and set `rig.effort = "low"` (budget 50) to match the model card.
- Strix Halo (`v0.28.1`, `0` hash diffs vs `v0.28.0`): `decode_bench` plain **19.6 / 35.1 / 52.5 / 70.3**, drafted **31.1 / 48.2 / 61.5 / 73.1 tok/s**; depth sweep (`4K–128K`) plain decode **21.2 → 20.4 tok/s**; `session_bench --fast` **49.8** sampled / **53.6** greedy tok/s (`8/8` bit-exact); `agent_bench` `4×8` **299.4 s** wall (**−34%** vs `osmos-evo-1017`); `throughput_bench` drafted **45.1 / 48.6 / 45.7 / 49.0 tok/s** (**338.4 s** `S=8` wall).

### `IQ3_S` (`ggml` 21) & `qwen4-35b-a3b-gsq-iq3xxs` (PR [#119](https://github.com/mrsirg97-rgb/libosmos/pull/119))

- Added full `IQ3_S` (`ggml` 21) support across every path `IQ3_XXS` has: 512-entry grid (`tools/gen_grids.py`), decode, f16 decode and runs, `mv`, `mm`, GPU int8, and AVX-512 CPU int8 lanes.
- Added `qwen4-35b-a3b-gsq-iq3xxs` (`ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF`, rev `5ad37d06`, 15.5 GB `IQ3_S`/`IQ2_*`/`IQ1_M` mix with `Q4_K` `2026-12-07` inline MTP + 41.0 GB SSD-streamed BF16 Engram, re-pinned `qwen4-35b-engram-bf16`), wired with `--vision` (`qwen4-35b-mmproj-bf16`, verified live: `0.32 s` cold / `0.04 s` repeat cached) and measured `gpu_gib: 22` (`31.6 GiB` full resident @ 1M ctx, `76.9 GiB` free).
- Strix Halo (`v0.28.1`, `0` hash diffs vs PR #119 baseline):
  - `decode_bench` (`S=1/2/4/8`, `32K`): plain **54.4 / 96.8 / 163.5 / 240.2**, drafted **140.3 / 174.0 / 269.2 / 356.9 tok/s** (`93.1–100.0%` acc).
  - Depth sweep (`4K → 256K` @ 1M): prefill **1,921 → 1,642 tok/s**, plain decode **54.9 → 42.6 tok/s**.
  - `session_bench --fast` (`8/8` bit-exact): **132.9** drafted / **55.0** plain tok/s sampled (`14.0 s` wall, `25.8 GiB`), **148.8** tok/s (`11.4 s`) greedy.
  - `agent_bench` (`4×8`, `32/32` bit-exact): **100.2 s** drafted / **126.0 s** plain (fastest 35B+ MoE pack).
  - `throughput_bench` (`S=1/2/4/8`, `32/32` bit-exact): drafted **152.6 / 169.3 / 187.2 / 207.7 tok/s** (**91.6 s** `S=8` wall), plain **55.4 / 86.2 / 124.7 / 145.6**.

### 0-ULP bit-exact GPU MoE kernel optimizations & test hygiene

- **Fused `L=16` `q8_experts` (`kernels/q8.h`, `q8.hip`, `q8_experts.hip`):** extended single-launch fused `gate+up+SwiGLU+LDS-round` and single-launch multi-count `down` (`kFused16`) from `Q8_0` alone to `Q4_K`, `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XXS`, `IQ2_XS`, and `IQ1_M` (collapsing up to 11 per-layer MoE decode launches and the `e->h` DRAM round-trip + `q8_round` kernel down to 2 launches on Qwen4 and Qwen3.8), plus hoisted shared `qsum`.
- **Branchless `signed4` & vectorized f16 decode (`kernels/q8.h`, `quant.h`, `mm.h`):** carry-free `__umul24` + `osmos_perm` sign expansion and coalesced 32-bit loads across `IQ3_*`/`IQ2_*`/`IQ1_*`; `grid_h_abs` fused FMA path; wide `decode_hn` + `kRuns` for `IQ3_S`, `IQ2_S`, `IQ2_XXS`, and `IQ2_XS`.
- **Measured speedups on existing packs (`0` hash diffs vs `v0.28.0` across every stream, mode, and turn):**
  - `qwen4-35b-a3b-gsq-iq3xxs` (vs PR #119 baseline): `decode_bench` plain `S=4/8` **+6.6–6.9%**, drafted **+3.8–7.4%**.
  - `qwen4-35b-a3b-q4`: `decode_bench` plain **47.4 / 81.4 / 131.2 / 197.2** (`+1.9–3.2%`), drafted `S=4` `208.8 →` **218.7 tok/s (+4.7%)**; `session_bench` **124.0** sampled / **129.3** greedy (`+2.1–2.6%`); `throughput_bench` drafted **153.4 / 167.2 / 176.5 / 185.4** (`S=2/8` **+4.0–4.6%**), plain up across every stream count.
  - `qwen38-ud-iq3_xxs`: `decode_bench` (`qwen-prompts`) drafted **40.4 / 74.0 / 90.6 / 123.9** (`S=1` **+6.6%**, `S=8` **+2.7%**), `512K S=4` (`osmos-prompts`) **78.9** plain / **103.3** drafted (**+22.8%**); `session_bench` `69.6 →` **72.3 tok/s (+3.9%)**; `agent_bench` `186.4 →` **184.3 s**; `throughput_bench` drafted **68.9 / 76.1 / 76.6 / 82.5** (`164.0 s` `S=8` wall, **−8.3%**), plain **30.9 / 40.7 / 47.3 / 64.6** (**+13.9–19.4%** at `S=2/4/8`).
  - `gsq-rco-coder` & `osmos-evo-1017`: `S=8` plain **+2.2–2.8%** vs `v0.28.0`; `osmos-evo-1017` `session_bench` verified **8/8 exact** against `v0.18.0`'s `session-180` baseline.
- **Test hygiene (`tests/api/test_api.py`, `tests/gpu/`):** guarded the 8 shard-dependent `Served` subclasses for clean shard-less CI execution; expanded `test_decode_run_gpu` and `test_q8_experts_gpu` for `IQ3_S`/`IQ2_*` and fused `L=16` bit-exactness.

## [0.28.0]: native GPU vision — generic vision contract, Qwen3-VL GPU encoder, and ViT/serving optimizations

Built on [@aiordanescu](https://github.com/aiordanescu)'s PR [#115](https://github.com/mrsirg97-rgb/libosmos/pull/115) (generic vision contract + `q4x` IMRoPE/QSA/image-row injection + `osmos-serve`/`osmos-api` `image_url`) and PR [#114](https://github.com/mrsirg97-rgb/libosmos/pull/114) (native HIP Qwen3-VL GPU vision encoder, `osmos-serve --vision`, installer `--vision` + pinned BF16 projectors) for [#112](https://github.com/mrsirg97-rgb/libosmos/issues/112), plus correctness/memory-safety hardening and 0-ULP bit-exact GPU/CPU/serving optimizations on top. The image-input design follows kva19's from Talus ([nsbradley88/talus-public#7](https://github.com/nsbradley88/talus-public/pull/7)); llama.cpp's `mtmd` and Hugging Face `transformers` are test oracles, not runtime dependencies. Text-only steps are untouched: a step without image spans runs the family's existing path with **0 hash diffs** vs `v0.27.1`.

### Generic vision contract & `q4x` multimodal forward (PR [#115](https://github.com/mrsirg97-rgb/libosmos/pull/115))

- **The contract (`include/osmos/run/engine.h`, "vision"):** `OsmosImage` (an encoder's rows: F32 `[rows][n_embd]`, the merged grid `(t, h, w)` in raster order), `OsmosSpan` (a step's tokens that take an image's rows, `from` for an image cut between steps), `osmos_read_spans` / `osmos_batch_spans`, `OsmosOptions.vision`, `OsmosFacts.vision` / `embd`. `OSMOS_TAKES_VISION`: every other family refuses `vision` by name.
- **Positions (`include/osmos/model/mrope.h`):** Qwen-VL's `get_rope_index` as a pure function of the cells before (text after an image at its origin + `max(t, h, w)`), a 32-cell ring per sequence carried through `oseq_save` / `oseq_load` (q4x state version 5), marks, rollbacks and the drafter's seed. Held to transformers' own positions (`tests/fixtures/mrope_hf.txt`, `tools/gen_mrope_fixtures.py`) and to llama.cpp's mtmd.
- **`q4x`:** interleaved M-RoPE (sections 11/11/10) on the attention's q and k, the QSA indexer's q and its pooled keys (at a block's first member); image rows over the embedding, the n-gram layer reading `ple.image_token_id`; the MTP head seeded with the step's image rows and positions. A vision build's tables and image rows (32 MiB on Qwen4, 40 on Flash-Next at 4,096 tokens a step) are the ledger's.
- **osmos-serve:** `IMG [rid=] <hash> <path>` (answered with the image's grid) and `GEN ... img=<at>:<hash>`; `--vision-rows <dir>` the image source (an encoder's rows kept by hash - the seam the native encoder takes); held tokens, points and slots key an image row by its image's content hash (`gen_key`), so a repeated image is a prefix hit and another image of the same size is not.
- **osmos-api:** osmos.json `"vision": {"rows": ..., "max_images", "max_bytes", "max_pixels"}`; `image_url` parts in user messages as `data:` URLs (PNG / JPEG, strict base64, header-checked size, FNV-1a named), the dialects' placeholders repeated to each image's rows. Refused by name, the engine never asked: no vision configured, an image outside a user message, an http(s) URL (not fetched), bad base64, a format not taken, past a cap, an image the engine refuses.
- **Dialects (`chat_qwen.c`, `chat_qwen4.c`):** an image part renders its template's `<|vision_start|><|image_pad|><|vision_end|>` (fixtures regenerated with image cases, byte for byte with jinja2 / `encoding_qwen4.py`); video and audio still refused.

### Native GPU Qwen3-VL vision encoder (`src/vision/`, PR [#114](https://github.com/mrsirg97-rgb/libosmos/pull/114))

- **API (`include/osmos/vision/vision.h`):** `osmos_vision_create(opts, ledger)` (the projector, its weights and the scratch for `max_pixels` in GPU memory), `osmos_vision_encode(bytes)` -> F32 rows `[n_tokens][n_embd]` and the merged grid `(t, h, w)`, `osmos_vision_encode_patches` with per-stage taps (the parity seam). `bin/osmos-vision` (`make vision`): standalone encoder bench & determinism tool.
- **Preprocessing (`osmos/vision/image.h`, `qwen3vl.h`):** PNG and JPEG via pinned `stb_image` v2.34 (`third_party/stb`), every other format refused by name, oversized headers refused before decoding; `smart_resize` and torchvision bicubic antialias resize **byte for byte** torchvision's; position taps and rotary frequencies bit for bit transformers'.
- **The ViT (`osmos/gpu/vit_ops.h`, `kernels/vit.hip`):** patch embedding, LayerNorm, 2-D rotary, bidirectional WMMA attention (online softmax, F32), tanh/erf GELU, residual, and merger. `q`/`k` and `ffn_down` inputs carried in two f16 parts (exact to ~2^-22) so attention-sink tokens hold cosine >= 0.998–0.999 vs F32 transformers.
- **Memory:** ~0.9 GB BF16 weights; 1.17 GB in the ledger at 1,024-token cap, 1.98 GB at 4,096; zero GPU allocations per encode; exact HIP byte match verified on both Qwen4 and Qwen3.8 (`test_vision_gpu`, `test_engine_ledger_gpu qwen38-ud-iq3_xxs-vision`).
- **Installer & request path:** both projectors pinned in `packs.json` (`qwen4-35b-mmproj-bf16`, `qwen38-mmproj-bf16`) on all four Qwen packs; `osmos_install.py <pack> --vision` installs the projector and writes `vision.mmproj` in `osmos.json`. `osmos-serve --vision <mmproj> [--vision-tokens N]` verifies every image file's bytes against its FNV-1a hash; `GET /v1/models` reports `architecture.input_modalities` and `osmos.vision`.

### Correctness, `SCOPE.md` safety, and 0-ULP ViT / CPU / serving optimizations

- **Correctness & `SCOPE.md` resource safety (`src/vision/`, `tools/api/`, `tools/serve/`):**
  - Reserved `+4` bytes in `OsmosVision.pin_bytes` for the D2H overflow flag; added `gh > max_pos || gw > max_pos` guard in `osmos_vision_encode_patches()`; reused one `O_CLOEXEC` fd per GGUF shard in `weights()` (~330 fewer `open`/`close` calls, projector load ~101–122 ms); widened `side * side` to 64-bit (`side <= 1024`), checked `isfinite(eps)`, and guarded `len > INT_MAX` before `stbi_load_from_memory()`.
  - Added `api_vision_cleanup()` removing `/tmp/osmos-api-images-XXXXXX` on all `osmos-api` exit/error paths; validated PNG IHDR length (`13`); switched image temp files to `mkostemp(..., O_CLOEXEC)` with `EINTR` retry; deduplicated identical images within a single chat request in `with_images()`; guarded expanded token count against `UINT32_MAX` overflow; stopped misclassifying dead-engine/OOM `engine_image()` failures as `400 invalid_image`.
  - Scaled `osmos-serve` `img.cap_max` to `(parallel + 16) * GEN_IMAGES_MAX` to match `osmos-api`'s connection limit and added `images_drop_all()` on bare `STOP` and `QUIT`.
- **0-ULP bit-exact GPU ViT kernels (`kernels/vit.hip`, `include/osmos/gpu/vit_ops.h`, `src/vision/hip_vision.c`):**
  - **8-wave 2-WG/CU bidirectional attention (`attn_kernel<DT>`):** overlaps `ks[2]` with wave-private `ps[8][4]` beside `vs` (`30,720 B` LDS < 32 KB → 16 waves/CU vs 4 waves/CU), 2-tile `Q·Kᵀ` split (`0` scratch spills), interleaved WMMA chains, wave-private barriers — **1.46× faster** at 1K (`206 → 141 ms`) and **1.33× faster** at 4K (`3,050 → 2,291 ms`, ~32.4 TFLOP/s = ~98% of `gfx1151` sustained WMMA ceiling).
  - **Fused BF16 projections with coalesced LDS epilogues:** `vit_out_residual` (`attn_out + bias + residual`, **1.40–1.76× faster**), `vit_up_bias_act` (`ffn_up + bias + GELU + dual-part tiled f16`, zero F32 intermediate write, **1.51–1.58× faster**), and `vit_down_residual` (dual-input `x16 + x16_lo` reading BF16 weights once + bias + residual, **1.32–1.46× faster**), each verified bit-for-bit against `mm_tokens_x16` + `vit_residual`/`vit_bias_act` (`test_vit_ops_gpu`).
  - **Bandwidth kernels:** register-cached `layernorm_kernel`, 8-elem `uint4` `bias_act_vec_kernel`, 2D `float4` `residual_vec_kernel`/`bias_vec_kernel`, and tile-staged `uint4` `qkv_rope_tile_kernel` (~195–199 GB/s, zero transpose bank conflicts).
- **Parallel CPU preprocessing (`src/vision/resize.c`, `qwen3vl.c`, `hip_vision.c`):** RGB-unrolled horizontal + L1-tiled (`VERT_TILE=128`) vertical bicubic resize parallelized via `cpu_par_rows` (up to **10× faster** on 4K resize, byte-for-byte torchvision exact), 256-entry normalize LUT + parallel patch extraction directly into pinned host memory (**~6× faster**, zero per-image `malloc`+`memcpy`).
- **Bounded LRU encoded-row cache (`tools/serve/vision.c`):** 128 MiB / 32-entry LRU cache inside `Encoder` (`SCOPE.md` single-owner, freed in `encoder_destroy()`) keyed by dual-seed FNV-1a + length + `embd` while still verifying file bytes against the declared FNV-1a hash on every `IMG`.
- **Measured on Strix Halo (`gfx1151`, Qwen4 `mmproj-BF16.gguf`, 0-ULP identical `fnv` hashes vs pre-optimization):**
  - `1024×768` (768 tok): prep `3.64 → 2.80 ms`, GPU **`320.0 → 241.7 ms` (1.32×)**
  - `1920×1080` @ 1K cap (1,008 tok): prep `23.5 → 8.28 ms` (**2.84×**), GPU **`494.6 → 354.0 ms` (1.40×)**
  - `3840×2160` @ 1K cap (1,008 tok): prep `58.4 → 21.79 ms` (**2.68×**), GPU **`514.4 → 353.9 ms` (1.45×)**, end-to-end **1.52×**
  - `3840×2160` @ 4K cap (4,080 tok): prep `82.6 → 24.97 ms` (**3.31×**), GPU **`4,183.6 → 3,036.1 ms` (1.38×, −1.15 s)**
  - `2048×2048` @ 4K cap (4,096 tok): prep `15.8 → 9.34 ms` (**1.69×**), GPU **`4,100.5 → 3,078.3 ms` (1.33×, −1.02 s)**
  - Live `osmos-serve` repeat multi-turn `1920×1080` `IMG`: **`365.7 → 2.02 ms` (181× faster)** on Qwen4 and **`373.8 → 1.26 ms` (297× faster)** on Qwen3.8, bit-identical answer tokens + KV prefix reuse.
- **Verification & text non-regression:** `make tests`, `make asan` (ASan+LSan+UBSan, plus 13/13 ASan `osmos-api` vision tests), `make tsan` (TSan), `test_install.py` (97/97), `tests/api/test_api.py` (215/215, 0 skips), `test_vit_ops_gpu`, `test_vision_gpu` (Qwen4 & Qwen3.8), `test_q4x_imrope_gpu`, `test_q4x_qsa_gpu`, `test_engine_errors_gpu`, `test_engine_state_gpu`, `test_engine_ledger_gpu qwen38-ud-iq3_xxs-vision` (exact byte-for-byte), live `osmos-serve`/`osmos-api` vision + Qwen4 `--vision --recur` (`alesha-v3` T=3), and Qwen4 Q4 `decode_bench` (stock & `--vision` loaded, **0 hash diffs** vs `v0.27.1`). DESIGN.md, "image input", "the vision encoder", and "0.28.0: vision encoder & serving optimizations".

## [0.27.1]: Qwen4 2026-12-07 MTP head (`Q4X_MTP_BLOCK=8`), osmos-api `served_name`/`ignore_fields`, and `api`/`serve` audit & hot-path streamlining

Includes [@aiordanescu](https://github.com/aiordanescu)'s PR [#116](https://github.com/mrsirg97-rgb/libosmos/pull/116) (Qwen4 Q4 `2026-12-07` MTP pin) and PR [#117](https://github.com/mrsirg97-rgb/libosmos/pull/117) (`osmos-api` `served_name` and `ignore_fields`).

- **Qwen4-35B-A3B `2026-12-07` MTP head & `Q4X_MTP_BLOCK` `5 → 8`:**
  - `qwen4-35b-a3b-q4` pinned to `unsloth/Qwen4-35B-A3B-GGUF` `252c8a4e` (`blk.40.*` MTP update; same byte count, base weights & Engram unchanged; [#116](https://github.com/mrsirg97-rgb/libosmos/pull/116)).
  - `qwen4-35b-a3b-fp8` pinned to `mrsirg97-rgb/Qwen4-35B-A3B-FP8-GGUF` `15ab7f32` (`Qwen/Qwen4-35B-A3B-FP8` `96ea0a85`, `qwen4_fp8_gguf.py` `DEFAULT_REV` bumped; `blk.40.*` patched verbatim, backbone & Engram byte-identical).
  - Raised `Q4X_MTP_BLOCK` from `5` to `8` (`include/osmos/q4x/forward.h`; `Q4X_MAX_BACK` and `OSMOS_MAX_BLOCK` were already `8`, so zero extra VRAM). Dynamic cost-depth stopping still exits early on uncertain prose while letting confident chains run up to 8 drafts (`0` hash diffs vs `v0.26.1` across every stream, mode, and turn; Qwen3.8 non-regression `0` hash diffs vs `v0.27.0`):
    - **`decode_bench` (`S=1/2/4/8`, `2K/128`, `32K` ctx):** `qwen4-q4` drafted **`97.5 / 143.8 / 208.8 / 296.8 tok/s`** (was `71.2 / 114.9 / 175.2 / 243.4`, **+19–37%**, `87.9–95.4%` acc); lossless `qwen4-fp8` drafted **`62.0 / 96.6 / 151.3 / 199.4 tok/s`** (was `44.0 / 74.5 / 118.6 / 168.7`, **+18–41%**, `85.2–97.6%` acc).
    - **`session_bench --fast --plain --sampled` (real 6K–12.5K coding session via `osmos-api`, `8/8` exact vs `v0.26.1`):** `qwen4-q4` **`120.8 tok/s`** median decode (`12.6 s` wall vs `14.8 s` / `71.8` in `v0.26.1`, **+68.2%**; **`126.6 tok/s`** / `12.2 s` greedy); lossless `qwen4-fp8` **`77.6 tok/s`** (`16.6 s` wall vs `20.0 s` / `48.3`, **+60.7%**; **`82.8 tok/s`** / `15.3 s` greedy).
    - **`agent_bench` (`4×8`, `98,757` prompt tok, `32/32` exact vs `v0.26.1`):** `qwen4-q4` **`101.4 s`** wall (was `117.2 s`, **−13.5%**, `turn done p50` `8.84 s` vs `10.29 s`); lossless `qwen4-fp8` **`114.4 s`** wall (was `138.5 s`, **−17.4%** — faster than `v0.26.1` Q4).
    - **`throughput_bench` (`S=1/2/4/8`, SSD slots, `32/32` exact vs `v0.26.1`):** `qwen4-q4` drafted **`151.2 / 159.8 / 177.1 / 178.3 tok/s`** (`95.6 s` `S=8` wall vs `112.9 s`, **−15.3%**, `91–96%` acc); lossless `qwen4-fp8` drafted **`103.3 / 111.5 / 136.8 / 155.1 tok/s`** (`106.7 s` `S=8` wall vs `134.5 s`, **−20.7%** — beating `v0.26.1` Q4 at every stream count).
- **`osmos-api` `served_name` and `ignore_fields` (`osmos.json`, [#117](https://github.com/mrsirg97-rgb/libosmos/pull/117)):**
  - **`served_name`**: the id `GET /v1/models` lists and every reply's `model` names, in place of `osmos-<pack>` — for replacing another server behind clients that keep model ids (e.g. Open WebUI); printable ASCII, no space, quote, or backslash, under 128 bytes. Requests can still name any model.
  - **`ignore_fields`**: unknown request fields named by the operator dropped unread instead of refused (`["max_thinking_tokens"]` for LiteLLM's `extra_body`, or `["*"]` for all unknown fields), logged once per name on stderr. Explicitly naming a known field in `ignore_fields` is refused at startup; fields `osmos-api` knows keep their meaning and refusals (`stop`, `n`, penalties, `logprobs`, forced `tool_choice`).
- **`tools/api/` & `tools/serve/` correctness audit (25 fixes):**
  - **High:** monotonic keep-alive timing in `reply_more()` (fixes 100%-CPU spin & SSE flood when `--keepalive-ms < 500`); Hy4 tool `{"output": ...}` special-token defusing; clamp omitted `max_tokens` when `kv_tokens < max_context` (prevents spurious 503 `"KV cache pool full"`); full `fnv_file` identity hashing across all model shards, auxiliary files/dirs, and recur sidecars for `.osmos-fit-*` hints (+ `snprintf` truncation guard); framed `ERR <rid>` recovery on oversize/NUL/early-parse `GEN` lines and context-scaled `SERVE_LINE_MAX` (prevents permanent hangs in `--parallel` mode).
  - **Medium & Low:** EOS stripping on `shape` vs `text` in `reply_message`/`answer_flush` and multi-block Inkling `answer_flush` parity with `ichat_loose`; NUL-in-JSON key/role guards and length-checked `json_eq()` + `blank()` fix; preserve `"reasoning"` when `"reasoning_content"` is `null` or `""`; validate `chat_template_kwargs.enable_thinking` type across all 7 dialects and `reasoning_effort` when thinking is off; duplicate empty `Host:` header rejection; bound loopback host support in `host_ours()` (e.g. `--host 127.0.0.2`); `request_tools()` object/type/name validation; MiniCPM5 CDATA framing decided from `branch` for defused `<`-only tool args; Qwen3.8 `preserve_thinking: false` honored; exact `%.0f` formatting and `osmos-serve`-aligned bounds for `slots.*`; 512-byte multi-header CORS `Access-Control-Request-Headers`; positional orphan matching when a tool call omits `id`; strict `.osmos-fit-*` parsing (rejects negative / `FIT_BUDGET_NOW` / overflow); sub-byte `--budget`/`--kv-gb` rejection; `slots_pin()` preventing target disk slot self-eviction during `conv_set_aside()`; accurate `via=prompt-point`/`user-point` reporting on `osmos_reads_apart` engines; `pipe2(O_CLOEXEC)`+`dup2` fix when fd 0/1 is closed and clean `engine_quit()` fd/reap/`pthread_join` teardown.
- **`tools/api/`, `tools/serve/`, `src/text/` & `src/serve/` hot-path streamlining & `SCOPE.md` memory safety:**
  - **Early first-token & bonus-token emission (`tools/serve/round.c`):** Drafting lanes now emit their already-sampled token (`ln->t`) immediately before running the next `oseq_draft_all()` + `osmos_batch()` verify round, trimming **~64.5 ms** off Qwen4 Q4 TTFT (`1122.3 → 1057.8 ms`) and every speculative bonus token.
  - **Zero-copy IPC, vectored HTTP/SSE & coalesced flushes (`tools/serve/multi.c`, `conv.c`, `src/serve/gen.c`, `tools/api/http.c`, `engine.c`, `answer.c`, `reply.c`):** 64 KiB `setvbuf` coalesced `osmos-serve` stdout flushed at round boundaries; buffered 64 KiB `StdinBuf` reader with zero-copy line ownership transfer; inline ASCII ID parsing (`src/serve/gen.c`, `tools/api/engine.c`); `TCP_NODELAY` + vectored `sendmsg(..., MSG_NOSIGNAL)` + pre-formatted SSE chunk headers with zero per-chunk heap allocations; zero-delay pipe batch coalescing in `engine.c`; reusable `Conv.read_seqs` scratch & `ids_push_n()`.
  - **Fast request preparation (`src/text/tokenizer.c`, `src/text/json.c`, `tools/api/request*.c`, `chat.c`, `loop.c`):** 256-bucket CSR lead-byte index + single-lead `memchr` fast path for special-token scanning (`tokenizer_has_special`, `tokenizer_defuse`, `partition`); contiguous printable-ASCII run copy in `json.c`; direct owned `Json` tree builders (`request_messages.c`, `request_ds.c`, `request_ink2.c`) eliminating JSON serialize + re-parse round-trips; shallow borrowed wrapper in `next_mark()`, deferred `prompt_hash_ids()`, and lazy canonical dump in `loop.c`. Zero-model micro-benchmark: **13.7× faster** SSE streaming (`5.61 → 0.41 ms` for `256×8` tokens, ~0.2 µs/token) and **−27–30%** on 220 KB–850 KB coding-request preparation (`34.32 → 25.10 ms`).
  - **`SCOPE.md` single-owner lifetimes & deterministic teardown (`tools/api/main.c`, `engine.c`, `answer.c`, `chat.c`, `tools/serve/conv.c`, `multi.c`):** Added `engine_destroy()`, `drain_conns()`, and full teardown across `stopping`/`dead`/error exits; verified with **0 bytes leaked** under ASan+LSan+UBSan (`make asan` + all 200 `test_api.py` + SIGTERM exit test) and **0 data races** under TSan (`make tsan` + 8-worker concurrent `osmos-api` stress).
- **Tests:** `test_gen`, `test_slots`, `test_serve_conv`, `test_chat_mc5`, `tools/install/test_install.py` (96/96), `tests/api/test_api.py` (200/200, 0 skips), `kv_pool_test.py`, `parallel_test.py`, `test_engine_ledger_gpu`.

## [0.27.0]: the recur module — recurrent-depth ("looped") adapters on DeepSeek-V4.1, Qwen4-35B-A3B, and Qwen3.8-Flash-Next

Built by [@aiordanescu](https://github.com/aiordanescu) across PRs [#93](https://github.com/mrsirg97-rgb/libosmos/pull/93) (base `recur` module & DeepSeek-V4.1 R5-A), [#104](https://github.com/mrsirg97-rgb/libosmos/pull/104) (DeepSeek DSpark beside `--recur`), [#105](https://github.com/mrsirg97-rgb/libosmos/pull/105) (Qwen4-35B-A3B `alesha-v3`), [#106](https://github.com/mrsirg97-rgb/libosmos/pull/106) (Loop4-HC v3.0 & fast wide bridge kernels), and [#107](https://github.com/mrsirg97-rgb/libosmos/pull/107) (Qwen3.8-Flash-Next `alesha-v3`).

A core, opt-in module runs a recurrent-depth adapter on a stock model: the prelude once, the core T times (each pass
after the first entered through a bridge, its layers adapted by LoRA, its own state slots), then the coda. One
in-memory description of an adapter (`RecurSpec`) filled by a small loader for each on-disk format, one schedule and
state-slot builder, shared kernels with a C reference, and small per-family hooks. DeepSeek-V4.1-Flash-1017 with Jason
Titus's R5-A adapter ([Looped-DeepSeek-V4.1-Flash](https://huggingface.co/sliderforthewin/Looped-DeepSeek-V4.1-Flash);
its reference math [jasontitus/dsv41-loop-eval](https://github.com/jasontitus/dsv41-loop-eval), MIT) is the first
family on it - #93's `--loop`, reworked into the module with no bit of its output moved. Without an adapter, and at
`--recur-passes 1`, every launch is the stock forward's (DESIGN.md, "the recur module").

- **Options:** `osmos-serve --recur <path> --recur-passes T [--recur-cd omega] [--recur-cd-ref prev|first]
  [--recur-prompt-split]`; osmos.json's `"recur": {"path", "passes", "cd", "cd_ref", "prompt_split"}`, any other key
  refused. `OsmosOptions` `recur`, `recur_passes`, `recur_cd`, `recur_cd_first`, `recur_prompt_split`
  (`OSMOS_TAKES_RECUR`: the DeepSeek-V4.1 and q4x families; the others refuse it by name). osmos-api says what it runs: `GET /v1/models`' `osmos.recur` (`adapter`, `passes`) and `/metrics`'
  `osmos_recur_info` (`osmos_loop_*` stays the repetition detector's).
- **The module (`include/osmos/recur/`, `src/recur/`, `kernels/recur.hip`):** `spec.h` (`RecurSpec`, `RecurModel`,
  `RecurSite`), `schedule.h` (the visits and slots: n_layers + (T - 1) core, Inkling-2-Mini's formula), `recur.h` (the
  runtime and the hooks a family's forward calls: `recur_in`, `recur_out`, `recur_lora_on`, `recur_lora_at`,
  `recur_lora`, `recur_identity`), `osmos/gpu/recur_ops.h` (`recur_lora_add`, `recur_lora_add_cap`, `recur_entry_r5a`,
  `recur_cd`: #93's kernels renamed, with 0-ULP bit-exact decode split-parts and prefill LDS/register token tiling) and
  `ref.h` (each op on the CPU in its kernel's summation order). Three formats, each read by its own loader into the one
  spec: R5-A (DeepSeek), alesha-v3 and Loop4-HC v3.0 (the q4x family's two models), the entries below.
- **The R5-A loader (`src/recur/fmt_r5a.c`, `fmt_r5a_map.c`):** #93's `sushi-dsv41-loop-v1` reader writing the spec,
  stricter: every key of loop.json, `adapters.*` and each `adapter_config.json` is used, checked or listed as
  informational, any other refused by name. Every tensor one role (488 of 488 on the r5a checkpoints, 428 of 428 on
  v41-000060), shapes from the model's sites.
- **DeepSeek on it (`include/osmos/ds4/recur.h`, `src/ds4/ds4_recur.c`, `hip_ds4_recur.c`):** its eight sites by
  canonical name, its rule for a repeatable core; the step iterates the module's schedule (the window ring a visit's
  slot, the f_pre mix the anchor's aux), `recur_lora_at` after each adapted projection (preserving `0.26.0` whole-resident
  `keep` side-stream `s2` overlap and unadapted-visit `drop_shh`). #93's `osmos/ds4/loop.h`, `loop.c`, `loop_map.c`,
  `hip_ds4_loop.c`, `ds4_loop_ops.h` and `ds4_loop.hip` are gone into the module.
- **The installer:** `osmos_install.py osmos-evo-1017[-fast] --recur [v41-000060|r5a-000300|r5a-000250] [--recur-passes T]
  [--recur-cd w]` fetches the adapter (~126 MB; an r5a checkpoint ~141 MB; pinned by commit and SHA-256 in
  `packs.json`'s `recur`, its `format` `r5a`), lays it out under `<pack>/recur/` and writes osmos.json's `recur` (with
  the pack's DSpark drafter beside it: `manifest.RECUR_DRAFTERS`, the drafter kinds a looped build runs). Default `v41-000060`, T 2, LoopCD off: its coda LoRAs on layers 36-37 alone,
  where `r5a-000300`'s reasoning sometimes never closed on a casual agent turn (DESIGN.md, "v41-000060 and the reasoning
  that never closes"). `--recur --rig` is refused until the release rig builds runs the module (`recur.<id>.since`:
  0.27.0).
- **Tests:** `test_recur_schedule` (every core of every model to 24 layers, 40 and 64, T 2 .. 8: #93's visits and
  slots), `test_recur_r5a` (#93's 26 broken adapters refused by name, unknown keys, the format rules, the six real
  checkpoints), `test_recur_ref` and `test_recur_ops_gpu` (each op against the reference's `math_ops.py` and the C
  reference: lora_add's and LoopCD's bits, the entry to rel L2 6e-9, plus self-contained GPU vs C-ref and adversarial
  refusals), `test_recur_ds4_golden` (greedy ids and every step's logits, hashed, at the stock forward, T 1, 2 and 3
  with LoopCD, 1, 4 and 8 streams, a 5K prompt in two chunk sizes, a saved and loaded state, a mark, a held turn:
  written by #93's forward rebased onto 0.25.2, the same bits on the module), `test_recur_keep_gpu` (`keep` + `T=2`
  whole-resident `s2`/`drop_shh` vs streamed vs probed 0-ULP parity, identity normalization, fail-fast refusals),
  `tests/api` (`Recur`, `RecurMaxArgv`), `tools/install/test_install.py` (`Recur`).
- **DeepSeek's DSpark drafter beside the adapter:** a drafter's taps outside the looped core run at their layer's one
  visit (DSpark's, layers 37-39, past R5-A's core [24, 36)), so `--dspark` with `--recur` drafts; a tap on a core
  layer is refused by name (`recur_taps_ok`: the layer, the core). Drafted output is the plain output, bit for bit
  (`test_recur_ds4_draft`: core-tap refusal before dense/KV build; stock, T 2, T 3, T 3 + LoopCD, and whole-resident
  `keep` + T 2; 1, 4 and 8 streams; a saved state, a mark and a rollback with drafts in flight; against the golden file
  or plain decode). Its acceptance holds under the loop (1.64 accepted a round stock, 1.67 at T 2, 1.55 at T 3);
  `decode_bench` (2K/128, 32K ctx, `v41-000060`, 100% bit-exact) measures `osmos-evo-1017` T 2 at **20.3 / 31.9 / 40.1**
  drafted vs 13.0 / 21.3 / 34.4 tok/s plain (`S=1/2/4`), `osmos-evo-1017-fast` (`keep=271`) T 2 at **23.6 / 35.2 / 45.2**
  vs 15.3 / 24.8 / 37.2 tok/s (`S=1/2/4`), and `keep=271` T 3 at **18.6 / 29.0** vs 12.3 / 20.0 tok/s (`S=1/2`).
  DESIGN.md, "DSpark beside the loop".
- **Qwen4-35B-A3B on it: alesha-v3 (Jason Titus's adapter, then xupremix's):** the module's second family and format.
  `recur_spec_open` reads alesha-v3 checkpoints (a `.safetensors` and its sidecar `.json`, `"version": 3`) and Loop4-HC
  v3.0's (`"loop4-hc-..."`), every sidecar key allowlisted and every tensor one role, on qwen4exp models alone
  (`src/recur/fmt_v3.c`, `fmt_v3_map.c`, `fmt_l4hc.c`); `osmos/recur/fold.h` puts their values in the kernels'
  layouts (gates folded a pass, LoRA B gated by its pass, Gated DeltaNet value heads moved to the GGUF's tiled order,
  all-zero LoRAs skipped). The q4x forward iterates the module's visits: each core layer's pass >= 1 its own DeltaNet
  state, QSA ring and paged KV slabs (under the sequence's one page table), a state's and a mark's parts over every
  slot, the identity the module's. alesha-v3's gated entry and mixers (`kernels/recur_v3.hip`, F32, no BLAS, the C
  reference's bits) and its LoRAs on the 13 sites (`lin.*`, `attn.*`, `moe.router`, `shexp.*`) run in the forward;
  Loop4-HC's run as well (the next entry). `osmos_install.py qwen4-35b-a3b-q4 --recur
  [titus|xupremix]` fetches Titus's `ckpt_best_alesha_v3` (~105 MB, the default: T 3) or xupremix's `ckpt_final`
  (~219 MB: T 2), pinned in `packs.json`'s `recur.alesha-v3-qwen4`. Refused by name: a DFlash2 drafter or the NPU
  beside a looped core, `loop_cd_thinking` with an omega; the inline MTP head drafts as before (and an install with
  `--recur` keeps it: `manifest.RECUR_DRAFTERS`, the drafter kinds a looped build runs). Tests:
  `test_recur_v3`, `test_recur_l4hc`, `test_recur_ref_q4x` (62 cases of the references' own modules),
  `test_recur_bridges_gpu` (the same on the GPU, bit for bit), `test_recur_q4x_golden` (written by the build before
  the q4x forward took the module: stock and T 1 the same bits; gate 0 - every bridge gate zero - at T 2 and 3 the
  stock bits; looped configs' 1, 4 and 8 streams, chunked prompts, saved states, marks and rollbacks bit-same),
  `test_engine_ledger_gpu qwen4-iq4xs-recur`.
- **Loop4-HC v3.0 on Qwen4-35B-A3B** (0xBakeer's adapter,
  [Loop4-HC-v3.0-Qwen4-35B-A3B](https://huggingface.co/0xBakeer/Loop4-HC-v3.0-Qwen4-35B-A3B), Apache-2.0): its
  depth-attention bridges run (`src/recur/hip_recur_hist.c`: the entry over the anchor and the passes' exits, the
  mixers after layers 15, 19, 23, 27 over their own earlier outputs, each sub-batch's history), both of the
  reference's modes - Uniform and `--recur-prompt-split` (osmos.json `"prompt_split": true`: a prompt read with every
  pass's bridges off, its first token the stock model's, the answer bridged; the engine then reads apart; a mode's
  states and slots not the other's) - and its LoopCD-Hidden (per stream against pass 0's exit; the pass before the
  last refused on it by name). `osmos_install.py qwen4-35b-a3b-q4 --recur loop4hc|loop4hc-bf16 [--recur-prompt-split]`
  (pinned at the Hub commit 4799cbc; T 3, LoopCD off; alesha-v3's Titus stays the packs' default). `GET /v1/models`'
  `osmos.recur.prompt_split`, `/metrics`' `osmos_recur_info{mode}`. Tests: `test_recur_schedule` (56,239
  depth-attention schedules), `test_recur_hist_gpu` (the runtime against a host replay of the reference's loop, bit
  for bit), `test_recur_q4x_golden`'s Loop4-HC configs, `test_engine_ledger_gpu` (`qwen4-iq4xs-recur-l4hc`),
  `tests/api` (`RecurPromptSplit`), `test_install.py` (`RecurLoop4HC`). Quick speed (osmos-serve, one stream,
  UD-IQ4_XS): stock 54.1 decode / 1,732 prompt tok/s; T 3 Uniform 25.4 / 807, Prompt-Split 25.4 / 966 (DESIGN.md,
  "Loop4-HC v3.0 on Qwen4-35B-A3B"). Its bridges' kernels then made fast with every bit kept (the depth attention
  in three wide launches, the shared low-rank product staged through LDS - alesha-v3's bridges gain too; the C
  reference unchanged; `tools/bench/recur_hc_bench`): a T=3 decode step's ten bridges 4.54 -> 0.78 ms, a 2,048-row
  prefill's 420 -> 119 ms; end to end Uniform T=3 decodes 25.0 -> 29.8 tok/s without MTP, 40.6 -> 50.5 with it.
- **Qwen3.8-Flash-Next on it: alesha-pro's adapter and Jason Titus's merge of it:** the q4x forward's other model,
  the same code. `osmos_install.py qwen38-ud-iq3_xxs --recur [titus|alesha]` (and `qwen38-ud-q4_k_xl`) fetches
  sliderforthewin's `ckpt_final` (the default, T 2) or alesha-pro's (T 2), ~281 MB each, pinned in `packs.json`'s
  `recur.alesha-v3-qwen38`; `--recur` with `--npu` is refused at T 2 or more. Both read as 863 tensors (an entry, 16
  mixers, 210 LoRAs) with their 9 `dflash_bridges.*` accepted unused and named in osmos-serve's new load line (`NOTE
  recur: ...`, from `recur_line` through `OsmosStats.recur`). `tools/convert/recur_zero_gates.py --loras` zeroes the
  LoRAs' B too (gate 0 for an adapter with trained LoRAs). Tests: `test_recur_v3` (both checkpoints, the shape against
  the GGUF), `test_recur_q38_golden` (written by the build before the q4x forward took the module: stock, T 1 and
  gate 0 the same bits; looped configs bit-same across streams, chunks, saved states, marks, rollbacks),
  `test_engine_ledger_gpu qwen38-ud-iq3_xxs-recur`, `test_install` (`test_real_qwen38`). At 512K with `--parallel 4`:
  the KV pool 10.09 GiB at T 2 (7.72 stock); speed at T 2 0.56x stock decode (its 210 LoRAs on top of the visits).
- **Combined `v0.27.0` release verification (AMD Strix Halo `gfx1151`, `performance`, `decode_bench` 2K/128, 32K ctx,
  cost-depth MTP / DSpark, 0 hash diffs across `S=1,4` & `drafted == plain`):**
  - `qwen4-35b-a3b-q4` + Titus `T=3`: plain `25.7 / 68.4`, drafted **40.5 / 101.3 tok/s** (`85.7% / 89.2%` acc).
  - `qwen4-35b-a3b-q4` + Loop4-HC v3.0 Uniform `T=3`: plain `26.9 / 57.2`, drafted **39.8 / 75.8 tok/s** (`81.7% / 80.6%` acc).
  - `qwen4-35b-a3b-q4` + Loop4-HC v3.0 `--recur-prompt-split` `T=3`: plain `26.5 / 56.8`, drafted **41.5 / 75.8 tok/s** (`83.6% / 82.5%` acc).
  - `qwen38-ud-iq3_xxs` + Titus `T=2`: plain `21.5 / 47.0`, drafted **37.2 / 64.5 tok/s** (`84.1% / 81.2%` acc); `T=3`: plain `16.4 / 37.0`, drafted **23.4 / 50.3 tok/s** (`70.8% / 78.3%` acc).
  - `osmos-evo-1017` + R5-A `v41-000060` + DSpark: `test_recur_ds4_draft` 0-ULP `drafted == plain` across `stock` (`2.01` acc/round), `T=2` (`2.09`), `T=3` (`1.88`), `T=3 + LoopCD` (`1.95`), and `keep=48 + T=2` (`3.23`, `84.4%`); byte-exact ledger (`0` bytes leaked across `osmos-evo-recur-dspark`, `qwen4-iq4xs-recur*`, `qwen38-ud-iq3_xxs-recur`).

## [0.26.1]: Qwen4 & Qwen3.8 long-context prefill (+10–35%) and cost-depth MTP drafting (+8–15%)

Prompted by and built with [@aiordanescu](https://github.com/aiordanescu) — Issue [#110](https://github.com/mrsirg97-rgb/libosmos/issues/110) (profiling long-prompt QSA indexer and attention bottlenecks on `gfx1151` beside Talus) and PR [#109](https://github.com/mrsirg97-rgb/libosmos/pull/109) (adapting Talus's `costdepth.rs` from [nsbradley88/talus-public](https://github.com/nsbradley88/talus-public), MIT). Both tracks target `q4x` (`qwen4-35b-a3b-q4`, `qwen4-35b-a3b-fp8`, `qwen38-ud-iq3_xxs`) while leaving all other model families **0-ULP bit-exact** against `v0.26.0` (verified live on `osmos1.7b` and `minicpm5`, and CUDA's hardware `mma.sync` path untouched).

### 1. QSA Indexer & 4-Wave D-Split Attention (Issue [#110](https://github.com/mrsirg97-rgb/libosmos/issues/110), `kernels/q4x_qsa.hip`, `kernels/select.h`, `kernels/attn_core_heads.h`)
- **0-ULP QSA indexer rewrite (`kernels/q4x_qsa.hip`, `kernels/select.h`):**
  - Rewrote `ix_score_blocked_kernel` to a `32×64` tile (256 threads, 1 head per lane, 32 VGPR accumulators) eliminating the **272 B/lane scratch spill** (`ScratchSize: 0`), with double-buffered LDS, 128-bit `float4` global loads, 64-bit `float2` bank-conflict-free LDS loads, and exact ascending in-wave shuffle head folding (**0-ULP bit-exact** with `ix_score_kernel` naive).
  - Capped per-piece score buffers in `ix_pick_one` at 4M floats (16 MB, rounded to tile multiple) so `ix_score → ix_pick` stays inside Radeon 8060S's 32 MB MALL/L3 cache; added run-length coalesced LDS `atomicAdd` and early candidate gather on any radix pass `shift > 0` in `kernels/select.h` (**0-ULP bit-exact**, shared safely with DeepSeek and Hy4).
  - Standalone indexer microbench (`N=4096`): `17.22 → 10.01 ms/layer` at 37K (**1.72×**), `51.25 → 25.22 ms/layer` at 102K (**2.03×**), `120.82 → 68.18 ms/layer` at 262K (**1.77×**).
- **4-wave D-split QSA attention (`HD=256`, `kernels/attn_core_heads.h`):**
  - Replaced the 16-key wave-0-only `fa_kernel<256>` + `fa_merge_kernel` on HIP with `fa256_d4_body<8|16, SINGLE_PASS>`: all 4 waves own 64 dims each with Q & K in registers, packed-f16 `osmos_q8_dequant4_u32` dequant, per-wave bank-conflict-free `vt` LDS (zero cross-wave V barrier), double-buffered partial-score LDS (**1 `__syncthreads()` per 32 keys**, 8× fewer barriers), hardware `osmos_exp2f`, and RNE `h2` `P` packing — `0` scratch spills (`VGPRs=233`, 6 waves/SIMD on `G=8`, 5 on `G=12`).
  - `SINGLE_PASS` (`n_tok * kv_heads >= 32`) folds 128-key chunks online in registers using `fa256_merge_val`'s exact recurrence (zero `ml`/`po` DRAM scratch, zero merge launch, fused `gate` + `x16` epilogue) while staying **0-ULP batch-invariant** across `SINGLE_PASS`, `SPLIT_CHUNK` (`n_tok < 16`), and `run_many` (`fa256_d4_many_kernel`).
  - Standalone attention microbench (`N=4096, 2050 keys`): Qwen4 (`G=8`) `56.61 → 17.68 ms/layer` (**3.20×**, `rel_L2=2.36e-4` vs `2.37e-4` baseline, decode `0.051 → 0.021 ms`, verify `N=4` `0.072 → 0.033 ms`); Qwen3.8 (`G=12`) `63.38 → 19.44 ms/layer` (**3.26×**, `rel_L2=2.17e-4`).
  - Quality (`q4x_kld`, 4,096 tokens, dense + sparse QSA): Qwen4 Q4 vs `v0.26.0` FP8 reference measures **ppl 6.4178** (vs `6.4261`), **KLD 0.03045** (vs `0.03016`), and **91.65% top-1** (vs `91.55%`); Qwen4 FP8 ppl `6.4469` vs `6.4464`.

### 2. Cost-Depth MTP Drafting (PR [#109](https://github.com/mrsirg97-rgb/libosmos/pull/109) by [@aiordanescu](https://github.com/aiordanescu))
- **The rule (`include/osmos/run/draft.h`: `DraftDepth`, `draft_depth_keep`, `draft_depth_more`):** a round of k drafts from h head steps costs `1 + row * k + step * h` one-token steps and emits `1 + P_1 + ... + P_k` tokens on average (`P_j` the product of the first j confidences, each `c ^ gamma`); a draft is kept while it raises tokens per cost, and the head steps again while one more as confident as the last would. A pure function of the confidences (fail-closed on NaN / out-of-range): the same drafts every run, a prefix of the floors' own, and the verify exact — the answer is the plain one.
- **Qwen's MTP head takes it (`q4x_mtp_draft_all`, `Q4X_MTP_DEPTH`):** `row 0.11`, `step 0.054`, `gamma 1.5` — Qwen4's and Qwen3.8's measured means; the server's floors still apply beneath it.
- **The switch:** on by default; `osmos-serve --no-draft-depth`, `osmos.json` `"draft_depth": false`, `OsmosOptions.no_draft_depth` restore the floors alone and the old rounds bit for bit (`OSMOS_TAKES_DRAFT_DEPTH`: `q4x`'s alone; every other family refuses it by name).
- **Shortlist unchanged:** `Q4X_MTP_VOCAB = 65536` kept after measuring 32,768 and Talus's 40,525-id set (`-1.5%` on Qwen4, mixed on Qwen3.8).

### 3. Combined Measured Speedups (AMD Strix Halo `gfx1151`, `performance`, 0 hash diffs across `S=1..8` & `drafted == plain`)
- **Needle-in-a-haystack (`qwen4-35b-a3b-q4`, `ctx=131072`, inline MTP, Issue #110 harness — 100% needle OK):**
  - `2.5K`: `1,842.9 →` **1,953.8 tok/s** (`+6.0%`); `10.9K`: `1,738.1 →` **1,979.7 tok/s** (`+13.9%`); `36.8K`: **1,965.5 tok/s** (`+9.6%` over Talus `1,793`); `45.6K`: `1,638.9 →` **1,941.3 tok/s** (`+18.5%`); `101.6K`: **1,881.3 tok/s** (`+6.8%` over Talus `1,762`); `127.8K`: `1,487.2 →` **1,825.8 tok/s** (`+22.8%`, `16 s` saved).
- **Full context-depth sweep (`0 → D` prefill + 256 plain decode, `4K / 16K / 32K / 64K / 128K / 256K`):**
  - `qwen4-35b-a3b-q4` (`1M`): prefill **2,011 / 1,993 / 1,974 / 1,927 / 1,849 / 1,698 tok/s** (was `1,825..1,338`, **+10.2–26.9%**, `41.5 s` saved at 256K); plain decode **47.5 / 46.5 / 45.8 / 44.5 / 42.1 / 38.3 tok/s** (was `46.7..37.7`).
  - `qwen4-35b-a3b-fp8` (`1M`, lossless): prefill **1,962 / 1,956 / 1,938 / 1,901 / 1,826 / 1,688 tok/s** (was `1,789..1,341`, **+9.7–25.9%**, `40.0 s` saved at 256K); plain decode **29.7 / 29.3 / 28.9 / 28.3 / 27.6 / 26.0 tok/s** (was `29.2..25.6`).
  - `qwen38-ud-iq3_xxs` (`512K`, `4K..128K`): prefill **1,153 / 1,145 / 1,079 / 1,123 / 1,069 tok/s** (was `939..791`, **+22.8–35.3%**); plain decode **30.9 / 30.3 / 30.0 / 28.8 / 26.7 tok/s**.
- **Pure decode scaling (`decode_bench`, `2K/128`, `32K` ctx, `S=1/2/4/8`):**
  - `qwen4-35b-a3b-q4`: plain **47.1 / 78.5 / 127.6 / 192.7** (was `46.4..191.7`), drafted **71.2 / 114.9 / 175.2 / 243.4 tok/s** (was `67.1..235.1`, **+3.5–6.7%**).
  - `qwen4-35b-a3b-fp8`: plain **29.5 / 51.9 / 85.4 / 132.5** (was `29.4..131.2`), drafted **44.0 / 74.5 / 118.6 / 168.7 tok/s**.
  - `qwen38-ud-iq3_xxs`: plain **30.3 / 51.5 / 65.9 / 98.6** (was `29.6..97.4`), drafted **37.9 / 73.3 / 91.6 / 120.6 tok/s** (was `40.1 / 61.9 / 78.1 / 109.6`, **+10–18%** at `S=2..8`).
- **Coding sessions, 4×8 concurrent agents, & SSD-slot throughput (`100%` `drafted == plain` bit-exact):**
  - `session_bench --fast`: `qwen4-q4` **71.8 tok/s** (`14.8 s` wall vs `68.3` / `16.0 s`); `qwen4-fp8` **48.3 tok/s** (`20.0 s` wall vs `44.7`); `qwen38` **69.6 tok/s** (`25.8 s` wall vs `66.9`).
  - `agent_bench` (`4×8`, `98,757` prompt tokens): `qwen4-q4` **117.2 s** wall (`-9.4%` vs `129.3 s`, TTFT p95 `11.80 s` vs `13.83 s`); `qwen4-fp8` **138.5 s** wall (`-5.8%` vs `147.0 s`, TTFT p50/p95 `0.85 / 12.52 s` vs `1.00 / 14.21 s`); `qwen38` **186.4 s** wall (TTFT p50/p95 `2.10 / 21.06 s`, turn done p95 `35.67 s` vs `42.68 s`).
  - `throughput_bench` (`S=1/2/4/8`, SSD slots): `qwen4-q4` drafted **75.7 / 103.9 / 131.0 / 151.0 tok/s** (`112.9 s` `S=8` wall, **−15.8%** vs `134.1 s`), plain **47.7 / 72.3 / 102.2 / 124.2**; `qwen4-fp8` drafted **52.8 / 73.6 / 98.6 / 116.7 tok/s** (`134.5 s` `S=8` wall, **−16.9%** vs `161.9 s`), plain **29.6 / 48.2 / 73.7 / 93.6**.
- **Tests:** `test_draft` (20k-round argmax property + NaN/range guards), `test_mtp_q4x_gpu` (Qwen3.8 + Qwen4 inline MTP cost-depth prefix & `drafted == plain`), `test_engine_errors_gpu` (`no_draft_depth` refused by all non-`q4x` families), `test_api.py` (**170/170**), `test_install.py` (**85/85**), ASan+UBSan, TSan, `test_select_gpu`, `test_q4x_qsa_gpu`, `test_q4x_attn_gpu`, `test_attn_core_qwen_gpu` (updated `kToday` hashes to `fa256_d4`), `test_attn_core_apart_gpu` (updated `q35` `HD=256` hashes), `test_q4x_dflash_gpu` (its reference regenerated on `0.26.1`'s taps - `oracle/q4x_dflash_capture.hip` and `oracle/q4x_dflash.py`, now in the repo, reproduce it byte for byte - and its bounds unchanged: 567 of 567 drafts, hidden within `9.3e-4`), `test_q4x_forward_gpu`, `test_multi_runs_gpu`, `test_engine_ledger_gpu`, `test_lfm3_*`, `test_mc5_forward_gpu`, `test_hy4_indexer_gpu`.

## [0.26.0]: `keep` - prune any MoE at load (DeepSeek first) & the `osmos-evo-1017-fast` pack

Prompted by [@BillyOutlast](https://github.com/BillyOutlast)'s [#99](https://github.com/mrsirg97-rgb/libosmos/pull/99) (ISTA-DASLab's GSQ-RCO Coder: DeepSeek-V4.1-Flash-1017 pruned offline to 192 of 384 experts a layer). Reviewing it measured a resident pruned model beside `osmos-evo-1017` - faster prompts, general knowledge lost, code no better (HumanEval 155 vs 159) - and led to a runtime alternative: prune at load from the pack the user already has, an explicit count, opt-in.

- **`keep`, one engine-wide contract (`include/osmos/run/engine.h`, `include/osmos/mem/{experts,membrane}.h`):**
  - `OsmosOptions.keep` / `osmos-serve --keep N` / `osmos.json` `"keep": N`: each MoE layer's N most-picked experts (the pack's calibration picks; required) are the router's only choices and the only experts read. A given N is one model on every machine and every start; off (the default) changes nothing.
  - The shared half, every family's: `experts_plan` and the membrane take a live set - a pruned expert never read and never counted (so a pruned model that fits is wholly resident), one asked for refused with why (fail closed). `experts_keep`: each layer's N by the shared per-layer ranking.
  - **DeepSeek-V4.1 is the first implementation** (`src/ds4/hip_ds4_keep.c`): the pruned experts' router bias `-INFINITY`, so the top k is taken among the kept and weighted as before (the read-ahead guess shares the bias). Refused before anything is built: no picks, N under the 6 experts a token takes, past 384. Every other family refuses `keep` by name (`OsmosFacts.keeps` / `OSMOS_TAKES_KEEP`, checked before bounds/sizing) until it has its own router mask and measurements. `forward_identity` mixes `keep` and the live-expert mask so KV/slot states never collide across unpruned, different `keep`, or different `picks` builds; the CPU lane (`fwd_cpu_takes`) rejects pruned units fail-closed.
  - **Whole-resident `keep` fast path (`src/ds4/`, `src/mem/{membrane,experts_plan}.c`, `kernels/{ops,route,moe_tiles,q4x_moe,q8,q8_experts}.{h,hip}`):** once `membrane_warm()` pins every live expert in memory (sorted by `(fd, offset)` for sequential `O_DIRECT` NVMe I/O while preserving reverse-warm eviction order), DS4 switches to zero-sync GPU routing via `experts_ready_tab` (`NULL` for pruned units; fail-closed `route_tok_scored_picks` and `q4x_expert_tiles` bounded by `max_live`), ascending-expert-id `ops_gather_sum_add_asc`, `s2` shared-expert overlap for `n <= 2`, and `NT <= 2` L=32 fused `gate_up` + LDS `q8_round` + L=16 `MAX_NT=2` `down` for `IQ1_M`/`IQ2_XXS`/`IQ2_XS` — 0-ULP bit-exact with the streamed host path.
  - An automatic count (the most a budget holds whole) was built and removed in this release: it needed the sizing told a pruned build would take more than it held, and its count moved with each start's free memory and flags, so two starts of one pack answered differently. Freezing it in the sizing hint fixed that at the price of a model depending on a file beside the weights. An explicit count is simpler and the same model everywhere (DESIGN.md, "0.26.0").
- **`osmos-evo-1017-fast` (`tools/install/packs.json`):** `osmos-evo-1017`'s every file (nothing more to fetch) with `keep: 271` - wholly resident at its 1M settings on a 128 GB box (1.5 GiB left). Measured against `osmos-evo-1017` streamed, the same `v0.26.0` build and harness:
  - prefill **764 / 784 / 760 / 677** vs 676 / 704 / 677 / 559 tok/s at 16K / 32K / 64K / 128K (cold 4K `first_s` **20.7–21.9 s** vs 25.7 s before disk-offset warm sort); plain decode **19.4 → 18.9** vs 17.3 → 8.9 tok/s from 16K to 128K; `decode_bench` 32K plain **20.4 / 33.6 / 50.1 / 67.2** vs 17.1 / 27.2 / 42.1 / 48.0 tok/s (`S=1/2/4/8`; drafted **26.3 / 47.1 / 51.5 / 66.7** vs 25.8 / 36.1 / 44.9 / 45.7, 0-ULP bit-exact against unoptimized `keep: 271` hashes); `agent_bench` 4×8 wall **331 s** vs 552 s.
  - quality: agent traces pooled perplexity 2.512 vs 2.476 (+1.4%); Wiki10K 3.368 vs 1.876 (general knowledge pays most); HumanEval-164 at effort `low` **157** vs 159 (within noise: 2 it alone solved, 4 evo alone). The ISTA coder for reference: 2.733 / 3.637 / 155.
- **Installer (`tools/install/fetch.py`):** one installer at a time fetches a file (a `.lock` beside it): two packs sharing a file installed at once (every DeepSeek pack's Engram) fetch it once, never writing one `.part` twice.
- **Verification:** `keep 288` through the membrane's live units bit-exact with the masked prototype on every Wiki10K row and an agent trace; `keep` off bit-exact with `osmos-evo-1017`; `test_keep_gpu` (refusals, whole GPU-routed vs streamed host-routed bit-exactness across prompt + 16 decode steps, 0 picks on pruned experts, 8 sequences alone and batched the same bits, `forward_identity` + `seq_load_from` refusal across unpruned / `keep+1` / swapped `picks`, bias unmask fail-closed); `test_q8_experts_gpu` (310 steps including DS4 `IQ1_M` / `IQ2_XXS` / `IQ2_XS` fused `NT <= 2` parity); `test_route_tok_gpu` & `test_q4x_moe_gpu` (pruned `NULL` entry + `max_live` fail-closed and `picks` counts); `test_experts_plan` (240 plans) and `test_membrane` (pruned experts never read, refused, out-of-range bounds checked); `keep_test.py` live on `osmos-evo-1017`; every other family refusing `keep` (`test_engine_errors_gpu` + live `minicpm5 --keep`). **119 passed / 2 skipped / 0 failed** across the 121-binary GPU suite; **53/53** host tests, **167/167** API tests, **85/85** installer tests; ASan+UBSan and TSan.

## [0.25.2]: Full-stack `minicpm5` optimization (+16–26% prefill, 254.6 tok/s S=8 drafted, 101.7 s 4×8 agents)

End-to-end kernel, fusion, attention, MoE, and drafter optimization push for `minicpm5` (`MiniCPM5-15B-A2.5B-Q8_0` + DSpark) across prefill (`4K → 256K`), single- and multi-stream decode (`S=1..8`), real coding sessions, 4×8 concurrent agents, and SSD-slot throughput — while keeping all 7 other shipped packs **0-ULP bit-exact** against `v0.25.1` (`osmos1.7b`, `inkling-2-mini`, `qwen4-35b-a3b-q4`, `qwen4-35b-a3b-fp8`, `qwen38-ud-iq3_xxs`, `hy4-flash`, `osmos-evo-1017`).

- **DSpark drafter & decode fusions (`src/dflash/hip_dflash_core.c`, `src/mc5/hip_mc5_{draft,layer,moe,step}.c`, `kernels/{q4x_dflash,attn_core_draft_g16,ops,route,q4x_attn,q8,q8_experts,mv}.{h,hip}`):**
  - Cut DSpark draft launches from `145 → 75` per draft pass, switched its context ring to `ATTN_ROWS_F16` (`640 → 320 MB`), and wrote `x16` side outputs directly.
  - Added VOPD dual-issue `J_OUTER` in `mv` `Q8_0` with tuned wide tiles (`{4,16}, {5,20}, {3,24}`).
  - Added single-launch multi-branch `q8` routed experts (`13 → 2` launches/layer, `~225 GB/s` DRAM), fused `q8_round` in LDS (`h == NULL`), `ops_rms_add_rms_q8`, `route_tok_scored`, and `q4x_qk_kv_put_runs`.
  - Switched `mc5` decode dense `Q8_0` projections (`q+gate+k+v` via single-launch `mm_batch`, `attn_out` with `fa_dec16` `att_x16` side-write for `n <= 32`, layer-0 dense FFN, shared expert on `s2`, and `output` head) onto f16 WMMA `mm` (keeping the F32 `router` on `mv` — matching prefill's dense math and staying strictly batch-invariant across `plain == drafted` and `S=1..8`). BF16-oracle KLD across all 8 `hold` assistant segments (11,138 rows): **0.0064 ± 0.0001** (p99 `0.048`, top-1 **96.84%** vs `96.64%` on F32 `mv`, ppl `4.6805`).
  - **Behavior change:** `mc5` decode and verify steps now go through f16 like its prompts do, so a generated token whose activations pass f16's range (65,504) now refuses the step ("an activation past f16's range") where `0.25.1`'s F32 `mv` decode finished it - the same refusal a prompt holding that token already got (prompt == decode).
- **Long-context decode & prefill attention (`kernels/{port,attn_core_dec16,attn_core_heads}.h`, `kernels/attn_core.hip`):**
  - Added portable packed-f16 `osmos_q8_dequant4_u32` and `osmos_xor1_u32` / `osmos_shfl*_f` helpers (`kernels/port.h`).
  - Rewrote `fa_dec16_one_kernel` as a 2-wave K/V-split kernel with software-pipelined packed-f16 dequant and upgraded `fa_dec16_grp_kernel` + 1-wave `fa_dec16_merge_kernel`.
  - Rewrote `fa_span_t_kernel<HD, W, SINGLE_SPAN>` (`2`-buf `37.9 KB` LDS -> 2 blocks/WGP = 8 waves/SIMD, 189 VGPRs / 0 spills, bank-conflict-free 32-bit V stores, hoisted wave-uniform `rescale_o`, coalesced `float4` epilogue) with a fused `SINGLE_SPAN=true` path (`<= 8K` prefills write directly to `out` + `side.x16`, eliminating `po`/`ml` traffic and `span_merge` launches) and a 3D-grid multi-wave `float4` `span_merge_wide_kernel` (`213–222 GB/s`).
- **`Q8_0` prefill matmul & fused MoE SwiGLU (`kernels/{quant,mm}.{h,hip}`, `src/mc5/hip_mc5_{make,moe}.c`):**
  - Vectorized packed-f16 `decode_h/hn<kQ8_0>`, `kRuns` + `NR=4` in `mm::gemm_kernel<kQ8_0>` (`37–41 TFLOPS`, 0 spills), `ONE_BUF=true` for `cols <= 1024` in `mm::group_gemm_kernel`, and sized `f->x16` to `f->x16_rows` (`4096`, eliminating `4,508` `x16_vec` launches at 64K).
  - Added fused `mm_group_swiglu` / `mm_group_tile_runs_swiglu` (`group_swiglu_kernel` `CT=1,2,4` + 32 KB XOR-swizzled `group_gemm_swiglu_kernel`), eliminating `mm_x16_rows`, `eg_g`/`eg_u` DRAM round-trips, and `ops_swiglu_x16_rows` (`14.51 → 8.31 ms/layer`, `1.75×`).
- **Measured `minicpm5` performance (`performance`, AMD Strix Halo 128 GB, 100% `drafted == plain` and `S=1..8` bit-exact):**
  - **Context-depth sweep (`4K / 16K / 32K / 64K / 128K / 256K`):** prefill `3,314 / 2,618 / 2,037 / 1,386 / 820 / 459` → **4,168 / 3,263 / 2,480 / 1,653 / 979 / 535 tok/s** (`+16.5%` to `+25.8%`, `4K` sub-second at `0.98 s`, `256K` `-81 s`); single-stream plain decode `63.8 / 55.9 / 52.5 / 45.6 / 33.3 / 23.3` → **65.3 / 60.9 / 56.3 / 47.6 / 37.1 / 25.9 tok/s** (`+2.5%` to `+11.7%`).
  - **Pure decode scaling (`decode_bench`, 2K/128, 32K ctx, `S=1/2/4/8`):** plain `62.9 / 98.5 / 138.2 / 181.4` → **66.0 / 99.7 / 145.3 / 196.2 tok/s** (`2.97×`); drafted `88.1 / 127.4 / 170.6 / 219.8` → **99.4 / 130.3 / 197.2 / 254.6 tok/s** (`+12.8% / +2.3% / +15.6% / +15.8%`, #1 MoE pack across `S=1/4/8`).
  - **Coding session (`session_bench --fast --sampled --plain`):** `15.4 →` **14.6 s** wall, **74.3 tok/s** drafted median (`67.3` before, `+10.4%`), `62.8` plain, p50 first `0.64 → 0.55 s`, `8/8` `drafted == plain`.
  - **4×8 concurrent agents (`agent_bench`):** wall `112.2 →` **101.7 s** (`−9.4%`), first-token p50 `0.87 →` **0.67 s** (`−23.0%`), turn-done p50 `10.56 →` **7.88 s** (`−25.4%`); the tails rose: first-token p95 `10.15 → 10.44 s`, turn-done p95 `18.81 → 20.81 s`.
  - **Multi-conversation SSD slots (`throughput_bench`, `S=1/2/4/8`):** drafted clean decode `108.0 / 111.3 / 135.3 / 153.2` → **119.0 / 128.6 / 152.8 / 186.8 tok/s** (`+21.9%` at `S=8`, `S=8` wall `109.1 →` **91.5 s**, `−16.1%`), plain `61.3 / 84.5 / 101.7 / 122.6` → **65.5 / 90.5 / 110.9 / 137.9 tok/s**, 32/32 turns bit-exact.
- **Verification gates:** all 7 other shipped packs **0-ULP bit-exact** vs `v0.25.1` (`osmos1.7b`, `inkling-2-mini`, `qwen4-35b-a3b-q4`, `qwen4-35b-a3b-fp8`, `qwen38-ud-iq3_xxs`, `hy4-flash`, `osmos-evo-1017`, `S=1,4` plain + drafted); **118 passed / 2 skipped / 0 failed** across the 120-binary GPU suite (including new unit tests in `test_ops_rms_add_rms_gpu`, `test_route_tok_gpu`, `test_mc5_qk_gpu`, `test_q8_experts_gpu`, `test_mm_gpu`, and `test_q4x_dflash_ops_gpu`); **53/53** host tests, **165/165** API tests, **84/84** installer tests, all 7 live `osmos-serve` integration tests (`turn`, `parallel`, `kv_pool`, `sample`, `answer`, `slot` + `--ram-gb 0`, and `fill`), ASan+LSan+UBSan, and TSan.

## [0.25.1]: Qwen4 0-ULP decode push (+6.4% / 235 tok/s S=8) & new lossless `qwen4-35b-a3b-fp8` pack

Adds an FP8 pack from [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (`qwen4-35b-a3b-fp8`: the official FP8 checkpoint's weights stored bit-for-bit, no requantization; its Engram the BF16 table rather than the checkpoint's FP8 one, Wiki10K PPL 6.3784 vs 6.3834) alongside 0-ULP kernel and launch optimizations for the Qwen4 (`q4x`) family — speeding up `qwen4-35b-a3b-q4` (`UD-Q4_K_M`, renamed from `qwen4-35b-a3b` with alias migration) to **67.1 / 235.1 tok/s** drafted (`S=1 / S=8`) while keeping all 8 existing packs measured bit-exact against `v0.25.0`.

- **New lossless `qwen4-35b-a3b-fp8` pack & `qwen4-35b-a3b` → `qwen4-35b-a3b-q4` rename (`tools/convert/qwen4_fp8_gguf.py`, `tools/install/packs.json`, `tools/install/test_install.py`):**
  - Added lossless converter `tools/convert/qwen4_fp8_gguf.py` (`--check` compares every tensor byte and the header with a fresh conversion of `Qwen/Qwen4-35B-A3B-FP8` commit `4d35041f`, plus 23 independent decode spot checks; resume state kept per output and reset with a fresh `.part`): dense projections, embeddings, output head, router, shared experts, and `ple_conv1d` stored verbatim in **BF16**; all `41 × 256 × 3` routed experts stored losslessly in **`QTYPE_FP8_128`** (1×128 F32 scale + 128 E4M3FN codes — 0-ULP weight parity with PyTorch `float8_e4m3fn * float32 scale_inv`); norms, DeltaNet V-head permutation, indexer QK split, and inline MTP `eh_proj` preserved bit-exact.
  - Published `Qwen4-35B-A3B-FP8.gguf` (`39.82 GB` / `37.09 GiB`, SHA-256 `d03b3fe1…`) at [`mrsirg97-rgb/Qwen4-35B-A3B-FP8-GGUF`](https://huggingface.co/mrsirg97-rgb/Qwen4-35B-A3B-FP8-GGUF) and paired it in `packs.json` with `qwen4-35b-engram-bf16` (`gpu_gib: 30`, inline MTP, 1M native context, `57.80 GiB` all-resident with `51.32 GiB` left free).
  - Renamed `qwen4-35b-a3b` → `qwen4-35b-a3b-q4` (`rig`: `qwen4-s` / `qwen4-q4` / `qwen4-35b-a3b`, top-level installer alias `qwen4-35b-a3b` → `qwen4-35b-a3b-q4`) and assigned `rig` alias `qwen4` to best-quality `qwen4-35b-a3b-fp8` (migration covered by `test_qwen4_rename_migrates_and_frees_alias`, **83/83** installer tests).
  - **Quality:** WikiText-2 10K (`q4x_kld`, `STREAM=1`): `qwen4-35b-a3b-fp8` **6.3784 PPL** (ref) vs `6.3834` with the official FP8 Engram (`KLD 0.0123`, `95.93%` top-1) vs `6.3847` on `qwen4-35b-a3b-q4` (`KLD 0.0338`, `92.86%` top-1). End-to-end `osmos-api` eval (`P=8`, `ctx=16384`, `max_tokens=4096`): **HumanEval-164 153/164 (93.3%)** (`134.1 agg tok/s`), **GSM8K-100 99/100 (99.0%)** (`141.6 agg tok/s`), 0 errors.
- **FP8 & BF16 kernel support and Strix Halo bandwidth tuning (`kernels/{quant,mm,mv,q4x,q4x_ple}.{h,hip}`, `include/osmos/gpu/{mm,quant}.h`, `include/osmos/model/qtype.h`, `src/q4x/`):**
  - Added `QTYPE_FP8_128` (id 60, 128 values, 132 B/block) across `qtype`, `quant`, `mv`, `mm`, and `q4x` (`decode_hn<kFP8_128, 4>` LDS path, `Tuned<kFP8_128> = Shape<128, 8, 8>` for `cols >= 2048` and `Short<kFP8_128> = Shape<128, 4, 8>` for `cols < 2048` in both `mm_run` and `mm_group`, keeping `Q6_K` untouched).
  - Added `QUANT_BF16R` (`0x100 | QUANT_BF16`, in-place row-rotated BF16 by `(r & 15) * 128` elements via `quant_repack_bf16r`) for `q4x` dense BF16 projections with power-of-two `cols ∈ [2048, 16384]`, breaking Strix Halo's 16-channel `4/8/16 KB` DRAM channel camping at zero extra VRAM, plus `uint4` vectorized `decode_h<kBF16>`.
  - Restricted `bf16_four(cols)` in `kernels/mm.hip` strictly to `QTYPE_BF16` (`osmos1.7b-bf16` untouched) so `QUANT_BF16R` `cols=2048` (`dn_qkv`, `q+k+v`, `output.weight`) uses `Shape<128, 8, 8>` (`dn_qkv` `198 → 225 GB/s`, `output` `235 → 240 GB/s`) and `gemm_kernel` on prefill (`dn_qkv` 2K `5.08 → 3.06 ms`, −40%).
  - Streamed `g = 0..G-1` one fragment at a time at `CT == 1` in `kernels/mm.h` for `QUANT_BF16R` and `QTYPE_FP8_128` (cuts ~100 VGPRs; `dn_out` `198 → 219 GB/s`, 0-ULP identical).
  - Added `mm::group_pair_kernel` / `mm_group_pair` / `mm_group_tile_runs_pair` (`include/osmos/gpu/mm.h`, `kernels/mm.{h,hip}`, `src/q4x/hip_q4x_moe.c`) fusing `FP8_128` `exp_gate` + `exp_up` into one `grid.y = 2 * n_mat` launch at `CT == 1` (`S=1` `0.136 → 0.091 ms`, −33%; `S=8` `0.729 → 0.671 ms`, −8%), and skipped `mm_x16_rows` at `n == 1` when `b->x16` is ready (`xoff == NULL`, saving 40 launches + 20 MB copies/tok).
- **Qwen4 (`q4x`) 0-ULP decode & dispatch optimizations (`kernels/{mm,q4x_moe,q4x_ssm}.{h,hip}`, `src/q4x/hip_q4x_{layers,moe}.c`):**
  - Flattened `mm::batch_kernel` to 1D `total_tiles` grid eliminating wasted padding blocks across heterogeneous projection widths.
  - Fused `q4x_route_tok` + piggybacked `q8_round(b->mixed)` in `kernels/q4x_moe.hip` and fused `q4x_ssm_prep_runs` + `q4x_delta_fused_runs` in `kernels/q4x_ssm.hip`; raised `q4x_hc_norm_inject_t` threshold to `n > Q4X_SIDE_STEP` (64).
- **Measured performance (`performance`, AMD Strix Halo 128 GB, 0 hash diffs vs `v0.25.0`):**
  - **`qwen4-35b-a3b-q4`:** `decode_bench` (`2K/128`, 32K ctx, `S=1/2/4/8`) plain `43.6 / 74.8 / 122.5 / 187.1` → **46.4 / 78.0 / 125.8 / 191.7 tok/s** (`+6.4%` at `S=1`), drafted `64.3 / 103.0 / 163.2 / 223.5` → **67.1 / 107.7 / 168.3 / 235.1 tok/s** (`+5.2%` at `S=8`); `session_bench --fast` (1M ctx) `17.2 → 16.0 s` (`-7.0%`, **68.3 / 47.4 tok/s**); depth sweep `4K → 256K` prefill **1,825 → 1,338 tok/s**, plain decode **46.7 → 37.7 tok/s** (`+4.5–6.6%` across all depths vs `v0.24.1`); 4×8 `agent_bench` **129.3 s**; `throughput_bench` drafted **74.5 / 99.2 / 116.8 / 136.1 tok/s** (`134.1 s` wall).
  - **`qwen4-35b-a3b-fp8`:** `decode_bench` (`2K/128`, 32K ctx, `S=1/2/4/8`) plain **29.4 / 50.6 / 84.5 / 131.2 tok/s** (`4.46×`), drafted **45.2 / 76.7 / 118.2 / 174.6 tok/s** (`3.86×`); depth sweep `4K → 256K` prefill **1,789 → 1,341 tok/s** (matches Q4 at 256K!), plain decode **29.2 → 25.6 tok/s** (`−6.5%` to 128K); `session_bench --fast` (1M ctx) **19.8 s** (**44.7 / 29.8 tok/s**, flat `28.3 GiB` GPU, 8/8 `drafted == plain`); 4×8 `agent_bench` **147.0 s** (`p50/p95` TTFT `1.00 / 14.21 s`, 32/32 `drafted == plain`); `throughput_bench` drafted **50.1 / 71.7 / 89.2 / 104.5 tok/s** (`161.9 s` wall, 32/32 bit-exact).
- **Verification gates:** all 8 existing packs 0-ULP bit-exact vs `v0.25.0` (0 hash diffs across `S=1,8`, plain + drafted, including post-Round-2 recheck); **53/53** host tests, **165/165** API tests, **83/83** installer tests, **118 passed / 2 skipped / 0 failed** across the 120-binary GPU suite (including new `FP8_128` `mm_group_pair` + `xoff==NULL` and `BF16R` tests in `test_mm_gpu`), all 7 live `osmos-serve` integration tests (`minicpm5` + `osmos-evo-1017` + 6 live tests directly on `qwen4-35b-a3b-fp8`), ASan+UBSan, and TSan.

## [0.25.0]: Full-stack hardening, API & slot determinism fixes, `q8` binary cut (−38%), and cross-family consolidations — every hash unchanged

A hardening, correctness, and consolidation release on `0.24.1`: closes P0/P1 bugs across `osmos-api`, `osmos-serve`,
slots, all six engine families, and GPU kernels; cuts `bin/osmos-serve` by **37.7%** (`55.1 MB → 34.3 MB`) and
eliminates 16 MiB of static GPU BSS; and consolidates duplicated MoE, engine-adapter, attention, and state-transfer
code (`187` code/test files, `−156` net LOC even with ~650 LOC of new regression tests). Every shipped pack's ids hash the same as `v0.24.1`: all seven packs
plus Qwen4's standalone-MTP setup, `osmos1.7b --lsa`, plain and drafted, 1 and 8 streams, and 32K prompts on Qwen4,
Qwen3.8, and MiniCPM5 (**13/13** bit-exact); full 120-binary HIP GPU suite **0 failed**; all 53 host test binaries
(including new `test_serve_conv`), **165/165** API tests, **82/82** installer tests, all 7 live `osmos-serve`
integration tests (`turn`, `parallel`, `kv_pool`, `sample`, `answer`, `fill`, `slot` + `--ram-gb 0`, plus `ds4`
`spec=0 → Slots → spec=1`), ASan+UBSan, TSan, and clean `ubuntu:24.04` (`gcc 13.3`) + `rocm/dev-ubuntu-24.04:7.2`
containers all passed.

- **`osmos-api` correctness, security & shutdown (`tools/api/`):**
  - Rejects subnormal `temperature` / `top_p` values (`(0, FLT_MIN)`) in `request.c` and `config.c` (previously caused
    `strtof` `ERANGE` in `osmos-serve`, unmatched `ERR`, and a permanent connection hang), paired with `ERR <rid>` in
    `tools/serve/multi.c` whenever `rid` was parsed before failure.
  - Defuses bare `JSON_STRING` elements alongside `{"type":"text","text":...}` objects in `content` and
    `reasoning_content` arrays (`chat.c`), propagates `all.oom` so `prompt_ids()` fails closed on OOM, and scopes
    `"arguments"` string decoding to `tool_calls` entries only.
  - Rejects bare `\r` / `\n` header smuggling in `http.c`, parses request lines strictly within `[head, first_crlf)`,
    and validates `Origin` and `Host` before sending `100 Continue` or allocating request bodies.
  - Fails closed on local OOM across `engine.c`, `chat.c`, `answer.c`, and `reply.c` (`run_line()` stops mutating once
    `r->done`, sends `STOP <rid>`, aborts SSE without `[DONE]`, never sends truncated `JsonBuf`).
  - Fixes uninitialized `err[OSMOS_ERR]` in `main.c`, stale `err` after `gguf_header` fallback in `models.c`,
    uninitialized `IchatBlock kind` read in `dialect.c:ink2_header()`, and uninitialized `Span c` in `src/text/chat_mc5.c`
    (flagged by `gcc 13` `-Werror=maybe-uninitialized`).
  - Hardens shutdown in `engine.c` and `main.c`: retries `QUIT` write on `EINTR`, waits via `waitpid` whenever `!dead`,
    sends `SIGTERM` immediately if stopping while `!ready`, and drains active connections briefly before exit.
- **`osmos-api` UX & SDK compatibility (`tools/api/`, `src/text/chat_{lfm3,mc5}.c`):**
  - Adds `lchat_render_with` and `mchat_render_with` taking `const Json *branch`, fixing HTTP 400 when assistant history
    contains literal `</think>` on `osmos1.7b` and `minicpm5`.
  - Normalizes `"role": "developer"` to `"system"` once in `request_messages.c` (and converts blank `""` tool-call
    `arguments` to `"{}"` for `hy4-flash`).
  - Scales max TCP connections (`max(16, parallel + 16)` + `listen` backlog), adds `SO_SNDTIMEO` + `Retry-After: 1` on
    overload 503s, and maps `--kv-tokens` overflow to `400 context_length_exceeded` upfront (via `NOTE kv-pool:`) and
    transient KV-pool exhaustion to `503` + `Retry-After`.
  - Strict CLI flag parsing (`strtol` `--port` in `[1, 65535]`, unknown/truncated flags rejected, `--help`/`-h`),
    `x-stainless-*` CORS preflight + `Access-Control-Expose-Headers`, OpenAI `created` timestamp on `/v1/models`,
    bounded `Transfer-Encoding: chunked` request bodies, `GET`/`HEAD`-only `/health`, `CLOCK_MONOTONIC` condvar waits,
    and unified `Dialect.has_format` refusal.
- **`osmos-serve`, KV pool & conversation slots (`tools/serve/`, `src/serve/`, `src/run/hip_engine*.c`):**
  - Fixes `osmos_reads_apart` bit-exactness and decoded-state slot corruption when `c->prompt.n == 0`: tracks
    `prompt_len` on `Conv`, guards `mark < n - 1` before swapping marks, takes `&c->prompt` when reusing `user` at
    `n - 1`, and fails closed instead of continuing on or saving decoded-math KV state (`tests/test_serve_conv.c`).
  - Fixes `ds4` (`DeepSeek-V4.1`) `spec=0 → spec=1` uninitialized `s->dring` reads without breaking `spec=0` slot
    saving: tracks `dlo`/`dhi` on `ds4`'s `Seq` and exposes `oseq_draft_ready(const OsmosSeq *)` checked in
    `tools/serve/round.c`, so `spec=0` turns save and reuse Slots normally while `ds4` waits for a full contiguous
    `W = 128` ring before drafting. A prompt's seed now reaches one row further back (`tools/serve/conv.c`
    `read_piece`), so the point kept at `n - 1` holds its own full window: a `ds4` turn reused from it drafts at once
    (without it, a follow-up turn adding fewer than 128 tokens drafted nothing for up to 128 tokens: a 78-token turn
    accepted 68 of 103 drafts vs 92 of 158, decode `+7.7%`; now 92 of 158 as in 0.24.1) (`tests/test_serve_conv.c`).
  - Raises the slot `.meta` magic to `SUBSLOT2` (`include/osmos/serve/slots.h`), so 0.24's kept conversations (a
    decode's state among them, saved when `prompt.n == 0`) are removed at start rather than read as a prompt's, and
    `ds4`'s `SEQ_STATE_VERSION` to 4 for `has_dring`'s new meaning (`tests/test_slots.c`); `hip_ds4_seq.c` (`parts`,
    `seq_save_to`, `seq_mark_save`) gates `has_dring` on `seq_draft_ready(s)` so advancing unseeded after a seeded turn
    cannot save stale drafter rings (`tests/gpu/test_seqstate_gpu.hip`).
  - **Multi-turn & SSD-slot verification (`performance`, 0 hash diffs):** `session_bench --fast --plain --against`
    (`qwen4-35b-a3b` 17.2 s / 64.5 tok/s, `minicpm5` 15.4 s / 66.9 tok/s, `hy4-flash` 38.1 s / 35.7 tok/s,
    `osmos-evo-1017` 72.6 s / 41.5 tok/s: 32/32 `drafted == plain` and exact vs prior baselines); 4×8 `agent_bench`
    (`minicpm5` 112.2 s, `qwen4-35b-a3b` 131.1 s vs 146.2 s in `0.24.0` — 32/32 exact vs `v0.24.0`, `osmos-evo-1017`
    464.7 s); `throughput_bench` with `SUBSLOT2` SSD slots (`qwen4-35b-a3b` `1/2/4/8` drafted 73.1 / 96.4 / 113.6 /
    135.6 tok/s, plain 44.2 / 68.4 / 87.3 / 108.8 tok/s, S=8 wall 135.9 s vs 148.2 s in `0.24.0`; `minicpm5` 108.6 /
    138.8 tok/s; `osmos-evo-1017` 32.9 / 33.4 tok/s at 84% S=4 acceptance — every turn `drafted == plain`).
  - Makes `q4x_mtp_seed_all` idempotent under per-lane fallback retries (validates all lanes before mutating, treats
    already-seeded `(pend_pos == to - 1 && mtp_own >= to)` as a no-op, resets `pend_pos = -1` on copy failure).
  - Fixes `sample_wait()` 100% CPU busy-spin during sampled prefills on `q4x`, `ink2`, `hy4`, `lfm3`, and `mc5` by
    using `gpu_stream_drain(st)`.
  - Clamps `osmos_round_tokens()` to `min(max_tokens, max_ctx)` across all 6 families; validates `osmos-serve` CLI flags
    strictly (prevents `--max-tokens 2^32` uint32 wrap hang); fixes `reader()` OOM `free(ev->line)` UB, bounded stdin
    lines, and teardown leaks; fixes `round.c` cumulative `need_draft` KV accounting, per-lane `oseq_draft_all` retry,
    and greedy-only `osmos_greedy`; prevents `can_admit()` from evicting hot `IDLE` lanes when pool capacity cannot reach
    target; checks `slots_find(..., beyond)` when a lane holds a shorter local prefix and skips `go_back` before
    `slots_keeps`.
  - Upgrades slot filenames (`src/serve/slots_put.c`, `slots.c`) to 128-bit hashes with alias eviction (`drop_existing`),
    PID-unique `.tmp` files, safe path-length checks, non-wrapping `slots_room`, and hashes only build-affecting options
    in `fit_hint_path()`.
- **Engine, kernel & memory correctness (`src/`, `kernels/`):**
  - Fixes `hy4` `s_draft_all` stack buffer overflow when `n > OSMOS_MAX_LANES`, `df_buffers()` GPU buffer overflow when
    `max_tokens < B` plus `uint32_t` wrap in `df_seed_lanes()`, `ink2` DFlash2 raw `Q5_K` dispatched as `Q5_KR`, `mc5`
    `df_ring` unsigned underflow and `membrane_end()` ordering before stream drain on failure, `ink2_step()` advancing
    `s->pos` before GPU sync/overflow check, `dspark_index` / `ds4` uninitialized `dims[1]` on 1D tensors, and NULL `err`
    / NULL-argument checks across `hip_hy4_draft.c`, `pool.c`, `resident.c`, `engram.c`, `hip_ds4_{ffn,draft}.c`,
    `lfm3/weights.c`, `gguf.c`, and `safetensors.c`.
  - Fixes async GPU faults and recovery: `route.hip` zeroes `cnt`/`gidx`/`sidx`/`wsel` on fault; `q4x_mtp.hip` fixes
    double `ok()`; `hy4_ix_select_paged` checks `spread_scratch` before launching; `gpu_bufs_adopt()` accounts adopted
    bytes (fixes >1 GiB BF16 DFly2 undercount); `membrane.c` fixes double-pin on `promote()` `POOL_FULL`; `df_draft(0)`
    returns early; `lfm3` drains `npu_st` before `npu_close()` and on step failure; `osmos_kv_full()` tracks
    `oseq_load_from` refusals; `osmos_sampled()` rejects `NaN`/negative temperature; replaces remaining
    `hipDeviceSynchronize()` calls on active paths (`osmos_greedy_except`, `StatePart`, `*_seq.c`) with
    `gpu_stream_drain()`.
  - Fixes 32-bit index wraps in `mm_x16` / `mm_x16_heads`, `moe_tiles.h`, `q8.hip`, `ink2.hip`, `ops.hip`, `hy4.hip`,
    `lfm3.hip`, and `e == 256` exponent wrap in `npu_pack.hip`; wraps AMD-only builtins behind `kernels/port.h` for CUDA
    portability; adds `launches::grid_y()` (`kMaxGridY = 65535`) so `>65,535`-token launches work without sacrificing
    contiguous `blockIdx.x` L2/DRAM locality.
- **0-ULP binary, VRAM, build-time cuts & consolidations (`Makefile`, `cuda.mk`, `kernels/`, `src/`):**
  - **`q8.h` / `q8.hip` runtime `(lo, hi]` bounds:** demoted `LO` from template parameter to scalar kernel arg, cutting
    `q8.o` from **2,966 → 1,142** GPU kernel stubs (−61.5%, `37.0 MB → 14.8 MB`) and `bin/osmos-serve` from **55.1 MB →
    34.3 MB** (−37.7%) with zero inner-loop or VGPR change.
  - **`select.h` caller-owned scratch:** eliminated **16.00 MiB** of permanent GPU static BSS across `attn.o` and
    `q4x_qsa.o` and made chunked selection stream-safe.
  - **Dead code, VRAM & build speed:** dropped redundant `$(KERNEL_HDRS)` prerequisite from `Makefile` / `cuda.mk`
    (already `-MMD -MP`); deleted unused `src/cpu/expert.c`, `kernels/mmq.hip`, `kernels/mv_fp4.hip`, `q35_ops.h`,
    `q4x_kv_put_paged`, `hy4` `f->table`, `ds4` `npu_resumed`, and skipped CUDA-only `mm_fp4.hip` in HIP builds; made
    `lfm3` `pin_logits` lazy (saves 40–512 MiB pinned RAM on `osmos1.7b`); guarded unreachable template branches in
    `q4x_ssm.hip` and `attn_core.hip`.
  - **Cross-family consolidations:** shared MoE staging & membrane acquisition (`include/osmos/gpu/moe_stage_gpu.h`,
    `src/mem/hip_moe_stage.c`), `OSMOS_SEQ_WRAPPERS` macro (`src/run/engine_impl.h`), shared GQA-16 transposed-WMMA
    helpers (`kernels/attn_g16_common.h`), `gpu_joint_concat` (`src/mem/hip_upload.c`), `gguf_claim_tensor`, unified
    `StatePart` host copy, `ops_sample` → `ops_sample_batch`, `lsa_index`, and `hy4` `mla_kv`.

## [0.24.1]: Qwen4 prompt processing +30%, multi-lane drafting, and int8 decode experts to 16 tokens - every hash unchanged

A throughput release on `0.24.0`: 0-ULP kernel and scheduling work aimed at `qwen4-35b-a3b` (`q4x`) and `minicpm5`
(`mc5`). Every pack's ids hash the same as `v0.24.0`: all seven packs plus Qwen4's standalone-MTP setup, plain and
drafted, 1 and 8 streams, and 32K prompts on Qwen4, Qwen3.8 and MiniCPM5 (12/12); full GPU suite 120 passed, 0 failed,
4 skipped (models or hardware not on the box), the same as `v0.24.0`.

- **Measured (`decode_bench`, 2K prompt / 128 decode, 32K, `performance`):**
  - `qwen4-35b-a3b` prefill **1,811 / 1,667 / 1,486 tok/s** at 4K / 32K / 128K (`v0.24.0`: 1,384 / 1,282 / 1,154,
    **+29–31%**); a 32K prompt's first token 25.3 s → 19.5 s. Decode plain 42.1 / 67.4 / 91.5 / 151.0 tok/s and
    drafted 62.9 / 94.5 / 116.6 / 179.0 tok/s at 1 / 2 / 4 / 8 streams (+0.2–3.0% / +1.4–4.7%).
  - Depth sweep (one `osmos-serve --no-slots` a depth, shipped settings, one non-repeating text, `0 → D`):
    `qwen4-35b-a3b` **1,834 / 1,721 / 1,683 / 1,619 / 1,518 / 1,343 tok/s** at 4K / 16K / 32K / 64K / 128K / 256K
    (**+29–33%** on its `v0.24.0` row), decode at depth within 1–2%; `minicpm5` 3,314 … 459 tok/s (+1–3%).
  - Session replay (`session_bench --fast`, sampled): `qwen4-35b-a3b` **64.6** / 44.6 plain tok/s, 17.2 s wall
    (19.3 s); `minicpm5` 67.3 / 58.8 tok/s, 15.4 s; 8/8 drafted == plain on both.
  - `qwen38-ud-iq3_xxs` (the same engine, IQ3_XXS experts): 32K prompt +11% (36.2 s → 32.7 s first token).
  - `minicpm5`: decode plain 62.9 / 98.5 / 138.2 / 181.4, drafted 88.1 / 127.4 / 170.6 / 219.8 tok/s (+0.3–5.1%);
    prefill flat (+1%).
- **Matvec (`kernels/mv.h`, `kernels/quant.h`):** Q8_0's 8 codes a 64-bit load; the wide tile's Q8_0 weight fetch
  overlapped with its LDS barrier (t-outer, 3x12 at 94 / 3x16 at 118 VGPRs, no spills; 3x16 whenever it needs fewer
  tiles); the narrow kernel for Q8_0 and BF16 matrices of 1–4 rows.
- **Matrix cores (`kernels/mm.h`, `kernels/mm.hip`):** branchless Q5_K `decode_h` / 128-bit `decode_hn`; the group GEMM
  for Q5_K, Q6_K and IQ4_XS (61% of Qwen4's expert layers); the GEMM for short rows (columns down to one slab, its
  sum the tile's); `gemm_gated_mean_kernel`, the prompt's mixer up and gated mean in one launch (no F32 up written).
- **Int8 experts and routing (`kernels/q8*.h`, `kernels/q8.hip`, every family's MoE):** `Q8_MAX_TOKENS` 8 → 16 (9..12
  and 13..16 buckets), 64-bit weight and input loads, `route_tok_max_entries` capping the by-count grid (no empty
  launches) in `ds4` / `hy4` / `ink2` / `mc5` / `q4x`; Qwen4's inline MTP head drafts through `route_tok` +
  `q8_experts` (`mtp_exp_tab`) - drafts can differ from `0.24.0`'s f16 path, verify cannot (drafted == plain), and
  acceptance held (55.4% / 77.7% at 1 / 8 streams against 53.4% / 77.7%).
- **MiniCPM5 (`src/mc5/`):** the shared expert on a side stream during decode, ordered by two events.
- **Qwen (`kernels/q4x*.hip`, `src/q4x/`):** Q8_0 `q4x_hc_norm_inject_t`; `combine_norm` / `hc_norm` without scratch;
  DeltaNet's width-3 conv without spills (240 B → 0 B scratch).
- **Attention (`kernels/attn_core_heads.h`, `src/q4x/hip_q4x_layers.c`):** wave 0's Q·Kᵀ and softmax, `ks` / `vt` one
  LDS union, double-buffered `row_s`; an 8-wave `fa_whole_kernel` without spills; Qwen's dense prefix (positions whose
  blocks the indexer would pick whole) attended without `runs_ix_pick`.
- **Drafting across lanes (`src/run/hip_engine_seq.c`, `tools/serve/round.c`, `src/dflash/`):** `oseq_seed_all` seeds
  every drafting lane of a round in one call (`q4x_mtp_seed_all`, `mc5_dspark_seed_all`, `q4x_df_ring_runs`,
  `df_seed_lanes`; other families loop `seed`); a register-resident `q4x_df_markov_pick`. A refused batch seeds each
  lane again on its own, so one lane's failure fails only that lane (a seed twice is the same seed); a single MTP run
  past the step is refused, not recursed.
- **Tests:** `test_multi_runs` (matvec widths 320 / 352 / 512 and 1–4 rows past 8 tokens, every token n = 1's bits),
  `test_gated_mean` (dims 80 / 144 / 176, short-K Q6_K, each token against n = 1), `test_mc5_dspark` (a batch with
  one lane refused, the rest seeded alone), plus the PR's own (`test_mm`, `test_q8_experts`, `test_attn_core_qwen`,
  `test_q4x_conv_sum`, `test_q4x_dflash_ops`, `test_hc_norm_inject`); each new check caught a mutant.
- **Docs:** README depth-sweep, pure-decode and session rows for `qwen4-35b-a3b` and `minicpm5` on `0.24.1`; the
  depth, multi-stream and session charts.

## [0.24.0]: Qwen4-35B-A3B, day one - UD-Q4_K_M with streamed lossless BF16 Engram and inline MTP, 1M native

`qwen4exp` extended for Qwen4-35B-A3B (35B total, ~3B active; 40 backbone layers in 10 × (3 DeltaNet + 1 QSA) + 1 inline
MTP layer, 256 routed + 1 shared expert, 4-stream hyper-connections, 20.5B-value PLE Engram at layer 1, 1M native
context), pure `q35` removed, and external Engram tables wired end-to-end through `osmos.json` and the installer.

- **The pack:** `qwen4-35b-a3b` (rig `qwen4-35b-a3b`, alias `qwen4`): `unsloth/Qwen4-35B-A3B-GGUF` `UD-Q4_K_M` shard 1
  (23.7 GB, `5.27 BPW`) paired with the lossless `BF16` Engram table (`40.96 GB`, streamed from SSD via `--stream-ngram`
  + `--engram` with no shard-2 download or split stamping) and the inline `Q5_K` MTP head bundled in shard 1 (`--dspark inline`,
  zero extra download). Native **1M** (`1,048,576`) context, `39.14 GiB` full resident (`70.49 GiB` free on 128 GB Strix
  Halo; `21.88 GiB` minimum streamed, `gpu_gib: 22`), **4.8 s** cold load, sampling the card's thinking defaults
  (`temperature: 1.0`, `top_p: 0.95`, `top_k: 20`, `preserve_thinking: true`, efforts `none` / `low` / `high` / `xhigh`).
  `python3 tools/install/osmos_install.py qwen4-35b-a3b --serve`.
- **Engine & kernel support (`src/q4x/`, `kernels/q4x_{ple,ssm}.hip`, `include/osmos/model/qtype.h`):**
  - Fused Qwen4 projection tensors (`hc_{attn,ffn}_down_inject`, `attn_qkv_gate`, `ssm_beta_alpha`) handled alongside
    Qwen3.8's split tensors via row-offset slicing (zero Qwen3.8 regressions; `test_engine_q4x_gpu` bit-exact).
  - External Engram (`--engram`, shard-2-absent fallback) and inline MTP (`--dspark inline` or model path, plus
    standalone `Q8_0` MTP files carrying redundant `token_embd`/`output`). A standalone head may leave out
    `nextn_shared_target_tensors` only for a Qwen4 model (its head shares the model's embedding and output by design);
    a Qwen3.8 head must still say it shares.
  - `q4x_rows` extended to `Q5_1`, `Q4_K`, `Q5_K`, and `BF16` (covering both `BF16` Engram and `Q5_K` `token_embd`),
    `Q5_K` enabled on `QTYPE_EMBED`, and `ple_conv1d.weight` `F16`/`BF16` widened once at load to F32.
  - `q4x_identity` hashes external Engram tables and MTP paths so saved conversation slots stay isolated.
- **Tokenizer & chat dialect (`src/text/tokenizer.c`, `src/text/chat_qwen4.c`, `tools/api/`):**
  - `qwen4` pre-tokenizer (`pretok_split_qwen35` + `ignore_merges = true`): **10,424 / 10,424** tokens of `DESIGN.md`
    bit-for-bit identical to `llama_tokenize`.
  - Dedicated `qwen4` chat dialect (`include/osmos/text/chat_qwen4.h`, `tests/test_chat_qwen4.c`, `Qwen4Api`): leading
    effort system turn (`xhigh` / `high` / `low` / `off`; OpenAI's `none` -> `off`, `medium` -> `high`, `minimal` ->
    `low`, which clients send by default), verbatim user system turns, `<|im_start|>tool` turns reordered by
    `tool_call_id`, and `preserve_thinking` default on (`osmos.json`'s `preserve_thinking` the pack's default when
    set, `Qwen4PackPreserve`). Chosen by the pre-tokenizer (`tokenizer.ggml.pre` `qwen4`), not the chat template: a
    Qwen4 GGUF with no or another template still gets Qwen4's dialect, not Qwen3.8's (same `qwen4exp` architecture;
    `Qwen4NoTemplate`).
  - `"engram"` added to `osmos.json` (`tools/api/config.c`, `quant_report_with`, `tools/api/models.c`): forwarded as
    `--engram` and reported in `GET /v1/models` (`osmos.engram: {"quantization": "BF16", "bpw": 16.00}`) even when
    shard 2 is absent. Installer supports `"engram"` (direct symlink, no copy/stamp) and `"drafter_kind": "inline"`.
- **Pure `q35` removed:** dropped `src/q35/`, `include/osmos/q35/`, `src/run/hip_engine_q35.c`, `tests/gpu/test_q35_*`,
  and `tools/convert/q35_ref.py` (shared `attn_core_q35.h` / `q35_ops.h` retained for `lfm3`).
- **Fidelity against `llama.cpp` (`LLM_ARCH_QWEN4EXP`, 4,096 tokens, `KV=q8_0`, step 512):** `osmos` PPL **7.2423** vs
  `llama.cpp` **7.2694**, mean KL **0.025209** (median **0.010124**, top-1 **92.38%**), flat before and after QSA
  block-sparse indexing engages at 2,048 tokens. Streamed `BF16` Engram matches resident `BF16` Engram bit-for-bit
  (4.8 s vs 13.4 s load, 41 GB saved, **65.2 vs 65.5 tok/s**); inline `Q5_K` MTP matches plain bit-for-bit and edges
  out standalone `Q8_0` MTP (`62.3%` vs `60.8%` acceptance, `65.5` vs `65.0 tok/s`).
- **Speed (performance, Strix Halo 128 GB, shipped 1M pack):**
  - **Depth sweep (`4K / 16K / 32K / 64K / 128K / 256K`):** prefill **1,386 / 1,301 / 1,272 / 1,218 / 1,149 / 1,042 tok/s**;
    single-stream plain decode **44.1 / 43.1 / 42.8 / 41.6 / 39.4 / 36.2 tok/s** (−10.7% from 4K to 128K). Drafted
    decode holds **63.0–72.4 tok/s** across 1K–128K (53–61% acceptance).
  - **Multi-stream (`decode_bench`, 32K, 1/2/4/8 streams, 0 hash diffs):** plain **42.0 / 66.3 / 88.8 / 148.0 tok/s**
    (3.53×), drafted **61.4 / 93.2 / 114.6 / 170.9 tok/s** (2.79×, 76.3% acc at S=8).
  - **Multi-conversation (`throughput_bench`, SSD slots, 1/2/4/8 streams, 32/32 bit-exact):** drafted **62.9 / 80.4 /
    82.6 / 103.6 tok/s** (148.2 s wall at S=8), plain **43.9 / 64.0 / 67.8 / 85.7 tok/s** (166.8 s wall).
  - **Concurrent agents (`agent_bench`, 4 agents × 8 turns, 32/32 bit-exact):** **146.2 s** wall drafted (**165.6 s**
    plain), 28/28 in-place, first token p50 **1.42 s** / p95 **17.19 s**, turn done p50 **14.32 s** / p95 **30.69 s**.
- **Long context & quality (shipped 1M pack, `performance`):**
  - **Multi-needle (10 planted + 1 unplanted, `T=1.0`, `effort=high`):** **10/10 + 1/1** at 1M (1,036,095-token prompt,
    read in 1,552 s at step 4,096: ~1,230 tok/s over its first 64K, ~530 tok/s by 850K; `37.81 tok/s` decode, 66.5 GiB
    free) and at 512K (525,357 tokens, `48.02 tok/s`, 73.2 GiB free).
  - **Coding-session replay (`session_bench.py --fast --sampled --plain`):** **63.4** drafted / 44.3 plain tok/s median,
    19.3 s wall, 8/8 steps `drafted == plain`, 25.9 GiB GPU.
  - **HumanEval-164 / GSM8K-100 (P=8, `high`, `ctx=16384`, `max_tokens=4096`; a rebuilt harness, not 0.21.2's):**
    **154/164 (93.9%)** (154/158 finished; 6 cut at `max_tokens`) and **99/100**, 0 errors, `181.1 / 194.3` aggregate
    tok/s. Agent-Tool-20 not run (its harness is not in this release).

## [0.23.1]: KFD blocking-sync wait hardening, `dec16` dispatch guard, and MiniCPM5 DSpark seed fallback

A reliability & hardening release after `0.23.0`: no serving-math change on normal inputs; every pack's ids hash the same.

- **Concurrent-HIP wait stall fix (`src/run/hip_gpu.c`, every family's waits):** under concurrent HIP processes on
  ROCm/KFD, `hipDeviceScheduleBlockingSync`'s sleeping wait (`hipStreamSynchronize` / `hipEventSynchronize`) could lose
  its interrupt wakeup and stall a prefill chunk for 20+ minutes while the GPU sat idle. The engine no longer sleeps in
  the runtime: `gpu_event_wait(ev, spin)`, `gpu_stream_wait` and the new `gpu_stream_drain(stream)` (`hipStreamQuery`
  polled: no event recorded - a record per drain measured 2% of osmos1.7b's decode) poll for 50 µs, then with a bounded
  `nanosleep` backoff (`50 µs` → `1 ms`): 2-5% of a core on a 300 ms wait (`test_sleep_gpu`, a drain that does not wait
  caught), **1%** on a 16.1 s DeepSeek prompt (`test_wait_gpu`), and 0.33%–1.00% across 3 concurrent HIP processes with
  zero stalls. Every stream and event wait in `src/` (all seven families' steps, drafts, LSA closes, state loads,
  teardown: 45 sites) goes through them; Hy4's step drain spins on a decode step, as DS4's and MiniCPM5's already do.
  Left on the runtime: `hipDeviceSynchronize` (no event to poll: a failed step's drain, profiling, load-time work) and
  ROCr's own waits (a lazily loaded code object's copy).
- **DSpark seed precision & overflow safety (`src/mc5/hip_mc5_draft.c`):** `mc5_dspark_seed` runs decode-sized rounds
  (`n <= MV_MAX_TOKENS`) in F32 on the matvec, and prompt-sized chunks on matrix cores with f16 overflow detection that
  transparently falls back to F32 matvec (no unchecked values in the drafter rings, never refused).
- **Attention dispatch & coverage (`kernels/attn_core.hip`, `tests/gpu/test_attn_dec16_gpu.hip`):** tightened
  `is_dec16_desc` to explicitly check `dv == 128`, `Q8_0` K/V rows, gated attention, and no term/sink; added
  `test_attn_dec16_gpu` (85 checks against F64 across 128/4,096/4,608 chunk edges, bit-exact `nt=8 == 8x nt=1`,
  batched runs, and shuffled pages).
- **MiniCPM5 long-context audit (`DESIGN.md` "0.23.1"):** multi-needle recall scores **10/10** at 32K (`49.7 tok/s`)
  and **10/10** at 128K (`37.4 tok/s`), dropping to **5/10** greedy / `0/10` default at 256K (`55.5–60.6 tok/s`, and
  **5/10** on non-repeating `calibration3.txt`) and **1/10** at 502K (`spec=0` bit-identical to `spec=1`). Verified
  against `llama-server` (F16 KV, same 264K prompt: `0/10` default & `0/10` greedy, `24.3 min` prefill vs `osmos` ~9 min,
  `20.7 tok/s` decode) and F64 attention tests up to 501K keys — confirming a model capability boundary past ~128K–180K
  distance (matching OpenBMB's 128K long-context RL/evals and unscaled `rope_theta = 5e6`), not an engine defect.
- **Docs:** tightened MiniCPM5 wording in `README.md` (batched drafters list, multi-needle recall row).

## [0.23.0]: MiniCPM5-15B-A2.5B, day one - OpenBMB's Q8_0 with its DSpark drafter, 512K native

A new family: OpenBMB's MiniCPM5-15B-A2.5B (`minicpm5_moe`, Apache-2.0), public 2026-12-03, served from OpenBMB's own
GGUFs with OpenBMB's DSpark drafter. 15B parameters, 2.5B active; 28 layers of gated attention (32 query heads, 2 key
heads of 128) over a mixture of 160 experts (16 a token) and a shared one; 512K context, native.

- **The pack:** `minicpm5` (rig `minicpm5`, alias `minicpm5-q8`): OpenBMB's Q8_0 (16.0 GB, ~14 GiB GPU) pinned,
  drafted by OpenBMB's DSpark GGUF. 512K context by default (the model's native length: no YaRN), every expert in
  memory; sampling the card's thinking settings (temperature 1.0, top_p 0.95).
  `python3 tools/install/osmos_install.py minicpm5 --serve`.
- **Why Q8_0 alone:** OpenBMB's Q4_K_M was measured and not shipped - 17-28% faster decode, but 8x the distance from
  the release (KL 0.040 against 0.0047, top-1 90.7% against 96.9%) and slower prompts (Q8_0's dequant cheaper on the
  matrix cores), for 7 GB this machine does not miss.
- **Against the release** (its BF16, teacher-forced, every row's KL over the vocabulary): Wikipedia KL **0.0047**
  (top-1 96.9%), held-out agentic sessions' assistant rows **0.0063** (96.7%) - osmos's own arithmetic (f16
  activations, the Q8_0 cache) included. DESIGN.md "0.23.0 step 7".
- **Speed (performance, Strix Halo 128 GB):**
  - **Depth sweep (4K / 16K / 32K / 64K / 128K / 256K):** prefill **3,231 / 2,567 / 1,997 / 1,345 / 813 / 458 tok/s**;
    single-stream plain decode **61.6 / 56.2 / 52.9 / 45.6 / 33.6 / 23.3 tok/s**. MiniCPM5's attention is dense in every
    layer, so prefill falls with depth (the other packs bound theirs: windows, indexers, linear layers); a sparse read
    for it is later work.
  - **Multi-stream (`decode_bench`, 32K, 1/2/4/8 streams, 0 hash diffs):** plain **62.5 / 97.0 / 137.7 / 178.3 tok/s**
    (2.85x), drafted **87.2 / 125.2 / 164.6 / 209.1 tok/s** (2.40x).
  - **Multi-conversation (`throughput_bench`, SSD slots, 1/2/4/8 streams):** drafted **108.0 / 111.3 / 135.3 / 153.2 tok/s**
    (109.1 s wall at S=8), plain **61.3 / 84.5 / 101.7 / 122.6 tok/s**.
  - **Agents & session:** 4 concurrent coding agents x 8 turns in **114.5 s** (32/32 turns, 28/28 in-place, turn done
    p50 **10.79 s**); `session_bench --fast` (sampled T=1.0) **66.9 tok/s** drafted / **58.0** plain, **15.5 s** wall,
    8/8 `drafted == plain`.
- **DSpark** on the shared DFlash core: plain Qwen3 layers, a block of 7 drafted from the anchor, the Markov term over
  the whole vocabulary and the confidence head on the GPU; its matrices held Q8_0 (acceptance the same), batched across
  up to 8 lanes with dedicated `G == 16` paged split-KV draft attention (`attn_core_draft_g16.h`) and `mm_tokens` matrix-core
  projections. 3.94–4.02 tokens accepted a round on the model's own text (OpenBMB's reference 3.85); drafted == plain,
  bit for bit.
- **Shared changes (every family's ids hash the same unless named):**
  - the prompt's attention: row reductions by DPP (`port.h`, not `ds_bpermute` - the same bits); for 16 query heads a
    key head a transposed span kernel (S^T = K Q^T, O^T = V^T P^T, 186 VGPRs / 0 spills / 2x occupancy), native exp2,
    8,192-key spans, a page looked up once a step. LFM3's kernel the same bits.
  - dedicated `G == 16` decode/verify/batched split-KV attention (`attn_core_dec16.h`: 2-tier 128/512-key chunk schedule,
    coalesced partials, 1 KV read shared across up to 8 verify tokens; bit-exact `nt=8 == 8x nt=1`, 2.3–8.0x faster at
    long context and multi-stream).
  - `q4x_qk` without q/k norms; `ops_rms_add_rms` without a post-norm (skipping unused output store); the tokenizer's
    `minicpm5` pre-split (digits 1-3, then cl100k a piece; tokens to 1,024 bytes); the installer's `drafter_kind: dflash`
    (one GGUF a drafter).
- **API:** the `minicpm5_moe` dialect - ChatML with `<think>`, tool calls as `<function name=...><param name=...>`
  (CDATA where needed), OpenBMB's template byte for byte.
- **Tooling:** `oracle/mc5_forward.py` (transformers' own layers, one at a time; `--check-layer`, `--logp-out`),
  `oracle/mc5_dspark.py`, `tools/bench/ekld` DUMP.

## [0.22.3]: `osmos-evo-hy4` - Hy4-flash closer to its release and faster plain, on AngelSlim's Q3_K

A new pack, `osmos-evo-hy4`: AngelSlim's Q3_K of Tencent's Hy4-flash with osmos's delta in - the 0.7.6 / 0.8.0
evo method (DeepSeek's osmos-evo, Inkling-2-Small's osmos-evo-inkling) on Hy4. `hy4-flash` stays as it was.

- **What changed in the weights:** every dense matrix (attention, shared and dense FFNs, Engram projections) and the
  output head Q6_K by GPTQ from the pack's own values (Q8_0 / BF16), calibrated on private agentic sessions; every
  routed expert IQ4_XS, requantized from the release's BF16 with each expert's own importance-matrix column (the
  stock pack's Q3_K gate/up carried 3.7x the error of IQ4_XS). The Engram table, embeddings and norms are AngelSlim's.
- **Against the release** (its BF16 experts; teacher-forced, every row's KL over the vocabulary): Wikipedia KL
  0.332 -> **0.254** (-23.5%), top-1 82.2% -> **84.2%**; held-out agentic sessions' assistant rows 0.073 -> **0.056**
  (-24%), 92.2% -> **93.4%**.
- **Speed (low-power, osmos 0.22.3):** plain decode 58.0 -> **51.3 ms** a token (+13%; 1.81 GB a token less of dense
  and head). Drafted, a DFly2 round costs the same (the IQ4_XS experts' int8 verify path spends the dense savings), so
  drafted speed follows acceptance on the text: session bench `--fast` 31.2 drafted / 19.2 plain tok/s against
  `hy4-flash`'s 34.0 / 17.7 in the same run (the two write different answers); agent bench 12/12. Every weight
  resident: ~85 GB, as `hy4-flash`'s 84.5.
- **Measured, not shipped:** Q5_K dense (slower than Q6_K on osmos's matvec - 57.2 vs 51.4 ms - and wiki KL +22%);
  IQ4_XS only in the stock Q3_K slots (ties on KL and speed, 3 GB more). DESIGN.md "0.22.3" has every number.
- **Install:** `python3 tools/install/osmos_install.py osmos-evo-hy4 --serve` fetches AngelSlim's Q3_K (pinned) and
  the 83.9 GB delta (`mrsirg97-rgb/osmos-evo-hy4`, two parts) and assembles the pack (btrfs / XFS: cloned, no copy).
  The delta carries the Tencent Hy License 1.0, the base model's.
- **Tooling:** `OsmosProbe` (`include/osmos/run/probe.h`) - one calibration probe shape for DeepSeek, Qwen and Hy4;
  `hy4_forward_probe` (mutation-checked in `test_hy4_probe_gpu`); `tools/bench/hy4_calib` (GPTQ sums, the experts'
  imatrix) and `hy4_run DUMP=`; the oracle's `hy4_forward --release / --ids / --logp-out`; `tools/convert/patch_gguf.py`
  (one replacements writer for every family, was `ink2_patch.py`); `tools/evo/requant_hy4_exps.py`. No serving-path
  change: every existing pack's ids hashes the same.
## [0.22.2]: the installer fetches DeepSeek's Engram table into a fresh cache

A fix release: no engine or protocol change, every ids hash the same.

- **Fixed (severe):** a file past 50 GB under a folder of its repo - DeepSeek's Engram table,
  `engram/DeepSeek-V4.1-Flash-1017-engram-MXFP8.gguf_file`, 202 GB - failed to download in a fresh cache with "No such
  file or directory". The installer's HTTPS path for files past the hub CLI's 50 GB (`tools/install/fetch.py`, since
  0.11.0) made the cache root but not the file's own folder, so a first install of `osmos-evo-1017` (the default) or
  any `ud-*` pack stopped at the table; machines that already had the table never saw it. The file's folder is now
  made (and on the release-asset path too); `test_under_a_folder` fails without it.
- **Credit:** found and fixed by [@aiordanescu](https://github.com/aiordanescu) in their fork
  ([aiordanescu/libosmos](https://github.com/aiordanescu/libosmos), `fix/engram-dir`) - thank you.
- **Upgrade:** `git pull` - the installer runs from the checkout, so a fresh install works as soon as you have it; no
  rebuild needed for this fix.

## [0.22.1]: `GET /v1/models` reports what a pack serves: quantization, bits a weight, pack, file type, Engram table

`osmos-api`'s `GET /v1/models` now says the served weights' quantization as stored, so a client (a benchmark matrix,
a dashboard) tells a Q4 pack from an FP8 one and a stock pack from a requantized one ([#88](https://github.com/mrsirg97-rgb/libosmos/issues/88),
requested and designed with [@aic0d3r](https://github.com/aic0d3r) for the community bench in aic0d3r/local-ai-harness). No engine or
protocol change: every ids hash the same.

- **New fields (`tools/api/models.c`, split out of `tools/api/main.c`):**
  - `quantization` (beside `id`, as LM Studio places it): every tensor type of the served weights, by weights held,
    most first, ties by name, joined by `+` - e.g. `IQ2_XXS+IQ1_S+IQ2_XS+IQ2_S+Q6_K+Q8_0+Q5_K+F32+BF16` (UD-IQ1_M),
    `Q8_0+F32` (osmos1.7b).
  - `osmos.pack` (the pack's name, apart from the id's `osmos-` prefix), `osmos.bpw` (bits a weight as stored, scales
    included, two places as llama.cpp prints BPW: UD-IQ1_M 2.03, osmos-evo 2.13, osmos-evo-inkling 2.13, UD-IQ2_XXS
    2.40, Qwen UD-IQ3_XXS 3.49, Hy4 4.62, Inkling-2-Mini 5.92, osmos1.7b 8.51), `osmos.file_type` (the GGUF's own
    `general.file_type`, raw, when it has one).
  - `osmos.engram.{quantization, bpw}` for packs with an Engram / n-gram table (`per_layer_token_embd`: DeepSeek,
    Hy4, Qwen): the table is 26-50% of those packs' values, so it is reported apart and never names the pack (Qwen's
    weights read `IQ2_S+...`, not its table's `IQ4_NL`).
  - Known from the headers before the engine is up (listed while loading, as before); an overlay is counted in place
    of the tensors it replaces, the drafter is not counted.
- **Why not `general.file_type` first:** on the installed packs it is right for osmos1.7b, Hy4 and osmos-evo-inkling,
  but unsloth's DeepSeek files (and osmos-evo) state 7 (`MOSTLY_Q8_0`) on IQ1/IQ2 experts, Qwen's states IQ3_XXS where
  IQ2_S holds the most weights, and Inkling-2-Mini states none - so it passes through raw, and `quantization` is
  computed from the tensors (DESIGN.md "0.22.1").
- **Shared pieces (`include/osmos/model/quant_report.h`, `src/model/quant_report.c`, `include/osmos/model/gguf.h`,
  `src/model/gguf.c`):** `quant_report` (pure over a model's and an overlay's `Gguf`), `gguf_values`, and
  `gguf_overlay_fits` - the overlay rule (each tensor one of the model's, same dims) now one function for
  `weights_create` and the report; `GGUF_ENGRAM_TABLE` names the table where four literals did. A report that cannot be
  read (a shard or the overlay missing, an overlay that does not fit, a `general.file_type` that is not a u32) is
  said on stderr and its fields left out - unknown, as before - and `osmos-api` serves on: the engine stays the gate
  and refuses such a model itself (CI's case: the tests fetch each model's first shard only).
- **Tests (failing first):** `test_quant_report` (order, ties, the table apart, overlays in either part, a stranger
  and a reshaped overlay tensor refused, `file_type` raw / a string or negative refused, 300 random models with and
  without overlays checked against the test's own count, every type in one string's room; mutation-checked);
  `test_api.py` `Models`, `ModelsOverlay`, `ModelsNoEngram` (each skipped without every shard) against an oracle apart from the C code (the installer's
  stdlib GGUF scanner + `qtype.h`'s block sizes) on the real UD-IQ1_M and osmos1.7b files - all four fail on 0.22.0's
  `osmos-api`; `ModelsFirstShard` (runs in CI): the first shard alone served with no report and the missing shard
  named. `tests/gguf_writer.h`: `test_gguf`'s hand-written GGUF writer, shared.
- **Verification:** **49/49** host tests (`make tests`), ASan/LSan/UBSan (`make asan`) and TSan (`make tsan`) 49/49
  clean, **122/122** API tests (`make api-test`, 1 expected skip), CI's `host` + `sanitizers` jobs in an ubuntu:24.04
  container with first shards only (122 API tests, 19 skips by design incl. the three real-pack classes;
  `ModelsFirstShard` ran; **80/80** installer tests), `/v1/models` on all 8 installed packs, `test_weights` /
  `test_q4x_weights` overlay refusals unchanged on huihui's real patches, `test_overlay_q4x_gpu` (same bits). Not run:
  the full GPU suite - no engine or kernel change (the `weights.c` overlay check moved, same messages; the hy4 / q4x
  table names a constant of the same text).

## [0.22.0]: Unified Paged GPU KV Cache across all 6 families, lightweight marks, and 4-tier pool pressure

Replaces static per-sequence full-context KV reservations across all six model families (`ink2`, `q4x`, `lfm3`, `q35`, `hy4`, `ds4`) and their full-context MTP/DFly2 drafters with a **shared paged GPU KV cache pool (`KvPool`, `KV_PAGE_TOKENS = 512`)** that allocates physical pages on demand across concurrent lanes, adds **O(1) lightweight `mark_save` / `mark_load`** to `lfm3`, `hy4`, and `ds4` (completing all 6 families), and wires **4-tier pool backpressure with strict FIFO admission** into `osmos-serve` and `osmos-api` (`--kv-tokens`, `--kv-gb`, `osmos.json`). Every family remains **0-ULP bit-exact** across non-contiguous shuffled pages, single and multi-stream runs, and prior `v0.21.x` / `v0.18.0` baselines.

- **Measured multi-agent & long-context wins (`performance` profile, 128 GB Strix Halo, 0 hash diffs):**
  - **`qwen38-ud-iq3_xxs` @ shipped 512K (`P=4`, `auto` shared pool vs `v0.21.2`-equiv `4×512K` static KV):** KV pool drops `30.88 ->` **7.72 GiB (-23.16 GiB, 4.0×)**, keeping Qwen 100% resident in GPU RAM (`97.10 GiB`, `9.27 GiB` left free) instead of streaming experts off SSD — boosting `decode_bench.py` `S=4` drafted **`53.4 -> 84.1 tok/s (+57.5%)`** and cutting 4-agent `agent_bench.py --fast` wall **`33.4 -> 12.5 s (2.67× faster, -62.6%)`** (p95 TTFT `10.04 -> 3.31 s`, p95 turn done `20.14 -> 5.68 s`, 12/12 bit-exact).
  - **`osmos-evo-inkling` @ shipped 512K `q8/q8` (`P=4` A/B & new `S=8`):** KV pool drops `42.00 ->` **10.50 GiB (+31.50 GiB reclaimed straight back into resident experts)** — boosting `decode_bench.py` `S=4` drafted **`10.3 -> 27.3 tok/s (+165%, 2.65×)`** and cutting 4-agent `agent_bench.py --fast` wall **`145.2 -> 69.8 s (2.08× faster, -51.9%)`** (p50 turn done `48.52 -> 20.23 s`, 12/12 bit-exact). Unlocks `S=8` @ 512K `q8/q8` (previously `84 GiB` KV OOM): `decode_bench.py` `S=1/2/4/8` plain **`13.2 / 20.3 / 26.9 / 23.2`**, drafted **`14.7 / 22.6 / 26.9 / 19.9 tok/s`** (0 diffs).
  - **`inkling-2-mini` @ shipped 1M `q8/q8` (`S=1/4/8`):** previously `~168 GiB` OOM at `S=8`, now shares one 1M pool (`~21 GiB`) and decodes at **`28.9 / 58.1 / 81.9 tok/s`** plain and **`35.5 / 73.1 / 97.9 tok/s`** drafted (bit-exact vs `v0.21.0`). Full `4×8` `agent_bench.py` @ 131K hit **`151.2 s`** (flat vs `v0.21.2`'s `151.1 s`, `2.62 GiB` shared KV, 32/32 bit-exact).
  - **`hy4-flash` @ shipped 1M (`S=1/4/8` & `P=4`):** previously OOM at both `P=4` and `P=8`, now fits in one **`10.88 GiB`** shared 1M pool (`96.98 GiB` total, `12.75 GiB` free), decoding **`18.4 / 44.2 / 52.1 tok/s`** drafted (`S=1/4/8`, bit-exact vs `v0.21.0`) and completing 4-agent `agent_bench.py --fast` in **`21.3 s`** (12/12 `drafted == plain`).
  - **`osmos-evo-1017` @ shipped 1M (`P=4`):** shared 1M pool takes **`0.87 GiB`** (`109.41 GiB` auto budget), `56.6 s` `agent_bench.py --fast` (12/12 `drafted == plain`).
  - **`osmos1.7b` @ shipped 256K (`S=1/2/4/8`):** `throughput_bench.py` hit **`96.5 / 172.1 / 277.6 / 363.9 tok/s (3.77×)`**, `S=8` wall **`45.3 s`** (faster than `v0.21.0`'s `47.5 s` @ 32K, `6.6 GiB` GPU, `8/8` held + `8/8` SSD slot reuse, 0 hash diffs).
  - **Single-stream (`S=1`) flat & bit-exact:** all **10/10** `session_bench.py --fast` replays across all 6 core packs (9 greedy/sampled vs `session-180` + shipped 512K `q8/q8` `osmos-evo-inkling` `drafted == plain`) passed **80/80 steps** with **0 diffs** and flat GPU memory.
- **Shared KV page allocator & paged attention kernels (`include/osmos/mem/kv_pool.h`, `src/mem/kv_pool.c`, `src/mem/hip_kv_pool.c`, `include/osmos/gpu/state_parts.h`, `src/mem/hip_state_parts.c`, `kernels/`):**
  - Implemented `KvPool` (`KV_PAGE_TOKENS = 512`), `KvSeqPages` (host + device page tables, atomic rollback/trim, `kv_pool_reserve_one_gpu` / `kv_pool_reserve_gpu`, and `kv_pool_shuffle` for non-contiguous page verification), and paged `StatePart` streaming save/load preserving the existing `Slots` wire format and FNV-1a checksums verbatim.
  - Added paged `block_table` + `page_size` indirection across all six `attn_core` attention paths (`attn_core_kernel.h`, `attn_core_mla.h`, `attn_core_latent.h`, `attn_core_q35.h`, `attn_core_draft.h`, `attn_core_heads.h`), keeping `fa_interior_kernel` at **<= 240 VGPRs / 0 spills** via an outer page loop, plus paged write/index/gather kernels (`ink2.hip`, `q4x_attn.hip`, `q4x_qsa.hip`, `lsa.hip`, `hy4.hip`, `attn.hip`). Full HIP + CUDA (`cuda.mk`) portability preserved.
- **All 6 model families & lightweight marks (`src/{ink2,q4x,lfm3,q35,hy4,ds4}/`, `src/lsa/hip_lsa_close.c`):**
  - Migrated every `O(max_ctx)` full-attention, QSA, LSA, sparse MLA, compressed KV, indexer, and full-context MTP/DFly2 drafter cache onto each family's shared `KvPool` (coupled `phys` page IDs across layers/indexers/drafter) while keeping `O(1)` sliding rings, DeltaNet/conv states, and fixed-window drafter rings per sequence; zero ledger leaks across all 8 packs in `test_engine_ledger_gpu`.
  - Added O(1) lightweight `mark_save` / `mark_load` for `lfm3` (`LM3K`, safely joining `lsa_closer`, un-closing blocks past `h.closed`, and trimming pages while rejecting YaRN stage crossings), `hy4` (`HY4K`), and `ds4` (`DS4K`), matching `ink2`, `q4x`, and `q35` and reclaiming tail pages on rollback/mark-load.
- **Engine, `osmos-serve`, and `osmos-api` pool sizing & 4-tier backpressure (`include/osmos/run/engine.h`, `src/run/hip_engine*.c`, `tools/serve/`, `tools/api/`):**
  - Added `OsmosOptions.kv_bytes`, `OsmosStats.{kv_bytes,kv_pages,kv_used,kv_page_tokens}`, `osmos_kv_full()`, `oseq_pages()`, and `--kv-tokens N|Nk|Nm|auto` (default `auto = max(max_ctx, lanes * 512)`), `--kv-gb G`, and `osmos.json` `"kv_tokens"` / `"kv_gb"` (logging `NOTE kv-pool: ...` at startup).
  - Implemented 4-tier shared-pool pressure management with **strict FIFO wait-queue admission** (`tools/serve/{multi,round}.c`): Tier 1 evicts LRU `IDLE` lanes into `Slots`; Tier 2 enforces strict FIFO `m->wait[0]` admission with committed-reading accounting, prefill pacing, and decode page reserve + draft-boundary capping; Tier 3 losslessly preempts the youngest `READING` lane back to the front of `wait[0]` (0 tokens emitted); Tier 4 runs pre-flight `ensure_decode_pages` before emitting tokens and refuses only the youngest `ANSWERING` victim with `ERR <rid> KV cache pool full` (never `FATAL`, siblings finish bit-exact).
- **Review fixes (failing tests first, 0 hash diffs vs the PR head across every bench):**
  - **Tier 4 refused a lane that was ending:** `ensure_decode_pages` now counts the pages held by `ANSWERING` lanes that end this round (they go `IDLE` and are reclaimed before the batch retries) and picks its victim only among lanes that step (`kv_pool_test.py` `tier4_end`).
  - **Reading lanes could starve each other or preempt older readers:** `can_read_piece` is side-effect free; `piece()` takes a lane that fits whole, then round-robin among lanes that fit, and on a full pool preempts only *younger* readers (`multi_preempt_reading(m, after)`), pausing instead when lanes are answering (`kv_pool_test.py` `readers`, `storm`).
  - **A prompt that fit the pool with no room for its first answer token** is refused up front (`a prompt past the KV cache pool (its answer's first token included)`).
  - **`osmos_kv_full` reported a stale refusal:** the flag is cleared at each family step's entry and reported only for the last step's own refusal (`test_engine_errors_gpu`).
  - **q4x MTP read another conversation's rows:** a window-seeded long prompt left rows `[0, from)` of reused pages unwritten while the MTP head attends from position 0; those rows are now zeroed (`mtp_own`), keeping drafts independent of page reuse (`test_mtp_q4x_gpu` `window_seeded`).
  - **Hy4 draft fault leaked tail pages:** trimmed when the stream drained, the sequence marked broken otherwise.
  - **`--kv-tokens` parsing shared and bounded:** `kv_tokens_parse` (`auto` or `N|Nk|Nm`, 512 to `UINT32_MAX`) in both tools; `osmos-api` gains `--kv-tokens auto` and `--kv-gb`, refuses both at once, and `osmos.json` `kv_tokens` must be an integer in range.
- **Verification:** **48/48** host tests (`make tests`, including `test_kv_pool`), ASan/LSan/UBSan (`make asan`), TSan (`make tsan`), **117/117** API tests (`make api-test`, including `KvTokens` / `KvGb`), **80/80** installer tests (`test_install.py`), **120/120** GPU tests (`make NPU=0 gpu-tests`: 113 ran + 7 expected skips, including **336/336** `attn_core` checks, 8/8 `test_engine_ledger_gpu`, 7/7 `test_engine_state_gpu`), live `NPU=1` XDNA 2 E2E tests (`test_npu_pack_gpu` + `test_npu_live_gpu` Qwen3.8 & LFM3), `tools/serve/kv_pool_test.py` (all 4 tiers + `--kv-gb`), `turn_test.py` across 4 families, `parallel_test.py`, `slot_test.py`, `fill_test.py`, **10/10** `session_bench.py --fast` replays, and all multi-agent/long-context showcase benchmarks.

## [0.21.2]: Inkling-2-Small 512K Q8 KV, Inkling long-context prefill speedup, correctness & consolidation, and 6-pack quality eval

Upgrades **`osmos-evo-inkling` (Inkling-2-Small)** to **512K context with `q8/q8` KV** (~35 tok/s drafted decode on agent sessions, ~356 tok/s short prefill, **10/10 planted + 1/1 unplanted** needle recall at 511K, #1 overall in our 6-pack task eval), ships a **0-ULP bit-exact** two-pass Inkling-2 long-context full-attention prefill kernel (**+10.8% / +18.0% / +24.4%** end-to-end on `inkling-2-mini` at 128K/256K/512K, **+10.3% / +4.3%** on `osmos-evo-inkling` at 128K/256K), fixes 13 correctness and `SCOPE.md` ownership bugs (failing tests first), consolidates 9 duplicated subsystems (**-835 net LOC** before the new kernel; **-559 net LOC** overall, 0 output-bit changes), and completes a full 6-pack max-context multi-needle + KL/PPL + HumanEval-164 / GSM8K-100 / Agent-Tool-20 quality evaluation.

- **Inkling-2-Small (`osmos-evo-inkling`) bumped to 512K `q8/q8` KV (`tools/install/packs.json`):**
  - Updated `settings` to `max_context: 524288, kv_q8: true` (`temperature: 1.0`, `wiki_kld: 0.1959`).
  - **Measured A/B:** `q8/q8` vs `q8/q5` KLD `0.195901` (85.47% top-1) vs `0.196627` (85.76%); 512K `q8/q8` recalled **10/10 planted + 1/1 unplanted** across 511,199 tokens (`12.61 tok/s` sustained prose decode at 511.8K, auto-sized `98.0 GiB` budget, `minAvail 8,159 MiB`) vs 256K `q8/q5`'s `8/10 + 1/1`; `session_bench.py --fast` at 512K `q8/q8` ran at **34.6 tok/s** median drafted decode (`17.1` plain, 2.02×), **~356 tok/s** step-0 prefill, `8/8` `drafted == plain`, `0` loops, flat `24.3 GiB` GPU memory.
- **Inkling-2 long-context full-attention prefill speedup (`kernels/attn_core_kernel.h`, `kernels/attn_core.hip`, `tests/gpu/test_attn_core_gpu.hip`):**
  - Split long-context non-window full-attention prefills (`base > d.extent`, `end_keys >= kFaUnit`, `(pos0 + end_keys) % kFaUnit == 0`, `f16` / `q8q8` / `q8q5`) into a pure interior kernel (`fa_interior_kernel`) handing `(gm, gl)` via existing `c.part` scratch to `fa_tail_kernel` (`fa_body<..., TAIL=true>`), with fail-closed fallback to 1-pass `fa_kernel` when scratch is unavailable.
  - Dropping `rel/rel_proj/cmin/cmax/window/gate` state from the interior loop cut **127 VGPR spills -> 0 spills** across all 6 instantiations (`236–239` VGPRs, `45,824 B` LDS), holding full `qa[8]` and `gmr[8]/glr[8]` in registers (`0 ds_bpermute`), raising `ST=3` (all 768 threads active on fetch/dequant), disabling `sub` auto-unroll (`#pragma clang loop unroll(disable)`), splitting 8-row branchless `expf(s - mn)` ILP, guarding PV rescaling with `if (__any(any_chg))`, and ping-ponging `bv_c/bv_n` LDS loads behind PV WMMAs.
  - **Measured (`-O2 -ffp-contract=off`, `performance` profile, 0-ULP bit-exact across 101/101 `test_attn_core_gpu`, 34/34 `fa_microbench` hashes, and 5/5 real-model `ink2_engine` logit dumps via `cmp`):**
    - Kernel (`fa_microbench`, 524K `q8q8`): Mini `2,057.4 ->` **1,141.9 ms (12.78 -> 23.02 TFLOPs, 1.80×)**, Small `4,525.8 ->` **2,347.7 ms (11.62 -> 22.39 TFLOPs, 1.93×)**.
    - End-to-end `ink2_engine` (`KVQ8=1`, 4,096-tok steps): `inkling-2-mini` **128K** `138.8 -> 125.3 s` (**1,046.4 tok/s, +10.8%**), **256K** `398.7 -> 337.8 s` (**776.1 tok/s, +18.0%**), **512K** `1,247.1 -> 1,002.6 s` (**522.9 tok/s, +24.4%**, −4.1 min); `osmos-evo-inkling` **128K** `555.7 -> 503.8 s` (**260.2 tok/s, +10.3%**), **256K** `1,160.0 -> 1,111.8 s` (**235.8 tok/s, +4.3%**).
- **Correctness & `SCOPE.md` resource-ownership hardening (13 fixes, failing tests first):**
  - Reverse-order DS4 NPU teardown (`fwd_npu_destroy` before `host_slots_destroy` in `src/ds4/hip_ds4_make.c`), plus NULL-safe `say()`, bounded non-hanging drain of remaining in-flight `xrt::run` handles on `npu_wait()` / `npu_submit()` errors (wedging the context and leaking its buffers in `npu_close()` if a run outlives the drain instead of freeing memory the NPU may still write), and one-time `XCL_BO_SYNC_BO_TO_DEVICE` CPU-cache flushes on `npu_open()` / `npu_device()` / `npu_region()` so kernel-zeroed fresh `hipMalloc` pages (e.g. `npu_tail_c0/c1`) and pre-populated host weight buffers cannot clobber non-coherent XDNA 2 DMA (`src/npu/npu_xrt.cpp`, `include/osmos/npu/npu.h`, `tests/gpu/test_npu_live_gpu.hip`).
  - Unsigned underflow guard (`g->sizes[0] < 8`) and NULL-safe `err` in `src/model/safetensors.c`, routing LFM3 `lsa_load()` (`src/lfm3/hip_lfm3_make.c`) through `st_create()` for full bounds/shape validation; NULL-safe `err` in `src/text/json.c` and `src/text/chat_ink2.c`.
  - Input token bounds checks `[0, n_vocab)` in `src/q4x/hip_q4x_step.c` and `src/q35/hip_q35_step.c`; `n && !except`, finite `temperature > 0`, `top_p in (0, 1]`, and `static const float ninf` in `src/run/hip_engine.c`.
  - Partial-startup teardown (`serve_unbuild` + `goto cleanup` in `tools/serve/{main,build}.c`) and fail-closed `oseq_save()` handling in `conv_set_aside()` (`tools/serve/conv.c`).
  - Error-path fd/mutex/cond/child cleanup in `engine_start()` and `EINTR`-safe `write()` in `engine_run()` (`tools/api/engine.c`); duplicate `Origin:` refusal (`400`, `tools/api/http.c`); explicit `ram_gb: 0` / `days: 0` forwarding (`tools/api/config.c`); non-array `tools` refusal, OOM propagation in `request_format()` and `request_ink2()`, non-string LFM3 `reasoning_effort` refusal, and `-O1`-safe `snprintf` truncation cap in `tools/api/chat.c`; OOM-safe `buf_same()` in `tools/api/loop.c` and allocation-free drain on `s->gone` in `tools/api/reply.c`.
- **Code consolidation (9 shared modules, 0 output-bit changes):**
  - Promoted shared DFlash2 core (`include/osmos/dflash/dflash_core.h`, `src/dflash/hip_dflash_core.c`) with shared cursor/window/count helpers across Q4x, LFM3, and Ink2; unified single- and multi-stream serving into `tools/serve/multi.c` (deleted 319-line `tools/serve/single.c`).
  - Added shared stdlib-only `tools/install/gguf_scan.py` (used by `gguf_assemble.py`, `gguf_delta.py`, `overlay.py`, `overlay_q4x.py`, `stamp.py`), `src/text/pretok_impl.h` (across Llama3/O200k/Qwen pretokenizers), `tools/gen_chat_fixtures_common.py`, `include/osmos/mem/npu_chunk.h`, `src/mem/fd_size.h`, shared `experts_plan` / `gguf_meta_get_u32` / `read_picks` helpers, unified single/multi-run attention & kernel launch templates (`kernels/`), and `tools/bench/bench_common.h`.
- **6-pack quality, long-context & objective task evaluation:**
  - **Objective tasks (shipped defaults, 0 errors & 0 tool-parse errors across 1,704 items — HumanEval-164 / GSM8K-100 / Agent-Tool-20):** `osmos-evo-inkling` **93.9% / 97.0% / 95.0%**, `hy4-flash` **93.3% / 98.0% / 95.0%** (153/153 finished HE), `inkling-2-mini` **92.1% / 96.0% / 80.0%**, `osmos-evo-1017` **90.9% / 99.0% / 85.0%** (149/149 finished HE), `qwen38-ud-iq3_xxs` **90.2% / 97.0% / 85.0%** (148/148 finished HE), `osmos1.7b` **67.1% / 94.0% / 70.0%** (`508.2 / 481.0` agg tok/s).
  - **Max-context multi-needle (10 planted + 1 unplanted) & KL/PPL:** `hy4-flash` 10/10 + 1/1 @ 1,014K (`21.45 tok/s`), `inkling-2-mini` 10/10 + 1/1 @ 1,014K (`10.68 tok/s`, KL `1.11e-3`), `qwen38-ud-iq3_xxs` 10/10 + 1/1 @ 508K (`36.45 tok/s`, YaRN PPL `2.0278`), `osmos-evo-inkling` 10/10 + 1/1 @ 511K (`12.61 tok/s`, KL `0.1959`), `osmos1.7b` 9/10 + 1/1 @ 250K (`3,776` prefill / `83.70 tok/s` decode, KL `0.00034`), `osmos-evo-1017` 7/10 + 1/1 @ 1,013K under `effort=high` (`20.80 tok/s`, PPL `1.8758`; controlled diagnostics confirmed zero engine/KV/drafter bugs — `plain == drafted`, `ud-iq2_xxs` 10/10 at 14.6K & 59.8K, `osmos-evo-1017` 10/10 at 14.6K & 59.8K under shipped `effort=max`, 40/40 `LIST_ALL`, and 4/4 pushback).
- **Verification:** **47/47** host tests (`make tests`), ASan/LSan/UBSan (`make asan`), TSan (`make tsan`), **111/111** API tests (`make api-test`), **80/80** installer tests (`test_install.py`), **119/119** GPU tests (`make NPU=0 gpu-tests`, including **101/101** `test_attn_core_gpu`), live `NPU=1` XDNA 2 tests (Qwen/LFM3/DS4), **9/9** `session_bench.py --fast` replays + post-kernel Inkling Mini (greedy + sampled) & Small (`q8/q5` 8/8 `0` diffs; `512K q8/q8` 8/8 `drafted == plain`), and 4×8 `agent_bench.py` on `inkling-2-mini` (**32/32** turns bit-exact vs `0.21.0`, 28/28 in-place, `151.1 s` wall).

## [0.21.1]: Inkling-2-Mini DFlash2 drafter, `GET /metrics` Prometheus exposition & loop/KV-eviction observability

Integrates `incoai/Inkling-2-Mini-DFlash2` onto Inkling-2's engine (`osmos_ink2`, opt-in via `--dspark` / `"drafter"`) with 100% bit-exact answers (`drafted == plain`), adds a read-only `GET /metrics` Prometheus text endpoint to `osmos-api` ([#85](https://github.com/mrsirg97-rgb/libosmos/issues/85)), and closes the loop-detection and KV-slot eviction observability gaps across all 6 model families ([#47](https://github.com/mrsirg97-rgb/libosmos/issues/47)). Zero regressions on existing packs.

- **Inkling-2-Mini DFlash2 speculative drafter (`tools/convert/dflash2_gguf.py`, `src/q4x/`, `kernels/q4x_dflash.hip`, `src/ink2/hip_ink2_dflash.c`, `src/run/hip_engine_ink2.c`):**
  - Extended `tools/convert/dflash2_gguf.py` with `--name` and optional `dflash2.final_logit_softcapping` / `dflash2.selector_softcap_mode` metadata; converts `incoai/Inkling-2-Mini-DFlash2` (`model.safetensors`, 81 BF16 tensors) into a `0.53 GB` `Q8_0` GGUF.
  - Extended `Q4xDflashGeometry` / `Q4xDflashTarget`, `q4x_df_softcap` + `q4x_df_select(..., post_softcap)` (`kernels/q4x_dflash.hip`), and `hip_dflash_core.c` for unpadded `valid_vocab` (`200058` vs padded `201024`), post-final-norm last tap (`final_tap`), and `before_correction` / `after_correction` logit softcapping (`30.0`) with calibrated confidence scores.
  - Wired DFlash2 onto `Ink2Forward` (`Ink2Options.dflash`, mutually exclusive with `mtp`) with isolated f16 staging and overflow flags, Ink2's `embed_norm` on anchor and mask embeddings, padded-to-valid head slicing, and automatic `dflash2` GGUF detection in `osmos_ink2` (`--dspark` / `osmos.json` `"drafter"`).
  - **Measured on `inkling-2-mini` (`performance` profile, bit-exact `drafted == plain`):**
    - GSM8K + HumanEval + MT-Bench (`T=1.0`, `seed=42`, identical 739 tokens): **52.6 tok/s** vs DSpark MTP `45.7 tok/s` (**+15.1%**; GSM8K **67.3** vs `58.8`, HumanEval **61.6** vs `51.5`, MT-Bench **39.3** vs `34.8`; **3.21** vs `2.55 tok/round`, draft pass `7.73 ms` vs `7.49 ms`).
    - `session_bench.py --fast --sampled` (`max_context = 1M`): **8/8 bit-exact vs `0.18.0` baseline**, median decode **81.7 tok/s** (MTP `81.6`), wall **28.9 s** (MTP `29.2 s`), GPU memory **27,256 MiB** vs MTP `31,136 MiB` (**-3.9 GiB** per sequence at 1M context, because all 5 DFlash2 layers cap rings at `2,080` rows = `81 MiB` vs MTP's full-context layer-2 K/V ring = `4,096 MiB`; at `4K` context in `test_engine_ledger_gpu`, footprints match closely: built **21,502** vs `21,462 MiB`, two sequences **23,918** vs `23,766 MiB`).
    - `decode_bench.py` (`S=1,2,4,8` greedy, bit-exact): `35.3 / 46.9 / 59.7 / 66.7 tok/s` (DFlash2 runs single-sequence per draft pass via `engine_draft_each`, as on Qwen3.8; DSpark MTP remains batched for multi-lane `S=8`).
- **`GET /metrics` Prometheus exposition in `osmos-api` ([#85](https://github.com/mrsirg97-rgb/libosmos/issues/85), requested and designed with [@aic0d3r](https://github.com/aic0d3r); `tools/api/api.h`, `tools/api/engine.c`, `tools/api/metrics.c`, `tools/api/main.c`):**
  - Exposes `text/plain; version=0.0.4; charset=utf-8` using vLLM-compatible metric names (`vllm:request_prefill_kv_computed_tokens_sum`, `vllm:request_prefill_time_seconds_sum`, `vllm:request_generation_tokens_sum`, `vllm:request_decode_time_seconds_sum`, `vllm:prompt_tokens_cached_total`, `vllm:request_success_total{model_name,finished_reason="stop|length|cancel|error"}`, `vllm:num_requests_running`) plus `osmos_prompt_reuse_total{model_name,via}` and `osmos_loop_stuck_total{model_name}`, built directly from `PP` and `DONE` lines already parsed by `tools/api/engine.c` (no `osmos-serve` protocol break).
  - Lifetime counters accumulate once under `Engine.mu` when a run ends, tracking computed tokens reported by `PP` so requests cancelled while queued do not inflate prefill counters; serves `200` while loading (zeros), refuses non-GET (`405`), and inherits the existing `Origin` and loopback `Host` security checks (`403`).
- **Generalized loop detection & KV-slot / full-prefill observability across all families ([#47](https://github.com/mrsirg97-rgb/libosmos/issues/47), reported and traced by [@ucotman](https://github.com/ucotman); `tools/api/{loop.h,loop.c,chat.c,reply.c,http.c}`, `include/osmos/serve/slots.h`, `src/serve/slots.c`, `tools/serve/conv.c`):**
  - **Assistant-text & turn-batch loops:** added `assistant_repeats` (consecutive trailing assistant turns with identical normalized non-empty `content` and, for turns with `tool_calls`, the same calls or the same results - the #47 shape, one text before new arguments and the same error, counts; one preamble before calls that each return something new does not; `stuck` at `>= 3`), upgraded `unchanged_repeats` to compare whole multi-call assistant turns `(calls[], results[])` as a unit alongside single-call runs, and removed dead `LOOP_REPEATS`.
  - **Cross-request frozen prompts:** added a bounded 16-entry FNV-1a ring (`Api.seen`) tracking multi-turn prompt retries that would get the same answer again (`prompt_repeats`, `stuck` at `>= 3`; the token ids, and when sampled the temperature, `top_p`, `top_k` and seed - so regenerations, best-of-N and seedless sampled retries are not loops; ignores single-turn prompts with no assistant turn). Both new fields appear in `osmos.loop` and `x-osmos-loop`, and `stuck=1` is logged to `stderr` and counted in `osmos_loop_stuck_total` (strictly observational).
  - **KV-slot eviction & re-prefill visibility:** added `slots_evictions()` (`src/serve/slots.c`: every kept conversation dropped for room or lost to a failed folder write, including `slots_room`'s with no slots folder), `NOTE slots: evicted ...` and `NOTE conv: full prefill (prev_held, common, prompt_pt, user_pt, slots)` diagnostics (`tools/serve/conv.c`), `osmos.prompt: {via, reused, prompt_tokens, computed}` on all chat JSON responses (`x-osmos-prompt` header on non-streaming), and SSE `: osmos-prefill via=... reused=... done=... total=... ms=...` comments on multi-chunk prefills (preserving `: keep-alive` and clean single-chunk SSE streams).
- **Tests:** expanded `tests/test_q4x_dflash.c`, `tests/test_slots.c`, `tests/gpu/test_q4x_dflash_ops_gpu.hip`, `tests/gpu/test_engine_ledger_gpu.hip`, and `tests/api/test_api.py` (`Metrics`, `LoopAndPrefill`), and added `tests/gpu/test_ink2_dflash_gpu.hip` (mutual exclusion, seed/load invariants, greedy/sampled `T=1.0` and `S=2` bit-exactness).

## [0.21.0]: bit-exact single-stream speedups & XDNA 2 NPU redesign

Accelerates single-stream (`S=1`) prefill and decode across every shipped pack with **100% bit-exact answers** (`diff: ok` vs `0.20.1`), and redesigns `--npu` for AMD XDNA 2 with strict split/batch/repeat determinism, 2 MiB THP host slots, 1.9–3.3x faster Qwen IRON kernels, a 0-ULP bit-exact `Q8_0` proof, and dense `Q8_0` prompt offload on `osmos1.7b`.

- **Measured single-stream gains (`session_bench.py --fast`, shipped mode, `performance` profile; `0.20.1 -> 0.21.0`, all 6 packs 8/8 `diff: ok` bit-for-bit):**
  - **`osmos1.7b` (sampled):** prompt `5,368 ->` **5,649 tok/s (+5.2%)**, median decode `77.1 ->` **92.3 tok/s (+19.8%)**, wall `11.3 ->` **10.0 s (-11.4%)**.
  - **`osmos-evo-inkling` (drafted, sampled):** prompt `344 ->` **378 tok/s (+9.7%)**, median decode `28.6 ->` **35.9 tok/s (+25.4%)**, wall `95.0 ->` **84.9 s (-10.6%)**.
  - **`hy4-flash` (drafted, greedy):** prompt `498 ->` **554 tok/s (+11.2%)**, median decode `35.1 ->` **35.7 tok/s (+1.9%)**, wall `46.1 ->` **41.8 s (-9.4%)**.
  - **`osmos-evo-1017` (drafted, sampled):** prompt `205 ->` **241 tok/s (+17.4%)**, median decode `41.1 ->` **41.7 tok/s (+1.6%)**, wall `77.2 ->` **72.0 s (-6.8%)**.
  - **`inkling-2-mini` (drafted, sampled):** prompt `1,291 ->` **1,393 tok/s (+7.9%)**, median decode `79.1 ->` **81.6 tok/s (+3.2%)**, wall `29.7 ->` **28.3 s (-4.5%)**.
  - **`qwen38-ud-iq3_xxs` (drafted, greedy):** prompt `868 ->` **914 tok/s (+5.2%)**, median decode `67.6 ->` **68.8 tok/s (+1.8%)**, wall `28.0 ->` **27.3 s (-2.5%)**.
- **Single-stream kernel & runtime optimizations (zero bit drift):**
  - **Multi-block GPU sampling (`kernels/ops.hip`, `src/run/hip_engine.c`, `tools/serve/`):** split-reduction `ops_sample` + batched `ops_sample_batch()` (one launch + one sync for drafted verify blocks; verified bit-exact in `test_sample_gpu`). Greedy, `top_k` and `top_p: 1` draws are the bits of `0.20.1`'s; `top_p < 1` on a vocabulary past 4,096 now cuts on fixed-point mass (`2^-40` steps) instead of a float bisection, so a token at the nucleus' edge can differ from `0.20.1`'s for the same seed - still deterministic, drafted == plain (every shipped pack's default is `top_p: 1`).
  - **Attention & fused GEMM epilogues:** halved prompt stage `ST` 4 -> 2, Wave32 half-split `Q` fragments via `ds_bpermute` (`kQHalf`), and per-wave LDS relative-bias caching (`kRelLds`) in `kernels/attn_core_kernel.h`; fused `ops_rms_add_rms_x16`, `ops_rms_x16_ctrl_many`, and `ops_swiglu_x16_rows` (`test_fuse_gpu`); tuned `mm.hip` / `q8.h` (`test_mm_gpu`).
  - **Per-family hot paths:** parallel CPU `lsa_block()` closing in `src/lsa/hip_lsa_close.c`; fused Hy4 `hy4_rms_hc_post`, `hy4_head_meta`, `hy4_scatter_f32`, and multi-block `hy4_dfly_pick_fast`; multi-block `q4x_top_fast` and `q4x_df_rope_from`; Ink2 loop-control fusion and `gpu_stream_wait` spin-wait (`src/run/hip_gpu.c`); streamlined DS4 draft round overlap.
- **AMD XDNA 2 NPU redesign (`--npu`, `spikes/npu/RESEARCH.md`):**
  - **2 MiB THP & zero-churn async XRT driver (`src/mem/hip_host_slots.c`, `src/npu/npu_xrt.cpp`):** 2 MiB-aligned `mmap` + `MADV_HUGEPAGE` + `MADV_POPULATE_WRITE` for host expert slots >= 2 MiB under `--npu` (512x fewer IOMMU walks; without `--npu` the slots stay plain 4 KiB pages, as `0.20.1`); pre-allocated `a_sub` sub-BOs, async `npu_submit`/`npu_wait`, and suballocated (`off != 0`) ROCm dma-buf export support at any `--max-tokens`.
  - **IRON kernel upgrades (`spikes/npu/fused/`):** `aie::rounding_mode::conv_even` across all kernels (-35% RMSE, -34x bias); 8-col single-pass `SPLIT_MATS` Qwen gate+up with compact 2 KiB `iq3xxs_grid4.h` (`iq3xxs` `573 -> 301 us` / **1.90x**, `iq4nl-down` `403 -> 123 us` / **3.28x**).
  - **Strict NPU determinism (DS4 & Q4x):** static Bresenham expert ownership `npu_owns_expert(e, E, share)` + safe registered tail staging (`npu_copy_tail`) guarantee **0 differing bits** across repeatability, arbitrary prompt splits, and concurrent `S=2` batching (stamped `"NPU2"` identity). Added `2x` skew headroom (`DS4_NPU_MAX_BATCH = 192`) eliminating DS4 overflow stalls. Live 8K prompts: `osmos-evo-1017` `630 ->` **646 tok/s** (+2.5%, `OSMOS_NPU_SHARE_DS = 0.08f`); `qwen38-ud-iq3_xxs` `938.1 ->` **947.0 tok/s** (+1.0%, `OSMOS_NPU_SHARE_QWEN = 0.06f`).
  - **Dense `Q8_0 -> BFP16` offload on `osmos1.7b` (`q8-dense-gu/`, `src/lfm3/`, `src/run/hip_engine_lfm3.c`, `tools/npu/build.sh`, `tools/install/packs.json`):** 8-col `SPLIT_MATS` (`NR=32, PASSES=2, M=256`) computes `[0, 1024)` FFN gate+up with direct strided `ROWMAJOR` drain and non-blocking `f->npu_st` pack overlap. Live 8K prompts: `7,038 ->` **7,118 tok/s** mean (peak **7,163.8 tok/s**, +1.1–2.7%), 2,047-token `dPPL = +0.0262%` / `mean KL = 0.000122` / 64/64 identical greedy tokens, and **0 differing bits** across splits, batching, and `max_tokens=128`. Documented 0-ULP bit-exact `Q8_0` hardware proof (`0 / 262,144` bits) and GPU `mm_f16` roofline trade-off in `spikes/npu/RESEARCH.md`. Updated `packs.json` `npu-ds`, `npu-qwen`, and new `npu-lfm3` (wired to `osmos1.7b`) to the `v0.21.0` kernel tarballs.
- **Full deterministic benchmark sweep (`v0.21.0`, `performance` profile; 0 hash diffs vs `v0.20.0` / `v0.18.0` baselines):**
  - **`decode_bench.py` (8 packs, 2K prompt / 128 decode, bit-exact):** `osmos1.7b` plain **101.0 → 544.6** (S=1 up from 95.2), `qwen38-ud-iq3_xxs` drafted **40.1 → 109.6** (was 39.7 → 106.7), `inkling-2-mini` drafted **35.7 → 98.6** (`liberated` **103.3**, `liberated-s` **99.2**), `hy4-flash` drafted **54.0** (was 52.5), `osmos-evo-1017` drafted **26.5 → 63.5**, `osmos-evo-inkling` (S=1→4) drafted **16.1 → 32.4** (was 15.4 → 30.6).
  - **`throughput_bench.py` (6 packs, 1–8 streams, fresh/in-place/SSD-slot, bit-exact):** `osmos1.7b` **96.2 / 171.7 / 272.5 / 361.3** (S=8 wall `49.8 → 47.5 s`), `qwen38-ud-iq3_xxs` drafted **76.1 / 64.8 / 72.3 / 75.7** (S=4 `63.5 → 72.3`, S=8 `70.6 → 75.7`), `inkling-2-mini` drafted **37.6 / 39.4 / 52.5 / 57.4** (plain S=8 `50.9 → 52.4`), `hy4-flash` drafted **29.4 / 31.4 / 32.8 / 35.4** (S=8 wall `350.7 → 329.1 s`), `osmos-evo-inkling` drafted **22.5 / 22.3 / 18.6** (S=1 `19.5 → 22.5`, S=2 `20.6 → 22.3`).
  - **`agent_bench.py` (4×8 agents, 32/32 turns answered, 28/28 in-place):** `osmos1.7b` **75.5 s** (was 78.2 s), `inkling-2-mini` **151.4 s** (was 162.2 s, -6.7%), `qwen38-ud-iq3_xxs` **181.2 s**, `hy4-flash` **359.0 s** (was 383.1 s, -6.3%), `osmos-evo-1017` **453.7 s** (106.3 GiB budget; p50 TTFT `8.25 → 7.85 s`).
  - **`session_bench.py --fast` (9 replays: 6 greedy + 3 sampled, 72/72 steps):** all 9 replays pass **8/8 parsed, 0 loops, drafted == plain == `0.18.0` baseline bit-for-bit**.
- **Investigated `inkling-2-mini` high-effort looping report:** audited `chat_ink2.c` (`Thinking effort level: 0.2/0.7/0.9/0.99`, byte-exact vs `transformers`), `request.c`/`answer.c`/`ops_sample`, and `kv_q8` fidelity (`KL 1.1e-3`, 64/64 top-1 vs `llama.cpp` F16 KV in `test_ink2_loop_gpu`), and ran live PR-review + spike-test prompts on `inkling-2-mini` at shipped defaults (`temperature: 1.0`, `kv_q8: true`, `int8: false`) across `low` (3/3 seeds, 1.7K–2.2K tok), `medium` (5.7K tok), `high` (up to 12K tok), and a 2-turn ~9K-context diff with prefix reuse. Unable to reproduce degenerate loops at pack defaults (though `high` effort naturally thinks for ~9K–10K tokens before answering, and client overrides such as `"temperature": 0` or truncated `max_tokens` / dropped `reasoning_content` can make Inkling-2-Mini loop-prone). Users who hit a reproducible loop are encouraged to open a GitHub issue with the request payload and `osmos-api` log.
- **Tests & verification:** added `tests/gpu/test_npu_live_gpu.hip` (2 MiB THP, live XDNA 2 async driver, Q4x & LFM3 E2E determinism, suballocated dmabuf, zero ledger leaks) and expanded `test_npu_pack_gpu`, `test_sample_gpu`, `test_fuse_gpu`, and `test_mm_gpu`. Full verification: all host tests, ASan/UBSan/LSan, TSan, 103/103 API tests, 80/80 installer tests, 118/118 GPU tests (`NPU=0`), live `NPU=1` E2E determinism + ledger tests on `gfx1151` + XDNA 2, and all 3 `tools/npu/build.sh` kernel sets (`ds`, `qwen`, `lfm3`).

## [0.20.1]: liberated Inkling-2-Mini packs & upstream `inkling2_loop` support

Adds two new packs for `mrsirg97-rgb/inkling-2-mini-liberated-s3bo2a10` (both using 1M context, `--kv-q8`, `temperature: 1.0`, `int8: false`, and the base `ink2-mini-mtp-q8.gguf` DSpark drafter) and full engine/API support for upstream llama.cpp's `inkling2_loop` GGUF dialect. Zero regressions on existing packs.

- **New packs (`tools/install/packs.json`):**
  - **`inkling-2-mini-liberated`** (`rig` id `inkling-2-mini-liberated`, alias `mini-lib`, `gpu_gib: 10`): native `NVFP4 / MXFP8` experts and `BF16` dense weights converted bit-exact via `tools/convert/ink2_ref_gguf.py` (`--check 0,6,19,20,23`: 0 differing values; 8.63 GiB smallest build, 20.46 GiB full resident). Measured (`performance` profile): `decode_bench.py` 2K plain **28.7 / 64.7 / 85.8 tok/s** (2.99x) and drafted **33.7 / 80.0 / 102.9 tok/s** (3.05x, 66–81% MTP acceptance, 0 hash diffs across S=1/4/8 and drafted == plain); `agent_bench.py --fast --plain` 12/12 turns drafted == plain bit-for-bit (13.3 s wall).
  - **`inkling-2-mini-liberated-s`** (`rig` id `inkling-2-mini-liberated-s`, alias `mini-lib-s`, `gpu_gib: 7`): `Q2_0-hybrid` (`Q2_0` outer layers 0–5 & 18–23, `NVFP4` looped core layers 6–17, `Q8_0` dense/embed/head; 12.15 GB file, 5.99 GiB smallest build, 14.10 GiB full resident). Measured (`performance` profile): `decode_bench.py` 2K plain **35.4 / 63.7 / 84.1 tok/s** and drafted **41.0 / 74.1 / 96.4 tok/s** (70–77% MTP acceptance, 0 hash diffs across S=1/4/8 and drafted == plain); `throughput_bench.py` drafted clean decode **46.5** (S=1) / **57.0 tok/s** (S=4), in-place first token p50 **2.14 s** (S=1); `agent_bench.py --fast --plain` 12/12 turns drafted == plain bit-for-bit (**11.7 s** wall).
  - **`int8` A/B on `Q2_0-hybrid`:** while `int8` on led pure 128-token `decode_bench.py` (44.5 / 77.2 / 105.6 vs 41.0 / 74.1 / 96.4 drafted), `int8: false` (`--no-int8`) won on realistic multi-turn workloads (`throughput_bench.py` S=1 **46.5 vs 45.9**, S=4 **57.0 vs 54.3 tok/s**; in-place TTFT **2.14 vs 2.62 s**; MTP acceptance 58%/65% vs 56%/62%; `agent_bench.py --fast` **11.7 vs 13.1 s**) and avoids `reads apart` answer re-reads and extra int8 activation quantization noise on top of `Q2_0`.
- **Upstream `inkling2_loop` GGUF dialect & `attn_rel_bias.weight` fix:**
  - Added `INK2_KEYS_UPSTREAM_LOOP` in `include/osmos/ink2/weights.h`, `src/ink2/geo.c`, `src/ink2/weights.c`, and `src/ink2/hip_ink2_resident.c` (physical `block_count`, `loop.{count,start,end,gate_rank,varying}` with variable loops refused fail-closed, per-layer `blk.L.loop_msg_query.weight` and `loop_{q,k,v,ffn}_ctrl_{down,gain,forget}.weight`), dispatched `inkling2_loop` in `src/run/hip_engine.c`, and registered `inkling2_loop` on Inkling's chat dialect in `tools/api/dialect.c`.
  - Fixed latent missing transpose of upstream `attn_rel_bias.weight` (`[extent, d_rel]` -> `[d_rel, extent]`) in `src/ink2/hip_ink2_resident.c` (`up_rel_proj()`, verified `maxdiff = 0` against reference).
- **Tests:** expanded `tests/test_ink2_mini_weights.c` (upstream `inkling2_loop` geometry, fused `Q2_0`/`NVFP4` layers, and 9 fail-closed mutation checks), `tests/api/test_api.py` (`InklingLoopApi`), and `tools/install/test_install.py` (pack set, `gpu_gib`, sampling, files, `rig` ids & unique aliases).

## [0.20.0]: multi-lane throughput — batched decode, batched drafters, and bit-exact multi-stream scaling

Every pack's answers are unchanged, bit for bit: across 1, 2, 4, and 8 concurrent streams, plain and drafted match each
other and the 0.19.0 baselines with 0 hash diffs (`throughput_bench.py` and `decode_bench.py`), and all 9 recorded
agent session replays (`session_bench.py --fast`, 6 greedy + 3 sampled, 72/72 steps) match 0.18.0's baselines and
drafted == plain bit for bit. Zero single-stream regressions — every drafted pack is faster at 1 stream as well.

- **Measured performance** (`performance` profile; 1-8 stream clean decode and 4×8 agents vs 0.19.0 / pre-change baseline):
  - **Multi-stream throughput (`throughput_bench.py`, clean decode tok/s, 1 / 2 / 4 / 8 streams; baseline in parentheses):**
    - `osmos1.7b` (plain): 90.1 / 160.6 / 257.6 / **343.5** (89.0 / 139.9 / 197.3 / 238.8, **+43.9%** at S=8; wall 64.6 -> **49.8 s**, -22.9%).
    - `inkling-2-mini`: drafted 36.8 / 40.0 / 52.4 / **57.0** (36.0 / 36.9 / 43.2 / 44.6, **+28.0%** at S=8; wall 218.3 -> **171.8 s**, -21.3%); plain 28.4 / 32.7 / 44.0 / **50.9** (27.9 / 30.5 / 39.4 / 45.0, **+13.1%**).
    - `hy4-flash`: drafted 28.7 / 30.3 / 31.5 / **35.1** (27.1 / 27.6 / 26.0 / 29.4, **+19.5%** at S=8, **+21.3%** at S=4, **+5.9%** at S=1; wall 393.0 -> **350.7 s**); plain 18.0 / 20.7 / 20.8 / **29.6** (17.6 / 19.7 / 19.6 / 25.9, **+14.0%**).
    - `qwen38-ud-iq3_xxs`: drafted 75.9 / 67.6 / 63.5 / **70.6** (75.8 / 63.8 / 65.7 / 64.7, **+9.2%** at S=8; wall 187.0 -> **178.6 s**); plain 30.4 / 32.9 / 41.4 / **56.9** (30.2 / 33.6 / 40.6 / 51.9, **+9.7%**).
    - `osmos-evo-1017`: drafted 33.2 / 37.9 / 36.0 / **34.6** (32.5 / 33.6 / 33.3 / 32.1, **+12.7%** at S=2, **+8.0%** at S=8); plain 18.3 / 24.3 / 29.6 / **36.4** (18.7 / 23.6 / 29.5 / 34.6, **+5.2%**).
    - `osmos-evo-inkling` (1 / 2 / 4 streams): drafted 19.5 (warm) / **20.6** / 18.7 (19.3 / 19.5 / 18.8, **+5.5%** at S=2); plain 16.0 / 15.7 / **16.6** (15.5 / 14.6 / 15.1, **+10.2%** at S=4).
  - **Pure 2K decode scaling (`decode_bench.py`, 2K prompt / 128 decode, S=1 -> S=8; Small S=1 -> S=4):**
    - `osmos1.7b` plain **95.2 -> 543.8 tok/s (5.71x)**; `qwen38-ud-iq3_xxs` plain 30.0 -> **96.5 (3.22x)**, drafted 39.7 -> **106.7 (2.69x)**; `inkling-2-mini` plain 28.6 -> **81.2 (2.84x)**, drafted 34.7 -> **96.0 (2.77x)**; `osmos-evo-1017` plain 17.3 -> **62.0 (3.58x)**, drafted 27.4 -> **64.7 (2.37x)**; `hy4-flash` plain 14.1 -> **47.4**, drafted 18.5 -> **52.5**; `osmos-evo-inkling` (S=1 -> S=4) plain 12.5 -> **26.4 (2.11x)**, drafted 15.4 -> **30.6 (1.99x)**.
  - **Agents (4 at once, 8 turns; vs 0.19.0):** `osmos1.7b` **78.2 s** (88.6 s, **-11.7%**; turn done p50 6.5 vs 8.1 s), `inkling-2-mini` **162.2 s** (201.4 s, **-19.5%**; turn done p50 10.2 vs 18.4 s), `qwen38-ud-iq3_xxs` **178.0 s** (187.7 s, **-5.2%**; turn done p50 9.7 vs 19.0 s), `hy4-flash` **383.1 s** (418.7 s, **-8.5%**; turn done p50 37.3 vs 44.4 s), `osmos-evo-1017` 433.7 s at 109.2 GiB budget (426.0 s at 110.4 GiB; turn done p95 83.9 vs 84.1 s).
- **Multi-lane plain decode and shared kernels:**
  - **Unified int8 MoE decode (`kernels/q8.h`, `kernels/q8.hip`, `src/model/moe_route.c`):** every MoE family decodes through one shared int8 path at any batch size (no threshold switch to f16 that alters bits). Pipelined `q8.h` input loads and width-tuned `osmos_waves_per_eu` occupancy (`kGroupWaves`, `kGateUpWaves`, guarded behind `#if defined(__HIP__)` in `kernels/port.h` for CUDA portability) cut Q4x register spills from 842 to 20.
  - **Multi-run attention and matvec (`kernels/attn_core*.h`, `kernels/mv.h`, `kernels/mv.hip`):** added `attn_core_run_many()` across heads, MLA, latent, Q35, draft, and Ink2 split kernels (with zero-spill `fa_split_many_kernel`), plus `mv_run` multi-token `wide_kernel` for batches past 8 rows.
  - **Per-family batched multi-run ops:** batched LFM3 conv/RoPE/LSA (`kernels/lfm3.hip`, `kernels/lsa.hip`, `src/lfm3/hip_lfm3_step.c`); batched Q4x QK-norm/RoPE, DeltaNet recurrence, and QSA indexing (`kernels/q4x_*.hip`, `src/q4x/hip_q4x_layers.c`, `Q4X_SIDE_STEP` 16 -> 64); unified Hy4 MLA split/merge, Engram/indexer/residual ops (`kernels/hy4.hip`, `src/hy4/hip_hy4_layer.c`); DS4 multi-run latent attention and index scoring (`kernels/attn.hip`, `src/ds4/hip_ds4_attn.c`); Ink2 multi-sequence layer execution, batched convs, and batched projections (`kernels/ink2.hip`, `src/ink2/hip_ink2_step.c`, `src/ink2/hip_ink2_ctrl.c`).
- **Multi-lane batched drafting and deterministic draft budgeting:**
  - **One batched draft pass (`oseq_draft_all`):** Ink2, Hy4, and DS4 draft up to `N` active lanes in one batched forward (`src/run/hip_engine*.c`, `src/{ink2,hy4,ds4}/hip_*_draft.c`).
  - **Drafter WMMA and grouped MoE upgrades:** Ink2 `dmat()` now uses `ink2_mm_takes()` (fixing 7x redundant reads of Mini's 1.2 GB BF16 LM head, cutting 8-lane draft pass `43 -> 16.8 ms`) and batched Markov step kernels (`kernels/ink2_mtp.hip`); Hy4 DFly2's 5 Q8_0 layers run on `mm_tokens` with fused `q_a+kv_a` and `ffn_gate+ffn_up` (`-21.3%` at 8 lanes); DS4 DSpark's Q8_0 dense/LM head run on `mm_tokens`, `wo_a` on `mm_x16_attn` + `mm_group`, and 128 `IQ2_XS` routed experts on `route_tok` + `q8_experts`.
  - **Deterministic multi-lane draft policy (`include/osmos/run/draft.h`, `tools/serve/`):** added `osmos_whole()` and `osmos_round_tokens()` (unlocking full multi-lane verify budgets on resident Ink2 Mini and Q4x), `draft_rank_alloc()` (deterministic cumulative-confidence-ranked allocation across lanes, fail-closed on NaN/out-of-range), residency-aware `draft_lane_cum_min()` (S=1 untouched; multi-lane `0.30` resident, `0.55` / `0.70` SSD-streamed), and `--draft-max` / `--draft-cum` flags on `osmos-serve`.
- **Benchmarks and tests:**
  - Added `tools/serve/throughput_bench.py` (1/2/4/8-stream seeded multi-conversation scaling with cross-stream/mode hash checks) and `tools/serve/decode_bench.py` (fast 2K pure-decode scaling & bit-exactness check).
  - Added `--fast`, `--plain`, `--json`, and fail-closed `--against` to `tools/serve/agent_bench.py`, and `--fast` (8-step prefix-compatible regression preset) to `tools/serve/session_bench.py`.
  - Added `test_multi_runs_gpu`, `test_engine_draft_all_gpu`, `test_ink2_batch_gpu`, and expanded `test_draft` and `test_moe_route`. Full verification: all host tests, ASan/UBSan/LSan, TSan, 102/102 API tests, 80/80 installer tests, 117/117 GPU tests on `gfx1151`, 9/9 `session_bench.py --fast` replays, and 5/5 full 4×8 `agent_bench.py` runs.

## [0.19.0]: runtime audit — structural cleanup, correctness fixes, and hot-path optimizations

Every pack's answers are unchanged, token for token: all 6 packs match 0.18.2's speed-harness hashes (drafted == plain),
and all 9 recorded 122-step agent sessions (6 greedy + 3 sampled; 1,098/1,098 steps) match 0.18.0's baselines and
drafted == plain bit for bit.

- **Measured performance** (`performance` profile; prior README baseline in parentheses):
  - **Speed (~3K prompt; drafted code / prose; plain code / prose):** `qwen38-ud-iq3_xxs` 963 (954) prompt, **51.5 / 44.2** (51.1 / 43.8) drafted, 30.9 / 31.0 (30.7 / 30.7) plain; `osmos-evo-1017` **398** (377, +5.5%) prompt, **28.5 / 23.8** drafted, 18.6 / 19.1 plain; `hy4-flash` 480 prompt, **27.2 / 25.0** (27.0 / 24.8) drafted, **19.0 / 19.0** (18.8 / 18.8) plain; `inkling-2-mini` 1,254 prompt, **46.0 / 42.6** (45.9 / 42.4) drafted, 29.0 / 29.1 plain; `osmos1.7b` 5,706 prompt, **96.5 / 96.1** (95.3 / 95.4) plain; `osmos-evo-inkling` 370 prompt, 21.3 / 20.2 drafted, 16.3 / 17.2 plain.
  - **Recorded 122-step agent session** (`session_bench.py`, vs 0.18.0): `qwen38-ud-iq3_xxs` **60.4** / 29.0 (59.5 / 29.0) tok/s; `hy4-flash` **33.5** / 17.7 (33.0 / 17.7); `osmos-evo-inkling` **23.8** / 13.3 (17.7 / 13.7, +34.5% combining 0.18.1's overlapped reads + 0.19.0's cleanups); `inkling-2-mini` **49.7** / 22.5 sampled (49.6 / 22.4), 54.5 / 22.5 greedy; `osmos-evo-1017` 41.9 / 19.0 greedy, 35.3 / 19.0 sampled (~500 MiB leaner GPU memory); `osmos1.7b` 82.8 greedy, 71.0 sampled.
  - **Agents (4 at once, 8 turns; vs 0.18.0):** `osmos1.7b` **88.6 s** (92.0–93.3 s, -4.4%), `qwen38-ud-iq3_xxs` **187.7 s** (191.5–192.0 s, first-token p50 2.28 vs 2.7–2.8 s), `inkling-2-mini` **201.4 s** (204.5 s), `hy4-flash` **418.7 s** (428.3 s, -9.6 s on identical 7,292 tokens), `osmos-evo-1017` 426.0 s at 110.4 GiB budget (dense build 27.0 vs 28.2 GiB; first-token p50 6.19 vs 6.92 s, turn-done p95 84.1 vs 91.2 s).
  - **TTFT (later starts):** `hy4-flash` **15.5 s** (15.7), `inkling-2-mini` **3.9 s** (3.9), `osmos-evo-inkling` **19.3 s** (19.3), `osmos1.7b` **0.8 s** (0.8), `qwen38-ud-iq3_xxs` 14.7 s, `osmos-evo-1017` 21.0 s.
- **Shared runtime primitives:**
  - `osmos/run/draft.h` (`draft_accept`): NaN-safe speculative cutoff shared across all five drafters, plus Q4x MTP
    vocab-size validation and a single-sync pinned `OverflowFlag` read across all six families.
  - `osmos/mem/moe_stage.h` (`MoeStage`): shared compact async pinned routing-table staging replacing per-family
    staging in DS4, Ink2, Hy4, and streamed Q4x.
  - **Family parity:** Q4x gathers only kept LM-head rows into dead `b->ga` before projection; LFM3 defers trailing
    LSA `close_blocks` and respects `honor_prompt`; Q35 gains `LsaCloser`, batched block closing, dense bypass below
    `sparse_from`, YaRN bounds validation, and exact `q35_lsa_rollback`.
- **Correctness, concurrency, and memory safety:**
  - **API, serve, slots:** fixed `engine_run()` heap overflow, mutex races on `e->dead` / `e->in_fd` / `max_ctx`,
    `SO_RCVTIMEO` `EDOM` handling, NULL/empty answer buffers, `ctx_of()` overflow, `request_tools()` error propagation,
    speculative decode +1 over-generation at `max_ctx - 1`, `multi.c` duplicate `rid` and error handling,
    `conv_cancel_read()` stale prompt clearing, and content-hashed slot filenames in `slots_put.c`.
  - **Memory, CPU, NPU, model, text:** fixed `membrane_end` leaked holds, `pool.c` O(N) pinned scans / `now == 0`
    stale pass / dead-spare eviction order / `fstat` caching, `cpu/lane.c` quantization overflow, `cpu/q8.c`
    `pthread_once` init, DS4/Hy4 `rowstream_wait` and `tap_n`/`vocab_rows` checks, `gguf_int` type and bounds checks,
    `weights.c` overlay slice bounds, `arena.c`/`dspark_index.c` overflow guards, `EINTR`/short-read I/O loops,
    `npu_xrt.cpp` dmabuf leak and safe BO launch/wait, BPE stack fast-path and OOM propagation, `fit.c` bracket
    inversion guard, and `oseq_draft_all` error clearing.
  - **Model families and kernels:** fixed Q4x `q4x_kept_view` / `moe_side` stream race / `q4x_npu_take` error return /
    expert type checks / `pend_pos` validation; Ink2 reset/rollback/seed state and `ink2_moe_prep` bounds; Hy4 Q8_0
    type validation, F32 drafter weights, and error sync; LFM3/Q35 YaRN overflow and `lsa_closer_queue` error sync;
    `mv_fp4` alignment gate; `MXFP8` unaligned-safe loads; `attn_core` `FA(8,4)` and static LDS accounting; NaN-safe
    `order()`/`order_key()` in `attn.hip`/`hy4.hip` and `bf16_rn` in `mm_fp4.hip`; `ops_index_score_rows` FMA dispatch;
    `q8.h` `kSelAll` count guard; `round.h` non-finite `ue8m0_code`; wave-shuffle `route.hip` scan; and CUDA
    compatibility (`!osmos_cuda` guard, `hipDeviceAttributeMultiprocessorCount`, `__shfl_up`).
  - **Review follow-ups:** `slots_put` drops the new entry by name when a trim fails (not whatever was moved to the
    last index); `tokenizer_encode_shaped` refuses `raw()`'s out-of-memory `-1`; `q4x_npu_take` selects from a
    streamed layer's compact tables; DS4 `rest_entries` staging overflow refused, not read as no entries; a drafter's
    failure ends only the lanes drafted; Ink2 rollback keeps the drafter's context for cuts of a block or less
    (`mlast_ok` gates a draft until the next seed).
- **Wasted work and hot-path optimizations:**
  - **GPU kernels:** skip idle waves in `attn_core_heads.h`; halve `v_dot4` calls for zero-offset quant formats in
    `q8.h`; gate `select.h` `cand[]` gather on `bin_n <= kCandCap`; size sparse MLA `splits` by `sel_cap * pool`;
    early-exit `hy4` indexer counts/selection and `attn_core_q35.h` unused splits; drop 3 barriers in `moe_tiles.h` and
    a duplicate barrier in `attn_core_draft.h`; bisect `top_k` in raw logit space in `ops.hip` with one `expf` pass.
  - **Serving and engine:** stop draft sampling on the first mismatch; skip `oseq_draft_all` with 0 slack and
    `osmos_greedy` when all lanes sample; stream-local `ops_sample` without `hipDeviceSynchronize()`; direct host-state
    slot save via `oseq_mark_is_state()` without a GPU round-trip; read-only `tokenizer_has_special()` fast path in
    `osmos-api` to avoid deep JSON clones on clean requests.
  - **Model families and loading:** skip non-last DS4 LM head, zero-row `ops_hc_pre_rms`, unused prefill `MoeStage`
    tables, redundant compressor kernels, whole-resident `fwd_guess`, empty 64 MiB repack stage, and layer-0 guess
    routers, plus spin-wait in DS4 drafter rounds; hoist Hy4 MLA Q/RoPE out of the `runs` loop, pair `sh_gate` +
    `sh_up`, drop ~560 MB unused DFly2 `head8`, skip BF16 `output.weight` upload when Q8_0 head replaces it, lazily
    allocate `pin_logits`, free converted `f->dev` tensors, and size Engram scratch for one layer; trim Ink2 double
    `ops_rms_x16_many`, full-vocab logits copy, and padded drafter rows; trim Q4x `experts()` redundant launch, NPU
    down-pack size, MTP seed inject, unused PLE buffers, and padded DFlash rows; clamp the final `resident.c` arena to
    exact remaining bytes (saving ~1.2 GiB on DeepSeek dense builds); reserve `FIT_SLACK` in `experts_fit_now()` for
    `hipHostRegister` page-table overhead; keep one open shard fd during upload; single-pass Q8_0 LM head quantization
    via `q4x_kv_put(v=NULL)`.
- **Tests:** added `test_draft`, `test_moe_stage`, `test_slots`, plus regression coverage in `test_gguf`, `test_pool`,
  `test_fit`, and `test_resident`. Full verification: all host tests, ASan/UBSan/LSan, TSan, 102/102 API tests, 80/80
  installer tests, and 114/114 GPU tests on `gfx1151`.

## [0.18.2]: time to first token - a pack starts in one build

Every pack's answers are unchanged, token for token (hashed against 0.18.1's), drafted == plain for every pack;
decode and prompt speed the same, within noise (DeepSeek's drafted code: nine runs 24.2-28.9, median 28.4, the two slow
ones right after hours of load; 0.18.1's 28.5-29.0).

- **Time to first token** (performance profile, launch to a first request's first token, the rig rows' configs;
  a later start / a version's first, 0.18.1 in parentheses): `hy4-flash` 15.7 / 18.7 s (104.5),
  `qwen38-ud-iq3_xxs` 13.9 / 17.7 (75.0), `osmos-evo-inkling` 19.3 / 37.5 (38-55), `inkling-2-mini` 3.9 / 5.0
  (19.2), `osmos-evo-1017` 20.2 / 27.3 (28.8: ~15 s of it the first step's read of its experts), `osmos1.7b` 0.8
  (1.1).
- **A build that holds every expert ends the sizing.** `--budget auto` built the whole engine up to six times, each
  re-reading the experts from the SSD; Hy4, Qwen and Mini hold every expert, yet took the same build four or five
  more times.
- **The last start's budget first.** osmos-serve keeps what a sizing found beside the model (`.osmos-fit-<hash>`:
  the version, the model file and every flag), and a later start builds that budget alone, moved by the memory free
  now, checked against it as any build (`--no-fit-hint`: sizes from cold). The sizing's window is 512 MiB (the room's
  measure wobbled across 0.25 GiB: Small took up to six builds).
- **A load's CPU conversions over 16 threads** (`osmos/cpu/par.h`): BF16 -> F32 and Hy4's Q8_0 copies - its head
  2.6 -> 0.34 s, its DFly2 drafter 6.45 -> 2.1 s; each row as computed alone, the same bytes.
- **Tests:** `test_fit` (a whole-model build, the hint: cold, warm, the memory moved, the room's wobble; each case
  failing without its change), `test_par` (new); `test_q4x_headroom_gpu` sets its edge again once the memory
  settles (the gate's run found the edge wider than it set it, memory still coming free).
- **README:** a time-to-first-token table; the 0.15.0 three-questions table and repeated text dropped.

## [0.18.1]: Small drafted +31% / +18% (its reads under the GPU's work); osmos1.7b prompts +8%

Every pack's answers are unchanged, token for token (hashed against 0.18.0's), drafted == plain for every pack.

- **Speed** (performance profile, ~3K prompt / 256 tokens drafted code / prose / plain; 0.18.0's README in
  parentheses):
  - `osmos-evo-inkling` (Small): drafted 21.5 / 20.2 (16.4 / 17.1), plain 16.5 / 17.3 (15.9 / 16.7);
  - `osmos1.7b`: prompt 5,780 (5,362);
  - `qwen38-ud-iq3_xxs`, `hy4-flash`, `inkling-2-mini`, `osmos-evo-1017`: the same, within noise.
- **Small's experts' reads under the GPU's work.** A streamed decode (Small's 148 GB at a ~106 GiB budget) waited
  ~22% of its step on the experts not in memory (~21 reads of ~8 MB a step), the GPU idle. A decode's or a verify's
  int8 experts now run in two launches: those in memory at once, the cold ones after their reads, which run under
  the first. Its tables are sent compact (the int8 path sent a prompt-sized region every layer, ~85 MB a step).
- **LSA's closed blocks bucketed beside the GPU** (osmos1.7b): Ward's dots cached (4x faster a block, the same
  buckets), and a step that reads none of the blocks it closes buckets them on a thread, joined before the next step,
  a save, a load or a reset.
- **The router's tables by count.** A verify's tokens share experts (at 6 tokens ~57-63% of picks in an expert another
  token picked): route_tok sorts its tables by count and the int8 experts launch each range of counts at its own width,
  not the step's. A layer at 5-6 tokens: Hy4 -9 to -11%, Small resident at 8 -19%; served, the speed harness's verifies
  mostly 1-3 tokens: Hy4 +0.5%, Qwen +1%.
- **Tests:** `test_q8_experts_gpu` (new: the int8 experts by count, exact and each token alone, byte for byte);
  `test_lfm3_forward_gpu` runs its 2,048-id reference by default (its sparse read and YaRN sections had been skipped).
- **Tools:** `tools/bench/q8_verify_bench` (a family's routed experts at 1-8 tokens on the int8 lane; REPLAY= recorded
  picks, HOST=1 host-mapped pools).
- **Measured, not kept** (DESIGN.md "0.18.1"): Qwen's DFlash2 drafter against its MTP head (MTP faster at every
  floor, 0.1-0.7); DeepSeek's DFly2-B6 drafter (a new drafter family; a later release).

## [0.18.0]: int8 decode for every family's experts; one attention core; Small +13-27%, Hy4 +8-23%

Mini's, DeepSeek's and osmos1.7b's answers are unchanged, token for token (hashed against 0.17.1's). Qwen's,
Hy4's and Small's change by decision: their decode's routed experts now run on int8 inputs (each pack's KL below).
Drafted == plain still holds for every pack, bit for bit.

- **Speed** (performance profile, ~3K prompt / 256 tokens drafted code / prose / plain; 0.17.x's README in
  parentheses):
  - `osmos-evo-inkling` (Small): drafted 16.4 / 17.1 (14.5 / 14.3), plain 15.9 / 16.7 (12.6 / 13.2);
  - `hy4-flash`: prompt 474 (408), drafted 26.9 / 24.8 (22.9 / 20.2), plain 18.8 (17.4);
  - `qwen38-ud-iq3_xxs`: drafted 50.8 / 43.6 (50.0 / 44.3), plain 30.8 / 30.9 (28.7 / 29.2);
  - `inkling-2-mini`, `osmos-evo-1017`, `osmos1.7b`: the same, within noise.
- **A recorded agent session** (`tools/serve/session_bench.py`, new: a real 122-step rig session replayed to ~108K
  tokens): every pack continued every step in its cache, parsed every answer, never looped, and drafted == plain on
  every step - greedy and at each pack's own sampling. Decode, drafted as shipped: Qwen 59.5, Mini 49.6 (sampled),
  DeepSeek 36.5 (sampled), Hy4 33.0, osmos1.7b 71.6 (sampled, no drafter); against this branch before int8 (that run
  at low-power: the packs whose bits did not change moved 1-11% by the profile alone), Qwen +23%, Hy4 +48%, Small +26%
  drafted / +52% plain; the cache's reuse token for token the same (Small's own answers, int8 now, read again: +5% of
  its prompt).
- **Agents** (4 at once, 8 turns): Hy4 514.6 -> 428.3 s (its answers, new bits, 26% fewer tokens: part of it),
  DeepSeek 434.3 -> 411.1, Mini 208.3 -> 204.5; osmos1.7b 90.8 -> 92.0-93.3 (its bits unchanged: noise). Qwen 185.2 ->
  191.5-192.0 (two runs): each turn's own answer, decoded on int8, read again from its prompt's point (reads apart:
  ~5,800 tokens a run), and its drafted prose slightly slower on int8 - its plain decode 7% faster.
- **int8 decode for the routed experts, every family's.** DeepSeek's int8 lane (each 32-value block of the input
  rounded to int8, the weights' codes against it by v_dot4) now takes 19 expert types and one driver runs them for
  any family: input rounded, gate + up + activation fused, hidden rounded, down. Only at a decode (a step of at most
  8 tokens, so every drafter's verify): prompts keep the matrix cores in f16. KL against f16 (4,096 wiki tokens):
  Small 0.0072 (top-1 96.9%, NLL unchanged), Qwen 0.0093 (98.0%), Hy4 0.123 (89.1%; its prompt path's own 0.118).
  Mini measured slower on int8 (its verify is bandwidth-bound) and stays f16: its pack's `"int8": false`
  (`osmos-serve --no-int8`). `OSMOS_Q8=0` turns it off engine-wide.
- **A family's prompt read is never int8**, whatever its size: a server re-read of a turn takes the prompt's path.
- **One attention core**: every family's attention (Inkling, Qwen, osmos1.7b, q35, Hy4's MLA, DeepSeek's latent,
  the drafters) is now `attn_core`'s, each family's bits as they were (docs/attention-core.md).
- **Hy4's Engram rows** are read 64 deep and a layer at a time under the GPU's work (cold prompts ~364 -> ~422
  tok/s at low-power); a verify's one-token experts launch on their own (drafted +14%).
- **Tools:** `tools/serve/session_bench.py` (a recorded agent session replayed step by step: cache reuse, parsing,
  no loops, drafted == plain); `tools/bench/ekld` (KL for any family through the engine interface); HY4_PROFILE,
  DS4_PROFILE.
- **Measured, not kept** (DESIGN.md "0.18.0"): int8 on the prompt's matrix cores (bit-exact, 0.19-0.74x f16);
  capped drafts for Mini; a trimmed verify for Small (its limit is its per-token experts, not the drafter).

## [0.17.1]: osmos1.7b v-r15 - a better model, in Q8_0: prompts as fast as before, decode ~96 tok/s, 256K

A one-pack release: osmos1.7b moves to its v-r15 training (recipe v-r15: one engineer's agent sessions replayed in
the model's own words and chosen by signal, fitted to 32K; trained against a Q4_0 KV cache). Every other pack's
answers are unchanged (hashed against 0.17.0's).

- **The model is better** (its card): the real-commit bench's mean score 0.202 -> 0.248, lower perplexity on all six
  held-out code sets and at 16K-48K, never a broken build or a false "done".
- **The pack is its Q8_0 file** (1.85 GB), with new LSA maps fitted to it, at a 256K context (the maps validated to
  262,144). Against its BF16 file here, Q8_0 decodes 71% faster and reads prompts 25-30% faster for a KL of 0.00038
  (wiki and code, 8,192 tokens each; top-1 99.0-99.2%, perplexity the same to three decimals). The BF16 file runs
  too.
- **Speed** (performance profile; v-r10 Q4_0 in parentheses): a ~3K prompt 5,419 tok/s (5,321), decode 96.2 / 95.6
  code / prose (126.6 / 124.0); 128K prompts 3,489-3,653 (3,591), 256K 3,332-3,443; decode after them 87-100 and
  84-90. The agents bench (4 agents x 8 turns): first token p50 0.81 s (0.88), turns 8.5 s (8.2) - prompts faster,
  decode slower, for the better model.
- **Long contexts:** a code placed at 10 / 50 / 90% of 32K, 128K and 256K prompts: 9 of 9 found. LSA against
  dense: the same next-token loss at 32K-256K. GPU memory at ready 5.6 GiB, the same after 256K prompts.
- **For contributors** (osmos1.7b's code; Mini's shapes and bits untouched):
  - its matrices take the matrix cores for BF16 (they had all gone to the matvec);
  - BF16's 2,048- and 7,680-column rows on mm's tile at 128 x 4 x 8, and 8 chunks in flight on the matvec's
    2,048-column rows (by those columns alone: DESIGN.md "0.17.1");
  - a Q8_0 tied embedding (its own table the head);
  - a decode step below LSA's sparse start reads dense, as a prompt's rows there do (decode +5%);
  - LSA's closed blocks bucketed a layer at a time (one wait, not one a block; the same buckets).
- **Removed** `.rocprofv3/`, a profiler's output committed by accident in 0.17.0.

## [0.17.0]: every pack measured against its ceiling; inkling-2-mini's prompts 6.4% faster; the same answers

Every pack's answers are unchanged, token for token (hashed against 0.16.0's, greedy and sampled). This release
measures where each pack's time goes against what this box can do, and takes the first shared fixes from that map.

- **inkling-2-mini reads prompts 6.4% faster** (a ~3K prompt 1,009-1,014 -> 1,076-1,077 tok/s at low-power, three rounds
  against 0.16.0), and decodes slightly faster (drafted +0.3%):
  - its prompt attention stages 64 keys per synchronization instead of 16 (a sliding-window layer -18%);
  - each layer's MoE preparation at decode is one GPU launch instead of three;
  - a prompt step's activations are converted to f16 once, by the kernel that produces them, instead of again for
    every matrix that reads them;
  - a looped layer's controls no longer write a copy nothing reads, and its attention preparation no longer
    launches 190,000 one-row blocks.
  - at the performance profile its ~3K prompt reads at 1,252 tok/s (0.16.0: 1,153), and in the agents bench (4
    agents x 8 turns, cached prompts) its first token comes 14% sooner (mean 5.70 -> 4.90 s) and its turns finish 7%
    sooner (20.39 -> 18.99 s).
- **osmos1.7b's prompts convert each activation to f16 once** for all the matrices that read it (q, k, v and the
  gate; the FFN's gate and up): 306 fewer passes a ~3K step. End to end it is within noise (3,770-3,796 ->
  3,772-3,813 tok/s at low-power, three rounds against 0.16.0).
- **Measured and written down** (DESIGN.md, docs/attention-core.md):
  - every pack's decode and prefill ceilings against what it measures; prefill is every pack's gap (32-53% of
    practical);
  - a prefill census of all six packs (where a ~3K prompt's time goes);
  - why the prompt attention can't get much faster under its prompt == decode contract (LDS traffic, not
    registers);
  - the design of a shared attention core;
  - what was tried and not kept: HIP graphs, an opt-in int4 prompt path (`--fast`: the top token changed on 18-25%
    of rows - not built), several fusions and attention restructures (the same bits, no faster).
- **For contributors:** `mm_tokens_x16` / `mm_x16_whole` (a matrix over a step's whole f16 activations), the router
  and the experts' tables as shared device code (`kernels/router.h`, `kernels/moe_tiles.h`).

## [0.16.0]: the engine consolidated - one contract a concept, every byte owned, a hardened server; the same answers

The same tokens as 0.15.2 on all six packs (every pack's answers hashed against 0.15.2's, greedy and sampled), and no
speed lost: every pack re-measured at the performance profile - decode level, the agents bench level or faster, and
inkling-2-mini reading a 3K prompt at ~1,150 tok/s (the README's tables are 0.16.0's). What
changed is how the engine is built: one shared implementation of each concept where each model family had its own
copy - the kind of copy two of 0.15's memory bugs lived in.

- **Every GPU byte is owned, counted and given back.** An engine's memory is one count (its ledger), made first and
  freed last; every buffer a model's build or a conversation makes is recorded and freed from that record, and a
  destroyed engine is checked to return every byte (a test counts each allocation on all seven model families).
  Found on the way: **inkling-2-mini leaked 11.3 MiB each time an engine was made**, fixed. A conversation restarted
  by osmos-serve no longer allocates (osmos-evo-inkling's server could exit on a restart when the slot store had
  taken the room), and a `--fill` that leaves the build nothing is refused rather than half-built.
- **`--budget` means one thing for every pack: the whole build's GPU memory.** DeepSeek's packs counted only their
  experts' pool, so `--budget 64` built more than 64 GiB; it is now a ceiling for all of them. `--budget auto`'s
  sizing could also creep along a flat stretch near the edge and settle 10-14 GiB below what fits; it now steps past
  it (at most ~1.6 GiB short in the sizing test's worst case).
- **Errors are loud and say what failed, once.** One error shape everywhere: a failure names its model family once,
  then its cause, and a message is never an earlier call's left over. The engine refuses, rather than ignores or
  half-applies: an option the model's family does not take (named), a token outside the vocabulary (in a step, a
  prompt or a draft), a pick from a row with NaN logits, a saved conversation of another format or holding a token
  outside the vocabulary.
- **osmos-api is harder to knock over.** A request body is capped at 8 MB (was 32), and parsing one can no longer
  build a ~2 GB tree from a body of tiny values. A request must arrive within its deadline (10 s, plus 1 s a MB):
  a client trickling a byte every few seconds is answered `408` instead of holding a connection for hours. A
  request field osmos does not take is refused by name instead of silently ignored (`store: true`, say). And
  `--allow-origin <origin>` (repeatable) lets a named web page call the server, with CORS and its preflight; every
  other browser origin is still refused.
- **osmos-serve reads its GEN lines strictly**: each number must be whole and in range - `GEN 12x`, a token id of
  `-5`, `1,,2` or `STOP 7x` are refused with `ERR` saying which value, where before each was read as a prefix.
- **Settings are flags and `osmos.json` keys, not environment variables.** Neither the engine nor the tools read the
  environment any more:
  - osmos-serve's kept conversations: `--no-slots`, `--slot-dir`, `--slot-cap`, `--slot-gb`, `--slot-ram-gb`,
    `--slot-min`, `--slot-days` (were `OSMOS_SLOT_KEEP` / `_DIR` / `_CAP` / `_GB` / `_RAM_GB` / `_MIN` / `_DAYS`);
    through osmos-api, a `"slots": {"keep": false, "dir": ..., ...}` object in `osmos.json`.
  - `--stats` / `"stats": true` (was `OSMOS_STATS`), osmos-api's `--keepalive-ms` (was `OSMOS_API_KEEPALIVE_MS`).
  - `--profile` / `"profile": true` (was `INK2_PROFILE`), `--rope-stages` / `"rope_stages"` (was
    `OSMOS_LFM3_STAGES`); the A/B knobs (`INK2_MEM`, `HY4_DFLY_HEAD8`, `Q35_HEAD` and others) are gone.
  
  **If you set any of these in a script, move it to the flag**: the variables are now ignored, so slots, for one,
  would stay on. Each flag is checked whole and in range; a bad one is refused before the model loads.
- **For contributors**: DeepSeek's forward lives in `src/ds4` and `include/osmos/ds4`, leaving `src/run` to the
  engine; every family names its files by role (`hip_<family>_make` / `_step` / `_seq` / `_draft`), and the largest
  files are split by responsibility. Comments keep what a reader needs at the line (invariants, units, layouts, bit
  rules, contracts); their release history and measurements are in DESIGN.md.

## [0.15.2]: two osmos-api denial-of-service fixes, each pack's default sampling measured, top_k, a sharper loop signal

- **Two denial-of-service fixes in osmos-api.** A request whose JSON had many keys in one object took time growing
  with the square of their count - a 1 MB body held a core for over a minute, the 32 MB limit for hours, and 16 at
  once every core; it is now linear (the same 1 MB in 0.14 s). And any web page open in a browser could send such
  requests, or prompts, to the local server - a page's `text/plain` POST to localhost needs no permission. Requests
  carrying an `Origin` header (a browser's) are now refused, and, bound to localhost (the default), so is a `Host`
  other than `localhost`, `127.0.0.1` or `[::1]` (DNS rebinding). API clients, curl and agents are unaffected.
- **Each pack's default is what measured best on this box.** Every pack was replayed on a real agent session that
  got stuck repeating one tool call (Inkling-2-Mini's, at two points: where the loop began, and four repeats in),
  greedy and at its release's own sampling (seeds 1-4). Greedy entered the loop on the Inkling models and kept an
  existing loop going on DeepSeek, where sampling did neither; Qwen3.8 and Hy4-flash did not enter it greedy and
  draft faster greedy. So: **DeepSeek's four packs now sample at temperature 1.0 / top_p 1.0, osmos-evo-inkling at
  1.0** (inkling-2-mini at 1.0 as before), **osmos1.7b at its card's 0.1 / top_k 50**, and Qwen3.8 and Hy4-flash stay
  greedy. A request's own `temperature` / `top_p` / `top_k` / `seed` override a pack's; an upgrade
  (`osmos_install.py --upgrade`) brings the new defaults unless you set your own.
- **`top_k`.** Requests (and a pack's `osmos.json`) take `top_k`: the k most likely tokens kept, ties with the k-th
  kept too, then `top_p` within them - Hugging Face's order. 0 or -1 keeps every token. A seed still reproduces an
  answer exactly, drafted or not.
- **The loop signal catches a stuck agent sooner.** `osmos.loop` / `x-osmos-loop` now count `unchanged-repeats`: the
  last tool call made again, in a row, after the same result. `stuck` is set at 2 of those (the stuck session above
  is flagged at its third repeat), or the same call 6 times in the last 16 whatever its results (3 before: polling a
  job looked like a loop). A call's arguments are compared with their keys sorted, so a reordered call is the same
  call.
- **Inkling-2-Small drafts faster**: its draft floor 0.9 -> 0.5, 11.8 / 11.5 -> 12.7 / 12.4 tok/s code / prose at
  low-power (13.7 -> 14.3 / 14.3 at performance), every token the same. Every other drafter's floor was swept again,
  greedy and sampled; each was already at its best.

## [0.15.1]: an upgrade takes a release's new pack settings

- **`--upgrade` now brings a pack's new default settings.** Each version reads its own frozen copy of a pack's config,
  and an upgrade made that copy from the pack's `osmos.json` as it was installed - so a setting a later release added
  never arrived. Most visibly, **inkling-2-mini installed before 0.14.0 and upgraded stayed greedy** (the release's
  temperature 1.0, the fix for its repeated tool calls, never reached it), and osmos1.7b's `preserve_thinking` (0.11.3)
  likewise. An upgrade now adds every setting the new version's pack gives that your config does not have; a key you
  set yourself (`"temperature": 0`) is kept. Upgrade to 0.15.1 (`osmos_install.py --upgrade`) to pick them up.

## [0.15.0]: a sizing that cannot run the machine out of memory, fewer launches, every pack measured again

- **Sizing fix (an out-of-memory at startup).** A streaming pack sizes its expert budget by building at a few budgets
  and stepping toward the room it must leave. A noisy reading of free RAM could make a step look nearly free, and the
  next one leap past the target: DeepSeek once stepped 98.99 -> 104.06 GiB and left the machine 2.79 GiB of RAM, and
  once ran it out - the kernel's OOM killer then took the user's whole session. A byte of budget now never counts as
  costing less than a byte of room, and the first, longest step assumes the units' padding, so every step lands short
  of the target. DeepSeek's five starts since: the same ~99 GiB budget, the RAM never under ~7.8 GiB.
- **Qwen streams where it cannot hold the whole model**, built through the library sized to the machine (a budget of
  0): its room check counted every expert, and refused, where its experts are streamed to fit the room. osmos-serve
  (which always passes a budget) was not affected. Its memory test no longer sets an edge within what the page cache
  moves.
- **Fewer launches on Inkling-2-Mini** (each a fusion with the same bits): a decode's three loop controls in one
  launch, their gates' f16 in one, the FFN control's down writing its own f16 (`mm_run_x16`) and its last step inside
  the router's norm (`ops_rms_x16_ctrl`), and a verify step's empty expert launches skipped: 1,755 -> ~1,467 launches
  a 3-row verify step, verify steps 1-2% faster, every token the same.
- **The tests now know every family that reads prompts and decode two ways.** DeepSeek, Hy4-flash and osmos1.7b go
  back to a prompt's end and read an earlier answer again, so the next answer is exactly a whole read's bits;
  osmos-serve now says so at start (`NOTE reads apart`), and the kept-conversation and parallel tests take it from
  there (they had known DeepSeek's alone).
- **Every pack measured again, one way** (README: Speed): prompt, code and prose, drafted and plain, Maya's three
  questions, and the agent bench, through osmos-api on each pack's own settings. Every answer the same bits as
  0.14.0's.
- `agent_bench.py` runs a pack without a drafter (osmos1.7b).

## [0.14.0]: sampling - temperature, top_p and seed - and inkling-2-mini sampled as released

- **Sampling.** osmos-api takes `temperature`, `top_p` and `seed` (OpenAI's names; no top-k), and a pack may set its
  own defaults in `osmos.json`. Until now osmos decoded greedily only, and a greedy model can fall into repeating
  itself: an agent session on inkling-2-mini made one identical tool call 100+ times. Replayed from that session's
  request, temperature 1.0 never repeated the call where greedy did.
- **inkling-2-mini is sampled at temperature 1.0**, its release's setting. Other packs stay greedy unless a request
  asks; `temperature: 0` is greedy exactly.
- **A seed reproduces an answer.** Each token is drawn from (seed, position) alone, so the same seed gives the same
  tokens with drafting on or off, at any batch. A request without a seed gets one, returned in `x-osmos-seed`.
- **Drafting gains less when sampling**: Mini's drafter is taken less often at temperature 1, so drafted decode is
  ~30 tok/s against ~51 greedy (plain ~27 either way; low-power). Drafted output stays exactly the plain output.
- **Inkling decode attention** at short context takes more of the GPU: a sliding layer 30% faster, Mini plain decode
  +3%, every token the same.

## [0.13.0]: every MoE family through the one membrane, every pack sized to the machine

A consolidation: what each family did its own way is one module each, and every expert path goes through the
membrane. Every model's output is 0.12.3's bit for bit (Small's logits hashes still 0.11.3's; Hy4-flash's, Qwen3.8's,
DeepSeek's and Mini's hashed against 0.12.3's runs), at every budget.

- **Hy4-flash and Qwen3.8 stream.** Both held every weight resident and refused a budget; their experts are now the
  membrane's, sized to the machine and streamed from the SSD past what fits. Their smallest builds: Hy4-flash 17 GiB
  (was ~98), Qwen3.8 40 GiB (was ~95). Resident they are as fast as before; on less memory, slower (Hy4-flash at 60 GiB
  ~10 tok/s decode, at 40 GiB ~8, against 15.8 resident, low-power). Qwen's NPU share needs every expert resident and
  says so.
- **Every pack runs on a smaller machine.** Each engine sizes itself (osmos-serve's `--budget auto`, 8 GB of RAM kept
  free); the installer's per-pack need is now its engine's smallest build: inkling-2-mini 10 GiB, hy4-flash 17,
  osmos-evo-inkling 21, qwen38-ud-iq3_xxs 40, the DeepSeek packs 7-8, osmos1.7b 7 (a conversation's cache on top).
- **One of each, not three:** the routing tables a step's picks make (`osmos/model/moe_route.h`: DeepSeek, Inkling
  and Hy4-flash had their own), the experts' membrane sized to a budget (`osmos/mem/experts.h`: three constructions
  and their sizing), and the expert tensors cut into its units (`osmos/model/expert_units.h`). Inkling-2-Mini's
  all-resident build holds ~1 GB less pinned host memory it never read through (21.5 GiB, was 22.5).
- **Tests size themselves to the machine** they run on, as the engine does (`tests/gpu/test_fit.h`), never a 128 GB
  box's fixed budget; a run leaves the 8 GB the engine keeps free.

## [0.12.3]: faster prompts and decode for Hy4-flash, Inkling-2-Small and Inkling-2-Mini, every bit the same

A performance pass on three models: each change does less work a token or fewer launches, and every model's output
is 0.12.2's bit for bit (Inkling-2-Small's logits hashes still 0.11.3's; Hy4-flash's and Mini's rows' logits hashed
against 0.12.2's). Low-power, interleaved against 0.12.2:

- **Hy4-flash prompts +15%** (a 4K prompt ~385 -> ~442 tok/s). A read's expert tables were built on the host one
  expert at a time over every pick - ~10 ms a layer with the GPU idle; now one counting sort (0.16 ms), the same
  tables. Its projections on one input go in pairs on one f16 conversion, and its Q8_0 rows under 2,048 columns run
  on the prompt's gemm.
- **Inkling-2-Mini decode +10%** (24.4 -> 27.0 tok/s plain; a draft's 7-token verify steps 170 -> 185 tok/s) and
  **prompts +4.5%** (8K: 1,082 -> 1,130 tok/s). The attention's relative bias was a loop the compiler could not
  unroll - one memory round trip a term; unrolled, a sliding layer's attention is 25% faster in a prompt and 35% in
  a decode. A decode's norms, projections and loop controls go in batches: 1,964 -> 1,512 launches a token.
- **Inkling-2-Small prompts +5%** (an 8,448-token prompt through osmos-serve 32.9 -> 31.2 s; 64 tokens after it 8.6
  -> 8.35 s): the attention's bias as Mini's, its Q5_K projections on the prompt's gemm, its decode's projections in
  one launch.
- **The installer on less GPU memory**: it refused every pack below ~113 GiB of GPU memory (the machine the packs were
  measured on). Now each pack names its own start (packs.json's `gpu_gib`: what its engine builds before a
  conversation, measured - inkling-2-mini 23 GiB, osmos-evo-inkling 21, osmos1.7b and osmos-evo-1017 7, ...) and the
  installer refuses only below it; under 113 it says the pack runs with fewer experts resident, slower. A pack never
  measured still needs 113. (A community request: a 64 GB machine had to edit host.py to install.)
- At the `performance` profile (the same tools, against 0.12.2): Hy4-flash's 4K prompt ~467 -> ~498 tok/s (the
  host's routing a smaller share with the CPU's clocks up), Mini's decode 25.0 -> 27.5 tok/s and 8K prompt 1,167 ->
  1,226, Small's 8,448-token prompt 29.7 -> 27.6 s.
- Measured, no change: Hy4-flash's decode matvecs already at ~219 GB/s (the bus); Inkling-2-Small's decode is bound
  by its experts' SSD reads.

## [0.12.2]: the installer's --dry-run writes nothing, with --upgrade too

- **`osmos_install.py --upgrade VERSION --dry-run`** built the version and moved rig's rows - the upgrade ran before
  the dry-run check, though `--dry-run` promises nothing written. Now it says what it would do: the version it would
  clone and build (or that it is built already), each row it would move, and nothing is cloned, built or written - no
  row, no frozen config, no journal. `--rollback --dry-run` likewise names the rows it would move back, and
  `--prune --yes --dry-run` names the folders it would remove. Tests: versions' build, upgrade and rollback dry, and
  the installer's own `--upgrade --dry-run` against a scratch versions folder and rig home (both failed before).
- No engine change: every model's bits are 0.12.1's.

## [0.12.1]: Inkling-2-Small's output held to 0.11.3's by a test

- **test_ink2_small_ref_gpu**: Inkling-2-Small's pack through the engine as osmos-serve runs it - an 8,448- and a
  2,099-token prompt in 4,096-token steps, then 16 greedy steps - every row's logits hashed against 0.11.3's (the
  test built on 0.11.3's own library gives the same hashes). 0.12.0's release check found by hand that its BF16 path
  had reached Small's sink projections (fixed before it shipped); this test fails on that change, both prompts, even
  where the greedy tokens did not move. Skipped without the pack.
- No engine change: every model's bits are 0.12.0's.

## [0.12.0]: Inkling-2-Mini, and prompts twice as fast on the Inkling family

- **Inkling-2-Mini** (`inkling-2-mini`, 19.6 GB + a 0.4 GB drafter, 1M context): Thinking Machines' release served
  as it ships - its experts NVFP4 and MXFP8, its dense weights BF16, no value changed - with its own DSpark drafter.
  Its looped middle layers (6-17, three passes a token) run as upstream llama.cpp's implementation does, each pass
  its own cache slot (48 for 24 layers); against llama.cpp's own run of the release the logits' KL is inside
  llama.cpp's own GPU-against-CPU spread. On performance: drafted decode 33-50 tok/s, plain ~26; prompts ~1,000
  tok/s to 37K tokens, 775 at 131K. Every expert stays in GPU memory.
- **Faster prompts for Inkling**: Mini's dense BF16 matrices now run on the matrix cores (the weights still BF16 on
  disk; each one's f16 in the kernel, exact for all but 0.017% of them, those within 2^-25) - an 8K prompt 500 ->
  1,028 tok/s at low-power, decode no slower. The prompt attention's kernel does the same work in less time with the
  same output bits: a full layer at 512K keys 920 -> 548 us a token (Mini), 1,409 -> 1,199 (Small).
- **`kv_q8`**, a pack setting (osmos.json; osmos-serve's `--kv-q8`): an Inkling full layer's cached values Q8 like its
  keys, not Q5. Mini has it on (17 KiB a token, 17 GiB at 1M); Inkling-2-Small keeps Q5 (its 256K fit). The other
  families refuse it.
- osmos-api's prompt progress line says how far it has read (`327680 of 524355 read in 786.3 s`), not the whole
  length every step.
- Inkling-2-Small's output is unchanged: its bits are 0.11.3's (its pack's tokens' hashes after an 8K and a 2K
  prompt, plain and drafted, against 0.11.3's and 0.11.2's engines). Only a model whose dense weights are BF16 takes
  the new BF16 path; Small's one BF16 matrix, its sliding layers' sink projection, stays on the matvec.

## [0.11.3]: a long wait's cause in the log, and osmos1.7b's tool loops kept

- **A request's prefix reuse in osmos-api's log** (rig's row log): `request N: a P-token prompt, R reused (via), K
  read in S s` - via the conversation as held, a rollback, its prompt's or last user turn's point, a kept slot, or
  none. osmos-serve's PP line carries it as a last field (an older engine's line still read). A long wait to the
  first token says its cause.
- **osmos1.7b keeps an earlier turn's reasoning** (the pack's `preserve_thinking`, a new osmos.json setting; a
  request's `chat_template_kwargs.preserve_thinking` over it). LFM3's template drops reasoning before the last user
  message: an agent's tool loop - its reasoning kept through the loop - lost it all at the next user turn, and the
  whole loop was read again (a 60K session's long wait). After a 4-step loop the next turn read 85 tokens, not
  3,795. Reinstalling the pack (`osmos_install.py osmos1.7b --rig`) sets it on a row.
- Measured, no change: prefix reuse in every family (a conversation's follow-up and a restart's slot reuse all of
  it, the answers a cold read's bits; an edit inside the history reads from the start - reuse goes back to the
  conversation, a point or a slot, no further). Hy4-flash's decode ~80% of its bandwidth floor (DESIGN.md's
  0.11.0 requant note; the expert kernels already at their sweep's best).

## [0.11.2]: the audit - correctness across the engine, its families' shared code, the API and server's edges

A sweep of all of libosmos after six families in a few weeks (DESIGN.md, "0.11.2: the audit"): read-only reviewers by
area, every finding reproduced - a test failing before its fix, or a replay - before it counted. Every family's bits
are 0.11.1's but where a fix below says otherwise (the GPU suite, each family's reference fixtures).

- **Engine and kernels, the fixes**:
  - osmos1.7b with its drafter: osmos-serve never seeded the drafter from a prompt (every drafted turn refused), and a
    drafted turn ending at an LSA block's close answered ERR after its whole answer.
  - Qwen3.5: one f16 overflow refused every later step on every lane until a restart; its decode attention split a
    token's keys by its step's last token past 8,192 keys (its bits its step's: a verify's against a decode's).
  - Hy4-flash: a prompt's bits depended on how it was split (a read of 16 tokens or fewer scored in F32).
  - DeepSeek: a batch refused by its own checks marked its conversations broken for good; a failed SSD read held an
    expert's slot for good; its drafter drafted from a loaded conversation's stale rings.
  - the matmul: two kernels read past their input for a block's dead tiles (a possible GPU fault, no wrong output).
  - LFM3: a rollback across a rope stage (non-default tables), OSMOS_LFM3_STAGES half-parsed, its state identity left
    out its LSA maps (a conversation kept under 0.11.1 is read again once).
  - smaller: Hy4 took --lsa and ignored it; DFlash2 files loaded that no draft could use; a refused step's logits
    served from the step before; Qwen's MTP seed had no step guard.
- **The families' shared code**: one batch splitter and room check (five families), one DFlash2 drafter for Qwen and
  LFM3, one weights upload, step buffers from one table, one kept-logits pick, one Q8_0 head copy - each proven by the
  same ids hash or reference drafts and the families' tests.
- **osmos-api**: a stream gets an SSE keep-alive every 15 s (a long prompt's silent read was taken for a dead server,
  and its client's retry read it again from the start); an answer that did not parse is a 500 with x-should-retry:
  false (OpenAI's clients generated it three times); the loading 503 says Retry-After; a lone UTF-16 surrogate reads
  as U+FFFD (a JS harness's cut string refused the conversation); ids carry the run's start (they repeated after a
  restart); a huge max_tokens and tool_choice none with no tools taken; Expect: 100-continue answered.
- **osmos-serve**: --parallel at most 64 (past it a round overran its arrays); two servers on one slots folder no
  longer delete each other's conversations; a single lane's failed continue restarts its conversation.
- **The installer**: --prune keeps what a --rollback needs; --rig run again reaches the row's config; a resumed
  download asks the disk only for what is missing; a --ctx rig would refuse said before the fetch; a failed step one
  line, not a traceback; the --rig-default prompt names the row.

## [0.11.1]: osmos1.7b - vibes1.7b retrained and renamed, its rope native

vibes1.7b becomes **osmos1.7b** ([mrsirg97-rgb/osmos1.7b](https://huggingface.co/mrsirg97-rgb/osmos1.7b)): the same
LFM3-1.7B tensors and template, fine-tuned again on 32K-token examples (recipe v-r10), its LSA maps the same bytes.
Every other family gives 0.11.0's bits (the GPU suite).

- **The pack `osmos1.7b`**, 512K; `vibes1.7b` an alias of it (an install or a rig row by the old name finds it).
  `performance`: decode 153 tok/s short, 97 at 128K, 85 at 512K; prompts 6,479 tok/s at
  2K, 3,591 at 128K, 3,128 at 512K.
- **Its rope native at every length** (one stage; vibes1.7b's four - x2 from 32K to x8 from 384K - gone). Its loss
  held native to ~160K where vibes1.7b's left it at 32K; past that YaRN x4 read the last tokens' loss best, but lost a
  code 52K from a 524K prompt's end that native found. On native: 3 of 3 codes at 524K, 4 of 5 at 1.04M (`--ctx 1m`;
  the miss YaRN's too). No cached key is ever turned. `OSMOS_LFM3_STAGES` (`from:factor,...`) tries another table.
- **DFlash2 on LFM3** (`lfm3_dflash_*`, the engine's for a drafter the pack does not name yet: osmos1.7b's own
  ships when its fix lands): Qwen's DFlash2 drafter and kernels on LFM3's taps (the outputs of layers 1,
  6, 11, 16 and 21, every step's), embedding and tied head; a drafted round's tokens are the plain decode's. A
  round's drafts stop short of an LSA block's close or a rope stage's crossing, so every draft the verify drops is
  within the rollback's reach. The DFlash2 loader takes any target's shape (`q4x_dflash_create_for`).
- **Checked again**: the forward against Liquid's reference on osmos1.7b's own weights (KL 3.1e-5 / 2.0e-5 / 3.2e-5
  at 64, 2,048 and 24,576 tokens).
- **README**: Hy4-flash in the intro, the context lengths and the credits (0.11.0 left them out).

## [0.11.0]: Hy4-flash - Tencent's 220B MoE, with its own drafter

A fifth family: **Hy4-flash** (`hy_v4_flash`): Tencent's 220B MoE (155.5B backbone + 63.5B Engram, ~11.3B active a
token), served from the official GGUF - [AngelSlim/Hy4-flash-GGUF](https://huggingface.co/AngelSlim/Hy4-flash-GGUF)'s
Q3_K (their benchmarks: Q4_K_M's and BF16's within a point, 12 GB smaller) - with the release's own drafter, DFly2. DeepSeek, Qwen, Inkling, Qwen3.5 and LFM3 give 0.10.1's bits (the GPU
suite; Qwen3.5's `test_q35_*` against vibes27b's references).

- **The pack `hy4-flash`**: 1M context, rig's row `hy4-flash` (`none` / `low` / `high` / `max`: the template's
  reasoning levels). The backbone's ~79 GiB resident in GPU memory, the 63 GB Engram table read from the SSD a step
  at a time; ~98 GiB in all at 1M. `performance`, 1K context: decode 17.0 tok/s plain, 24.8 with DFly2 on code
  (29.9 on prose); prompts ~430 tok/s, 448 at 32K, 414 at 128K; a 913K-token book read in 45 minutes (its needle
  found), then 17 tok/s drafted.
- **A small context**: MLA's latent rows Q8_0 (the rope part F32) and the indexer's keys a ring - ~11 KB a token
  against 34 (1M in ~12 GB); the teacher-forced NLL no worse than an F32 cache's. A decode's indexer at long
  context from persistent blocks and its selection spread over the GPU (1M: 0.9 s -> 9.5 ms a token); a prompt's
  scores on the matrix cores and its selection by radix passes.
- **The forward against Tencent's reference** (the transformers PR's modeling code, run on the GGUF's own values):
  every piece within ~1e-6; 64 tokens KL 1.2e-11. At 2,600 tokens a router near-tie (two experts' scores 3e-8 apart)
  flips and spreads, so each layer is checked on osmos's own input (within 5e-7 on every other row) and the logits
  bounded by the reference against itself in BF16.
- **DFly2**: the release's five-layer drafter (0.85B), read from Tencent's own `model-00148-of-00148.safetensors` -
  each draft layer reads a target sparse layer's KV and its indexer's picks (no KV of its own), then a hidden
  correction chains the five drafts through the target's head. Its drafts are vLLM's (the speculator transcribed:
  the same tokens at 600 and 2,600 tokens); a round's tokens always the plain decode's.
- **New types**: upstream llama.cpp's `F8_E4M3` (ggml 43 - the Engram table; osmos's 43 was unsloth's MXFP8, the two
  told apart by size), Q3_K, and Q6_K experts.
- **The installer**: a file past 50 GB fetched over HTTPS at its pinned revision and resumed (the hub's CLI refuses
  one without Xet, and Xet's download holds what it fetched in memory); `drafter_kind` `dfly`.
- **Removed**: the NVFP4 (SPARK-4Bit) build's own paths for Hy4 (`mv_fp4_rows`).

## [0.10.1]: an installed pack's rig row on its release

- **A fix: `osmos_install.py --rig` registered a row `--upgrade` could not move.** A fresh install named the
  checkout's own `bin/osmos-api` and the pack's `osmos.json`; `--upgrade` moves only rows on a versioned build
  (`~/.local/share/osmos/<version>`), so the row stayed on whatever the checkout became. `--rig` now registers it on
  this version's release - built from its tag there, or kept as it is - with the config frozen for it
  (`osmos.<version>.json`), as `--upgrade` writes; `--rig-dev` keeps the checkout's own build, to test a branch. The
  engine and every pack's bits are 0.10.0's.

## [0.10.0]: vibes1.7b - a small model, a long context

A fourth family: **LFM3** (Liquid's hybrid of short convolutions, sliding and full attention), as
[vibes1.7b](https://huggingface.co/mrsirg97-rgb/vibes1.7b) - LFM3-1.7B in Q4_0, 1.36 GB - with its latent sparse
attention (LSA) maps, served at 512K. DeepSeek, Qwen and Inkling give 0.9.2's bits (the GPU suite; Qwen3.5-27B's
`test_q35_*` against vibes27b's references).

- **The pack `vibes1.7b`**: 512K context, rig's row `vibes1.7b` (`none` / `high`: LFM3's template has thinking on or
  off, no levels). `performance`: decode 153 tok/s short, 100 at 128K, 84 at 512K; prompts 6,593 tok/s at 2K,
  3,631 at 128K, 3,170 at 512K. A code placed at 10 / 50 / 90% of a 131K and a 524K prompt, asked at its end: 6 of 6; past
  512K the model does not find it (the forward runs to 2M for a model trained that far).
- **The forward against Liquid's reference**: KL 2e-5 at 2,048 tokens, 4e-5 at 24,576 (top-1 63/64, 64/64);
  `oracle/lfm3_forward.py` runs Liquid's modeling code on the GGUF's values, its K/V rounded as osmos's Q8_0 cache.
  The tokenizer (`lfm2`) and the chat template (ChatML with `<think>`, Qwen3.5's tool calls) are its checkpoint's.
- **Latent sparse attention**: a decode's and a long prompt's full-attention reads are LSA's (incarnate's served
  read: a token's 1,024 best buckets of the closed 512-key blocks, cut at 4,096 keys, then the window and the sinks);
  prompts from position 4,612 read sparse too, in batches (`lsa_read_batch_gpu`, `q4x_attn_lists`). `osmos-serve
  --lsa <maps>`, a pack's `"lsa"`; other families refuse a maps file.
- **The rotation by the conversation's length**: vibes1.7b trained at 16K on native rope, which degrades past it;
  its full layers' rope is a table of stages measured on wiki, a PG-19 novel and source code - native to 32K, YaRN x2,
  x4 past 160K, x8 past 384K - a crossing turning the cached keys (`lfm3_kv_turn`). Static YaRN x40 (the card's) the
  worst at every length.
- **A prompt's attention by spans** (`fa_span_kernel`, a head of 128): 32 tokens' rows, a 2,048-key span, one running
  state a span - one layer's 2,048-token step at 1M from 59 s to 1.3 s (~13.5 TFLOPS). A token's bits its own however
  its prompt is split: the matrix cores are not blind to a zero weight's value, so a row's last tile is its own pass.
- **Shared code**: `q4x_attn` takes 4M keys (`OPS_ATTN_MAX_KEYS`; Qwen's forwards still 1M), `lsa_index_gpu` a head's
  free dims (`LsaDims`: Qwen's its rotary prefix's, as before), `OsmosFiles.lsa`, the installer's `lsa` sidecar.
- **A fix**: `test_lfm3_weights` without its file exits 0 (CI's host runner takes 0 alone).

## [0.9.2]: a correctness pass, osmos-api's edges, upgrades

A sweep for edge cases like 0.9.1's - each candidate reproduced (a failing test, or a replay through osmos-api)
before it was fixed, each fix's test seen to fail before it. The answers' bits are unchanged on every family's normal
path (the GPU suite; Inkling both splits, Qwen plain and MTP, DeepSeek plain and drafted against 0.8.0's runs).

- **Fixes that change what a client sees:**
  - **A DeepSeek turn refused after long sessions** ("an expert the pool cannot hold"): the experts' stream held twice
    a layer's cold experts as loaded, but decode moves the cache between layers, so a prompt step later needed more.
    Its floor is now a whole layer (Inkling's rule).
  - **osmos-api stopped mid-answer (rig stopping or restarting it) sent the cut answer as `finish_reason: "stop"`**:
    a half-written tool call read as whole. It is now an error event (streamed) or a 503.
  - **A cancel during a prompt's read (a client's timeout) threw the conversation's cache away**, so the retry read
    it all again (and, slower than the timeout, again). It now goes back to the last point it holds (Qwen: 0 -> 8,325
    tokens reused).
  - **A conversation taken back from the slots lost its cache on its next turn** (two conversations sharing a lane:
    every other turn read everything again). 0 -> 4,099 tokens reused (Qwen), 0 -> 3,936 (DeepSeek).
  - **Kept conversations matched by a file's name and size only**: an overlay made again at the same size, or a pack's
    shards patched in place, continued an old conversation's state under new weights. A file's inode and modification
    time are now in the identity (kept conversations from earlier versions are read again once).
  - **DeepSeek: two rollbacks with no step between** (a turn ending on its first token, then a request with no saved
    point) went past the 16 the state keeps, and the next tokens were not their bits. A rollback's depth now counts
    since the last step.
  - **A drafted answer at the context's end was a token short of the plain one.**
  - **Inkling: thinking off is its template's effort 0** (it was ignored), and a `developer` message is a system one
    (it was refused).
- **Drafts only** (verify gates every draft, so these were speed, never output): Qwen's MTP head saved with a
  conversation (a restored one drafted from another's rows); Qwen DFlash's rings a window and 9 rows (a rollback
  past the window left stale keys in it); DeepSeek's drafter after the user turn's mark (27 -> 37 of its drafts
  accepted on a short tail). Guards for library callers: Inkling and Qwen DFlash refuse a seed whose taps another
  step overwrote (they built rings from another sequence's), Inkling's seed within its drafter's block (an 8-byte
  overrun for a block of 2 or 3), DeepSeek's multi-prompt seed limit documented.
- **osmos-api:** a prompt past the context carries OpenAI's `context_length_exceeded` code (harnesses compact on it);
  only "loading" is a 503 (a request's own fault is a 400 then too); `/v1/models` says whether the engine is ready
  and its context length; a port in use says so.
- **The installer:** `--upgrade [VERSION]`, `--rollback`, `--versions`, `--prune` - each osmos version built from its
  tag beside the others, rig's rows moved by their command alone, each version's `osmos.<version>.json` frozen so a
  rollback never meets a newer key. `--have` again adds a folder (it kept the last alone: a 430 GB plan for packs
  already here), a missing one is refused, a made file is checked as the layout checks it, same-size files are told
  apart under `--trust-size`, `--serve` takes a free port, and `--rig` keeps a row's own keys.

## [0.9.1]: DeepSeek's drafted turns after a tool result

- **A fix: a DeepSeek turn could fail with "forward: a position the last step did not tap".** A prompt read in more
  than one sub-batch (pieces past 2,048 tokens) kept the drafter's taps of its last sub-batch alone; when that one was
  shorter than the drafter's 128-token window - a piece of 2,049-2,175 tokens, 4,097-4,223, ... - seeding the drafter
  asked for positions it did not hold, and the request failed. Agent loops met it most: a tool result continuing a
  cached conversation (rig, osmos-evo-1017: a 2,125-token piece, sub-batches of 2,048 and 77). The taps now hold the
  layer's last 2,048 rows, whichever sub-batches they are in. Present since sub-batched prompt reads met the drafter;
  the answers' bits are untouched (the taps are a side read), and `test_drafter_gpu` checks a 2,125-token step seeded
  across both sub-batches, its drafts the bits of the same prompt read as two steps.

## [0.9.0]: engine tuning

- **The same models, the same bits.** DeepSeek, Qwen and Inkling give 0.8.0's every bit (the GPU suite, Inkling's
  rows both splits, Qwen's plain and MTP ids, DeepSeek's plain and drafted streams), and their speed is 0.8.0's
  (`performance`: Qwen 613 / 29.2 / 41.1 tok/s prompt / plain / drafted against 604 / 28.9 / 40.9). 0.9.0's work is
  the kernels and the code under them.
- **NVFP4's kernels**: the matvec without its LDS stage and E2M1 by permutes (42.6 -> 216 GB/s, 88-92% of the box's
  244 GB/s read), the matmul at 1-16 tokens a block's 36 bytes at once (120-155 -> 156-206 GB/s; long rows' waves
  kept in step, so each line is read from DRAM once), the prompt's matrices on the gemm with the tensor's scale in
  the store (+37%), and its f16 decode now checked against gguf-py bit for bit (`test_quant_gpu`).
- **Prompt attention without picks** reads a chunk of keys once for a group of 10 tokens, not once a token (a 16K
  prompt +22%); Qwen's QSA attention is unchanged.
- **Consolidation**: one shared Q8_0 block quantizer, sigmoid / silu / softplus once, the IQ1 / IQ2 decoders' picks one
  function, the weights' upload one loop, a saved sequence's mover one for Qwen, Inkling and the new family (each
  format byte for byte as before), `mm_tokens_scaled` (a matrix's scale in its store).
- **The CUDA port** (`make cuda`): built again on 0.8.0's code; the codebook types' one-tile kernel and Inkling's prompt
  attention are RDNA's alone (CUDA takes the general kernels; Inkling's prompt attention on CUDA not yet checked).
- **In the tree, not yet supported: Qwen3.5 / 3.8's dense models** (`qwen35`, NVFP4): a forward, its sequence
  (rollback, several sequences a step, state and marks) and its engine adapter, checked against HF (KL 0.0011 at 64
  tokens, 0.0176 at 2,048). No pack ships with 0.9.0; its numbers and its drafter come with its pack.
- **Measured, not kept** (DESIGN.md, "0.9.0: the kernels' tuning"): rewrites of the prompt gemm (it runs at 67% of
  the matrix cores' 53 TFLOP/s; the best of four structures slower), prefetch and LDS-resident codebooks for the
  experts' one-token kernel (fewer blocks resident: slower). The experts' matmul (IQ1_S 94 GB/s) is the engine's
  largest gap left; its repacked layout (IQ1_SR) is designed there for the next release.

## [0.8.0]: Inkling-2-Small

- **A third family: Thinking Machines' Inkling-2-Small** (`osmos-evo-inkling`, the new pack): 384 experts a layer, 8
  a token, a 1,024-token sliding window on 40 of its 48 layers and full attention on 8, and its own
  multi-token-prediction drafter. osmos-evo-inkling is unsloth's UD-IQ1_S with its routed experts' down projections
  IQ2_S / IQ3_XXS and its attention and head Q5_K by GPTQ: 158.2 GB, KL against Inkling-2-Small in BF16 0.197 on Wiki
  (top-1 85.8%). The experts that do not fit in memory stream from the SSD; 256K context by default (`--ctx 1m`).
- **Its numbers** (`performance`, osmos-serve at the pack's 256K and 4,096-token steps): decode drafted / plain
  17.2 / 10.9, 16.3 / 14.1 and 20.2 / 17.8 tok/s on three short questions; after a 64K prompt 15.3 / 9.7, after 248K
  23.2 / 7.7 (a text its drafter predicts: 94% accepted); prompts 312-330 tok/s at 8K, 295 at 64K, 183 at 248K (runs
  vary ~5%). Every token
  the bits of the same tokens read as a prompt, drafted or not, whatever the steps.
- **The memory goes to the experts.** A full layer's keys cached Q8 and values Q5 (3.5 GB at 256K, f16's 8.0; KL
  +0.001), the prompt's stream sized by the experts a layer can miss (3.9 GB, not 6.8), the step's buffers shared
  where they are dead apart (1.2 GB), the logits for a round's kept rows alone: 87 GB of the 143 GB of experts kept
  (61%) at 256K, against ~60 GB at the start of 0.8.0's work. Decode gains about 1% a GB.
- **Decode at depth: a full layer's attention 3x faster** (13.4 -> 4.4 ms a layer at 248K keys, 3.5 -> 1.2 at 64K):
  a split decode's rows (token, head) pairs, its blocks only the waves that compute (a wave without rows holds its
  registers), a Q8 / Q5 tile's records turned into values at the store not as loaded (the next tile's loads in flight),
  a one-wave decode's keys straight from each lane's record into the scores' fragments. After a 64K prompt: plain
  7.65 -> 9.62 tok/s, drafted 13.35 -> 15.51. A prompt step's running fold of its units kept in its output rows, not
  64 more registers a wave: a full layer's 4,096-token step 18% faster (3.36 -> 2.73 s at 248K keys), a 248K prompt
  169 -> 183 tok/s.
- **The drafter**: its matrices on the WMMA kernels, its fold Q8_0, its attention reading each key once, its weights
  Q5_K (`tools/requant/requant_ink2_mtp`, the same drafts as Q8_0 at 1.18 GiB): a round 31 -> 12 ms. A round stops at
  a confidence product of 0.9 (each drafted token Inkling verifies reads its own experts: ~55 ms).
- **Fewer launches a token**: 1,940 -> 1,212 (a layer's attention inputs in one launch, residuals in their convs, the
  norms' and the swiglu's f16 written by them), the bits the same.
- **Shared kernels**: the codebook types' one-token expert steps (IQ1_S, IQ2_XXS, IQ2_S) on a kernel of their own
  (IQ1_S 58 -> 84 GB/s), DeepSeek's and Qwen's experts of those types too, the same bits; it skips an entry of no
  tokens before its weights (a table's NULL: Qwen faulted on it before the release). DeepSeek's and Qwen's decode
  unchanged (`performance`: osmos-evo-1017 18.1 / 17.8 / 16.9 plain, 32.3 / 28.6 / 35.9 drafted; Qwen UD-IQ3_XXS the same
  ids as 0.7.6, 28.0 / 42.6 tok/s plain / drafted at low-power against 0.7.6's 27.9 / 42.5).
- **The DeepSeek pack is now `osmos-evo-1017`** (`osmos-evo-<model>`, beside `osmos-evo-inkling`); `osmos-evo` and
  `osmos-evo-a` still install it, and rig's row is the same (`deepseek-1017-evo`).
- **The installer** takes a delta in parts (a file past the hub's 50 GB, split; its parts together the whole delta's
  set, byte for byte: `DerivedSet.test_delta_in_parts`).
- **`--trust-size` no longer re-hashes a set the installer made** (#53, @aic0d3r): an osmos-evo re-lay with
  `--trust-size` read ~147 GB to check files it had made and checked itself. A made file is now taken by its bytes
  when the pinned SHA-256 it was checked against is stamped beside it (`<file>.sha256`); a stale recipe's stamp, or a
  file of its size in a `--have` dir (a base shard can be the size of the shard made from it), is hashed.

## [0.7.6]: osmos-evo

- **The default DeepSeek pack is now `osmos-evo`**: evo-A with the routed experts' gate and up of layers 10-19 at
  IQ2_XXS (unsloth UD-IQ2_XXS's tensors). Closer to the model on every measure - KL against DeepSeek's own weights on
  agent traces 0.0485 -> 0.0422 (-0.0062 +- 0.0003), Wiki 0.175 -> 0.158, top-1 90.5% -> 91.2% - and the one fact
  evo-A wavered on in the 1M recall stream (188K back) 0.469 -> 0.955, every answer token the model's first choice.
  The cost: +5.8 GB of pack and about 5% of decode (`performance`, 64K context: 32.8 / 17.7 tok/s drafted / plain
  against evo-A's 35.6 / 18.9); still faster than UD-IQ2_XXS (26.0 / 14.2), about halfway to its quality.
- **It installs as a patch.** A 23 GB delta on evo-A's shards
  ([osmos-evo-1017](https://huggingface.co/mrsirg97-rgb/osmos-evo-1017), `evo-A2/`): an install that has evo-A fetches
  the patch alone. The installer now derives a set from a derived one, each shard still SHA-256 pinned.
  `osmos-evo-a` is an alias of `osmos-evo`; rig's row is `deepseek-1017-evo` (the old id an alias, its row replaced in
  place, its port and a default on it kept).
- **The method, as tools** (`tools/evo`, DESIGN.md "0.7.6"): `recall_probe.py` reproduces a long-context recall loss
  in minutes (a stream's tail after a window of its body, the fact planted at any distance); `overlay.py` swaps another
  pack's tensors in by layer and kind (cloned: no disk), for `kld` and `dbench` (`OVERLAY=`). The bisection that found
  layers 10-19's gate and up, its confirmation on the KL protocol's text, dev rows and hold-out, and its price are
  written down step by step.

## [0.7.5]: a turn reuses its prompt

- **DeepSeek in thinking mode without tools read every turn whole** (`cached_tokens` 0 each turn, the conversation
  written to the slots for nothing): the prompt's state was kept at its very end, `<think>`, which the next turn
  renders `</think>` once its reasoning is dropped. A retry or regenerate of the same prompt read whole too. Agent
  harnesses that send `tools` (rig among them) were not affected.
- **Qwen read every request whole, tool loops included, for clients that do not send reasoning back** (Continue,
  Open WebUI, Roo Code's generic provider, LangChain, the OpenAI Agents SDK; reasoning put in `<think>` tags in the
  content): it continued on decoded tokens the history no longer held.
- **A new user message after a tool loop whose reasoning the template drops** (DeepSeek when a client leaves `tools`
  out; Qwen with `preserve_thinking: false`) read the loop's whole turn again.
- The fix: osmos-serve keeps points to go back to - the prompt's, one token short of its end, and the last user
  turn's (osmos-api sends it as `mark=` when the template drops reasoning there) - and each request goes back to the
  furthest its prompt continues. Qwen's point is ~118 MB (its recurrent states and rings, at any context), DeepSeek's
  its whole state as before. Every answer is the bits of the same prompt read whole (tools/serve/turn_test.py, both
  families). A conversation set aside keeps its prompt, not its answer (Qwen now too), so a client that rewrites the
  answer takes it back.
- Measured through osmos-api (three-turn chats, real answers; `cached_tokens` of the previous request's prompt):
  DeepSeek thinking without tools 0 -> all but one token every turn (644 of 645, 662 of 663); Qwen without
  reasoning sent back 0 -> 1,888 of 1,889 in a tool loop and 2,003 of 2,004 at a new user message (the same with the
  reasoning in `<think>` tags); DeepSeek's tool loop without `tools`, at the next user message, 0 -> 1,620 of 1,771
  (the loop's dropped reasoning read again, the rest kept). Shapes that already hit (tools sent, reasoning sent back,
  arguments re-serialized, a title request between turns) still do.

## [0.7.4]: decode at depth

- **Decode no longer slows with the context (DeepSeek), and slows far less (Qwen)** - measured for the first time
  past 64K: 64 greedy tokens after 65K, 262K and 523K-token prompts (DeepSeek, evo-A at 1M) and 65K, 261K, 457K (Qwen,
  UD-IQ3_XXS at 512K), `low-power`. Every answer's tokens the same as 0.7.3's (each stream's hash):

  | | 65K | 262K | 523K |
  | --- | ---: | ---: | ---: |
  | DeepSeek evo-A, 0.7.3 | 15.3 | 14.9 | 14.7 tok/s |
  | DeepSeek evo-A, 0.7.4 | 15.3 | **15.4** | **15.9** |
  | Qwen3.8 UD-IQ3_XXS, 0.7.3 (65K / 261K / 457K) | 22.3 | 17.4 | 14.2 |
  | Qwen3.8 UD-IQ3_XXS, 0.7.4 | **23.9** | **21.3** | **20.2** (+42%) |

  A decode step's indexer ran its top k on one workgroup and its scores on tiles sized for prompts:
  - **the top k (and Qwen's block pick) on many workgroups for a small step**: a token's items cut into 32 chunks,
    each chunk's k highest (key, then the lower item) taken on its own block, then the k highest of those - exactly
    the one-block selection's items, in its order (every one of the whole's top k is in its chunk's). DeepSeek at 1M
    rows, a token: 2.53 -> 0.21 ms, masked 2.13 -> 0.36. `OSMOS_SELECT_ONE=1` keeps the one-block selection;
  - **one selection for both models** (`kernels/select.h`): Qwen's pick now DeepSeek's radix select (its later passes
    in LDS, one coalesced output pass) - the same blocks;
  - **DeepSeek's int8 scores on a one-token tile** (a block 256 rows of one token; the 4-token tile left 3/4 of
    itself idle): 2.41 -> 0.78 ms at 1M rows. A verify's 5 or 6 tokens: a tile's waves past the step's tokens skip
    their sums, 5.16 -> 4.22 ms (an 8-token tile reading the keys once measured 1.0x: the kernel is ALU-bound);
  - **Qwen's QSA scores for a step of up to 8 tokens** on a kernel of their own (a thread a head x a block, the heads
    folded in order: the plain kernel's bits; that kernel's tile used 16 of its 256 threads at one token). With the
    pick: 2.86 -> 0.88 ms a token a layer at 511K.
- Tools: `tools/ci/podman.sh` (CI's host and sanitizer jobs in a clean ubuntu:24.04, on a commit), `tools/bench/selprobe`
  (an index layer's picks at one position of a long text), the oracle's long-text reference (`ref_gguf.py --mask
  --ref-out`: kld's REF for the masked rows, the head over them only); `ixbench` and `qxbench` print their picks'
  hashes and the new tiles against the old.
- Checked: `test_select_gpu` (a small step over 65,536 rows: the chunked path, plain and masked, ties everywhere),
  `test_attn_gpu` (steps of 1, 5, 6 tokens on each tile, the plain kernel's bits, the adversarial cases),
  `test_cand_gpu`, `test_q4x_qsa_gpu` (one token at a time); end to end, the six streams' tokens above.

## [0.7.3]: loop signals for agent harnesses, and long prompts faster at depth (#47)

- **What a request's history says about the agent sending it**, beside every answer: an `osmos.loop` object (beside
  `usage`, in whole answers and a stream's last chunk) and an `x-osmos-loop` header - assistant turns since the last
  tool call, the most repeated recent call (its name and arguments), orphaned tool calls (no result before the next
  assistant turn) and orphaned results (no call), and `stuck` (three turns without a call, or three of one call). A
  pure function of the request's messages: no model, no state kept, the same for DeepSeek and Qwen, nothing the model
  reads changed. From ucotman's report of agent loops past 600K under history compaction (#47).
- **Orphaned calls repaired only when asked**: `"osmos": {"fill_orphans": true}` in a request, or `fill_orphans` in
  the pack's `osmos.json`, puts a placeholder result ("[tool result dropped from the conversation's history - run the
  call again if its result is needed]") after each orphaned call, and the answer says so (`orphans_filled`). By
  default the prompt stays the template's render of what was sent: osmos does not rewrite a client's history.
- **Long prompts faster at depth (DeepSeek)**: a 1M-token read (evo-A, budget auto) **67.7 minutes**, from 141.5 with
  the first change below alone (UD-IQ2_XXS; 0.7.2 slower again: ~93 tok/s by 600K); at 896K **218 tok/s**, from 68;
  UD-IQ2_XXS's first 264K 13.4 minutes from 0.7.2's 18.3. Every change the same bits (each checked end to end:
  a 1M stream's scored rows, NLL and argmax, against the old engine's), so the same answers. Found reading #47's
  1M-token trace, where osmos fell behind maya past ~300K:
  - the indexer's candidate layers (24/28/32/36) score only their candidate blocks' 16,384 rows, not every row a
    token sees (at 1M: a token's indexer work 6.5M rows to 2.6M), and take their top k over those rows alone;
  - the top k in one coalesced pass for its counts and its rows (its threads had read runs of a token's scores 4 KB
    apart: 13x at 1M rows), its later radix passes over its first pass's bin in LDS (1.4-1.8x);
  - the candidate source's block keys folded once, not in each selection pass (1.5-3.9x on that step);
  - the indexer's sums fused (`fma`) for its FP4 q and keys - each product exact, so the bits of a multiply then an
    add; a guard where a product could leave the normal range - at 4 tokens a tile (1.1-1.2x).
  - the unmasked index layers' scores on the packed int8 dot (`v_dot4_i32_iu8`): FP4 q and keys as integer codes 4 a
    word, a 32-value block's dot an exact integer, the 4 blocks added in F32 under their powers of two - the plain
    kernel's bits (an element whose sequential F32 sum would not be exact - its blocks' scales more than 9 powers
    apart, a scale past 2^+-55 - summed the plain kernel's way): 2.45x the fused kernel at 1M rows (163.5 -> 66.8 ms
    a 128-token call).
- **Long prompts faster at depth (Qwen)**: QSA's indexer scores register-blocked (a thread 4 tokens x 4 blocks x its 4
  heads; the old kernel's bits, kept as the reference) and their scratch room for 128 tokens' rows (67 MB at 512K):
  a 457K-token read on UD-IQ3_XXS **12.3 minutes** from 16.5, 512 tok/s at 416K from 341, the scored rows byte for
  byte the old kernel's. The blocked kernel from a step of 32 tokens only: a decode step (1 token) keeps the plain kernel, faster
  there (0.8x the time at 511K) - the same bits.
- **1M stays the DeepSeek packs' context; `--ctx` for another** (4,096 to 1M: `N`, `Nk`, `Nm`): the installer's
  writes the pack's `osmos.json` (rig's row takes its window from it), `osmos-api --ctx` overrides it for a run. Qwen's
  packs stay 512K (past its native 262K Qwen runs YaRN, slightly weaker on short text: `--ctx 1m` when wanted).
- **Rig's rows: 128K kept for a reply** on DeepSeek's packs (was 256K: ~896K of history at 1M before a compaction)
  and Qwen's (was 64K, its reply cap 128K with it).
- **Recall to the window's edge, measured**: 11 codes planted in a 1M-token agent conversation (the operator's rig
  sessions), asked at its end - every one recalled, every token the model's first choice, from 12K to **985K** back,
  on UD-IQ2_XXS and evo-A (a code never planted: probability ~0); Qwen3.8 UD-IQ3_XXS the same in its 512K, from 10K
  to 418K back.
- **`kld`'s `BIG`** (tools/bench): `BIG=8192` reads a text's unscored stretches in batches of up to 8,192 tokens (the
  server's own: four sub-batches, each layer's experts read once for them), the scored rows at `step` - the same
  bits (a 24,576-token check: its dumps byte-identical), a long text with few scored windows ~1.7x faster to read.
- **`kld auto`** (tools/bench): the budget sized as osmos-serve sizes it (`fit_sized`), `FILL` the RAM it keeps free
  (osmos-serve's `--fill`, the tool's own buffers counted in); `tools/bench/ixbench` times the indexer's kernels at a
  long context's shapes.

## [0.7.2]: IQ1_S's prompt decode, faster

- **IQ1_S's experts decode 6-10% faster in prompt steps**, the same bits. IQ1_S was the slowest expert type a value
  (60 GB/s through mm_group against IQ2_XXS's 115): it took the generic path, a value at a time in F32. A value is
  dl (g + delta) with g of -1, 0 or 1, so a chunk's 8 values are three exact products rounded once - made once, each
  value's bits then copied by a byte permute. In DeepSeek's UD packs and osmos-evo-A (their gate / up). osmos-evo-A
  at `performance`: prompts 373-380 -> 384-385 tok/s at 2K and 604-607 -> 620 at 8K on the GPU (with the NPU 630-635
  -> 644-647); decode unchanged (19.0 / 35.3 tok/s against 18.9 / 35.6 plain / drafted) - it reads the experts
  through other decoders. The README's osmos-evo-A table has these; its others stay 0.7.0's.
- **Measured, not changed**: the NPU at low-power. On Qwen it no longer pays past a 0.05 share; on osmos-evo-A the
  default 0.15 still gives +2.8% on an 8K prompt for the same power. The NPU's own power mode (`xrt-smi --pmode`)
  changes nothing: the package's power, shared by the CPU, GPU and NPU, is what bounds it. A 2-bit IQ1_S grid (4 KB,
  not 16) was tried again beside the new decode and gave nothing: the table is not what holds IQ1_S.

## [0.7.1]: an audit of the runtime - the protocol's edges, the state between requests, the shared facts

- **DeepSeek's answer no longer depends on what came before it.** A turn read whole and the same turn continued after
  its earlier answer gave different answers (in 0.7.0's replay of 12 real agent turns, 4 alike): the earlier answer's
  tokens had been decoded - a decode step computes the routed experts otherwise than a prompt step (the lane's int8
  against mm's f16), and a small prompt step (under 64 tokens) took the decode's math too. Now every prompt step
  takes the prompt's math at any size (`osmos_read`), and osmos-serve keeps each conversation's state at its prompt's
  end: a later turn reads the earlier answer again as part of its prompt instead of continuing on its decoded state,
  and the slot folder keeps prompts' states alone. The cost: a turn re-reads the previous answer (prompt speed, ~600
  tok/s at `performance`). Qwen's decode and prompt steps were already one math - unchanged. States kept by 0.7.0
  are not taken back (their state version raised).
- **Answers a client can always send back.** A DeepSeek answer holding the image placeholder's text (its token, or
  its text in plain pieces) is now refused with its completion attached (#34's path), where before it came back as a
  200 that every later request refused as history. A Qwen tool argument of `1e999` comes back as its text, valid JSON,
  not `Infinity`; and any number past a double's range in a request is a 400 by name - before, `1e400` in a tool's
  schema dropped every tool silently, and in a message read as "out of memory".
- **The stream and the whole answer agree** in two more cases cut by `max_tokens` on Qwen (the whitespace before
  `</think>` and after it).
- **The connection.** A request that sends nothing is closed after 10 s and a stream nobody reads after 60 s, so
  sixteen idle connections no longer lock every client out (`/health` too). A non-streamed request whose client
  leaves is now stopped as tokens land, not only in a half-second pause - before, it ran to its end and the next
  request waited behind it. A refusal sent before the body was read (413, 400, the connection limit's 503) now reaches
  the client instead of a reset. `Content-Length` is one number or a 400. Sampling's other fields (penalties,
  `logit_bias`, `logprobs`, `top_logprobs`, `n` as a float) are refused by name as `temperature` is, their greedy
  values taken.
- **A stop keeps the conversations.** SIGTERM or SIGINT to osmos-api (rig's stop) now QUITs osmos-serve, which sets
  every conversation aside and writes RAM's to the slot folder, then exits; before, the engine was killed and the
  conversations held in RAM were lost on every restart. A conversation too short to keep no longer evicts kept ones
  on its way to being refused.
- **Forged structure.** A Qwen tool call's name or argument key holding `<` or a newline is refused: the template's
  own `>` after `f<|im_end|` made a real `<|im_end|>` - a turn forged. With `preserve_thinking: false`, a user turn of
  tool responses as text is no longer a 400.
- **Text kept whole.** DeepSeek's user text, text parts, tool results and reasoning were cut at a `\u0000`; they are
  rendered whole, as the reference encoder keeps them. Against the reference, also: a tool result after an empty user
  turn is one user turn, a falsy `response_format` renders no section, a numeric tool result is its number, and the
  image placeholder in text parts or tool content is refused as the reference refuses it.
- **The tokenizer** merges in linear-logarithmic time: a 256 KB word took minutes (a 1 MB one, hours of a core: one
  request could pin it), now 0.2-0.3 s - the same ids, checked against llama.cpp on 20,000 fuzzed cases a vocabulary.
- **The runtime.** A warm start whose read fails no longer leaves its experts pinned for good (every later decode
  refused until a reload). A failed DeepSeek step marks its sequence broken instead of leaving its n-gram history
  past its position. A split model's first shard named otherwise than `-00001-of-NNNNN` is refused by name (a short
  name overran a buffer). `dspark.json` dims that wrap 64 bits are refused, and the drafter checks its vectors'
  lengths. Leaks on Qwen's create failures, a 2 GiB offset's int, `split.count`'s type.
- **One source for shared facts.** CI now fetches Qwen's tokenizer shard and the template's renderer, so the Qwen
  tests run there (they all skipped). The bench tools build with `gpu-build`; the KLD tools share numpy's quantile
  (`bench_common.h`) and `kld` reads small steps as the engine does; `q4x_bench`'s prompt time ends at the prompt;
  `dbench`'s warm-up is out of the energy windows. Python reads the ggml types from `qtype.h` (`tools/convert/qtypes.py`;
  the assembler's copy lacked Q5_1 and Q2_0). The NPU's 128-token part is asserted to be the tables' last run. The
  installer looks for hipcc where make runs it. Pack titles no longer carry speeds (the README's are the numbers).

## [0.7.0]: the NPU beside the GPU in long prompts

- **The NPU now helps with prompts, as an opt-in.** Strix Halo's NPU takes a fixed share of a prompt step's
  routed-expert work while the GPU runs the rest: about 2.5% faster prompts on both models (8K prompt at
  `performance`: DeepSeek UD-IQ1_M 626 -> 642.5 tok/s, Qwen UD-IQ3_XXS 930 -> 955). Decode doesn't use it. Every
  run's output is the same, bit for bit, but NPU mode's numbers are its own: its sums round differently than the
  GPU's. Its distance from the model, measured: DeepSeek's KL against GPU-only within the noise on wiki and the
  agent hold-outs (UD-IQ1_M and osmos-evo-A); Qwen's KL against its own GPU run 0.002-0.004 on the hold-outs.
- **How to turn it on:** `osmos_install.py --npu` (it checks for the NPU, XRT and its headers, builds with `NPU=1`,
  and fetches the pack's kernels, a release asset of this tag), or `npu` / `npu_share` in osmos.json, or
  `osmos-serve --npu <dir> [--npu-share F]`. The defaults are each model's best measured share: 0.15 for DeepSeek,
  0.05 for Qwen. Packs: the four DeepSeek packs and `qwen38-ud-iq3_xxs`; `qwen38-ud-q4_k_xl` has no kernels yet.
- **The kernels** decode the GGUF's own IQ1_S / IQ2_XXS / IQ2_XS / IQ2_S / IQ3_XXS / IQ4_NL blocks on the NPU's
  cores and read the weights and activations in place (no copies between the GPU and the NPU). `tools/npu/build.sh`
  compiles them with mlir-aie's IRON, checks each against the model's own weights, and makes the release tarballs.
- **Tools:** `NPU=` / `NPU_SHARE=` for dbench, ppl, kld, q4x_bench, q4x_ppl and q4x_kld.

## [0.6.10]: steady DeepSeek prompts, one Qwen context

- **DeepSeek's prompt speed no longer swings.** On the same build, an 8K prompt ran anywhere from 420 to 559 tok/s,
  run to run. The cause was 0.6.9's lent steps: giving the expert cache's tail back to the system and allocating a
  4 GiB block for each long prompt set the kernel compacting memory under the GPU's mappings, and the driver
  stopped the GPU's queues for 0.2-5 s a prompt while it caught up (`/sys/class/kfd/kfd/proc/<pid>/stats_*/
  evicted_ms`). The packs now read prompts 4,096 tokens a step in buffers of their own, as 0.6.8 did at 2,048: at
  `low-power` on UD-IQ1_M, auto-sized, an 8K prompt 548 / 548 tok/s (lent steps: 517 / 550), decode 15.0 / 15.1
  (14.9 / 15.0), 0.2 GiB less expert cache, the GPU stopped for 8 ms a prompt. The lent-step code is gone. Every
  output the same, bit for bit.
- **Qwen ships one context, 512K**, for both of its packs (YaRN, factor 2: its perplexity the native 262K's to the
  digits measured). The separate 1M pack is gone. If you installed `qwen38-ud-iq3_xxs-1m`, install `qwen38-ud-iq3_xxs`.
- **`qwen38-ud-q4_k_xl --abliterated`:** huihui-ai's patch made into an overlay for Q4_K_XL's own shards, as the
  UD-IQ3_XXS pack has had.
- **Tools:** `tools/bench/hostbw.hip` (the GPU's bandwidth on each kind of host memory it can map),
  `q4x_layercmp.hip` (Qwen's residual a layer against llama.cpp's), `ref_vs_ref.py` (one engine's log-probabilities
  scored against another's). `llama_ref` maps its model's weights rather than copying them into pinned memory, which
  a model larger than RAM can't survive (llama.cpp turns mmap off on iGPUs by default since #28160).
- **Not in this release:** scoring Qwen against its BF16 weights. llama.cpp can't run the 330 GB reference on this
  machine at a usable speed (mapped, it computes on one CPU thread; copied, it runs out of memory). It waits for osmos
  to stream Qwen's experts itself (0.6.11).

## [0.6.9]: DeepSeek's long prompts in 8,192-token steps, their memory lent by the expert cache

- **Long prompts 15-20% faster on DeepSeek, decode as fast as before.** The packs now take a prompt 8,192 tokens a
  step, not 2,048: each expert does four times the work a launch. A step that large needs 4 GiB of buffers a decode
  never touches, and holding them always cost the expert cache 4 GiB and drafted decode 6-10%. Now the cache lends
  them while a long prompt runs: it gives up the experts at its end, hands their pages back to the system, and takes
  them back when the answer starts. At `low-power` on UD-IQ1_M: a 64K prompt 553-586 tok/s (471-508 before), an 8K
  prompt 484-521 (459-473), decode within 1-3% of before (the evicted experts read back over the answer's first
  tokens). Every output the same as 0.6.8's, bit for bit.
- **Qwen scored as DeepSeek is:** `tools/bench/q4x_kld` (0.6.6's KL protocol for Qwen) and `tools/bench/llama_ref`
  (a reference's log-probabilities from llama.cpp, for a model too large for osmos's own reference path).

## [0.6.8]: osmos-evo-A, osmos's own DeepSeek pack, is the default

- **`osmos-evo-a`: UD-IQ1_M's quality at about UD-IQ1_S's speed.** UD-IQ1_M with the routed experts' down
  projections of layers 20-39 requantized to Q2_K from DeepSeek's MXFP4 originals, and the attention and head
  requantized to Q5_K by GPTQ; every other tensor UD-IQ1_M's. Against the model's own weights (0.6.6's reference) it is
  level with UD-IQ1_M on agent traces (KL 0.0485 against 0.0479) and closer on Wiki text (0.175 against 0.190); at
  `low-power` it decodes 8% faster than UD-IQ1_M plain and 15% faster drafted (17.9 / 29.7 tok/s), within 2-6% of
  UD-IQ1_S (18.3 / 31.7), and at 64K of context the fastest of the three (16.4 tok/s). Prompts are 5-9% slower than the
  UD packs'. `--abliterated` takes huihui-ai's UD-IQ1_M patch.
- **It ships as a 34 GB delta on UD-IQ1_M** ([osmos-evo-1017](https://huggingface.co/mrsirg97-rgb/osmos-evo-1017)).
  The installer makes the pack from UD-IQ1_M's files and the delta and checks each shard's SHA-256; on btrfs or XFS
  every byte the two share is cloned, so beside UD-IQ1_M it takes almost no disk. `tools/convert/gguf_delta.py` and
  `gguf_assemble.py` make and apply such deltas for any GGUF set.
- **Measured, not kept:** dropping the least-picked 10% of each layer's experts (for a pack wholly in memory) nearly
  doubles the distance from the model (KL 0.177 -> 0.327).

## [0.6.7]: osmos starts where ROCm is not on the system's library path

No engine change: every output the same as 0.6.6's.

- **osmos-serve and the GPU tests find ROCm's libraries where they were built against.** They linked
  `libhsa-runtime64` with no search path, so they started only where ROCm's lib directory is in the system's
  library path (`/opt/rocm` in ld.so.conf). With a vendored ROCm SDK (`ROCM=...`) they built and then failed to
  start: osmos-api's engine tests exited 127 (reported by @ucotman in #34's follow-up - thank you). The binaries now
  carry `$(ROCM)/lib` as their RUNPATH; `LD_LIBRARY_PATH` still overrides it.

## [0.6.6]: a pack scored against the model itself

No engine output changes: the DeepSeek and Qwen paths are as 0.6.5's. What changes is how a quant is judged.

- **The reference: DeepSeek's own weights, run on this box.** The routed experts as deepseek-ai stores them (FP4
  codes, an E8M0 scale every 32: 296 GB, MXFP4 in GGUF, no value changed) and the dense layers BF16 (exactly the
  FP8 originals; the attention's wo_a Q8_0, its one approximation), an overlay on any DeepSeek GGUF. osmos now
  reads MXFP4 from a GGUF file and runs it in the prompt's matmul. A reference pass streams the experts from the
  SSD: 10,240 tokens in 166 s. Built with `tools/convert/ds4_experts_mxfp4.py` and `ds4_ref_dense.py` from the
  repo's files (the dense shard rebuilt byte for byte).
- **The measure: KL divergence over the whole vocabulary, a token at a time** (`tools/bench/kld`), with top-1
  agreement; runs paired against a baseline with standard errors and both halves of the text
  (`kld_compare.py`); where a run's divergence lies, by token kind and chat span (`kld_tokens.py`). An agent
  trace is scored on its assistant tokens alone.
- **The protocol** (DESIGN.md, "0.6.6"): choices on a Wiki text's working rows, its first 2,048 rows scored once
  per final candidate, the agent hold-out only for a release's finalists, anything fitted on calibration text
  apart from all three.
- **The packs' numbers** (README, and `osmos_install.py --list`): KLD on Wiki text / agent traces - UD-IQ2_XXS
  0.126 / 0.036, UD-IQ1_M 0.190 / 0.048, UD-IQ1_S 0.259 / 0.066. UD-IQ2_XXS's agent-trace number matches an
  independent measurement made elsewhere (0.034). Perplexity misranks these packs: on the agent traces UD-IQ1_M's
  is below UD-IQ2_XXS's.
- **Tried, measured, not kept:** a per-layer gain on the routed experts (Local Code's correction for their own
  2-bit quant). Unsloth's gate and up show no bias; their IQ2 downs overshoot 4-7%, but scaling them back changes
  nothing end to end (+0.0007 +- 0.0018) - the overshoot answers a smaller hidden upstream.
- **`osmos_install.py --doctor`**: the machine as osmos will run on it - the GPU and its memory limit, the driver
  and ROCm, the power profile (balanced is slower than the profiles osmos is measured at), the RAM, `/tmp` as RAM,
  direct reads on the models' folder, an SSD under it, a wireless download - each line what to change.

## [0.6.5]: Qwen's experts on the membrane; the membrane on the largest quant, measured

No output changes: every ids hash the same (Qwen UD-IQ3_XXS plain and MTP; DeepSeek UD-IQ1_M and UD-IQ2_XXS
drafted), at low-power and at `performance`.

- **Qwen's experts are a membrane's units.** They had been uploaded as three whole tensors a layer; now 24,576
  units are read with direct I/O into memory the GPU reads in place, and a table of their addresses is written to
  the GPU once - a step asks the membrane nothing. On a machine that holds them all (this one) that is the same
  path as before: decode and prompts level with 0.6.4 (low-power: decode 27.3-27.5 tok/s both, an 8K prompt 801
  both; `performance`: decode 28.6 -> 28.8, MTP 50.4 -> 50.2, a 2K prompt ~1,000 both), and a load about 5 s
  shorter. It is the first half of running the same quant on a 64 GB machine with part of its experts streamed;
  the streamed half is not in this release. `q4x_weights_experts`, `membrane_whole`, `q4x_forward_whole`.
- **A Qwen build now counts the system's RAM, not only the GPU's memory.** With the experts in host memory the old
  check (1 GiB of GPU memory left) no longer bounded RAM. The headroom is now the GPU's free memory or the RAM
  past the 8 GiB a build leaves the system, whichever is less (DeepSeek's rule), and a forward that cannot fit is
  refused before it takes any memory. A build that left the system under 8 GiB is now refused.
- **A weight at the very end of a file is read.** An expert that ends a shard whose size is not a multiple of 4 KiB
  was refused by the pool (its aligned read passed the file's end); such a read now ends at the file's end.
- **DeepSeek keeps a decode step's logits, not a prompt step's.** The engine's buffer held 2,048 rows of 129,280
  (1 GiB) though a server reads a prompt's last row and a decode step's few; it now holds 63. The gigabyte goes
  to resident experts: on UD-IQ2_XXS 2.8% fewer reads waited on, the answers after a prompt about 1% faster
  (13.8 -> 14.0, 21.4 -> 21.5 tok/s at `performance`); UD-IQ1_M level. `ForwardOptions.logit_rows`.
- **Reads ahead can be bounded** (`ahead_limit`, off by default): at most that many bytes of speculative reads in
  flight, so a read that is waited on never queues behind them. With it DeepSeek's routing guess stops costing
  12% on UD-IQ2_XXS (21.2 -> 23.4 tok/s against 24.3 with no guess); a 2-name guess read 1-3% ahead in single
  runs. No pack's settings change: the guess stays off.
- **Measured, written down** (DESIGN.md, "0.6.5"): on UD-IQ2_XXS the cache's rule is within 8% of every online
  policy simulated, the reads are at the SSD's ceiling with no copy, a prompt takes 3-7% of the next answer's
  misses from the residents, and a GiB of room is 2.7% of the misses - the membrane is at or near what this box
  allows, and room is the lever.

Not tested in this release: osmos-serve's own paths on the GPU; UD-Q4_K_XL.

## [0.6.4]: a special token's text the model says is text, and the API's answer the stream's

osmos-api correctness, no engine change: every ids hash the same. Issue #34 (reported by @ucotman with a repro, a
control and the source lines - thank you), then an audit of every path a request and an answer take.

- **`</think>` the model writes in its answer is text** (#34). Asked about osmos-serve's `--answer-after </think>`,
  DeepSeek wrote the flag's argument in plain pieces (` </` `think` `>`, as a client's text reaches it - measured on
  UD-IQ2_XXS), and the parse refused it as the token: a 500, and greedy, every retry the same. The stream and the
  parse now read markers in a shape of the answer where a special token's text spelled in plain pieces is defused;
  what goes out is the text. The token itself where the format has none is still refused, as DeepSeek's reference
  refuses it. Qwen the same.
- **A refused completion goes with its error** (#34): the 500's body and a stream's error event carry `completion`,
  the text the parse refused (the EOS dropped), so a client can show the model what it wrote - a duplicated
  parameter too. Never the answer: no content, no [DONE]. The message names what failed (the model's tool call, or
  its answer).
- **The stream is the answer's text.** DeepSeek's stream trimmed whitespace its parse keeps (before `</think>`, the
  EOS, all of it before a calls block where the parse drops one blank line): a client's history differed from the
  model's - so the prompt cache's reuse broke there each turn. Qwen's trimmed ASCII where its parse strips Python's
  whitespace (U+00A0, U+3000, ...). A run cut by max_tokens in its reasoning streamed the rest as content.
- **A character cut by max_tokens** (an emoji's first byte token) was a 500 "out of memory" - and, streaming, an
  HTTP status line written into the open event stream. JSON strings now write an invalid UTF-8 sequence as U+FFFD
  (Python's "replace"), and an error after the stream opens is an error event.
- **Qwen's tool arguments typed by `anyOf` / `oneOf`** (pydantic's `Optional[str]`): a schema with no `type` let a
  string argument become a number, a boolean, null or an object. Its types are read from `type`, `anyOf` and
  `oneOf`; a parameter with none - or no schema - is a string, as vLLM's Qwen parser reads it.
- **Text parts can't forge a turn.** Qwen joins a message's text parts with nothing between, so `</thi` + `nk>` in
  two parts was the token; parts are defused as one text now.
- **`response_format`**: DeepSeek tells the model the schema as its encoding does (`json_schema`'s schema, `json_object`
  any object), on the first system message; it was ignored. Qwen's template has none: refused by name.
- `max_tokens: 0` is refused (it meant no limit).

## [0.6.3]: Qwen's prompts 4% faster, every bit the same

Every kernel set against a ceiling measured on the box (a pure read of its weights' bytes: 220-239 GB/s; WMMA's
47-49 TFLOP/s), then the cheapest of what that showed. At low-power, UD-IQ3_XXS, interleaved runs; no output
changes: every ids hash the same. DeepSeek untouched.

- **Qwen runs the output head for a prompt's last row alone.** osmos-serve tells a sequence where its prompt ends and
  reads one row of its logits; Qwen had ignored that and computed all of a step's rows (2,048 or 4,096 of them). A
  4,096-token prompt: 822-832 -> 859-860 tok/s at 2,048-token steps, 853-866 -> 896-901 at 4,096 (the pack's).
  `q4x_seq_prompt`, `q4x_kept`; a row not kept gives no logits and no pick. test_q4x_prompt_gpu, test_engine_q4x_gpu.
  One difference: in a step of more than 2,048 tokens, an activation past f16's range in a skipped row's last mixer
  output is no longer found - nothing reads that value, so no token can come of it, but the step is no longer refused.
- **Decode +0.8%** (27.2-27.4 -> 27.4-27.6 tok/s): the norm kernels' loads issued together (buffers `__restrict__`,
  loops unrolled, one division a thread for the f16 copy's place), and the mixer matmuls' silu and gated-mean
  epilogues shared by a block's waves, where one wave had done them all.
- **Measured, written down** (DESIGN.md, "0.6.3"): the table of both models' kernels against their ceilings; the
  mixer's up at a prompt's step taken apart (its gate input's load 21% and already at the read ceiling, the
  320-column matmul 75%); what has no lever at these bits (the mixers' block counts are their shapes').
- q4x_bench tells the prompt's end as the server does (`Q4X_BENCH_ALL_ROWS=1`: as before).

## [0.6.2]: the membrane a module, kernels both families share

Structure, and a first pass over DeepSeek's decode. No output changes: every ids hash the same (DeepSeek UD-IQ1_M,
plain and drafted; Qwen UD-IQ3_XXS).

- **The membrane is a module of its own** (`mem/membrane`, no HIP inside): the two pools, the reads, the holds and
  the visit clock, promotion, the warm start and the guess behind one interface. DeepSeek's forward is its first
  caller, with the same reads. test_membrane (CPU, real files and readers).
- **A failed promotion's unit goes back to cold.** A copy that failed had left the unit pinned with unwritten bytes
  (also so in 0.6.1). Now the membrane refuses every call until the step ends, and `pool_drop` returns the unit.
  test_pool.
- **Kernels both families share.** The launch helpers are one header (`kernels/launch.h`); `mm_tokens` is behind
  both matmul dispatches; `ops_argmax` is both greedy picks; `wave_pick` is both routers' top k (ops_router
  9.3 -> 7.0 us). q4x_gather and q4x_argmax are gone.
- **Qwen's greedy pick refuses a NaN row**, as DeepSeek's does (it had returned an id). **A router's pick is always
  an expert's id**: q4x_route gave 2147483647 on NaN logits. test_argmax_gpu, test_router_gpu,
  test_q4x_overflow_gpu.
- **DeepSeek's decode: 1,263 -> 1,222 launches a token**, -0.18% kernel + gap time. The lane's int8 input is written
  in the FFN's mix (q8_round's bits), and the overflow flag is cleared where found set, not every step.
  test_overflow_gpu: the step after an overflow is accepted, the same token as a clean forward.
- **Measured, nothing to build** (DESIGN.md): DeepSeek's misses are an expert's first pick of the run (96.5%), not
  the cache's rule, and the guess off is right. The token boundary's idle in the kernel traces is rocprofv3's own
  (a launch after a host wait 250-340 us under it, 2.3 us without): a wait that slept to a mark was built, gained
  nothing (Qwen plain 28.18 -> 28.22 tok/s) and was removed.

## [0.6.1]: fail closed - a failed step, a full GPU, a lost GPU

An audit of 0.6.0 (its diff, and the engine's error paths). No output changes: every ids hash the same (UD-IQ3_XXS,
UD-Q4_K_XL, DeepSeek UD-IQ1_M), a 4096-token prompt's kernels within 1% of 0.6.0's.

- **A Qwen sequence after a failed step is refused, not read on.** A step that failed once its GPU work began (a
  GPU call, or the f16 overflow check after the whole step) had already written its DeltaNet and n-gram rings - a
  step of 9 tokens or more every slot - but left the sequence usable: another step, a rollback or a save gave wrong
  logits or a wrong state, silently. Now such a sequence is refused (steps, rollback, save, the drafters) until a
  state is loaded into it or another is made; `q4x_seq_fail` does the same for a caller's batch that failed past it
  (the engine's batches of more than 64 sequences). osmos-serve was not exposed: it makes a new sequence after any
  failure. test_q4x_overflow_gpu.
- **Qwen refuses a build that leaves the GPU under 1 GiB.** The runtime loads a kernel's code at its first launch;
  with no memory left it segfaulted inside hipLaunchKernel (UD-Q4_K_XL with its n-gram table resident, an 8K context
  in 4096-token steps: 0.02 GiB left after its sequence). A forward or sequence that would leave under FIT_HEADROOM
  is now refused with the GiB left and the levers: stream the n-gram table (the pack does: 26.8 GiB left), or a
  smaller max_tokens or max_context. test_q4x_headroom_gpu.
- **osmos-serve exits when a failure left the GPU unusable** (`FATAL <reason>`): after a kernel's fault every call
  fails the same way, and it had stayed up answering ERR to every request. osmos-api then ends each run as "the
  engine exited".
- **DeepSeek releases a failed step's expert units.** A failure in layer 0 had left them held, the next visit adding
  to a list with no bound.
- **Smaller:** DeepSeek's expert-gemm input buffer has the 8-tile tail Qwen's has (a block reads its every tile's
  input: up to ~0.7 MB past the last expert's, discarded, a page fault at worst; guarding the loads instead cost the
  gemms 11-31%); IQ4_XS's run decode in aligned 8-byte loads; mm_x16_rows's refusals documented and tested; a buffer
  reuse's size checked, not assumed; upload errors name what failed; out of memory reported with a reason.

## [0.6.0]: Qwen's prompts faster, every bit the same

At AMD's `performance` profile against 0.5.12 (two interleaved rounds, every output's hash the same): UD-IQ3_XXS's
prompts +9-14% (2K 862-863 -> 956-987 tok/s, 8K 788-822 -> 899), UD-Q4_K_XL's +30-35% (2K 624-633 -> 813-850, 8K
649-652 -> 865-869); decode +1.5-2.5% plain, +3-4% drafted by the MTP head; DeepSeek the same (its speed the
SSD's). Every change below keeps the bits: each has a test against the kernel it replaced, mutation-checked.


- **The experts' prompt-sized matmuls faster, every bit the same.** A step's expert with 17-64 tokens runs 2 row tiles
  a wave (each activation fragment feeding two matrix-core ops, not one), 65-128 tokens as the dense gemm's 64 x 128
  blocks - each in the same sums' order as before (test_mm_gpu: mm_group at 24 / 37 / 64 / 100 / 128 tokens, mm_run's
  bits, every expert type). By type, measured on real experts (low-power): Q4_K +17-42%, Q5_1 +6-42%, IQ4_XS +6-9%,
  IQ4_NL and Q2_0 +16% / +60% at 128 tokens. UD-Q4_K_XL's 512-token prompt 507 -> 566 tok/s, UD-IQ3_XXS's 2K
  780-795 -> 802-804; every ids hash the same. DeepSeek's types measured too: the gemm blocks for its IQ3_XXS
  (+41%), Q2_K (+35%), IQ2_S (+16%) and IQ1_S (+6-10%) experts at 65-128 tokens, Q2_K's 2 row tiles (+7-30%); the
  codebook types' 2 row tiles slower (not taken). Its 2K prompt unchanged (the SSD's, its experts' ~32 tokens a step
  the old kernel's); its answer's hash the same.
- **Q4_K's prompt decode cheaper, every bit the same.** A lane decodes a whole 32-value group of a row (its 6-bit
  scales unpacked once, not once an 8-value chunk), the codes masked 4 at a time, and (d sc) q - dmin m one fma
  ((d sc) q exact in F32: 21 bits, so the fma rounds as the product then the difference did); the 65-128-token
  gemm stages 64 values a barrier, not 32. test_decode_run_gpu: the new decodes decode<Q4_K>'s bits on 2^20 random
  blocks (subnormal and largest scales among them), mutation-checked. Q4_K experts (low-power): 32 tokens -29%,
  64 -19%, 128 -8%, 8-16 -10%; UD-Q4_K_XL's 2K prompt 719-727 -> 737-738 tok/s; both packs' ids hashes the same.
- **The IQ3 pack's expert decodes cheaper, every bit the same.** IQ4_NL / IQ4_XS's 16 values by v_perm_b32 (4 codes
  an instruction pair, not a load a value); IQ3_XXS a group's scale word and d once a lane (decode_hn's runs, the
  token-tile and 128-token kernels giving a lane a whole group); test_decode_run_gpu covers them, mutation-checked.
  IQ3_XXS gate / up -16% at 8-16 tokens, IQ4_NL down -2 .. -8%; UD-IQ3_XXS's 2K prompt 754-789 -> 796-800 tok/s;
  both packs' ids hashes the same.
- **The experts' f16 gather 2.3x faster, every bit the same.** mm_x16_rows (each step's tokens copied into their
  experts' slots as f16) a thread 8 adjacent columns - two 16-byte loads, one 16-byte store, each value x16_put's
  rounding - not a value a thread, its 2-byte stores scattered; a stride that breaks the rows' 16-byte alignment
  refused. test_x16_rows_gpu: a host reference's bytes (padding slots, wider strides, every rounding edge, the
  overflow flag), mutation-checked. A 2048-token step on the IQ3 pack 2.51 -> 1.09 ms a layer (a 4096-token
  prompt's 245 -> 112 ms); both Qwen packs' and DeepSeek's (UD-IQ1_M) hashes the same.
- **The mixers' gated mean in their up's launch, every bit the same.** mm_run_gated_mean: the hyper-connection
  mixer's up computes a 16-row tile of each of the 4 streams in turn (tile's own sums) and keeps sum += xn
  sigmoid(up) in stream order - q4x_hc_gated_mean's expression and order - writing the mean and its f16; the up's
  F32 (10,240 values a token: 84 MB written and read back a mixer at a 2K step) no longer stored, one launch fewer
  a mixer. test_gated_mean_gpu: the two calls' bytes (F32, f16, overflow) at 1-2,048 tokens, mutation-checked.
  A 4096-token prompt's up + gated mean 366 -> 281 ms. With the gather above, at serve's 2048-token steps
  (low-power, three interleaved runs each): UD-IQ3_XXS's 4K prompt 751-756 -> 768-782 tok/s, UD-Q4_K_XL's 681-701
  -> 737-745; decode the same or ~1% up; every ids hash the same.
- **DeltaNet's conv and the MoE's sum faster, every bit the same.** q4x_conv at 4 taps, dilation 1: a thread a
  channel over 8 tokens, x read once into a register window and the weights once (not 4 loads a token); q4x_moe_sum
  4 values a thread, a pick's row one 16-byte load (a width not 4s, or a misaligned row: the old kernel). Each
  value the same products in the same order. test_q4x_conv_sum_gpu: the old kernels' bytes, mutation-checked. A
  4096-token prompt at 2048-token steps (low-power): conv 131 -> 57 ms, moe_sum 166 -> 114 ms, the GPU's time
  5.47 -> 5.27 s; every ids hash the same.
- **F32 matrices' prompt tiles, every bit the same.** A prompt's F32 matvec (Qwen3.8's router, gates, the mixers'
  inject; DeepSeek UD-IQ1_M's router) at 3 rows a wave x 12 tokens a block, not 4 x 8 (the router 1.52 -> 1.27-1.34
  ms at 2,048 tokens), and a matrix of at most 4 rows on a narrow tile - a wave all the rows of its own tokens, not 8
  waves of which 7 summed rows past the end (the inject 520 -> 456 us, the shared expert's gate 68 -> 30). A tile is
  rows' and tokens' own sums: test_mv_f32_wide_gpu, the 4 x 8 tile's bits, mutation-checked. A 4096-token prompt's
  F32 matvecs 406 -> 349 ms; Qwen's and DeepSeek's hashes the same.
- **The mixers' inject in their norm's launch, every bit the same.** q4x_hc_norm_inject: a block a token, its 4
  streams in turn - each combine_norm's (or hc_norm's) update, norm and f16 as before - the normed values kept in
  LDS, and the inject's 4 rows a wave each, lane l's 8-value chunks in order as each stream is done, then mv's tree:
  mv_strided's bits without reading xn back (84 MB a mixer at a 2K step) or the inject's launch. A prompt's step
  alone (past 16 tokens): a small step keeps the inject beside on the second stream (one block a token would be
  decode's 27.4 -> 25.6 tok/s). test_hc_norm_inject_gpu: the two calls' bytes, the inject in place and apart,
  mutation-checked. A 4096-token prompt's norms and injects 479 -> 361 ms; every ids hash the same.
- **The delta rule a head over 4 blocks, every bit the same.** q4x_delta's 48 value heads a block each left 8 of the
  40 CUs two; a head's 128 state columns now over 4 blocks (a column's sums its own, whatever the block).
  test_q4x_delta_split_gpu: the one-block-a-head kernel's outputs and states, mutation-checked. A 2048-token step
  4.2 -> 3.9 ms; a 4096-token prompt's 355 -> 306 ms; decode the same.
- Tried, not taken: the experts on the int8 matrix cores (kernels/mmq.hip, test_mmq_gpu - bit-exact against a host
  copy, but iu8's rate is f16's on gfx1151: even at <= 32 tokens, 64-128 tokens 0.87x / 0.68x) and int4 gate / up
  activations (simulated: twice the noise's per-token error, top-1 5.4% against 2.8%); IQ2_S's decode through
  v_perm_b32 (its grid's 3 values a scale; a prompt-sized bench -10%, the model none: its 1-16-token experts read
  at DRAM's rate) and a cheaper Q6_K matvec (decode's Q6_K runs on mm, not mv); the attention's K and V two blocks
  ahead (no change: its time the score chain, the softmax and the barriers a 16-key block, its 128-key chunks and
  their order fixed by the bits).

## [0.5.12]: the larger Qwen, DFlash2 as an option, a race in the MoE fixed

- **Qwen3.8's UD-Q4_K_XL runs** (unsloth's, 111.3 GB): its expert types Q4_K and Q5_1 read (each bit for bit
  gguf-py's), Q5_K on the experts' matvec too; its weights resident (~82 GB of GPU memory) with the n-gram table
  streamed from the SSD. Its perplexity is llama.cpp's on the same file (the first 512 tokens 6.4340 against 6.4331).
  Its matmul tuned: Q4_K and Q5_1 on the register-A path (each lane decoding its row of the weights straight into
  registers: the same bits, 25-33% faster) and their own shapes (Q4_K's long rows at 32 x 16 x 2 - 16 waves a block,
  never swept before - Q5_1 at 32 x 8 x 2); a 512-token prompt 247 -> 507 tok/s, decode 20.6 -> 23.2 (low-power). On
  this calibration text UD-IQ3_XXS is a little ahead past 2K tokens on both engines (4K: osmos 6.7522 against 6.7730,
  llama.cpp 6.7683 against 6.8126). **A pack: `qwen38-ud-q4_k_xl`** (rig `qwen3.8-flash-next-l`, alias `qwen-l`), its
  n-gram table streamed - for whoever wants the larger quant: on 16 points of real agent work (rig replay, MTP-drafted,
  low-power) 10-11% slower decode and 16-18% slower prompts than UD-IQ3_XXS, 11-24% more energy a token (its dense weights
  all Q8_0: 0.8 GB more read a token). No abliteration overlay for it yet.
- **Qwen's decode: fewer launches, a faster router.** The router's top-k picks by one wave's shuffles instead of a
  block-wide argmax a pick (19.3 -> 13.9 us a token's layer); the mixers' down matmul applies its silu and writes the
  up's activations itself (1,744 -> 1,647 launches a token). Every bit the same (the ids hash of 512 + 128 tokens,
  plain and MTP-drafted). Plain decode 26.88 -> 27.01 tok/s at low-power: a launch here costs ~2 us however little it
  does (measured), so the rest of a token's launches are 0.6.0's to cut.
- **The installer finds the GPU by its PCI ids** (sysfs: AMD's 1002, Strix Halo's Radeon 1586), not by running
  rocminfo - which hung on a box without system ROCm (issue #25's report, @ucotman's suggestion: thank you). Anything
  else is refused, the AMD devices it did find named.
- **Measured, and left as they were** (DESIGN.md): every other matmul shape - the dense Q6_K / Q8_0 of both models and
  UD-IQ3_XXS's experts at 16 waves and 32-value slabs (no gain on the model; Qwen's head at 4 waves +0.7% of a decode
  token, but its rounding error doubled: not taken); HIP graphs for a decode token's launches (1.86 against 2.05 us a
  launch: not worth a captured, updated graph).
- **DFlash2 as Qwen's drafter, an option** (incoai's Qwen3.8-Flash-Next-DFlash2, Apache-2.0; tools/convert/
  dflash2_gguf.py makes its 0.64 GB Q8_0 GGUF). A pack whose `drafter` is that file drafts with it: a block of 7 drafts
  from one drafter pass, fed the target's own layers 5-45. Its drafts are the reference implementation's (511 of 511,
  test_q4x_dflash_gpu) and the answer's bits are the target's whatever drafts. The MTP head stays the default - on real
  agent work it wins. Measured at low-power, 256 tokens decoded each, two rounds: on a chat prompt DFlash2 54.9 tok/s
  and 1.29 J a token against MTP's 45.4 and 1.57 (+21%); on prose 39.4 / 1.97 against 44.0 / 1.73 (-10%); on 16
  points of real rig sessions (tools/bench/rig_replay.py: an agent's turn, its tool calls and results, Qwen's chat
  template) 41.7 / 1.83 against 45.8 / 1.67 (-9%, ahead on 3 of 16).
- **Fixed: Qwen's steps of 9 to 16 tokens were not always the same bits.** The MoE's expert tables (one kernel's
  block) read each scan's total from the last expert's place while that expert's own thread made it exclusive - no
  barrier between. Read after, the totals came up short, and the last expert's slots and entries were cleared as past
  the live ones: the tokens that picked expert 511 got its stale output. It happened at random, a few times in a pass
  of such steps, beside the shared expert on the second stream. Steps of 4, 6 and 8 tokens (decode's and MTP's
  sizes) and prompt-sized steps were not seen to in the runs made, but the race was in the kernel for any step.
  Since 0.5.10. A barrier (`test_q4x_forward_gpu`: the 256 tokens as steps of 9, each one's rows the
  one batch's bits - 3 of 3 runs failed without it). Found building DFlash2's rollback test.
- **tools/bench/energy.py takes a window shorter than the power samples' spacing** (a 43-token prompt's quarter
  second): the two samples around it, when they are one spacing apart. A window with none near it is still refused
  (the csv not the run's).
- **Qwen's n-gram table can stay on the SSD** (osmos-serve `--stream-ngram`, `"stream_ngram": true` in osmos.json),
  as DeepSeek's Engram does. The table (`per_layer_token_embd`, 26.8 GiB of UD-IQ3_XXS) is read a step's rows at a time
  (16 rows of 90 bytes a token) by 64 readers while the GPU runs the layer before the one that needs them, then
  gathered as the held table's: the same bits (`test_q4x_ngram_gpu`: a 3,000-token prompt and 8 decode steps). The
  GPU memory it took is left to the system: 86.3 -> 59.4 GiB for UD-IQ3_XXS. Measured at low-power (two rounds):
  prompts the same (2K 731-768 tok/s against 748 held, 16K 695-699 against 677), decode 0.5-2.5% slower (26.2-26.3
  against 26.5; after a 2K prompt 25.8-25.9 against 26.4; MTP-drafted 44.5-45.2 against 45.2), the page cache warm or
  cold alike. Off by default for UD-IQ3_XXS; the larger Qwen quant's pack will need it.
- **`--fill`: the RAM osmos keeps free is the user's to set.** 8 GiB by default, as before (room for an editor, a
  browser, language servers and the agent harness beside the model); osmos-serve `--fill GiB`, or `"fill_gib"` in a
  pack's `osmos.json`, sets another, 0 or more. Past what the machine can keep free, the smallest build runs (the
  dense weights, every expert streamed) and a NOTE says so. The saved conversations' RAM stops at the same line.
  Measured on UD-IQ1_M: `--fill 4` sized the cache 4.2-4.6 GiB larger. The output's bits are the same at any value.
- **Measured, and left as they were** (DESIGN.md "0.5.12"): a decode token's memory traffic by kernel (the dense
  weights read exactly once a token, once a round drafted); the expert cache registered coarse-grained (7.5% fewer
  requests into the memory fabric, ~1% faster at best, reverted: not worth a coherence hazard); a verify's rejected
  drafts' experts demoted in the cache (4.5% slower: they are the next round's experts); the drafting floors on
  UD-IQ2_XXS (0.1 and 5 a round still the best).

## [0.5.11]: nothing out of the format reaches a client; measured at low-power

The first outside report (#25): an agent's tool call that DeepSeek's own parser takes was refused, and osmos-api
answered with its markup. Fixing it led to an audit of every path a completion takes to the client, and of the
prompt's tokens. The release is measured at `low-power` (~70 W), where an agent's work costs half the energy.

- **DeepSeek's tool calls parse as DeepSeek's own parser does** (issue #25, reported by @ucotman with a repro, a
  control experiment and numbers from a second gfx1151 - thank you). An invoke with a blank line after its
  name (`name="mcp">\n\n`) is taken, as the reference's regex takes it (Python's `$` matches before one trailing
  newline), and a parameter's `<\n` too. Nothing more: the blank lines and spaces the reference refuses are refused.
- **A turn the parse refuses is an error, never an answer.** osmos-api sent a completion out of the format as its
  text (content, finish "stop"): a refused calls block's markup, a stray special token's text, an empty answer when
  the turn ended before `</think>`. An agent read that as the answer and sent the turn again. Now any turn that ends
  out of the format is a 500 with the parse's reason (a stream's error event, no `[DONE]`), DeepSeek's and Qwen's.
  The stream never sends a special token's text the parse refuses: it stops at it as at a calls block. A completion
  cut by max_tokens is still "length", its text as it is - streamed, now the same text as the whole answer's (the
  bytes held back before a cut were dropped from it).
- **A client's text can't forge the prompt's turns.** The prompt was rendered and then tokenized with every special
  token's text matched, so `<｜User｜>` or `<|im_start|>` in a message or a tool's result (a fetched page quoting a
  chat) became the real token. Now a special token is cut only where the template put one: the request is rendered
  again from its strings defused (one bit of each special token's text flipped, `tokenizer_defuse`), and that
  render's tokens are the prompt's (`tokenizer_encode_shaped`). A call's arguments sent as a JSON string are defused
  as the object the template reads. A prompt with no such text is the same tokens as before.
- **The MTP head's drafts are the same every run.** Their confidences varied run to run in their low bits (the
  output never did, nor the main model's logits: every verify's row 0 the same bits at every position). Two causes:
  - **A race on the pinned token buffer.** The head's seed copies its tokens to the GPU from the buffer the next
    step writes too, and returned without waiting. With the GPU busy, the next draft's token was written over the
    seed's before its copy ran. Now each copy marks its end (`pin_free`), and a writer waits for it first. The wait
    returns at once unless the copy truly hasn't run, so speed is unchanged (low-power, 3 rounds: plain 26.28
    against 26.39 tok/s, drafted 44.43 against 44.29).
  - **Unwritten memory read at position 0.** A conversation's first seeded row took the head's pending h when
    `pend_pos == p - 1`. A new sequence has no pending h (`pend_pos -1`), which at position 0 is `p - 1` too, so
    it read memory never written, in place of zeros.
  - `test_mtp_seed_gpu`: a GPU held before the seed, and a sequence made where another was let go, each the
    reference's drafts bit for bit. Each fix taken out fails its case. Four traced runs of the bench now draft
    the same, round for round.
  - `Q4X_BENCH_TRACE` also prints each verify's row-0 logits hash and the whole verify's.
- **Qwen's small steps keep the GPU busier** (decode, a verify). Same output bits; plain decode +1.8%, drafted +1.4 to
  +2.8% (low-power, 3 interleaved rounds against 0.5.10: 26.76 against 26.30, 44.89-45.53 against 44.28):
  - **Latency-bound work beside the main stream** (the second stream the shared expert already uses): each mixer's
    inject (4 rows), the DeltaNet's alpha, beta and gates, the attention's QSA indexer (its keys and picks). Each
    waited for right before its first reader. Only a matvec's work goes there: an mm would write the f16 buffer
    the main stream's matmuls read (a model whose weights take the mm path keeps them on the main stream).
  - **The greedy pick split across blocks** (`q4x_argmax`): one block a row scanned 248,320 logits in ~160 us. The
    same id on every row (ties, NaNs, a row of -inf: `test_q4x_mtp_ops_gpu`).
  - **F32 and BF16 matvecs at 2 to 8 tokens** keep 2 chunks in flight a lane (1 before): the mixers' inject 13.2
    -> 9.1 us at 4 tokens. The R / U parameters change no bit.
- **The tests' GPU delay was ~20x short** (`q4x_spin` counted the shader clock as 100 MHz): its "2 ms" was ~100 us,
  so the second stream's delay tests could pass without a wait. Now `wall_clock64` at the device's rate. With it,
  each new wait taken out fails `test_q4x_forward_gpu`.
- **Measured at low-power** (2026-11-09, means of interleaved rounds; README), against Maya 1.1.57 (DeepSeek) and
  llama.cpp 7d7f028 (Qwen). Agents (UD-IQ1_M, drafted): 485 s against 653, 3.42 J an answer token against 4.75 at
  56 W, 8.2 GiB of RAM left free against 2.2. UD-IQ2_XXS decode plain 13.5 tok/s against 8.9, drafted 24.8 against
  9.9, 0.064 / 0.082 GB of SSD a token against ~0.17 / ~0.18. Qwen prompts +36 to +40% (1.8x at 64K), decode at 16K
  +19%, MTP-drafted 45.5. Every answer and perplexity the same bits as 0.5.9's. Against 0.5.9 at `performance`,
  the agents bench 20% slower at half the energy an answer token (7.03 J); Qwen's decode the same at both.
- **0.5.9's README had llama.cpp's two Qwen cache types swapped:** f16 is 2.7169 / 2.2718, q8_0 2.7110 / 2.2693
  (llama.cpp's own log lines, K (f16) / K (q8_0)). osmos's 2.2732 at 16K is above both, not between them.
- `test_q4x_overflow_gpu`: a step whose activations pass f16's range (an overlay with every scale f16's largest)
  gives no token, and a clean forward after it the clean token.

## [0.5.10]: a turn doesn't end before its answer

A session on 2026-11-08 hit an empty turn: Qwen3.8 closed its thinking and ended the turn at once, 18 tokens of
reasoning and no reply. osmos decodes greedily, so each of rig's resamples was the same empty turn.

- **No end of turn before the answer has begun** (osmos-serve `--answer-after`, `osmos/text/answer.h`). While a
  turn's tokens since `</think>` are whitespace alone, an end-of-turn token isn't taken: the row's best other token
  is (`osmos_greedy_except`). It's one rule on a row's tokens and logits, applied at every pick (the plain step, a
  drafted round's verify, a `--parallel` round, the first pick after a prompt), so drafting keeps its bits.
  osmos-api passes its dialect's `</think>`, so every pack has it. A prompt in plain mode ends in an empty think
  block, so the rule covers it too.
- `tools/serve/answer_test.py` makes the failure on purpose on real Qwen: the model's natural next token made an
  end. Without the rule the turn ends there; with it the turn goes on, the same tokens one conversation and
  `--parallel`, plain and drafted. It covers the pick after the prompt and mid-decode, and each of the five call
  sites taken out fails it. `tests/test_answer.c`: the rule on a hand-made vocabulary and on both real tokenizers
  (DeepSeek 129 whitespace tokens, Qwen3.8 422).
- **Qwen's rig efforts are its template's names:** `low`, `medium`, `xhigh` (the default). `high` was the
  template's alias for `xhigh`.

## [0.5.9]: Qwen abliterated, ready for another shape; measured against the latest Maya and llama.cpp

Every stream the same bits as 0.5.8 (DeepSeek's and Qwen's).

- **Qwen abliterated** (`--abliterated` on both Qwen packs): huihui-ai's patch for unsloth's Qwen3.8 quants, turned
  into an overlay the engine reads (`tools/install/overlay_q4x.py`: the variants of our types, XOR-decoded, under the
  model's names - 96 tensors, 703 MB). The installer makes it from the patch and its key at their pinned commit and
  checks the result's SHA-256 (a manifest file can now be derived). Perplexity +0.33% (8K) / +0.59% (16K).
  `osmos-api`'s `overlay`, `q4x_bench` / `q4x_ppl`'s `OVERLAY` take it; a conversation kept with it is not loaded
  without it (the state's identity).
- **The Qwen loader refuses what the kernels cannot run**, the key named, instead of a step failing later: an
  attention head other than 256, a DeltaNet state other than 128, an indexer head other than 128 or more than 4 of
  them, more than 16 query heads a key head, a conv past 8 taps, an expert width not whole tiles, n-gram heads not
  the hidden width, an n-gram table in a type its kernel does not decode. Two of these were latent reads past a
  buffer (the indexer's width, the n-gram width) - for a model of other shapes than Qwen3.8's (Qwen4).
- Qwen's decode profiled (DESIGN.md, "0.5.9"): at its bits it is near what this design reads it at - the dense
  matmuls at 170-220 GB/s, the router's 40 us the shared expert beside it; a 3.5% faster expert path declined (a
  decoded token would no longer be a prompt's bits).
- **Measured against the latest of each** (2026-11-08, `performance`, the means of two interleaved rounds; README):
  - **Maya 1.1.56 (7bf15ac, rebuilt and calibrated), DeepSeek at 64K:**
    - Prompts +24 to +54% on UD-IQ1_M and UD-IQ1_S, drafted decode +23 to +29%. Plain decode +6% on UD-IQ1_M, a tie
      on UD-IQ1_S. Perplexity 2.4579 / 2.5006 against Maya's 2.4621 / 2.5065.
    - UD-IQ2_XXS, the quant that fits memory the least: plain decode +39% (14.4 against 10.3), drafted 2.2x (26.5
      against 12.0), 2K prompts +21%, 8K a tie. osmos reads 2.5x fewer SSD bytes a token (1.9x drafted).
      Perplexity 2.4492 against 2.4512.
    - Agents (UD-IQ1_M): 405 s against 551, 7.03 J against 8.87 an answer token, with 8.2 GiB of RAM left free
      against 2.8.
  - **llama.cpp 7d7f028, Qwen3.8:**
    - Prompts +50 to +56% at 2K to 16K, 1.9x at 64K. Plain decode +5%, and +15% at 16K depth.
    - Perplexity between llama.cpp's f16 and q8_0 caches.
    - Qwen's prompts in that session were 873 tok/s at 2K and 709 at 64K, against 0.5.5's 903 and 727 (16K level,
      811 against 810). No regression: 0.5.8 and 0.5.9 measured again afterwards, three interleaved rounds of the same
      command, give 900-908 each. The session read low for a reason not found (it ran right after the DeepSeek
      runs). The llama.cpp table keeps the session's numbers, since llama.cpp was measured under the same conditions.
- **DeepSeek loads read the warm experts once.** The `auto` budget is found by building the forward several times
  (`fit_sized`), and since 0.5.8 each build read the whole warm set from the SSD. On UD-IQ2_XXS that was about 600 GB
  and 125 s at load for a 107 GiB budget. The warm set is now read at the first step, so sizing builds read only the
  dense weights. From start to the first answer: 54 s, against 123-131 s. The same cache at the first step, so the same speed and the same bits
  (`test_warm_gpu`).
- **rig names the packs by model.** `deepseek-1017-ud-s`, `-m` and `-l` (UD-IQ1_S, UD-IQ1_M, UD-IQ2_XXS), and
  `qwen3.8-flash-next` (`-1m` for the 1M pack), in place of `osmos-<pack>`. Aliases: `ds-s` / `ds-m` / `ds-l` (the
  three DeepSeek rows no longer share `osmos`), `qwen` / `qwen-1m`. Installing again replaces a 0.5.8 row, keeps its
  port, and moves rig's default if it was on the old row.
- `oracle/qwen_dump` refuses an output directory it can't write. Before, it crashed after computing its perplexity,
  and the number was lost.
- `q4x_bench`: `Q4X_BENCH_TRACE` prints each round's drafts and their probabilities exactly, to compare two runs.

## [0.5.8]: the membrane - one cache for every expert

Every stream the same bits as 0.5.7 (each benchmark's hash, every pack). Against 0.5.7's build the same session
(2026-11-08, `performance`, each pack's 1M context, auto budgets, two interleaved rounds):

| | 0.5.7 | 0.5.8 | |
| --- | ---: | ---: | ---: |
| UD-IQ2_XXS drafted, the three answers | 31.1 / 31.7 s | 29.9 / 29.9 s | -4 to -6% |
| UD-IQ1_M drafted | 23.2 / 23.3 s | 22.3 / 22.3 s | -4% |
| UD-IQ1_S drafted | 19.1 / 19.0 s | 18.7 / 18.7 s | -2% |
| UD-IQ2_XXS, agents' mix (prompts and answers) | 91.2 / 92.1 s | 85.7 / 85.5 s | **-6 to -7%** (8K prompt +11 to +15%) |
| UD-IQ1_M, agents' mix | 65.4 / 65.5 s | 65.4 / 65.6 s | level (answers -2%, prompts -3 to -5%) |
| RAM left free (lowest) | 6.9-7.7 GiB | 8.1-8.9 GiB | the 8 GiB rule kept |

The mix: q1, an 8K document, q2, a 2K document, q3, prompts in 2K steps. At each pack's 1M context: UD-IQ1_S 19.5
plain / 42.7 drafted tok/s, UD-IQ1_M 17.6 / 35.1, UD-IQ2_XXS 14.3 / 26.0 (the installer's titles).

- **Every expert in one cache, by recency** (the membrane). The resident set keeps the dense weights alone; the
  budget's experts are read into the pool at create and stay or go by use - stale first, then the least recently
  released - an expert of the read's size first, its memory reused (the layers' experts come in 5-7 sizes: by
  size, no block has to be found). Today's fixed set and its swaps are gone. The same 128 decoded tokens a second
  time wait on no read (0.5.7: 36).
- **Prompts pass through.** A prompt's step reads into a pool of its own (0.5.7's: two layers' streamed experts), uses
  the cache's experts in place without reordering them (`pool_pass`), and a decode copies an expert it finds there
  into the cache (`pool_place`) - a 2K prompt between two decode steps costs the second none of its experts.
- **A prompt reads ahead only what the next layer picks**: the next router on this layer's input, every token's 6,
  their union (`ahead.h`) - 98.9% of the experts it will read, against a read ahead of every cold expert of the next
  layer, 41% of which were never picked. A prompt is SSD-bound (7.1 GB/s): the 8K prompt reads 132 GB, not 154.
- **The budget leaves 8 GiB of RAM free** (`fit_room`, `FIT_RAM_FREE`): on this APU the GPU's free memory counts the
  pool's registered pages, so 0.5.7's sizing counted the pool twice and still left under 8 GiB. auto budgets are
  0.9-1.8 GiB smaller; the cache's better use of them is the speed above.
- Reads complete into the pool that asked (`reads_fetcher(r, pool)`, `reads_pump`'s pools); `pool_unit_bytes`.
- API: `forward_swaps` and `OsmosStats.swaps` removed (no swaps); osmos-serve's `STATS` line and dbench's lose them.
- Measured and not kept (DESIGN.md, "0.5.8"): admission (2Q: +16% misses; TinyLFU, ARC, LIRS: no better than LRU),
  one LRU for all sizes (the arena's holes: 3-4 evictions a read), prompts borrowing the cache's cold end (by size,
  it took the warm start), a protected share of the warm start for prompts (decode +56% misses at a quarter).
  Belady's optimum, the future known, is 56-62% fewer misses than 0.5.8 - out of reach without knowing it.

## [0.5.7]: stale experts out first

Every stream the same bits as 0.5.6 (each benchmark's hash, every pack, plain and drafted). Measured 2026-11-08,
`performance`, each pack's own 1M context, the three questions x 256 tokens, the old and new builds interleaved over
two rounds:

| | 0.5.6 | 0.5.7 | |
| --- | ---: | ---: | ---: |
| UD-IQ2_XXS drafted, tok/s (the three answers' decode) | 21.2 (36.4 s) | 24.6 (31.3 s) | **+16%** |
| UD-IQ2_XXS plain | 13.7 | 13.8 | the same |
| UD-IQ1_M drafted / plain | 33.1 / 17.2 | 33.9 / 17.1 | +2.4% / the same |
| UD-IQ1_S drafted / plain | 41.8 / 19.5 | 41.7 / 19.3 | the same / -1% (both rounds) |

(0.5.6's column is the old build in the same session; its installer titles, single runs, read lower: UD-IQ2_XXS
drafted 19.3.)

- **Stale experts go first** (`pool_now`). The pool's room went to the expert wanted furthest ahead - Belady's
  choice for a prompt, whose every step visits each layer's experts. A decode's expert not picked again on the next
  token kept its past "wanted at", so it counted as wanted soonest: those piled up, evicted last, while the experts
  just used went first - and a guessed read, which may only take room from experts wanted after it, could take none
  of theirs (28% of UD-IQ2_XXS's refused). An expert past its time is now stale: out before any still wanted, the
  least recently released of them first; a read ahead is stamped with the next layer's visit, not this one's. With
  the guess off, UD-IQ2_XXS drafted waits on 18% fewer reads (10,555 -> 8,673) and decodes 12% faster on this alone.
- **UD-IQ2_XXS's pack turns the guess off** (as the IQ1 packs run): on the new pool the guess no longer pays - its
  top 6 read 14,000 experts a run, 65% never used, their reads in the SSD's queue ahead of the ones waited on; off,
  top 1, 2 and 3 within 2% of each other, top 6 9% behind. The guess stays a pack setting.
- Measured and not kept (DESIGN.md, "0.5.7"): a wider guess (top 10: -40%), an expert-transition table (learned in
  run order: its trusted predictions are experts already resident - no miss caught the router did not), votes across a
  verify's tokens (rank alone does as well).

## [0.5.6]: conversations kept by default, and UD-IQ2_XXS

Every 0.5.5 stream the same bits (DeepSeek's three questions, both packs; Qwen's prompts and decode). Measured the
same session (2026-11-08, `performance`, 64K context, three questions x 256 tokens; perplexity over 8,191 tokens):

| | UD-IQ2_XXS (new, slow) | UD-IQ1_M (quality) | UD-IQ1_S (speed) |
| --- | ---: | ---: | ---: |
| Decode, plain / drafted, tok/s | 14.0 / 21.3 | 17.3 / 33.6 | 19.5 / 40.5 |
| Drafts accepted | 67% | 70% | 72% |
| Energy a token, plain / drafted | 8.39 / 4.76 J | 7.67 / 3.85 J | 7.02 / 3.37 J |
| Perplexity (abliterated) | 2.4492 (2.4571) | 2.4579 | 2.5006 |

Qwen against 0.5.5: prompts 2K / 4K / 16K 905 / 875 / 806 tok/s, decode 27.1 plain and 46.1 with MTP (0.5.5: 27.1 /
45.9).

- **The UD-IQ2_XXS pack** (`ud-iq2_xxs`, the slow one): unsloth's UD-IQ2_XXS with the MXFP8 Engram table, DSpark,
  UD-IQ1_M's pick profile, the guess on, huihui-ai's abliteration overlay optional. The best perplexity of the three
  and the slowest decode: its experts 18% larger than UD-IQ1_M's, so more misses read from the SSD, and a drafted
  round waits on them most (the power falls to 100 W as the GPU idles; the energy a token rises). 0.5.7's work.
  At the packs' own 1M context: UD-IQ2_XXS 13.9 / 19.3 tok/s, UD-IQ1_M 17.2 / 33.2, UD-IQ1_S 19.4 / 41.5 (the
  installer's titles, the IQ1 packs' last taken in 0.5.x's first builds: 16.0 / 28.6, 18.8 / 37.5).
- **Kept conversations on by default** (osmos-serve, so osmos-api and the packs; `OSMOS_SLOT_KEEP=0` turns them
  off). A conversation that loses its lane to another is set aside, then taken back reading only its new tokens -
  the bits of one never set aside (`tools/serve/slot_test.py`, both models). A 12K-token turn taken back: DeepSeek
  3.5 s against 30.5 read from token 0, Qwen 2.8 against 19.5 (low-power). maya's logs of the operator's agents:
  4,533 conversations resumed, most 32K-190K tokens - each a full re-read with slots off.
- **The store holds RAM by bytes, and a conversation past it streams**: RAM available after the build less the 8 GiB
  kept free; a set-aside that fits goes to RAM (the store takes the saved state over, no copy), one that does not is
  written straight to its slot file in 4 MiB pieces, and a take-back reads it back the same way - a state of any size
  through 4 MiB of host memory (`oseq_save_to` / `oseq_load_from`; `OSMOS_SLOT_RAM_GB` lowers the RAM room). With
  DeepSeek loaded the room above 8 GiB is 0-5 GiB, so its long conversations (~320 MB at 190K tokens) would otherwise
  not have been kept. Qwen's state is ~118 MB fixed plus ~14.6 KB a token (2.9 GB at 190K tokens).
- **UD-IQ2_XXS's types on every expert path**: Q2_K (new) and IQ3_XXS's int8 lanes (GPU and CPU), each bit for
  bit against gguf-py or an independent replay of the lane's contract, on random blocks and the quant's own tensors.
  Q2_K is the lane contract's first type with a minimum (`lane_q8_part_min`). The quant loads and answers sanely
  (its numbers in the bake-off, at performance).
- **IQ2_XXS / IQ2_XS f16 decode**: a block whose f16 scale is -0 decoded +0 where gguf-py has -0 (256 of 3.67 M
  values on UD-IQ2_XXS's IQ2_XS; a multiply fused with its rounding). Fixed with the sign folded into the existing
  xor - no barrier: DeepSeek prompts +~1% (377 against ~374 tok/s), every stream the same.
- **The CPU lane runs** (opt-in, off by default): since 0.3.0 it crashed on its first job - it mapped the experts'
  buffered files while the pool reads through their O_DIRECT twins, so no expert's file matched. Either now matches,
  one it never mapped refuses the lane by name, and `test_lane_gpu` runs on the UD quants. Its threads can be pinned
  (`cpu_lane_create`'s cores; dbench's `CPU_CORES`, e.g. `0-1,8-9`: two cores a CCD). Measured on UD-IQ2_XXS and not
  turned on: a miss is still an SSD read wherever it is computed (DESIGN.md, "the CPU, the box's layout").
- `agent_bench.py --lanes N --slots on|off` (more agents than lanes; the bench's slots on the SSD, removed after),
  `slot_test.py --b-file` (Qwen's prompt files overlap: the test refuses texts that share a start).
- Measured and not kept (DESIGN.md, "0.5.6"): the drafter's rows chained on the GPU (+0.2%), Q6_K's wide loader, the
  small tiles' variants; drafts copied from the context (3-5% at most against the drafters: priced by the measured
  verify widths).
- `test_overlay_gpu` now skips on this box (its reference, huihui's patched copy, removed).

## [0.5.5]: faster kernels, the same bits

Every token the same bits as 0.5.4 (each benchmark's hash, both models). Against a 0.5.4 build, the same session
(2026-11-07, `performance`, two rounds):

| | 0.5.4 | 0.5.5 | |
| --- | ---: | ---: | ---: |
| Qwen prompt, 2K / 8K / 16K / 64K tokens | 835 / 744 / 717 / 652 | 903 / 831 / 810 / 727 | +8 to +13% |
| Qwen decode, plain / MTP drafted | 23.5 / 40.1 | 27.1 / 45.9 | +15% / +14% |
| DeepSeek UD-IQ1_M decode, plain | 16.3 | 17.1 | +5% |

- **The prompt's GEMM** (`kernels/mm.h`'s gemm_kernel): a block 64 rows x 256 tokens, each weight slab decoded once
  into LDS and shared by its waves, double-buffered; the K split's partitions walked in turn into a running sum -
  the order of the sums the tile's, so the same bits. Q6_K / Q8_0 prompt matrices +21-40%.
- **A token's A operand in registers**: at a decode token the weights decoded straight into WMMA's operand, no
  LDS - more waves resident, the same chain (Q6_K's long rows, Q8_0, IQ4_NL / IQ4_XS; by type and slab).
- **Qwen: the shared expert on a second stream** beside the routed experts at small steps (decode, a draft's
  verify); a test forces the order so a missing wait cannot pass.
- **Qwen: a step past 2,048 a layer's part at a time** (the cache-friendly 2K sub-batches) and its routed experts over
  the whole step; the experts' activation written straight as the down's f16. The Qwen pack reads prompts in 4K
  steps (+6 to +14% on long prompts, decode the same, +4 GiB).
- Measured and not kept (DESIGN.md, "0.5.5"): a fused gate + up expert kernel, a post-prompt resident-set settle
  for DeepSeek, HIP graphs, wider loads, an Infinity Cache prefetch stream, wave64 kernels (WMMA's bits the same,
  the speed a wash), DeepSeek's shared expert on a second stream; and int8 (its per-block scales cap it below f16
  on RDNA 3.5).

## [0.5.4]: Qwen's long prompts, and what does not help

- **Qwen: the experts' tables placed an expert a block** for a step of more than 256 picks (a prompt's): a 16K prompt
  +2.8% (against a v0.5.3 build, two interleaved rounds: 701 / 649 -> 716 / 673 tok/s); decode and 2K / 4K prompts
  unchanged (decode 23.65 against 23.67 tok/s, a 2K prompt 785 against 786); every hash the same as 0.5.3's.
- **osmos-api: a pack's `max_tokens`** (osmos-serve's `--max-tokens`, a prompt step's tokens), unset by default. The
  DeepSeek packs keep 2K steps: at 4K a 4K prompt +10% and a 16K +18%, drafted answers -1 to -2%; at 8K +8% / +27%,
  but -6 to -10% drafted (the step's buffers ~4 GiB of the experts' budget at 1M context).
- Measured and not kept (DESIGN.md, "0.5.4"): the dense mm with more rows a block, with a decoded slab shared by more
  tokens, and on weights decoded to f16 first (each the same bits, each slower); the matmuls' f16 a step's whole
  (parked: 8K steps level with 2K for Qwen, their activations past the cache).

## [0.5.3]: measured against Maya 1.1.56

- Docs: DeepSeek measured against Project Maya 1.1.56 on the same files and session (README, the one-pager): prompts
  +9 to +27%, drafting +18 to +21%, plain decode a tie, the agents bench 20% less time and 21% less energy at ~3 GiB
  less memory, perplexity at or below Maya's (2.4579 / 2.4649, 2.5006 / 2.5023). The credits name the author's Maya
  pull requests the engine carries (#643, #356, #587).

## [0.5.2]: Qwen at a million tokens

Qwen3.8-Flash-Next's context to **1,048,576 tokens** with YaRN - the model card's static YaRN, factor 4 over the
native 262,144 - as a pack of its own, `qwen38-ud-iq3_xxs-1m` (the same files; its rig row's alias `qwen-1m`). The
262K pack is unchanged: its rotation, and every token, 0.5.1's bits.

- **One rotation** (`q4x_rope`, `kernels/rope.h`): plain to the native context; past it llama.cpp's YaRN (ext 1,
  beta 32 / 1, the pair's magnitude 1 + 0.1 ln(factor)) for every rotation - the attention's, the indexer's, the MTP
  head's. Held to llama.cpp's own at positions 0 and 700,000 (`qwen_dump`'s `QWEN_DUMP_YARN`, `QWEN_DUMP_POS0`).
- **The context's own forward**: its rotation in its identity (a 262K state is not a 1M one's); 1M's cache ~13.6 GB,
  ~93 GB of GPU memory in all.
- `q4x_ppl` and `q4x_bench` take a forward's context (`Q4X_PPL_CTX`, `Q4X_BENCH_CTX`).

Measured (2026-11-06; DESIGN.md, "0.5.2: YaRN to a million positions"): a 394,045-token document's fact recalled
355K tokens back, word for word (the prompt read at 414 tok/s). On short text YaRN costs what the card says it may:
perplexity 8K / 16K 2.7256 / 2.2839 (plain 2.7143 / 2.2732; llama.cpp's YaRN on its Q8_0 cache 2.7196 / 2.2911), a 2K
prompt 745 tok/s (810), drafting 34.9 (40.4: the MTP head's acceptance 59 -> 50%) - the 262K pack the default.

## [0.5.1]: Qwen's prompts, faster

Qwen3.8-Flash-Next's prompts **13% (2K) to 28% (64K) faster**, its decode 2.6%, every token the same bits as 0.5.0
(each benchmark's hash, every length). Profiled with rocprofv3, each change A/B'd at low-power against a v0.5.0 build
(DESIGN.md, "0.5.1: decode and prompts, profiled"):

- **The attention's shared-memory bank conflicts.** Its V^T stores sent a wave's 32 lanes to two banks - a 16-way
  conflict on every store; V's lanes now run along the keys (conflict cycles 31x fewer, the kernel's cycles -45%). Its
  cache read 8 values a load and a block ahead in registers.
- **The DeltaNet's**: a lane's q / k half and its pair's on one bank; one float of padding apart.
- A block's output added to the residual in the next mixer's norm launch (`q4x_hc_combine_norm`): ~100 launches a
  token fewer.
- `test_mm_gpu` holds and times Qwen's mixer matrices.

Measured and not kept: the attention's scores once a 64-key round (slower: half the blocks a CU), its dims split over
the waves (moved the bits for 1.4%), the Q8_0 mixers' K split across blocks (slower than unsplit). DeepSeek
unchanged - its code and its outputs.

At `performance` (2026-11-06; README):

| Qwen3.8 UD-IQ3_XXS | 0.5.0 | 0.5.1 | llama.cpp |
| --- | ---: | ---: | ---: |
| Prompt 2K / 8K / 16K | 700 / 591 / 561 | **790 / 714 / 696** | 520 / 489 / 463 |
| Prompt 64K | 501 | **640** | not measured |
| Decode plain / drafted | 23.1 / 39.5 | **23.7 / 40.5** | 26.2 / not measured |

## [0.5.0]: Qwen3.8-Flash-Next

A second model family behind the engine interface: **Qwen3.8-Flash-Next** (`qwen4exp`, ~177B, 512 experts), unsloth's
UD-IQ3_XXS with the model's MTP head drafting, through osmos-serve, osmos-api and rig. Held as DeepSeek is: each block
against llama.cpp's own tensors, perplexity at or below llama.cpp's at 2K and 8K (16K: +0.05%, within the spread of
its own two caches), and a token's bits the same however it is batched, drafted or shared with other conversations.

- **The forward** (`src/q4x/`, `include/osmos/q4x/`): the Gated DeltaNet (36 layers, their states in rings 8 steps
  back), the gated residual streams, the n-gram embedding, the MoE (10 of 512, a step's experts read once for up to
  128 of its tokens), every matmul on the matrix cores with f16 activations at every token count.
- **QSA**, Qwen's sparse attention: a token's top 512 blocks of 4 keys by its indexer's score - llama.cpp's picks
  exactly; the dense attention's bits below 2,052 positions.
- **The cache in Q8_0** (~13 KB a token): the native **262,144-token** context. YaRN to 1M: 0.5.1.
- **Shared steps and drafts**: a batch's conversations one step, each expert read once for all of them; the MTP head
  drafts every lane at once.
- **Text**: Qwen's tokenizer (llama.cpp's qwen35 pre-tokenizer) and chat template (tools, reasoning), osmos-api's
  dialect by family.
- The engine: `oseq_draft_all` (a family's drafter on several sequences at once; DeepSeek's one at a time, as before).
- **The installer's pack** `qwen38-ud-iq3_xxs`: unsloth's 4 shards and the MTP head pinned at a commit with their
  SHA-256s, laid out with the head as its one GGUF (`drafter_kind: mtp`); each pack's rig row its own (packs.json's
  `rig`: Qwen's 262K window with 64K replies and its efforts low / medium / high, alias `qwen`; DeepSeek's rows as
  before).

Measured (2026-11-06, `performance`; README): prompts 2K / 8K / 16K **672 / 588 / 567 tok/s** (llama.cpp 520 / 489 /
463), 64K 500; decode MTP drafted **~40 tok/s**, plain 23.2 (llama.cpp 26.2); the agents bench (4 x 8) **292 s**
(DeepSeek UD-IQ1_M: 446 s).

DeepSeek unchanged: osmos-serve's token streams the v0.4.0 binary's on 16 requests (the five questions greedy and
drafted, a 2K prompt, a continued turn, four at once - `~/bench/v050-streams.log`); its GPU tests pass; UD-IQ1_M
plain 17.1 tok/s, drafted 33.6 (0.3.2's).

## [0.4.0]: one engine interface

osmos-serve now runs a model through one interface (`osmos/run/engine.h`: `Osmos`, `OsmosSeq`, `osmos_*`, `oseq_*`)
instead of DeepSeek's forward by name - the ground for a second model family (Qwen3.8-Flash-Next, designed in
DESIGN.md). `osmos_open` picks the family by the file's `general.architecture` and refuses any other by name.
DeepSeek-V4.1-Flash is the one family behind it, unchanged: osmos-serve's token streams are 0.3.2's on every request
checked (single and `--parallel`, greedy and drafted, conversation reuse), the agents bench level (447.6 s, 7.07 J an
answer token against 442.5 / 448.7 s, 7.07 J). No model, output or speed changes.

## [0.3.2]: the low-power round

Work cut at AMD's low-power profile, each change A/B'd there (interleaved builds, the answers' hashes compared) and
kept in its own commit only if no worse; then the whole release measured at `performance` against 0.3.0.

- The expert kernels (`kernels/q8.h`) ask for a SIMD's 16 waves (`amdgpu_waves_per_eu`): at 5-6 tokens an expert they
  took 98-107 registers and ran at 12, their memory's latency less hidden. 19 experts at 5 tokens, gate+up: 1,143 ->
  798 us; at 6: 1,543 -> 1,004; down at 6: 909 -> 563. 1-4 tokens unchanged; no bit moves. `tools/bench/q8bench` times
  the kernels on a layer's own experts.
- The drafter's greedy pick runs on the GPU (`ops_argmax`): a draft row's 129,280 logits (517 KB) are no longer copied
  to the host and scanned; the same drafts, ties to the lowest token as before. A row with a NaN now ends the drafts.

Measured and not kept (DESIGN.md): the resident set's swaps off (-39% drafted: they keep the text's experts in GPU
memory), `hc_post_dot` reading its weights once a block of tokens (slower: the re-reads hit the cache), the drafter's
head through `mm` (slower at 5 rows).

At `performance`, against 0.3.0 (0.3.1's drafting floors included), UD-IQ1_M / UD-IQ1_S, 256 tokens an answer to the
three bench questions:

| | 0.3.0 | 0.3.2 |
| --- | ---: | ---: |
| UD-IQ1_M drafted | 32.0 tok/s, 4.10 J | **33.6 tok/s, 3.87 J** |
| UD-IQ1_S drafted | 37.8 tok/s | **40.8 tok/s**, 3.35 J |
| plain (M / S) | 17.1 / 19.3 | 17.1 / 19.3 |
| prompts 2K / 8K (M) | 296 / 443 | 293 / 441 |
| agents (4 x 8, M) | 444.6 s, 7.01 J | 442.5 / 448.7 s, 7.07 J |

0.3.0's agents rerun beside 0.3.2's two, the same evening: level. 0.3.0's 433.2 s that afternoon was the box's state
then, ~2.5% faster (the profile switched twice between).

At low-power, UD-IQ1_M: drafted 29.3 -> 30.7 tok/s, 2.50 -> 2.35 J a token; plain 15.9 / 4.45 J -> 15.8 / 4.49 J;
agents 479.0 s / 3.78 J -> 481.3 s / 3.79 J an answer token. The answers hash as 0.3.0's throughout.

## [0.3.1]: drafting tuned for energy

DSpark's drafts are kept while each confidence is at least 0.1 and their product too (`DRAFTER_CONF_MIN` /
`DRAFTER_CUM_MIN` in `osmos/run/drafter.h`, one setting for osmos-serve and the bench), down from Maya's 0.5 / 0.5.
Every draft is verified by the trunk, so the setting changes only the cost: the answers' hashes are the same at every
value swept. Swept at the low-power profile (UD-IQ1_M, drafted, 0.0 to 0.8): 0.1 the least energy a token - lower
floors let more drafts reach a verify pass that runs anyway, and a floor above 0 still lets the drafter stop a hopeless
row early (0.0, no floor, costs as much as 0.5). Confirmed over two interleaved rounds against 0.5: 29.4 -> 30.65
tok/s, 2.51 -> 2.345 J a token (-6.6%). The agents bench, mostly reading, measured level (3.78 -> 3.84 J an answer
token, 479 -> 483 s: within a run's spread). `dbench` takes `DRAFT_CONF`, `DRAFT_CUM` and `DRAFT_MAX` for sweeps.

## [0.3.0]: less energy a token - the experts read straight into memory the GPU reads

The streamed experts are now read with `O_DIRECT` straight into registered host memory the GPU reads (the SSD's DMA
lands them; no CPU copy), instead of a buffered read into the page cache and a CPU copy into GPU memory. The readers
used ~48% of a core each, twelve of them, on an APU whose CPU and GPU share one package power limit: at that limit the
watts they no longer spend go to the GPU. The pool's memory is one registered arena (`mem/host_slots`, `mem/arena`),
each expert part read as its 4 KiB-aligned range with the kernels reading the slice inside it; a filesystem that
refuses `O_DIRECT` refuses loudly. The host's waits for the GPU spin in decode (short, 40 a step; a wake costs ~0.2 ms)
and sleep in a prompt's steps (long), by the step's size: the device is set to blocking sync at a process's start
(an event's own flag is ignored on ROCm 7.15).

No output changes: the bench's answer hashes are 0.2.0's. Measured on UD-IQ1_M, budget auto, at the box's low-power
profile (power-profiles-daemon's power-saver: a stock AMD profile) and at performance, against 0.2.0 the same day;
energy is the APU package's (amdgpu PPT), not the wall's:

| | 0.2.0 low-power | 0.3.0 low-power | 0.2.0 performance | 0.3.0 performance |
| --- | ---: | ---: | ---: | ---: |
| plain decode | 14.8 tok/s, 4.80 J | **15.9, 4.45 J** | 16.4 | **17.1**, 7.71 J |
| drafted decode | 25.8, 2.83 J | **29.3, 2.50 J** | 29.8 | **32.0**, 4.10 J |
| agents (4 x 8) | 527.2 s, 4.12 J | **479.0 s, 3.78 J** | 450.6 s, 7.25 J | **433.2 s, 6.98 J** |

an answer token's energy for the agents. Prompts at performance about level within the bench's spread (2K 281-300 ->
296, 8K 458-466 -> 443 tok/s), 0.31 -> 0.29 J a prompt token. At low-power osmos now drafts as fast as 0.2.0 did at
performance, at ~71 W against ~125. Direct reads take no page-cache hits: the forward waits on more reads (the
agents' 44,058 against 37,598) - a RAM tier for streamed experts is next.

`tools/bench/energy.py` turns `tools/power.py`'s samples and a bench's windows (`dbench` now prints them) into joules a
token; `OSMOS_STATS=1` prints osmos-serve's read waits at exit.

## [0.2.0]: the forward's reads on libevt

The forward's expert reads now run on [libevt](https://github.com/mrsirg97-rgb/libevt), the scheduler osmos-serve's
loop already used. The readers take the read needed soonest from libevt's priority queue - a miss the forward waits on
first, then reads ahead by when the forward will reach them - and a read ahead that becomes waited on moves to the top
in place (libevt's new `queue_update`). A finished read is an event the forward's thread runs. A miss is split across
the readers unless another miss is out; reads side by side are read whole, keeping the file's readahead. This replaces
a hand-built inbox (a mutex, a condition, an array and a "broken" flag) and two FIFO queues with a `hurry` that moved a
read between them - one scheduler for the project, not two. libevt's sources are built into `libosmos.a`, so every
test and sanitizer run covers them; libevt itself gained `cap_submit` and `queue_push` reporting refusals and an
in-place `queue_update` (c70c58c, 32988ad).

No output changes: which experts are read when is outside the arithmetic; the fingerprint tests and the bench's answer
hashes are unchanged. Measured against 0.1.3 on the same box and sizing (UD-IQ1_M, `performance`, budget auto):
decode level (16.4 plain, 29.8 drafted tok/s), prompts faster (292 -> 300 tok/s at 2K, 444 -> 466 at 8K); the agents bench (4 agents x 8 turns) 450.6 s against 0.1.3's 443.8 and
451.8 s, the forward waiting on reads 11.5% less (85.4 s against 96.5 s), 7.25 J an answer token against 7.30.

The first build held reads back in libevt's `cap` until the forward thread pumped - level alone, but 4% slower with
four agents (461 s), and neither a deeper cap nor letting misses past it fixed that: ordering the reads where the
readers take them did. `OSMOS_STATS=1` makes osmos-serve print the forward's read counters at exit, which found it.

Also measured, not built: a forward-chaining rule on routing transitions (expert e at one layer predicting f at the
next), from a recorded trace (`dbench`'s new `ROUTES_OUT`). It catches ~8% of the next layer's misses against the
router guess's 56%, at 20x the reads: 82% of misses are an expert's first pick in the run, which no learned count can
predict. `test_pool_gpu` runs on UD-IQ1_M again (it had skipped since the original files left the test box).

## [0.1.3]: the budget sizing keeps the headroom it promises

The first rig session on 0.1.2 left 0.61 GiB of GPU memory free, under the 1 GiB the sizing promises. Two things
the sizing did not expect: a resident expert takes about 6% more memory than its bytes, so a step could overshoot;
and the memory here moves in steps of about 0.93 GiB, so no budget lands inside a narrow window. The sizing now
measures what a GiB of budget really costs between builds, aims each step with that, keeps a bracket of the largest
budget that left the headroom and the smallest that did not, and never keeps a build short of the headroom when one
that left it is known. On this box the UD-IQ1_S pack sizes to 100.85 GiB with 1.54 GiB free; finding it takes more
builds, so the engine is ready in about 90 s instead of 40. Each sizing build is a line in the log now.

## [0.1.2]: rig thinks at max by default

The rig row the installer writes now carries `"effort": "max"` beside its efforts (`low`, `high`, `max`): rig sends
it as `reasoning_effort`, and osmos-api maps it to DeepSeek's highest reasoning effort (100). rig's `-effort` (or its
session's effort) picks another; osmos-api's own default for a client that names none stays `high` (75).

## [0.1.1]: the installer sets up rig when it is not there

`osmos_install.py --rig` used to write the pack's row into rig's config and assume rig was installed. Now, when no
rig is on PATH or in `~/.local/bin`, it installs it first: `tools/install/packs.json` pins a rig release (its tag and
its `install.sh`'s SHA-256), the installer fetches that exact script, checks the hash before running it - a script
that is not the pinned one is refused and never run - and runs it at the pinned version (rig's script verifies the
binary it downloads against the release's checksums). Then it registers the pack as before. Checked from a fresh
clone on a machine with rig removed: rig v3.5.0 installed, the pack registered as its default, and rig started
osmos-api, sized to the GPU, and answered - a plain prompt and a tool call.

## [0.1.0]: DeepSeek-V4.1-Flash on one Strix Halo, installed in one command, served over an OpenAI API

The first release. osmos runs DeepSeek-V4.1-Flash-1017 (~768B parameters) on a single AMD Strix Halo (Ryzen AI MAX+
395, gfx1151, 128 GB), deterministically: the same input gives the same output, bit for bit, whether it runs alone or
batched with other sequences, at any memory budget, decoded a token at a time or drafted, with an expert on the GPU or
the CPU. Each of those is a test that compares bits.

Two packs, both on unsloth's quants and their shared MXFP8 Engram table, both at a 1M-token context:
`ud-iq1_s` (speed: 18.8 tok/s plain, 37.5 drafted) and `ud-iq1_m` (quality: 16.0 / 28.6). huihui-ai's abliteration
is an opt-in overlay (`--abliterated`), applied exactly at load time. The drafter is DeepSeek's own DSpark, its experts
requantized to IQ2_XS (4.7 GB, down from 8): it and the packs' expert pick profiles are published at
huggingface.co/mrsirg97-rgb/osmos-evo-1017 (MIT) and pinned by commit and SHA-256 in `tools/install/packs.json`.

`tools/install/osmos_install.py ud-iq1_s --serve` checks the machine (the GPU, the GPU memory the kernel lets it map,
the tools, the disk), builds the engine, fetches every file at its pinned commit or uses the ones already on disk
(`--have`), checks every hash, lays out the pack and starts **osmos-api**: an OpenAI-compatible server in C
(`/v1/chat/completions`, streamed or whole, with tool calls and reasoning; `/v1/models`; `/health`), with the model's
own tokenizer and DeepSeek-V4.1's chat encoding byte for byte against their references. `--rig` registers the pack in
[rig](https://github.com/mrsirg97-rgb/rig) and asks before making it the default model.

The engine sizes its expert budget to the GPU it finds (`--budget auto`): it builds itself at its dense weights, then
again with the room left, but a 1 GiB headroom, given to experts, until it fills the machine - on any Halo, context,
number of conversations or drafter. A 1M context costs ~0.85 GiB of attention state: the indexer scores a prompt's
step in chunks, so no buffer grows with the step times the context.

Measured on one Halo against Project Maya 1.1.53, on the same files (README, DESIGN.md): prompts read 26% faster at 2K, 11-12% at 8K, 6% at 128K; drafted decode 6-8%
faster; plain decode a tie; Maya's 4-agent bench in 20% less time on 13% less energy an answer token.

`osmos-serve` keeps several conversations at once on one engine through [libevt](https://github.com/mrsirg97-rgb/libevt),
a submodule. CI builds and tests what runs without a Halo - the host library under AddressSanitizer, UBSan and
ThreadSanitizer, the tokenizer and chat encoding against their fixtures, osmos-api against a scripted engine, the
installer - and compiles the GPU code for gfx1151 in ROCm's image; the GPU and whole-model tests run on the box.
