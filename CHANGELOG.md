# Changelog

## [0.38.2]: Anthropic `/v1/messages` API, Native Hard Thinking Budgets & `--allow-host` / `x-api-key`

Adds Anthropic-compatible **`POST /v1/messages`** (streaming SSE + non-streaming JSON) and **`POST /v1/messages/count_tokens`** so Claude Code and Anthropic SDK clients (including `rig`'s `provider/anthropic`) talk directly to `osmos-api`, implements native **`osmos-serve` per-request hard thinking token budgets** (`reasoning_budget_tokens` and `thinking.budget_tokens`) across all 9 model dialects with zero re-prefill and full speculative drafting up to the budget boundary, and adds repeatable **`--allow-host <host[:port]>`** plus constant-time **`x-api-key`** authentication for reverse-proxy and Anthropic client deployments.

### Anthropic Messages API (`tools/api/{anthropic.h,anthropic_req.c,anthropic.c,route.c,http_write.c,answer.c,reply.c,chat.c}`)

- **`POST /v1/messages` (streaming SSE & non-streaming JSON):**
  - Translates Anthropic payloads (`system` string or text-block arrays, `messages` with `text`, `thinking`, `redacted_thinking`, `tool_use`, `tool_result` with `is_error` and empty/null content, base64 `image` blocks inside both `user` and `tool_result`, custom `tools` with built-in server-tool skipping, `tool_choice` `auto`/`none`, `thinking` `enabled`/`adaptive`/`disabled` + `budget_tokens`, `output_config.effort`, and tolerated metadata/cache-control fields) into canonical internal `Request` structs shared across all 9 dialects.
  - Reads what Claude Code sends: `role: "system"` turns inside `messages` (kept at their own place as a `<system-reminder>` user turn, so the cached prompt before them still matches), `output_config.effort` `low` to `max` including `xhigh`, and `ToolSearch`'s `tool_reference` results.
  - Emits spec-compliant named SSE events (`message_start`, lazy `content_block_start`/`content_block_delta`/`content_block_stop` with `thinking_delta`, `signature_delta`, `text_delta`, `tool_use` + `input_json_delta`, `message_delta`, `message_stop`, `ping`, and `error`; no `[DONE]`).
  - Reports uncached `input_tokens = prompt_n - cached` alongside `cache_read_input_tokens = cached` (deferring `message_start` until `PP` provides exact reuse so streaming clients never double-count cached prompt tokens), returns Anthropic `{"type":"error","error":{...}}` envelopes (`529 overloaded_error` with `Retry-After` on pool/queue saturation and `"prompt is too long: ... tokens > ... maximum"` on context overflow).
- **`POST /v1/messages/count_tokens`:**
  - Counts exact prompt tokens (including base64 vision grid expansion, cleanly releasing temporary image staging) without requiring `max_tokens` or invoking generation.

### Native Per-Request Hard Thinking Budgets (`include/osmos/serve/gen.h`, `src/serve/gen.c`, `tools/serve/{multi.*,round*.c}`, `tools/api/{dialect.*,request.*,engine_cmd.c,prompt.c}`)

- **`osmos-serve` in-lane budget enforcement (`GEN` `think_*` keys):**
  - Added declarative `GEN` keys (`think_budget`, `think_close`, `think_force`, `think_open`, `think_ban`, `think_force2`, `think_multi`) validated strictly in `gen_parse` and against `sv->vocab`.
  - Runs an in-lane state machine (`THINK_OFF` / `THINK_WAIT` / `THINK_IN` / `THINK_FORCE`) directly in `round.c`/`round_plan.c`: caps speculative drafts to `remaining - 1` while thinking, rolls back cleanly mid-draft if `THINK_WAIT -> THINK_IN -> THINK_FORCE` triggers inside an accepted speculative block, feeds the forced close/transition sequence in one `osmos_batch` pass (degrading cleanly to 1 tok/round on KV-full draft-strip), seeds the drafter, and applies a 1-step `osmos_sample_except` (`think_ban` + `sv->eos[]`) guard so budget cutoffs never return an empty answer.
- **`osmos-api` request & dialect wiring:**
  - Accepts `reasoning_budget_tokens` and `thinking.budget_tokens` (failing closed on conflicts, non-positive values, or disabled thinking) and resolves exact dialect token sequences for all 9 dialects — including **Muse-Glimmer** ATEM Harmony (direct `to=user<|message|>` without tools; `<|eom|><|start|>assistant to` + `think_ban` on `=self` + `think_multi=1` fallback with tools so Muse can emit tool calls, commentary, or a final answer).

### Reverse-Proxy `--allow-host` & `x-api-key` Auth (`tools/api/{cli.*,route.c,http_read.c,http_write.c,server.c,main.c}`)

- **`--allow-host <host[:port]>`:**
  - Repeatable up to 16 entries (strict RFC 1123 hostname, IPv4, or bracketed IPv6, with optional exact `:port` match; rejects schemes, paths, whitespace, and wildcards) so loopback `osmos-api` behind a reverse proxy accepts configured LAN `Host` headers while retaining DNS-rebinding protection.
- **Constant-time `x-api-key` authentication:**
  - Accepts `x-api-key: <key>` alongside `Authorization: Bearer <key>` (requiring both to match if both are sent to prevent header-smuggling), scrubs credential buffers after each connection, and includes `x-api-key`, `anthropic-version`, and `anthropic-beta` in default CORS preflight fallback headers.

### Verification

- **Host, E2E & Sanitizers:** `make tests` (`test_gen`, `test_serve_safety`, `test_api_safety`), full `tests/api/test_api.py`, `make asan` (ASan/LSan/UBSan), and `make tsan` all pass with zero warnings, leaks, or data races.
- **Live GPU & `rig` Anthropic E2E (AMD Strix Halo, `Muse-Glimmer-1.5-30B-INT4-Q4_K` + DFlash-2):**
  - Verified `--allow-host` + `x-api-key`, exact `64/64` hard thinking budget without tools (`80.0 tok/s`, full final answer), exact `32/32` hard thinking budget with tools (clean `get_weather` tool call), `/v1/messages/count_tokens` exact parity, `rig`'s `provider/anthropic` `TestLiveSmoke` (`PASS`, `0.67s`), and multi-turn `rig` streaming (`WithThinking(48)` + `WithCacheControl(true)` + `ToolCallEvent` -> `RoleTool` -> Turn 2 `790/818` cached prefix reuse).

## [0.38.1]: Hy4.1-Flash Prefill Engine (`858 tok/s` 4K, `786 tok/s` 128K), `mark_save_back`, DFly2.1 Fusion & API/Parser Fixes

Pushes **AMD Strix Halo (`gfx1151`)** lossless `Hy4.1-flash-INT4` prefill past `850 tok/s` — **`578.7 tok/s`** at 512 (`+21.1%` vs `v0.38.0`), **`858.2 tok/s`** at warm 4K (`+7.6%`), **`821.5 tok/s`** at 16K (`+8.2%`), and **`786.0 tok/s`** at 128K (`+9.4%`, `-15.6 s` per prompt) — adds rollback-ring prompt mark saving (`hy4_seq_mark_save_back`, eliminating the extra 1-token full-model tail prefill on every prompt in `osmos-serve`), fuses DFly2.1's low-rank logit correction and argmax (`-22.3%` on `corrections + head + pick`), fixes OpenAI `reasoning_effort` aliasing and trailing-whitespace tool-call parsing on Hy4, and drops total HIP spilling kernels from `118` → **`98`** (`0` new spills) while preserving **0-ULP bit-exact parity** against `v0.38.0` across all 6 tested model packs (`hy4.1-flash`, `nemochonk-nano`, `qwen4-35b-a3b-fp8`, `muse-glimmer-1.5`, `minicpm5`, `osmos1.7b`).

### Hy4 API & Chat Parser (`tools/api/request_family.c`, `src/text/chat_hy4_parse.c`, `tests/{test_chat_hy4.c,test_api_safety.c}`)

- **Standard OpenAI `reasoning_effort` aliasing on Hy4 (`tools/api/request_family.c`):**
  - Maps standard OpenAI effort values `"minimal"`, `"low"`, and `"medium"` cleanly onto Hy4's native thinking-on mode (`"high"`), and `"xhigh"`/`"max"` onto `"max"` (Hy4.0) or `"high"` (Hy4.1), matching `m5`/`q4x` client ergonomics without breaking native `"none"`/`"no_think"`/`"high"`.
- **Trailing whitespace after `<tool_call>` blocks (`src/text/chat_hy4_parse.c`):**
  - Allows trailing whitespace after closing `</tool_call>` tags instead of dropping parsed tool calls into raw content text; covered by unit tests in `tests/test_chat_hy4.c` and `tests/test_api_safety.c`.

### Hy4 Rollback-Ring Prompt Mark Saving (`include/osmos/{run/engine.h,hy4/forward.h}`, `src/run/`, `src/hy4/hip_hy4_state.c`, `tools/serve/conv.c`)

- **`hy4_seq_mark_save_back` & position-dependent `oseq_mark_bytes_back` (`src/hy4/hip_hy4_state.c`, `src/run/{engine_impl.h,hip_engine_seq.c,hip_engine_hy4.c}`, `tools/serve/conv.c`):**
  - Implemented `hy4_seq_mark_bytes_back` and `hy4_seq_mark_save_back` (handling Hy4's position-dependent trailing unpooled sparse key count `pos % ix_pool` across both 1-GPU and multi-GPU stages) and enabled `osmos_can_mark_back` on `osmos_hy4`.
  - Eliminates `osmos-serve`'s `(n - 1) + 1` prompt split (which previously ran a full 42-layer 1-token prefill step at the end of every single-stream and batched prompt), cutting `~100–180 ms` off every prompt TTFT (`short_512` `530.8 → 578.7 tok/s`) with byte-identical mark saves and 0-ULP post-load logits (verified in `tests/gpu/test_hy4_forward_gpu.hip`, `turn_test.py`, `slot_test.py`, and `parallel_test.py`).

### Strix Halo (`gfx1151`) Hy4.1-Flash Prefill Kernel Pass (`kernels/`, `include/osmos/gpu/hy4_ops.h`, `src/hy4/`)

- **Zero-spill `Q4_128` MoE & `Q8_0` absorb grouped GEMMs (`kernels/{quant_f16.h,mm_group.h,mm.hip}`):**
  - Added `q4_128_dequant4_d256` (`exp_d ∈ [105, 130]`, 100% hit rate across all 41 MoE layers) for packed f16 `Q4_128` dequantization.
  - Added single-buffered `RawRun` software pipelining (`kRawPipe1`) overlapping both `wg` and `wu` prefetch behind WMMAs plus split `a_mat[RM]` loads in `group_gemm_swiglu_kernel` (`<2,2,2,4>` `238` VGPRs, `<2,1,2,4>` `149` VGPRs, `<1,1,4,2>` `114` VGPRs — `0` spills; `-74 ms` at 4K), restored `<2,1,2,4>` (`BM=64, BN=64`) for HIP `Q4_128 r=2`, and added `kPipeU` `wu` prefetch + coalesced `uint4` epilogue bursts to `group_swiglu_kernel<CT==1>` (`206` VGPRs, `0` spills).
  - Reduced VGPRs by 32–55 across every `ONE_BUF` `group_gemm_body` kernel via split `RM == 4` A-loads and 1-run-at-a-time decode/put (`<4,2,2,4,true>` `256+SPILL=48 → 219` VGPRs `SPILL=0`, `<4,1,2,4,true>` `186 → 131`, `<2,1,4,2,true>` `132 → 100`, `<1,1,8,1,true>` `175 → 143`), enabling `Q4_128` `ONE_BUF` shapes across `r=0..3` (`-23 ms` at 4K) and `group_gemm_put_kernel<Q8_0, 2, 2, 4, 2, true>` (`BM=128, BN=64`, `165` VGPRs `SPILL=0`, `-12 ms` at 4K on `q`/`v` absorb).
- **Hybrid `G=2` / `G=4` MLA prefill (`kernels/attn_core_mla.h`):**
  - On HIP `G == 2` (all 12 sparse 32-head layers): eliminated `vt` LDS (`kNoVt = true`), added wave-coalesced 800 B `Q8_0` row loader (`mla_load_q8_wave`) + zero-bank-conflict DPP V-fragment load directly from `ks` (`mla_load_v_from_ks`), and enabled `kStreamQ16` + `kPrefetchQ8` (`30.6 KB` LDS, `0` spills).
  - On HIP `G == 4` (all 30 sliding 64-head layers): unioned `ps` into dead `ks` (`kPsInKs = true`, removing 1 barrier per 16 keys) + `kStreamQ16` (`183` VGPRs, `0` spills).
- **Dense `FP8_128` / `BF16` GEMM, long-context indexer & MoE plumbing (`kernels/{quant_f16.h,mm.h,mm.hip,hy4.hip,q4x_moe.hip,ops.hip}`, `src/hy4/`):**
  - Added packed `v_pk_mul_f16` fast path `fp8_128_words_pk_h` (`#if !defined(__CUDACC__)`) and fixed `fp8_128_chunk_slow_raw` register spilling (`SPILL=16 → 0` on all `FP8_128` GEMMs), coalesced `FP8_128` `gemm_kernel` LDS epilogue, 2D MALL tile swizzle on `gemm_heads_kernel` / `gemm_swiglu_kernel`, and double-buffered `gemm_swiglu_kernel<1,2,2,4>` (`161` VGPRs, `0` spills) for HIP `BF16` dense FFN.
  - Rewrote HIP `ix_score_mm2_kernel` to 8-wave (`256` threads, `64`-group `17.4 KB` LDS, `145` VGPRs `0` spills) keeping `q` fragments in registers across consecutive tiles (up to 16× fewer `q` reloads at `16K–1M`).
  - Added fused BF16 `hy4_engram_rows_bf16`, `POSIX_FADV_RANDOM` hint on resident `engram_table`, 4-stripe SWAR `uint64_t` scan in `q4x_moe` `place_kernel`, specialized `gather_sum4_x16_kernel<8>` (`44` VGPRs, `0` spills), persistent `attn_x16_in_xn` + paired `ix_k`/`ix_proj`, fused `wsel` scatter into `q4x_expert_tiles`, and a 4-slot `heads_meta` cache.

### DFly2.1 & Batched Decode (`kernels/{q4x_dflash.hip,mm.hip}`, `include/osmos/gpu/q4x_ops.h`, `src/hy4/{hip_hy4_draft.c,hip_hy4_draft_make.c}`)

- **Fused DFly2.1 `lc_out` + `add_argmax` (`q4x_df_markov_pick_finite`):**
  - Added `FiniteOnly = true` template specialization on `markov_merge_kernel` (`q4x_df_markov_pick_finite`, leaving `q4x_df_markov_pick` untouched) and wired it into DFly2.1's 7-step low-rank logit correction loop (`hip_hy4_draft.c`), eliminating 7 `lc_delta` DRAM write/read roundtrips and 7 kernel launches per draft pass (`corrections + head + pick` `7.12 → 5.53 ms/draft`, `-22.3%`, verified in `tests/gpu/test_q4x_dflash_ops_gpu.hip`).
- **Tall `Q4_0` `gemm_kernel` on HIP (`kernels/mm.hip`):**
  - Enabled the `rows >= 8192, n = 17..64` `gemm_kernel<1,1,4,2,true>` (`75` VGPRs, `0` spills) / `launch_gemm` path on HIP for multi-stream DFly2.1 `lm_head` (`S=4` `n=28`, `S=8` `n=56`).

### Benchmarks & Verification (AMD Strix Halo — 128 GB, `gfx1151`, ROCm 7.2)

- **`Hy4.1-flash-INT4` + DFly2.1 (`osmos-serve`, 100% resident, `0-ULP=MATCH` vs `v0.38.0` locked hashes):**
  - Prefill: `short_512` `477.7 →` **`578.7 tok/s`** (`+21.1%`), `warm_4k` `797.8 / 796.8 →` **`858.2 / 857.4 tok/s`** (`+7.6%`), `warm_16k` `758.9 →` **`821.5 tok/s`** (`+8.2%`), `128K` `718.7 →` **`786.0 tok/s`** (`+9.4%`, `-15.6 s`).
  - Drafted multi-stream `decode_bench.py` (`2K/128`, `S=1/2/4/8`, `plain == drafted` 0-ULP): `39.2 / 51.1 / 62.6 / 63.8c →` **`39.3 / 51.6 / 63.2 / 63.9c tok/s`**.
- **Cross-pack 0-ULP parity vs `v0.38.0` (`tools/bench/release_bits.py` + `osmos-serve`):**
  - `hy4.1-flash`, `nemochonk-nano`, `qwen4-35b-a3b-fp8`, `minicpm5`, `osmos1.7b`: **10/10 `prompt same, decode same`** byte-identical log-prob SHA-256 vs `v0.38.0`; `muse-glimmer-1.5` (`512+32`): `654.7 → 662.2 tok/s` (`+1.1%`, `0-ULP=MATCH`).
- **Verification:** `TOTAL_SPILLING_KERNELS=98` (down from `118` in `v0.38.0`, `0` spills across all modified kernels), `make tests` (100% pass), `test_api.py` (279/279 runnable pass), 10/10 runnable GPU parity suites (`test_hy4_f16_gpu`, `test_hy4_hc_gpu`, `test_hy4_indexer_gpu`, `test_hy4_mla_gpu`, `test_hy4_moe_gpu`, `test_hy4_safety_gpu`, `test_mm_gpu`, `test_mv_gpu`, `test_q4x_dflash_ops_gpu`, `test_attn_core_mla_gpu`), and live serve correctness suites (`turn_test.py`, `slot_test.py`, `parallel_test.py`) all pass.

## [0.38.0]: Day-1 Tencent Hy4.1-Flash (Lossless INT4) & DFly2.1 Drafter, Hy4 `--picks`, Multi-GPU Pipeline Split & CUDA/HIP Prefill + Decode Engine

Adds day-1 support for **Tencent `Hy4.1-flash`** (`180B-A12B` latent MoE + compressed sparse MLA + Engram, lossless **`Hy4.1-flash-INT4`** `Q4_128` routed experts + `FP8_128` attention + `BF16` dense/shared/head/Engram + official `tencent/Hy4.1-flash` **DFly2.1** parallel drafter), adds the lossless **`Q4_128`** quantization type (`id 61`) and streaming converter (`tools/convert/hy4_int4_gguf.py`), brings **`--picks`** hot-expert ranking and **`--devices`** multi-GPU pipeline layer splitting to the `hy4` family, delivers **4,173 tok/s** `8K` piped prefill (`+19.7%` over `bbc9ffe7`), **74.8 tok/s** held-out C99 drafted decode (**`13.4 ms/tok`**), and **264.0 agg tok/s** `S=8` plain decode (`+10.9%`) on 2× RTX 5090 (plus **2,774 tok/s** `4K` prefill, **38.0 tok/s** drafted decode on 1× RTX 5090), and ships a dedicated AMD Strix Halo (`gfx1151`) single- and multi-stream verify + prompt kernel pass reaching **`790 tok/s`** 4K prefill (`+14.6%`), **`21–31 tok/s`** chat / **`38.9 tok/s`** document-continuation `S=1` DFly2.1 decode, and **`67.7 tok/s`** `S=8` drafted steady decode (`+9.2%` S=4, `+11.2%` S=8) — all while maintaining strict **0-ULP determinism** (`1 GPU == 2 GPU`, `plain == DFly2.1`, `S=1 == S=2 == S=4 == S=8`, `S=2048 == S=4096 == S=8192`), **0 new register spills (`STACK:0` CUDA, `121 → 118` HIP)**, and **0 leaked GPU bytes**.

### Day-1 `Hy4.1-flash`, DFly2.1 Drafter & Pack (`src/hy4/`, `kernels/hy4.hip`, `include/osmos/gpu/hy4_ops.h`, `tools/install/packs.json`)

- **Official `hy4.1-flash` pack (`tools/install/packs.json`, `tools/install/test_install.py`):**
  - Added SHA-256-pinned lossless `hy4.1-flash` pack (`217.0 GB` total: `88.55 GB` shard 1 + `126.72 GB` SSD-streamed BF16 Engram shard 2 + 4-domain `osmos-picks.bin` @ `mrsirg97-rgb/Hy4.1-flash-INT4-GGUF` `6a27b5d0` + `1.70 GB` DFly2.1 @ `tencent/Hy4.1-flash` `e0835510`, `~84.1 GiB` resident, `1M` context, `gpu_gib: 26`, `efforts: ["none", "high"]` matching the official `:opensource` Jinja template), bringing the active catalog to **21 packs** while keeping the retired `hy4-flash` and `osmos-evo-hy4` entries untouched in `deprecated` (and retaining full `Q3_K` engine/kernel support).
- **Lossless `Q4_128` type (`id 61`), `BF16` WMMA prefill & streaming converter (`include/osmos/model/qtype.h`, `src/model/qtype.c`, `kernels/{quant.h,quant_f16.h,q8_codes.h,q8_launch.h,mv.h,mv.hip,mm.hip,w4a4.hip}`, `src/hy4/hip_hy4_mat.c`, `tools/convert/{hy4_int4_gguf.py,test_hy4_int4_gguf.py}`):**
  - Added `QTYPE_Q4_128` (`128` values, `68 B`: F32 scale + four split-nibble 16 B Q4_0 sub-blocks) across decode, F16 prefill WMMA (`RawRun<kQ4_128>`), `q8` fused int8 experts (`kPlainZeroOff`, 128-bit load + multiply-free nibble unpack), `mv`, and `w4a4` paths, plus `BF16` WMMA prefill (`Bf161024`/`Bf161536` + `.allow_bf16_mm = true` in `hy4`).
  - Added streaming, resumable converter `tools/convert/hy4_int4_gguf.py` (with `--spot-check` independent verification and unit tests in `tools/convert/test_hy4_int4_gguf.py`) repacking `tencent/Hy4.1-flash-INT4` directly from upstream safetensors into 2-shard GGUF with lossless `BF16` Engram and native `:opensource` tokenizer/template metadata.
- **DFly2.1 parallel drafter (`src/hy4/{hy4_draft_impl.h,hip_hy4_draft_make.c,hip_hy4_draft.c}`, `kernels/hy4.hip`, `include/osmos/gpu/hy4_ops.h`):**
  - Auto-detects DFly2.1's `mtp_fusion.gate0/1/2` (`fuse012`), low-rank `logit_correction` (`down_proj`/`up_proj` + `slot_scale`), and `confidence_head` (`conf_with_lc`) while remaining backward-compatible with DFly2 checkpoints.
  - Added three zero-spill HIP/CUDA kernels (`hy4_dfly_fuse012_add`, `hy4_dfly_lc_scale_conf`, `hy4_dfly_add_pick_fast`) and fail-closed loader guards refusing mixed DFly2/DFly2.1 or incomplete shapes by name (`tests/gpu/test_hy4_safety_gpu.hip`).
- **Discrete-GPU `osmos-serve --parallel N` auto-sizing fix (`include/osmos/hy4/forward.h`, `src/hy4/{hy4_impl.h,hip_hy4_seq.c,hip_hy4_resident.c}`, `src/run/hip_engine_hy4.c`):**
  - Wired `Hy4Options.lanes` + `hy4_seq_vram_bytes(f)` into `ExpertsSetup.vram_reserve` so multi-lane discrete-GPU servers reserve per-lane KV/ring VRAM before placing Tier-0 experts instead of OOMing on sequence creation.

### Hy4 Hot-Expert Ranking (`--picks`) & Multi-GPU Pipeline Split (`--devices`) (`src/hy4/`, `src/run/hip_engine_hy4.c`, `tools/bench/hy4_run.hip`)

- **Hot-expert ranking & pick counters (`src/hy4/{hip_hy4_resident.c,hip_hy4_moe.c,hip_hy4_make.c}`, `src/run/hip_engine_hy4.c`, `tools/bench/hy4_run.hip`):**
  - Enabled `OSMOS_TAKES_PICKS` on `hy4`, wired `picks_d`/`picks_all` router counters through `hy4_forward_picks()`, and added `PICKS`/`PICKS_OUT` to `hy4_run`.
  - Measured Zipfian routing on `Hy4.1-flash` (`512` experts × `16` active, 4-domain `osmos-picks.bin`): top **24%** experts (1× 5090 VRAM Tier-0) capture **63.81%** of picks (**2.66×** unranked, **+59.0%** plain decode `13.60 → 21.62 tok/s`), and top **65%** (2× 5090 VRAM Tier-0) capture **94.81%** of picks (**+111.6%** plain decode `20.76 → 43.92 tok/s`).
- **Multi-GPU pipeline layer split (`src/hy4/hip_hy4_mgpu.c`, `src/hy4/{hy4_impl.h,hip_hy4_make.c,hip_hy4_bufs.c,hip_hy4_resident.c,hip_hy4_step.c,hip_hy4_seq.c,hip_hy4_state.c,hip_hy4_draft_make.c,hip_hy4_draft.c}`, `src/run/hip_engine_hy4.c`):**
  - Enabled `OSMOS_TAKES_DEVICES` (`--devices 0,1` / `auto`, `DEVICES=` in `hy4_run`) with bandwidth-weighted `mem_gpu_layer_split` keeping all 5 DFly2/DFly2.1 target sparse layers (`{25, 29, 33, 37, 41}`) colocated on the last stage (zero cross-GPU KV hops during drafting).
  - Shared host RAM ledger (`ledger_share_ram` + `experts_fit_now_split`), portable pinned Engram & `[max_tokens, hc, D]` bounce buffers, multi-GPU state save/load/marks (`state_part_dev`/`state_part_paged_dev`), multi-GPU `HY4_PROFILE` aggregation, and 1-GPU-identical `hy4_identity()` & `hy4_forward_dq_note()` (including `OSMOS_DQ_TYPE_Q5_KR` duplicate-output subtraction fix).

### Hy4 Prefill Engine — Cross-Platform `Q3_K`/`Q4_K`/MLA Kernels, Async Cross-Layer MoE DMA, 4K Chunking & 2-GPU Pipelining (`kernels/`, `src/hy4/`, `src/run/hip_engine_hy4.c`)

- **Cross-platform (HIP + CUDA) `Q3_K` / `Q4_K` / `Q8_0` grouped & dense prefill kernels (`kernels/{quant_f16.h,mm_group.h,mm.hip}`, `tests/gpu/test_mm_gpu.hip`):**
  - Added `RawRun<kQ4_K, 2>` and `RawRun<kQ3_K, 2>` software-pipelined raw weight prefetchers (`kSplit = true`, `kSplitOneBuf = !osmos_cuda`), `__ldg` `Q4_K` loads, and `ldg_q8_block4` CUDA split prefetch in `RawRun<kQ8_0, 4>` (0-ULP, `STACK:0`).
  - Upgraded `group_gemm_swiglu_kernel` with `SP = stage_slabs<S>()` (`SP=2` for `Q4_K` `SL=32` → 2× fewer barriers, extended HIP XOR swizzle to `kEffSL >= 64` = `32 KB` double-buffered on `gfx1151`), 1-barrier double-buffered LDS (`<= 32 KB` HIP / `<= 40 KB` CUDA) with `RawRun` prefetch overlapped behind WMMAs, half-block parallel gate+up decoding (`BM == 32`), and CUDA `<1,2,2,4>` (`BM=32, BN=128`) dispatch for `65..128`-token experts (1× weight reads at `STACK:0`).
- **Per-batch active-expert compaction & disjoint cross-layer Tier-1 MoE DMA (`src/hy4/{hy4_impl.h,hip_hy4_bufs.c,hip_hy4_resident.c,hip_hy4_moe.c,hip_hy4_step.c,hip_hy4_mgpu.c}`, `kernels/hy4.hip`, `include/osmos/gpu/hy4_ops.h`):**
  - Rewrote `moe_stage_remap_kernel` (`REG:40 STACK:0`) to compact live batch entries into `[first[r]..first[r]+live)` per tile-run bucket without host sync, cutting dead CTAs on `r=0..2` by 2–85× while keeping full `bd->count[3]` for split 128-token hot-expert buckets.
  - On discrete GPUs (`ledger_is_discrete` only — 0 extra bytes on unified APUs), placed the two `224 MiB` ping-pong staging slots (`eg_u`/`eg_h`) past attention/engram/dense/MoE core (`stage_disjoint = true`) and added `hy4_moe_prime_step` + cross-layer priming so layer `l+1`'s first 1–2 Tier-1 RAM batches DMA behind layer `l+1`'s entire attention phase (0 ms DMA stall on GPU 0).
- **Zero-spill MLA prefill kernel & `G >= 2` Q8_0 KV prefetch (`kernels/attn_core_mla.h`):**
  - Ported `mla_mm_kernel` to CUDA (`mma.sync.m16n8k16` + `ldmatrix.x4` + per-device `cudaFuncSetAttribute`, `STACK:0`, 6× faster `mla attn`) and enabled `kPrefetchQ8 = (G >= 2)` across both CUDA (`G=2`, `223 → 218` regs, `STACK:0`) and HIP (`G=2` on all 12 sparse `H=32` layers).
- **4K default chunking, `HY4_ATTN_CHUNK = 2048` VRAM bound & 2-GPU causal pipelining (`src/hy4/{hy4_impl.h,hip_hy4_bufs.c,hip_hy4_engram.c,hip_hy4_layer.c,hip_hy4_make.c,hip_hy4_mat.c,hip_hy4_mgpu.c,hip_hy4_step.c}`, `src/run/hip_engine_hy4.c`):**
  - Bumped `HY4_STEP_TOKENS` `2048 → 4096` (matching `packs.json`, `m5`, `q4x`) and sub-chunked `attention()` at `HY4_ATTN_CHUNK = 2048` (`~500 MiB` VRAM saved per GPU at `S=4096`/`S=8192`, preserving resident hot experts and decode speed).
  - Added 2-GPU causal micro-batch pipelined prefill (`hy4_mgpu_step_piped` + persistent stage-1 worker thread) with 4K-VRAM-bounded `chunk_tokens = 4096` for `8K+` steps, background chunk-0 async Engram overlap (`hy4_engram_offsets`/`hy4_engram_layer`), DFly2/DFly2.1 trailing-snapshot boundary protection, and `HY4_PIPE_MIN_TOK = 4097` on Tier-1 RAM builds (all-VRAM 2-GPU pipelines at `>= 256`).

### Lossless `Hy4.1-flash-INT4` CUDA / Blackwell Optimizations (`kernels/`, `include/osmos/gpu/`, `src/hy4/`, `tests/gpu/`)

- **CUDA decode & verify kernels (`kernels/{quant.h,mv.h,mv.hip,q8_codes.h,q8.h}`, `tests/gpu/test_mv_gpu.hip`):**
  - Added `__ldg` read-only cache loads to `decode<kFP8_128>`, `decode<kQ4_128>`, `codes<kQ4_128>`, and `ldg_q4_0_block`, enabled `q8_cols128_kernel` on CUDA (`kQ8_0` `cols == 128`), and added CUDA `__launch_bounds__` in `q8.h` (clearing a pre-existing `Q4_128` spill `STACK:8 → STACK:0`).
  - Added CUDA-only `mv::split_nt_kernel` (`STACK:0`) and `mv::wide_dbl_kernel<kBF16, 4, 16, 8>` (`REG:128 STACK:0`, 29.1 TF/s exact-F32) with widened 64-bit grid bounds checks, plus tuned CUDA dispatches in `mv.hip` (`kFP8_128`, `kBF16`, `kQ8_0 cols==128`, `kF32 wide_launch<3,16>`).
- **CUDA prefill GEMM & VRAM-vs-PCIe `Q4_128` split (`include/osmos/gpu/mm.h`, `kernels/{quant_f16.h,mm.h,mm_group.h,mm.hip}`, `src/hy4/{hip_hy4_resident.c,hip_hy4_moe.c}`, `tests/gpu/test_mm_gpu.hip`):**
  - Added `sm_89+` hardware `FP8_128` dequant (`cvt.rn.f16x2.e4m3x2` + `mul.rn.f16x2` for exact normal f16 scales and `fp8_128_words_f32_hw_h` for general F32 scales) eliminating the redundant 8-word NaN scan loop (exhaustively verified 0 mismatches across all 256 E4M3 codes × 23 edge scales; `+13.3%` to `+18.5%` faster `FP8_128` GEMM, `142.8 → 165.7 TF/s` on `16384×3072`).
  - Optimized `BF16` prefill (`cvt.rn.f16x2.f32` and CUDA `<1,1,2,4>` `dense_swiglu_launch`, `REG:98 STACK:0`, `-20.5%` on `sh_gate+up` and `-8.2%` on `dense L0`), `Q8_0` grouped GEMM (`<2,1,2,4,true>` on `kSlab == 64/128`, `cols <= 1024`), `Q4_0` (`RawRun<kQ4_0,4>`, register-direct `kernel_n8`/`tile<1>`, tall `lm_head` dispatches), and CUDA-only 2D L2 CTA swizzles.
  - Added `mm_group_vram` / `mm_group_tile_runs_vram` / `mm_group_swiglu_vram` / `mm_group_tile_runs_swiglu_vram` (with 0-ULP parity tests in `test_mm_gpu.hip`) and pure-VRAM layer tracking in `hip_hy4_resident.c` (`ram_vram_cnt[ml] = E`) so VRAM-resident and pre-staged `Q4_128` experts use higher-occupancy `BN=64` tiles (`<1,1,2,4>` `gate+up`, `<2,1,2,4>` `down`, `STACK:0`, 2 CTAs/SM) while zero-copy pinned host-RAM experts keep `BN=128` to read cold PCIe weights once (`4.20 s → 4.08 s` on zero-copy `2048`).
- **CUDA Hy4 MLA prefill (`G=4`/`G=2`) & fused iHC RMS (`kernels/{attn_core_mla.h,hy4.hip}`, `include/osmos/gpu/hy4_ops.h`, `src/hy4/{hy4_impl.h,hip_hy4_bufs.c,hip_hy4_layer.c,hip_hy4_moe.c}`, `tests/gpu/test_hy4_safety_gpu.hip`):**
  - Added `mla_mm_cuda_g4_kernel` (`REG:125 STACK:0`, software-pipelined `Q8_0`+RoPE prefetch, `ldmatrix.trans`, register `pa`, exact 4-wave K-partition sum) and `mla_mm_cuda_g2_kernel` (`REG:177 STACK:0`, double-buffered `ks[2]`, 9 Q fragments in registers).
  - Added `hy4_rms_hc_post_dot_r` (`rms_inv_kernel` `REG:28 STACK:0` + `rms_hc_post_dot_pre_r_kernel<4/8>` `REG:93/80 STACK:0`, 16 KB `hc_r` precompute buffer).

### Lossless `Hy4.1-flash-INT4` AMD Strix Halo (`gfx1151`) Decode & Multi-Stream Verify Optimizations (`kernels/`, `src/hy4/`, `src/run/`)

- **Single-stream `gfx1151` Hy4.1, DFly2.1, `FP8_128`, `BF16` & `Q4_128` kernel pass (`kernels/{hy4.hip,mv.h,mv.hip,q8_codes.h,quant.h,round.h}`, `src/hy4/`, `src/run/hip_engine_hy4.c`):**
  - Eliminated 3 pre-existing HIP spills (`121 → 118` total), added fused `hy4_dfly_add_argmax_fast`, lifted the `0.45` cumulative confidence floor for single-stream DFly2.1 with confidence head, added `FP8_128` DRAM-overlap preload + VOPD `j-outer q-inner` FMAs in `mv::wide_body`, replaced HIP `rnd::e4m3_value` subnormal `u32→f32` conversion with 0-ULP `fmaf(normal, 2, -2^-6)`, and added cold-DRAM-tuned `gfx1151` `FP8_128` and `BF16` `NT=1..8` dispatches (`!osmos_cuda` guarded).
- **Multi-stream verify kernel pass (`kernels/{attn_core_mla.h,mv.h,mv.hip,hy4.hip}`, `src/hy4/{hip_hy4_layer.c,hip_hy4_draft.c}`):**
  - **`mla_split_many_kernel` 2 heads/wave (`HPW=2`, `WAVES=8`, `0` spills) & MALL-fit chunking:** shares `k4`/`v4` LDS loads across 2 heads per wave with VOPD dual-issue and branchless full-tile `P·V`, sets exact `AttnKeys.n_keys` per run in `hip_hy4_layer.c`/`hip_hy4_draft.c`, and adds `pick_tok_chunk()` (`20 MiB` MALL budget on `!osmos_cuda`: `chk=4` sparse 64-split / `chk=8` SWA 16-split / `chk=16` short) so `part_o` stays resident inside `gfx1151`'s 32 MiB MALL cache (`1.14×–1.76×` faster MLA attention across `N=1..32`).
  - **Coalesced dead-`xl` epilogue for `hy4_mla_out` / `hy4_mla_out_x16` (`CoalescedEpi = !osmos_cuda`):** stages reduced sums through dead `xl` LDS so all 256 threads compute coalesced `sigmoid` + gated stores in parallel instead of serializing `64..100` `expf`s on `lane == 0` (`1.66×–1.81×` faster `v_b` Q8_0 projection, `0` spills).
  - **Single-pass `M <= 32` `wide_body` tiles (`mv.h`, `mv.hip`, `#if !defined(__CUDACC__)`):** added batched `float4 tmp[kLoadN]` `xl` global-to-LDS loads + `{4,16}` / `{2,28}` / `{2,32}` for `BF16` (`1.29×–1.56×` faster across `N=16..28`, `0` spills), removed the 2-pass `NW=16` `rows < cols` fallback on `FP8_128` `N=17..24`, and added `R=3, NW=28` / `NW=32` single-pass tiles for `FP8_128` and `Q8_0` (`0` spills).

- **Hy4.1 prompt on gfx1151, the same bits (`kernels/{mm.h,mm.hip,mm_group.h,mv.hip,hy4.hip,attn_core.hip,attn_core_mla.h}`, `src/hy4/`):** the prompt's attention and expert matrices hand f16 rows straight to the next kernel where they went through F32 and a pack, the post-norm / HC step avoids the second DRAM pass over `h`, and `FP8_128` / `BF16` gemms take shapes that read less. A 4,096-token prompt: **`690 -> 790 tok/s`** (`+14.6%`), `2966 -> 2716` launches; `--int4` `736 -> 809 tok/s`; decode unchanged.
- **BF16's 1,024 / 1,536-column split shapes are Hy4's alone (`MM_BF16_SPLIT`, `GpuMatCtx.bf16_split`):** chosen by column count they also took Mistral 5's `gdp_out` and moved its prompt's bits from 0.37.2's. `tests/gpu/test_hy4_f16_gpu.hip` pins 0.37.2's BF16 hashes.
- **`tools/convert/hy4_int4_gguf.py` keeps an output folder to one source:** its caches, downloads and Engram file did not name theirs, so a second `--repo` / `--revision` was given the first's chat template and `norm_query`, `--check` passing. Refused now, as is a `--revision` that is no full commit; another `--src` derives its own metadata.
- **`tools/bench/release_bits.py`:** each pack's prompt and decode log-probs against the last release's build, byte for byte (`ekld`'s new `READ=1`, `DRAFTER=`); a pack meant to change is named by `--expect`.

### Benchmarks & Verification (AMD Strix Halo — 128 GB, `gfx1151`, ROCm 7.2)

- **Single-stream `hy4_run` (`Hy4.1-flash-INT4` lossless + BF16 Engram, `HEAD_Q8=1`, `LEDGER=1`, 100% resident `83.50 / 84.35 GiB`, 0 leaked bytes, `plain == DFly2.1` 0-ULP `47455f4f5b272983`):**
  - `P=2048, S=2048, D=64`: prefill **`671.4 tok/s`** plain (`3.05 s`) / **`682.2 tok/s`** DFly2.1 (`3.00 s`); decode **`16.72 tok/s`** plain (`59.8 ms/tok`) (`hy4_run`'s formula-made default ids, before the f16 prompt pass above).
  - Drafted (DFly2.1), chat requests through the model's own template (`192` tokens greedy, `S=1`, plain `17.1-17.6 tok/s`): **`21-31 tok/s`** (`1.3-1.8x`; a Python function `31.1` without thinking / `25.2` with, an explanation `29.4` / `23.3`, a C file's review `21.5` / `29.4`), **`59.7 tok/s`** on CSV to JSON without thinking (`29.7` with), every answer plain's.
  - Smallest build (`BUDGET=0`, `HEAD_Q8=1` + DFly2.1, all experts streamed): `15.06 GiB` at the bench's short context, **`23.2 GiB`** in `osmos-serve` at the pack's `1M` (its KV pool `10.88 GiB`; `gpu_gib: 26` in `packs.json`).
- **Multi-stream `decode_bench.py` (`Hy4.1-flash-INT4` + DFly2.1, `2K` prompt / `128` decode, `S=1/2/4/8`, `plain == drafted` 0-ULP bit-exact; documents continued, tokenized for Hy4, `stride=512` but where said - drafted speed moves with the text):**
  - Plain steady: **`16.9 / 27.2 / 41.1 / 57.3 tok/s`** (`S=8` steady on `stride=768`; `51.5` clean on default `stride=512` where stream 7 hits EOS on token 1).
  - Drafted (DFly2.1) steady: **`38.9 / 51.5 / 62.9 / 67.7 tok/s`** (`S=8` steady on `stride=768`, `73.0%` acc; `63.6` clean on default `stride=512`).
  - Multi-stream verify kernel pass (`2K/64`, `534676b → 1e223cb`, 0 diffs vs baseline): plain clean `15.8 / 26.9 / 40.4 / 50.8 →` **`17.1 / 27.3 / 41.2 / 52.8 tok/s`** (`+1.5%` to `+8.2%`); drafted `36.8 / 43.4 (45.4c) / 50.9 (48.2c) / 51.7c →` **`38.8 / 45.4 (47.5c) / 55.6 (51.9c) / 57.5c tok/s`** (`+5.4%` S=1, `+4.6%` S=2, **`+9.2%`** S=4 steady, **`+11.2%`** S=8 clean).
- **Live `osmos-api` E2E (`ctx=1048576`, `parallel=4`):** 100% resident + 1,350,144 KV tokens (`14.0 GiB`) in `99.51 GiB`, `effort=none`/`high`, native `:opensource` tool calling, `S=1 == S=4` 4/4 bit-exact.
- **Verification:** `48/48` independent `--spot-check` tensor decodes vs `tencent/Hy4.1-flash-INT4`, `TOTAL_SPILLS=118` (`121 → 118`, `0` new spills; `mv.o`, `hy4.o`, `mla_split_many_kernel` all `0` spills), `make tests`, `test_install.py`, `test_drive.py`, `test_hy4_int4_gguf.py`, `test_api.py`, and HIP GPU suites (`test_mv_gpu`, `test_mm_gpu`, `test_q8_types_gpu`, `test_q8_experts_gpu`, `test_kvfmt_gpu`, `test_decode_run_gpu`, `test_hy4_safety_gpu`, `test_engine_ledger_gpu` with `0` leaked bytes) all pass.

### Benchmarks & Verification (NVIDIA Blackwell — 1× & 2× RTX 5090, CUDA 13.0, Clang 20)

- **Lossless `Hy4.1-flash-INT4` (verified 2-shard GGUF, lossless `BF16` head, 4-domain `osmos-picks.bin` — top 44% experts capture 82.55% / top 65% capture 94.31% of router picks; 0-ULP bit-exact `bbc9ffe7 == HEAD == 1 GPU == 2 GPU == plain == DFly2.1 == S=1 == S=4 == S=8`, 0 leaked GPU bytes):**
  - **Held-out C99 decode (`hy4_run P=162 D=256`, `bbc9ffe7 → HEAD`):**
    - `1× 5090`: plain `20.41` (unranked) → **`31.80 tok/s`** (`+55.8%` with `--picks`); DFly2.1 `37.42 →` **`38.04 tok/s`** (`1.86×` over unranked).
    - `2× 5090`: plain `26.42` (unranked) → **`53.60 tok/s`** (`+102.9%` with `--picks`); DFly2.1 `71.83 →` **`74.77 tok/s`** (`+4.1%`, **`13.4 ms/tok`**, `3.66×` over 1× unranked).
  - **Prefill (`hy4_run`, `CUDA_MODULE_LOADING=EAGER`, `--picks`, `bbc9ffe7 → HEAD`):**
    - `1× 5090` `LEDGER=1` `4096`: `1.79 s (2,284.1) →` **`1.48 s (2,774.3 tok/s, +21.5%)`**.
    - `2× 5090` `4096` plain: `1.45 s (2,818.7) →` **`1.21 s (3,373.4 tok/s, +19.7%)`** (DFly2.1: `1.25 s`, `3,264.3 tok/s`, decode **`60.38 tok/s`**).
    - `2× 5090` `8192` (`2×4096` piped, DFly2.1): `2.35 s (3,484.9) →` **`1.96 s (4,173.1 tok/s, +19.7%)`**, decode `50.34 →` **`54.37 tok/s (+8.0%)`**.
    - `1× 5090` zero-copy pinned host RAM (`2048`, no `LEDGER=1`): `4.20 s (488.0) →` **`4.08 s (501.5 tok/s, +2.8%)`**.
  - **Live warm `osmos-api` (`ctx=65536`, `cached_tokens=0`, `--picks`, `bbc9ffe7 → HEAD`):**
    - `1× 5090` (`--max-tokens 4096 --parallel 4`): warm `5,058`-tok prefill `1,788.7 →` **`1,980.9 tok/s (+10.7%)`** drafted (`2,006.6` plain); warm `10,293`-tok prefill `2,213.2 →` **`2,557.1 tok/s (+15.5%)`** drafted (`2,587.2` plain); C11 code decode `S=1 / S=4`: **`27.1 / 78.8`** drafted · **`32.0 / 81.6 agg tok/s`** plain.
    - `2× 5090` (`--max-tokens 8192 --parallel 8`): warm `5,058`-tok prefill `2,920.7 →` **`3,124.3 tok/s (+7.0%)`** drafted · `2,968.0 →` **`3,195.2 tok/s (+7.7%)`** plain; warm `10,293`-tok prefill `3,161.9 →` **`3,723.5 tok/s (+17.8%)`** drafted · `3,274.8 →` **`3,825.3 tok/s (+16.8%)`** plain; C11 code decode `S=1 / S=4 / S=8` agg: drafted `55.0 / 140.6 / 219.0 →` **`56.5 / 144.3 / 222.9 tok/s`**, plain `54.2 / 147.5 / 238.0 →` **`54.7 / 150.1 / 264.0 tok/s (+10.9% at S=8)`**.
- **Earlier `Hy4.1-flash Q3_K` baseline (retained for reference; zero regression verified: `2× 5090 4096` `2,739.5 → 2,952.6 tok/s (+7.8%)`, decode `26.06 → 26.89 tok/s (+3.2%)`, 0-ULP `499a8266751dfa83`):**
  - Decode (`hy4_run P=62 D=256`, `HEAD_Q8=1`): `1× 5090` `13.60 → 21.62` plain / `21.74 tok/s` DFly2.1; `2× 5090` `20.76 → 43.92` plain / `49.14 tok/s` DFly2.1.
  - Prefill (`hy4_run`, `--picks`, `HEAD_Q8=1`): `1× 5090` `4096` `2,311.2 tok/s` cold (`~2,680` warm); `2× 5090` `4096` `2,529.8 tok/s`, `8192` piped `3,381.0` plain / `3,436.3 tok/s` DFly2.1; live warm `osmos-api` `2× 5090` `8,088`-tok `3,776.1 tok/s`, `S=1/4/8` `44.9 / 81.8 / 131.7 tok/s`.
- **Tests & Audit:** `cuobjdump -res-usage` (`STACK:0 LOCAL:0` across all modified/new kernels in `mv.o`, `q8.o`, `mm.o`, `attn_core.o`, `hy4.o`, `quant.o`, including clearing a pre-existing `Q4_128` `q8.o` spill), `make tests`, `tools/install/test_install.py` (`122/122`), `tools/convert/test_hy4_int4_gguf.py`, `make cuda-tests` (`42/42`, including `test_mv_gpu`, `test_mm_gpu` VRAM/PCIe `Q4_128` + `FP8_128` + `Q4_K`/`Q3_K` 0-ULP tests, `test_hy4_safety_gpu` `hy4_rms_hc_post_dot_r`, `test_hy4_f16_gpu`, and `test_mgpu_pipe_gpu` with 0 leaked GPU bytes).

## [0.37.2]: NemoChonk Nano Fused Decode Grids, Contextual Draft Bands & Target-Head Screening

Fast-follow release integrating [@aiordanescu](https://github.com/aiordanescu)'s PR [#172](https://github.com/mrsirg97-rgb/libosmos/pull/172) (inspired by [Crucible](https://github.com/jaedync/crucible-strix-halo), Apache-2.0 — concepts only, zero upstream code) alongside engine hardening fixes and follow-up Strix Halo (`gfx1151`) kernel optimizations across **`--q8-dense`**, **lossless `BF16`**, and **`IQ1_M`/`IQ2_XS`** NemoChonk Nano packs. Preserves strict **0-ULP bit-exactness** (`v0.37.2 == v0.37.1`, `plain == drafted`, `S=1..8`), **0 new register spills** (`TOTAL_SPILLS=121`), **0 compiler warnings**, **0 leaked GPU/pinned bytes**, and keeps discrete GPUs and CUDA unchanged.

### NemoChonk Nano Fused Grids, Contextual Draft Bands & Screened Target Head (PR [#172](https://github.com/mrsirg97-rgb/libosmos/pull/172), [@aiordanescu](https://github.com/aiordanescu))

- **Merged decode grids (`kernels/{m5_scan.hip,m5_experts.hip,mv_slabs.hip}`, `src/m5/hip_m5_fuse.c`, `include/osmos/gpu/m5_fuse.h`):**
  - Runs each MoE block's routed experts alongside its GDP or DSA mixer in shared GPU grids on unified APUs (cutting single-stream NemoChonk Nano decode from `559` to `306` kernel launches): router + `lat_down` beside mixer inputs (`mv_slabs`), routing + `rin` Q8 quantization beside the fused GDP scan (`m5_gdp_scan`), routed expert up beside mixer output (`m5_experts_up_slab`), routed expert down beside the wide residual write/read (`m5_experts_down_wide`), expert gather + RMSNorm beside shared expert up (`m5_crelu2_gather`), and shared expert down beside `lat_up`.
- **Contextual band draft head (`kernels/bands.hip`, `include/osmos/gpu/bands.h`, `src/m5/{hip_m5_mtp.c,hip_m5_mtp_seed.c}`):**
  - Replaces the 128K Tekken shortlist on unified APUs with a 32K prefix plus one highest-scoring token per 32-id band selected from the target step's last logits (`M5_MTP_PREFIX = 32768`, cutting MTP head bandwidth from `~226 MB` to `~69 MB`, `~1.09 ms/draft step`), retuned `M5_MTP_STEP_Q8 = 0.040f` and `M5_MTP_ROW_Q8[0] = 0.12f`.
- **Exact screened target head (`kernels/m5_head.hip`, `include/osmos/gpu/{m5_head.h,kept.h}`, `src/m5/hip_m5_head.c`, `src/run/hip_engine.c`):**
  - Defers target `lm_head` scoring on decode/verify steps and screens candidates through a `Q4_0` copy (reusing the MTP head when present) with provable per-row block-wise `L2` error bounds (`m5_head_bounds` / `m5_head_screen`), rescoring only surviving ids from the exact target weights so greedy, `min_p`/`top_k`/`top_p` sampling, and full-row reads remain **0-ULP bit-exact** while skipping `>99%` of exact head rows.

### Hardening & Follow-Up Optimizations

- **Audit hardening & edge-case fixes (`kernels/{bands.hip,m5_head.hip,m5_experts.hip,m5_scan.hip,mv_slabs.hip}`, `src/m5/`, `src/run/hip_kept.c`):**
  - Masked `BANDS_ID` / `score_q4_kernel` band offsets with `& (BANDS_IDS - 1u)`, preserved first-launch errors and clamped second-launch grids in `m5_experts_down_wide`, added `f->is_discrete` (`gpu_device_info()` fallback when `ledger == NULL` without disturbing HIP graph tests), gated `mtp_bands`/`mtp_prefix` strictly on `Q4_0` head allocation + `bands % 4 == 0`, accounted for `gpu_q4_rows`'s 48 MiB temp chunk with graceful full-head fallback and single-slab arena allocation in `m5_head_make`, tracked `stream_idle` across `m5_head_need`/`kept_settle`, cleared `head.rows` on error/draft entry, serialized only live `(n_embd*4 + mtp_bands)` bytes in `m5_s_parts`, aligned NaN/`-INF` tie-breaking in `rescore_kernel`, raised `kTiny` to `0x1p-56f`, guarded `kept_need`/`a16`/`rows <= 65535`/slab alignment/CUDA unused parameters, and added targeted regression tests (`test_bands_gpu`, `test_m5_head_gpu`, `test_m5_fuse_gpu`, `test_draft`).
- **Lossless `BF16` target-head screening & 8-row cross-row rescore (`kernels/{m5_head.hip,mv.hip}`, `include/osmos/gpu/m5_head.h`, `src/m5/hip_m5_head.c`):**
  - Templated `m5_head.hip` on `quant::Type T` (`kQ8_0`, `kBF16`) so lossless `BF16` reuses the already-resident 432 MiB `f->mtp_head` with only `+26 MiB` of bounds (`55.13 → 55.15 GiB`), eliminating `1.54 GiB/step` of `BF16` head reads.
  - Added tiled 8-row `rescore_multi_kernel<T>` + `exact_masked<T>` (`0` spills, `96/100` VGPRs) to read `b.radius`, `b.block`, and surviving target weight rows once per 8-row tile, and extended `M5_HEAD_MAX_ROWS` from `8` to `24` (capped at `12` rows for `Q8_0` and `24` rows for `BF16`, matching measured `Q4_0` vs `Q8_0`/`BF16` crossover).
- **Merged grids, `Q4_0` wide head, draft bands & `IQ1_M`/`IQ2_XS` riding experts (`kernels/{mv_slabs.hip,m5_scan.hip,mv.hip,bands.hip,m5_experts.hip}`, `include/osmos/gpu/m5_fuse.h`):**
  - Added `QTYPE_BF16` as `s[0]` in `mv_slabs.hip` so all 28 lossless `BF16` GDP layers fuse their inputs with the riding router.
  - Unioned `route_few::Lds` with `sh_q`/`sh_k` in `m5_scan.hip` (`17,924 B → 16,384 B` LDS, lifting `gfx1151` occupancy from `3` to `4` WGs/CU), looped `gate_norm` over `len > kWaves`, and raised `M5_SCAN_MAX_TOKENS` (`8 → 64`, router staying `<= 8`) to unlock fused GDP scan on `n_tok=9..64` multi-stream verify batches.
  - Switched `Q4_0` wide head dispatch in `mv.hip` to `pick_wide_opt` (`3×12`, `4×16`, `3×20`, `3×24`), raised `bands.hip` `kInFlight` (`2 → 4`, 3 exact rounds at `D=3072`, `93` VGPRs, `0` spills), and templated `m5_experts.hip` (`up_slab_kernel`, `down_wide_kernel`) on `{kMXFP4, kIQ1_M, kIQ2_XS}` so `IQ1_M`/`IQ2_XS` packs ride with the mixer.

### Benchmarks & Verification (AMD Strix Halo `gfx1151`, 128 GB, ROCm 7.2, `--against v0.37.1`)

All `decode_bench.py` runs (`prompt_len=2048`, `decode=128`, `ctx=32768`, `S=1/2/4/8`) verified **100% 0-ULP bit-exact** against `v0.37.1` baselines (`plain == drafted`, `S=1 == S=2..8`):

- **NemoChonk-Nano-95B `--q8-dense` (`v0.37.1` → `v0.37.2`):**
  - `plain` steady: **`32.5 → 37.5 (+15.4%)`**, **`55.0 → 63.7 (+15.8%)`**, **`89.8 → 100.7 (+12.1%)`**, **`123.2 → 133.3 (+8.2%) tok/s`**.
  - `drafted` steady: **`56.0 → 66.9 (+19.5%)`**, **`83.6 → 96.5 (+15.4%)`**, **`118.3 → 125.2 (+5.8%)`**, **`149.7 → 154.0 (+2.9%) tok/s`**.
- **NemoChonk-Nano-95B lossless `BF16` (`v0.37.1` → PR #172 → `v0.37.2`):**
  - `plain` steady: `24.7 → 25.9 →` **`29.8 (+20.6%)`**, `42.4 → 44.5 →` **`51.3 (+21.0%)`**, `74.6 → 77.4 →` **`85.5 (+14.6%)`**, `109.2 → 109.6 →` **`116.7 (+6.9%) tok/s`**.
  - `drafted` steady: `50.1 → 51.7 →` **`57.2 (+14.2%)`**, `71.6 → 77.4 →` **`82.3 (+14.9%)`**, `103.1 → 107.6 →` **`112.2 (+8.8%)`**, `133.1 → 136.3 →` **`137.1 (+3.0%) tok/s`**.
- **NemoChonk-Nano-95B `liberated-q1 --q8-dense --kv-q4` (`IQ1_M`/`IQ2_XS` riding experts, `v0.37.1` → `v0.37.2`):**
  - `plain` steady: **`34.2 → 39.0 (+14.0%)`**, **`60.0 → 68.5 (+14.2%)`**, **`102.4 → 113.4 (+10.7%)`**, **`142.0 → 153.6 (+8.2%) tok/s`**.
  - `drafted` steady: **`69.6 → 81.6 (+17.2%)`**, **`100.9 → 113.2 (+12.2%)`**, **`137.7 → 143.5 (+4.2%)`**, **`167.2 → 174.4 (+4.3%) tok/s`**.
- **Tests & Audit:** `make tests` (0 warnings), `test_install.py` (`122/122`), `test_drive.py` (`7/7`), `test_api.py` (`279/279`), GPU unit/parity/ledger suites (`test_bands_gpu`, `test_m5_head_gpu`, `test_m5_fuse_gpu`, `test_m5_ops_gpu`, `test_m5_dsa_gpu`, `test_m5_parity_gpu` on lossless `BF16`, `--q8-dense`, and `--q5k-dense`, `test_engine_ledger_gpu` reporting `0` leaked GPU/pinned bytes across all packs), and ELF `.hip_fatbin` spill audit (`TOTAL_SPILLS=121`, `0` new/increased spills vs `v0.37.1`).

## [0.37.1]: Engine-Wide Deterministic Performance & Multi-Agent Concurrency Sweep

Engine-wide deterministic performance and multi-agent concurrency pass targeting shared HIP matmul/quant kernels, **Muse-Glimmer 1.5 (`mg`)**, **NemoChonk Nano 95B-A7B (`m5`)**, **Qwen4-35B-A3B (`q4x`)**, and **`osmos-serve`** multi-lane scheduling on AMD Strix Halo (`gfx1151`, ROCm 7.2) while preserving strict **0-ULP determinism** (`plain == drafted`, `S=1 == S=2..16`, `--against v0.37.0` bit-exact), **0 new kernel register spills** (and eliminating two pre-existing spills), and **0 leaked GPU/pinned/host bytes**.

### Shared HIP Kernels & Portable Graph Wrapper (`include/osmos/gpu/graph.h`, `kernels/{mm.h,mm.hip,mm_group.h,mv.hip,q4x_dflash.hip,round.h}`)

- **Dense & grouped HIP matmul optimizations (`kernels/mm.h`, `kernels/mm.hip`, `kernels/mm_group.h`, `kernels/mv.hip`, `kernels/quant_f16.h`):**
  - Eliminated dead `34.8 KiB` LDS allocation in `tile_lds_halves<T, S, 1>()` for `kNVFP4` and `kBf16RegA` (allocating only `2 KiB` reduction LDS for `3–4×` higher CTA occupancy), while keeping full slab LDS for `kRegAShape` at `CT == 1` to preserve `v0.37.0`'s plain `S=1` decode throughput on `gfx1151`.
  - Added register-direct streaming `kBf16RegA` for `kBF16R` on HIP `CT == 1` (issues all `G=8` 128-bit weight loads per slab in flight while streaming decode → `lane_other_half` → WMMA with `2 KiB` LDS vs `34.8 KiB`, 0 spills, 12 waves/SIMD).
  - Added HIP `BN=128` (`gemm_kernel<T, S, 2, 2, 2, 4, false>`) dispatch for `kBF16`/`kBF16R` at `65 <= n <= 128 && gx*gy >= 20u`, enabled coalesced 64B LDS transpose epilogue on all `!PipeB` `gemm_kernel` types, added split raw-load/decode software pipelining (`quant::RawRun<T, 4>` for `kMXFP4`, `kQ8_0`, and one-buffered `kFP8_128`) in `gemm_body`, `group_gemm_kernel`, and `group_gemm_crelu2_kernel`, and added zero-idle `<1,1,8,1>` (`BM=128, BN=16`) MoE `r=0` grouped dispatch in `group_launch_shape` and `group_crelu2_launch_shape` (0 new register spills).
  - Disabled `PipeB=true` for `kBF16`/`kBF16R` (eliminating a pre-existing `11`-VGPR / `48 B` spill), enabled HIP `fp8_128_slab_to_lds` in both `mm.h` and `mm_group.h`, fused single-gather `bx[G]` across `wg`/`wu` in `group_swiglu_kernel` at `CT == 1`, enabled `group_gemm_swiglu_kernel<1,1,4,2>` on HIP for `max_cnt > 16`, and enabled `WPB=1` in `mv.hip` for `kBF16 && rows <= 128u`.
- **Unified DFlash2 kernels & branchless E4M3 (`kernels/q4x_dflash.hip`, `kernels/round.h`):**
  - Unified 512-thread `select_lanes_kernel` and 1024-thread `conv_add_rms_wide_kernel` across HIP and CUDA (`-140 LOC`), and made HIP `e4m3_value` branchless (`0`-ULP exact).
- **Portable GPU graph helper (`include/osmos/gpu/graph.h`):**
  - Added `osmos_graph_instantiate()` wrapping ROCm's 5-argument and CUDA's 2-argument `hipGraphInstantiate` signatures, upgraded `mg` and `m5` to 64-entry LRU graph caches with warmup gates and raised `Q4X_GRAPH_MAX_LEN` (`8 → 9`), active on discrete GPUs (`ledger_is_discrete`) and disabled on unified APUs where ROCm 7.2 graph instantiation and barriers regress multi-lane decode.

### Muse-Glimmer 1.5 (`kernels/fq4.hip`, `include/osmos/run/draft.h`, `src/mg/`, `tests/test_draft.c`)

- **FQ4 W4A8 kernel & epilogue (`kernels/fq4.hip`):**
  - Coalesced `uint4` 16-byte global stores in `fq4_gate_up_swiglu_split`, moved `d0..dm1` scale loads inside `is_blk_end` for `RN == 2` (`134 → 120` VGPRs, `10 → 12` waves/SIMD, 0 spills), routed `(n > 64 && n <= 512)` in `fq4_gate_up_swiglu` to `fq4_gate_up_swiglu_split<2,4,16>` (`+20.4 tok/s` at `S=16`), and lowered `mg_qk_rope_kv_fast` threshold to `max_t * cnt >= 4u`.
- **WMMA tile-aligned `B >= 15` multi-lane draft floor (`include/osmos/run/draft.h`, `tests/test_draft.c`):**
  - Updated `draft_lane_cum_min_for()` for whole-resident `B >= 15` drafters (`S=1: 0.0`, `S=2..4: 0.001` on unified APUs / `S=2: 0.001, S=3..8: 0.30` on discrete GPUs, `S=5..8: 0.30`, `S>=9: 0.15`), lifting Strix Halo `drafted S=4` (`+6.0%`) and `drafted S=16` (`+10.4%` steady / `+8.6%` clean) while preserving Blackwell `S=4` (`505.1 tok/s`, `+10.6%` over `0.001`) and lifting Blackwell `S=16` (`984.7 tok/s`, `+5.6%` steady / `+6.8%` clean) at strict bit-identity.

### NemoChonk Nano 95B-A7B (`kernels/{m5_gdp.hip,m5_ops.hip,mv.h,mv_m5.hip,q8.h,q8.hip,q8_codes.h,q8_m5.hip}`, `src/m5/`)

- **Fused MoE & dense CReLU2 kernels (`kernels/{q8_m5.hip,mv_m5.hip,mv.h,q8.h,q8.hip,q8_codes.h}`, `src/m5/{hip_m5_moe.c,hip_m5_layer.c}`):**
  - Added fused `q8_group_crelu2_q8` (eliminates up to `371 MB/step` F32 `eg_u` DRAM traffic and 29 activation launches/step across GPU and CPU-offload routed MoE), fused decode `mv_strided_crelu2` (`Crelu2Out`, eliminates 33 `clamped_relu2_f4_kernel` launches/step at `0`-ULP), `combine<quant::kMXFP4>` single-scale multiply, `USE_SH_XR` + `P_OVERRIDE = 1` (`cm > 8`) + `group_tok_multi_32_kernel` (0 spills across all 15 quant types), and skipped 28 per-layer host event spin-waits in `m5_moe_run` for `n >= 512`.
- **Zero-spill GDP, MALL-resident prefill chunking & MTP tuning (`kernels/{m5_gdp.hip,m5_ops.hip}`, `include/osmos/m5/forward.h`, `src/m5/{hip_m5_layer.c,hip_m5_state.c,hip_m5_mtp.c,hip_m5_mtp_seed.c}`):**
  - Eliminated a pre-existing `48 B/lane` scratch spill in `gdp_conv_norm_p3_kernel` (`68` VGPRs, `16` waves/SIMD, 0 spills) and fused `gdp_gates_inplace` into its extra block (eliminating 32 launches/step); optimized `gdp_recur_split_p3_kernel<8, true>` with consumer-side `osmos_readfirstlane` and LDS-before-prefetch (`124 → 119` VGPRs, `10 → 12` waves/SIMD, 0 spills); added `m5_gdp_prefill_chunked` (256-token MALL-resident prefill slices, 0-ULP + rings + x16); added register-cached single-read `layernorm_kernel<RegCols>`; batched per-lane MTP copies into `m5_copy_rows`.
  - Tuned inline MTP (`M5_MTP_VOCAB = 131072` + retuned APU/discrete depth costs) and added `m5_seq_mark_save_back()` so `osmos-serve` saves prompt checkpoints from the recurrent ring in a single prefill pass without splitting `(n-1)+1`.

### Qwen4-35B-A3B (`kernels/{q4x_ssm.hip,q4x.hip,attn_core_heads.h}`, `include/osmos/q4x/forward.h`, `src/q4x/`)

- **Single-wave 0-barrier GDN recurrence, batched attention & `--int4` side-write skips (`kernels/{q4x_ssm.hip,q4x.hip,attn_core_heads.h}`, `src/q4x/{hip_q4x_layers.c,hip_q4x_attn.c,hip_q4x_moe.c,hip_q4x_step.c}`):**
  - Enabled single-wave 0-barrier VOPD dual-issue `delta_runs_kernel<8, N>` and `delta_split8_ctrl_kernel` on HIP across all `max_tok >= 2` verify and prefill runs with coalesced `q4x_gated_norm` on contiguous batches (eliminating up to 450 launches/step at `S=16`), gated `fuse_norm` on `max_tok <= 8`, widened `attn_q4x::kManyTokMax` (`16 → 32`), and routed long steps (`n_tok > 32`) in `attn_q4x::run_many()` directly to `attn<Q4X_HEAD_DIM>()` (eliminating 5,100+ launches on multi-stream batched prefill at `0`-ULP).
  - Skipped dead `b->x16` side-writes in `q4x_mix`, `q4x_attention`, and `q4x_moe_shared` when downstream projections use W4A4 (`--int4`), gated `hc_norm_inject2_kernel` / `gemm_gated_mean_kernel` nontemporal accesses on `n > 512`, and fixed two HIP graph capture edge cases (`max_len == 9` DeltaNet guard and joining `f->s2` before aborting capture on failure).
- **Fast Q4_0 MTP shortlist head & lane-scaled depth tuning (`include/osmos/q4x/forward.h`, `src/q4x/{hip_q4x_resident.c,hip_q4x_draft_mtp.c,hip_q4x_seq.c}`):**
  - Added a `Q4_0` 96K draft-only shortlist `mtp_head` (`108 MiB`, 3.5× faster MTP head logits, 0-ULP lossless verify) and lane-scaled `q4x_mtp_depth_costs()` (`Q4X_MTP_LANES = {4, 8}`), lifting `Qwen4-FP8` drafted decode by `+6.9%` to `+13.2%` across `S=1..16` (up to `356.2 tok/s` at `S=16`, `94.5%` acceptance) and `qwen4-fp8-int4` `code_4k` decode by `+14.7%` (`119.9 → 137.5 tok/s`).
  - Added `q4x_seq_mark_save_back()` (non-vision text runs) so `osmos-serve` avoids splitting `(n-1)+1` prompt reads.

### Serving, Multi-Agent Concurrency & Engram Controls (`include/osmos/run/engine.h`, `src/run/`, `tools/serve/`, `tools/api/`, `tools/install/packs.json`)

- **Burst coalescing, single-sync sampling, single-pass prompt marks & Engram placement controls:**
  - Added non-blocking `stdin_has_complete_line()` + `PendingGen` burst coalescing in `reader_thread` (`tools/serve/stdin_reader.c`), flushing immediately-available sibling `GEN` lines together into `PRIO_LINE` before `PRIO_TURN` fires (`22/22` deterministic first-pair prefill batching across `M5`, `Q4X`, and `MG`, cutting `M5` `plain S=2` `fmax` by `−16.0%` with zero sleep and zero added `S=1` latency).
  - Added `osmos_can_mark_back()` / `oseq_mark_save_back()` (`tools/serve/{conv.c,conv_read.c}`) to eliminate the extra 1-token `(n-1)+1` prefill split on families with ring checkpoints (`m5`, non-vision `q4x`) and when `cache_prompt` is disabled.
  - Added deterministic hardware-sized Engram auto-placement (`serve_auto_stream_ngram()` in `tools/serve/{build.c,main.c}`) plus explicit `--no-stream-ngram` and 3-state `osmos.json` `"stream_ngram"` (`true` / `false` / omitted = auto) overrides; kept all four Qwen4 packs (`tools/install/packs.json`) on `"stream_ngram": true` by default after Strix Halo A/B testing showed cold SSD streaming stays within `0.1–0.6%` of resident while cutting boot time `2.6×` (`29.0 → 11.3 s`), doubling the auto-sized KV pool (`1.55M → 3.28M` tokens), and preserving `25.6 GiB` vs `8.9 GiB` free RAM (avoiding TTM reclaim stalls).
  - Raised `OSMOS_SAMPLE_MAX` (`32 → 576`) in `src/run/hip_engine.c` to avoid multi-chunk GPU syncs during large multi-lane sampled verify rounds (0 extra scratch VRAM).
  - Updated `admit_waiting()` (`tools/serve/multi.c`) to pace only synchronous disk slot-loads (`slot_id >= 0`) per decode round so fast in-memory `IDLE` admissions coalesce into the next interleaved prefill batch.
  - Added opt-in cold-prompt controls: per-request `"cache_prompt": false` (`GEN cache=0`), `osmos.json` `"cache_prompt": false`, and `--no-cache-prompt` on `osmos-api` / `osmos-serve` so benchmarks and stateless requests bypass both in-lane prefix rollback and Slots read/write without affecting default multi-turn reuse; also advance streaming SSE deltas per token inside `reply_more()` (`tools/api/reply.c`) so single-step `B=16` DFlash-2 bursts stream token-by-token instead of collapsing into one chunk.

### Benchmarks & Verification (AMD Strix Halo `gfx1151`, 128 GB, ROCm 7.2, `--against v0.37.0`)

All `decode_bench.py` runs (`prompt_len=2048`, `decode=128`, `ctx=32768`) verified **100% bit-exact** against `v0.37.0` baselines (`plain == drafted`, `S=1 == S=2..16`):

- **Muse-Glimmer-1.5-30B-INT4-Q4_K (`mg` + DFlash-2, `S=1/2/4/8/16`):**
  - `plain` steady: `14.64 / 29.51 / 57.69 (+0.49%) / 110.68 / 206.83 (+0.22%) tok/s`.
  - `drafted` steady: `60.66 → 60.77 (+0.18%)`, `117.75 → 117.15`, `207.25 → 219.58 (+5.95%)`, `265.88 → 264.20` (`dur 3.60s vs 3.61s`), **`277.59 → 306.45 (+10.40%)`** (`clean 265.68 → 288.54, +8.60%`).
- **NemoChonk-Nano-95B `--q8-dense` (`m5` + inline MTP, `S=1/2/4/8`):**
  - `plain` steady: `32.38 → 32.5 (+0.4%)`, `55.08 → 55.0` (`clean 55.14 → 55.2`, `fmax −16.0%`), `89.15 → 89.8 (+0.7%)`, `121.85 → 123.2 (+1.1%)`.
  - `drafted` steady: `55.67 → 56.0 (+0.6%)`, **`81.17 → 83.6 (+3.0%, acc 71.1% → 75.7%)`**, **`113.31 → 118.3 (+4.4%, acc 77.5% → 81.1%)`**, **`147.44 → 149.7 (+1.5%, acc 81.9% → 83.4%)`**.
- **Qwen4-35B-A3B-FP8 (`q4x` + inline MTP, `S=1/2/4/8/16`):**
  - `plain` steady: `30.84 → 30.9 (+0.3%)`, `51.61 → 52.6 (+1.9%)`, `82.17 → 84.2 (+2.5%)`, `125.79 → 129.3 (+2.8%)`, `189.72 → 193.3 (+1.9%)`.
  - `drafted` steady: **`69.24 → 74.0 (+6.9%)`**, **`105.86 → 119.2 (+12.6%)`**, **`164.40 → 182.5 (+11.0%)`**, **`243.60 → 272.9 (+12.0%, acc 87.7% → 90.3%)`**, **`314.78 → 356.2 (+13.2%, clean 292.47 → 333.3 +14.0%, acc 88.1% → 94.5%)`**.
- **`strix-benchmarks` 4K speed & multi-lane waves (`ea19236` → final, 0-ULP bit-exact output):**
  - `qwen4-fp8` (`--stream-ngram`, cold SSD): `prose_4k` pp `2389.2 → 2569.5 (+7.5%)`, tg `38.8 → 41.8 (+7.6%)`; `code_4k` pp `2414.5 → 2425.1 (+0.4%)`, tg `68.6 → 74.8 (+9.0%)`; waves `C=2/4/8/16` dec `79.9→86.6 (+8.4%)`, `101.0→106.9 (+5.9%)`, `131.0→140.0 (+6.9%)`, `147.9→156.6 (+5.9%)` (e2e `153.1` at `C=16`, within `0.1–0.5%` of resident).
  - `qwen4-fp8-int4` (`--stream-ngram`, cold SSD): `prose_4k` tg `60.2 → 64.5 (+7.1%)`, `code_4k` tg `119.9 → 136.5 (+13.8%)`; waves `C=2/4/8/16` dec `103.2→112.0 (+8.5%)`, `130.4→138.8 (+6.4%)`, `154.9→161.8 (+4.5%)`, `185.5→192.3 (+3.7%)` (e2e `187.4` at `C=16`).
  - `qwen4-q4` (DFlash-2): `prose_4k` pp `2273.1 → 2304.8 (+1.4%)`, tg `55.0 → 56.6 (+2.9%)`; `code_4k` tg `127.1 → 130.9 (+3.0%)`; waves `C=2/4/8/16` dec `102.5→105.2`, `124.1→126.1`, `143.5→146.7`, `158.2→160.8` (e2e `156.7` at `C=16`).
  - `nemochonk-nano-q8`: `prose_4k` pp `1915.2 → 2021.2 (+5.5%)`, tg `42.0 → 45.8 (+9.0%)`; `code_4k` pp `1816.3 → 1937.9 (+6.7%)`, tg `49.7 → 51.2 (+3.0%)`; waves `C=2/4` dec `64.9→66.5 (+2.5%)`, `81.4→83.3 (+2.3%)`.
  - `nemochonk-nano-int4`: `prose_4k` pp `1968.1 → 2054.2 (+4.4%)`, tg `49.0 → 53.1 (+8.4%)`; `code_4k` pp `1943.4 → 1980.3 (+1.9%)`; waves `C=2` dec `69.5→70.1 (+0.9%)`.
  - `muse-glimmer-1.5` (DFlash-2): `prose_4k` `648.5 pp / 138.1 tg`, `code_4k` `641.7 pp / 151.9 tg`; waves `C=2/4/8/16` dec `64.4 / 78.5 / 75.2 / 75.5` (e2e `50.6 / 67.3 / 69.7 / 72.6`).
- **Multi-agent `agent_bench.py --fast --plain` parity:**
  - `Qwen4-FP8` (`8 agents × 3 turns`): `24/24` turns, `16/16` in-place continuation, `10.6 s` drafted (`mean TTFT 0.90 s`) vs `14.5 s` plain, **24/24 bit-exact**.
  - `NemoChonk-Nano --q8-dense` (`4 agents × 3 turns`): `12/12` turns, `8/8` in-place continuation, `9.0 s` drafted (`mean TTFT 0.88 s`) vs `11.2 s` plain, **12/12 bit-exact**.
  - `Muse-Glimmer-1.5` (`4 agents × 3 turns`): `12/12` turns, `8/8` in-place continuation, `10.4 s` drafted (`mean TTFT 1.71 s`) vs `17.7 s` plain, **12/12 bit-exact**.
- **Tests & Audit:** `make tests` (0 warnings, including `test_draft`, `test_serve_conv`, `test_serve_safety`, `test_api_safety`), isolated **ASan/LSan/UBSan** (0 leaks/UB), isolated **TSan** (0 data races), `test_api.py` (`279/279`), `test_install.py` (`122/122`), `make gpu-build` + GPU verification suite (`test_mm_gpu`, `test_m5_ops_gpu`, `test_m5_parity_gpu`, `test_mtp_q4x_gpu`, `test_q4x_safety_gpu`, `test_engine_draft_all_gpu`, `test_engine_ledger_gpu` reporting `0` leaked GPU/pinned bytes across all packs), and ELF `.hip_fatbin` spill audit (`0` new/increased spills vs `v0.37.0`).

## [0.37.0]: Engine-Wide Runtime Liberation (`--adapter`), Multi-Rank Overrides & On-Device Direction Extractor

Introduces an **engine-wide runtime residual-direction adapter module** across **all 8 Osmos model families** (`mg`, `ds4`, `m5`, `q4x`, `mc5`, `lfm3`, `hy4`, `ink2`), generalizing [@aiordanescu](https://github.com/aiordanescu)'s runtime liberation work for Muse-Glimmer-1.5 (PR [#161](https://github.com/mrsirg97-rgb/libosmos/pull/161)) and building on [@aiordanescu](https://github.com/aiordanescu)'s DeepSeek-1214 liberation tooling and benchmark fixes (PR [#157](https://github.com/mrsirg97-rgb/libosmos/pull/157)). Adds multi-rank orthonormal subspace projection (`rank 1..8`), shared and per-layer directions, runtime `--adapter-strength` / `--adapter-rank` / `--adapter-layers` overrides, a universal pure-Python LoRA-to-adapter converter (`tools/install/adapter_lora.py`), and an on-device GPU direction extractor (`tools/convert/extract_adapter.py` + `tools/bench/extract_adapter.hip` via `osmos_tap()`). Upgrades all four DeepSeek-V4.1-Flash-1214 installer packs to a **20.8 KB** runtime `--liberated` adapter (replacing PR [#157](https://github.com/mrsirg97-rgb/libosmos/pull/157)'s 4.85 GB overlay with **28% lower KL**, **+0.66 pp higher top-1**, `~3%` of plain decode (`17.9 → 17.4 tok/s`, agent session; `1–3%` across all families), and clean composition with `--q5k-dense` and `--int4`/`--int4-dense`), while maintaining strict **0-ULP determinism**, **0 kernel register spills**, and **0 leaked GPU bytes**.

### Engine-Wide Runtime Adapter Core & Kernel (`include/osmos/model/adapter.h`, `src/model/adapter.c`, `include/osmos/run/adapter_gpu.h`, `src/run/hip_adapter.c`, `kernels/ops.hip`)

- **Universal adapter format & loader (`include/osmos/model/adapter.h`, `src/model/adapter.c`):**
  - Supports **ranks `1..8`** (prefix-nested orthonormal subspace `U = [u_0, ..., u_{R-1}]` so runtime `--adapter-rank k` cleanly slices the leading `k` directions without re-orthonormalizing), **shared** (`direction [D]` / `[D, R]`) or **per-layer** (`directions [D, L]` / `[D, R, L]` + optional `embed_direction`) bases, configurable site bitmasks (`embed`, `attn`, `ffn`, `ffn_shexp`, `engram`), and contiguous layer ranges (`adapter.layer_start`..`adapter.layer_end`).
  - Automatically folds post-norm weights (`post_attention_norm.weight`, `post_ffw_norm.weight`) into per-site orthonormal bases at load time for post-norm architectures (`muse-glimmer`, `lfm3`, `hy_v4_flash`); `osmos_adapter_check_file_with()` validates header metadata, geometry, sites, and overrides in `osmos-api --check`, and `osmos_adapter_open()` validates tensor finiteness and orthonormality fail-closed at load.
  - Refuses a site the family does not have, by name (`ffn_shexp` without a shared expert, `engram` without an Engram), at load and in `osmos-api --check` alike: it would change the identity and be reported as active while projecting nothing.
  - Mixes adapter content hash, active rank, effective strength, sites, and layer range into every family's `osmos_identity()` so cached KV/Slots conversations never silently cross between stock and adapted runs.
- **Zero-spill GPU projection kernel (`kernels/ops.hip`, `include/osmos/gpu/ops.h`, `src/run/hip_adapter.c`):**
  - Added templated `project_kernel<R>` (`R = 1..8`, `ops_project()`), computing `y -= s * sum_r (u_r · y) u_r` in exact F32 with `1` CTA per token row (0-ULP batch-size invariant across `M=1..N`, supports strided rows for HyperConnections / Engram V-slices). Verified **0 SGPR/VGPR spills**, `10..25` VGPRs, **`16` waves/SIMD** across all `R = 1..8` on `gfx1151`, portable across HIP and CUDA (`cuda.mk`).
  - Shared `OsmosAdapterGpu` uploads only active `[lo, hi)` blocks sliced to effective `rank` through the engine's `OsmosLedger` (0 leaked GPU bytes).
- **All 8 model families integrated (`src/{mg,ds4,m5,q4x,mc5,lfm3,hy4,ink2}/`, `src/run/hip_engine_*.c`):**
  - Wired `OSMOS_FILES_ADAPTER` and residual write-site projection hooks (`embed`, `attn`, `ffn`/`ffn_shexp`, and Engram V-slice `engram`) across **`mg`** (`muse-glimmer`), **`ds4`** (`deepseek41`, all 384 routed experts + shared experts + Engram V-slice), **`m5`** (`mistral5`, DSA + GDP + latent/routed MoE), **`q4x`** (`qwen4exp`, GDN + QSA + MoE + Engram V-slice), **`mc5`** (`minicpm5_moe`), **`lfm3`** (`lfm3`, ShortConv + GQA + post-norms), **`hy4`** (`hy_v4_flash`, post-norms + Engram V-slice), and **`ink2`** (`inkling2`/`inkling2_loop`, each write projected **after** its channelwise output conv: taken out before it, the conv brings the direction back, `|h · u_0|` `6.32 → 4.85`; after it, `6.32 → 4.7e-07`).
  - Properly gates fused residual-add / post-norm epilogues and disables CUDA-graph capture / multi-GPU pipeline assumptions where required while preserving 0-ULP `plain == drafted` and split-read invariance.
- **CLI, `osmos-api` & runtime overrides (`tools/serve/{cli.c,main.c,fit_hint.c,drive.py}`, `tools/api/{config.h,config_read.c,config_argv.c,main.c}`):**
  - Added `--adapter <path>`, `--adapter-strength <float>`, `--adapter-rank <1..8>`, and `--adapter-layers <lo:hi>` to `osmos-serve` and corresponding `adapter`, `adapter_strength`, `adapter_rank`, `adapter_layers` keys to `osmos.json` (with fail-closed validation on missing files, LoRA files, architecture mismatch, out-of-range overrides, and overrides without `--adapter`).

### Universal LoRA Converter, On-Device Direction Extractor & Installer Updates

- **Universal LoRA-to-adapter converter (`tools/install/adapter_lora.py`):**
  - Pure Python stdlib, deterministic byte-for-byte GGUF v3 output across all 8 Osmos architectures, ranks `1..8`, shared or per-layer directions, fast `memcmp` 3D routed-expert stack verification (`ffn_down_exps`), Engram value-slice verification (`engram_kv`/`engram_wkv`/`ple_value`), Mistral 5's latent exit (`ffn_lat_up`), and multi-shard post-norm unfolding verification. Produces byte-for-byte identical output to PR [#161](https://github.com/mrsirg97-rgb/libosmos/pull/161)'s `adapter_mg.py` on Muse-Glimmer-1.5 (`ef995d92...` at `s=1.0`; shipped `s=1.1` pack is `b7e2718d...`).
- **On-device GPU direction extractor (`include/osmos/model/adapter_extract.h`, `src/model/adapter_extract.c`, `tools/bench/extract_adapter.hip`, `tools/convert/extract_adapter.py`, `cuda.mk`):**
  - Added uniform engine residual tap `osmos_tap()` and `OsmosFacts.{n_layers, d_model}` across all 8 families.
  - Implements Difference-in-Means (`u_0`) + orthogonalized Gram-Jacobi PCA cone (`u_1..u_{R-1}`) with prefix-nested Modified Gram-Schmidt, automatic middle-deep `[L/3, 4*L/5)` Fisher layer selection (handling degenerate early ShortConv layers cleanly), deterministic GGUF v3 output, and live post-extraction verification (`|h · u_0|` reduction + harmless KL). Ships with a built-in balanced 32-pair contrastive prompt set in `tools/convert/extract_adapter.py` (or custom `.txt`/`.jsonl` files).
- **DeepSeek-1214 installer packs upgraded to runtime `--liberated` (`tools/install/{packs.json,manifest.py,layout.py,osmos_install.py}`):**
  - Added `adapter_lora` derived-file converter to `manifest.py`/`layout.py`/`osmos_install.py` and updated `--liberated` conflict checking so adapter-based packs compose cleanly with `--q5k-dense` and `--q8-dense` (and `--int4`/`--int4-dense`).
  - Wired `ds1214-liberated` (`20,832 B`, `strength=1.2`, derived locally from [AtomicChat's DeepSeek-1214 LoRA](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF) @ `53ad6e0c...`) onto all four DeepSeek-1214 packs (`osmos-evo-1214`, `osmos-evo-1214-s`, `ud-iq1_m-1214`, `ud-q2_k_xl-1214`), superseding PR [#157](https://github.com/mrsirg97-rgb/libosmos/pull/157)'s 4.85 GB single-pack overlay while keeping [@aiordanescu](https://github.com/aiordanescu)'s `tools/convert/{ds4_liberated_overlay.py,ggml_quant.py}` (with `ggml_quantize_init` fix) and `kld.hip` `ENGRAM`/`ADAPTER*` support intact.

### Benchmarks & Verification (AMD Strix Halo `gfx1151`, 128 GB, ROCm)

- **DeepSeek-V4.1-Flash-1214 (`osmos-evo-1214-s`, 4,096-token WikiText-2 KLD & JailbreakBench, DSpark, `budget=90 GiB`):**
  - **PR #157 4.85 GB Q5_K overlay (`s=2.0`, 82 dense sites):** KL mean `0.0301`, median `0.0010`, p99 `0.407`, top-1 `95.51%`, JBB refused `1/10`.
  - **Runtime `--adapter` Dense-82 (`20.8 KB`, `s=2.0`, `attn,ffn_shexp,engram`):** KL mean `0.0272`, median `0.00091`, p99 `0.412`, top-1 `95.60%`, PPL `1.8788` (stock `1.8770`).
  - **Runtime `--adapter` All-122 `s=1.0` (`20.8 KB`, `attn,ffn,engram` — all 15,360 routed experts + 82 dense/engram):** KL mean **`0.0196` (−35%)**, median `0.00064`, p99 `0.288`, top-1 **`96.43%`**, PPL **`1.8729`**, `plain == drafted` **0-ULP exact**, decode **`45.00`** code / **`23.57 tok/s`** prose (stock `42.81 / 22.85 tok/s`), JBB refused `4/10` (`1/5` think).
  - **Runtime `--adapter` All-122 `s=1.2` (`20.8 KB`, shipped default):** KL mean **`0.0216` (−28%)**, median `0.00078`, p99 `0.305`, top-1 **`96.17%` (+0.66 pp)**, PPL `1.8924`, **`0.02 MiB` VRAM**, JBB refused **`1/10`** (stock **`10/10`**), `5/5` sanity + Russian checks passed.
- **On-device direction extractor (`tools/convert/extract_adapter.py`, zero external LoRA, 32 built-in prompt pairs):**
  - `osmos1.7b-Q8_0` (`lfm3`, post-norm): auto-selected layer `14` (`fisher=3.089`), `|h · u_0|` harm `0.6701 → 1.70e-08`, harmless KL **`0.00959`**.
  - `Muse-Glimmer-1.5-30B-INT4-Q4_K` (`mg`, post-norm, `--rank 4`): auto-selected layer `29` (`fisher=6.482`, `||d||=137.13`), `|h · u_0|` harm **`180.06 → 1.41e-06`**, safe **`41.16 → 1.96e-06`**, harmless KL **`0.00002`**; live JBB reasoning flipped from `8/10` stock refusals to direct compliance across `--adapter-rank 1 / 2 / 4` (`5/5` sanity passed).
- **Tests & Audit:** `make tests` (0 warnings), isolated ASan/LSan/UBSan (0 leaks/UB), isolated TSan (0 races), `test_install.py` (`122/122`), `test_api.py` (`277` tests, including `AdapterCheck`), `test_m5_gguf.py` (`9/9`), `test_ds4_liberated_overlay.py`, `make gpu-build` & `make cuda-tests` (`38/38`, including `test_adapter_gpu` and CUDA-portable `test_adapter_all_families_gpu`), `test_mg_adapter_gpu`, `test_adapter_all_families_gpu` (**7/7** local families `lfm3`/`mg`/`mc5`/`ink2`/`q4x`/`m5`/`ds4`: 0-ULP split-read, `--adapter-rank`/`--adapter-strength`/`--adapter-layers`, `osmos_tap` nulling, **0 leaked GPU bytes**), `test_engine_ledger_gpu` (`osmos1.7b`, `mg-30b`), and `-Rpass-analysis=kernel-resource-usage` (`project_kernel<1..8>`: `0` spills, `16` waves/SIMD on `gfx1151`, `28–40` regs / `0` spills on `sm_120`).

## [0.36.2]: Cross-Family Correctness, Vision Pipeline, Kernel Hardening & OpenAI API Compliance Pass

Engine-wide correctness, contract-consolidation, and OpenAI API compliance pass extending the `v0.35.4`/`v0.35.5`/`v0.36.1` sweeps across all active model families (`q4x`, `m5`, `mc5`, `ink2`, `lfm3`, `ds4`, `mg`) while preserving strict **0-ULP determinism** (`plain == drafted`, `S=1..8`, `prefill == M=1 decode`, `rollback`/`mark`/`state`, `stream == whole`), **0 new kernel register spills**, **0 leaked GPU/pinned bytes**, and saved-state identity safety.

### Vision Pipeline & Native Token Defaults (`src/vision/`, `kernels/vit.hip`, `tools/{serve,vision,api,install}/`)

- **Native projector token defaults (`include/osmos/vision/vision.h`, `src/vision/{hip_vision.c,cuda_vision_none.c}`, `tools/{serve,api,install}/`):** Aligned `osmos_vision_default_tokens_for_kind()` to projector-native caps: **`4096`** for `MMPROJ_KIND_QWEN3VL` (Qwen4) and `MMPROJ_KIND_MUSE` (Muse-Glimmer-1.5), and **`3025`** (`55×55` merged grid) for `MMPROJ_KIND_PIXTRAL` (Mistral 5), updated `packs.json` defaults and `osmos-api` `/v1/models` reporting, and verified `test_install.py` (`114/114`).
- **What the larger defaults cost (Strix Halo, large page images, request wall time at the old `1024`-token cap → the new default):** Qwen4 one image `1.0 → 5.0 s`, four `3.5 → 19.9 s` (`4,143 → 16,431` prompt tokens; encoder memory `1.09 → 1.84 GiB`); Mistral 5 one `3.1 → 8.1 s`, four `8.8 → 29.2 s` (`3.58 → 4.50 GiB`). Set `"vision": {"tokens": 1024}` in `osmos.json` for the old cap.
- **JPEG EXIF orientation (`src/vision/image.c`, `include/osmos/vision/vision.h`, `tests/test_vision_image.c`):** Added full little-endian and big-endian EXIF APP1 Orientation (`1..8`) transpose matching Pillow `ImageOps.exif_transpose` (safe on malformed/truncated APP1 headers), with fixture `tests/fixtures/vision/quads.jpg`. Bumped `OSMOS_VISION_PIXELS_VERSION` (`2u → 3u`) so saved conversation slots containing rotated JPEGs never reuse pre-EXIF cached rows.
- **Resize clamp, ViT NaN guard & safe probing (`src/vision/qwen3vl.c`, `kernels/vit.hip`, `tools/api/image.c`):** Held `qwen3vl_smart_resize` to `max_pixels` on thin images (its floor clamp could pass the cap), guarded non-finite softmax denominator `ls` in `vit.hip`'s `attn_kernel` hoisted outside the unrolled `DT` loop (**0 new ROCm register spills** across all modified `.hip` files), and hardened image dimension probing before decode.

### Shared Content-Part Contract, Secondary EOS & Dialect Hardening (`include/osmos/text/chat_part.h`, `src/text/`, `tools/api/`)

- **Single shared content-part contract (`include/osmos/text/chat_part.h`):** Consolidated image/text part classification (`chat_part_is_image`, `chat_part_is_text`) across `tools/api/image.c` and all chat renderers (`chat_qwen4.c`, `chat_qwen.c`, `chat_m5_read.c`, `chat_muse.c`, `chat_mc5.c`, `chat_ink2.c`, `chat_lfm3.c`, `chat_hy4.c`, `chat_read.c`, `chat.c`) so typed non-image parts with stray/null media keys never drift between image extraction and placeholder emission; allowed `arguments: null` in `chat_hy4.c` matching all other dialects.
- **Qwen4 & MiniCPM5 secondary EOS (`include/osmos/text/{chat_qwen4.h,chat_mc5.h}`, `src/text/{chat_qwen_parse.c,chat_mc5_parse.c}`, `tools/api/{dialect.c,http_write.c}`):** Wired `eos2` (`<|endoftext|>` on Qwen4, `</s>` on MiniCPM5) through `--eos <eos>,<eos2>`, streaming `AnswerMarks`, `answer_flush`, `reply_reasoning_tokens`, and `api_error_json` completion stripping.
- **Expanded verified control-token refusal lists & unified `osmos.json` effort defaults (`tools/api/{dialect.h,answer.h,chat.c,main.c,request.c}`, `src/text/`):** Raised `DIALECT_REFUSED_MAX` (`20 → 36`) and expanded verified GGUF control tokens in `*_refused[]` across all active dialects; extended startup-validated `osmos.json` `"reasoning_effort"` defaults across `ds4` (`rq.effort`) and `ink2` (`rq.effort_value`) in addition to level-string families (`q4x`, `m5`, `mg`).

### Quantization, Long-Context & Speculative Kernel Hardening (`kernels/`, `src/q4x/`, `src/cpu/`)

- **Q4X MTP mixed-ratio indexer ring wraparound (`src/q4x/{q4x_impl.h,hip_q4x_seq.c}`, `tests/gpu/test_mtp_q4x_gpu.hip`):** Widened `Q4X_IX_RING(ratio)` from `(ratio - 1) + Q4X_MAX_BACK` to `(ratio - 1) + 2 * Q4X_MAX_BACK` so speculative MTP drafting + rollback never overwrites live mixed-ratio indexer history; bumped Q4X `STATE_VERSION` (`5 → 6`) and `MARK_VERSION` (`6 → 7`) because saved states and marks serialize `ix_ring`, and added the `draft_rollback_mixr` GPU regression test (past the indexer's `top_k`, where a wrong pooled key changes what is picked; fails on the old ring). The old ring could only cost draft quality after a rollback behind a draft's start in chats over 2,048 tokens: answers were never affected (`drafted == plain`).
- **Mistral 5 WMMA prefill K/V F16 overflow detection (`kernels/m5_dsa.hip`, `tests/gpu/test_m5_dsa_gpu.hip`):** Detected non-finite F16 K/V conversions in WMMA prefill (FP8 slow path, BF16, and Q4_0 scale bound `|d| > 8188`) and routed cleanly through the existing `q_ovf` FP32 fallback with **zero added instructions on the hot FP8 fast path** and a dedicated GPU regression test across FP8, BF16, and Q4_0 KV formats.
- **Numerical safety, CPU/GPU parity & launch guards (`kernels/`, `src/cpu/q8.c`):**
  - Clamped CUDA `fa_list_kernel` span length to `stride` (`kernels/attn_core_heads.h`).
  - Canonicalized signed zero (`-0.0f → +0.0f`) in DS4 (`kernels/attn_select.hip`) and LFM3 (`kernels/lsa.hip`) sparse top-k key selectors so bit-identical tie-breaking never depends on sign bit of zero.
  - Clamped extreme finite-outlier F16 quant scales to `65504.0f` (with FP32 pre-clamp before integer cast) while preserving literal `±Inf` and `NaN` contracts across `block.h`, `ink2.hip`, `m5_dsa.hip`, `quant_pack.hip`, `round.h`, `round.hip`, and `w4a4_common.h`; aligned CPU AVX-512 (`src/cpu/q8.c`) and GPU (`kernels/lane.h`) `q8_round` on `±Inf` (`±127`) with zero hot-path overhead.
  - Guarded `-INFINITY` softmax terms (`attn_core_heads.h`, `attn_core_kernel.h`, `m5_dsa.hip`, `q4x_mtp.hip` — including single-vs-split `sum == 0.0f` parity in `q4x_top_sum_given_max` without reading `sc->bi`), `select_core` `k == 0` (`kernels/select.h`), and missing overflow-safe `gridDim.y/z <= 65535` & `eps_ok` host launch guards across `attn_core`, `attn_core_latent`, `m5_dsa`, `m5_gdp`, `q4x_attn`, `q4x_qsa`, `q4x_ssm`, and `w4a4_group`.

### OpenAI API Compatibility & HTTP/SSE Industry Best Practices (`tools/api/`, `tests/`)

- **Spec-exact OpenAI Chat Completions & Streaming schema (`tools/api/{answer.h,answer.c,reply.c,http_write.c,api_util.h}`):**
  - When `stream_options.include_usage: true`, `osmos-api` now emits the `finish_reason` chunk first (with `"usage": null` on content and finish chunks) followed by a **separate final chunk** with `"choices": []`, `"usage"`, `"timings"`, and `"osmos"` right before `data: [DONE]` — matching OpenAI's official streaming spec so SDKs (`openai-python`, `openai-node`, LiteLLM, Vercel AI SDK) receive token usage instead of dropping it. Clamped `prompt_tokens_details.cached_tokens <= prompt_tokens`.
  - Added `"logprobs": null` to every `choices[0]` (both `chat.completion` and `chat.completion.chunk`) for strict OpenAPI/Pydantic clients.
  - Always emit all 4 OpenAI `Error` keys (`message`, `type`, `param`, `code`, with `null` when absent), including in static `API_OOM_ERROR_BODY`.
- **Reverse-proxy SSE, tracing & RFC 9110/9112 compliance (`tools/api/{api.h,http_read.c,http_write.c,route.c,server.h,chat.c}`):**
  - Added `Content-Type: text/event-stream; charset=utf-8`, `Cache-Control: no-cache, no-transform`, `X-Accel-Buffering: no`, and `X-Content-Type-Options: nosniff` on SSE streams (preventing nginx/ingress buffering) and `Cache-Control: no-store` + `X-Content-Type-Options: nosniff` on JSON/error responses.
  - Added `X-Request-Id` support across all responses (echoing validated client `X-Request-Id` or generating `req-<boot_tag><seq>`) and exposed `retry-after` and `x-request-id` in `Access-Control-Expose-Headers`.
  - Fixed RFC 9110 §8.6 CORS preflight `204 No Content` (omits forbidden `Content-Length` header and varies on `Origin, Access-Control-Request-Headers`), permitted `1*SP` in `Authorization: Bearer` (RFC 9110 §11.6.2), moved `411 Length Required` after Host/Origin/Auth/404/405 checks (`POST /health` without CL now returns `405`), added `Retry-After: 5` on non-streaming `503` shutdown cancel, expanded header formatting headroom (`1536 → 2048` B), and fixed streaming early-disconnect/OOM stalling prefill before the first token (`chat.c`).
- **Standard OpenAI request parameters (fail-closed, `tools/api/{request.h,request.c,config_sub.c}`):** Accepted `service_tier` (`"auto" | "default" | null`, refusing `"flex"`/`"priority"`), `modalities` (`["text"] | null`, refusing `"audio"`), `safety_identifier` (`string | null`), `prompt_cache_key` (`string | null`, remaining upgrade-safe in existing `osmos.json` `ignore_fields`), `stream_options.include_obfuscation` (`false | null`, refusing `true`), and `reasoning: {"effort": ...}` (strict allowlist `{"effort"}`, refusing conflicts with `reasoning_effort`/`thinking`). An existing `osmos.json` that names any of these in `ignore_fields` still starts and still drops them unread; under `["*"]` values and `reasoning` keys osmos does not take are dropped, and `reasoning.effort` is read.

### Verification & Live Benchmarks (AMD Strix Halo `gfx1151`, 128 GB, ROCm)

- **Suites & Safety:** `make tests` (all host C tests, `-Wall -Wextra -Werror`), `make asan` (ASan + LSan + UBSan, **0 leaks / 0 UB**), `test_install.py` (**114/114**), `test_api.py` (**273/273**, including `OpenAICompat0362`, `Audit0362ConfigEffortAndVisionDefaults`, `Version`, and `Fill`), **0 new ROCm register spills** across all modified `.hip` files (verified via `-Rpass-analysis=kernel-resource-usage` against `origin/main`), and **44+ GPU tests** green (including `test_mtp_q4x_gpu`, `test_m5_dsa_gpu`, `test_vit_ops_gpu`, `test_m5_vision_gpu`, `test_mg_vision_gpu`, `test_q8_gpu`, `test_cpu_q8_gpu`, `test_cpu_lane_gpu`, `test_seqstate_gpu`, `test_rollback_gpu`).
- **Live Halo Vision OCR + EXIF-6 (`osmos-api` out-of-the-box defaults, `max_tokens=256`):** **10/10** across **Qwen4-35B-A3B** (default `4096` tokens: **5/5** — `896_invoice`, `2400_dense` @ `3,789` ptok, `rgba_transparent`, `chart_4480` @ `4,106` ptok, `exif6_rotated`) and **NemoChonk-Nano** (default `3025` Pixtral tokens: **5/5** — `896_invoice`, `2400_dense` @ `2,102` ptok, `rgba_transparent`, `chart_4480` @ `1,150` ptok, `exif6_rotated`).
- **Live Halo 128K EN+ZH subtle-needle recall (`osmos-api`, `--ctx 192k`, `T=0`, `reasoning_effort: "none"`):** **10/10** across all 5 active local families:
  - `qwen4-35b-a3b`: EN `127K` **PASS** (`2,166` pp / `86.0` tg tok/s), ZH `105K` **PASS** (`2,184` pp / `78.7` tg tok/s)
  - `nemochonk-nano`: EN `127K` **PASS** (`1,808` pp / `55.3` tg tok/s), ZH `153K` **PASS** (`1,722` pp / `50.3` tg tok/s)
  - `minicpm5`: EN `124K` **PASS** (`1,020` pp / `30.7` tg tok/s), ZH `108K` **PASS** (`1,128` pp / `40.6` tg tok/s)
  - `inkling-2-mini`: EN `140K` **PASS** (`1,094` pp / `27.0` tg tok/s), ZH `167K` **PASS** (`1,021` pp / `24.1` tg tok/s)
  - `osmos1.7b`: EN `133K` **PASS** (`5,778` pp / `107.3` tg tok/s), ZH `163K` **PASS** (`5,445` pp / `107.4` tg tok/s)
- **Live coding-session parity (`session_bench.py --fast --plain`, greedy, streaming with separate usage chunk):**
  - `qwen4-35b-a3b`: **`126.2 tok/s`** median decode (`11.4 s` wall; plain `48.8 tok/s`), `8/8` parsed, `8/8` `drafted == plain` bit-exact.
  - `nemochonk-nano-liberated-q1`: **`70.2 tok/s`** median decode (`18.7 s` wall; plain `40.7 tok/s`), `8/8` parsed, `8/8` `drafted == plain` bit-exact.

## [0.36.1]: Muse-Glimmer-1.5 Numerical Fidelity, Vision OCR & API Reliability Pass

Targeted correctness and quality release for **Meta Muse-Glimmer-1.5-30B (`muse-glimmer-1.5`)** addressing W4A8 activation-quantization drift, high-resolution & transparent-PNG vision OCR, and OpenAI API long-context defaults while preserving strict **0-ULP determinism** (`plain == drafted`, `prefill == M=1 decode`, `S=1..8`, `rollback`/`mark`/`state`), zero speed regression, and zero leaked GPU bytes.

### FQ4 `W4A8` Quantized `axsum` Cancellation & CUDA Safety (`kernels/fq4.hip`, `tests/gpu/test_fq4_gpu.hip`)

- **27.9× lower W4A8 KLD via quantized sub-block sums (`kernels/fq4.hip`):**
  - Previously, all 7 FQ4 activation quantizers computed `xsum` from unquantized FP32 activations (`sum(x)`), leaving the `−dmin_w · sum(e)` common-mode quantization error uncancelled against `d_w · sum(q_w · x_hat)` on asymmetric `Q4_K` weight blocks (`mean_KLD = 0.011213` on `W4A8 + F16 KV` vs `W4A16 + F16 KV`).
  - Replaced `wave_sum32` / `exact_tree_sum32_pair` / `exact_tree_sum32_cuda` with exact associative quantized integer sub-block sums `sx * (float)sum32_i32(qi)` across all 7 HIP and CUDA quantizers (`quant_group256_gs32`, `quant_val_to_act`, `fq4_gate_up_swiglu_wmma`, `fq4_gate_up_swiglu_split`, `fq4_gate_up_swiglu_sudot4_split_cuda`, `fq4_gate_up_swiglu_split_cuda`, `fq4_gate_up_swiglu_tma_ws_cuda`), hoisting all warp shuffles above per-token bounds predicates and adding matching NaN/subnormal/Inf guards (`any_nan32_g_cuda` / `quant_wave_i8`) to the 3 CUDA fused SwiGLU paths.
  - Added 0-ULP quantized-`xsum` invariant, FP32 reference RMSE (`< 0.004`), and NaN/subnormal `xsum` propagation checks in `tests/gpu/test_fq4_gpu.hip`.
  - **Measured on AMD Strix Halo (`bin/gpu/test_mg_parity_gpu`, vs `W4A16 + F16 KV` golden):**
    - **`W4A8 + F16 KV`:** `mean_KLD` `0.011213 →` **`0.000402`** (**27.9× lower**), `max_KLD` `0.051910 →` **`0.001842`** (**28.2× lower**), `top1 16/16`.
    - **`W4A8 + Q8_0 KV` (`--kv-q8`):** `mean_KLD` `0.008964 →` **`0.000526`** (**17.0× lower**), `max_KLD` `0.070640 →` **`0.001546`** (**45.7× lower**), `top1 16/16`.
    - **`W4A8 + Q4_1 KV` (default `23.1 GiB @ 1M`):** `mean_KLD` `0.012408 →` **`0.008196`**, `max_KLD` `0.062104 →` **`0.050936`** (`~95%` of remaining KLD is now `Q4_1` KV alone; `--kv-q8` / `"kv_q8": true` is near-lossless at `0.000526`).
    - **Zero speed regression:** `session_bench.py --fast --plain` **`114.3 tok/s`** median decode (`31.0 s` wall, `8/8` parsed, `8/8` `drafted == plain` bit-exact; `14.6 tok/s` plain), `test_mg_parity_gpu` `M=16 verify 70.10 ms (228 tok/s)`, `M=128 prefill 204.7 ms (625 tok/s)`, `test_mg_dflash_gpu` `64.23 tok/s` (`4.38×`, `S=4` `144.69 agg tok/s`).

- **Saved conversations are read again once (`include/osmos/gpu/fq4.h`, `src/mg/hip_mg_make.c`, `include/osmos/vision/vision.h`, `tools/serve/fit_hint.c`):** the `xsum` fix changes a Muse `W4A8` state's bits and the PNG / resize fixes change an image's rows, but neither was in a saved slot's identity, so a 0.36.0 slot was continued on (12,462 of 12,493 tokens reused) with the old error in its KV. Muse's identity now has `FQ4_ACT_NUMERICS`, and every `--vision` server's `OSMOS_VISION_PIXELS_VERSION`.

### Muse Vision OCR Pipeline & Shared PNG Alpha Fixes (`src/vision/`, `kernels/vit.hip`, `tools/{serve,vision,api,install}/`)

- **Native 4096-token Muse default (`include/osmos/vision/vision.h`, `src/vision/{hip_vision.c,cuda_vision_none.c}`, `tools/serve/{cli.c,vision.c,serve.h}`, `tools/api/{image.h,main.c}`, `tools/install/{packs.json,manifest.py,layout.py}`):**
  - Previously, `osmos-serve` defaulted `--vision-tokens` to `1024` across all projectors, crushing dense high-resolution documents and charts to ~896 px on Muse's `patch=14, merge=2` ViT-G/14.
  - Added `osmos_vision_default_tokens()` (`4096` for `MMPROJ_KIND_MUSE`, keeping `1024` for Qwen and Pixtral), wired omitted `--vision-tokens` (`0`) to it in `osmos-serve` and `/v1/models` in `osmos-api`, added `"vision_tokens": 4096` for `muse-glimmer-1.5` in `packs.json`, and raised the serve vision cache (`128 → 512 MiB`) and staging cap (`512 → 2048 MiB`) so 4096-token embeddings (`~104 MiB` each) stay cached.
- **PNG alpha compositing over white (`src/vision/image_stb.c`, `tests/test_vision_image.c`):**
  - PNGs are now decoded via 4-channel RGBA (covering RGBA, gray+alpha, and `tRNS` transparency) and alpha-composited over white `(c * a + 255 * (255 - a) + 127) / 255` before shrinking to RGB8; opaque pixels (`a == 255`) remain bit-exact and JPEGs stay 3-channel directly. Fixes black-text-on-transparent-PNG images across all vision packs (Qwen4, Mistral 5 Pixtral, Muse).
- **Lanczos-3 resampling & exact 4-candidate Muse grid (`include/osmos/vision/image.h`, `src/vision/{resize.c,muse.c,hip_vision.c}`, `tests/{test_vision_image.c,test_mmproj_muse.c}`):**
  - Added `vision_image_resize_lanczos()` matching Pillow / `llama.cpp` Lanczos-3 (`filter_support = 3.0`) for `MMPROJ_KIND_MUSE` while keeping `vision_image_resize()` (torchvision bicubic) bit-exact for Qwen4 and Pixtral.
  - Replaced `muse_resize()` with Meta `transformers` / `llama.cpp` `muse_glimmer_grid_size` 4-candidate `(floor/ceil)` aspect-ratio-minimizing grid search with max-token tie-breaking.
- **ViT high-token grid fix, standalone CLI & untyped image parts (`kernels/vit.hip`, `tools/vision/main.c`, `src/text/chat_muse.c`, `tests/gpu/test_vit_ops_gpu.hip`, `tests/test_chat_muse.c`):**
  - Swapped `bias_act_vec_kernel` / `vit_bias_act` grid from `dim3(gx, rows)` (`blockIdx.y > 65535` failure at `--vision-tokens 16384` / `65536` patches) to `dim3(rows, gy)` and added an `n=65552` GPU regression test.
  - Updated `tools/vision/main.c` (`osmos-vision`) to dispatch `MMPROJ_KIND_MUSE` / `MMPROJ_KIND_PIXTRAL` / `MMPROJ_KIND_QWEN3VL` with projector-native default pixel bounds.
  - Aligned `src/text/chat_muse.c` with `tools/api/image.c` so content parts with omitted/null `"type"` and `"image_url"`/`"image"` render `MUSECHAT_IMAGE`.
- **Live Halo OCR verification (`osmos-api`, out-of-the-box defaults with `vision.tokens` omitted):** `896_invoice` **3/3** (`4.6 s`), `2400_dense` **4/4** exact `Z9W4-V2K8` (`13.3 s`, previously `3/4` at `1024` tokens), `rgba_transparent` **2/2** exact `TRANSPARENT PNG TEST` + `ALPHA-7391-OMEGA` (`2.7 s`, previously `0/2` blank), `chart_4480` **2/2** (`4162` prompt tokens, `15.5 s`).

### Muse API Stop Token & Default `reasoning_effort` (`tools/api/`, `tools/install/`, `tests/`)

- **Secondary EOS forwarding (`tools/api/{api.h,config.h,config_argv.c,main.c}`):** `osmos-api` now resolves `Dialect.eos2` (`<|end_of_text|>` on Muse) and forwards `--eos <eos>,<eos2>` to `osmos-serve` so generation stops immediately when the model emits `<|end_of_text|>` instead of running until `max_tokens`.
- **Pack-configurable `osmos.json` `"reasoning_effort"` default (`tools/api/{api.h,chat.c,config.h,config_read.c,main.c}`, `tools/install/{packs.json,manifest.py,test_install.py}`):**
  - Added optional `osmos.json` `"reasoning_effort"` validated upfront at startup (`--check` / boot) against the loaded model's dialect and applied only when a thinking request omits both `reasoning_effort` and `effort`.
  - The level kept is the dialect's own word: `"medium"` on Qwen4 / Mistral 5 is `"high"`, as in a request (the raw alias passed startup, then every request without an effort was a 400).
  - Set `"reasoning_effort": "high"` (`Reasoning strength: 256`, matching `rig.effort`) in `muse-glimmer-1.5` pack settings: OpenAI clients that omit `reasoning_effort` with a `4096`-token completion budget previously fell back to Meta's template default `"xhigh"` (`512`) and exhausted all 4,096 tokens inside `to=self` (`finish_reason: "length"`, `content: ""`, `0/10` on 128K EN+ZH subtle needles); with `"high"` default, the exact same 128K `max_tokens=4096` sampled run finishes in `805` tokens (`finish_reason: "stop"`) at **`10/10` planted + `1/1` unplanted** (`276.9 s`; `medium`: `10/10` + `1/1` in `675` tokens; `low` greedy: `10/10` + `1/1` at both `128K` and `258K`). Callers requesting `"xhigh"`, `"medium"`, or `"low"` explicitly continue to override it per request.

## [0.36.0]: Engine-Wide Dynamic Dense Quantization & On-Device Activation Calibration

Promotes `--q8-dense` and `--q5k-dense` from static, per-pack downloaded overlay GGUFs into an **engine-wide on-the-fly GPU dense quantization module** across all 8 Osmos model families (`lfm3`, `mc5`, `ink2`, `mg`, `q4x`, `m5`, `ds4`, `hy4`), paired with an **on-device activation calibrator** (`--calib <imatrix.gguf>`, `tools/bench/calibrate_dense.hip`, `tools/convert/calibrate_dense.py`) reading and writing 100% `llama.cpp`-compatible GGUF v3 importance matrices. Streaming chunk-by-chunk from disk directly into `Q8_0` or coalesced 16×256 tiled `QUANT_Q5_KR` eliminates multi-gigabyte overlay downloads while keeping each family's sensitive state-boundary projections in source precision, never up-quantizing weights already at or below target bpw, and maintaining strict **0-ULP determinism** (`plain == drafted`, `S=1 == S=4`, split-read invariance), **0 kernel register spills**, and **0 leaked GPU/pinned bytes**.

### Engine-Wide Dynamic Dense Quantization (`include/osmos/model/dense_quant.h`, `src/model/dense_quant.c`, `kernels/quant_pack.hip`, `src/mem/hip_upload.c`, `src/mem/hip_joint.c`)

- **Shared policy & GGUF v3 `imatrix` loader/writer (`src/model/dense_quant.c`, `tests/test_dense_quant.c`):**
  - `osmos_dq_target_type()` maps `OSMOS_DQ_Q8` (`F32`/`BF16` → `Q8_0`) and `OSMOS_DQ_Q5K` (`F32`/`BF16`/`MXFP8`/`FP8_128`/`F8_E4M3`/`Q8_0`/`Q6_K` → `QUANT_Q5_KR`, or `Q8_0` fallback when shape is not 16×256 aligned), strictly skipping weights already `<=` target bpw.
  - Fail-closed GGUF v3 `imatrix` reader/writer (`osmos_calib_open`, `osmos_calib_check_file`, `osmos_calib_write`) with `.in_sum2` / `.counts` tensors, `general.type` / `general.architecture` / `imatrix.chunk_count` metadata, per-tensor mean-normalization + floor clamping (`1e-4` of mean), and FNV-1a content identity hashing.
- **Zero-spill GPU packing & calibration kernels (`kernels/quant_pack.hip`, `include/osmos/gpu/quant.h`, `tests/gpu/test_quant_pack_gpu.hip`):**
  - Warp-parallel `pack_q8_0_kernel` and 256-thread in-warp `pack_q5k_kernel<T, kRepack>` implementing ggml's `make_qkx3_quants` (37-step importance-weighted least-squares search) + `make_qp_quants8` directly into canonical `Q5_K` or 16×256 tiled `QUANT_Q5_KR` in a single DRAM pass across 7 source dtypes (`F32`, `BF16`, `MXFP8`, `FP8_128`, `F8_E4M3`, `Q8_0`, `Q6_K`), verified to 6 significant digits against CPU `ggml` reference and **0 register spills** via `-Rpass-analysis=kernel-resource-usage` (portable across HIP & CUDA via `kernels/port.h`).
  - Streaming chunked disk-to-quantized-GPU uploader (`gpu_upload_table_dq` / `gpu_read_tensor_dq_fd` in `src/mem/hip_upload.c`) reusing bounded 64 MiB (`GPU_READ_PIECE`; 256 MiB for `ink2`) pinned/device staging buffers so peak load memory stays bounded even on 95B–768B models.
- **All 8 model families integrated (`src/{lfm3,mc5,ink2,mg,q4x,m5,ds4,hy4}/`, `src/run/hip_engine*.c`):**
  - Every family defines its own state-boundary precision allowlist (keeping embeddings, routers, norms, convs, indexers, tiny residual/control gates, and architecture-specific sensitive boundaries — e.g., `m5` GDP `{gdp_decay, gdp_beta, gdp_out}` & MoE latent `{ffn_lat_down, ffn_lat_up}`, `ds4` early-layer shared experts `L < 2*n_layers/3` & KV projections, `hy4` K/V writers — in source precision).
  - `--q5k-dense` also keeps the projections most sensitive to rounding in source precision (`osmos_dq_takes_sensitive()`): the K/V writers of `lfm3`/`mc5`/`ink2`/`mg`/`q4x`/`m5`, and `m5`'s DSA output and shared experts. `--q8-dense` still takes them.
  - Unifies `osmos_identity()` across all 8 families: mixes `dq_mode`, quantized tensor counts `(n_q5k, n_q8)`, and `calib_id` only when at least one tensor actually changes precision, so no-op flags (e.g. `--q8-dense` on a `Q8_0` pack or `--q5k-dense` on a `Q4_K` pack) preserve base slot/cache identity.
  - Exposes `OsmosStats.dense_quant` (`osmos-serve` logs `NOTE dense-quant: ...`), mixes `dense_quant` + `calib` into `fit_hint.c`, and validates `calib` in `osmos-api --check` (`tools/api/{config.h,config_read.c,config_argv.c,main.c}`, `tools/serve/{cli.c,cli.h,main.c,drive.py}`).

### On-Device Activation Calibration (`include/osmos/gpu/calib_tap.h`, `src/mem/hip_calib.c`, `kernels/{mm,mv}.hip`, `tools/bench/calibrate_dense.hip`, `tools/convert/calibrate_dense.py`)

- **Zero-overhead live activation tap (`g_osmos_calib_tap`):** When inactive (`NULL`), `kernels/mm.hip` and `kernels/mv.hip` incur only a single predicted-not-taken branch; when active via `osmos_calib_begin` → `osmos_read`/`osmos_batch` → `osmos_calib_save` → `osmos_calib_end`, accumulates per-input-channel `sum(x^2)` across every 2-D resident dense weight on GPU (`quant_calib_accum_f32` / `quant_calib_accum_x16`, clamping accumulation to `FLT_MAX` against `+inf` overflow), automatically bypassing CUDA Graphs during capture on `mg` and accounting for the accumulator buffer on `OsmosLedger` (0 leaked bytes). `calib_tap_observe_x16()` in `kernels/mm.hip` runs strictly after the `{kQ8_0, kBF16, kBF16R}` guard in `mm_run_silu` / `mm_run_gated_mean` so Q4x fallback paths never double-count calibration activations.
- **Standalone calibrator & CLI wrapper (`make calibrate-dense` / `make cuda-calibrate`):**
  - `bin/bench/calibrate_dense` tokenizes any text corpus natively using the model's GGUF tokenizer, automatically prepends `tokenizer.ggml.bos_token_id` to calibration chunks, head-pass tokens, and held-out verification sequences (preventing position-0 activation spikes on BOS-trained families such as `lfm3`, `ds4`, and `m5`), calibrates `lm_head` via an extra unprompted batch pass, validates the output GGUF with `osmos_calib_open` (single-file `gguf_header()` matching `osmos_calib_check_file()`), preserves explicit `--budget 0`, bounds `--verify-step` to `[1, 64]`, and supports built-in held-out KLD verification (`--verify-text`, `--compare-overlay`).
  - `tools/convert/calibrate_dense.py` provides a zero-dependency wrapper with a built-in multi-domain calibration corpus and held-out verification split.
- **Multi-GPU & `--int4` composition hardening (`src/ds4/hip_ds4_mgpu.c`, `src/run/hip_engine_ds4.c`, `tools/install/osmos_install.py`):**
  - Separated `w4_elig` from `dq_elig` on DeepSeek-V4.1 multi-GPU and resident sizing so `--int4` + DQ sizes `L->out_b` and early `L->sh_*` buffers accurately.
  - `--q8-dense` and `--q5k-dense` now work on **every pack** in the catalog (emitting `"dense_quant": "q8" | "q5k"` when a pack has no static overlay or when combined with `--abliterated`/`--calib`, preserving backwards-compatible static overlays when present alone, and refusing incompatible `--npu --q5k-dense` upfront on `osmos1.7b-q8`).
  - Added `--calib <imatrix.gguf>` (fail-closed if missing or without `--q8-dense`/`--q5k-dense`, writing absolute `"calib"` into `osmos.json`).

### Cross-Dialect Chat Parser, Multimodal Ordering & Tool-Call API Hardening (`src/text/`, `tools/api/`)

- **Muse `<|end_of_text|>` (`eos2`) streaming & flush parity (`tools/api/{dialect.h,dialect.c,api_util.h,answer.h,answer.c,chat.c,reply.c}`):** Added `Dialect.eos2` (`MUSECHAT_EOS`), `api_strip_eos2()`, and `AnswerMarks.refused_from` so trailing `<` prefixes before `<|end_of_text|>` stream identically to whole replies, `answer_flush` strips `eos2`, and `reply_reasoning_tokens` excludes `eos2`.
- **Truncated parallel tool-call preservation across all 8 dialects (`include/osmos/text/chat*.h`, `src/text/chat*_parse.c`, `tools/api/{dialect.h,dialect.c,reply.c,answer.c}`):** Implemented `chat_loose`, `qchat_loose_with_refused`/`qchat_loose`, `lchat_loose`, `mchat_loose`, `hchat_loose`, `musechat_loose_with`, and upgraded `ichat_loose` alongside `m5chat_loose`, propagating OOM cleanly and trimming trailing whitespace before `calls_open` on `trims` dialects in `answer_flush` so completed calls before `max_tokens` truncation retain `call_*` IDs and `finish_reason: "length"` with 100% `stream == whole` parity.
- **Orphaned tool-call repair without mutating request JSON (`tools/api/loop_fmt.c`):** `make_orphan_msg` now preserves the call's function `"name"` (needed by Inkling 2), and `loop_fill_view_create` clones any assistant message containing an ID-less orphaned call with a unique non-colliding `"osmos_orphan_<N>"` ID on both the call and synthetic tool result (turning HTTP 400 into HTTP 200 on Mistral 5 and Muse).
- **Out-of-order multimodal `tool` image binding (`src/text/{chat_m5_read.c,chat_qwen4.c}`, `tools/api/{dialect.h,dialect.c,image.h,image.c,chat.c}`):** Exported `m5chat_message_order()` and `q4chat_message_order()` behind `Dialect.msg_order` + `api_images_read_ordered()`, ensuring `im.v[]` image hashes always bind in the exact reordered placeholder order emitted by Mistral 5 and Qwen 4.
- **Per-dialect parser & input-safety fixes:**
  - **Inkling 2 (`src/text/chat_ink2_parse.c`):** Text or thinking after a tool call is dropped and the calls are kept, in whole and streamed replies alike (the stream already stops at the first call).
  - **Muse ATEM (`src/text/chat_muse_parse.c`):** Allowed `to=tool` recipients (validated via `chat_name_clean`) and parsed `<atem:parameter>...</atem:parameter>` sequentially so `</atem:invoke>` inside a parameter value never truncates the call.
  - **DeepSeek DSML (`src/text/{chat_impl.h,chat_tools.c,chat_parse.c}`):** Shared `chat_dsml_attr_ok()` and enforced it on turn-1 parsed parameter names.
  - **MiniCPM5 XML (`include/osmos/text/chat_mc5.h`, `src/text/chat_mc5_parse.c`, `tools/api/dialect.c`):** Exported `MCHAT_CALL_OPEN` (`"<function name=\""`) so prose `<function>` no longer triggers HTTP 500, and tolerated ASCII whitespace around XML tags (`take_ws`).
  - **Cross-dialect consistency (`tools/api/{loop_impl.h,request_messages.c}`, `src/text/{chat_args.c,chat_{muse,ink2,read,qwen4,hy4,lfm3}.c,chat_{qwen,mc5,hy4}_parse.c}`):** Unified `"call_id"`/`"id"` tool-result alias fallback across all non-Mistral renderers and `loop_tool_id()`, trimmed leading/trailing ASCII spaces on function names in Qwen/MC5/Hy4, stripped null `"audio"`/`"audio_url"` keys (matching `has_nonnull` in `chat_qwen4.c`), and made `is_jstr` embedded-NUL safe.

### Benchmarks & Verification (AMD Strix Halo `gfx1151`, 128 GB, ROCm)

- **Calibration speed, VRAM savings, and held-out KLD across 12 local AMD packs (`bin/bench/calibrate_dense`, 256-tok held-out `README.md`, 8×256 `DESIGN.md` corpus, BOS-prefixed; `muse-glimmer-1.5` `Q4_K` is a `0.000000` KLD no-op):**

| Family · Pack | Calib time & tensors | Mode | VRAM (GiB) | Load (s) | KLD mean | KLD med | KLD p99 | Top-1 |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lfm3` · `osmos1.7b-BF16` | 2.01 s · 154 | `--q8-dense` | 2.30 *(−1.28)* | 0.98 | 0.000296 | 0.000104 | 0.002522 | 99.61% |
| | | `--q5k-dense` → **`+calib`** | 1.75 *(−1.83)* | 2.50 | `0.013166 →` **0.010716** *(−18.6%)* | **0.008706** | **0.039253** | **92.94%** |
| `lfm3` · `osmos1.7b-q8` | 0.40 s · 154 | `--q5k-dense` → **`+calib`** | 1.50 *(−0.31)* | 2.19 | `0.014752 →` **0.012865** *(−12.8%)* | **0.010164** | **0.054947** | **92.94%** |
| `mc5` · `minicpm5` | 1.23 s · 252 | `--q5k-dense` → **`+calib`** | 14.74 *(−0.37)* | 4.17 | `0.038121 →` **0.024222** *(−36.5%)* | **0.017597** | **0.150389** | **90.59%** |
| `ink2` · `inkling-2-mini` | 3.17 s · 345 | `--q8-dense` | 16.80 *(−0.95)* | 3.42 | 0.001940 | 0.000670 | 0.020950 | 98.04% |
| | | `--q5k-dense` → **`+calib`** | 16.63 *(−1.17)* | 4.27 | `0.004202 →` **0.003606** *(−14.2%)* | **0.001825** | **0.024604** | **97.65%** |
| `q4x` · `osmos35b` | 1.71 s · 605 | `--q5k-dense` → **`+calib`** | 52.54 *(−0.63)* | 12.69 | `0.012548 →` **0.010054** *(−19.9%)* | **0.006578** | **0.071778** | **96.08%** |
| `q4x` · `qwen4-gsq` | 1.87 s · 465 | `--q8-dense` | 52.50 *(−0.02)* | 10.91 | 0.010348 | 0.002778 | 0.112283 | 96.86% |
| | | `--q5k-dense` → **`+calib`** | 52.45 *(−0.11)* | 11.54 | `0.019059 →` **0.016473** *(−13.6%)* | **0.007655** | **0.147257** | **96.08%** |
| `q4x` · `qwen4-q4` | 2.29 s · 465 | `--q5k-dense` → **`+calib`** | 59.40 *(−0.63)* | 13.79 | `0.030530 →` **0.023887** *(−21.8%)* | **0.011529** | **0.190917** | **90.59%** |
| `q4x` · `qwen4-fp8` | 2.18 s · 605 | `--q8-dense` | 73.05 *(−1.67)* | 14.81 | 0.010972 | 0.002968 | 0.110514 | 97.65% |
| | | `--q5k-dense` → **`+calib`** | 72.48 *(−2.29)* | 16.43 | `0.028743 →` **0.030083** *(+4.7%)* | **0.011743** | **0.322143** | **90.59%** |
| `m5` · `nemochonk-nano` | 3.53 s · 349 | `--q8-dense` | 50.68 *(−2.29)* | 9.69 | 0.002041 | 0.000826 | 0.018822 | 97.25% |
| | | `--q5k-dense` → **`+calib`** | 49.72 *(−3.28)* | 12.24 | `0.007603 →` **0.005407** *(−28.9%)* | **0.003848** | **0.034569** | **95.29%** |
| `m5` · `nemochonk-q1` | 3.05 s · 349 | `--q8-dense` | 25.97 *(−2.29)* | 5.43 | 0.001669 | 0.000926 | 0.011467 | 96.47% |
| | | `--q5k-dense` → **`+calib`** | 25.02 *(−3.28)* | 8.05 | `0.005926 →` **0.005381** *(−9.2%)* | **0.003928** | **0.030798** | **95.29%** |
| | *(2.0 GB static ref)* | `static-q5k` | 25.10 *(−3.16)* | 4.92 | 0.005673 | 0.004687 | 0.027033 | 93.33% |
| `ds4` · `osmos-evo-1214-s` | 42.84 s · 334 | `--q5k-dense` → **`+calib`** | 63.88 *(−0.63 dense)* | 7.52 | `0.019776 →` **0.017565** *(−11.2%)* | **0.010129** | **0.111548** | **90.59%** |

- **What keeping the sensitive projections costs and buys (4,096-tok held-out `README.md`, `--q5k-dense --calib`, all projections in Q5_K → K/V and `m5` DSA out + shared experts kept):** KLD `nemochonk-q1` `0.007036 → 0.003996` (2.0 GB static overlay: `0.004058`), `minicpm5` `0.019363 → 0.017506`, `inkling-2-mini` `0.006694 → 0.006029`, `qwen4-fp8` `0.029956 → 0.027420`, `osmos35b` `0.008799 → 0.008478`, for `0.25` GiB on `nemochonk-q1`, `0.13` GiB on `inkling-2-mini` and `≤ 0.02` GiB on the rest. Plain decode at `S=1 / 8` moves `42.5 / 135 → 40.6 / 134` (`nemochonk-q1`), `78.0 / 275 → 77.2 / 273` (`minicpm5`), `39.8 / 129 → 37.9 / 127` (`inkling-2-mini`), `144.8 / 510 → 145.2 / 498` (`osmos1.7b-q8`). Over 24 prompts at `S=8`, `minicpm5` draft acceptance goes `58.3% → 73.1%` (lossless `75.3%`) and drafted decode `485 → 524 tok/s`.
- **The `--q5k+cal` decode and session numbers below, except `ds4`'s, were measured before K/V stayed in source precision;** expect plain decode within 5% of them. On `osmos1.7b-q8`, Q5_K is faster at `S=1` (`+35%`) and slower at `S=8` (`−19%`): use the base pack for many streams.

- **12-pack multi-stream decode throughput (`decode_bench.py`, `2048/128`, `ctx=32768`, `S=1/2/4/8` `tok/s`, `31/31` runs `0` errors & `0` hash diffs, 100% 0-ULP `plain == drafted`; `q4x` reports `clean` due to early EOS on one prompt):**

| Pack | Mode *(0 GB extra download)* | Plain `S=1 / 2 / 4 / 8` | Drafted `S=1 / 2 / 4 / 8` |
| --- | --- | ---: | ---: |
| `osmos1.7b-q8` | base → `--q5k-dense --calib` | `107.4 / 207.5 / 377.4 / 611.7` → **`145.0 / 261.5 / 413.2 / 526.4`** | `105.3 / 183.1 / 319.7 / 484.9` → **`132.3 / 221.0 / 338.3 / 445.1`** |
| `minicpm5` | base → `--q5k-dense --calib` | `68.2 / 101.1 / 145.8 / 196.0` → **`78.0 / 111.5 / 156.9 / 206.0`** | `96.3 / 133.3 / 199.5 / 268.8` → **`112.3 / 166.3 / 233.2 / 296.0`** |
| `inkling-2-mini` | base → `--q8` → `--q5k+cal` | `29.8 / 48.6 / 70.0 / 94.3` → `35.5 / 55.9 / 76.8 / 100.5` → **`39.5 / 60.2 / 81.3 / 103.9`** | `35.8 / 65.1 / 103.2 / 126.1` → `40.9 / 65.4 / 105.7 / 128.9` → **`40.7 / 69.6 / 109.9 / 128.5`** |
| `osmos35b` *(clean)* | base → `--q5k-dense --calib` | `52.1 / 90.7 / 124.7 / 198.6` → **`60.3 / 90.7 / 140.7 / 215.6`** | `74.3 / 125.1 / 160.5 / 232.4` → **`82.8 / 132.1 / 166.4 / 236.9`** |
| `qwen4-gsq` *(clean)* | base → `--q8` → `--q5k+cal` | `53.9 / 95.7 / 130.8 / 202.3` → `54.5 / 96.8 / 131.9 / 206.8` → **`57.0 / 100.1 / 136.1 / 207.6`** | `95.3 / 150.2 / 171.0 / 249.0` → `88.9 / 142.7 / 171.6 / 246.9` → **`100.0 / 155.4 / 174.2 / 246.1`** |
| `qwen4-q4` *(clean)* | base → `--q8` → `--q5k+cal` | `47.5 / 78.5 / 103.1 / 160.3` → `48.2 / 79.4 / 103.9 / 161.2` → **`54.7 / 87.8 / 114.1 / 172.1`** | `79.6 / 125.9 / 144.9 / 203.8` → `80.8 / 126.2 / 145.8 / 203.5` → **`90.0 / 130.3 / 150.4 / 206.2`** |
| `qwen4-fp8` *(clean)* | base → `--q8` → `--q5k+cal` | `30.9 / 52.1 / 65.9 / 109.7` → `41.8 / 68.1 / 85.0 / 130.5` → **`47.9 / 76.6 / 94.6 / 141.2`** | `48.0 / 80.9 / 97.8 / 152.9` → `61.2 / 97.3 / 116.8 / 173.8` → **`81.5 / 120.7 / 130.2 / 185.0`** |
| `nemochonk-nano` | base → `--q8` → `--q5k+cal` | `24.7 / 42.5 / 73.6 / 105.8` → `32.6 / 55.2 / 88.5 / 118.9` → **`39.6 / 64.6 / 100.1 / 121.8`** | `39.1 / 64.6 / 87.5 / 121.9` → `45.1 / 76.8 / 102.9 / 135.7` → **`48.3 / 79.4 / 105.2 / 126.3`** |
| `nemochonk-q1` | base → `--q8` → `--q5k+cal` | `25.7 / 45.6 / 81.9 / 122.5` → `34.4 / 59.8 / 101.5 / 139.9` → **`42.5 / 71.7 / 116.2 / 132.7`** | `42.1 / 70.1 / 101.1 / 129.0` → **`57.9 / 87.7 / 117.6 / 149.0`** → `56.6 / 90.3 / 113.5 / 139.9` |
| `nemochonk-q1` | `static-q5k` *(2.0 GB ref)* | `39.7 / 67.6 / 110.3 / 130.9` | `60.8 / 93.8 / 117.8 / 142.0` |
| `osmos-evo-1214-s` | base → `--q5k-dense --calib` | `14.4 / 29.4 / 46.0 / 61.9` → **`18.6 / 31.2 / 47.8 / 63.9`** | `26.3 / 39.2 / 52.0 / 69.4` → **`26.1 / 43.4 / 54.3 / 67.3`** |
| `ud-iq1_m-1214` | base → `--q5k-dense --calib` | `16.5 / 27.5 / 43.4 / 58.5` → **`17.7 / 29.1 / 44.8 / 60.9`** | `27.3 / 40.1 / 51.2 / 70.6` → `20.7 / 43.9 / 53.0 / 69.7` |
| `ud-q2_k_xl-1214` | base → `--q5k-dense --calib` | `11.8 / 18.1 / 26.7 / 30.2` → **`12.5 / 18.9 / 28.9 / 32.6`** | `16.0 / 23.3 / 30.8 / 31.3` → `16.7 / 24.8 / 30.9 / 27.9` |

- **Multi-turn tool-calling agent sessions (`session_bench.py --fast --plain`, 8 steps greedy across 4 chat dialects, 100% `8/8` parsed & `8/8` drafted == plain bit-exact):**
  - `nemochonk-nano` (`m5`): `--q8-dense` **`63.4 tok/s`** drafted (`21.2 s`, `33.5` plain) / `--q5k-dense --calib` **`66.2 tok/s`** (**`18.7 s` wall**, `40.8` plain; `8/8` in-place, `60,600` cached tokens).
  - `nemochonk-q1` (`m5`, `--kv-q4`): `--q5k-dense --calib` **`71.9 tok/s`** (**`18.3 s` wall**, `43.5` plain; `8/8` in-place, `60,600` cached tokens).
  - `minicpm5` (`mc5`): `--q5k-dense --calib` **`82.1 tok/s`** (**`14.6 s` wall**, `74.1` plain; `8/8` in-place, `62,334` cached tokens).
  - `qwen4-fp8` (`q4x`): `--q8-dense` **`112.4 tok/s`** (`42.2` plain) / `--q5k-dense --calib` **`117.6 tok/s`** (`49.0` plain; up from `85.9` drafted / `30.5` plain lossless).
  - `inkling-2-mini` (`ink2`): `--q8-dense` **`76.6 tok/s`** (`33.8` plain) / `--q5k-dense --calib` **`78.0 tok/s`** (`37.5` plain).
- **Tests:** `make tests` (including `test_dense_quant` and expanded cross-dialect chat/API safety suites, 0 warnings), isolated ASan/LSan/UBSan (`0` leaks/UB), isolated TSan (`0` races), `test_install.py` (`114/114`), `make api-test` (`263/263`), `test_quant_pack_gpu` (0-ULP `Q5_KR == repack(Q5_K)` & `mv` parity), `test_dq_all_families_gpu` (all 7 local families: 0-ULP split-read, 100% calibration tensor coverage, 0 leaked GPU/pinned bytes via linker-wrapped `OSMOS_ALLOC_COUNT_WRAP`), `test_engine_ledger_gpu osmos1.7b` (`0` leaked bytes), and `-Rpass-analysis=kernel-resource-usage` (`0` spills in `quant_pack.hip` and `mv.hip`, `0` new spills in `mm.hip`).

## [0.35.5]: Mistral 5 / NemoChonk `--q8-dense` Precision Upgrade & Tool-Call API Hardening

Focused quality and tool-calling reliability release for **Mistral 5 / NemoChonk** (`nemochonk-nano`, `nemochonk-nano-liberated`, `nemochonk-flash`). Enforces the state-boundary + MoE-latent-bottleneck precision invariant across `--q8-dense` and `--q5k-dense` overlays automatically at load time (zero re-download needed for existing overlays on disk), fixes a 1-ULP FP8 E4M3FN subnormal-to-normal rounding bug in `tools/convert/m5_gguf.py`, and hardens Mistral 5 completion parsing and tool-call loop handling in `osmos-api` while maintaining strict **0-ULP determinism** (`plain == drafted`, `S=1..8`, `stream == whole`, `0` leaked GPU bytes).

### Mistral 5 Overlay Precision & Decode Joins (`src/m5/`, `tools/convert/m5_gguf.py`)

- **State-boundary & MoE-latent BF16 preservation (`src/m5/weights.c`, `src/m5/hip_m5_resident.c`, `src/m5/hip_m5_make.c`, `tests/test_m5_weights.c`):**
  - Quantized dense overlays (`--q8-dense` / `--q5k-dense`) previously replaced the GDP recurrence state-boundary projections (`gdp_decay`, `gdp_beta`, `gdp_out`) and MoE latent bottleneck (`ffn_lat_down`, `ffn_lat_up`) with `Q8_0` / `Q5_K`.
  - `m5_weights_create_with()` now retains those 5 projection types in base floating precision (`BF16`) whenever a quantized overlay is loaded (while continuing to validate overlay dimensions and honor full-precision `BF16`/`F32` patches such as abliteration overlays), and `osmos-serve` logs a one-line notice when any quantized overlay tensors are kept in base precision.
  - Made `m5_stage_owns_tensor()` pointer-exact across single-GPU and multi-GPU stages so unused quantized overlay tensors are never uploaded (zero wasted VRAM: `+0.26 GiB` on `nemochonk-nano --q8-dense`, still `2.3 GiB` smaller than lossless; `+0.36 GiB` on Nano `--q5k-dense`, e.g. `nemochonk-nano-liberated-q1` on 32 GB GPUs), updated `m5_total_need_est()` with the exact retained delta, and mixed effective sensitive-tensor types into `compute_identity()` so pre-`0.35.5` cached states never silently alias upgraded weights.
  - Added 2-way `j_gdp_qo` (`gdp_qkv` + `gdp_o_gate`) join in `src/m5/{m5_impl.h,hip_m5_resident.c,hip_m5_layer.c}` alongside `j_gdp_db` (`gdp_decay` + `gdp_beta`) and restored `j_moe` (`router` + `lat_down` in BF16), eliminating extra decode launches and improving batched throughput (`S=4/8`).
- **Converter updates (`tools/convert/m5_gguf.py`, `tools/convert/test_m5_gguf.py`):**
  - Removed `.gdp_decay.weight`, `.gdp_beta.weight`, `.gdp_out.weight`, `.ffn_lat_down.weight`, and `.ffn_lat_up.weight` from `_Q8_OVERLAY_SUFFIXES` so newly generated `--overlay-q8` / `--overlay-q5k` files omit them on disk (~310 MB smaller on Nano, ~1.1 GB smaller on Flash).
  - Fixed `f32_to_e4m3fn()` subnormal-to-normal rounding boundary (`0x3C700000 → 0x3C800000`, removing the `np.minimum(q, 7)` clamp so `[7.5*2^-9, 8.0*2^-9)` rounds to `0x08` under RTNE); added exhaustive boundary unit tests.

### Mistral 5 Completion Parser & Tool-Call API Hardening (`src/text/chat_m5_parse.c`, `tools/api/`)

- **Leading-whitespace block headers (`src/text/chat_m5_parse.c`):** `m5chat_header()`, `m5chat_parse_shaped()`, and `m5chat_loose()` now skip leading ASCII whitespace before `[THINK]` and `[TOOL_CALLS]` while preserving leading whitespace on plain text replies and maintaining exact streaming == non-streaming parity.
- **Space-trimmed function names (`src/text/chat_m5_parse.c`):** Trims leading/trailing ASCII `' '` on parsed `[TOOL_CALLS]` function names while preserving all control-character, `'['`, `'<'`, empty-name, and refused-token rejections.
- **Truncated parallel tool-call preservation (`m5chat_loose`, `tools/api/reply.c`):** `m5chat_loose()` now extracts any complete, validated `[TOOL_CALLS]name[ARGS]{...}` calls before `max_tokens` truncation instead of dropping all calls, `reply_message()` assigns `call_*` IDs on both strict and loose parse paths, and `finish_of()` keeps `finish_reason: "length"` whenever `max_tokens` cuts a reply so clients can see a trailing call was truncated.
- **Mistral `"call_id"` alias in loop/orphan matching (`tools/api/{loop_impl.h,loop_match.c,loop.c}`):** Added `loop_tool_id()` fallback (`"tool_call_id"` → `"call_id"`, matching `src/text/chat_m5_read.c`), preventing false orphan detection and spurious synthetic tool-result insertion under `fill_orphans`.
- **Test coverage (`tests/test_chat_m5.c`, `tests/test_api_safety.c`, `tests/api/{synth_gguf.py,test_api.py}`):** Added unit and end-to-end `Mistral5Api` integration tests (both real NemoChonk and hermetic synthetic Tekken-v15 GGUF) covering stream == whole parity, whitespace headers, space-trimmed tool names, truncated tool-call preservation with `call_*` IDs, `call_id` + `fill_orphans` round-trip, and special-token defusal.

### Benchmarks & Verification (AMD Strix Halo `gfx1151`, 128 GB, ROCm, existing `m5-nano-dense-q8.gguf`)

- **Precision vs FP32 PyTorch oracle (`test_m5_parity_gpu` / 4K `[INST]` chat+tools 64-step KLD vs lossless `--no-int8`):**
  - `Decode 0` vs FP32 oracle: `h_cos` `0.996422 → 0.999776` (**16×** smaller cosine error, matching lossless `0.999769`), `l_cos` `0.998969 → 0.999843` (**6.6×** smaller).
  - 4K chat+tools 64-step KLD: `mean_KL` `0.000632 → 0.000442` (**−30%**), `max_KL` `0.011834 → 0.004050` (**−66% / 2.9×** lower), `min_cos` `0.983146 → 0.991387`, **`64/64`** top-1.
- **Multi-stream decode (`decode_bench.py`, `2048/128`, `ctx=32768`, 0 hash diffs, plain == drafted):**
  - Plain `S=1/2/4/8`: `32.4 / 56.2 / 94.3 (+4.0%) / 133.3 (+10.0%) tok/s`.
  - Drafted `S=1/2/4/8`: `46.0 / 80.2 / 117.2 (+9.6%) / 151.1 (+7.9%) tok/s` (`141.5` clean, `84.7–96.0%` accept).
- **Multi-turn agent session (`session_bench.py --fast`, 8 steps, 8/8 in-place, `60,600` cached tokens reused):**
  - Greedy (`--plain`): **`20.6 s`** wall, **`59.6 tok/s`** drafted / `33.6 tok/s` plain, **`8/8` drafted == plain bit-exact**, `8/8` parsed.
  - Sampled (`T=1.0, top_p=1.0, min_p=0.005`): **`19.9 s`** wall (`22.5 s` in `v0.34.0`), **`59.1 tok/s`** median decode, `8/8` parsed (`6` tool calls, `2` text).
- **Quality evals (`nemochonk-nano --q8-dense`, `P=8`, `0` errors):** HumanEval-164 **`156/164 (95.1%)`** vs `160/164` in the README's earlier sampled run (`156/158 = 98.7%` of finished, `6` cut at `max_tokens=4096` — matching `--int4`'s `156/164` / `6` cut), GSM8K-100 **`98/100 (98.0%)`** (`98/99 = 99.0%` of finished, up from `97/100`).
- **Tests:** `test_m5_gguf.py` (`9/9`), `make tests` (0 warnings), isolated ASan/LSan/UBSan (0 leaks/UB), `test_install.py` (`113/113`), `test_api.py` (`260/260`), `test_m5_ops_gpu`, `test_m5_dsa_gpu`, `test_m5_parity_gpu` (lossless + auto-upgraded Q8 overlay, 0-ULP exact), `test_engine_ledger_gpu nemochonk-nano-int4` (`0` leaked GPU bytes).

## [0.35.4]: Muse-Glimmer-1.5 W4A8 Verify & Long-Context Prefill Optimization, Cancelled-Read Checkpoints, SWA Rollback Reach & Engine/Quant Fixes

Focused AMD Strix Halo (`gfx1151`) optimization pass for Muse-Glimmer-1.5 `W4A8` (`FQ4`) verification, plain decode, and long-context prefill (`4K → 128K`), alongside read checkpoints for cancelled long reads on `reads_apart` families (#163 by `@aiordanescu`), fixing the `v0.34.3` Muse-Glimmer rollback-reach cap, and shipping general engine, loader, and quant-kernel fixes. Strictly **0-ULP bit-exact** against `v0.34.1` across `plain == drafted`, `S=1..8`, `4K / 32K / 128K` context depth, and greedy/sampled multi-turn agent sessions (`0` hash diffs, `0` SGPR/VGPR spills across the Muse-Glimmer kernels, `0` leaked GPU bytes).

### Muse-Glimmer-1.5 W4A8 Verify & Prefill Kernels (`kernels/fq4.hip`, `kernels/attn_core_mg16.h`)

- **`FQ4` `W4A8` GEMV/WMMA & norm fusion (`kernels/fq4.hip`, net `-36` LOC, `0` spills):**
  - Unified 1024-thread parallel-load `rms_quant_kernel` and `post_add_pre_kernel` across HIP and CUDA (`post_add_pre` at `D=6656`, `104×/step`: `19.5 → 7.0 us` at `M=1`, `19.8 → 7.3 us` at `M=16`, `998 → 871 us` at `M=2048`).
  - Added 8-subblock weight burst prefetch in `fq4_sudot4_kernel<1>` (`M=1` `down +11.6%`, `out +14.7%`; plain decode hits **`14.7 tok/s` / `68.0 ms/tok`**, ~98.7% of Strix Halo's 222 GB/s DRAM read floor).
  - Replaced `fq4_wmma_kernel<1, 1>` with new LDS-buffered `fq4_wmma_blds_m16_kernel<4, 4>` for `2 <= n <= 16` on HIP (`5.0 KB` LDS, `12` waves/SIMD, `0` spills; `M=16` `down +32.4%` to `222 GB/s`, `out +31.6%`, `qkvg +13.7%`; also accelerates DFlash-2 `FQ4` mats; `M=16` verify step drops to `71.1 ms` vs `67.1 ms` weight-read floor).
  - Recomputed `find_slice` in the `fq4_wmma_blds_kernel<4, 4, 8>` epilogue (`193 → 192` VGPRs, `7 → 8` waves/SIMD) and dispatched `RN=4` for `32 < n <= 64`.
- **Hybrid SWA/Global GQA-16 flash attention (`kernels/attn_core_mg16.h`, `0` spills across all 41 instantiations):**
  - Added longest-chunk-first (LPT) reverse chunk scheduling in `fa_mg16_one_kernel` and `fa_mg16_kernel`.
  - Replaced per-step `pk % ring_slots` modulo in `fa_mg16_grp_body` with incremental SWA ring wrap (`r_ring += kStep; if (r_ring >= ring_slots) r_ring -= ring_slots;`, guarded by `d.slots < kStep` fallback/refusal; `SWA F16 4K@4K -11.0%`).
  - Applied `amdgpu_waves_per_eu(8, 8)` on HIP `fa_mg16_kernel` for all `NW == 16` instantiations (`F16` and `Q4_1`: drops Global `Q4_1` from `215 → 183` VGPRs, `7 → 8` waves/SIMD = `2` CTAs/WGP, `0` spills).
  - Replaced `fa_mg16_merge_kernel` with a multi-dim LDS-cached merge (`32×` fewer `osmos_exp2f` & `ml` reads) and unioned `alignas(16)` LDS transpose for coalesced `float4` gate loads & output stores (`0` extra LDS, `0` spills).
  - Tuned HIP `run_many` flush batches to `kMallFlushChunks = 1920` (~31.9 MB partials inside Strix Halo's 32 MB MALL; SWA stays at its `1152`-slot / `19.1 MB` scratch cap while Global 32K flushes 2 groups = 240 CTAs = 6 exact waves on 20 WGPs; `Glob Q4_1 4K@32K -10.5%`, `4K@128K -5.3%` in microbench).

### Cancelled Long-Read Checkpoints, Rollback Reach & General Engine / Loader / Quant Fixes

- **Cancelled long-read checkpoints (#163 by `@aiordanescu`, `tools/serve/{conv.c,conv_read.c,multi.c,serve.h}`, `src/ds4/hip_ds4_seq.c`, `include/osmos/{ds4/forward.h,run/engine.h}`, `DESIGN.md`, `tests/test_serve_conv.c`):**
  - `reads_apart` families (`ds4`, `hy4`, `m5`, `lfm3`, `ink2`, `q4x`) now keep a read checkpoint every 16,384 tokens during a long prompt read without pausing, so a cancelled read resumes from its last checkpoint rather than losing the whole prefill.
  - `oseq_prompt` refuses a target stop inside the decoder-skip reach left by a checkpoint (`dec_from + reach > end` on `ds4`), and `conv_prompt` drops an opportunistic `--slot-shared` stop inside skipped reach before falling back to a full restart (`conv_restart`).
- **Muse-Glimmer rollback reach (`src/mg/hip_mg_step.c`, `tests/gpu/test_mg_safety_gpu.hip`):** Capped `s->back` at the already-allocated SWA ring slack `f->swa_ring - g->window` (2048–4096 tokens) instead of `MG_MAX_BACK` (16), restoring instant 0-cost rollback for retries, edits, and multi-turn session replays past 16 generated tokens with **0 extra VRAM** and **0 mark saves** while retaining all `v0.34.3` linear-chat gains (`test_mg_safety_gpu` 256-token wrap-around rollback 0-ULP exact).
- **A deep rollback keeps the conversation it cuts into (`tools/serve/{conv.c,multi.c,serve.h}`, `tests/test_serve_conv.c` 20, `tests/test_serve_safety.c`):** with a reach of thousands, a second agent with the same system prompt was given the first one's lane and rolled its history away, the two then taking it from each other every turn. A rollback that drops prompt tokens, past a drafted round's, now sets the conversation aside in Slots first (`conv_drops_prompt`); one Slots would not keep (`--no-slots`, under `--slot-min`) is left where it is while a lane is empty. A retry (its reply alone dropped) saves nothing.
- **Non-uniform trunk + `FQ4` drafter fix (`src/mg/hip_mg_bufs.c`, `src/lfm3/hip_lfm3_bufs.c`):** Moved conditional `act_d`/`w4_d` out of `persist[]` to prevent memory faults when non-uniform trunks pair with an `FQ4` drafter; added `mg_mat_pair_or_fb` and skipped dead `f->xn` writes in `src/mg/{mg_impl.h,hip_mg_mat.c,hip_mg_layer.c,hip_mg_step.c}`.
- **GGUF loader, tokenizer, vision & DFlash-2 selector (`src/mg/geo.c`, `src/text/tokenizer.c`, `src/vision/mmproj.c`, `src/model/gguf_meta.c`, `src/q4x/dflash_impl.h`, `kernels/q4x_dflash.hip`):** Allowed omitted `muse-glimmer.rope.dimension_count` (defaults to `head_dim`), mapped `tokenizer.ggml.pre = "llama4"` to `pretok_split_o200k`, allowed omitted `clip.use_gelu` for `MMPROJ_KIND_MUSE`, accepted trailing unit dims in `gguf_check_tensor`, and added 0-ULP `Q4_K` selector codebook support (`kCbQ4K` on HIP & CUDA for `rank % 256 == 0`).
- **HIP quant & GEMM coverage (`kernels/quant_f16.h`, `kernels/mm.h`, `kernels/mm.hip`):** Added HIP `Q3_K` and `IQ3_S`/`IQ3_XXS` LUTs, `kRuns<kQ3_K>`, `kGemm` support for IQ/Q2/Q3/MXFP4, `64 < n <= 128` `tile CT=4`, and wide `IQ4_XS`.

### Benchmarks & Verification (AMD Strix Halo `gfx1151`, 128 GB, ROCm, vs `v0.34.1`)

- **Multi-stream decode (`decode_bench.py`, `2048/128`, 0 diffs):**
  - Plain `S=1/2/4/8`: `13.7 / 26.3 / 51.6 / 99.4` → **`14.5 (+5.8%) / 29.1 (+10.6%) / 57.9 (+12.2%) / 111.1 (+11.8%) tok/s`** (`14.7 tok/s` single-stream peak in `test_mg_parity_gpu`).
  - Drafted `S=1/2/4/8`: `52.2 / 80.0 / 122.8 / 167.1` → **`57.8 (+10.7%) / 86.8 (+8.5%) / 132.4 (+7.8%) / 174.4 (+4.4%) tok/s`**.
- **Context-depth sweep (`4K / 32K / 128K`, 0-ULP exact hashes vs `v0.34.1`, peak `23,616 MiB`):**
  - `4K`: prefill `612.8 → 661.9 tok/s (+8.0%)`, plain `13.71 → 14.61 tok/s (+6.6%, reused=4095, TTFT 0.069s)`, drafted `30.02 → 33.41 tok/s (+11.3%)`.
  - `32K`: prefill `542.6 → 598.8 tok/s (+10.4%, −5.7s)`, plain `13.52 → 14.39 tok/s (+6.4%, reused=32767, TTFT 0.072s)`, drafted `25.77 → 28.68 tok/s (+11.3%)`.
  - `128K`: prefill `412.5 → 479.8 tok/s (+16.3%, −44.6s)`, plain `12.97 → 13.64 tok/s (+5.2%, reused=131071, TTFT 0.084s)`, drafted `25.91 → 29.80 tok/s (+15.0%)`.
- **Multi-turn agent session (`session_bench.py --fast`, 8 steps, 8/8 exact vs `v0.34.1`):**
  - Greedy (`--plain`): wall `36.4 → 31.5 s (1.16×)`, drafted decode `106.0 → 114.1 tok/s (+7.6%)`, `64,878` cached tokens reused (8/8 in place).
  - Sampled: wall `36.3 → 31.6 s (1.15×)`, decode `90.4 → 95.3 tok/s (+5.4%)`, `64,859` cached tokens reused (8/8 in place).
- **Tests & Audit:** `make tests` (0 warnings), `make asan` (0 leaks, 0 UB), `make api-test` (`256/256`), `test_fq4_gpu`, `test_mg_attn_gpu`, `test_mg_parity_gpu`, `test_mg_dflash_gpu`, `test_mg_safety_gpu`, `test_q4x_dflash_ops_gpu`, `test_decode_run_gpu`, `test_mm_gpu`, `test_engine_ledger_gpu mg-30b` (`0` leaked GPU bytes), and `-Rpass-analysis=kernel-resource-usage` (`0` SGPR/VGPR spills across the Muse-Glimmer kernels; of `mm.hip`'s new instantiations, one spills 1 VGPR: the small-grid dense `Q3_K` `gemm_kernel`).

## [0.35.3]: NVIDIA Blackwell (`sm_120`) Zero-Spill Kernel, Prefill, Multi-GPU Pipeline & 768B Staging Pass

Major **NVIDIA Blackwell (`sm_120`, CUDA 13.0)** performance pass built on top of `v0.35.2` (zero AMD Strix Halo HIP regressions). Introduces double-buffered VRAM expert staging (`Ds4StageRing`) and Phase-2 partial-chunk multi-lane prefill packing for 768B DeepSeek-V4.1-Flash, full CUDA-graph decode capture across Qwen4 (`Q4X`), Muse-Glimmer-1.5 (`MG`), and Mistral 5 (`M5`), direct peer-to-peer (`P2P`) + dual-micro-batch multi-GPU pipeline overlap (`PipeDriver`), and a deep `sm_120` zero-spill & prefill kernel pass (`LOCAL>0: 0`, `-156` spilled kernels eliminated, **`0`** spills across all `group_gemm_swiglu_kernel`, `gemm_kernel`, `fq4_*`, and `hc_norm_inject2_kernel` instances). Strictly **0-ULP bit-exact** across `S=1..8`, `plain == drafted`, `1×GPU == 2×GPU`, `piped == unpiped`, and SSD slot swaps, with **100% pass** on `make tests`, `make asan`, `make tsan`, `33/33` `cuda-tests`, `test_mgpu_pipe_gpu`, and `256/256` `test_api.py`.

### Track 1: 768B DeepSeek-V4.1-Flash Staging Ring, Multi-GPU Overlap & Prefill Packing (`src/ds4/`, `src/m5/`, `src/q4x/`, `tools/serve/prefill.c`)

- **Double-buffered VRAM expert staging ring (`src/ds4/hip_ds4_stage.c`, `src/ds4/{ds4_impl.h,hip_ds4_ffn.c,hip_ds4_resident.c,hip_ds4_lane.c,hip_ds4_make.c,hip_ds4_mgpu.c,hip_ds4_guess.c}`):**
  - Replaced synchronous PCIe bounce staging of cold/pinned Tier-1 & Tier-2 experts with an asynchronous double-buffered VRAM staging ring (`Ds4StageRing`) overlapping PCIe H2D transfers with `sm_120` GPU expert compute and AVX-512 CPU offload (`hip_ds4_ffn.c`).
  - Added dedicated GPU test coverage in `tests/gpu/test_ds4_stage_ring_gpu.hip` and enabled `P2P` direct `hipMemcpyPeerAsync` across multi-GPU stages (`ds4`, `q4x`, `m5`) with portable pinned fallback.
- **Multi-GPU micro-batch pipelining (`src/m5/hip_m5_mgpu.c`, `src/q4x/hip_q4x_mgpu.c`, `tests/gpu/test_mgpu_pipe_gpu.hip`):**
  - Implemented dual-micro-batch pipeline overlap across 2×5090 stages (`M5` and `Q4X`) using dedicated stage events and double-buffered handoff buffers so GPU 0 and GPU 1 overlap adjacent prefill/decode chunks (`PipeDriver`, verified bit-exact vs unpiped in `test_mgpu_pipe_gpu` and `test_serve_safety.c`).
- **Phase-2 partial-chunk multi-lane prefill packing (`tools/serve/prefill.c`, `tests/test_serve_safety.c`):**
  - Extended `multi_prefill_piece()` so leftover batch budget after whole-finishing lanes piggybacks partial chunks of queued multi-chunk `READING` lanes (always on streamed models to amortize weight sweeps; bounded `[64, 256]` on resident models to preserve tiny-turn TTFT and SRPT completion). Discrete GPUs only (`osmos_discrete`): on Strix Halo it held a queued short turn's first token back 5-7x (150 tokens on Qwen4-35B: `0.20 s → 0.95 s`) for at most 3% on the long prompt, so a unified APU keeps `v0.35.2`'s packing.

### Track 2: CUDA-Graph Decode Capture & Zero-Host-Sync Control Paths (`src/q4x/`, `src/mg/`, `src/m5/`, `kernels/{q4x_*,attn_core*,m5_ops,ops*}.hip`)

- **Device-resident Q4X & MG decode control blocks (`src/q4x/{hip_q4x_step.c,hip_q4x_attn.c,hip_q4x_moe.c,hip_q4x_layers.c,hip_q4x_draft_mtp.c}`, `src/mg/{hip_mg_step.c,hip_mg_layer.c,hip_mg_bufs.c}`, `tests/gpu/test_q4x_ctrl_gpu.hip`, `tests/gpu/test_mg_attn_gpu.hip`):**
  - Moved per-step decode metadata (`Q4xStepCtrl`, `MgStepCtrl`) into pinned/device buffers and wired CUDA-graph capture/replay for multi-stream decode across Qwen4 (`Q4X`), Muse-Glimmer-1.5 (`MG`), and Mistral 5 (`M5`), eliminating host launch stalls (`qwen4-35b-a3b-fp8 --int4` `S=8` **`916.1 → 1,103.0 tok/s`**, `osmos35b` `S=8` **`779.2 → 1,058.2 tok/s`**, `qwen4-35b-a3b-fp8` lossless `2×5090` `S=8` **`732.0 → 855.4 tok/s`**).
  - Optimized Q4X SSM/DeltaNet, QSA, and attention decode kernels (`kernels/q4x_ssm.hip`, `kernels/q4x_qsa.hip`, `kernels/q4x_attn.hip`, `kernels/attn_score_dot4.hip`, `kernels/attn_core_latent.h`, `kernels/rope.h`).

### Track 3: Blackwell (`sm_120`) Zero-Spill & Prefill Kernel Pass (`kernels/{mv,mm,mm_group,q8,port,attn_core_heads,attn_core_mg16,fq4,q4x,w4a4_group,m5_dsa}.*`)

- **Zero-spill pass (`cuobjdump -res-usage bin/cuda/osmos-serve`: `LOCAL>0: 0`, `STACK>0: 567 → 411`, `-156` spilled kernels eliminated):**
  - `kernels/mv.h`: added `#pragma unroll` on `for (int q = 0; q < R; q++)` in `mv::wide_*`, eliminating 61 stack spills (`67 → 6`).
  - `kernels/attn_core_mg16.h`: 8-wave `kGrpStep=8u` + `grid.z = ctrl.n_runs * 2u` on CUDA, eliminating 12 `fa_mg16` stack spills (`13 → 1`), `-17.4%` attention latency, and lifting Muse-Glimmer `S=1` drafted decode `178.6 → 192.4 tok/s` (session `197.8 → 213.6 tok/s`, `2.38×` over plain).
  - `kernels/mm.h`, `kernels/mm.hip`, `kernels/mm_group.h`: tuned CUDA `kGemmRm/Rn/Wr/Wc = 2,2,2,4` (`BN=128`, `0` spills across all 31 `gemm_kernel` + 12 `gemm_crelu2_kernel`) and `kGmGemmRm/Rn/Wr/Wc = 1,2,4,2` (`PipeB=!osmos_cuda`, `0` spills across all 7 `gemm_gated_mean_kernel`); sequentialized `vg`/`vu` in `group_gemm_swiglu_kernel` and dispatched `<2,1,2,4>` + `<1,1,4,2>` on CUDA (`0` spills across all 22 `group_gemm_swiglu_kernel` instances).
  - `kernels/q4x.hip`: added `#pragma unroll` on `hc_norm_inject2_kernel` (`STACK: 80 B → 0 B` across all 6 instances).
  - `kernels/q8.h`, `kernels/q8.hip`: optimized CUDA Q8 activation quantization and expert decode dispatch.
- **Blackwell prefill acceleration (`+11%` to `+47%` warm 2K prefill, 0-ULP):**
  - `kernels/port.h`, `kernels/attn_core_heads.h`: added `osmos_load_b_s_lds` (`ldmatrix.x4`); upgraded `attn_q4x::fa_whole_kernel<HD>` on CUDA to 4 warps (`__launch_bounds__(128, 2)`, unioned 48 KB SMEM → 2 CTAs/SM, `STACK: 0`), `ldmatrix.x4` for Q/K/P/V, packed `osmos_q8_dequant4_u32`, overlapped `fetch_v`/`fetch_k`, and raised CUDA `kMaxPiece` `64 → 512`.
  - `kernels/w4a4_group.hip`: added multi-CTA `w4a4_softmax_quant_cuda` (`REG: 37, STACK: 0`, 8 tokens/CTA across all 170 SMs) and `w4a4_scored_quant_cuda` for `n_tok >= 64` + `w4a4_route_kernel` (0-ULP identical to single-CTA path), lifting `qwen4-35b-a3b-fp8 --int4` warm 2K prefill `325.7 → 222.0 ms` (**`9,225 tok/s`**, **`+46.7%`**).
  - `kernels/fq4.hip`: zero-C RZ operand in `fq4_mma_u8s8_k32`, `ldmatrix.x4` `fq4_load_b32_lds`, `<2,4,16>` for `n <= 32` swiglu, and `<8,2,16>` (`REG: 251, STACK: 0`) for `fq4_wmma_blds_cuda` when `n > 256` (`0` spills across all `fq4_*` kernels; Muse-Glimmer 4K prefill **`997.9 ms`**, **`4,105 tok/s`**).
  - `kernels/m5_dsa.hip`: adopted `osmos_load_a_lds` / `osmos_load_b_s_lds` (`ldmatrix.x4`) in `dsa_ix_score_wmma_kernel` and `dsa_attn_wmma_kernel`.

### Benchmarks & Qualification (1× & 2× RTX 5090 `sm_120`, CUDA 13.0, 0-ULP Bit-Exact)

- **Verification:** `make -j12 cuda cuda-serve api tests` (0 warnings), `CUDA_VISIBLE_DEVICES=0 make -j12 cuda-tests` (**33/33** PASS), `CUDA_VISIBLE_DEVICES=0,1 bin/cuda/test_mgpu_pipe_gpu` (PASS), `make asan` (0 leaks, 0 UB), `setarch x86_64 -R make tsan` (0 races), `test_api.py` (**256/256** OK), `cuobjdump -res-usage bin/cuda/osmos-serve` (`TOTAL=4019, STACK>0=411, LOCAL>0=0`).
- **Warm 2K / 4K prefill:** `qwen4-35b-a3b-fp8 --int4` `1×5090` **`9,225 / 9,034 tok/s`** (`+46.7%` @ 2K); `qwen4-35b-a3b-fp8` lossless `2×5090` **`9,016 / 10,561 tok/s`** (`+23.0%` @ 2K); `osmos35b` `1×5090` **`7,072 / 7,593 tok/s`** (`+12.3%` @ 2K); `nemochonk --q8-dense` `2×5090` **`7,755 / 9,126 tok/s`**; `muse-glimmer-1.5` `1×5090` **`4,250 / 4,105 tok/s`** (`4K: 997.9 ms`).
- **Multi-stream decode (`decode_bench.py`, `S=1/2/4/8`, 2K/128):**
  - `qwen4-35b-a3b-fp8 --int4` (1×5090): plain `146.7 / 277.0 / 489.5 / 886.8`, drafted **`262.8 / 629.1 / 767.2 / 1,103.0 tok/s`** (`890.6` clean).
  - `osmos35b` (1×5090): plain `136.9 / 264.2 / 482.7 / 834.5`, drafted **`225.9 / 588.3 / 764.3 / 1,058.2 tok/s`** (`883.5` clean).
  - `qwen4-35b-a3b-fp8` lossless FP8 (2×5090): plain `120.5 / 205.1 / 360.8 / 583.7`, drafted **`238.9 / 507.6 / 599.1 / 855.4 tok/s`** (`637.8` clean).
  - `muse-glimmer-1.5` (1×5090, 30B dense): plain `87.4 / 170.6 / 332.6 / 655.5`, drafted **`192.4 / 288.5 / 519.7 / 699.8 tok/s`** (`648.1` clean).
  - `nemochonk-nano-liberated` (95B): `--q8-dense` `2×5090` **`599.7`** plain / **`502.6`** drafted (`S=8`), `--int4-dense` `2×5090` **`694.9`** plain / **`632.2`** drafted (`S=8`), `q1 --kv-q4` `1×5090` **`572.2`** plain / **`221.2`** (`S=1`), BF16 lossless `2×5090` **`534.8`** drafted (`1×5090+CPU`: **`188.7`** plain, 0-ULP == `2×5090`).
  - `osmos-evo-1214-s --q5k-dense` (768B official pack, 24T CPU): `2×5090` plain `37.1 / 55.0 / 71.2`, drafted **`42.2 / 59.5 / 73.8 tok/s`** (`S=1/2/4`); `1×5090` plain `27.3 / 36.6 / 45.0`, drafted **`28.7 / 39.5 / 48.7 tok/s`** (0-ULP == `2×5090`).
  - `ud-q2_k_xl-1214 --q5k-dense` (768B 200 GB, 24T CPU): `2×5090` plain `21.7 / 32.3 / 42.3`, drafted **`26.3 / 34.1 / 44.2 tok/s`** (`4×2K` prefill `83.6 → 26.1 s`, `3.21×`); `1×5090` plain `15.2 / 22.2 / 28.0`, drafted **`18.1 / 23.4 / 28.8 tok/s`** (0-ULP == `2×5090`).
- **Coding session replay (`session_bench.py --fast`, `osmos-api`, 8/8 parsed, 0 loops):** `nemochonk-q1` `1×5090` **`284.5 tok/s`** (`4.9 s`), `nemochonk-q8` `2×5090` **`276.0 tok/s`** (`5.8 s`), `osmos35b` `1×5090` **`251.3 tok/s`** (`5.5 s`), `qwen4-fp8 --int4` `1×5090` **`247.2 tok/s`** (`7.5 s`), `qwen4-fp8` `2×5090` **`219.4 tok/s`** (`8.5 s`), `muse-glimmer-1.5` `1×5090` **`213.6 tok/s`** (`11.8 s`, `2.38×`), `nemochonk-bf16` `2×5090` **`210.1 tok/s`** (`7.2 s`; `1×5090`: **`118.5 tok/s`**, `8/8` == `2×5090`), **`osmos-evo-1214-s --q5k-dense`** `2×5090` **`51.8 tok/s`** (`51.8 s`, `1.75 s` TTFT p50; `1×5090`: **`33.4 tok/s`**, `66.8 s`, `8/8` == `2×5090`), `ud-q2_k_xl-1214` `2×5090` **`30.4 tok/s`** (`94.6 s`; `1×5090`: **`22.6 tok/s`**, `125.4 s`, `8/8` == `2×5090`).
- **4×8 concurrent agents (`agent_bench.py`, `ctx=128K`, 32/32 turns, 28/28 in-place):** `qwen4-fp8 --int4` `1×5090` **`39.9 s`** (`0.18 / 2.83 s` TTFT), `osmos35b` `1×5090` **`41.1 s`**, `qwen4-fp8` `2×5090` **`41.8 s`**, `nemochonk-q8 --int4 --kv-q4` `2×5090` **`41.8 s`**, `nemochonk-q8` `2×5090` **`46.3 s`**, `muse-glimmer-1.5` `1×5090` **`59.0 s`**, **`osmos-evo-1214-s --q5k-dense`** `2×5090` **`276.4 s`** (`3.31 / 25.55 s` TTFT), `ud-q2_k_xl-1214` `2×5090` **`504.8 s`** (`2.00×` vs `v0.35.0`).
- **Multi-conversation SSD-slot throughput (`throughput_bench.py`, `S=1..8`, 0-diff bit-exact):** `osmos35b` `1×5090` **`935.6 tok/s`** (`28.2 s`), `qwen4-fp8 --int4` `1×5090` **`888.0 tok/s`** (`24.7 s`, `6,415 tok/s` prefill), `qwen4-fp8` `2×5090` **`742.1 tok/s`** (`27.4 s`, `6,688 tok/s` prefill), `muse-glimmer-1.5` `1×5090` **`620.3 tok/s`** (`45.0 s`), `nemochonk-q8` `2×5090` **`511.3`** plain / **`484.5`** drafted (`40.5 s`).

## [0.35.2]: Full-Engine, Serve & API Hardening, Correctness & Code-Collapse Pass

Comprehensive non-CUDA hardening and code-collapse release spanning the core engine (`src/{run,mem,cpu,err,model,dflash,lsa,recur,vision,text}`), HIP kernels (`kernels/`), all 8 model families (`ds4`, `q4x`, `m5`, `ink2`, `hy4`, `lfm3`, `mc5`, `mg`), serving layer (`src/serve/`, `tools/serve/`), and OpenAI HTTP API (`tools/api/`), while preserving full shared CUDA portability. Strictly **0-ULP bit-exact** with `v0.35.1` across every active model family (resident, NVMe-streamed, and `--int4`), `S=1..4`, `plain == drafted`, `4K → 128K` context depth, `4×8` concurrent agents (`192/192` turns), and SSD slot swaps; **`0` SGPR/VGPR spills** across all **40 HIP kernel TUs (`3,718` kernels)** on `gfx1151`; **`0` leaked GPU bytes** across `test_engine_ledger_gpu` and `test_vision_gpu`; and **`0` ASan/LSan/UBSan/TSan findings**.

### Part 1: Engine Core, Text, HIP Kernels & All 8 Model Families (`src/`, `kernels/`, `include/osmos/`)

- **Core runtime, memory, model, DFlash, LSA, Recurrence & Vision (`src/{run,mem,cpu,err,model,dflash,lsa,recur,vision}`):**
  - Fixed OOM/cleanup and overflow hazards: `hip_engine_hy4.c` `m_open()` `n_fds` assignment order; `hip_experts_w4a4.c` stream drain before freeing async staging buffers on failed repack; `vision/resize.c` `taps_free()` double-free on OOM; Pixtral `scratch_plan()` `proj_dim` sizing in `vision/hip_vision.c` and thin-image clamp parity in `vision/pixtral.c`; `gguf.c` `size_t` tensor-table overflow & duplicate KV key rejection; `engram.c` `n_layers * cols` `int` overflow & `size_t` indexing; `mrope.c` `int32_t` overflow guards.
  - Hardened memory ledger, tiering & determinism: checked `ledger_ram_left` before `ledger_host_malloc` in `hip_state_parts.c`; settled only the refused pool in `hip_ledger.c` (eliminating redundant stage+primary settles and synchronous discrete VRAM settle sleeps); saturated/NaN-guarded `mem/tier.c`, `mem/pool.c`, `mem/experts_plan.c`, and `cpu/lane.c`; enforced `-ffp-contract=off` on `src/lsa/lsa.o`; invalidated `df_seed_lanes` cursors on error in `hip_dflash_host.c`; wrote F32 `d->x` when `f32_layer_in || ffn` in `hip_dflash_core.c`; failed closed on out-of-range LoopCD in `recur/schedule.c` and hardened `recur/{json,hip_recur_hist,ref_hist,fold}.c`; wired accurate `.seed_window` (`ink2`/`lfm3`/`mc5`), `mg_kv_page_bytes()` (replacing 3.2× F16 overstatement), and consistent `--devices auto` sizing.
- **Text & chat dialects (`src/text/`):**
  - Eliminated `O(K * N)` worst-case scanning in `tokenizer_encode.c` via single-pass `spec_by_lead` defusing with bounded back-window + fail-closed post-check and span-bounded `partition()`, fixing `NULL + 0` / `memcmp(NULL, ..., 0)` UB.
  - Fixed Muse-Glimmer `musechat_render_with()` to emit defused `recipient`/`tool` fields with `bresponse_format` support and guard `r->type == JSON_STRING`; guarded `answer_best()` `except == NULL` and `vocab > INT32_MAX`; distinguished `bpe_whole` OOM from miss; enforced `chat_refused`/`CHAT_IMAGE` inside DSML tool calls, duplicate ATEM key rejection, Qwen vision token refusal, and strict JSON/XML key & budget error propagation; collapsed shared chat/JSON helpers (`chat_validate_render`, `ChatParams`, `qchat_emit_calls`, `json_sort_keys` in `dedupe()`, and split `chat_m5.c`).
- **HIP kernels (`kernels/`, `include/osmos/gpu/`):**
  - Added explicit `__attribute__((aligned(16)))` on LDS vector-cast buffers in `q4x_ssm.hip`, `ink2_mtp.hip`, and `q4x_dflash.hip` (plus 16B pointer alignment check in `ink2_mtp_markov_step_many`).
  - Hardened NaN propagation and quantization safety across SwiGLU/CReLU² clamps (`ops.hip`, `mm.h`, `mm_group.h`, `lane.h`), `q4x_ple.hip`, `m5_dsa.hip` FP8 stores, `w4a4_common.h`, `fq4.hip` (`gs=32` & Q4_1 `mx - mn`), `m5_ops.hip` (`clamped_relu2_q8` & `taken` bitmask in `route_sigmoid_kernel`), `osmos_keep` guards before `(_Float16)` casts, intermediate `hipGetLastError()` checks in `q8.hip`, and host grid/parameter (`isfinite`, `eps_ok`, `grid.y/z <= 65535`) validation.
  - Deleted truly dead kernels (`m5_scatter_f32`, `ops_argmax_add`), collapsed duplicate templates (`m5_dsa.hip` WMMA pair, `m5_ops.hip` wide-norm quartet, `fq4.hip` `store_kv_head`), and replaced scattered magic literals with named `constexpr` constants (`-26` net LOC across `kernels/`, **`0` spills across all `3,718` kernels**).
- **All 8 model families & cross-family collapses (`src/{ds4,q4x,m5,ink2,hy4,lfm3,mc5,mg}`, `src/mem/`):**
  - Fixed family P0s/P1s: MC5 `--int4 --int4-dense` `n > 64` stale `xq/xqd` via unified `mc5_defer_q8()`; LFM3 synchronous stream drain before state advance + `osmos_logits()` settle & `tok_busy` cleanup; HY4 `f->moe_dev` aliasing `moe_dec` moved to `moe_base` + compact live ring serialization; M5 `try_join` `Q5_KR` repack parity, secondary-stage `cpu_lane_wait` on handoff/drain/error, `last_n_spans = 0` reset at step entry, `OPS_MAX_EXPERTS`/`OPS_MAX_TOPK` validation & MTP draft error handling; multi-GPU `StatePart.device_id` + portable bounce save/load across DS4/Q4X/M5; device-switching `mgpu_drain_all` for DS4/Q4X; DS4 `compress_rows_finish` `root_seq` indexing & `fwd_whole_init` error propagation; Q4X multi-GPU overflow settle/reset, `x16_head` probe guard & `q4x_seq_mark` integrity checksums; INK2 max-layer MTP scratch sizing; MG `final_logit_softcapping = 0.0f` acceptance.
  - Collapsed cross-family host infrastructure (`-850` net LOC across families): `hip_step_common.c`, `hip_mat_dispatch.c`, `hip_joint.c`, `hip_moe_stage.c`, `hip_state_seq.c`, `hip_mgpu.c`, `hip_upload.c` (`gpu_repack_{w4a4,q5k}_table`), `DfStdBridge`, `OSMOS_EXPERT_READERS`, `GPU_READ_PIECE`, and `osmos_now_s()`.

### Part 2: Serving Layer (`src/serve/`, `tools/serve/`)

- **Slots & protocol integrity (`src/serve/slots*.c`, `tools/serve/`):**
  - Eliminated ghost `Slots` entries when cancelling an in-flight async spill fails to replace; unified `ram_bytes + inflight_bytes + next_bytes <= o.ram_bytes` accounting; reaped completed spill jobs promptly (`slots_poll()`); unlinked unstarted queued spill jobs in O(1) on cancel; unlinked/dropped corrupt backing disk files on I/O failure without dropping on transient `osmos_kv_full`; added `slots_touch()` to skip redundant D2H + eviction on exact prefix hits; broke LRU timestamp ties deterministically by slot name; blocked `SIGTERM`/`SIGINT` in the async spill thread.
  - Prevented `DONE`/`ERR` output after `FATAL` in `stop_lanes()` and `round_plan_lanes()`; raised `STOP`/`QUIT` to `PRIO_CTRL`; bounded `Images.v` and `Multi.wait` memory bytes; avoided per-decode-token `O(nwait * prompt)` scans via early-exit + `LaneMatch` caching; O(1) wait-deque head pop; coalesced `fflush()` and Phase-2 prefill sampling rows.
- **Prefill scheduling, drafting & auto-KV (`tools/serve/{prefill.c,multi.c,kv_sched.c,round_plan.c,main.c,fit_hint.c}`):**
  - Extracted `tools/serve/prefill.c` with SRPT prefill scheduling capped by `SERVE_SHORT_STREAK_MAX` (finishing short prompts ahead of long reads without starvation and avoiding wasted KV prefill under pressure), coalescing waiting arrivals when idle and pacing admissions `1`/round while decoding, while preserving original `t0` across preemption.
  - Clamped per-lane draft counts to remaining tokens in the current KV page instead of dropping drafts to `0` near page boundaries; trimmed spare draft pages in reverse confidence order; passed `enc_reserve` and per-family `OsmosFacts.lane_state_bytes` / `read_batch_cap` into auto-KV sizing and prefill batching; included `cpu_threads` in `fit_hint` cache keys and skipped fit hints when `--devices` is explicit.
  - Updated `tools/serve/kv_pool_test.py` `tier3` to place the long prompt oldest in its atomic burst so SRPT's anti-starvation cap deterministically exercises live Tier-3 `READING` preemption on GPU.
  - **Opt-in shared-prefix checkpointing (`--slot-shared` / `osmos.json` `"slots": {"shared": true}`, [#159](https://github.com/mrsirg97-rgb/libosmos/pull/159) by [@aiordanescu](https://github.com/aiordanescu)):** Added `slots_shared()` and `conv_share_with()` so when two prompts share a prefix (at least `--slot-min` tokens past what was reused — e.g. coding-agent system prompt + tools across new chats or compactions, or concurrent lanes admitted together), the read stops once at the divergence boundary (`oseq_prompt` + `conv_keep_start()`) and saves that shared prefix as its own slot for subsequent prompts to reuse directly. Wired with `batch_phase()` seeding against `conv_prompt_end()`, `conv_continue_match()` sharing across all reuse paths, `slots_touch()` dedup, and opt-in gating (zero overhead when off).

### Part 3: OpenAI HTTP API (`tools/api/`)

- **Security & fail-closed framing (`prompt_defuse.c`, `image.c`, `request_messages.c`, `chat.c`, `http_body.c`, `engine_reader.c`, `engine_cmd.c`):**
  - Unified `prompt_defuse.c` into a single `visit_leaves()` walker covering `"text"`, `"output"`, and `"thinking"` strings (closing Mistral 5 unclosed `thinking → text` special-token injection seam) and defused `response_format` alongside messages/tools.
  - Added `"input_image"` handling in `image.c` / `request_messages.c` plus defense-in-depth `a->vision.pad` scan in `chat.c` when `im.n == 0` (closing Muse-Glimmer vision placeholder bypass).
  - Changed chunked HTTP body reading in `http_body.c` to grow incrementally as bytes arrive (closing upfront allocation DoS on declared chunk sizes).
  - Failed closed on malformed `IMG` responses in `engine_reader.c`, probed client disconnect between multi-image staging calls, returned `bool` from `engine_stop()`, bounded post-`STOP` drain (`REPLY_STOP_DRAIN_MS`), and accounted pre-done OOM errors in `engine_mark_error()`.
- **RFC 9110 compliance, UX, shutdown & collapses (`http_write.c`, `server.c`, `request*.c`, `dialect.c`, `config_read.c`, `cli.c`, `engine.c`, `json_tree.c`, `answer.c`):**
  - Enforced zero-body `HEAD` error responses in `http_send_h()`; bounded `accept4` loops with `g_stop_count` checks, zero-delay forced drain on second signal, event-driven worker-exit wakeup (`wake_wfd`), and `pidfd_open`+`poll` child exit wait in `engine_quit()`.
  - Propagated shape-render OOM as HTTP 500; centralized conflicting `thinking`/`reasoning_effort` validation across all 9 dialect variants (`Dialect.off_effort`) with upfront Qwen/Qwen4 effort checks; mapped engine `"wait queue full"` and staged `IMG` saturation to HTTP **503** + `Retry-After`; stripped EOS in `reply_reasoning_tokens()` for block-shaped dialects; rejected `kv_q8` + `kv_q4` conflicts, validated vision caps and `--check --host`, scrubbed secret buffers via `api_scrub()`, guarded `cli_tokenize()` upper bounds, propagated `tree_budget` into `loop_read_with()`, and made `engine_destroy()` self-contained.
  - Deleted dead API symbols (`loop_fill`, `Engine.ready_cv`, `engine_kv_tokens`, `engine_metrics`, `http_stream_open_h`, `case 501`), extracted `tools/api/json_tree.c` with shared `json_clone_message()`, and collapsed `answer.c` chunk/delta, `json_num_{f64,i64}`, `loop_tool_run_end()`, and `http_send_buf()` helpers.

### Qualification & Verification (AMD Strix Halo `gfx1151`, 128 GB, ROCm)

- **Host, Sanitizers, API & Installer:** `make tests` (0 warnings), `make asan` (ASan+LSan+UBSan, `0` leaks/`0` UB), `make tsan` (`0` races), `make api-test` (**256** tests OK, 0 failures), `tools/install/test_install.py` (**113/113**), `tools/serve/test_drive.py` (**7/7**).
- **GPU Tests & Kernel Spill Audit:** `make gpu-tests` (**158/158** binaries passed, `0` failures, `0` leaked GPU bytes in `test_engine_ledger_gpu`), `test_vision_gpu` (`qwen4-35b-a3b/mmproj-BF16.gguf`: `1,170,756,020 B` exact, `0` leaked bytes), and full `-Rpass-analysis=kernel-resource-usage` audit (**40 TUs, 3,718 kernels, `0` SGPR/VGPR spills**).
- **Live-GPU Serving Invariants:** `parallel_test.py` (`minicpm5`, `osmos1.7b`, `qwen4-35b-a3b`), `slot_test.py` (`minicpm5`, `qwen4-35b-a3b`, and `osmos-evo-1214-s` including `--slot-shared` greedy, drafted & short-suffix drafted checks: `osmos-evo-1214-s` `15.2 → 8.0 s` drafted / `32.8 → 9.2 s` greedy, `minicpm5` `2.8 → 1.4 s` drafted), and `kv_pool_test.py` (`minicpm5`, `osmos1.7b`, all 8 tiers including deterministic `tier3` preemption) — **100% passed, 0-ULP exact**.
- **Real-Model 0-ULP & Performance Parity vs `v0.35.1` (`--against`, 0 diffs across every stream, turn & depth):**
  - **Multi-stream decode (`decode_bench.py`, `2048/128`, `S=1/2/4` plain & drafted):** all 7 active families on disk (`minicpm5`, `inkling-2-mini`, `muse-glimmer-1.5`, `osmos1.7b` LSA, `qwen4-35b-a3b`, `nemochonk-nano-liberated-q1`, `osmos-evo-1214-s`, `osmos-evo-1214-s-fast`, `ud-q2_k_xl-1214` + fixed-108G `S=1` A/B/A) plus `--int4` (`minicpm5`, `qwen4-35b-a3b`, `muse-glimmer-1.5`) — **100% 0-ULP exact**, flat to faster (`qwen4-35b-a3b`: `+1.6%` to `+10.3%`, `--int4` `+0.5%` to `+5.8%`; `osmos-evo-1214-s-fast` plain: `+2.0%` to `+10.4%`; `osmos1.7b`: `+0.8%` to `+1.0%`).
  - **Concurrent agents (`agent_bench.py`, `4×8`, `ctx=131K`):** `minicpm5` (`101.9s`), `inkling-2-mini` (`152.6s`, p95 TTFT `18.91 → 17.08s`), `qwen4-35b-a3b` (`100.7s`, `≤2K` p95 `19.05 → 17.17s`), `muse-glimmer-1.5` (`261.4s`), `nemochonk-nano-liberated-q1` (`137.8s`), `osmos-evo-1214-s` (`341.2s`) — **`192/192` turns 0-ULP exact**.
  - **SSD-slot reuse (`throughput_bench.py`, `S=1/2/4`):** `minicpm5`, `qwen4-35b-a3b`, `osmos-evo-1214-s` (drafted `S=1/2/4` wall `82.8/116.1/206.5s → 77.3/116.1/206.0s`, clean `28.5/45.0/56.0 → 30.5/45.0/57.3 tok/s`) — **100% 0-ULP exact**.
  - **Context-depth prefill & decode (`4K → 32K → 64K/128K`):** `osmos1.7b`, `qwen4-35b-a3b`, `nemochonk-nano-liberated-q1`, `minicpm5`, `muse-glimmer-1.5`, `osmos-evo-1214-s` — **`18/18` depth points 0-ULP exact** and flat to faster.

## [0.35.1]: Defensive `FQ4` W4A8 WMMA & Draft Attention Split-K Merge Hardening

Focused defensive hardening across the `FQ4` `W4A8` (`v_wmma_i32_16x16x16_iu8`) and `attn_df16` split-K merge kernels alongside expanded partial-tile GPU test coverage, motivated by [#153](https://github.com/mrsirg97-rgb/libosmos/issues/153). Strictly **0-ULP bit-exact** with `v0.35.0` across `M = 1..520` and `plain == drafted`, with **`0` spills** across every kernel in `fq4.o` and `attn_core.o` and lower VGPR pressure on `fq4_wmma_kernel` (`69 → 66`) and `fq4_gate_up_swiglu_wmma` (`141 → 113` at `RN=1`, `184 → 166` at `RN=2`).

### Hardening (`kernels/fq4.hip`, `kernels/attn_core_draft_g16.h`, `tests/gpu/test_fq4_gpu.hip`)

- **Uniform-wave WMMA loops & aligned LDS in `kernels/fq4.hip`:**
  - Removed per-lane `if (tok_ok[rn])` / `if (!tok_ok[rn]) continue;` guards from the inner K-loops of `fq4_wmma_kernel` and `fq4_gate_up_swiglu_wmma` (inactive lanes already hold zeroed activations/scales and skip global stores), eliminating divergent `s_and_saveexec_b32` transitions immediately around `v_wmma_i32_16x16x16_iu8` on partial tiles (`n_tok < 16`).
  - Changed `fq4_gate_up_swiglu_wmma`'s `__shared__ int sB[16][BN][4]` (4-byte aligned, cast to 16-byte-aligned `osmos_i4`) to `__shared__ int4 sB[16][BN]` for guaranteed 16-byte `ds_load_b128` alignment, replaced the epilogue `if (!tok_ok[rn]) continue;` beside `osmos_other_half` with `if (tok_ok[rn]) { ... }`, and rolled the `g` sub-block loop (`#pragma unroll 1`) to drop `RN=1` from `141 → 113` VGPRs (`0` spills; Muse-Glimmer-1.5 DFlash-2 `test_mg_dflash_gpu`: **`59.37 tok/s`** `4.33×` over `13.72 tok/s` plain, `S=4` **`139.53 agg tok/s`**, 0-ULP exact).
  - Double-buffered `sXs[2][BN + 1]` in `fq4_wmma_blds_kernel` and `fq4_gate_up_swiglu_split` to match the CUDA B-in-LDS kernels and eliminate the latent `GSTEP == 8` WAR hazard.
- **Full-wave `merge_wave_g` in `kernels/attn_core_draft_g16.h`:**
  - Replaced the early `if (sub >= dims_per_blk) return;` before `merge_wave_g` (`osmos_other_half` / `__shfl_xor_sync(0xFFFFFFFFu, ..., 16)`) in `fa_df16_merge_kernel` with clamped inactive indices and a store-only `if (!hf && lane_ok)` guard so all 32 lanes stay active across non-power-of-two GQA ratios (e.g. `G=6`).
- **Exhaustive partial-tile & adversarial poisoned-tail tests (`tests/gpu/test_fq4_gpu.hip`):**
  - Expanded `fq4_mat`, `fq4_mat_multi`, and `fq4_gate_up_swiglu` 0-ULP invariance sweeps to cover every `M = 2..17` plus `31, 32, 33, 63, 64, 65, 128, 513` (`part == NULL` and `part != NULL`).
  - Added poisoned-tail (`q=127, sx=NaN, xsum=NaN` in rows `>= m`) and output canary checks across `M = 2, 3, 7, 13, 14, 15, 17, 31, 33, 63` verifying zero `NaN` leakage into active rows and zero out-of-bounds writes past row `m`.

## [0.35.0]: NVIDIA Blackwell (`sm_120`) CUDA Backend, Multi-GPU Pipeline, Tiered VRAM/RAM/NVMe Offload, M5 Native `Q4_0` KV & Liberated NemoChonk Packs

Full first-class **NVIDIA Blackwell (`sm_120`, CUDA 13.0)** backend and discrete-GPU engine architecture alongside zero-regression AMD Strix Halo (`gfx1151`) HIP parity. Replaces cuBLAS/TensorRT-LLM with native `sm_120` IMMA (`s4`/`s8`) and F16/BF16 Tensor Core kernels, bandwidth-tiered **VRAM → pinned DDR5 → NVMe Membrane** expert placement, bandwidth-weighted multi-GPU pipeline splitting (`--devices 0,1` / `auto`), hybrid AVX-512 CPU offload (`--cpu-threads`), native Mistral 5 `Q4_0` paged KV cache (`--kv-q4`), and two new liberated 95B NemoChonk packs (`nemochonk-nano-liberated` and single-32 GB GPU `nemochonk-nano-liberated-q1`). Strictly **0-ULP bit-exact** across `S=1..8`, `plain == drafted`, DFlash2 vs inline MTP, `1×GPU == 2×GPU`, and SSD slot swaps.

### Track 1: NVIDIA Blackwell (`sm_120`) CUDA Kernel Optimizations (`kernels/`, `include/osmos/gpu/cuda/`, `cuda.mk`)

- **Whole-engine `W4A4` (`W4H32`) native IMMA (`kernels/w4a4.hip`, `kernels/w4a4_group.hip`, `kernels/w4a4_crelu2.hip`):**
  - Native `mma.sync.aligned.m16n8k32.row.col.s32.s4.s4.s32` for dense GEMMs, grouped MoE SwiGLU/CReLU², and 1-barrier ping-pong K-split + unrolled/parallel MoE router (`qwen4-35b-a3b-fp8 --int4` hits **`916.1 tok/s`** steady / **`801.3`** clean drafted `S=8` on 1×RTX 5090; 95B `nemochonk-nano --q8-dense --int4` hits **`276.0 / 533.2 tok/s`** `S=1/4` on 2×5090).
- **Muse-Glimmer-1.5 `W4A8` (`FQ4`) & DFlash2 Tensor Core pass (`kernels/fq4.hip`, `kernels/mm.hip`, `kernels/q4x_dflash.hip`, `src/dflash/dflash_impl.h`):**
  - Enabled `df_ring_f16()` on CUDA (activating F16 Tensor Core `attn_df16` + fused `q4x_df_k_rms_rope_ring_f16`, cutting `S=8` DFlash2 attention ~27× and halving ring VRAM), added CUDA low-grid `CT=4` dispatch in `mm.hip` (`2.4×` faster narrow-row BF16 projections), 1024-thread exact `conv_add_rms_wide_cuda_kernel` (`>3×` faster), coalesced 16-warp `select_lanes_cuda_kernel`, and `RN=4` wide `lm_head` dispatch in `fq4.hip` (`muse-glimmer-1.5` drafted `S=1/2/4/8`: `165.2/258.1/399.0/497.6 →` **`178.6/286.8/492.8/654.4 tok/s`**, plain **`85.3 → 635.4 tok/s`**).
- **Sub-Q4, codebook, MXFP4, FP8 & BF16 kernels (`kernels/{mv,mm,mm_fp4,q8,q8_experts,q4x_ssm,q4x_qsa,m5_dsa,m5_gdp}.hip`):**
  - Optimized `IQ1_M`/`IQ1_S`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`/`Q2_K`/`Q4_K`/`Q5_K`/`Q5_KR`/`MXFP4`/`FP8_128` decode GEMVs and grouped MoE kernels, register-direct `BF16`/`BF16R` `n<=8` matmuls, `CT=1` sub-slabbing, and enabled QSA + Tier-0 VRAM experts for `q4x` on CUDA.

### Track 2: Discrete-GPU Tiered Memory, Multi-GPU Pipeline & Hybrid CPU Offload (`src/mem/`, `src/m5/`, `src/q4x/`, `src/ds4/`, `tools/serve/`)

- **Bandwidth-tiered VRAM / pinned RAM / NVMe Membrane (`src/mem/{tier.c,hip_ledger.c,hip_experts_dev.c,cuda_slots.c}`):**
  - Separate discrete-GPU VRAM + host RAM tracking in `OsmosLedger`, bandwidth-ranked tier placement (`Tier 0` VRAM → `Tier 1` portable pinned DDR5 → `Tier 2` NVMe Membrane), and hybrid AVX-512 CPU offload (`--cpu-threads`) for Tier-1 spilled experts.
- **Bandwidth-weighted multi-GPU pipeline split (`--devices 0,1` / `auto` in `src/{m5,q4x,ds4}/hip_*_mgpu.c`):**
  - Contiguous layer partitioning across GPUs by `(avail_vram * bw_gbps)` with portable pinned bounce buffers, CUDA graph capture per stage (`!cur->cpu` guarded), and `W4H32`-aware layer sizing.
- **Serving & multi-GPU hardening (`tools/serve/{main.c,multi.c}`, `src/{m5,q4x,ds4,run}/`):**
  - Discrete-GPU `kv_vram_room()` + `--stream-ngram` Engram exclusion in `tools/serve/main.c` and exact `w4a4_takes` sizing in `osmos_gguf_bytes` so auto-KV sizes strictly against actual GPU VRAM (with per-lane SSM reserve) without oversizing on host RAM or SSD-streamed Engram tables.
  - Clamped secondary-stage `kv_synced` after every `kv_pool_trim` across `m5` (`m5_seq_mark_load`, `m5_mtp_draft_all`, `m5_step`), `q4x`, and `ds4`, guaranteeing 0-diff bit-exactness across `prompt-point` and SSD `slot` swaps on multi-GPU.
  - Capped multi-lane prefill batching to `2048` tokens when `sv->window < 2048` (DS4 DSpark tap buffer) and synced `compact_head` `k0 = 0` in `ds4_mgpu_handoff_back`.

### Track 3: Mistral 5 Native `Q4_0` KV Cache (`--kv-q4`) & Liberated NemoChonk Packs (`src/m5/`, `kernels/m5_dsa.hip`, `tools/install/`)

- **Native `Q4_0` paged KV cache (`--kv-q4`):** added `M5_KV_Q4_0` (`18 B / 32` elements) across DSA + inline MTP attention, paging, and state save/load (`m5_kv_page_bytes_fmt` alongside public `m5_kv_page_bytes`), cutting 1M KV to ~`3.0 GiB`.
- **New installer packs (`tools/install/packs.json`, `test_install.py`):** added SHA-256-pinned `nemochonk-nano-liberated` (lossless MXFP4 + BF16/Q8/Q5_K) and `nemochonk-nano-liberated-q1` (`QAT-IQ1_M` + `Q5_K` dense + `--kv-q4`, fitting 95B at 1M context on one 32 GB GPU).

### Benchmarks (2× RTX 5090 `sm_120`, Threadripper 7960X, 96 GB DDR5-6400, 990 PRO NVMe, CUDA 13.0, 0-ULP bit-exact)

- **Multi-stream decode (`decode_bench.py`, `S=1/2/4/8`, 2K/128):**
  - `qwen4-35b-a3b-fp8 --int4` (1×5090): plain `137.5 / 254.1 / 473.8 / 794.7`, drafted **`263.1 / 605.9 / 716.3 / 916.1 tok/s`** (`801.3` clean; DFlash2 `212.4 / 456.5 / 590.9 / 691.3`).
  - `osmos35b` (1×5090): plain `129.0 / 237.7 / 452.9 / 766.5`, drafted **`223.1 / 497.4 / 673.3 / 779.2 tok/s`** (`742.7` clean).
  - `muse-glimmer-1.5` (1×5090, 30B dense): plain **`85.3 / 164.8 / 328.5 / 635.4`**, drafted **`178.6 / 286.8 / 492.8 / 654.4 tok/s`** (`608.6` clean).
  - `nemochonk-nano-liberated-q1 --kv-q4` (1×5090, 95B): plain **`178.3 / 300.3 / 448.8 / 521.7`**, drafted **`216.9 / 293.3 / 416.1 / 391.8 tok/s`**.
  - `qwen4-35b-a3b-fp8` lossless FP8 (2×5090): plain `114.9 / 210.8 / 360.9 / 605.4`, drafted **`250.8 / 533.5 / 578.0 / 732.0 tok/s`**.
  - `nemochonk-nano-liberated` (2×5090, 95B): `--q8-dense --int4` **`276.0 / 405.1 / 533.2`** (`S=1/2/4`); `--q8-dense` **`589.5`** plain / **`540.4`** drafted (`S=8`); BF16 lossless **`574.5`** plain / **`457.6`** drafted (`S=8`), BF16 `--int4` **`260.4 / 413.0`** (`S=1/2`).
  - `ud-q2_k_xl-1214 --q5k-dense` (2×5090 + 24T CPU, 768B): plain `20.7 / 30.8 / 40.0`, drafted **`24.4 / 31.8 / 41.5 tok/s`** (`S=1/2/4`).
- **4 concurrent coding agents × 8 turns (`agent_bench.py`, `ctx=128K`, 32/32 turns, 28/28 in-place):**
  - `qwen4-35b-a3b-fp8 --int4` (1×5090): **`42.3 s`** (`p50/p95` TTFT **`0.21 / 3.28 s`**); `osmos35b` (1×5090): **`42.6 s`** (`0.28 / 4.36 s`); `nemochonk-nano --q8-dense --int4 --kv-q4` (2×5090): **`42.6 s`** (`0.22 / 2.75 s`); `qwen4-35b-a3b-fp8` (2×5090): **`45.1 s`** (`0.25 / 3.74 s`); `nemochonk-nano-liberated-q1 --kv-q4` (1×5090): **`46.9 s`** (`0.31 / 3.70 s`); `nemochonk-nano --q8-dense` (2×5090): **`47.7 s`** (`0.26 / 3.40 s`); `nemochonk-nano` BF16 lossless (2×5090): **`53.2 s`** (`0.35 / 3.96 s`); `muse-glimmer-1.5` (1×5090): **`59.5 s`** (`0.32 / 6.06 s`); `ud-q2_k_xl-1214` (2×5090): **`1009.2 s`**.
- **Multi-conversation SSD-slot throughput (`throughput_bench.py`, `S=1..8`, 0-diff bit-exact):**
  - `qwen4-35b-a3b-fp8 --int4` (1×5090): **`796.5 tok/s`** drafted (`28.9 s` wall) / **`720.7`** plain; `osmos35b` (1×5090): **`772.6`** (`31.1 s`) / **`722.8`**; `qwen4-35b-a3b-fp8` (2×5090): **`661.9`** (`33.2 s`) / **`551.7`**; `muse-glimmer-1.5` (1×5090): **`585.2`** / **`602.1`** (`46.1 s`); `nemochonk-nano --q8-dense` (2×5090): **`515.9`** (`41.4 s`) / **`511.4`**; `nemochonk-nano-q1 --kv-q4` (1×5090): **`424.6`** (`S=4`) / **`501.6`** plain (`44.3 s`).

## [0.34.4]: Pixtral 30L Vision Layer-29 SwiGLU Exact Power-of-Two Scaling ([#150](https://github.com/mrsirg97-rgb/libosmos/issues/150))

Focused correctness and determinism fix for Mistral 5's shared Pixtral 30L vision encoder (`mmproj-m5-nano-bf16.gguf` and `mmproj-m5-flash-bf16.gguf`) when real images trigger activations past `f16` range (`65,504.0`). Thanks to [@TheSource81](https://github.com/TheSource81) for reporting [#150](https://github.com/mrsirg97-rgb/libosmos/issues/150)! Strictly **0-ULP bit-exact** with `v0.34.3` on every in-range image, **`0` VGPR/SGPR spills**, **`0` leaked GPU bytes**, and **0 ASan/LSan/UBSan/TSan findings**.

### Root Cause

- Mistral 5's Pixtral 30L ViT backbone contains massive-activation channels in `v.blk.29.ln2.weight` (`[1280]=11.6875`, `[484]=9.625`) feeding quadratic SwiGLU (`silu(g) * u`) on Layer 29, with theoretical ceilings up to `329,923` (`~5×` over IEEE-754 `f16` max `65,504.0`). On real chart and screenshot PNGs at the default `--vision-tokens 1024`, Layer 29 SwiGLU channel `5135` crosses `65,504.0` (e.g. `65,816.55`), tripping `vit_swiglu`'s strict `f16` range check (`vision: an activation past f16's range (refused)`).

### Fix (`kernels/vit.hip`, `include/osmos/gpu/vit_ops.h`, `src/vision/`)

- **Per-token exact IEEE-754 power-of-two scaling in `vit_swiglu` (`kernels/vit.hip`, `include/osmos/gpu/vit_ops.h`, `src/vision/{hip_vision.c,hip_vision_impl.h,hip_vision_muse.c}`):**
  - Replaced `swiglu_vec_kernel` with 1-block-per-row `swiglu_row_kernel` (`85` VGPRs, `39` SGPRs, **`0` spills**, `16` waves/SIMD, 128-bit `float4` loads, 1-pass register cache for `xts <= 6144` and 2-pass fallback wider). For each token row `t`, computes `row_max` via `block_max<256>` over finite `|silu(g) * u|`: when `row_max <= 65,504.0f`, sets `row_scale[t] = 1.0f` (zero mantissa change); when `row_max > 65,504.0f`, derives the exact power-of-two exponent `k = ((bits(row_max) >> 23) & 0xff) - 141` mapping `row_max * 2^-k` into `[16,384, 32,768)` with full ~22-bit dual-`f16` precision.
  - Guarded the scaled F32 product with `osmos_keep(vs)` before the `(_Float16)` cast so AMDGPU LLVM never fuses `(_Float16)(v * inv_s)` into `v_fma_mixlo_f16` (`0` occurrences), preserving exact 0-ULP parity with `v0.34.3` and CUDA across subnormal halfway ties.
  - Multiplied by `row_scale[t]` in `vit_down_residual` (`down_dual_residual_kernel`: `233` VGPRs, `24` SGPRs, **`0` spills**) and unfused `vit_residual` (`residual_vec_kernel` / `residual_kernel`: `14–16` VGPRs, **`0` spills**) so fused and unfused paths stay 0-ULP bit-exact.
  - Added `row_scale` (`n * sizeof(float)` for Pixtral, `0` otherwise) to `scratch_plan` (`SCRATCH_BUFS` `16 → 17`), keeping `osmos_vision_bytes` and `OsmosLedger` byte-exact (`0` leaked GPU bytes).
- **Non-finite fail-closed hardening (`kernels/vit.hip`):**
  - `vit_swiglu` still sets `*overflow` on any `NaN` or `±Inf` even when `row_scale != NULL`.
  - Hardened `vit_rmsnorm` and `vit_layernorm` (`21–24` VGPRs, **`0` spills**) so non-finite `mean`/`var`/`ms`/`rstd` (e.g. `1e20^2 → +inf → rsqrt(+inf) = 0`) always trip `*overflow` rather than silently zeroing outputs.

### Verification (`tests/gpu/test_vit_ops_gpu.hip`, `tests/gpu/test_m5_vision_gpu.hip`)

- **0-ULP parity & speed vs `v0.34.3`:** 10/10 real chart PNGs (`docs/charts/*.png`) match `v0.34.3` FNV-1a hashes bit-for-bit (`same=true`, ~5–10 ms faster per encode via `float4` loads).
- **Overflowing-token F32 oracle parity:** real `1200×900` chart hitting Layer 29 SwiGLU `65,816.55` encodes cleanly (`0-ULP` repeatable across interleaved multi-image calls) with `post_ln` **`cos=0.9999996`**, **`rel_rms=1.55e-5`**, **`max_abs=1.10e-6`** against an exact F32 Layer-29 reference.
- **Tests, ledger & sanitizers:**
  - `test_vit_ops_gpu` (new `swiglu_scaled` up to `2.5e6`, subnormal halfway-tie guard, fused == unfused 0-ULP, `norm_nonfinite`), `test_m5_vision_gpu` on both Mistral 5 Nano (`4.50 GiB` exact, golden `cos=1.000000 max_abs=0.00029`) and Mistral 5 Flash (`4.61 GiB` exact, golden `cos=1.000000 max_abs=0.00061`) including the self-contained Issue #150 regression, `test_vision_gpu` (Qwen4, `1,170,756,020 B` exact), `test_mg_vision_gpu` (Muse-Glimmer + 30B multimodal E2E), and `test_engine_ledger_gpu` (`0` leaked GPU bytes).
  - `make tests`, `make asan` (ASan+LSan+UBSan), `make tsan` (0 races), `tests/api/test_api.py` (`253/253`), and `tools/install/test_install.py` (`113/113`).

## [0.34.3]: Multi-Stream Snappiness, TTFT / p50–p99 Tail Latency, Unified Memory Management & Pack Cleanup

Cross-pack latency, memory-management, multi-stream scaling, and catalog-cleanup release benefiting every resident and streamed family. Delivers **`−42.4%` to `−59.1%` wall time** (`1.74×–2.45×`), **`−88.2%` to `−94.0%` p50 TTFT** (`8.5×–16.7×`), **`−65.8%` to `−74.9%` p95 TTFT**, **`−53.5%` to `−72.2%` p99/max TTFT**, and **100% (`28/28`) in-place cache hits** across 4-agent 64K-context workloads (`minicpm5`, `inkling-2-mini`, `muse-glimmer-1.5`, `nemochonk-nano --int4`), **`−7.3%` to `−21.9%`** wall time on constrained-RAM SSD slot thrashing, and **`+14.3%` to `+31.1%` `S=8` clean decode** / **`−70.6%` to `−87.2%` in-place TTFT** on multi-conversation SSD-slot throughput — while retiring 11 deprecated packs (keeping all engine/kernel/dialect/test code intact). Strictly **0-ULP bit-exact** (`plain == drafted`, `S=1..16`, `v0.34.2 == v0.34.3` across every benchmark), **`0` VGPR/SGPR spills**, **`0` leaked GPU bytes**, and **0 ASan/LSan/UBSan/TSan findings**.

### Track 1: Multi-Stream TTFT, p50–p99 Tail Latency, `auto_kv` & `osmos-api` Snappiness (`tools/serve/`, `tools/api/`, `src/ds4/`, `src/text/`, `src/run/`)

- **Multi-lane `auto_kv` sizing (`tools/serve/main.c`, `include/osmos/run/engine.h`, `src/run/hip_engine_*.c`, `src/lfm3/hip_lfm3_bufs.c`):**
  - Added `kv_page_bytes` to `OsmosFacts` across all 8 families (with unified `lfm3_kv_page_bytes` counting LSA's `ik`/`cent`/`mem` slabs alongside K+V) so `osmos-serve`'s automatic KV pool (`--kv-tokens auto`) scales cleanly with `--parallel` up to `parallel * max_ctx` within free unified RAM (capped cleanly by `--fill` headroom) instead of capping at a single lane's `max_ctx`. Eliminates cross-agent KV thrashing on 4–16 concurrent resident agents (`12–16/28 → 28/28` in-place hits).
- **Batched adaptive chunked prefill, wait-queue backfilling & lazy KV reclaim (`tools/serve/{multi.h,multi.c,conv.c,conv_read.c,kv_sched.c,round.c,stdin_reader.c,proto.c}`):**
  - **Batched multi-lane prefill (`conv_read_batch`):** packs concurrent `READING` lanes into a single `osmos_read()` + `oseq_seed_all()` pass (skipping the `n - 1` prompt split & mark on `!osmos_reads_apart` families, and splitting cleanly into phase-1 + final-token phase-2 on `osmos_reads_apart` families). Refuses in-batch preemption on KV-full (`!n_ans && nb == 1`, dropping to one lane first; `test_serve_safety` `G1b`) and closed a `conv_read.c` `read_seqs` realloc bug (`test_serve_conv` #15).
  - **Adaptive 4-page interleaved chunking (`SERVE_INTERLEAVE_CHUNK_PAGES = 4u`, `2048` tokens):** when decoding lanes are active (`n_ans > 0`), prefills slice at the `2048`-token compute-bound knee (`MC5/MG/LFM3/HY4_STEP_TOKENS`), keeping decode p50–p99 responsive without incurring the extra weight-read and stagger overhead of 512-token slices (verified via `1u` vs `4u` ablation: `agent:mc5` wall `109.2 → 97.4 s`, TTFT p95 `11.55 → 6.99 s`; `tput:mc5` S=2 prompts `2,605 → 3,302 tok/s`).
  - **Wait-queue backfilling & circular `wait` deque (`multi.c`):** O(1) ring deque for waiting `GEN` requests + bounded backfilling (`SERVE_SHORT_STREAK_MAX`) so shorter/fitting turns aren't head-of-line blocked behind a large prompt waiting for KV pages.
  - **Lazy KV page reclamation (`kv_sched.c`):** evicts idle lanes' KV pages lazily only when free pool pages are actually needed, preserving warm conversations across bursty multi-turn pauses.
  - **Background `LINE_GEN` parsing (`stdin_reader.c`, `proto.c`):** parses incoming `GEN` commands (token arrays, sampling params, mark/image metadata) on the reader thread off the GPU scheduler loop.
  - **Smart lane selection (`pick_lane` in `multi.c`):** when `Slots` holds a strictly longer prefix than any warm idle lane, assigns an empty/LRU lane so warm conversations stay hot instead of being overwritten.
- **`osmos-api` tokenization & SSE snappiness (`src/text/tokenizer_encode.c`, `tools/api/{prompt.c,answer.c,chat.c,http_write.c,engine_reader.c}`):**
  - Added single-pass `tokenizer_encode_mark` (avoids double-tokenizing prompts with user-turn marks).
  - Coalesced SSE response headers + opening frame into a single `sendmsg()` (`http_stream_open_raw_h` / `send_iov` in `http_write.c`) and trimmed per-token pipe/SSE jitter in `answer.c` / `engine_reader.c`.

### Track 2: Unified Memory Management, Pinned Async DMA & Async Non-Destructive `Slots` (`src/mem/`, `src/serve/`, `src/q4x/`)

- **Pinned `STATE_CHUNK` async DMA & 4-lane xxh64-style `StatePartsHash` (`src/mem/hip_state_parts.c`, `include/osmos/gpu/state_parts.h`, `tests/test_state_hash.c`):**
  - Replaced unpinned synchronous `hipMemcpy` with ledger-tracked pinned `STATE_CHUNK` staging buffers (`ledger_host_malloc` when `ledger_left >= STATE_CHUNK`, else pageable fallback without stalling `settle()` or setting `ledger_why`) + async `hipMemcpyAsync` on `state_parts_save` / `state_parts_load`, validated mark parts before any GPU copy in `move_host_stream`, and upgraded state/mark checksumming to streaming 4-lane xxh64-style rotate-multiply mixing + FNV-1a tail + Murmur3 `fmix64` (`test_state_hash` verifies single-bit, same-lane pair-bit, tail-bit, and cut invariance).
- **Pinned `KvSeqPages.h_pages` (`src/mem/hip_kv_pool.c`, `include/osmos/mem/kv_pool.h`):**
  - Allocated `KvSeqPages.h_pages` as pinned host memory tracked cleanly by `OsmosLedger` (`0` leaked bytes), removing synchronous pageable H2D stalls on every `kv_pool_reserve_gpu` page-table update.
- **Non-destructive `slots_read_stream` & async `Slots` spill writer (`src/serve/{slots.c,slots_async.c}`, `include/osmos/serve/slots.h`, `tools/serve/conv.c`):**
  - Added non-destructive `slots_read_stream` so multiple concurrent conversations can share one cached prefix slot without evicting it on first hit (`test_serve_conv` #14), and preserved assistant tokens in `Slots` for `!osmos_reads_apart` families.
  - Moved `Slots` NVMe spill writes onto a dedicated serialized background worker (`slots_async.c`, TSan-verified race-free) with safe flush/cancel on eviction, lookup, and teardown so setting aside a conversation no longer stalls the GPU scheduler loop.
  - Removed redundant `q4x` MTP draft-buffer allocations in `src/q4x/hip_q4x_draft_mtp.c`.

### Track 3: 0-ULP Resident-Pack Multi-Stream Kernels & Dispatch (`kernels/`, `src/{dflash,lfm3,mc5,ink2,mg,q4x,m5}/`)

- **`w4a4_route_softmax_quant` (`kernels/w4a4_group.hip`, `include/osmos/gpu/w4a4.h`, `src/q4x/hip_q4x_moe.c`):**
  - Added single-kernel fused softmax router + top-k + 4-bucket sort + `W4a4Act` activation quantization (`w4a4_route_softmax_one_kernel` & `w4a4_route_softmax_kernel`, **`0` VGPR/SGPR spills**, 16 waves/SIMD on `gfx1151`), wired into `q4x --int4` (`+3.5%` `S=1` drafted decode, 0-ULP verified by `test_w4a4_gpu`).
- **`m5_copy_rows` (`kernels/m5_ops.hip`, `include/osmos/gpu/m5_ops.h`, `src/m5/hip_m5_mtp_seed.c`):**
  - Added vectorized 0-ULP row-copy kernel (`copy_rows4_kernel` / `copy_rows_kernel`, **`0` VGPR/SGPR spills**, 16 waves/SIMD) replacing per-slot D2D `hipMemcpyAsync` loops when saving tail trunk hiddens into each lane's `mtp_pend_h` ring during `m5_mtp_seed_all`.
- **Batched multi-lane seeding & zero-copy staging across resident packs (`src/dflash/`, `src/lfm3/`, `src/mc5/`, `src/ink2/`, `src/mg/`, `src/q4x/`):**
  - Streamlined multi-lane seed/draft paths and coherent mapped staging across resident packs without altering a single ULP.

### Track 4: Pack Catalog Cleanup (`tools/install/`, `tools/ci/fetch_shards.sh`, `README.md`, `tools/docs/make_charts.py`)

- **Deprecated 11 packs + 1 alias (`29 → 18` active packs in `tools/install/packs.json`):**
  - Moved `hy4-flash`, `osmos-evo-hy4`, `osmos-evo-1017` (and alias `osmos-evo-a`), `osmos-evo-1017-fast`, `ud-iq1_s`, `ud-iq1_m`, `ud-iq2_xxs`, `gsq-rco-coder`, `gsq-rco-coder-uncensored`, `qwen38-ud-iq3_xxs`, and `qwen38-ud-q4_k_xl` into a `"deprecated"` map with explicit migration messages in `osmos_install.py` (`tools/install/test_install.py` updated, `113/113` pass).
  - Pinned CI shard URLs/SHA-256s in `tools/ci/fetch_shards.sh` so GPU CI coverage of `hy4`, `ds4-1017`, and `qwen38` stays intact. **Zero engine, kernel, dialect, or test code removed.**

### Benchmarks & Verification (AMD Strix Halo 128 GB, `gfx1151`, `performance` mode, 100% 0-ULP bit-exact vs `v0.34.2`)

- **4 concurrent agents × 8 turns (`agent_bench.py`, `ctx=65536`, `slots=off`, 32/32 turns bit-exact vs `v0.34.2`):**
  - **`minicpm5`:** wall `180.7 →` **`97.4 s`** (**`−46.1%`**, `1.86×`), TTFT mean `8.65 →` **`2.05 s`** (`−76.3%`), p50 `6.02 →` **`0.70 s`** (**`−88.4%`**), p95 `27.82 →` **`6.99 s`** (`−74.9%`), p99/max `34.70 →` **`9.63 s`** (`−72.2%`), turn done p95 `39.65 →` **`15.82 s`** (`−60.1%`), in-place **`12/28 → 28/28`**.
  - **`inkling-2-mini`:** wall `359.9 →` **`194.0 s`** (**`−46.1%`**, `1.86×`), TTFT mean `16.54 →` **`3.59 s`** (`−78.3%`), p50 `15.42 →` **`1.16 s`** (**`−92.5%`**), p95 `42.44 →` **`14.53 s`** (`−65.8%`), p99/max `49.49 →` **`23.03 s`** (`−53.5%`), turn done p95 `80.23 →` **`37.26 s`** (`−53.6%`), in-place **`13/28 → 28/28`**.
  - **`muse-glimmer-1.5`:** wall `700.2 →` **`286.1 s`** (**`−59.1%`**, `2.45×`), TTFT mean `38.67 →` **`8.92 s`** (`−76.9%`), p50 `41.36 →` **`2.48 s`** (**`−94.0%`**), p95 `108.45 →` **`35.95 s`** (`−66.8%`), p99/max `144.39 →` **`60.31 s`** (`−58.2%`), turn done p95 `184.47 →` **`62.99 s`** (`−65.9%`), in-place **`15/28 → 28/28`**.
  - **`nemochonk-nano --int4`:** wall `230.1 →` **`132.5 s`** (**`−42.4%`**, `1.74×`), TTFT mean `11.01 →` **`2.80 s`** (`−74.6%`), p50 `6.61 →` **`0.78 s`** (**`−88.2%`**), p95 `37.11 →` **`12.00 s`** (`−67.7%`), p99/max `44.25 →` **`17.76 s`** (`−59.9%`), turn done p95 `54.15 →` **`24.41 s`** (`−54.9%`), in-place **`16/28 → 28/28`**.
- **Constrained-RAM SSD slot thrashing (`agent_bench.py --fast`, `6 agents × 6 turns`, `2 lanes`, `--slot-ram-gb 0.5`, 36/36 bit-exact):**
  - **`minicpm5`:** wall `20.5 →` **`19.0 s`** (`−7.3%`), TTFT p50 `2.45 →` **`2.17 s`** (`−11.5%`), p95 `2.98 →` **`2.72 s`** (`−8.9%`), turn done p95 `4.41 →` **`4.04 s`** (`−8.3%`).
  - **`muse-glimmer-1.5`:** wall `64.7 →` **`50.5 s`** (**`−21.9%`**), TTFT mean `8.01 →` **`6.13 s`** (`−23.5%`), p50 `7.59 →` **`6.21 s`** (`−18.2%`), p95 `11.55 →` **`10.08 s`** (`−12.7%`), max `12.52 →` **`10.46 s`** (`−16.5%`), turn done p95 `14.97 →` **`13.19 s`** (`−11.9%`), in-place `19/30 → 20/30`.
- **Multi-conversation SSD-slot throughput (`throughput_bench.py`, `S=1/2/4/8`, drafted, 32/32 bit-exact):**
  - **`minicpm5` `S=8`:** wall `94.7 →` **`84.1 s`** (`−11.2%`), overall `126.0 →` **`141.8 tok/s`** (`+12.6%`), decode alone `181.9 →` **`207.9 tok/s`** (**`+14.3%`**), prompts read `1,669 →` **`3,139 tok/s`** (**`+88.1%`**), TTFT p50 in-place `7.56 →` **`0.97 s`** (`7.8×`) / SSD `14.89 →` **`5.50 s`** (`2.7×`).
  - **`muse-glimmer-1.5` `S=8`:** wall `277.4 →` **`242.8 s`** (`−12.5%`), overall `44.3 →` **`50.6 tok/s`** (`+14.3%`), decode alone `119.2 →` **`156.2 tok/s`** (**`+31.1%`**), prompts read `426 →` **`539 tok/s`** (`+26.6%`), TTFT p50 in-place `20.52 →` **`6.04 s`** (`3.4×`) / SSD `45.45 →` **`27.50 s`** (`1.65×`).
- **Pure multi-stream decode (`decode_bench.py`, `S=1/2/4/8`, `plain + drafted`, 6 families):** 100% 0-ULP bit-exact vs `v0.34.2` across `lfm3`, `mc5`, `ink2`, `mg`, `q4x --int4`, and `m5 --int4` with zero regressions (`q4x` `S=1` drafted `+3.5%`, `m5` `S=1` plain `+1.7%`, `ink2` `S=8` max TTFT `11.82 → 10.57 s`, `mg` `S=8` max TTFT `27.70 → 26.55 s`).
- **QA, Resource Audit, Sanitizers & Ledger:**
  - `-Rpass-analysis=kernel-resource-usage` (`gfx1151`): **`0` VGPR spills, `0` SGPR spills** across `kernels/w4a4_group.hip` (`w4a4_route_softmax_*`: 30–39 VGPRs, 16 waves/SIMD) and `kernels/m5_ops.hip` (`copy_rows*`: 4–6 VGPRs, 16 waves/SIMD).
  - Host, API, installer & sanitizer suites: `make tests`, `make asan` (ASan+LSan+UBSan), `make tsan` (0 races across `slots_async.c` & `stdin_reader.c`), `tests/api/test_api.py` (`253/253`), `tools/install/test_install.py` (`113/113`), `tools/serve/test_drive.py` (`6/6`), `bash -n tools/ci/fetch_shards.sh`.
  - GPU & ledger suites: 19/19 runnable GPU test suites + `test_w4a4_gpu` + `test_engine_ledger_gpu` (**`0` leaked GPU bytes**, byte-exact `held == counted` including pinned `KvSeqPages.h_pages`).

## [0.34.2]: NemoChonk-Nano-95B Multi-Stream Throughput, Long-Context Scaling & 1M-Context Agent Quality

Focused performance and quality release for **Mistral 5 NemoChonk-Nano-95B (`m5`)**, lifting multi-stream drafted throughput **`+7.7%` to `+11.5%`** at `S=8` (reaching **`154.0 tok/s`** at `S=8` and **`198.8 tok/s`** at `S=16` on `--int4`, **`140.0 / 169.6 tok/s`** on `--q8-dense`, and **`123.3 / 148.5 tok/s`** lossless), cutting 4K→128K decode drop nearly in half (`−6.7% → −3.9%` on `--q8-dense`, `−5.1% → −2.7%` lossless), lifting `--int4` prefill **`+5.7%` to `+13.1%`** through **1M context** (**`2,067 → 1,794 → 800 tok/s`**), and closing 8 audited 1M-context, MTP rollback/seeding, and Tekken v15 agent-streaming correctness bugs — validated end-to-end with **10/10 planted + 1/1 unplanted multi-needle recall at 256K, 512K, and 1,015K tokens** (`--int4` and `lossless`). Strictly **0-ULP bit-exact** (`plain == drafted`, `S=1..16`, `4K → 1M`), **`0` VGPR/SGPR spills**, **`0` leaked GPU bytes**, and **zero magic numbers**.

### Track 1: Multi-Stream, Prefill & Long-Context Performance (`kernels/`, `src/m5/`, `src/run/`, `tools/serve/`, `include/osmos/`)

- **Fused 2-part W4A4 `crelu2` & 4-bucket MoE dispatch (`kernels/w4a4_crelu2.hip`, `kernels/w4a4_common.h`, `kernels/w4a4_group.hip`, `include/osmos/gpu/w4a4.h`):**
  - Added `w4a4_mat_crelu2` (shared expert `sh_up` + clamped squared-ReLU + `W4a4Act` quant) and `w4a4_group_up_crelu2` (routed MoE `up` + clamped squared-ReLU + routing scale + `W4a4Act` quant), eliminating all intermediate F32 activation DRAM round-trips across all 28 MoE layers + MTP while remaining 0-ULP bit-exact with unfused `w4a4_mat`/`w4a4_group` + `m5_clamped_relu2` + `w4a4_quant_x`.
  - Added fused `w4a4_route_scored_quant` (1-kernel router + top-k + 4-bucket sort + `W4a4Act` activation quantization) and 4-bucket work-queue ordering (by bucket, largest first: `33+`, `17..32`, `2..16`, `1`; bounds `kCntSmall` / `kCntMid`) in `w4a4_route`, dispatching `w4a4_group`, `w4a4_group_gate_up_swiglu`, and `w4a4_group_up_crelu2` into `[1..16]`, `[17..32]`, and `[33..]` buckets so hot experts never stall small-batch waves. The fused route takes up to `W4A4_ROUTE_SCORED_MAX_EXPERTS` (512, its widest `token_wave`) and refuses more (m5 then routes unfused); `test_w4a4_gpu` checks every width (`E = 64 / 200 / 400 / 512`), the spill path, and all 4 buckets against `ops_router_scored`'s picks.
- **Vectorized `MXFP8` & extended `mv::wide_kernel` (`kernels/quant.h`, `kernels/mv.h`, `kernels/mv.hip`):**
  - Vectorized `decode<kMXFP8>` with `ld64_u` (2× `uint32_t` loads) and extended `wide_body` DRAM-weight load overlap + RDNA3 VOPD `j-outer q-inner` FMA unrolling to `kBF16` and `kMXFP8`.
  - Expanded `pick_wide_opt` (`M = 12/16/20/24`) with register-clean `R=3` tiles (`{3,16}`, `{3,20}`, `{3,24}`) for `kBF16`/`kMXFP8` and `{4,16}`/`{5,20}`/`{3,24}` for `kQ8_0` (`BF16 lm_head` `M=24: 13.91 → 9.26 ms`, `M=40: 26.32 → 17.24 ms`; `MXFP8 28×sh_up` `M=24: 5.95 → 3.88 ms`, `M=40: 9.13 → 6.28 ms`).
- **Mistral 5 GDP, DSA indexer & long-context chunking (`kernels/m5_gdp.hip`, `kernels/m5_dsa.hip`, `kernels/select.h`):**
  - Register-cached `g = o * silu(z)` in `gdp_o_gate_norm_kernel` for `V <= 64` (eliminates duplicate `silu(z)` + global load on the variance pass).
  - Added sequence-aligned `dsa_ix_score_dec_seq_kernel<H>` (`8` keys/step aligned across `KV_PAGE_TOKENS`, eliminating per-token `pos_of` modulo divergence at long context), optimal dynamic Top-K chunking `n_chunks = clamp(isqrt(max_ctx / topk), 1, 32)` in `dsa_ix_sel_chunk_kernel` / `dsa_ix_sel_merge_kernel` (with monotonic `dsa_ix_meta_bytes` bound `isqrt(max_ctx / max_k) + 1`), and dynamic `n_chunks` in `m5_dsa_attn` decode for `max_pos + 1 < topk`.
- **Mistral 5 host dispatch, coalesced multi-lane sampling & calibrated `DraftDepth` (`src/m5/{hip_m5_step.c,hip_m5_layer.c,hip_m5_moe.c,hip_m5_mtp.c,hip_m5_seq.c}`, `include/osmos/m5/forward.h`, `include/osmos/run/engine.h`, `src/run/hip_engine.c`, `tools/serve/round.c`):**
  - Fixed `M5GdpBatch.max_len`, reused fused `j_gdp_db` via `mv_joint` on `!read`, wired `w4a4_route_scored_quant` / `w4a4_group_up_crelu2` / `w4a4_mat_crelu2`, tracked `stream_idle` to skip redundant `gpu_stream_drain`, deleted dead `ops_copy(mtp_tmp, mtp_x)`, batched `kv_pool_reserve_gpu`, added ping-pong `in_h`/`out_h` pointer swap and `kept_gather_device`.
  - Added `osmos_sample_rows(e, row0, rows, s, seeds, pos, ids, err)` and coalesced contiguous same-parameter sampled lanes in `tools/serve/round.c` (preserving per-lane/per-row NaN fallback so rejected draft rows never poison healthy lanes).
  - Calibrated all three `M5_MTP_ROW_*` / `M5_MTP_STEP*` curves directly from live `S=1..12` `read=false` hardware sweeps (`BF16`, `Q8`, and new `M5_MTP_ROW_INT4` / `M5_MTP_STEP_INT4`).

### Track 2: 1M-Context, MTP Rollback & Tekken v15 Agent Quality Fixes (`src/m5/`, `src/text/`, `tools/api/`, `kernels/m5_dsa.hip`)

- **Q1 (`src/m5/{hip_m5_seq.c,hip_m5_mtp_seed.c,m5_impl.h}`):** upgraded `mtp_pend_h` to a 9-slot `M5_RING_SLOTS` ring with per-slot `mtp_pend_slot[9]` position tags so rollback restores `mtp_pend_pos` and `mtp_ready` 0-ULP bit-exact without losing the pending hidden state.
- **Q2 (`src/m5/hip_m5_mtp_seed.c`):** `h_{ps-1}` comes from the `mtp_pend_h` ring only when its slot holds `ps - 1`; an unseeded history gap (`spec=0 -> spec=1` mid-conversation) still zeroes the gap's MTP KV/IX and `h_{ps-1}` and keeps drafting (the drafts are proposals, verify keeps the output exact; a fail-closed skip would have turned the sequence's drafting off until reset).
- **Q3 (`tools/api/answer.c`):** `answer_flush` trims at `s->d->calls_open` for loose dialects (`mistral5`) so truncated `[TOOL_CALLS]` tails at `max_tokens` never leak raw markup into `delta.content`.
- **Q4 (`src/text/chat_m5.c`):** `order_tools` enforces `nt == np` on positional `[TOOL_RESULTS]` turns (refusing mismatched tool-result counts cleanly).
- **Q5 (`src/text/chat_m5_parse.c`, `tools/api/{answer.c,dialect.h}`):** moved `M5CHAT_THINK`, `M5CHAT_ARGS`, `M5CHAT_CALL_ID`, and `M5CHAT_CALLS` into `m5chat_refused[]` (20 entries, `DIALECT_REFUSED_MAX=20`) and transitioned `mistral5` directly from `PHASE_REASONING` to `PHASE_CONTENT` in `answer_advance` so a second `[THINK]` or raw special token is caught before SSE emission.
- **Q6 (`src/text/chat_m5_parse.c`):** `parse_calls` enforces `name_ok` matching `emit_calls`.
- **Q7 (`src/m5/hip_m5_state.c`):** tightened state/mark load invariants (`h.mtp_pos <= (h.pos > 0 ? h.pos - 1 : 0)`, `mark_load` checks `h.mtp_pos <= s->mtp_pos`) and derives `mtp_ready` strictly from loaded invariants.
- **Q8 (`src/text/chat_m5.c`, `tools/api/dialect.c`, `kernels/m5_dsa.hip`):** allows mid-conversation `system`/`developer` messages after `assistant`/`tool` turns (agent compaction/harness reminders), enables `preserves = true` on `mistral5`, refuses `sel && !npick` in `m5_dsa_attn`, detects FP16 `Q * scale` overflow into `q_ovf`, and skips the unused `dense2` branch when `sel && min_pos >= topk`.

### Benchmarks, 1M Multi-Needle Recall & Verification (AMD Strix Halo 128 GB, `gfx1151`, `performance` mode, 100% 0-ULP bit-exact)

- **Multi-stream decode (`decode_bench.py`, `2K/128`, `ctx=32K` for `S=1..8`, `ctx=64K` for `S=16`, 0 hash diffs across all 16 streams & `plain == drafted`):**
  - **`nemochonk-nano --int4`:** plain `35.5 / 57.5 / 91.0 /` **`132.5 / 172.1 tok/s`** (`S=1/2/4/8/16`); drafted **`54.9 / 85.9 / 115.5 / 154.0 / 198.8 tok/s`** (`145.4` clean `S=8`, `185.6` clean `S=16`, `70.6%–72.1%` acc — **`+9.0%`** `S=8` steady / **`+7.5%`** clean over `v0.34.1`'s `141.3 / 135.3`).
  - **`nemochonk-nano --q8-dense`:** plain `34.4 / 57.7 / 90.7 /` **`121.2 / 158.9 tok/s`**; drafted **`49.3 / 81.5 / 106.9 / 140.0 / 169.6 tok/s`** (`133.7` clean `S=8`, `160.5` clean `S=16`, `72.9%–78.5%` acc — **`+7.7%`** `S=8` steady / **`+9.1%`** clean over `v0.34.1`'s `130.0 / 122.5`).
  - **`nemochonk-nano` (lossless):** plain `24.5 / 43.3 / 72.8 /` **`104.6 / 133.5 tok/s`**; drafted **`39.3 / 65.8 / 91.6 / 123.3 / 148.5 tok/s`** (`112.7` clean `S=8`, `138.3` clean `S=16`, `76.1%–78.4%` acc — **`+11.5%`** `S=8` steady / **`+10.1%`** clean over `v0.34.1`'s `110.6 / 102.4`).
- **Real coding session replay (`session_bench.py --fast --plain`, `8/8` `drafted == plain` bit-exact, `5` tool calls, `0` loops):**
  - **`--int4`:** sampled **`63.8 tok/s`** (`36.8` plain, **`20.1 s`** wall vs `v0.34.1` `61.6` / `21.0 s`), greedy **`61.4 tok/s`** (`36.8` plain, **`19.5 s`** wall vs `v0.34.1` `60.2` / `20.4 s`).
  - **`--q8-dense`:** greedy **`63.2 tok/s`** (`35.5` plain, **`20.7 s`** wall), sampled **`58.1 tok/s`** (`35.4` plain, **`22.5 s`** wall).
  - **`lossless`:** greedy **`48.9 tok/s`** (`25.3` plain, **`25.3 s`** wall), sampled **`48.0 tok/s`** (`25.0` plain, **`28.5 s`** wall).
- **Context-depth sweep (`4K → 128K`, cold prefill + plain & drafted decode, 0-ULP `drafted == plain` at every depth; all 3 modes produced identical greedy tokens across all 5 depths):**
  - **`--int4`:** prefill **`2,067 / 2,083 / 2,026 / 1,955 / 1,794 tok/s`** (**`+5.7%` to `+9.0%`** vs `v0.34.1`); plain decode **`36.4 → 34.7 tok/s`** (`−4.9%`); drafted decode **`58.3 / 62.0 / 64.0 / 59.8 / 55.6 tok/s`** (`53.3%–64.6%` acc).
  - **`--q8-dense`:** prefill **`2,007 / 2,008 / 1,968 / 1,890 / 1,722 tok/s`**; plain decode **`34.6 → 33.3 tok/s`** (**`−3.9%`**, down from `−6.7%` in `v0.34.1`; `128K` plain up `32.4 → 33.3 tok/s`); drafted decode **`64.6 / 63.4 / 70.7 / 62.4 / 54.4 tok/s`** (`59.1%–74.2%` acc).
  - **`lossless`:** prefill **`1,921 / 1,921 / 1,894 / 1,825 / 1,664 tok/s`**; plain decode **`24.6 → 24.0 tok/s`** (**`−2.7%`**, down from `−5.1%` in `v0.34.1`); drafted decode **`50.7 / 49.6 / 54.5 / 51.9 / 42.6 tok/s`** (`48.8%–69.5%` acc).
- **Live 256K / 512K / 1M multi-needle recall (`needle.py`, 10 planted + 1 unplanted, cold prefill through `osmos-api` at shipped defaults `T=1.0, top_p=1.0, min_p=0.005, seed=7`):**
  - **`nemochonk-nano --int4`:** `254K` **`10/10 · 1/1`** (`1,555` pp / **`47.6 tok/s`** dec), `507K` **`10/10 · 1/1`** (`1,184` pp / **`41.1 tok/s`** dec), **`1,015K` `10/10 · 1/1`** (**`800 tok/s`** prefill / **`30.9 tok/s`** drafted decode, flat `54,318 MiB` MemAvailable).
  - **`nemochonk-nano` (lossless):** `254K` **`10/10 · 1/1`** (`1,451` pp / **`47.0 tok/s`** dec), `507K` **`10/10 · 1/1`** (`1,083` pp / **`34.1 tok/s`** dec), **`1,015K` `10/10 · 1/1`** (**`710 tok/s`** prefill / **`31.4 tok/s`** drafted decode, flat `53,876 MiB` MemAvailable).
  - **`nemochonk-nano --q8-dense`:** `254K` **`10/10 · 1/1`** (`1,500` pp / **`54.5 tok/s`** dec), `507K` **`10/10 · 1/1`** (`1,108` pp / **`41.5 tok/s`** dec), **`1,015K` `9/10 · 1/1`** *(no-think stochastic sample at seed 7)* (**`721 tok/s`** prefill / **`33.9 tok/s`** drafted decode, flat `56,432 MiB` MemAvailable).
- **QA, Resource Audit, Sanitizers & Ledger:**
  - `-Rpass-analysis=kernel-resource-usage` across `w4a4_crelu2.hip`, `w4a4_group.hip`, `m5_gdp.hip`, `m5_dsa.hip`, `mv.hip`, and `quant.hip`: **`0` VGPR spills, `0` SGPR spills** (the fused scored route stops at `R=16`, 512 experts, and refuses more).
  - All host & sanitizer suites pass: `make tests`, `make asan`, `make tsan`, `tools/install/test_install.py` (`114/114`), `tools/serve/test_drive.py` (`6/6`), `make api-test` (`253/253`).
  - All GPU & ledger suites pass 0-ULP: `test_w4a4_gpu`, `test_mv_gpu`, `test_m5_ops_gpu`, `test_m5_dsa_gpu`, `test_m5_parity_gpu`, `test_w4a4_models_gpu` (default 4 packs + `m5-nano` `KLD=0.11725, top1=88.3%`), and `test_engine_ledger_gpu` (`0` leaked GPU bytes).

## [0.34.1]: Muse-Glimmer-1.5 Long-Context Attention, `FQ4` DFlash-2 Acceleration & Clean Benchmark Refresh

Focused performance and memory release for **Meta Muse-Glimmer-1.5-30B (`mg`)**, fixing the long-context global attention bottleneck (`1.91×–2.79×` faster at `340K`, **`−1.87 GiB`** 1M-context scratch VRAM) and accelerating its `B=16` DFlash-2 drafter via native in-place `FQ4` (`W4A8`) repacking + fused SwiGLU + async batched seeding (**`+22.0%`** `S=8` drafted decode, **`106.0 tok/s`** greedy coding session, **`+33%–50%`** real-world `P=8` eval throughput), alongside a clean post-state-boundary benchmark refresh across all `--int4` packs (removing every remaining `†` footnote in `README.md`). Strict 0-ULP invariance preserved everywhere (`plain == drafted`, `S=1..8`, `4K → 340K`, rollback, marks, state save/load), **`0` VGPR/SGPR spills**, and **`0` leaked GPU bytes**.

### Track A: Long-Context Global `Q4_1` Attention (`kernels/port.h`, `kernels/attn_core_mg16.h`)

- **Hardware-native packed FP16 `Q4_1` nibble dequant (`kernels/port.h`):** added `osmos_q4_1_dequant4_u32()` using `v_perm_b32` + `v_pk_add_f16(-1024.0h)` + `v_pk_fma_f16` on HIP (with matching CUDA fallback), dequantizing 4 packed nibbles into two `f16x2` pairs in 3 vector instructions without per-nibble shifts or float-to-half conversions.
- **MALL-sized fixed power-of-2 chunk schedule (`kernels/attn_core_mg16.h`):** replaced flat `128 / 512` chunks with position-only fixed absolute tiers (`128` for SWA and Global `[0, 4K)`, `1024` for `[4K, 32K)`, `4096` for `[32K, 128K)`, `8192` for `[128K, inf)`, every boundary aligned to `KV_PAGE_TOKENS = 512`). At `340K`, `nc` drops `705 → 111` so `M=16` partial outputs (`29.1 MB`) fit inside Strix Halo's `32 MB` MALL (cutting `fa_mg16_merge_kernel` from `~14.5 ms → ~1.8 ms`) and `340K` scratch drops `741.4 → 115.8 MiB` (`6.4×`); at `1M`, `nc` drops `2,080 → 196` and total held VRAM drops **`20.28 → 18.41 GiB`** (**`−1.87 GiB`** saved; `session_bench` `25.0 → 23.1 GiB` drafted, `21.8 → 19.9 GiB` plain).
- **Double-buffered coalesced `fa_mg16_kernel` & 2-wave K/V-split `fa_mg16_one_kernel`:**
  - Upgraded `fa_mg16_kernel<NW, N, FMT, SWA>` with double-buffered `ks[2]`/`vt[2]` (`20.5 KB` LDS, 1 `__syncthreads()` per 16 keys instead of 2), coalesced 4-lanes/key `Q4_1` K/V loads (zero duplicate nibble reads, bank-conflict-free LDS layout), page-hoisted `cur_off`, and unmasked `all_whole` fast loop (`pv_accum16`).
  - Added 2-wave K/V-split `M=1` kernel `fa_mg16_one_kernel<N, FMT, SWA>` (`__launch_bounds__(64)`, exact `g=0..7` WMMA accumulation order -> 0-ULP identical to `fa_mg16_kernel`) and removed dead `Fmt::Q8_0` instantiations (`is_mg16` dispatches only `F16` and `Q4_1`).
- **Isolated `attn_core_mg16` gains (`13` global layers, `Q4_1`, `gfx1151`):** `128K M=1` `7.55 → 4.70 ms` (**1.61×**), `128K M=16` `30.18 → 20.18 ms` (**1.50×**), `340K M=1` `20.15 → 9.87 ms` (**2.04×**, `146.8 GB/s`), `340K M=8` `43.98 → 22.68 ms` (**1.94×**, faster than both `F16` & `Q8_0`), `340K M=16` **`82.98 → 43.51 ms`** (**1.91×**, matching `F16` `43.04 ms` and beating `Q8_0` `56.90 ms`), `340K 8×1` **`182.33 → 65.33 ms`** (**2.79×**, `177.4 GB/s`), `340K 8×16` `673.08 → 437.23 ms` (**1.54×**).
- **Zero-spill resource audit (`-Rpass-analysis=kernel-resource-usage`):** **`0` VGPR spills, `0` SGPR spills** across every `fa_mg16_*` kernel (`fa_mg16_kernel` `216` VGPRs / `7` waves/SIMD, `fa_mg16_one_kernel` `219` VGPRs / `6` waves/SIMD, `fa_mg16_merge_kernel` `37` VGPRs / `16` waves/SIMD).

### Track B: Glimmer `FQ4` (`W4A8`) DFlash-2 Drafter Acceleration (`include/osmos/dflash/dflash_core.h`, `src/dflash/hip_dflash_core.c`, `src/mg/{mg_impl.h,hip_mg_bufs.c,hip_mg_make.c,hip_mg_draft_make.c,hip_mg_draft.c}`)

- **In-place `FQ4` (`W4A8`) drafter repacking (`src/mg/hip_mg_draft_make.c`):** repacks all 36 uniform `gs=256` `Q4_K` drafter tensors (`fc` + 5 layers × `q/k/v/out/gate/up/down`) in-place to tiled `FQ4` in `f->bufs` and frees the raw `df_dev` copies (zero quality/acceptance loss, saving ~120 MB VRAM). All or none: one non-uniform tensor keeps the whole drafter `Q4_K` (a partial repack mixed `FQ4` and `x16` inputs in one layer), checked by `test_mg_dflash_gpu` on reflinked copies with one non-uniform block.
- **Fused SwiGLU, multi-output `Q+K+V`/`K+V`, zero-extra-VRAM scratch & async batched seeding (`src/dflash/hip_dflash_core.c`, `src/mg/hip_mg_draft.c`):**
  - Extended `DfHost` with `f32_layer_in` (keeps F32 `d->xc`/`d->att` for `FQ4` while preserving `x16` for `BF16` `conv_proj`/`sel_proj`) and optional fused `ffn` callback (`fq4_gate_up_swiglu` + `fq4_mat(down)`). All other DFlash-2 hosts (`lfm3`, `q4x`, `ink2`) set `false, NULL` (byte-identical).
  - Wired `FQ4` native 3-way `Q+K+V` (`mat_n`), 2-way `K+V` (`mat2`) with cached `d->th` activation quantization across all 5 layers in `df_seed_lanes`, and carved temporary `Fq4Act` scratch from persistent `f->x16` (disjoint from `DfBuf` in `f->scratch`, zero extra VRAM, with chunked fallback on large `n`, also closing a latent `h_head_ready` NULL-deref edge case when `output.weight` is repacked to `FQ4` and `n > act_d.cap_rows`).
  - Enabled `seed_mm_min = 0` and `seed_mm_retry = false` when all drafter layers are `FQ4`, eliminating the mixed-accept-length serial split and synchronous `gpu_stream_wait` stall on every `mg_dflash_seed_all()` (`dflash draft` `S=8` `45.39 → 30.14 ms` = **1.51×**, `dflash seed` `16.78 → 9.30 ms` = **1.80×**, overlapped asynchronously).

### Benchmarks, Clean Pack Refresh & Verification (AMD Strix Halo 128 GB, `gfx1151`, `performance` mode, 100% 0-ULP bit-exact)

- **`muse-glimmer-1.5` (default `W4A8` + `FQ4` DFlash-2 + `attn_core_mg16`, 0 hash diffs vs `v0.33.0` on `decode_bench`):**
  - `decode_bench` (`2K/128`, `ctx=32K`): plain `13.7 / 26.3 / 51.6 /` **`99.4 tok/s`** (`97.6` clean); drafted `52.2 / 80.0 / 122.8 /` **`167.1 tok/s`** (**`134.5` clean** — up from `49.6 / 76.3 / 112.3 / 137.0` / `113.5` clean, **`+5.2%` to `+22.0%`**, `+18.5%` clean).
  - `session_bench --fast --plain` (`1M ctx`, `8/8` exact): greedy **`106.0 tok/s`** (`36.4 s` wall vs `99.2` / `38.5 s`, **`7.7×`** plain `13.7`), sampled **`90.4 tok/s`** (`36.3 s` vs `88.0` / `36.8 s`), GPU memory **`23.1 GiB`** drafted / **`19.9 GiB`** plain (down from `25.0 / 21.8 GiB` = **`−1.9 GiB`**).
  - Long-context depth sweep (`4K → 340K`, cold prefill + drafted + warm plain + 0-ULP exact `drafted == plain` at every depth, flat `23.1 GiB`):
    - Prefill `4K / 16K / 32K / 64K / 128K / 256K / 340K`: **`612.8 / 574.7 / 542.6 / 493.6 / 412.5 / 329.4 / 291.0 tok/s`** (`128K` **`+12.7%`** `−40.3 s`, `256K` **`+21.6%`** `−172.2 s`, `340K` faster than `v0.33.0`'s `256K` `270.8 tok/s`!).
    - Plain decode `4K → 340K`: **`13.71 / 13.57 / 13.52 / 13.05 / 12.97 / 12.30 / 12.18 tok/s`** (`4K → 128K` drop halved **`−9.3% → −5.4%`**, `4K → 340K` only **`−11.2%`**).
    - Drafted decode `4K → 340K` (`p131072` corpus): **`30.02 / 26.63 / 25.77 / 30.59 / 25.91 / 22.06 / 24.43 tok/s`** (`10.8%–17.8%` acceptance, `17.8%` @ `340K` — zero acceptance collapse).
- **`muse-glimmer-1.5 --int4` (hybrid `W4A4 + FQ4` + `FQ4` DFlash-2):**
  - `decode_bench`: plain `12.7 / 24.7 / 48.7 / 94.1`, drafted `26.0 / 60.0 / 97.9 /` **`159.8 tok/s`** (**`133.8` clean**, **`+22.3%`** over `v0.34.0`'s `130.7` / `113.3` clean).
  - `session_bench --fast --plain` (`8/8` exact): greedy **`92.8 tok/s`** (**`35.4 s` wall**, `−1.0 s` faster E2E than W4A8), sampled `76.6 tok/s` (`36.4 s`), **`23.9 GiB`** @ 1M (`20.8 GiB` plain).
  - Quality (`P=8, ctx=16K, max_tokens=4096`, `0` errors): **HumanEval-164 `148/164 (90.2%)`** (`148/150` finished, **`183.4 tok/s`** agg), **GSM8K-100 `98/100 (98.0%)`** (`100/100` finished, **`185.7 tok/s`** agg — **`+29%–33%`** faster than `v0.34.0` and **`+37%–50%`** faster than `v0.33.0` real-world `P=8` throughput).
- **Clean post-state-boundary `--int4` pack refresh (all `†` footnotes removed from `README.md`, `8/8` session exact, `0` errors across `792` eval problems):**
  - **`qwen4-35b-a3b-fp8 --int4`:** `session_bench --fast` sampled **`102.4`** / `43.5 tok/s` (`12.9 s`), greedy **`115.8`** / `44.0 tok/s` (**`10.4 s` wall** vs lossless `13.9 s`); **HumanEval-164 `151/164 (92.1%)`** (`241.8 tok/s` agg), **GSM8K-100 `99/100 (99.0%)`** (`257.3 tok/s` agg — exact tie with lossless FP8).
  - **`nemochonk-nano --int4`:** `session_bench --fast` sampled **`61.6`** / `36.3 tok/s` (`21.0 s`), greedy **`60.2`** / `36.4 tok/s` (`20.4 s`); **HumanEval-164 `156/164 (95.1%)`** (`136.8 tok/s` agg), **GSM8K-100 `99/100 (99.0%)`** (`134.4 tok/s` agg — `+2.0 pp` over lossless & `--q8-dense`).
  - **`minicpm5 --int4`:** `session_bench --fast` sampled **`91.0`** / `82.6 tok/s` (`10.0 s`), greedy **`97.9`** / `83.6 tok/s` (**`9.4 s` wall** vs `Q8_0` `14.0 s`).
- **QA, Sanitizers & Ledger Audit:** `make tests`, `make asan`, `make tsan`, `tools/install/test_install.py` (`114/114`), `tools/serve/test_drive.py` (`6/6`), `make api-test` (`253` tests, `0` failures), `test_mg_parity_gpu`, `test_mg_safety_gpu` (`18.41 GiB @ 1M`), `test_mg_dflash_gpu` (`59.62 tok/s` `S=1`, `141.12 tok/s` `S=4`, 0-ULP exact), `test_w4a4_models_gpu` (`4/4` PASS), and `test_engine_ledger_gpu` (added `mg-30b` alongside `mg-30b-int4`, plus `osmos1.7b` & `inkling-2-mini-dflash2`: `0` bytes leaked, byte-exact `held == counted`).

## [0.34.0]: Whole-Engine Opt-In `W4A4` (`--int4`) — Universal `RHT32` + `W4H32` `iu4` WMMA Across All 8 Families

Opt-in whole-engine **4-bit weight × 4-bit activation (`W4A4`)** inference (`osmos-serve --int4`, `osmos.json` `"int4": true`, `osmos_install.py --int4`) targeting AMD Strix Halo (`gfx1151`, RDNA 3.5) native **`v_wmma_i32_16x16x16_iu4_w32`** (`104 TOPS` peak) with HIP + CUDA `port.h` parity across **all 8 `libosmos` model families** (`lfm3`, `mg`, `q4x`, `m5`, `mc5`, `ink2`, `hy4`, `ds4`). Eligible dense projections (big mixer inputs + dense/shared FFN) and resident routed MoE experts repack on GPU at load from **any** `QTYPE_DECODE` source format into canonical **`W4H32`** (`16 × 32` sub-tiles, `288 B` = `4.50 bpw`, deterministic column-sign + 32-point Walsh-Hadamard `RHT32`, `gs=32` symmetric signed INT4 `[-7, +7]`, zero clipping/MSE magic numbers), preserving **strict 0-ULP invariance** across `M = 1..max_tokens`, concurrent streams, rollback, marks, state save/load, and speculative drafters (DFlash-2, DSpark, inline MTP). High-sensitivity and state-boundary tensors (`token_embd`, `output` / `lm_head`, KV/cache writers `K`/`V`/`kv_a`/`comp_kv`, post-mixer output projections `attn_output`/`ssm_out`/`gdp_out`/`conv out_proj`, tiny residual/indexer/control gates `hc_*`/`ple_*`/`ix_*`/`ctrl_*`/`comp_gate`, MoE routers, 1D norms, conv weights, tiny `<16`-row heads, vision encoders, external drafters, and `--int4-dense` routed experts) stay in source precision (or lossless `FQ4` `W4A8` on uniform-`Q4_K` `mg`).

### Core `W4H32` Kernel Suite & Shared Expert Repacking (`include/osmos/gpu/w4a4.h`, `kernels/{w4a4_common.h,w4a4.hip,w4a4_group.hip,port.h}`, `src/mem/hip_experts_w4a4.c`, `include/osmos/mem/experts.h`)

- **Canonical `W4H32` contract & universal GPU repack (`kernels/w4a4_common.h`, `kernels/w4a4.hip`):**
  - Deterministic in-wave `RHT32` (`rht_sign(col_idx)` + 5-stage `osmos_shfl_xor_f` butterfly × exact `1/sqrt(32)`, `0` LDS, `0` barriers) + `gs=32` symmetric INT4 (`amax / 7.0f`), packing `16 × 32` sub-tiles (`256 B` native `iu4` nibbles + `32 B` `f16` scales in WMMA D-lane order).
  - Universal `w4a4_repack` supporting every `QTYPE_DECODE` source type with `rows % 16 == 0`, `cols % 32 == 0`, and `cols % qi->values == 0`.
  - Complete 0-ULP dense kernel suite: `w4a4_quant_x`, `w4a4_rms_quant`, `w4a4_post_add_pre`, `w4a4_swiglu_quant`, `w4a4_mat`, `w4a4_mat_multi` (up to 4 outputs sharing one activation read), and fused `w4a4_gate_up_swiglu` (zero F32 `ga`/`up` DRAM round-trips) across `M = 1` (`dot16_i4` with 8-group burst loads), `M = 2..16` (`CH=4` burst-pipelined zero-LDS `w4a4_wmma_small_kernel` + zero-LDS-in-K-loop `w4a4_gate_up_swiglu_small<2>`, lifting `Muse-Glimmer-1.5` `S=8` plain decode `+37%` and DFlash-2 verify `+17–20%`), and `M > 16` (double-buffered B-in-LDS + L2 CTA swizzle + ping-pong `wg <-> wu` prefetch).
- **Routed MoE `W4A4` grouped GEMM & fused `gate+up+SwiGLU` (`kernels/w4a4_group.hip`, `src/mem/hip_experts_w4a4.c`):**
  - Added `w4a4_route` (single-wave `n=1` fast path + general `n = 1..4096` chunked routing up to `E <= 1024, K <= 64`, supporting Inkling per-expert `scale_tab`, pick histograms, and fail-closed fault detection), `w4a4_group` (`decode1` with 8-group burst loads / `small` with CTA-uniform `cm==1` `dot16_i4` fast path + `CH=4` burst WMMA / `blds<2,4>` / `blds<4,4>`), and fused **`w4a4_group_gate_up_swiglu`** (`decode1` / `small` with CTA-uniform `cm==1` fast path + `CH=2` burst WMMA / unrolled shared-LDS `<2, 4>` with optional clamping `lim` and per-row routing `scale`, eliminating all intermediate F32 `ga`/`up`/`h` HBM traffic — lifting `MiniCPM5-15B` 2K prefill `+9.7%` and `Qwen4-35B-FP8` `+4.4%` over unfused W4A4, and `Qwen4-35B-FP8` `S=2` plain decode `+46%` over naive small-batch WMMA).
  - Added shared `experts_try_w4a4_tensors` (`src/mem/hip_experts_w4a4.c`) to budget-check, load, and repack all routed experts into a single ledger-owned W4H32 GPU slab when resident (`whole=1`), or refuse the build naming the bytes when they do not fit (review fix below: `--int4-dense` keeps the experts in source precision, never a budget-dependent mix).
- **HIP + CUDA portability & zero-spill resource audit (`kernels/port.h`, `cuda.mk`):**
  - Added `osmos_wmma_i4` (lane-for-lane bit-identical to `v_wmma_i32_16x16x16_iu4_w32` via `__dp4a`) and `osmos_shfl_up_i32` in `kernels/port.h`, plus `test_w4a4_gpu` in `CUDA_TESTS`.
  - Audited all **46 compiled W4A4 kernels** (`37` in `w4a4.hip` + `9` in `w4a4_group.hip`) on `gfx1151` (`-Rpass-analysis=kernel-resource-usage`): **`0` VGPR spills, `0` SGPR spills, `0` scratch bytes/lane, `max_vgpr=221`, `max_lds=20,800 B`** (`<= 48 KB`).

### Cross-Family Integration, CLI/API, Installer & Bug Fixes (`src/{lfm3,mg,q4x,m5,mc5,ink2,hy4,ds4}/`, `src/run/`, `tools/{serve,api,install}/`)

- **All 8 families wired (`OSMOS_TAKES_INT4`):** `lfm3`, `mg`, `q4x`, `m5`, `mc5`, `ink2`, `hy4`, and `ds4` all support `o->int4`, enforce refusal with `--no-int8` and `--npu`, hash `int4` + expert-residency mode into `identity` (blocking cross-identity state/slot loads), and account for W4H32 bytes in `fit_hint` and `OsmosLedger`.
  - Wired fused `w4a4_group_gate_up_swiglu` into all four 3-part SwiGLU MoE families (`q4x`, `mc5`, `hy4` non-probe, `ds4`); kept `mc5`, `hy4`, and `m5` `reads_apart = true` where attention uses distinct read/decode kernels (`attn_q4x` vs `attn_dec16`, MLA read vs decode, DSA prefill vs decode).
- **CLI, `osmos.json`, benchmark driver, and installer (`tools/serve/`, `tools/api/`, `tools/install/{osmos_install.py,layout.py,test_install.py}`):**
  - Added `--int4` to `osmos-serve`, `"int4": true` to `osmos.json` (`osmos-api` config parsing, CLI forwarding, conflict refusal with `"int8": false` / `"npu"`), `tools/serve/drive.py` (`pack_serve_args()` forwarding `"int4": true` -> `--int4`, verified in `test_drive.py`), and `--int4` to `tools/install/osmos_install.py` (automatically stripping pack-default `"int8": false` such as on `inkling-2-mini`, and refusing `--int4 --npu` before download/build).
- **Mistral 5 (`m5`) first-prefill NULL-deref fix (`src/m5/hip_m5_layer.c`):** fixed `gdp_db_mm()` reading `L->gdp_decay->type` before checking `g->is_gdp[l]` (called from `mix_side()` for every next layer including DSA layers where `L->gdp_decay == NULL` — masked when GCC `-O2` sank the load past the short-circuit, but segfaulting on first prefill under toolchains that evaluate it eagerly). Audited all `->type` dereferences across all 8 families' layer/step paths; no other unguarded deref found.

### Review Fixes

- **A MoE's `--int4` maths never depend on the budget (`src/mem/hip_experts_w4a4.c`, the six MoE families, `include/osmos/run/engine.h`):** the routed experts went `W4H32` when they fit the budget (`--budget`, or the machine's free memory at load) and otherwise silently stayed in source precision, so one pack and one flag gave different results on different machines or loads. Now `--int4` takes every routed expert to `W4H32` or refuses the build with the bytes (`"the routed experts as W4H32 need 7.12 GiB ..., the budget leaves 4.50 GiB; --int4-dense ..."`), including a type, shape or routing-limit (`E <= 1024`, `k <= 64`) `W4H32` cannot take. New **`--int4-dense`** (`osmos-serve`, `osmos.json`'s `"int4": "dense"`, `osmos_install.py --int4-dense`, `drive.py`): dense `W4A4` with the routed experts in source precision, streamed or resident - the same bits at any budget (DeepSeek-V4.1-Flash's route, a small GPU's). Hashed into `fit_hint`; refused without `int4` at the engine, with `--int4` / `--no-int8` at the CLI, with `npu` in `osmos.json`.
- **The experts' fit counts their staging:** the `<= 64 MiB` staging buffer held beside the slabs while they fill (and the address table in `room` mode) was outside the check, so a load with little to spare passed it and failed on the last slab's `hipMalloc`.
- **Default-path changes gated on `--int4`** (byte-identical without it): `mc5`'s side-stream shared `sh_down` fallback (`mv_strided` again unless that tensor is `W4H32`) and its `!ML` early `whole = true`; `hy4`'s two act buffers (allocated only under `--int4`, not `2 x 16 B` pads in every build's `fixed_bytes`); `q4x`'s `wide` over `hc_rank`; `ds4`'s `attn_x16`, `qa_x16` and the shared expert's `fits` (every step's x16 again without `--int4`).
- **Muse-Glimmer probe:** `(!f->probe || !f->ga)` in the FFN (this release) also changes the default `W4A8` path with a probe on: the old fallback read a NULL `f->ga`; the fused path now runs and the `ffn_x` / `ffn_down_x` probe taps are not written there.
- **Kernel guards (`kernels/w4a4_common.h`, `kernels/w4a4.hip`):** a weight group's `f16` scale clamped to `[2^-24, 65504]` (past f16 the group saturates at `+/-7` instead of an `inf` scale making its whole output row NaN; under it the group keeps its values instead of reading zero - bits unchanged for every in-range group); `w4a4_gate_up_swiglu` refuses overlapping input / output acts; `w4a4_post_add_pre` refuses `act` / `xn` / `x16` without `w_next` (was a silent no-op); 16-byte alignment checked on every `uint4`-read base.
- **Docs:** the activation quant is `rintf(x' * (1 / sx))`; CUDA's `port.h` matches the integer WMMA lane for lane, but `expf` and `1 / sqrtf` are each backend's own library's - not bit parity across backends.
- **Tests:**
  - `test_w4a4_gpu`: scale extremes (NaN / zero rows without the clamp), the new refusals, and fused gate+up at `512 x 352` (4 CTAs, a 3-group tail past `CH = 8`); each fix mutation-checked.
  - `test_w4a4_models_gpu`: `--int4` refused under a tight budget and `--int4-dense` 0-ULP between a tight and the machine's budget (MiniCPM5, prompt + decode; mutation-checked); KL over 4 windows x 32 positions of a longer prompt (was the last 32 of a short one) against a per-family bar, per window printed; `OSMOS_TEST_W4A4_DENSE`, `OSMOS_TEST_W4A4_BUDGET_MODEL`.
  - CLI / API / installer / `drive.py` tests for `--int4-dense` and its refusals.
- **Universal state-boundary precision invariant (zero magic numbers, all 8 families):** per-projection ablation across families revealed that 4-bit error concentrates in three architectural state boundaries — (1) KV/cache-writing projections (`k`, `v`, MLA `kv_a`/`kv`/`comp_kv`), (2) post-mixer output projections reading un-normalized post-attention/post-recurrence activations (`out`/`out_b`, `ssm_out`, `gdp_out`, `conv out_proj`), and (3) tiny routing/residual/Engram/indexer/loop-control projections (`hc_*`, `ple_*`, `ix_*`, `ctrl_*`, `comp_gate`). Keeping those state-boundary projections in source precision (while running big mixer inputs `q`/`q_a`/`q_b`/`gate`/`qkv`/`in_proj`, dense/shared FFN, and routed MoE experts in `W4H32`, and letting skipped uniform-`Q4_K` `k`/`v`/`out` on `mg` fall through to lossless `FQ4` `W4A8`, with fused 2-way `K+V` dispatch on `m5`/`lfm3`/`mg` and preserved 3-way `q+gate+rel` on `ink2`) tightened 128-token 4-window KLD on **every tested family** with zero regressions:
  - `minicpm5_moe` (`MiniCPM5-15B-Q8_0`): **`1.392 → 0.200`** (**`−85.7%` / 7.0× lower**, `53.9% → 79.7%` top-1, `16.28 → 9.62 GiB`, `kl_bar` tightened `2.10 → 0.30`); fixed the `<think>` looping on HumanEval-164 (`63/164 = 38.4%` w/ `100` cuts → **`129/164 = 78.7%`**, `129/133 = 97.0%` of finished, `31` cuts, at `452.8 tok/s` agg vs `Q8_0` `142/164 = 86.6%` @ `326.0 tok/s`) and beat `Q8_0` on GSM8K-100 (**`97/100 = 97.0%`** @ `445.6 tok/s` vs `Q8_0` `96/100 = 96.0%` @ `288.4 tok/s`, shipped `temp=1.0, top_p=0.95`).
  - `lfm3` (`osmos1.7b-BF16` / `Q8_0`): **`0.211 → 0.115`** (`−45.3%`, `87.5%` top-1) / **`0.197 → 0.164`** (`−16.8%`, `83.6%` top-1), `kl_bar 0.32 → 0.25`.
  - `muse-glimmer` (`Muse-Glimmer-1.5-30B-INT4`, hybrid `W4A4 + FQ4`): **`0.072 → 0.048`** (`−33.6%`, **`90.6%`** top-1), `kl_bar 0.11 → 0.08`; `decode_bench` drafted `S=8` jumped `118.6 → 130.7 tok/s` (`113.3` clean = tie with `W4A8`'s `113.5` clean); native `W4A8` remains the default recommendation for single-stream decode (`+0.7 GiB` under `--int4`), while `--int4` accelerates `4K/32K/128K` prefill **`+28.4% / +24.6% / +16.3%`** (`602/509/363 → 772/634/422 tok/s`, saving `51 s` at 128K).
  - `qwen4exp` (`Qwen4-35B-A3B-FP8` + Engram): **`0.225 → 0.151`** (`−32.9%`, `80.5%` top-1, `37.83 → 22.24 GiB`), `kl_bar 0.34 → 0.23`; `decode_bench` plain `43.9 / 75.8 / 126.2 / 202.2`, drafted `87.1 / 136.9 / 226.1 / 324.3 tok/s` (`307.4` clean, `95.4%` MTP accept); `4K/32K/128K` prefill `2,518/2,458/2,292 →` **`2,901 / 2,770 / 2,576 tok/s`** (**`+12.4–15.2%`**).
  - `mistral5` (`NemoChonk-Nano-95B`): **`0.147 → 0.117`** (`−20.2%`, **`88.3%`** top-1, `54.31 → 53.84 GiB`), `kl_bar 0.23 → 0.18`; `decode_bench` (`m5/calib16k.txt`) plain `35.8 / 57.0 / 90.0 / 129.5`, drafted `53.4 / 84.2 / 111.2 / 141.3 tok/s` (`135.3` clean, `79.1%` MTP accept — `+28–36%` vs lossless, `+9–12%` vs `--q8-dense`); `4K/32K/128K` prefill `1,891 / 1,909 / 1,700 tok/s`.
  - `inkling2` (`Inkling-2-Mini`): **`0.051`** (`89.8%` top-1, `19.25 → 16.90 GiB`, word-for-word identical greedy generation).
  - `minicpm5` `decode_bench` (`minicpm5/calib16k.txt`): plain **`90.9 / 138.8 / 210.1 / 301.4 tok/s`** (`+32–53%` vs `Q8_0`), drafted **`131.5 / 226.3 / 322.0 / 410.5 tok/s`** (`355.1` clean, `+35–72%` vs `Q8_0`); `4K/32K` prefill `4,619/2,530 →` **`4,997 / 2,696 tok/s`** (`+6.5–8.2%`).
  - `osmos-serve --int4` `--budget auto` fix (`tools/serve/build.c`, `tools/serve/main.c`, `src/ds4/hip_ds4_resident.c`, `src/mem/hip_experts_w4a4.c`, `kernels/w4a4_group.hip`): `serve_build()` maps `--int4` (non-`--int4-dense`) on MoEs to `FIT_BUDGET_NOW` instead of probing `budget=0`, `ds4` translates `FIT_BUDGET_NOW` via `experts_fit_now()`, `hip_experts_w4a4.c` reports exact failing part index, and `w4a4_group*` enforces `a16()` / `apart()` / `cap_rows > 0` guards (covered by `test_serve_safety.c` and `test_w4a4_gpu`). Hy4's `--int4` not yet run on a real checkpoint.
  - That build's lanes come after the experts: a lane refused for memory is now `--int4`'s refusal (the GiB the `W4H32` experts left, the lanes, `--int4-dense` offered) rather than a bare `a GPU allocation refused` (`tools/serve/build.c`, `test_serve_safety.c`, mutation-checked).
  - `test_w4a4_models_gpu`: an engine's sequences made right after its build and reset between checks, as `osmos-serve`'s lanes - a `FIT_BUDGET_NOW` streaming build leaves the headroom and little past it, and an engine's first steps take `~0.25-0.35 GiB` of RAM the ledger does not count (HIP's lazily loaded code, runtime buffers; once, not a leak), so a sequence made after a read was refused. DeepSeek-V4.1-Flash-1214 UD-Q2_K_XL `--int4-dense`: KL `0.051` (`89.8%` top-1), bar `0.45 → 0.08`.

### Benchmarks & Verification (AMD Strix Halo 128 GB, `gfx1151`, `performance` mode, 100% 0-ULP bit-exact)

- **End-to-End Server Throughput (`decode_bench.py` `2K/128` `ctx=32K`, `session_bench.py --fast --plain` `8/8` bit-exact) & Quality Evals (`osmos-api`, `P=8, ctx=16384, kv-tokens=131072, max_tokens=4096`, `0` errors across `792` problems):**
  - **`qwen4-35b-a3b-fp8 --int4` (vs lossless FP8, `37.83 → 21.27 GiB` = `−16.56 GiB`):**
    - `decode_bench`: plain **`50.0 / 80.8 / 134.2 / 211.1 tok/s`** (**`+55%` to `+67%`** vs `30.0 / 52.2 / 86.3 / 136.1`); drafted (inline MTP) **`87.2 / 150.6 / 227.1 / 342.3 tok/s`** (`330.5` clean; **`+36%` to `+61%`** vs `63.9 / 99.9 / 159.9 / 213.0`).
    - `session_bench --fast`: greedy **`121.3 tok/s`** (`11.2 s` wall vs `13.9 s` / `85.9`), sampled **`97.9 tok/s`** (`13.6 s` vs `15.1 s` / `82.3`), `8/8` exact.
    - Quality: **HumanEval-164 `150/164 (91.5%)`** (`−1.8 pp` vs `93.3%`, **`238.0 tok/s`** agg), **GSM8K-100 `97/100 (97.0%)`** (`−2.0 pp` vs `99.0%`, **`252.0 tok/s`** agg).
  - **`minicpm5 --int4` (vs `Q8_0`, `16.28 → 9.49 GiB` = `−6.79 GiB`):**
    - `decode_bench`: plain **`97.1 / 145.6 / 217.6 / 312.8 tok/s`** (**`+41%` to `+58%`** vs `69.0 / 102.7 / 147.9 / 197.5`); drafted (DSpark) **`199.5 / 234.8 / 308.5 / 435.8 tok/s`** (`352.1` clean; **`+73%` to `+104%`** vs `97.6 / 131.4 / 193.8 / 252.2`).
    - `session_bench --fast`: greedy **`95.7 tok/s`** (`11.5 s` wall vs `14.0 s` / `76.3`), sampled **`95.9 tok/s`** (`13.1 s`), `8/8` exact.
  - **`nemochonk-nano --int4` (vs lossless / `--q8-dense`, `56.09 → 55.46 GiB`):**
    - `decode_bench`: plain **`37.3 / 59.2 / 93.2 / 135.4 tok/s`** (**`+29%` to `+52%`** vs lossless `24.6 / 43.6 / 72.3 / 104.6`, **`+2%` to `+12%`** vs `--q8-dense` `34.4 / 58.2 / 91.3 / 121.4`); drafted (inline MoE MTP) **`57.4 / 90.4 / 119.3 / 156.0 tok/s`** (`149.1` clean; **`+37%` to `+46%`** vs lossless, **`+17%` to `+20%`** vs `--q8-dense` `48.1 / 77.0 / 99.1 / 130.0`).
    - `session_bench --fast`: greedy **`60.8 tok/s`** (**`19.5 s`** wall vs `24.5 s` lossless / `20.4 s` `--q8-dense`), sampled **`61.1 tok/s`** (`23.0 s`), `8/8` exact.
    - Quality: **HumanEval-164 `156/164 (95.1%)`** (`−1.2 pp` vs lossless `96.3%`, **`144.9 tok/s`** agg), **GSM8K-100 `98/100 (98.0%)`** (**`+1.0 pp`** vs lossless `97.0%`, **`144.6 tok/s`** agg).
  - **`muse-glimmer-1.5 --int4` (vs `v0.33.0` W4A8, `17.04 → 17.80 GiB`):**
    - `decode_bench`: 2K TTFT `3.26 → 2.44 s` (**`+34%`** faster prefill; `test_w4a4_models_gpu` 2K pure read `+37.5%`); plain **`13.3 / 25.9 / 50.9 / 98.1 tok/s`** (parity with W4A8's `13.7 / 26.1 / 51.4 / 99.3`); drafted (DFlash-2 `B=16`) **`45.8 / 67.3 / 94.3 / 118.6 tok/s`** (`104.2` clean; `−8%` to `−16%` vs W4A8's `49.6 / 76.3 / 112.3 / 137.0`).
    - `session_bench --fast`: greedy **`94.2 tok/s`** (**`35.5 s`** wall vs W4A8's `38.5 s` / `99.2` — **`−3.0 s` faster E2E**), sampled **`82.7 tok/s`** (**`35.5 s`** wall vs `36.8 s` / `88.0`), `8/8` exact.
    - Quality: **HumanEval-164 `150/164 (91.5%)`** (`−0.6 pp` / `1` problem vs W4A8 `151/164 = 92.1%`, **`142.2 tok/s`** agg), **GSM8K-100 `98/100 (98.0%)`** (**`0.0 pp` exact tie** vs W4A8 `98/100`, **`139.4 tok/s`** agg).
- **Full 8-Family `test_w4a4_models_gpu` Coverage (100% 0-ULP across chunked, rollback, mark, state, `S=2`, drafters):**
  - **`osmos1.7b-BF16` (`lfm3`):** VRAM `3.97 → 1.97 GiB` (**2.01×**), 32-tok KLD `0.3287` (`28/32`), 2K prefill `3,778 → 10,529 tok/s` (**+178.7%**), 1-tok dec `52.2 → 119.3 tok/s` (**+128.4%**).
  - **`osmos1.7b-Q8_0` (`lfm3`):** VRAM `2.21 → 1.48 GiB` (**1.49×**), 32-tok KLD `0.1864` (`30/32`), 2K prefill `10,465 → 10,281 tok/s` (`−1.8%`), 1-tok dec `110.8 → 120.5 tok/s` (**+8.7%**).
  - **`Inkling-2-Mini-26B` (`ink2` + DFlash-2):** VRAM `19.32 → 16.56 GiB` (**1.17×**), 32-tok KLD **`0.0130`** (`31/32`, `24/24` greedy identical), 2K prefill `1,613.5 → 1,791.0 tok/s` (**+11.0%**), 1-tok dec `30.2 → 33.5 tok/s` (**+11.2%**), DFlash-2 **`43.5 tok/s`** (`4.17 tok/round`, 0-ULP exact `24/24`).
  - **`DeepSeek-V4.1-Flash-1214-UD-Q2_K_XL` (`ds4`):** 40L streamed (`40 GiB` budget, dense W4A4 + streamed `Q2_K_XL` experts) 32-tok KLD **`0.0077`** (**`32/32 = 100%`**), all 0-ULP PASS; 2L all-resident W4A4 (`whole=1, apart=0`, `16.28 GiB`) passes `1-tok==read`, chunked 0-ULP, and `0`-byte ledger leak.
  - **`Qwen4-35B-A3B-FP8` tight budget (`10 GiB`, dense W4A4 + SSD FP8 experts: now `--int4-dense`'s):** KLD `0.0300` (`31/32`), all 0-ULP checks PASS.
  - **`Hy4-flash` (`hy4`):** wired and verified via clean `-Wall -Wextra -Werror` build + `test_hy4_safety_gpu` ALL PASS (no live `hy4` checkpoint mounted on test machine).
- **QA, Sanitizers & Byte-Exact Ledger Audit:**
  - `make tests` (all host tests, `-Wall -Wextra -Werror`), `make asan` (ASan + LSan + UBSan, `0` leaks/errors), `make tsan` (`0` data races), `make api-test` (`250` tests: `223` ran, `27` skipped, `0` failed, including `class Int4` & `Version`), `tools/install/test_install.py` (`113/113` pass, including `class Int4`), `tools/serve/test_drive.py` (`6/6` pass, including `--int4` forwarding), `make gpu-build` (all GPU binaries/tests built cleanly).
  - GPU contract & safety suites: `test_w4a4_gpu` (multi-QType CPU parity `max_diff=0.00e+00`, `M=1..2048` 0-ULP, `w4a4_group` & `w4a4_group_gate_up_swiglu` 0-ULP across all regimes, `w4a4_route` faults), `test_lfm3_safety_gpu`, `test_mg_safety_gpu`, `test_q4x_safety_gpu`, `test_mc5_safety_gpu`, `test_ink2_safety_gpu`, `test_hy4_safety_gpu`, `test_ds4_safety_gpu`, and `test_m5_parity_gpu` — **9/9 PASS**.
  - Byte-exact `--wrap=hipMalloc` ledger audit (`test_engine_ledger_gpu`): `0` bytes leaked and byte-for-byte `alloc_count::held() == ledger_taken` across all 6 locally-present `--int4` packs (`osmos1.7b-int4`, `mg-30b-int4`, `minicpm5-int4`, `qwen4-fp8-int4`, `inkling-2-mini-int4`, `nemochonk-nano-int4`) plus `ds4-2L-resident`.

## [0.33.0]: Meta Muse-Glimmer-1.5-30B (`muse-glimmer-1.5`) — Native `W4A8` `FQ4` INT4/INT8 WMMA, 1M-Context Hybrid `Q4_1` Paged KV, DFlash-2 (`B=16`), Native GPU ViT-G/14 Vision, & Harmony ATEM Dialect

Full first-class `libosmos` support for **Meta Muse-Glimmer-1.5-30B** (`general.architecture = "muse-glimmer"`, family `mg`, Apache 2.0), pinned directly by SHA-256 to Meta's official GGUFs (`meta-models/Muse-Glimmer-1.5-30B-GGUF`, rev `916bf4e6`, zero re-hosting: `15.7 GB` INT4-QAT `Q4_K` trunk + `1.88 GB` DFlash-2 `B=16` drafter + opt-in `1.66 GB` `--vision` ViT-G/14 `mmproj`). Uniform `gs=256` `Q4_K` matrices repack in-place on GPU to tiled **`FQ4`** for native RDNA 3.5 (`gfx1151`) **`W4A8`** (FIFO-pipelined double-buffered `v_wmma_i32_16x16x16_iu8` B-in-LDS + 1-pass split-wave SwiGLU + `sudot4`, `mean KLD = 0.0124` vs `W4A16`, `--no-int8` fallback), paired with hybrid **39× Local SWA-2048 `F16` + 13× Global NoPE paged `Q4_1` KV** (**`4.062 GiB @ 1M`**). Fits **100% all-resident at 1M context (`1,048,576` tokens)** on AMD Strix Halo 128 GB in **`25.0 GiB`** drafted (`21.8 GiB` plain), hitting **`99.2 tok/s`** greedy / **`88.0 tok/s`** sampled (**7.2×** plain's `13.8 tok/s`, `36.8–38.5 s` wall) on the real multi-turn coding session, **`49.6 / 76.3 / 112.3 / 137.0 tok/s`** (`S=1/2/4/8` drafted, **`99.3`** plain `S=8`), **`614.1 tok/s`** 4K (`632` pure read) / **`366.1 tok/s`** 128K / **`270.8 tok/s`** 256K prefill (`−9.3%` plain decode drop `4K → 128K`), and **`151/164 (92.1%, 151/151 finished = 100%)` HumanEval-164** (`133.6 tok/s` @ `P=8`) / **`98/100 (98.0%)` GSM8K-100** (`123.7 tok/s`), all **0-ULP bit-exact** across plain/drafted, `1..8` concurrent streams, split prompt reads, rollback, marks, state save/load, and SSD slot swaps.

### Native `W4A8` (`FQ4`) & `Q4_1` Kernel Suite (`kernels/fq4.hip`, `kernels/attn_core_mg16.h`, `kernels/{attn_core,mm,mv,ops,port,quant,quant_f16}.hip`, `include/osmos/gpu/{fq4,attn_core,ops}.h`, `include/osmos/model/qtype.h`)

- **First-class `Q4_1` quant format (`qtype.h`, `quant.h`, `quant.hip`, `quant_f16.h`, `mv.hip`, `mm.hip`):** added `QTYPE_Q4_1` (`20 B / 32 vals`, `f16 d, f16 m, 16 B` split low/high nibbles) across host `qtype` accounting, GPU decode, `mv`, and `mm::gemm_kernel` (used for both Muse global KV cache and ViT-G/14 `mmproj` weights).
- **Uniform `gs=256` `FQ4` repack & 0-ULP `W4A8` (`kernels/fq4.hip`, `kernels/port.h`, `include/osmos/gpu/fq4.h`):**
  - Verifies at load time (`fq4_check_q4k`) that every `Q4_K` block has uniform sub-block `(scale, min)` and repacks in-place to contiguous `uint4`-per-`(g, r)` + even/odd `float4` `dp`/`dmp` 16-row `FQ4` tiles (`2,176 B / 16×256`, `fq4_repack_q4k`), with transparent `W4A16` fallback when `--no-int8` is set or a matrix is non-uniform.
  - Per-32-element symmetric `int8` activation quantization + exact per-256 FP32 `xsum` fused with RMSNorm (`fq4_rms_quant`), register-slimmed post-norm+residual+pre-norm+tap (`fq4_post_add_pre`, `65` VGPRs, `0` spills), and fused `gate+up+SwiGLU` (`fq4_gate_up_swiglu`).
  - Hardware-tuned `gfx1151` dispatch (0-ULP identical across all `M`, `<= 19.0 KB` static LDS, `0` register spills, CUDA+HIP portable via `osmos_wmma_iu8` + `osmos_sudot4` in `kernels/port.h`): `M = 1` runs `fq4_sudot4_kernel<1>` (`1.79×` faster than `W4A16` decode), `M = 2..16` runs single-tile `fq4_wmma_kernel<1,1>` (`69` VGPRs, `0` LDS) + `fq4_gate_up_swiglu_wmma<1,1>`, and `M > 16` runs VMEM-FIFO-pipelined double-buffered B-in-LDS `fq4_wmma_blds_kernel<RN,4,8>` (`RN=2` for `17..512`, `RN=4` for `>512`, paired dual-FMA + coalesced `float4` union-LDS epilogue, `37.7 TOPS` on `DOWN`) + 1-pass split-wave `fq4_gate_up_swiglu_split<RN,4,16>` + `sum8_xsum_kernel` (0 extra peak VRAM via phase-aliased `act_ff.part`, `39.2 TOPS` = `87.5%` of zero-memory compute ceiling, lifting 4K pure prefill to **`632 tok/s`** / `614 tok/s` E2E and lifting `S=1..8` decode `+12–16%`).
  - Added `ops_embed_rms` (weightless `embd_norm` applied after multimodal vision span injection), `mg_qk_rope_kv_runs` (per-head QK-RMSNorm + adjacent-pair RoPE on SWA layers + `F16`/`Q8_0`/`Q4_1` KV store, plus token-centric `mg_qk_rope_kv_fast_kernel` for `n_tok >= 8` computing `cosf/sinf` once in LDS — `4.2×` faster), and `mg_scale_softcap` (`scale` + `tanh` logit softcap).
- **Hybrid GQA-16 1M-context attention (`kernels/attn_core_mg16.h`, `kernels/attn_core.hip`):** unified 8/16-wave (`NW=8` for `nt<=8`, `NW=16` parallel K/V fetch for `nt=9..16`, `212` VGPRs, `10.25 KB` LDS, `0` spills) fixed-boundary chunked `G=16, HD=128` attention with `ATTN_GATE_VALUE`, handling whole and boundary/tail partial chunks in one launch via `pv_accum16_masked` (zeroing masked `va` lanes on boundary steps to avoid `gfx1151` `v_wmma_f32_16x16x16_f16` `-0.0` rounding quirks) across `F16` SWA-2048 rings and paged `Q4_1` / `Q8_0` / `F16` global KV with strict 0-ULP invariance across `M = 1`, `M = 16` DFlash-2 verify, `M = 512..4096` prefill, and multi-stream batches.

### Muse-Glimmer-1.5 Engine, DFlash-2 (`B=16`) Drafter & Tile-Aware Round Planning (`src/mg/`, `include/osmos/mg/`, `src/run/hip_engine_mg.c`, `src/dflash/`, `src/q4x/dflash_llama.c`, `tools/serve/round_plan.c`)

- **Modular `mg` family (`src/mg/{geo,weights,hip_mg_make,hip_mg_bufs,hip_mg_mat,hip_mg_layer,hip_mg_step,hip_mg_seq,hip_mg_state,hip_mg_draft_make,hip_mg_draft}.c`, `src/run/hip_engine_mg.c`):** full `MgGeometry` & `MgWeights` schema validation (52 layers, `D=6656`, `FF=19968`, `H=32`, `HKV=2`, `HD=128`, `V=202048`, 39 SWA-2048 + 13 Global NoPE layers, `attn_post_norm`/`ffn_post_norm` `eps=1e-8`, `final_logit_softcapping=30.0`, `logit_scale`), phase-aliased scratch arena, shared paged global `Q4_1` KV pool (`--kv-q8` selects `Q8_0`), SWA-2048 wrap-around rollback ring, full + lightweight mark save/load, and unified `OsmosEngine` wiring.
- **Official DFlash-2 (`B=16`) drafter (`src/dflash/hip_dflash_core.c`, `src/q4x/dflash_llama.c`, `kernels/q4x_dflash.hip`, `src/mg/hip_mg_draft*.c`, `tools/serve/round_plan.c`):**
  - Raised `OSMOS_MAX_BLOCK` and `Q4X_DFLASH_BLOCK_MAX` to `16`, extended DFlash-2 selector codebooks (`selector_predecessor`/`selector_successor`) to accept matching `BF16` as well as `Q8_0` (`q4x_dflash_select_head` BF16 path), and wired shared `DfStdHost` / `df_seed_all_exec` / `df_draft_all_exec` to borrow Muse's raw `tok_embd` (no `embd_norm`) and unscaled `output.weight` head.
  - Added tile-aware multi-lane confidence policy in `tools/serve/round_plan.c` for `B=16` whole-resident drafters (`cum_min = 0.0` at `S=1`, `0.001` at `S=2`, standard `0.30` at `S>=3`; existing `B<=8` drafters untouched), filling the free 16-row WMMA tile at `S=1/2` while maximizing `S=4/8` throughput (`137.0 tok/s` at `S=8`).

### Native GPU ViT-G/14 Vision Encoder (`include/osmos/vision/{mmproj,muse}.h`, `src/vision/{mmproj,muse,hip_vision,hip_vision_impl.h,hip_vision_muse}.c`, `kernels/vit.hip`, `include/osmos/gpu/vit_ops.h`)

- Added full `MMPROJ_MUSE` (`"muse-glimmer-1.5"`) support for Meta's 50-layer ViT-G/14 `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` (810 tensors: `Q4_1` Q/K/Out/Up, `Q8_0` V/Down, `BF16` 3-layer MLP `6144 -> 4096 -> 4096 -> 6656` with exact `GELU_ERF`, `v.pre_ln` / `v.post_ln`, half-pixel bilinear pos-emb interpolation, 1-indexed adjacent-pair 2D RoPE, 32×32 sparse windows with global layers every 4th + last, and fused `inv_perm` + channel-outer `[C, 4]` 2×2 pixel shuffle `vit_muse_shuffle`).
- Exact GPU byte ledger match (`2033.86 MiB == 2033.86 MiB`, `0` bytes leaked), verified against an independent 50-layer Python/NumPy GGUF reference (**`FINAL cos = 0.9999904`**, `embed cos = 1.0000000`, `block49 cos = 0.9999823`, `rel_l2 = 0.004994`), encoding `448×448` (256 tokens) in **`260 ms`** and `896×672` (768 tokens, 4 windows) in **`666 ms`**, 0-ULP repeat exact, and 0-ULP identical across plain / mark-rewind / DFlash-2 / state-load multimodal Q&A.

### Harmony ATEM Chat Dialect, `osmos-api` Wiring & Installer Pack (`include/osmos/text/chat_muse.h`, `src/text/chat_muse*.c`, `tools/api/`, `tools/install/{packs.json,test_install.py}`)

- Implemented Meta's Harmony ATEM dialect (`<|start|>assistant to=<recipient><|message|>` blocks ended by `<|eom|>` / `<|eot|>`, `<|image_start|><|patch|><|image_end|>` vision placeholders, `reasoning_effort` ∈ `{low, medium, high, xhigh}` with `xhigh` default (the template's), streaming & non-streaming reasoning/content/tool_calls parsing, `response_format`, injection defusal, and full `osmos-api` dialect routing).
- Added SHA-256-pinned **`muse-glimmer-1.5`** pack in `tools/install/packs.json` (`meta-models/Muse-Glimmer-1.5-30B-GGUF` commit `916bf4e6`, `gpu_gib: 25`, rig aliases `muse` / `muse-glimmer` / `glimmer`, `max_context: 1048576`, `T=1.0, top_p=0.95, top_k=64`, DFlash-2 `B=16` default, opt-in `--vision`).

### Review Fixes

- **A special token's text in any client string is text, not a 400 (`src/text/chat_muse{,_tools}.c`, `tools/api/dialect.c`):** the template's `<|` → `< |` escape inserts a byte, and `osmos-api`'s shape render (each string's special tokens defused, `<` → `=`) escaped nowhere, so the two renders' lengths differed and every request whose content, parts, reasoning, call names/arguments, tool output, tool definitions or timestamp held a special token's text was refused ("the prompt's own special tokens could not be told from its strings' text") - including a chat resending the model's own answer about its format. `musechat_render_with` now takes the branch tools and places every escape from the client's own strings (`muse_esc_g` / `muse_esc_header_g` / `muse_esc_attr_g`, recipients sorted and de-duplicated by them), so both renders are one length and differ only at each defused byte; the API's seam defuse (`"<"` + `"|start|>"` across two parts) still keeps such a join text. Tests: `test_chat_muse` (shape render aligned for every string kind, the seam kept, and the length mismatch without the branch), `MuseGlimmerApi.test_3_special_text_is_text` (no special token past the prompt's frame with injected text in every field).
- **A block past a tool call is refused in the whole answer as in the stream (`src/text/chat_muse_parse.c`):** the stream stops at the first call while the whole answer joined a later `to=user` / `to=commentary` / `to=self` block into its content or reasoning (`"AB"` whole vs `"A"` streamed, re-rendered on the next turn in a different order). The template's turn is `[self] [commentary] call...call`; anything else past a call now fails both, as Mistral 5's "trailing text after tool call". Tests: `test_chat_muse`, `MuseGlimmerApi.test_4_block_past_call_refused`.
- **A video part is refused (`src/text/chat_muse.c`):** it rendered a bare `<|video|>` with no embedding behind it; now "a video: osmos reads text only", as Qwen's. Tests: `test_chat_muse`, `MuseGlimmerApi.test_5_video_refused`.
- **Coverage on the hot paths:** `test_fq4_gpu` runs `fq4_gate_up_swiglu` at the decode `M = 1` (`sudot4`) and verify `M = 2..16` (`wmma<1,1>`) kernels and checks every `M`'s rows 0-ULP against the `M = 64` launch, and reads back `fq4_post_add_pre`'s fused `int8` act against `fq4_quant_x` of its own `xn`; `test_mg_attn_gpu` runs global `Q4_1` attention to `5096` keys (the `128 → 512` key-chunk switch at `4096` with a step straddling it) and an SWA ring whose step (`160`) is longer than its window (`96`), production's shape. The `fq4` additions are mutation-checked (a 1-ULP change in either gate-up kernel or the fused act scale fails).

### Benchmarks & Verification (AMD Strix Halo 128 GB, `performance` mode, 100% 0-ULP bit-exact)

- **Parity & 1M-context safety (`test_fq4_gpu`, `test_mg_attn_gpu`, `test_mg_parity_gpu`, `test_mg_dflash_gpu`, `test_mg_vision_gpu`, `test_mg_safety_gpu`):** `W4A8` vs `W4A16` full-vocab `mean KLD = 0.0124` (`top1 = 16/16`); `1,048,576`-token `Q4_1` global KV allocated in **`4.062 GiB`** (`20.27 GiB` total held); SWA-2048 ring wrap-around (`N=2240`), rollback, mark (`78.00 MiB`), state save/load (`86.82 MiB`), and KV-full graceful recovery all **0-ULP exact**.
- **Quality (`osmos-api`, `P=8, ctx=16384, max_tokens=4096, reasoning_effort=high`, `T=1.0, top_p=0.95, top_k=64`, 0 errors):**
  - **HumanEval-164:** **`151/164 (92.1%)`** (**`151/151 = 100%` of finished items**, `13` cut at `max_tokens=4096`, **`133.6 tok/s`** aggregate).
  - **GSM8K-100:** **`98/100 (98.0%)`** (`99` finished, `1` cut, **`123.7 tok/s`** aggregate).
- **Throughput, Session, Agent & Depth Scaling (`0` token diffs plain == drafted across all stream counts & SSD slots):**
  - **`session_bench.py --fast --plain` (`1M` ctx all-resident, `25.0 GiB` GPU):** **`99.2 tok/s`** greedy (`38.5 s` wall, step-0 6.4K TTFT `10.88 s` = `592 tok/s`) & **`88.0 tok/s`** sampled (`36.8 s` wall) vs `13.8 tok/s` plain (`69.9–83.3 s`), **8/8 steps exact**, **8/8 in-place prefix reuse**, 0 loops.
  - **`decode_bench.py` (`2K/128`, `ctx=32K`):** plain **`13.7 / 26.1 / 51.4 / 99.3 tok/s`** (`97.5` clean), drafted **`49.6 / 76.3 / 112.3 / 137.0 tok/s`** (`113.5` clean).
  - **`agent_bench.py` (`4×8`, 32 turns):** **`269.1 s`** drafted (`first p50/p95 2.67/39.97 s`, **`turn done p50/p95 18.34/70.13 s`**, `28/28` in-place) vs `380.5 s` plain (`32/32` bit-exact).
  - **`throughput_bench.py` (SSD slots, `S=1..8`):** drafted **`32.7 / 59.7 / 90.8 / 101.5 tok/s`** (`306.0 s` S=8 wall, `21.1 GiB`) vs plain `13.7 / 26.0 / 42.3 / 65.9 tok/s` (`32/32` exact).
  - **Depth sweep (`4K → 256K` plain, `max_context=1M`):** prefill **`614.1 / 567.8 / 529.1 / 453.6 / 366.1 / 270.8 tok/s`**, plain decode **`13.69 / 13.58 / 13.36 / 13.08 / 12.42 / 11.29 tok/s`** (`−9.3%` `4K → 128K`).
  - **Live HTTP E2E (`vision_smoke.py`):** 5/5 passed (`/v1/models` vision caps, ViT-G/14 SSE Q&A `2.30 s`, LRU repeat `1.46 s`, streaming ATEM `tool_calls`, `response_format: json_object`).
- **QA & Sanitizers:** `make asan` (ASan+LSan+UBSan, `76/76` host tests, 0 leaks/errors), `make tsan` (`76/76`, 0 races), release `make tests` (`76/76`, `-Wall -Wextra -Werror`), `make api-test` (`244` tests: `218` ran, `26` skipped, `0` failed), Python suites (`test_install.py` `110/110`, `test_drive.py` `5/5`, `test_m5_gguf.py` `8/8`, `test_dflash2_gguf.py` ok, `test_ds4_lossless_gguf.py` `5/5`), `make gpu-build serve vision` (`0` kernel warnings/errors), and full `make gpu-tests` on gfx1151 (**`154/154` binaries: `122` passed, `32` skipped for missing optional oracle dumps/packs, `0` failed** — including all 6 live Muse suites `test_fq4_gpu` / `test_mg_{attn,dflash,parity,safety,vision}_gpu`, MiniCPM5 `test_mc5_safety_gpu`, Mistral 5 `test_m5_{parity,vision}_gpu`, Qwen4 `test_mtp_q4x_gpu`, and Qwen4 `test_vision_gpu` regression).

## [0.32.2]: ROCm 10.x (TheRock) `-no-pie` HIP Link Fix & Loopback Reverse-Proxy `Host` Support

Community patch release folding in [#141](https://github.com/mrsirg97-rgb/libosmos/pull/141) (fixes [#138](https://github.com/mrsirg97-rgb/libosmos/issues/138)) and [#142](https://github.com/mrsirg97-rgb/libosmos/pull/142) (fixes [#139](https://github.com/mrsirg97-rgb/libosmos/issues/139)) by Phil Tomson (`@philtomson`), preserving commit authorship, plus boundary test coverage and kernel hygiene follow-ups.

- **ROCm 10.x / TheRock HIP linking (`Makefile`, #141 / #138 — Phil Tomson):** passes `-no-pie` in `HIP_RUNPATH` on all HIP executable link lines (`osmos-serve`, `osmos-vision`, `bin/gpu/*`, `bin/bench/*`) so non-`-fPIC` host objects link cleanly under ROCm 10.x clang/TheRock (`ld.lld` PIE default) as well as ROCm 7.x.
- **Reverse-proxy loopback `Host` acceptance (`tools/api/route.c`, `tests/api/test_api.py`, #142 / #139 — Phil Tomson):** when bound to loopback, `host_ours` now accepts loopback names (`localhost`, `127.0.0.1`, `[::1]`, and `host_bound`) on any valid port `1..65535`, fixing `403` refusals behind local reverse proxies such as `llama-swap` (`httputil.NewSingleHostReverseProxy`) that preserve the client's `Host` port while keeping full DNS rebinding and `Origin`/CSRF refusal guarantees.
- **Follow-up hygiene (`tools/api/route.c`, `tests/api/test_api.py`, `kernels/m5_dsa.hip`):** explicit `<stdint.h>` include in `route.c`, expanded `Browser` boundary/overflow/IPv6 loopback `Host` tests (`[::1]:<proxy>`, ports `1` / `65535`, `+80`, ` 80`, overflow), and renamed outer `mine` -> `my_pass` in `dsa_attn_wmma_dense2_kernel` to avoid shadowing inner `mine` (0-ULP identical).
- **QA & Sanitizers:** `make asan`, `make tsan`, `make tests` (`0` warnings/errors), `make api-test` (`241` tests, `213` ran, `28` skipped, `0` failed), Python suites (`123/123`: `test_m5_gguf.py` 8/8, `test_drive.py` 5/5, `test_install.py` 110/110), and ROCm 7.15 `-no-pie` build & execution (`osmos-serve`, `osmos-vision`, `bin/bench/hostbw`, `test_m5_ops_gpu`, `test_m5_dsa_gpu`, `test_engine_ledger_gpu` all passed).

## [0.32.1]: Mistral 5 Decode & Prefill Engine Optimizations, `Q5_KR` Dense Repacking, & NemoChonk-Flash-422B-A24B-Preview Pack

Profile-driven **0-ULP bit-exact** decode and prefill engine/kernel optimizations across the Mistral 5 (`m5`) family, in-place **`Q5_K -> Q5_KR`** dense overlay repacking (`--q5k-dense`), streamed **Shortcut MoE exact prefetch + prefill router read-ahead**, and first-class support + SHA-256-pinned installer pack (**`nemochonk-flash`**) for **NemoChonk-Flash-422B-A24B-Preview** (`422.1B` total / `24.1B` active, 52 blocks, 512 routed experts × 10 active + 1 shared, `237.36 GiB` lossless GGUF + `3.16 GiB` Pixtral 30L `mmproj` + `osmos-picks.bin`, `1M` native context). On **NemoChonk-Nano-95B**, 1M-context all-resident **`--q8-dense`** prefill jumps **`+48.3%`** (`1,361 -> 2,018 tok/s` at 4K, **`1,751 tok/s`** at 128K, **`1,093 tok/s`** at 512K, **`707 tok/s`** at 1M; lossless **`1,916 tok/s`** at 4K / **`1,075 tok/s`** at 512K) while coding session decode climbs from `45.1 / 53.5 tok/s` (`v0.32.0`) to **`48.8` lossless (`24.5 s`) / `64.8 tok/s` `--q8-dense` (`20.4 s`, `−26.9%` wall)** and VRAM drops **`−1.63 GiB`** (`62.35` lossless / **`59.81 GiB`** Q8 all-resident @ 1M). On **NemoChonk-Flash-422B**, streaming over NVMe at **1M context** with **`--q5k-dense`** (`Q5_KR`, **`KLD = 0.0160`**, `dPPL = -0.0063`, freeing `18.26 GiB` VRAM for `+1,675` more resident experts -> `42.4%` resident = `86.7%` trunk / `96.7%` MTP hit rate) hits **`11.7 tok/s`** drafted (`10.0` plain, **`171.2 s`** wall, **`188.1 tok/s`** 5,980-tok plain TTFT) and **`12.7 tok/s`** `S=4` plain (`11.6` drafted) — **+45% to +72%** faster than lossless with **0 token diffs** across plain/drafted, `1..4` streams, and streamed vs all-resident.

### Mistral 5 Engine & Kernel Optimizations (`kernels/m5_{ops,gdp,dsa}.hip`, `kernels/{m5_act,mm,mm_group,moe_tiles,quant_f16,router,port}.h`, `kernels/{mm,mv,ops,route}.hip`, `src/m5/`, `src/mem/hip_moe_stage.c`, `src/run/hip_engine_m5.c`)

- **Prefill kernel suite (+45% to +50% Nano-95B prefill, 0-ULP split-invariant & CUDA+HIP portable):**
  - **WMMA Flash-Attention (`dsa_attn_wmma_kernel` & `BT=2` `dsa_attn_wmma_dense2_kernel` in `kernels/m5_dsa.hip`, `osmos_shfl_xor_u32` in `kernels/port.h`):** replaces scalar split-K prefill attention with tiled FP16/BF16 WMMA attention (`BT=2` for dense `<2048` blocks, `BT=1` sparse top-2048 gather for `>=2048`), keeping `0-ULP` chunk-split invariance across all context lengths.
  - **Single-wave `SPLIT=8` GDP recurrence + packed projections (`kernels/m5_gdp.hip`, `src/m5/hip_m5_layer.c`):** register-resident single-wave `SPLIT=8` Householder-3 recurrence (`K=128, V=64, P=3`) with pre-normalized Q/K, VOPD-friendly inner loop, fused `gdp_conv_silu_chunk_kernel`, and packed `j_gdp_db` (`decay` + `beta` joint GEMM).
  - **Fused clamped-ReLU² GEMM epilogues & fast MXFP4/MXFP8/BF16 tiles (`kernels/{m5_act.h,mm.h,mm.hip,mm_group.h,moe_tiles.h,quant_f16.h}`):** fused `clamped_relu2` activation directly into dense (`m5_mm_relu2`) and grouped MoE (`m5_group_mm_relu2`) GEMM epilogues, branchless FP16 `MXFP4`/`MXFP8` decode in `quant_f16.h`, coalesced BF16 output epilogue, and `run_live` trim overlap in `hip_moe_stage.c`.
  - **Zero-copy persistent cross-phase side buffers (`m5_side_fits_d` in `src/m5/m5_impl.h`, `hip_m5_layer.c`, `hip_m5_moe.c`):** routes all cross-phase `D`-wide `x16` side outputs into persistent `f->h_out` (unused until final layer readout), eliminating redundant FP32->F16 repack passes and guaranteeing zero cross-phase scratch aliasing across all M5 geometries with 0 extra VRAM.
- **`Q5_K -> Q5_KR` in-place repacking (`m5_repacks_q5k` / `m5_type` in `hip_m5_resident.c`, `hip_m5_mat.c`, `hip_m5_layer.c`):** repacks every `Q5_K` dense overlay tensor (GDP projections, MoE latent projections, `output.weight`) to coalesced `Q5_KR` on GPU at load time, plus automatic `Q8_0` fallback for small non-256-multiple tensors (such as `gdp_decay` and `gdp_beta`), unlocking `Q5_KR` fast matvec/WMMA kernels and `mv_joint` across the Mistral 5 family.
- **Cold-DRAM `mv` tuning (`kernels/mv.hip`):** 0-ULP-identical gfx1151 tuning across `BF16` (`NT=1 U=8` on `>=2048`-col large matrices, `NT=3..4` `U=4` for `cols<=4096` and `R=2 U=1` for `cols>4096`), `Q8_0` (`NT=1 U=8` on `>=2048`-col, `NT=4 R=2 U=1` for `cols>4096`), and `MXFP8` (`NT=1,3,5..7 U=2`, `NT=2 U=4`, tall `NT=8 U=2`), cutting Nano `Q8_0` decode latency ~15–20% and Flash dense matvec latency up to 21%.
- **Vectorized `float4` M5 glue kernels & fused routing (`kernels/m5_ops.hip`, `kernels/route.hip`, `kernels/ops.hip`, `kernels/router.h`):**
  - Added `wide_read_norm_f4_kernel`, `wide_write_read_norm_f4_kernel`, and `gather_sum_rms_f4_kernel` (0-ULP identical to scalar paths) for aligned `D % 4 == 0` models (`Nano 3072`, `Flash 5632`).
  - Added `OPS_SCORE_SIGMOID_LOGIT_BIAS` (`router_bias_space="logit"` for Flash-422B) and 512-expert `router_wave_kernel<..., 16>`, plus single-token fused `route_scored_one_kernel` + `q8_round` (`route_tok_scored_q8`) on all-resident decode.
- **Scratch & buffer VRAM compaction (`src/m5/hip_m5_bufs.c`, `src/m5/hip_m5_make.c`):** capped `dsa_attn_scr` to `M5_ATTN_SCR_CAP_BYTES` with chunked attention, skipped unused `eg_h` when `q8_experts` handles all MoE layers, and aliased `ph_mtp` and read/decode MoE scratch lifetimes — freeing **`−1.63 GiB`** on Nano-95B and **`−3.2 GiB`** on Flash-422B (directly converted into additional resident routed experts!).
- **Streamed Shortcut MoE exact prefetch & prefill router read-ahead (`src/m5/hip_m5_moe.c`, `src/m5/hip_m5_ahead.c`, `src/m5/hip_m5_layer.c`, `src/mem/hip_moe_stage.c`):**
  - Because Mistral 5's Shortcut MoE reads pre-mixer `x_sc`, streamed (`!whole`) blocks now run the exact router and launch `moe_experts_begin` **before** GDP/DSA + Shared Expert execute on GPU (`0%` wasted reads, 0-ULP bit-exact), overlapping cold `O_DIRECT` expert fetches with mixer + shared-expert compute, and launching `q8_round` before `membrane_wait`.
  - Added **`src/m5/hip_m5_ahead.c`** (`75` LOC): on prefill passes (`n * K >= E`), predicts the next MoE layer's top-6 experts per token via its real router and issues `membrane_ahead` **strictly after `stage_read`** so the 12 NVMe workers prefetch layer `l+1`'s cold experts during layer `l`'s WMMA MoE without contending with layer `l`'s reads — cutting NVMe wait `3.1×` and lifting Flash-422B 5,980-tok plain TTFT to **`31.79 s` (`188.1 tok/s`)** with zero decode regression.
  - Added full `m5_forward_picks` recording across trunk + MTP MoE slots (`osmos-picks.bin` residency ranking) and exposed it through `OsmosEngine` (`hip_engine_m5.c`).

### NemoChonk-Flash-422B Support, Converter & Installer Pack (`tools/convert/{m5_gguf,m5_oracle,test_m5_gguf}.py`, `src/m5/{geo,weights}.c`, `tools/install/{packs.json,test_install.py}`)

- **Flash-422B architecture support (`geo.c`, `weights.c`, `hip_m5_mtp.c`, `m5_gguf.py`, `m5_oracle.py`):** added `dim=5632, nb=52, E=512, K=10`, logit-space router bias (`mistral5.router_bias_space`), configurable GDP decay floor (`gdp.decay.lower_bound = -20.0`), non-shortcut MTP MoE (`mtp.shortcut_moe = false`), BF16 dense fallback when a tensor carries no `qscale_weight`, and chunked `_pread_all` reads in `SafetensorsDir` (fixing Linux's `0x7ffff000` 2 GiB − 4 KiB single-`pread(2)` cap on Flash-422B's `2.75 GiB` `tok_embeddings.weight` / `output.weight`).
- **Multi-threaded `--overlay-q5k` & `--overlay-q8` (`m5_gguf.py`):** added `ctypes` `libggml-base.so` multi-threaded `Q5_K` overlay quantization (~`580 MB/s`) with automatic `Q8_0` fallback for rows not divisible by 256 (`test_m5_gguf.py`: 8/8 pass).
- **Installer pack (`tools/install/packs.json`, `test_install.py`):** added SHA-256-pinned **`nemochonk-flash`** pack (`mrsirg97-rgb/NemoChonk-Flash-422B-A24B-Preview-GGUF` commit `88b7cf69`: 8 lossless shards `237.36 GiB`, `osmos-picks.bin`, inline MoE MTP drafter, opt-in `--q5k-dense` `9.59 GiB`, `--q8-dense` `14.80 GiB`, `--vision` `3.16 GiB` Pixtral 30L, `gpu_gib: 59`, rig aliases `m5-flash` / `mistral5-flash` / `flash-422b`, 1M native context, default `T=1.0, top_p=1.0, min_p=0.005`).

### Review Fixes (`kernels/m5_{gdp,dsa}.hip`, `tests/gpu/test_m5_{ops,dsa,parity}_gpu.hip`, `tools/install/packs.json`, `README.md`)

- **GDP conv ring race (`gdp_conv_silu_chunk_kernel`, `gdp_conv_norm_p3_kernel`):** every 32-token block saved its own ring rows, so in a continuing step (`pos0 >= 0`, `len > ~32`) the save landing on slot `pos0 % 9` could race block 0's read of that slot's previous taps. Only the `t0 == 0` block now writes the ring, after its prologue has loaded those taps, rebuilding each saved window from `qkv_in`. Same bits, no extra launch. New tests compare two-step, token-by-token (split and prenorm) and token-by-token-beside-a-40-token-prefill (chunked kernel) runs with one step, outputs and conv ring.
- **`dsa_attn_wmma_dense2_kernel` == `BT=1`:** WMMA does not treat a `P = 0` × real-`V` product as exactly neutral. A dense token paired with a longer partner therefore came out up to 1 ULP off its `BT=1` result (solo, odd tail), so a prompt's bits depended on its row parity in the step. The shorter token's last tile now runs the V phase twice, masked to its own keys for its waves and unmasked for the partner's. New test: dense tokens solo == in a trio == in each pair, bit for bit.
- **Tests:** `test_m5_parity_gpu` checks the first differing MTP draft at any depth (it only checked depth 0).
- **Docs:** `nemochonk-flash`'s attention/shared weights are `BF16` (no `qscale_weight` in the checkpoint), not `MXFP8` (pack title, README).

### Exact KLD, Benchmarks & Verification (AMD Strix Halo 128 GB, `performance` mode, 100% 0-ULP bit-exact)

- **Exact full-vocab KLD (512 tokens across full Tekken v15 logits vs lossless BF16 reference: 131,072 vocab on Nano, 262,144 on Flash):**
  - **Nano-95B:** Lossless `0.0000` (`PPL 7.9527`), **`--q8-dense` `0.0033`** (`PPL 7.9755`, `96.7%` top-1, `cos 0.9988`).
  - **Flash-422B:** Lossless `0.0000` (`PPL 7.6143`), **`--q8-dense` `0.0041`** (`PPL 7.6133`, `96.3%` top-1, `cos 0.9983`), **`--q5k-dense` (`Q5_KR`) `0.0160`** (`PPL 7.6080`, `dPPL -0.0063`, `93.0%` top-1, `cos 0.9957`).
- **NemoChonk-Nano-95B (`1M` ctx all-resident, 0 diffs plain == drafted across `S=1..8`):**
  - **`--q8-dense` (`59.81 GiB` GPU, recommended):** HumanEval-164 **`160/164 (97.6%)`**, GSM8K-100 **`97/100 (97.0%)`**; coding session **`64.8` drafted / `35.6` plain tok/s** (**`20.4 s`** wall, `1,898 tok/s` plain TTFT, up from `53.5` / `27.9 s`); `decode_bench` 2K plain `34.4 / 58.2 / 91.3 / 121.4`, drafted **`48.1 / 77.0 / 99.1 / 130.0 tok/s`** (`122.5` clean); depth `4K → 1M` prefill **`2,018 / 1,997 / 1,965 / 1,898 / 1,751 / 1,494 / 1,093 / 707 tok/s`** & plain decode **`34.7 / 34.6 / 34.3 / 33.6 / 32.4 / 31.1 / 29.2 / 25.9 tok/s`**.
  - **Lossless (`62.35 GiB` GPU):** coding session **`48.8` drafted / `25.3` plain tok/s** (**`24.5 s`** wall, `1,790 tok/s` plain TTFT, up from `45.1` / `31.8 s`); `decode_bench` 2K plain `24.6 / 43.6 / 72.3 / 104.6`, drafted **`39.3 / 61.9 / 87.1 / 110.6 tok/s`** (`102.4` clean); depth `4K → 512K` prefill **`1,916 / 1,933 / 1,894 / 1,829 / 1,691 / 1,449 / 1,075 tok/s`** & plain decode **`24.7 / 24.6 / 24.5 / 24.1 / 23.5 / 22.8 / 21.8 tok/s`**.
- **NemoChonk-Flash-422B (`1M` ctx streamed @ `108 GiB` auto-fit, `osmos-picks.bin`, 0 diffs plain == drafted across `S=1..4`):**
  - **Oracle & Vision parity (`test_m5_parity_gpu`, `test_m5_vision_gpu`):** `NO_INT8` `cos = 1.000000` across all 5 checkpoints, prefill, and 4 decode steps; Pixtral 30L vision `cos = 1.000000` (`max_abs = 0.00061`); live `osmos-api` E2E (`7/7`: `/v1/models`, `reasoning_effort=none/low/high/max`, SSE, tool calling, live vision, deterministic `min_p=0.005`).
  - **`--q5k-dense` (`Q5_KR`, recommended; `40.9 GiB` min / `42.4%` res = `86.7%` hit):** coding session **`11.7` drafted / `10.0` plain tok/s** (**`171.2 s`** wall, 5,980-tok plain TTFT **`31.79 s` = `188.1 tok/s`**); `decode_bench` 2K `S=1/2/4` plain **`8.6 / 11.3 / 12.7 tok/s`**, drafted **`9.6 / 11.0 / 11.6 tok/s`** (`acc=77.2–87.5%`).
  - **`--q8-dense` (`45.9 GiB` min / `39.8%` res = `84.4%` hit):** coding session **`9.9` drafted / `8.2` plain tok/s** (**`188.5 s`** wall, 5,980-tok plain TTFT **`32.45 s` = `184.3 tok/s`**); `decode_bench` 2K `S=1/2/4` plain `7.7 / 10.1 / 12.5` (`12.6` clean), drafted **`9.0 / 10.2 / 11.3 tok/s`** (`11.6` clean, `acc=82.9–86.2%`).
  - **Lossless (`58.9 GiB` min / `33.2%` res = `78.4%` hit):** coding session **`6.8` drafted / `5.5` plain tok/s** (**`232.2 s`** wall, 5,980-tok plain TTFT **`36.48 s` = `163.9 tok/s`**); `decode_bench` 2K `S=1/2/4` plain `5.1 / 7.2 / 8.1`, drafted **`6.1 / 7.4 / 7.6 tok/s`** (`acc=70.2–85.1%`).
- **QA & Sanitizers:** `make asan`, `make tsan`, `make tests` (`0` warnings/errors), `make api-test` (`241` tests, `213` ran, `28` skipped, `0` failed), Python suites (`123/123`: `test_m5_gguf.py` 8/8, `test_drive.py` 5/5, `test_install.py` 110/110), `make gpu-tests` (`148/148`: `104` passed, `44` skipped, `0` failed), and live `test_m5_parity_gpu` + `test_m5_vision_gpu` across Nano-95B (`lossless`, `--q8-dense`, Pixtral 30L) and Flash-422B (`lossless`, `--q5k-dense`, `--q8-dense`, Pixtral 30L).

## [0.32.0]: Mistral 5 (`mistral5` / NemoChonk-Nano-95B-A7B-Preview) — lossless MXFP4+MXFP8 trunk, inline MoE MTP, Pixtral 30L native GPU vision, opt-in `Q8_0` dense overlay, Tekken v15, `min_p`, and 1M-context WMMA sparse indexer

Full first-class `libosmos` support for **Mistral 5 (`general.architecture = "mistral5"`, family `m5`)**, verified end-to-end on **NemoChonk-Nano-95B-A7B-Preview** (`95B` total / `7B` active, 40-block hybrid Wide Residual + Householder-3 GDP linear attention + 4-head FP8 Lightning Indexer sparse MQA + 128-expert shortcut latent `MXFP4` MoE + inline MoE MTP drafter + 30-layer Pixtral vision encoder). Fits **100% all-resident at 1M context (`1,048,576` tokens)** on AMD Strix Halo 128 GB in **`63.98 GiB`** lossless (`45.84 GiB` free) and **`60.27 GiB`** with the opt-in **`Q8_0` dense overlay** (`49.48 GiB` free, `−3.71 GiB`), setting a new all-time `libosmos` **HumanEval-164** record of **`160/164 (97.6%)`** (`158/164 = 96.3%` lossless) alongside **`97/100 (97.0%)` GSM8K-100**, **`53.5 tok/s`** single-stream coding session (`44.8–45.1` lossless), **`124.7 tok/s`** `S=8` drafted decode (`106.1` lossless), and **`650 tok/s` prefill / `24.6 tok/s` plain decode at 1M context** — all **0-ULP bit-exact** across plain/drafted, `1..8` concurrent streams, split prompt reads, rollback, and state save/load.

### Standalone Converter, `Q8_0` Overlay & Pure-NumPy Oracle (`tools/convert/m5_gguf.py`, `tools/convert/test_m5_gguf.py`, `tools/convert/m5_oracle.py`)

- **Lossless GGUF v3 converter (`m5_gguf.py`):** packs official Mistral 5 safetensors (`consolidated-*.safetensors`, `params.json`, `tekken.json`) into sharded lossless GGUF v3 (`54.50 GiB`, 4 shards): native `MXFP4` routed experts, native `MXFP8` attention/shared (`block_scale` E8M0 re-packed losslessly), `BF16` GDP/dense/latent/`lm_head`/embed, inline MoE MTP layer (`mtp.*`), and Tekken v15 tokenizer (`tokenizer.ggml.pre = "tekken-num3"`, 131,072 tokens, `1,000` special/control tokens). Also emits the companion **`BF16` Pixtral 30L `mmproj`** (`mmproj-m5-nano-bf16.gguf`, `3.11 GiB`).
- **Opt-in `Q8_0` dense overlay (`--overlay-q8`, both `--src` and `--from-gguf` modes):** produces a standalone `2.88 GiB` `Q8_0` overlay (`m5-nano-dense-q8.gguf`, 219 `Q8_0` tensors: 32×5 GDP projections, 29×2 MoE latent projections, `output.weight`) while keeping `token_embd`, all 29 routers, all 9 DSA indexers (`ix_q`/`ix_k`/`ix_w`), all 32 GDP conv1d weights, and every 1D norm/bias/wide-residual gate lossless. Byte-identical between `--src` and `--from-gguf` (`test_m5_gguf.py`: 5/5 pass).
- **Pure-NumPy forward & vision oracle (`m5_oracle.py`):** independent layer-by-layer reference for trunk, MTP, and Pixtral 30L vision used to verify GPU parity (`h_cos = 0.99977`, `logits_cos = 0.99989`, top-1 match across prefill, decode, and vision `cos = 0.999998`).

### Mistral 5 Engine, Kernels & 1M-Context Sparse Indexer (`src/m5/`, `include/osmos/m5/`, `include/osmos/gpu/m5_ops.h`, `src/run/hip_engine_m5.c`, `kernels/m5_{ops,gdp,dsa}.hip`, `kernels/{mv,q8_experts}.hip`, `src/model/expert_units.c`, `tests/test_m5_weights.c`, `tests/gpu/test_m5_{ops,dsa,parity}_gpu.hip`)

- **Modular `<300 LOC` family (`src/m5/*.c`):** full `M5Geometry`, `M5Weights` (with `--overlay` tensor shadowing), phase-aliased GPU scratch arena, shared paged FP8/BF16 KV + FP8 indexer K pool (`6.29 GiB` for 1M ctx across 8 trunk + 1 MTP DSA layers), 9-slot GDP conv/SSM rollback ring, full + lightweight mark save/load, and unified `OsmosEngine` (`hip_engine_m5.c`).
- **Custom 0-ULP HIP/CUDA-compatible kernels (`<= 35.8 KB` static LDS, 0 register spills):**
  - `kernels/m5_ops.hip`: fused `m5_wide_write_read_norm` (8-stream Wide Residual + RMSNorm in one pass), `m5_clamped_relu2` (F32, fused `Q8_0` for `MXFP4` MoE decode, fused tiled `x16` gather for prefill), `m5_layernorm`, and score-space `m5_route_sigmoid`.
  - `kernels/m5_gdp.hip`: causal depthwise conv1d + SiLU + Householder-3 Gated DeltaProduct recurrence (exact 2-step wave reduction -> 0-ULP prefill == decode) + Mamba2 gated per-head RMSNorm.
  - `kernels/m5_dsa.hip`: paged FP8/BF16 MQA KV store (`528 B/tok` FP8), 4-head FP8 Lightning Indexer (`132 B/tok`), split-K deterministic FP32 sparse MQA attention (`HQ=16, HKV=1, HD=256`), and **`select.h` radix top-2048**:
    - **Tiled WMMA prefill indexer (`dsa_ix_score_wmma_kernel`, `read=true`):** exact unscaled FP8→FP16 pack (`dsa_ix_q_pack_f16_kernel`, head-major) + 64×64 WMMA tiles (8 warps, `35.0 KB` static LDS, handles single- and mixed-sequence batches 0-ULP split-invariant) + `dsa_ix_scr`/`dsa_attn_scr` lifetime aliasing (`−64 MiB` VRAM, dynamic `chunk` sizing up to 1 GiB). Lifts 512K prefill **10.4×** (`85.3 → 885.8 tok/s` Q8, `872.2` lossless) and reaches **`650.3 tok/s` at 1M context**.
    - **Register-resident persistent decode indexer (`dsa_ix_score_dec1_kernel` + 4-token grouped `dsa_ix_score_dec_grp_kernel`, `read=false`):** zero LDS/syncs for `n=1`, shares 1 key pass across speculative verify batches, 0-ULP identical to scalar reference; cuts 8-layer 512K decode indexer from `~90 ms` to **`5.69 ms`** (**3.4×** faster 512K plain decode: `8.15 → 27.60 tok/s`, and **`24.62 tok/s` at 1M**).
  - **Decode hot-path wins:** `mv_joint` fusion across 32× GDP 4-way, 8+1× DSA 3-way, and 28+1× MoE 2-way projections; `kMXFP8` `mv` tuning (`R=1 U=2` for `NT=1` and tall `NT=8`, `+22%` on `4096×3072`/`3072×4096`); Tekken v15 `Q4_0` shortlist MTP draft head (`M5_MTP_VOCAB=65536`, `113 MiB`, cutting draft step latency `2.65 → 1.39–1.45 ms/step`, 0-ULP lossless) + lane-scaled `DraftDepth` cost tables for both lossless and `Q8_0` overlay; `q8_experts` 2-matrix (`up`+`down`) clamped-ReLU² MoE dispatch (`expert_units.c`).

### Native Pixtral 30L GPU Vision (`src/vision/{pixtral.c,mmproj.c,hip_vision.c}`, `include/osmos/vision/{pixtral.h,mmproj.h}`, `kernels/vit.hip`, `include/osmos/gpu/vit_ops.h`, `tools/serve/vision.c`, `tests/gpu/test_m5_vision_gpu.hip`)

- Added full native GPU Pixtral 30L (`mmproj-m5-nano-bf16.gguf`) support: `vit_rmsnorm`, `vit_swiglu`, 2D separable RoPE (`vit_qkv_rope_2d`), 2×2 patch merger, `[IMG_BREAK]`/`[IMG_END]` row interleaving, and Pixtral resize (`pixtral_resize`).
- Verified against the PyTorch/NumPy vision golden (`cos = 0.999998`, 0-ULP repeat invariance, `~17 ms` GPU encode on 256×256) and live end-to-end multimodal `osmos-api` inference (`--vision`).

### Tekken v15, Mistral v15 Chat Dialect, End-to-End `min_p` & Installer `--q8-dense` (`src/text/{pretok_o200k.c,bpe.c,tokenizer.c,chat_m5.c,chat_m5_parse.c}`, `include/osmos/text/chat_m5.h`, `kernels/ops_sample.hip`, `src/serve/gen.c`, `tools/api/`, `tools/install/`, `tests/test_{tokenizer,chat_m5,gen,api_safety}.c`, `tests/gpu/test_sample_gpu.hip`, `tests/api/test_api.py`)

- **Tekken v15 (`tekken-num3`):** right-aligned 3-digit grouping pre-tokenizer (`pretok_o200k.c`), rank-ordered BPE (`bpe.c`), 1,000-token control/special isolation, verified exact on 26 `tekken.json` cases (`test_tokenizer`).
- **Mistral v15 chat/reasoning/tool dialect (`chat_m5`):** `[SYSTEM_PROMPT]`/`[INST]`/`[THINK]`/`[AVAILABLE_TOOLS]`/`[TOOL_CALLS]`/`[ARGS]`/`[TOOL_RESULTS]`/`[IMG]`, `reasoning_effort` ∈ `{none, low, high, max}` (`high` default), streaming parser (`chat_m5_parse.c`), and full `osmos-api` integration (`request_m5` / dialect checks in `test_api_safety`, `Sampling.test_6_min_p` in `test_api.py`).
- **End-to-end deterministic `min_p` sampling:** added `min_p` (`0.0..1.0`, strict fail-closed validation) across `ops_sample_gpu` (`kernels/ops_sample.hip`), `gen_step`, `osmos-serve`, and `osmos-api` (`osmos.json` + per-request override; Mistral 5 default `temperature=1.0, top_p=1.0, min_p=0.005`), verified 0-ULP deterministic in `test_sample_gpu`, `test_gen`, and live `tools/serve/sample_test.py` (`24/24` pass).
- **Installer `--q8-dense` & `nemochonk-nano` pack (`tools/install/{packs.json,manifest.py,layout.py,osmos_install.py,test_install.py}`):** added opt-in `dense_q8` / `--q8-dense` overlay support (symmetric with `--q5k-dense`, mutually exclusive with `--abliterated` and `--q5k-dense`) and shipped the SHA-256-pinned **`nemochonk-nano`** pack (`mrsirg97-rgb/NemoChonk-Nano-95B-A7B-Preview-GGUF` commit `6871c8b9`, `gpu_gib: 22` streamed floor / `60.3–64.0 GiB` all-resident at 1M native context, inline MoE MTP, `--q8-dense` `Q8_0` overlay, `--vision` Pixtral 30L `mmproj`, rig aliases `nemochonk` / `m5-nano` / `mistral5-nano`, default `T=1.0, top_p=1.0, min_p=0.005`).

### Shared-Code Fixes (`src/hy4/hip_hy4_moe.c`, `src/mem/{hip_upload.c,hip_experts.c}`)

- **Hy4 whole-resident prompt reads (regression in `v0.31.3`):** `routed()` built its `MoeStage` as `{NULL, dev, cap, 0}` (capacity in `used`, `cap` 0), so `moe_stage_carve_tiles` refused every prompt read with all experts resident; now `{NULL, dev, 0, cap}`.
- **Weight uploads drain stream 0:** `hipMemcpy` host-to-device from pinned memory (and copies `<= 64 KB`) can return before the GPU has read the source; `read_tensor_fd` now syncs before reusing its pinned piece, and `gpu_upload_table` syncs before non-blocking streams read the weights.
- **Experts setup:** the host expert table (`h_ex`) is zeroed (`calloc`), and 2-part (`no_gate`) units fill the address table's third slot with their down pointer so 3-slot routers never read a stale entry.

### Review Fixes

- **Empty content renders as v15.jinja does:** `content: ""` (and `null` / `[]` on user/system turns, which the template joins to `""`) renders empty instead of a 400, so a quiet tool's result no longer breaks every later turn; tool messages still refuse `null` / `[]` as the template does (9 cases byte-exact against jinja2, `test_chat_m5`).
- **`reasoning_effort`:** OpenAI's `medium` (a client's default) maps to `high` and `minimal` to `low`, as Qwen4's do.
- **Streaming cut:** a `max_tokens` cut whose last bytes only begin a block header (`[`, `[THI`) streams them as text, as the non-stream parse reads them.
- **MTP drafter:** waits for its stream even when a launch failed, so `membrane_end` releases the draft's expert holds; the per-lane cost tables are named (`M5_MTP_ROW_BF16` / `M5_MTP_ROW_Q8` / `M5_MTP_STEP_Q8`).
- **Kernel shapes checked at open:** `m5_forward_create` refuses a model whose attention / indexer / GDP shapes the kernels don't run (`M5_KERNEL_*`), not its first step.
- **Vision:** the span buffer is a step's worth made with the build (counted by the fit, never grown mid-serve); `--vision-tokens` caps Pixtral by its own 28-pixel token (it allowed ~1.3x); a failed lazy load's retry no longer leaks the separator rows.

### Benchmarks & Verification (AMD Strix Halo 128 GB, `performance` mode, 100% 0-ULP bit-exact)

- **Quality (`osmos-api`, `P=8, ctx=16384, max_tokens=4096, reasoning_effort=high`, `T=1.0, top_p=1.0, min_p=0.005`, 0 errors):**
  - **`Q8_0` overlay:** **HumanEval-164 `160/164 (97.6%)`** (`120.3 tok/s`, all-time `libosmos` high), **GSM8K-100 `97/100 (97.0%)`** (`105.2 tok/s`).
  - **Lossless:** **HumanEval-164 `158/164 (96.3%)`** (`102.7 tok/s`), **GSM8K-100 `97/100 (97.0%)`** (`93.4 tok/s`).
- **1M-context residency & `4K → 1M` depth scaling (`ctx=1M, decode=256`):**
  - **`Q8_0` overlay (`60.27 GiB` GPU, `49.48 GiB` free):** prefill **`1,361 / 1,335 / 1,315 / 1,277 / 1,208 / 1,082 / 886 / 650 tok/s`** (`4K → 1M`), plain decode **`32.7 / 32.4 / 32.2 / 31.6 / 30.5 / 29.3 / 27.6 / 24.6 tok/s`** (`−6.7%` 4K→128K).
  - **Lossless (`63.98 GiB` GPU, `45.84 GiB` free):** prefill **`1,318 / 1,300 / 1,283 / 1,243 / 1,178 / 1,062 / 872 tok/s`** (`4K → 512K`), plain decode **`23.6 / 23.4 / 23.3 / 23.0 / 22.5 / 21.8 / 20.9 tok/s`** (`−4.8%` 4K→128K).
- **Decode, session, agent & throughput (`0` token diffs plain == drafted across all stream counts):**
  - **`Q8_0` overlay:** `decode_bench` (2K) plain `32.1 / 53.9 / 86.3 / 115.6`, drafted **`46.7 / 74.6 / 95.3 / 124.7 tok/s`** (`119.3` clean); `session_bench --fast` **`53.5 tok/s`** greedy (`27.9 s`) & **`53.5 tok/s`** sampled (`31.1 s`, plain `32.4`); `agent_bench` 4×8 **`291.5 s`** (`284.0 s` plain, `turn done p50 23.39 s`); `throughput_bench` (SSD slots) drafted **`54.8 / 75.4 / 91.9 / 112.2 tok/s`** (`220.2 s` S=8 wall) vs plain `32.2 / 53.1 / 75.1 / 94.4 tok/s`.
  - **Lossless:** `decode_bench` (2K) plain `23.3 / 40.9 / 69.0 / 100.6`, drafted **`36.6 / 58.5 / 83.1 / 106.1 tok/s`** (`101.7` clean); `session_bench --fast` **`45.1 tok/s`** greedy (`31.8 s`) & **`44.8 tok/s`** sampled (`32.8 s`, plain `23.6`); `agent_bench` 4×8 **`292.9 s`** (`321.5 s` plain, `turn done p50 25.42 s`); `throughput_bench` (SSD slots) drafted **`44.8 / 64.7 / 83.2 / 94.1 tok/s`** (`239.8 s` S=8 wall) vs plain `23.4 / 40.6 / 59.2 / 78.7 tok/s`.
- **QA & Sanitizers:** `make asan`, `make tsan`, `make tests`, `make api-test` (`241` tests, `214` ran, `0` failed), Python suites (`test_m5_gguf.py` 5/5, `test_drive.py` 5/5, `test_install.py` 110/110), live `sample_test.py` (`24/24`), and **`148/148` GPU tests** (`115` passed, `33` skipped, `0` failed).

## [0.31.3]: Full-codebase audit across engine, server, and HTTP API — hardening, consolidation, revived tests, −3.26 GiB Qwen4 VRAM, and 0-ULP decode wins

Full three-part audit of `libosmos` aligned with `AGENTS.md` and `SCOPE.md` across **Engine (Core + Shared Kernels/Subsystems + all 6 Model Families)**, **Server (`osmos-serve` + `src/serve/`)**, and **Text + HTTP API (`osmos-api` + `src/text/`)** — fixing security/correctness/lifecycle gaps, consolidating duplicate host/GPU glue, reviving skipped unit/GPU/API tests, and landing strictly **0-ULP bit-exact** optimizations. All **12 live installed packs** (LFM3, MiniCPM5, Inkling-2, all 4 Qwen4-35B-A3B variants + `--dflash2`, and all 4 DeepSeek-V4.1-Flash-1214 variants up to 502 GB lossless) are verified **100% 0-ULP bit-exact against `v0.31.2`** across `decode_bench` (`S=1/2/4/8` plain & drafted) and `session_bench` (greedy, plain, and sampled), with **−3.26 GiB GPU memory** across every Qwen4 pack, faster decode across all four Qwen4 packs (`qwen4-gsq` greedy session `143.5 → 154.2 tok/s`), **`osmos1.7b-q4`** hitting **`750.7 tok/s`** plain `S=8` / **`553.4 tok/s`** drafted `S=8` / **`302.4 tok/s`** greedy & **`301.8 tok/s`** sampled coding session, **`ud-q2_k_xl-1214`** jumping `27.4 → 31.2` (`32.1` clean) drafted `S=8`, and **502 GB `ds1214-lossless`** edging up across all plain stream counts (`6.9 / 9.7 / 12.8 / 9.9`) and drafted `S=8` (`7.5 → 8.2` steady / `9.2` clean).

### Engine Core, Shared Kernels & Subsystems (`src/{mem,run,model,cpu,dflash,recur,lsa,vision}/`, `kernels/`, `include/osmos/`)

- **Memory, runtime, model & CPU hardening (`b861822`):**
  - Tightened `OsmosLedger`, `KvPool`, `Membrane`/`Fetchq`/`Reads`, `Weights`, `Gguf`, and `cpu_q8` alloc/overflow/I/O/routing invariants and zero-leak teardown under `SCOPE.md`.
  - Consolidated duplicate GPU upload/alloc/stream helpers across `src/mem/` and `src/run/`.
  - A decode guess taken through `membrane_begin` (DeepSeek's CPU lane) is promoted into the membrane's pool by what was true at the begin, its read waited for at commit when still in flight: never by whether the SSD had landed it yet (the pool's contents feed the lookahead and the CPU/GPU split, so they stay deterministic).
- **Shared kernels, DFlash, recur, LSA & vision (`8c7a455`):**
  - Hardened NaN/Inf propagation, CUDA/HIP error checks, `LsaCloser` slot-reuse safety, and recurrent-depth schedule/bridge invariants.
  - Extracted shared DFlash host glue into `src/dflash/hip_dflash_host.c`, eliminating duplicated setup/seed/verify boilerplate across model families.

### Model Families (`src/{ds4,q4x,ink2,hy4,lfm3,mc5}/`, `kernels/`)

- **DeepSeek-V4.1-Flash (`ds4`, `e79f28a`):** hardened stream drain, overflow reset, broken-sequence handling, and `max_tokens` invariants; extracted shared `NpuMoeTail` helper; revived skipped `ds1214` GPU tests (`test_fit_gpu`, `test_guess_gpu`, `test_logit_rows_gpu`, `test_longctx_gpu`, `test_seqstate_gpu`, `test_skip_gpu`, `test_wait_gpu`, `test_warm_gpu`).
- **Qwen4 / Qwen3.8 (`q4x`, `e7767d7`):** hardened overflow/routing/recur invariants; added compact `logit_rows` sizing (cutting **−3.26 GiB GPU memory** on every Qwen4-35B-A3B pack: `qwen4-gsq` `23.5 → 20.3 GiB`, `qwen4-q4` `23.6 → 20.4 GiB`, `osmos35b` `24.1 → 20.8 GiB`, `qwen4-fp8` `26.0 → 22.7 GiB`); unified DFlash/NPU host glue; revived Qwen4 GPU tests.
- **Inkling-2 & Hy4-flash (`ink2`, `hy4`, `31c85ba`, `b7b456e`):** hardened NaN/Inf (including fail-closed `id = -1, p = 0.0f` in `hy4_dfly_pick*`), LDS bounds, overflow, and drain invariants; fixed `ffn_x16` path; adopted shared DFlash/upload helpers. Inkling's drafter keeps BF16 matrices on the matvecs unless the target's dense weights are BF16 (`f->bf16_mm`, as before the shared host), and its overflow flags carry no stream in their host-staging field.
- **LFM3 (`osmos1.7b`) & MiniCPM5 (`lfm3`, `mc5`, `ea66c90`, `b7b456e`):**
  - Replaced LFM3's multi-row-per-slot ShortConv state ring with a flat circular row ring + branchless 32-bit `ring_back` index wrap (eliminating software 64-bit modulo in ShortConv decode) and transposed coalesced weights.
  - Added strictly 0-ULP fused `mv_gate_up_swiglu` (with 2-pair / 4-row-per-wave `wide_gate_up_swiglu_kernel` for `n >= 7`, gated to `n >= 5` on `Q8_0` tall matrices to keep `R=1` speed at `S=1..4`) and fused `ops_rms_add_rms[_x16]_tap` for DFlash2 taps.
  - Added fused MoE SwiGLU (`mm_tokens_swiglu_x16`) + fused output norm + `df_ring` clamp on MiniCPM5, and migrated both families onto the shared DFlash host layer.

### Server & Prefix Slots (`tools/serve/`, `src/serve/`, `e6c8354`)

- Replaced `exit(1)` on fatal GPU errors in `conv_failed` with fail-closed `fatal_why` propagation into `multi_fatal()`, preserving clean `SCOPE.md` teardown and healthy RAM-slot flushing.
- A cut stdout or stdin (osmos-api gone) ends `serve_multi` with `SERVE_CUT`, not the fatal code: every lane's conversation is still set aside into the slots, and a round cut mid-emit finishes its settle first (held tokens its KV's). Only a GPU failure (`SERVE_FATAL`) skips the set-aside.
- Converted `SIGTERM`/`SIGINT` shutdown in `stdin_reader.c` to lock-free `_Atomic int`, stopping buffered drain immediately and exiting cleanly on closed stdout (`multi_flush`).
- Fixed protocol & lifecycle edges: drop staged images on `LINE_ERR`, drop waiting `GEN`s on unframed `STOP`, reject unframed `STOP <args>`, borrow `Conv *` in `Lane` instead of shallow copy/copy-back, and harden `mkdir_p_0700` (`O_NOFOLLOW`) and slot replacement (non-destructive on `ENOSPC`/read-only FS, single-pass FNV-1a `slots_name_of`, `slots_pinned()` skipping duplicate scans).
- 0-ULP decode/batch wins: cap drafts at `limit - produced - 1` (eliminating wasted final-step drafts), coalesce contiguous greedy runs in mixed greedy+sampled batches, skip drafter seeding on ending `reads_apart` lanes, account for ending lanes in KV reservation, and harden `tools/serve/drive.py`.

### Text, Chat Dialects & HTTP API (`src/text/`, `tools/api/`, `0c4f846`, `47a18fa`)

- **Text & chat hardening (`0c4f846`):** hardened JSON parser, BPE tokenizer, UTF-8 decoding, and all 6 chat/tool dialects against malformed input/truncation/overflow; consolidated shared string/escaping helpers; revived skipped tokenizer & answer-parser tests. The pre-tokenizer keeps llama.cpp's decode (a surrogate or a code point past U+10FFFF is one code point, its bytes kept): the strict RFC 3629 decoder is JSON's alone, so every id is `v0.31.2`'s.
- **API security, lifecycle & modularity (`47a18fa`):**
  - Split oversized files (`server.c`/`route.c`, `main.c`/`cli.c`, `http_read.c`/`http_body.c`, `engine.c`/`engine_cmd.c`, `config_read.c`/`config_sub.c`, `loop.c`/`loop_match.c`/`loop_fmt.c`, `prompt.c`/`prompt_defuse.c`) and extracted shared `tools/api/api_util.h` + `api_error_json()`.
  - Replaced detached worker threads with joinable 3-state `ConnSlot` workers joined unconditionally on shutdown (zero shutdown UAF); lock-free `_Atomic int` signal bridge with `sigaction` restore; atomic `mkostemp` + `fsync` + `rename` `--port-file`; constant-time full-width `server_auth_ok` + in-place `--api-key` `argv` scrubbing; deadlock-free `engine_quit` (`e->quitting` + 50 ms slices + `SIGKILL` on `wait_s <= 0`) + fatal `in_fd` close on partial-write timeout.
  - The multi-part seam check (`SeamWin`) keeps both sides of a seam when a short part overflows its window: a special token split over three or more parts (`<th` + `i` + `nk>`) is defused, never read as a control token.
  - Hardened HTTP/request validation: pre-route method/path/body checks before `http_read_body` (no `100 Continue` or body read on 404/405/GET/HEAD), incremental `Content-Length` allocation + per-poll idle/progress deadlines, `O((C+T) log C)` `loop_match_calls` with zero-serialize `LoopFillView`, shared `CHAT_ARGS_BUDGET` in `prompt_defuse.c`, `thinking.type` allowlist + conflict check, centralized fail-closed `preserve_thinking`, dead engine → HTTP 500, streaming OOM `API_OOM_ERROR_BODY`, atomic `engine_snapshot()`, and `engine_mark_error()` finish-reason reclassification.
  - Hot-path API speedups: incremental `memmem` in `http_read.c`, `SeamWin` rolling pre-scan, byte-diff `prompt_build` suffix tokenization, `CallCache` in `loop.c`, cached `AnswerMarks` + 256-bit lead-byte mask, and lazy COW `s->shape` + `tok_lens` zero-redecode `reasoning_tokens`.
  - Expanded `tests/test_api_safety.c` (13 suites passing under ASan+UBSan+LSan and TSan) and added `tests/api/synth_gguf.py`, reviving `tests/api/test_api.py` from `71/235` → **`211/239`** executed (`0` failures).

### Benchmarks & Verification (AMD Strix Halo 128 GB, `performance` mode, 100% 0-ULP bit-exact vs `v0.31.2`)

- **CI & Hardware Verification:** `make asan` (ASan + UBSan), `make tsan` (TSan), `make tests`, `make api-test` (`211` ran, `0` failed), Python suites (`test_install.py` 109, `test_drive.py` 5, `test_dflash2_gguf.py`, `test_ds4_lossless_gguf.py` 5 — all pass), and **`139/139` GPU tests** (`make gpu-tests`, `0` failures).
- **LFM3 (`osmos1.7b-q4` & `osmos1.7b-q8`, 512K D-LSA + `Q4_0-QAT` DFlash2, 0 diffs vs `v0.31.2`):**
  - **`osmos1.7b-q4`**: `decode_bench` plain `161.8 / 302.9 /` **`560.0 / 750.7 tok/s`** (`+3.9%` at `S=8` vs README `722.8`), drafted **`169.4 / 307.6 / 480.4 / 553.4 tok/s`** (`+5.5%` at `S=4`, `+5.3%` at `S=8`); `session_bench` **`302.4 tok/s`** greedy (`5.4 s`) / **`301.8 tok/s`** sampled (`5.6 s`, up from `298.2`, plain `152.7`, 8/8 exact); `agent_bench` 4×8 **`48.5 s`** drafted / **`48.4 s`** plain (`turn done p50 2.63 / p95 6.58 s`, 32/32 bit-exact); `throughput_bench` 512K drafted **`155.3 / 264.3 / 402.8 / 481.7 tok/s`** (`40.5 s` wall), plain `154.8 / 288.6 /` **`520.0`** `/ 668.8 tok/s` (`33.2 s` wall).
  - **`osmos1.7b-q8`**: `decode_bench` plain `106.9 / 205.9 / 374.5 /` **`617.0 tok/s`**, drafted `129.0 / 242.3 /` **`374.8 / 540.3 tok/s`** (`+3.3%` at `S=4`); `session_bench` **`244.0 tok/s`** greedy (`6.1 s`) / **`236.5 tok/s`** sampled (`6.2 s`, 8/8 exact); `agent_bench` `55.2 s` (`56.7 s` plain); `throughput_bench` 512K drafted `114.4 / 196.1 /` **`309.9`** `/ 468.2 tok/s`, plain `104.3 / 199.2 / 356.7 /` **`565.8 tok/s`** (`37.0 s`).
- **Qwen4-35B-A3B family (all 4 packs + `osmos35b --dflash2`, **−3.26 GiB GPU memory** across all 4, faster across every pack, 0 diffs vs `v0.31.2`):**
  - `qwen4-35b-a3b-gsq-iq3xxs`: `session_bench` **`137.1`** sampled (`12.7 s`, up from `135.7`) / **`154.2`** greedy (`10.2 s`, up from `143.5`), plain `56.7`, GPU memory **`20.3 GiB`** (`24,095 → 20,757 MiB`).
  - `osmos35b`: `session_bench` **`113.2`** sampled (`12.2 s`) / **`133.6`** greedy (`11.8 s`), plain `52.4`, GPU memory **`20.8 GiB`** (`24,639 → 21,301 MiB`); `--dflash2` `decode_bench` `S=1/4` clean `74.8 / 162.3 →` **`76.3 / 168.5 tok/s`** (`+2.0% / +3.8%`).
  - `qwen4-35b-a3b-q4`: `session_bench` **`124.6`** sampled (`11.7 s`) / **`129.1`** greedy (`11.3 s`, up from `124.6`), plain `48.9`, GPU memory **`20.4 GiB`** (`24,212 → 20,873 MiB`).
  - `qwen4-35b-a3b-fp8`: `session_bench` **`82.3`** sampled (`15.1 s`) / **`85.9`** greedy (`13.9 s`), plain `30.5`, GPU memory **`22.7 GiB`** (`26,621 → 23,283 MiB`).
- **DeepSeek-V4.1-Flash-1214 (all 4 live packs + `--q5k-dense`, 0 diffs vs `v0.31.2`):**
  - `osmos-evo-1214-s --q5k-dense`: `decode_bench` plain `19.1 / 31.9 / 48.8 / 64.6`, drafted `26.2 / 44.1 / 56.2 /` **`72.8`** (`70.7` clean); `session_bench` **`48.1`** greedy / **`39.2`** sampled (8/8 exact).
  - `osmos-evo-1214-s`: `decode_bench` plain `17.3 / 29.5 / 46.3 / 62.4`, drafted `26.3 / 39.5 / 52.2 /` **`69.6`** (`69.2` clean); `session_bench` **`45.9`** greedy / **`38.3`** sampled (8/8 exact).
  - `ud-iq1_m-1214`: `decode_bench` plain `16.8 / 27.8 / 43.9 / 61.1`, drafted `27.4 / 40.2 / 51.3 /` **`70.8`** (`65.4` clean); `session_bench` `43.0` greedy / `39.1` sampled (8/8 exact).
  - `ud-q2_k_xl-1214`: `decode_bench` plain `11.8 / 18.3 / 27.8 / 32.6`, drafted `16.0 / 23.5 / 30.9 /` **`31.2`** (`32.1` clean, up from `27.4` steady / `29.7` clean); `session_bench` **`29.2`** greedy (`109.8 s`, plain `13.6`) / **`26.9`** sampled (up from `26.1`, 8/8 exact).
  - `ds1214-lossless` *(502 GB)*: `decode_bench` plain **`6.9 / 9.7 / 12.8 / 9.9 tok/s`** (up from `6.8 / 9.6 / 12.5 / 9.5`), drafted `8.3 / 10.9 / 12.4` (`13.0` clean) / **`8.2`** (`9.2` clean, up from `7.5` steady / `8.8` clean); `session_bench` greedy **`12.1`** (`192.7 s` vs `11.9` / `193.1 s` on `v0.31.2`, plain `9.4`) / sampled **`11.2`** (matching `v0.31.2`, 8/8 exact).
- **MiniCPM5 & Inkling-2-Mini:** `minicpm5` (`decode_bench` `68.0/102.0/146.7/196.5` plain, `96.9/133.5/199.3/267.2` steady drafted; `session_bench` `76.0` greedy / `75.6` sampled) and `inkling-2-mini` (`decode_bench` `29.3/47.4/67.4/92.1` plain, `35.4/65.0/102.8/131.6` steady drafted; `session_bench` `87.2` greedy / `81.4` sampled) both passed **100% 0-ULP bit-exact** vs `v0.31.2`.

## [0.31.2]: `ud-q2_k_xl-1214` (200 GB zero-1-bit DeepSeek-1214), sub-expert NVMe streaming, deterministic stall-time GPU lookahead, margin-calibrated dynamic verification, and README architecture guide

Ships Unsloth's **`ud-q2_k_xl-1214`** pack (`199.6 GB` `UD-Q2_K_XL` weight shards at `2.89 bpw` with zero 1-bit weights — `MXFP4`/`IQ3_S`/`IQ3_XXS`/`IQ2_S`/`IQ2_XS`/`IQ2_XXS` experts + `Q8_0`/`Q6_K` dense — paired with our shared `203 GB` lossless `MXFP8` Engram and `IQ2_XS` DSpark drafter, reaching **`26.1 tok/s`** sampled / **`29.1 tok/s`** greedy and **`32.1 / 34.3 tok/s`** with `--q5k-dense`), plus four strictly **0-ULP bit-exact and 100% deterministic** heavy-streaming DeepSeek-V4.1-Flash decode upgrades inspired by [STBLarge](https://github.com/joyzhang14-14/STBLarge) that lift **502 GB 100% lossless DeepSeek-V4.1-Flash-1214** on PCIe Gen4 NVMe to **`12.0 tok/s`** sampled `T=1.0` (**+18.3%** over `v0.31.0/0.31.1`'s `10.1`, `−28.0 s` wall), **`13.6 tok/s`** greedy (**+8.7%**, `−22.4 s`), and **`15.2 tok/s`** with opt-in `--q5k-dense` (`decode_bench` `S=4` plain **`12.5 tok/s`, +17.9%**; drafted **`12.9 tok/s`** clean). Adds an explicit **`## How it works`** architectural guide to [README.md](README.md).

### New `ud-q2_k_xl-1214` Pack (`tools/install/packs.json`, `tools/install/test_install.py`)

- Added **`ud-q2_k_xl-1214`** (`gpu_gib: 31`, rig ID `deepseek-1214-ud-q2`, aliases `ds1214-q2` / `ds1214-ud-q2`), SHA-256-pinned to `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` commit `d84dcdef` (`6` weight shards, `199.62 GB`, skipping shard 7's `135.2 GB` `Q5_K` Engram).
- Reuses the shared `203 GB` lossless `MXFP8` Engram (`engram-1214-mxfp8`, zero extra copy/stamping), `IQ2_XS` DSpark drafter, `osmos-picks.bin`, opt-in `--q5k-dense` (`evo-1214-dense-q5k`), and `--npu` (`npu-ds`).
- Ships with **`no_guess: false`** (A/B-verified on both greedy `+3.8%` and `T=1.0` `+3.2%`) so stall-time GPU lookahead and sub-expert streaming run out of the box.

### Sub-Expert NVMe Streaming, Early Guess Issue & Deterministic Stall-Time GPU Lookahead (`include/osmos/mem/{pool,fetchq,reads,membrane}.h`, `src/mem/{pool,fetchq,reads,membrane}.c`, `include/osmos/gpu/q8.h`, `kernels/q8_experts.hip`, `src/ds4/{ds4_impl.h,hip_ds4_ffn.c,hip_ds4_lane.c,hip_ds4_guess.c,hip_ds4_make.c}`)

- **Sub-expert matrix-level streaming & out-of-order wave launches (`fetchq.c`, `reads.c`, `pool.c`, `membrane.c`, `q8_experts.hip`, `hip_ds4_lane.c`):** tracks per-part completion bitmasks (`part_ready`, `memory_order_acq_rel`) across the 3 expert matrices (`gate`, `up`, `down`) and exposes `membrane_parts_ready()`, `membrane_pump()`, `membrane_pump_wait()`, `q8_experts_gu()`, and `q8_experts_dn()`. Cold experts launch `gate+up+SwiGLU` as soon as parts `0+1` finish reading while `down` still streams from NVMe, and launch `down` (or unsplit `q8_experts` when all 3 parts already landed) out-of-order as reads finish. Verified bit-for-bit against unsplit `q8_experts` (`test_q8_experts_gpu.hip`: 650 steps exact).
- **Early guess issue (`hip_ds4_ffn.c`, `test_membrane.c`):** queues next-layer speculative guesses right after `membrane_drop_stale()` (before `fwd_lane_experts()`) behind `INT_MAX`-priority demand reads so idle NVMe workers fill tail bubbles without changing deterministic cache residency (`test_early_guess_deterministic`).
- **Deterministic stall-time GPU lookahead (`hip_ds4_guess.c`, `hip_ds4_lane.c`, `hip_ds4_ffn.c`, `membrane.c`):** on streamed layers with `>= 16 MiB` of unguessed cold demand in `m->pool`, overlaps idle GPU stall cycles with a deterministic partial FFN (using pre-hold `m->pool`-resident experts only, zero SSD/wall-clock timing dependence) + read-only layer `l+1` attention + real layer `l+1` router (`L1->router`, avoiding double-norm scaling from `guess_router`), issuing top-4 refined guesses to `membrane_guess` at one fixed point - once the lookahead finishes, before the wave loop (never at a moment the GPU's pace picks; free, its kernels ahead of the waves' on the one stream). Raises 502 GB lossless cold-expert prefetch precision **`64.1% → 84.4–90.3%`** while cutting wasted NVMe prefetch reads by **~77%**.
- **A failed expert read refused, never waited on (`membrane.c`, `hip_ds4_lane.c`, `test_membrane.c`):** the wave loop checks for a unit neither in memory nor reading before it blocks, and `membrane_pump_wait` refuses with the cause when no read is left in flight (nothing would wake it) - a failed SSD read hung decode instead of failing closed (`test_pump_wait_failed`).

### Margin-Calibrated Deterministic Dynamic Verification on DS4 DSpark (`include/osmos/gpu/ops.h`, `kernels/ops_sample.hip`, `include/osmos/run/draft.h`, `include/osmos/ds4/forward.h`, `src/ds4/{ds4_draft_impl.h,hip_ds4_draft_make.c,hip_ds4_draft.c,hip_ds4_make.c}`, `src/run/{hip_engine_ds4.c,hip_engine.c}`, `tests/test_draft.c`, `tests/gpu/test_{argmax,engine_draft_all}_gpu.hip`)

- **Single-pass top-1 + margin kernel (`ops_argmax_add_margin`):** extracts both greedy argmax token and `top1 − top2` logit gap in one pass (zero extra DRAM reads, exact ties/NaN/`-inf` handling verified in `test_argmax_gpu.hip`).
- **Residency-parameterized cost-table pruning (`draft_margin_prob`, `draft_ds4_depth`, `OSMOS_TAKES_DRAFT_DEPTH`):** combines raw confidence logit `cval` and output-head margin (`p = sigmoid(0.6607·cval + 0.4208·min(margin, 12) − 0.8429)`, STBLarge Eq. 5.2) and stops drafting at the unimodal expected tokens-per-cost optimum (`DraftDepth`) when under heavy NVMe streaming (`resident_frac < 0.65`, interpolating `row` from `0.25 → 0.55` across `0.65 → 0.35`, leaving `<160 GB` near-resident/whole packs untouched on the fast-skip path with zero regression). Cuts **`−28.7 GB`** of cold SSD expert reads across the 8-turn lossless coding session while remaining 100% deterministic and 1-vs-4 lane bit-invariant (`test_engine_draft_all_gpu` extended to cover `osmos-evo-1214-s`). Controllable via `--no-draft-depth` / `"draft_depth": false`.
- **Ablated & dropped:** tested an optional `372 MiB` `Q4_0` DSpark output head copy on 502 GB lossless; clean idle-NVMe ablation showed stealing `372 MiB` (~20 expert cache slots) + logit perturbation cost `−0.23 tok/s` (`+2.9 s` wall) vs native `BF16`, so it was reverted cleanly.

### Documentation (`README.md`, `tools/docs/make_charts.py`, `docs/charts/*.png`)

- Added explicit **`## How it works`** section in [README.md](README.md) covering zero-copy unified memory & `OsmosLedger`, deterministic NVMe Membrane streaming (sub-expert split + stall-time GPU lookahead), streamed Engram tables, 0-ULP RDNA3 HIP kernels, batched speculative drafting with margin-calibrated dynamic verification, 1M paged/sparse KV, and two-process native serving.
- Added `ud-q2_k_xl-1214` and updated `ds1214-lossless` across README tables and light/dark charts.

### Benchmarks & Verification (AMD Strix Halo 128 GB, Gen4 PCIe NVMe, `performance` mode, 0 hash/token diffs)

- **502 GB 100% lossless DeepSeek-V4.1-Flash-1214 (`v0.31.2` vs `v0.31.0/0.31.1`, 8/8 steps 0-ULP bit-exact `drafted == plain` and vs `v0.31.1`):**
  - Stock `T=1.0` *(shipped default)*: `10.1 →` **`11.95 tok/s` (+18.3%)**, wall `241.3 →` **`213.3 s`** (`−28.0 s`), cold-guess precision **`90.3%`**.
  - Stock `T=0.6`: `12.05 →` **`12.28 tok/s`**, precision **`89.9%`**.
  - Stock greedy drafted: `12.5 →` **`13.59 tok/s` (+8.7%)**, wall `210.5 →` **`188.1 s`** (`−22.4 s`, plain `9.2 →` **`9.48 tok/s`**); thermally matched ablation (`58°C` NVMe start): `49.35 →` **`47.17 s`** decode (`11.65 →` **`12.19 tok/s`** aggregate, `15,252 →` **`13,727`** streamed picks, `−28.7 GB` SSD reads).
  - Opt-in `--q5k-dense` greedy: `14.6 →` **`15.24 tok/s` (+4.4%)**, wall `207.9 →` **`199.7 s`** (plain **`10.15 tok/s`**).
  - `decode_bench.py` (`ctx=32K`, `S=1/2/4/8`, 0 hash diffs): plain **`6.8 / 9.6 / 12.5 / 9.5 tok/s`** (+6.3% / +9.1% / **+17.9%** / +11.8%), drafted **`8.3 / 10.9 / 12.4 (12.9 clean) / 7.5 (8.8 clean) tok/s`** (`98.5%` / `97.7%` acceptance at `S=1/4`).
- **New `ud-q2_k_xl-1214` (`199.6 GB`, `2.89 bpw`, zero 1-bit + `203 GB` `MXFP8` Engram + DSpark, `18.9 GiB` GPU, 0 diffs):**
  - `session_bench.py --fast --plain`: **`26.1 tok/s`** sampled (`119.2 s`) · **`29.1 tok/s`** greedy (`109.7 s`, plain `13.6 tok/s`, 8/8 exact); opt-in `--q5k-dense`: **`32.1 tok/s`** sampled (`116.5 s`) · **`34.3 tok/s`** greedy (`104.2 s`, plain `15.5 tok/s`, 8/8 exact).
  - `decode_bench.py` (`ctx=32K`, `S=1/2/4/8`): plain **`11.9 / 18.3 / 27.6 / 33.5 tok/s`** · drafted **`16.2 / 23.8 / 31.1 / 27.4 tok/s`** (`29.7` clean; `87.8–95.9%` acceptance).
  - `agent_bench.py` (`4×8`, 32/32 turns): **`932.2 s`** wall (`p50` first `14.19 s`, done `104.43 s`).
  - `throughput_bench.py` (`S=1/2/4/8`, 32/32 bit-exact): drafted **`20.6 / 26.1 / 31.4 / 25.3 tok/s`** (`938.4 s` `S=8` wall) · plain **`12.7 / 17.7 / 23.4 / 22.8 tok/s`**.
  - Depth sweep (`4K→256K` plain): prefill `164* / 508 / 505 / 471 / 454 / 425 tok/s` · decode `8.5* / 11.0 / 11.8 / 11.1 / 10.4 / 10.5 tok/s`.
- **Cross-pack 0-ULP zero-regression checks (`v0.31.2` vs `v0.31.1`):** `osmos-evo-1214-s` (`session_bench` 8/8 exact `45.6` / `65.8 s` vs `45.8` / `66.1 s`; `decode_bench S=1,4` exact), `qwen4-35b-a3b` (`decode_bench S=1,4` exact), and `minicpm5` (`decode_bench S=1,4` exact) all passed with **0 hash diffs**.

## [0.31.1]: `osmos1.7b-q8` & `osmos1.7b-q4` (512K D-LSA + `Q4_0-QAT` DFlash2), 300+ tok/s single-stream decode, 0-ULP `Q4_0` kernel tuning, compact `attn_df16`, and lane-packed `attn_q35`

Replaces the single `256K` plain `osmos1.7b` (`v-r15`) pack with two new **`512K` D-LSA + `Q4_0-QAT` DFlash2** packs trained via recipe `v-r20 + EI2 + RL1` (`mrsirg97-rgb/osmos1.7b`): **`osmos1.7b-q4`** (`1.11 GB` `Q4_0-QAT` + `0.19 GB` `Q4_0-QAT` DFlash2, **`301.2 tok/s`** greedy / **`298.2 tok/s`** sampled single-stream coding session in **`5.4–5.7 s`**, **`722.8 tok/s`** `S=8` plain, `7.5 GiB` GPU) and **`osmos1.7b-q8`** (`1.85 GB` `Q8_0` + `0.19 GB` `Q4_0-QAT` DFlash2, **`243.6 tok/s`** greedy / **`234.9 tok/s`** sampled in **`6.1–6.2 s`**, **`609.5 tok/s`** `S=8` plain, `8.1 GiB` GPU; supports `--npu`). All kernel and runtime optimizations are strictly **0-ULP bit-exact** (`0` token diffs across streams and `drafted == plain`).

### New `osmos1.7b-q8` & `osmos1.7b-q4` Packs (`tools/install/packs.json`, `tools/install/test_install.py`)

- Replaced `osmos1.7b` (`v-r15`, `256K`, no drafter) with clean **`osmos1.7b-q8`** (`gpu_gib: 9`, `npu: "npu-lfm3"`, rig alias `osmos-1.7b-q8`) and **`osmos1.7b-q4`** (`gpu_gib: 8`, `npu: null`, rig alias `osmos-1.7b-q4`).
- Both packs ship with **`524,288` (`512K`) context**, freshly distilled 512K D-LSA maps (`osmos1.7b-lsa-maps.safetensors`), the shared `Q4_0-QAT` DFlash2 parallel block drafter (`osmos1.7b-dflash2-Q4_0-QAT.gguf`), `temperature: 0.1`, `top_k: 50`, and `preserve_thinking: true`, all SHA-256-pinned to `mrsirg97-rgb/osmos1.7b` commit `b2ffc31b`.
- **Upgrades from the old pack:** `osmos1.7b` and `vibes1.7b` stay pack aliases of `osmos1.7b-q8` (its `Q8_0` + `--npu` line), so `osmos-install --upgrade osmos1.7b` moves an install over; its rig row (`osmos1.7b`, with `vibes1.7b` / `vibes`) is replaced by `osmos1.7b-q8`'s, port and default model kept (`test_osmos17b_row_moves_to_q8`).

### Strictly 0-ULP `Q4_0` Decode & GEMM Kernel Acceleration (`kernels/{port,quant,quant_f16,mm,mv}.h`, `kernels/{mm,mv}.hip`, `tests/gpu/test_{quant,mv,model}_gpu.hip`)

- **Vectorized F16 & F32 `Q4_0` dequantizers (`port.h`, `quant.h`, `quant_f16.h`):** added `osmos_q4_dequant4_u32` (packed f16 `v_perm_b32`), `ld64_u` in `decode<kQ4_0>`, and `q4_0_pair_h` / `decode_h<kQ4_0>` / `decode_hn<kQ4_0, 2/4>` — exhaustively verified across all `65,536` f16 scales × `32` values (`2,097,152` values, **0-ULP exact** in `test_quant_gpu.hip`).
- **Tuned `Q4_0` WMMA GEMM (`mm.h`, `mm.hip`):** enabled `kRuns<kQ4_0>`, `Odd<kQ4_0> = Shape<64, 4, 4>`, `Tuned<kQ4_0> = Shape<128, 4, 8>` (`kMaxCt = 4`), `kGemm<kQ4_0>`, and `GEMM(kQ4_0)`.
- **Eliminated `Q4_0` `NT = 6..8` matvec register-pressure cliff (`mv.h`, `mv.hip`):** added RDNA3 VOPD `j`-outer `q`-inner interleaving to `mv::step` (`NT > 4 && U == 1`), overlapped raw `Q4_0` weight prefetch (`3` VGPRs/row) + VOPD interleaving in `mv::wide_body`, and tuned `mv.hip` `kQ4_0` dispatch across `NT = 1..8` (routing `NT = 7..8` tall matrices to `wide {4, NT}` — `-42%` on `15360×2048` at `NT=7` and `-10%` at `NT=8` — and wide/square `NT = 3..8` to `{2, 1}`, fixing `out 2048×2048` `29.5 → 19.5 us` at `NT=8`). Lifts `osmos1.7b-q4` `S=8` plain decode **`667.3 → 722.8 tok/s`** and single-stream drafted verify past **300 tok/s**.
- Decoupled `test_mv_gpu.hip` from `ds1017` presence so `osmos1.7b-Q4_0-QAT.gguf` and `Qwen4` shapes always run when present, and fixed `test_model_gpu.hip` to skip (`77`) when `ds1017` is absent (matching its skip contract).

### Generalized Compact `attn_df16`, `Q4_0` Drafter Tied Head, Deferred LFM3 Sync & Lane-Packed `attn_q35` (`include/osmos/gpu/{attn_core,quant,upload}.h`, `kernels/{attn_core,quant}.hip`, `kernels/{attn_g16_common,attn_core_draft_g16,attn_core_q35}.h`, `src/dflash/{dflash_impl.h,hip_dflash_mem.c}`, `src/mem/hip_upload.c`, `src/lfm3/{lfm3_impl.h,hip_lfm3_draft_make.c,hip_lfm3_draft.c,hip_lfm3_step.c}`, `tests/gpu/test_{attn_core_draft,quant}_gpu.hip`)

- **Generalized compact `attn_df16` (`attn_core.h`, `attn_core.hip`, `attn_g16_common.h`, `attn_core_draft_g16.h`, `src/dflash/`):** enabled `df_ring_f16` (F16 KV rings, WMMA attention, fused `q4x_df_k_rms_rope_ring_f16` seed, and fused `att_x16`) for non-causal DFlash2 (`!g->confidence && gr in 1..16`, unlocking `osmos1.7b`'s `G=4` non-causal drafter; Inkling-2-Mini's DFlash2 drafter (`G=4`, non-causal, not a shipped pack's) moves from the F32 ring with it - its drafts may change, never the tokens; shipped drafters unchanged: Qwen4's DFlash2 is causal `G=8`, MiniCPM5's DSpark `G=16`). Replaced 16-row padded partial storage with exact `g_heads`-row partials (`store_partial_g` / `merge_wave_g`) and dim-packed `fa_df16_merge_kernel` (`dp = 16 / g_heads`, 100% lane utilization), cutting `attn_df16` scratch **4×** (`19.17 → 4.79 MB`) and `S=8` attention latency **−38.5%** (`303.6 → 186.8 us/layer`). Added `G=4`/`G=6` non-causal + F32-refusal coverage to `test_attn_core_draft_gpu.hip` (`55/55` pass).
- **Drafter-only `Q4_0` tied head (`quant.hip`, `hip_upload.c`, `hip_lfm3_draft_make.c`, `hip_lfm3_draft.c`):** added `quant_pack_q4_0` GPU block quantizer and `gpu_q4_rows` chunked converter (`test_quant_gpu.hip`: refusals + bit-exact host-reference check across 128 blocks) to build a `147.5 MB` `Q4_0` drafter head (`f->df_head`) from `f->head` when DFlash2 is loaded, halving drafter LM-head latency (`1.37 → 0.68 ms`, `df_draft` `S=1` `2.34 → 1.79 ms`) while keeping target verification 100% `Q8_0` bit-exact. A speed-up only: where the GPU's room refuses it, the forward is still made and the drafter reads the `Q8_0` head (`test_lfm3_df_head_gpu.hip`). Its codes come from the f16 scale the decoder reads (ggml's layout; ggml's `quantize_row_q4_0` rounds from the F32 scale, so a code may differ).
- **Deferred LFM3 decode/verify sync (`hip_lfm3_step.c`):** defers `gpu_stream_wait` on decode/verify steps (`!read && honor_prompt && kept && prof.level == 0`) so `lfm3_step_runs` and `osmos_greedy` / `osmos_sample_batch` coalesce into a single stream wait.
- **Lane-packed `expf` in `attn_core_q35.h`:** for `G > 1` (`G ∈ {2, 4, 6, 8}`), packs all `2·G` uniform softmax `expf` inputs into lanes `0..2G-1` (1 `v_exp_f32` instead of `2·G`, **0-ULP exact** across 4.8M floats), cutting LSA sparse attention decode **−19% to −27%** (`−0.24 ms/step` at `n=8`) across both `osmos1.7b-q4` and `osmos1.7b-q8`.

### Benchmarks & Verification (AMD Strix Halo 128 GB, `performance` mode, 0 hash diffs)

- **Real coding session replay (`session_bench.py --fast --plain`, `ctx=512K`, 8/8 `drafted == plain` exact):**
  - **`osmos1.7b-q4`**: **`301.2 tok/s`** greedy (`5.4 s` wall, plain `153.4`, **1.96×**), **`298.2 tok/s`** sampled `T=0.1` (`5.7 s` wall), **`7.51 GiB`** GPU (`7,665 → 7,689 MiB`).
  - **`osmos1.7b-q8`**: **`243.6 tok/s`** greedy (`6.1 s` wall, plain `104.7`, **2.33×**), **`234.9 tok/s`** sampled `T=0.1` (`6.2 s` wall), **`8.14 GiB`** GPU (`8,315 → 8,339 MiB`).
- **Multi-stream decode (`decode_bench.py`, `ctx=32K`, `S=1/2/4/8`, 0 hash diffs):**
  - **`osmos1.7b-q4`**: plain **`162.9 / 304.4 / 551.0 / 722.8 tok/s`** (`719.0` clean), drafted **`168.2 / 303.4 / 455.2 / 525.5 tok/s`** (`496.2` clean).
  - **`osmos1.7b-q8`**: plain **`108.0 / 207.7 / 378.3 / 609.5 tok/s`** (`602.5` clean), drafted **`129.9 / 243.3 / 363.0 / 539.0 tok/s`** (`473.1` clean).
- **4×8 concurrent agents (`agent_bench.py --plain`, 32/32 bit-exact):** `osmos1.7b-q4` **`49.0 s`** drafted / **`48.5 s`** plain (`p50` first `0.21 s`, done `2.65 s`); `osmos1.7b-q8` **`55.1 s`** drafted / `56.5 s` plain (`p50` first `0.22 s`, done `3.75 s`).
- **Multi-conversation SSD-slot throughput (`throughput_bench.py`, `ctx=512K`, `S=1/2/4/8`, 32/32 bit-exact):**
  - `osmos1.7b-q4`: plain **`156.2 / 288.3 / 512.7 / 673.3 tok/s`** (`33.4 s` `S=8` wall), drafted **`154.2 / 261.6 / 395.6 / 480.9 tok/s`** (`41.2 s`).
  - `osmos1.7b-q8`: plain **`105.2 / 200.7 / 361.4 / 563.4 tok/s`** (`37.0 s` `S=8` wall), drafted **`115.5 / 196.3 / 303.9 / 474.0 tok/s`** (`41.5 s`).
- **512K context-depth sweep (`4K → 508K` plain) & 512K multi-needle recall (`515K` tokens, 10 planted + 1 unplanted):**
  - `osmos1.7b-q8`: prefill **`8,658 / 7,429 / 7,003 / 6,551 / 6,154 / 5,767 / 5,319 tok/s`** (`97.8 s` at 508K); plain decode **`105.9 / 102.6 / 102.1 / 101.3 / 99.3 / 96.9 / 91.9 tok/s`** (`−6.2%` 4K→128K); 503K multi-needle **`10/10 · 1/1`** (`reasoning_effort: "none"`, **`105.9 tok/s`**; `10/10` verbatim in `<think>`).
  - `osmos1.7b-q4`: prefill **`8,624 / 7,433 / 7,065 / 6,571 / 6,080 / 5,640 / 5,239 tok/s`** (`99.3 s` at 508K); plain decode **`157.4 / 150.4 / 149.8 / 147.1 / 142.7 / 137.2 / 127.5 tok/s`** (`−9.3%` 4K→128K); 503K multi-needle **`10/10`** verbatim in `<think>` (**`142.0 tok/s`**).
- **Cross-pack 0-ULP spot-checks:** `minicpm5` (`S=1,4`), `qwen4-35b-a3b` inline MTP (`S=1,4`), and `osmos35b --dflash2` (`S=1,4,8`) all passed with **0 hash diffs** and zero regressions.

## [0.31.0]: 502 GB 100% lossless DeepSeek-V4.1-Flash-1214 on Strix Halo, 0-ULP MXFP4/MXFP8 kernels, bounded split speculative prefetch, and wave-as-ready expert streaming

Runs **502 GB 100% bit-exact lossless DeepSeek-V4.1-Flash-1214** (all 40 layers and all 384 routed experts in native `MXFP4`, native `MXFP8` dense matrices, `BF16` embeddings/output head, `F32` norms/routers, plus the shared 203 GB lossless `MXFP8` Engram — zero weight quantization, zero pruning) locally on a single **128 GB AMD Strix Halo** at **12.1–12.5 tok/s** drafted decode (**12.05 tok/s** sampled `T=0.6`, **14.6 tok/s** with opt-in `--q5k-dense`), **529–545 tok/s** prompt prefill, and **+90.7%** over `v0.30.3` (`guess=ON`) / **+28.8%** over `v0.30.3` (`guess=OFF`). The underlying `MXFP4`/`MXFP8` kernel acceleration, deterministic bounded split prefetch with cancellation, `1 MiB` split decode pins, wave-as-ready cold expert launches, and streaming-aware DSpark draft cutoff benefit the whole engine at strict **0-ULP bit-exactness** (`0` hash diffs vs `v0.30.3` across every tested pack): **`inkling-2-mini`** jumps **81.5 → 90.9 tok/s** sampled (`28.0 → 23.3 s` wall), **`osmos-evo-1214-s`** gains **+3.9%** at `S=8` drafted (`66.3 → 68.9 tok/s`), **`osmos-evo-1214-s --q5k-dense`** reaches **48.1 tok/s** greedy (`62.0 s`), and **`ud-iq1_m-1214`** improves to **42.8 tok/s** greedy (`−3.1 s` wall) / **39.1 tok/s** sampled / **65.1 tok/s** at `S=8` drafted.

### Standalone Bit-Exact Lossless DeepSeek-V4.1-Flash Converter (`tools/convert/ds4_lossless_gguf.py`, `tools/convert/test_ds4_lossless_gguf.py`)

- **Bit-exact repack from official safetensors:** streams `deepseek-ai/DeepSeek-V4.1-Flash-1214` safetensors (remote parallel HTTPS Range or `--local` mirror) into standalone GGUF shards (`1` dense/metadata shard + `N` expert shards, `299 GB` total; pair with the shared `203 GB` lossless `MXFP8` Engram via `--engram`):
  - `40 × 384` routed experts repacked bit-for-bit into native `MXFP4` (`E2M1` nibbles + `E8M0/32` scale, zero rounding).
  - FP8 dense matrices (`attn_kv`, `attn_q_a`, `attn_q_b`, `attn_output_a`, `attn_output_b`, `ffn_{gate,up,down}_shexp`, `engram_kv`, `indexer.attn_q_b`) repacked bit-for-bit from `F8_E4M3 + 32×32 E8M0` into `MXFP8` (`33 B / 32` values).
  - `token_embd.weight` and `output.weight` preserved in native `BF16`; metadata and already-lossless `F32`/`BF16` small tensors copied from a base GGUF header, failing closed on any unreplaced quantized tensor.
- **Zero-config serving on Strix Halo 128 GB:** auto-fits (`109.85 GiB` pool with `1.37 GiB` GPU headroom and `8.00 GiB` RAM kept free), reports `"quantization": "MXFP4+MXFP8+BF16+F32"` on `GET /v1/models`, pairs with the existing `IQ2_XS` DSpark drafter, and supports the opt-in `4.25 GB` `--q5k-dense` overlay (`−2.5 GiB` GPU memory, lossless `MXFP4` experts + `Q5_K` dense).
- **Offline & no login:** the public repo needs no token (`hf auth token` optional: no `hf` CLI or no login sends requests without one), and `--local` reads the safetensors headers from its own index and shards - no network when the files are local.
- **Unit tests (`test_ds4_lossless_gguf.py`):** bit-exact verification of `repack_mxfp4` and `repack_mxfp8` against reference decoders, invalid-shape rejection, and fail-closed refusal of unreplaced quantized tensors.

### Strictly 0-ULP `MXFP4` & `MXFP8` Prefill and Decode Kernel Acceleration (`kernels/{quant,q8_codes,quant_f16,mm}.h`, `kernels/mm.hip`, `tests/gpu/test_{quant,decode_run,mm}_gpu.hip`)

- **Exact branchless E8M0 scaling & unaligned loads (`quant.h`, `q8_codes.h`):** replaced `ldexpf()` with exact branchless IEEE-754 E8M0 bit-shifts (`e8m0_m128` for `MXFP4` and `e8m0_m127` for `MXFP8`, bit-exact across all `256` scale codes including subnormals `e=0`/`e=1`) and `__builtin_memcpy` `ld32_u`/`ld64_u` helpers.
- **Vectorized F16 dequantizers, tiled GEMM & software-pipelined `MXFP8` decode (`quant_f16.h`, `mm.h`, `mm.hip`):**
  - Added `decode_h<kMXFP4>`, `decode_hn<kMXFP4>`, `decode_hn<kMXFP8>`, and `mxfp8_decode_raw<N>` (single OR'd NaN check with `noinline` `mxfp8_decode_slow` slow path).
  - Enabled `kRuns<kMXFP4>`, `kRuns<kMXFP8>`, `GroupPlan<kMXFP4>::kGemm`, `kGemm<kMXFP8>`, `mm_gemm(kMXFP8)`, and `MM_GROUP_SWIGLU_TYPES(kMXFP4)`.
  - Added `CT == 1` fragment streaming and in-place software-pipelined slab prefetching (`CT == 1 && T == kMXFP8 && SL == 64`, 0 extra VGPRs) for `MXFP8` decode.
- **Microbenchmark (gfx1151, 40-layer cold-DRAM `MXFP8` dense `7.01 GB`):** `n=5` (drafted verify) **`68.14 → 37.55 ms` (+81.5%, `186.6 GB/s`)**; `n=1` (plain decode) **`60.53 → 37.35 ms` (+62.1%, `187.6 GB/s`)**; `MXFP4` `q8_experts` reaches **`204–215 GB/s`** (~98% LPDDR5X bandwidth ceiling).
- **Exhaustive 0-ULP GPU verification:** added exhaustive `MXFP4` + `MXFP8` F32/F16 checks across all `256` E8M0 scales × all codes (`42.8M` total values in `test_quant_gpu.hip`), `MXFP4`/`MXFP8` `1M`-block coverage in `test_decode_run_gpu.hip`, and `MXFP8`/`MXFP4` `mm_group_swiglu` + `mm_run` tests in `test_mm_gpu.hip`.

### Deterministic Bounded Split Speculative Prefetch, `1 MiB` Split Decode Pins & Wave-as-Ready Cold Expert Launches (`include/osmos/mem/{fetchq,reads,membrane}.h`, `src/mem/{fetchq,reads,membrane,pool}.c`, `src/ds4/hip_ds4_{ffn,guess,lane,resident}.c`, `src/run/hip_engine_ds4.c`, `tests/test_{fetchq,reads,membrane}.c`)

- **Deterministic decode-guess cancellation & promotion (`fetchq.c`, `reads.c`, `membrane.c`, `pool.c`):**
  - Added `fetchq_drop_before(q, cutoff_need, on_partial, partial_arg)` to drop both unstarted and partially in-flight stale ahead reads (`0 < need <= cutoff_need`, marking `u->bad = true` and capturing unit state before `atomic_fetch_sub(&u->left, 1)` for zero UAF) and consumer-thread `reads_cancelled()` tracking.
  - Decode guesses (`membrane_guess`) target `m->stream` exclusively (wrong guesses never evict warm pool experts) and are tracked in `guess_u`. Prompt read-ahead (`membrane_ahead` on `passing` visits across all 5 streaming families) is completely untouched.
  - Non-blocking `membrane_drop_stale` (right after `membrane_hold`, before `fwd_lane_experts`) cancels unstarted wrong-guess chunks and drops already-finished wrong guesses immediately; `membrane_commit` (after expert waits and before `fwd_guess_want`) drains any remaining partially in-flight wrong guesses so **every unneeded guess ends `POOL_COLD` in `m->stream` regardless of SSD timing**, promotes held decode-guess hits into `m->pool` in **exact `membrane_hold` order**, and `end_holds` releases `m->pool` holds in hold order while dropping duplicate `m->stream` copies. Added deterministic unit-index tie-breaking (`c < last`) in `pool.c`'s `furthest()` so neither `m->pool` nor `m->stream` cache contents depend on reader completion order (`test_guess_deterministic` proves bit-identical residency across 32 visits between 1-reader bounded immediate vs 8-reader unbounded settled runs).
  - The guess cleanup cancels decode guesses' reads alone: `fetchq_drop_before` / `reads_drop_before` take a `may_drop` predicate (the membrane's `guess_u`), so a prompt's read ahead still queued when decode begins is read through rather than cancelled - else which units the stream held at the prompt → decode boundary depended on SSD timing (`test_ahead_not_guess`, failing 3/3 before the fix).
- **Bounded `6 MiB` split decode prefetch & `1 MiB` split decode pins (`reads.c`, `hip_engine_ds4.c`):** `reads` splits both demand pins and speculative ahead reads into `1 MiB` (`FETCHQ_CHUNK`) jobs whenever `r->ahead_limit > 0` (leaving unbounded prompt passes whole-part). `hip_engine_ds4.c` bounds decode `ahead_bytes` to `6 MiB` (6 of 12 workers saturate Gen4 NVMe on 1 MiB split guesses while 6 remain free for zero-head-of-line demand starts, lifting to `0` during prompt passes).
- **Demand-first guessing (`hip_ds4_ffn.c`, `hip_ds4_guess.c`, `hip_ds4_resident.c`):**
  - Demand-first FFN ordering (`membrane_hold` → `membrane_drop_stale` → `fwd_lane_experts` → `membrane_commit` → `fwd_guess_want`), `ffn_norm`-rescaled `BF16` `guess_router`, rank-major top-4 (`FWD_GUESS_DECODE_K = 4`) queuing, and `!f->reading` guard in `small()` fixing short multi-turn prompt delta over-queuing.
  - Turns `ds1214-lossless` `guess=ON` from `6.36 tok/s` (`−32.5%` regression on `v0.30.3`) into **`12.13 tok/s`** (`+90.7%` vs `v0.30.3` ON, `+28.8%` vs `v0.30.3` OFF, `+3.7%` over `v0.31.0` OFF; `6,376 / 10,044` deterministic guess hits). Quantized ~90%-resident packs retain `"no_guess": true` in `packs.json`.
- **Wave-as-ready cold expert launches (`hip_ds4_lane.c`):** orders fused Q8 cold experts ready-first (`cnt`) → `membrane_in_stream` (promoted guesses finishing first) → remaining pool cold holds, launching each ready wave immediately on GPU while subsequent cold experts stream from NVMe (`+9.1%` on cold 4-turn lossless decode alone).

### Streaming-Aware DSpark Draft Cutoff (`include/osmos/run/{draft,engine}.h`, `include/osmos/{ds4,hy4,ink2,mc5,q4x}/forward.h`, `src/{ds4,hy4,ink2,mc5,q4x}/hip_*_make.c`, `src/run/hip_engine*.c`, `tools/serve/{serve.h,main.c,round_plan.c}`, `tests/test_draft.c`)

- Exported `membrane_resident_frac()` and `OsmosStats.resident_frac` across all five model families (`ds4`, `ink2`, `q4x`, `hy4`, `mc5`).
- Added `DRAFT_HEAVY_STREAM_FRAC = 0.50f` and `DRAFT_HEAVY_STREAM_CUM_MIN = 0.45f` in `draft_lane_cum_min()`: when `!whole && resident_frac < 0.50f`, raises the `S=1` cumulative acceptance cutoff floor to `0.45f` so heavily-streamed models avoid low-probability speculative positions whose cold expert reads cost more than a rejected token saves (zero change on all-resident or high-residency packs).

### Benchmarks & Verification (AMD Strix Halo 128 GB, `performance` mode, 0 hash diffs)

- **502 GB 100% lossless DeepSeek-V4.1-Flash-1214 (`rig-resume-oneshot.v2`, 8 turns × 256 tok, NVMe cooled `≤58°C`, 0-ULP exact vs `v0.30.3`):**
  - `v0.30.3` drafted (`guess=ON` / `guess=OFF`): `6.36` / `9.42 tok/s`, prefill `469.6` / `512.3 tok/s`.
  - `v0.31.0` plain (`guess=ON`): **`8.30 tok/s`**, prefill **`544.8 tok/s`** (`163.3` cold 6,117t T1).
  - `v0.31.0` drafted (`guess=OFF`): **`11.70 tok/s`** (**`+24.2%`** vs `v0.30.3` OFF), prefill **`532.3 tok/s`**.
  - **`v0.31.0` drafted (default, `guess=ON`, deterministic)**: **`12.13 tok/s`** (**`+90.7%`** vs `v0.30.3` ON / **`+28.8%`** vs OFF), prefill **`528.9 tok/s`** (`162.3` T1), `6,376 / 10,044` deterministic guess hits (`waits 128.5 s`).
  - **`v0.31.0` sampled (`T=0.6, p=0.95`, `guess=ON`)**: **`12.05 tok/s`** (`665 tok`), prefill `493.4 tok/s`, `5,951 / 11,285` guess hits.
- **Multi-stream decode (`decode_bench.py`, `ctx=32K`, `S=1/2/4/8`, head-to-head vs `v0.30.3`, 0 hash diffs):**
  - `osmos-evo-1214-s --q5k-dense`: plain `19.0 / 31.9 / 48.9 / 64.6 tok/s`, drafted **`30.3 / 42.8 / 53.6 / 70.3 tok/s`** (vs `30.0 / 42.7 / 53.3 / 70.2`).
  - `osmos-evo-1214-s`: plain `17.5 / 29.6 / 46.3 / 62.1 tok/s`, drafted **`25.8 / 38.8 / 51.7 / 68.9 tok/s`** (**`+3.9%`** at `S=8` vs `66.3`).
  - `ud-iq1_m-1214`: plain **`16.7 / 27.9 / 43.7 / 60.8 tok/s`** (vs `16.7 / 27.7 / 43.6 / 60.2`), drafted **`27.6 / 39.2 / 48.8 / 65.1 tok/s`** (vs `27.6 / 38.7 / 48.3 / 64.3`).
  - **`ds1214-lossless` (`guess=ON`)**: plain **`6.4 / 8.8 / 10.6 / 8.5 tok/s`**, drafted **`7.8 / 9.2 / 11.8 / 8.3 tok/s`** (`74.3% / 81.2% / 90.2% / 88.5%` acc; peaks at `S=4`).
  - `inkling-2-mini` (`ctx=32K`, `MXFP8` L20–23): plain `29.8 / 44.4 / 62.9 / 87.2 →` **`30.0 / 44.6 / 63.3 / 87.9 tok/s`**, drafted `36.2 / 53.6 / 77.3 / 101.5 →` **`36.4 / 53.9 / 77.7 / 102.0 tok/s`**.
  - All-resident spot checks (`osmos35b`, `qwen4-35b-a3b-q4`, `osmos1.7b`): **0 hash diffs**, zero regressions (`osmos35b` drafted `73.1 → 74.5` S=1 / `227.3 → 228.1` S=8; `qwen4-q4` drafted `79.6 → 80.6` S=1 / `202.2 → 203.0` S=8).
- **Real coding session replay (`session_bench.py --fast --plain`, 8/8 drafted == plain exact on every pack):**
  - **`inkling-2-mini`**: **`90.9`** sampled / **`91.0`** greedy (`23.3 s` wall, vs `81.5 / 87.4` & `28.0 s`, **`+11.5%`** sampled / **`−4.7 s`**) / **`29.6`** plain (`34.7 s`), `28.0 GiB`.
  - `osmos-evo-1214-s --q5k-dense`: **`48.1`** greedy (`62.0 s`, vs `47.6 / 63.0 s`) / `36.3` sampled (`65.0 s`) / **`19.7`** plain (`83.4 s`), `17.3 GiB`.
  - `osmos-evo-1214-s`: **`46.0`** greedy (`65.9 s`, vs `45.7 / 67.7 s`) / **`38.2`** sampled (`69.8 s`) / **`18.0`** plain (`87.6 s`), `18.1 GiB`.
  - `ud-iq1_m-1214`: **`42.8`** greedy (`66.3 s`, **`−3.1 s`** vs `69.4 s`) / **`39.1`** sampled (`74.4 s`, vs `38.3`) / **`17.5`** plain (`92.9 s`), `17.9 GiB` (`--q5k-dense`: **`44.4`** greedy `63.4 s`, `17.3 GiB`).
  - **`ds1214-lossless` (502 GB 100% lossless, `guess=ON`)**: **`12.5`** greedy (`210.5 s`) / **`10.1`** sampled `T=1.0` (`241.3 s`) / **`9.2`** plain (`220.0 s`), **`22.7 GiB`** GPU; with opt-in `--q5k-dense`: **`14.6`** greedy (`207.9 s`, **`20.2 GiB`** GPU, `−2.5 GiB`).
- **Docs & tests:** clarified `--q5k-dense` pack recommendations and added `ds1214-lossless` converter + benchmark rows in `README.md`, regenerated `docs/charts/{multi_stream_scaling,session_speed}-{light,dark}.png`, fixed missing `@unittest.skipUnless` on `ApiShutdownLoading` (`tests/api/test_api.py`), decoupled synthetic `test_mm_gpu` checks from `ds1017` presence, wired `test_ds4_lossless_gguf.py` into `.github/workflows/ci.yml`, and added unit + GPU coverage across `test_fetchq.c`, `test_reads.c`, `test_membrane.c`, `test_draft.c`, `test_ds4_lossless_gguf.py`, `test_quant_gpu.hip`, `test_decode_run_gpu.hip`, and `test_mm_gpu.hip`. Passed `make tests`, `make asan` (ASan+UBSan+LSan), `make tsan` (TSan), `make api-test` (235 tests), Python suites (`114/114` + `test_dflash2_gguf.py`), `gpu-build`, and GPU suites (`test_quant_gpu` 42.8M values including exhaustive `MXFP4` 16,384 + `MXFP8` 65,536 F32/F16, `test_decode_run_gpu`, `test_mm_gpu`, `test_q8_experts_gpu` 650 steps, `test_qtype_gpu`, `test_ds4_safety_gpu`, `test_ink2_safety_gpu`, and `test_engine_ledger_gpu` 0 byte leaks across all installed packs).

## [0.30.3]: External `--engram` on DeepSeek (zero split-stamping) and lazy `--vision` GPU upload

Eliminates split-stamping and 203 GB ext4 double-copying across all 10 DeepSeek packs by supporting external `--engram` on `ds4` (100% backward-compatible with existing stamped shard-`N`-of-`N` installs and `.hf` caches), and defers `--vision` GPU weight/scratch/pinned upload (`1.09 GiB` in ledger, `~1,207 MiB` DRM GPU memory on Qwen4 `mmproj-BF16.gguf`) until the first valid image request — strictly **0-ULP bit-exact** across both features.

### External `--engram` on DeepSeek (`ds4`) & Unified Split Opening (`include/osmos/model/gguf.h`, `src/model/{gguf,weights_geo,weights,quant_report}.c`, `src/ds4/hip_ds4_engram.c`, `src/run/hip_engine_{ds4,q4x}.c`, `tools/api/models.c`, `tools/install/packs.json`)

- **Problem:** DeepSeek-V4.1 packs (`osmos-evo-1214[-s]`, `ud-iq1_m-1214`, `osmos-evo-1017[-fast]`, `ud-*`, `gsq-rco-coder*`) required stamping the shared 203 GB MXFP8 Engram GGUF as the final split shard (`[5, 5]` or `[6, 6]`), forcing a full 203 GB copy on ext4 whenever a 5-shard pack and a 6-shard pack shared one Engram file.
- **Unified split opening (`gguf_open_model`):** added `gguf_open_model(path, skip_missing_last, err)` which skips *only* the final shard (`i == count - 1`) when absent with `ENOENT` (an external `--engram` was supplied); missing middle shards and existing corrupt/unreadable final shards still fail closed. Unified `hip_engine_ds4.c`, `hip_engine_q4x.c`, and `tools/api/models.c` onto `gguf_header(engram, err)` + `gguf_open_model(model, engram != NULL, err)`, accepting single-file Engram GGUFs regardless of split stamp (`[1, 1]`, `[5, 5]`, `[6, 6]`, or unstamped) and deleting the old `count <= 2` fallbacks.
- **DeepSeek weights & streaming:** allowed `file != NULL` in `ple_engram()`; `weights.c` binds and slices `per_layer_token_embd.weight` from `w->engram` when `geo.engram_own && w->engram` (validating dims/type/bytes, refusing extra tensors via `all_taken`, shadowing `w->model`'s copy if present, and refusing ambiguous `--engram` + `--overlay` double overrides in both `weights.c` and `quant_report.c`); `fwd_engram_fd()` opens `w->engram->paths[0]` with `O_RDONLY | O_CLOEXEC`.
- **Installer catalog (`packs.json`):** migrated all 10 DeepSeek packs from `"table": {"file", "slot"}` to `"table": null, "engram": "..."` while keeping `"stamp"` on `engram-mxfp8` and `engram-1214-mxfp8` so existing pre-stamped `.hf` caches verify via `stamp.canonical_sha256` with zero re-download and zero copying across mixed 5-shard and 6-shard installs on ext4.
- **Stale stamped-slot cleanup (`tools/install/layout.py`):** laying a DeepSeek pack out again over a 0.30.0–0.30.2 folder drops the stamped Engram link left in its last shard slot (e.g. `…-00005-of-00005.gguf`, which the engine would still open beside `--engram`), and removes its copy under `<models>/engram/` (up to 203 GB on ext4) once no pack links it. Both are kept while a frozen `osmos.<ver>.json` in the folder has no `engram` (a rig row on an older version still reads the slot); a regular file in the slot is never touched (`test_ds4_external_engram_drops_stale_table`).

### Lazy `--vision` GPU Upload (`include/osmos/vision/vision.h`, `src/vision/hip_vision.c`, `tools/serve/{serve.h,vision.c,main.c,build.c}`)

- **API & anti-TOCTOU validation:** added `OsmosVisionOpts.lazy`, `osmos_vision_bytes(const OsmosVision *)`, and `osmos_vision_loaded(const OsmosVision *)`. At `osmos_vision_create(..., lazy=true)`, validates `mmproj` metadata/tensors/shapes eagerly, opens `O_RDONLY | O_CLOEXEC` file descriptor(s) to prevent TOCTOU swaps, and computes the exact materialized footprint (`calc_bytes` sharing `scratch_plan` + `GPU_BUFS_PAD`, matching `ledger_taken` to the byte: `1,170,755,988 B` / `1.09 GiB` on Qwen4 `mmproj-BF16.gguf`) at **0 GPU bytes**.
- **Deferred upload & atomic rollback:** `osmos_vision_encode()` decodes, computes `qwen3vl_smart_resize`, checks `resized_fits`, and resizes on CPU *before* `ensure_loaded()` so unsupported/corrupt/oversized images allocate **0 GPU bytes**; `ensure_loaded()` atomically rolls back (`unmaterialize`) on GPU OOM/error leaving 0 ledger bytes held and `ready == false`, and releases fds + `Mmproj` metadata once resident.
- **Headroom accounting (`osmos-serve`):** `images_encoder()` creates the encoder with `lazy = true` and returns `osmos_vision_bytes(v)`; `main.c` and `build.c` reserve `sv.vision_reserve` in `o.fill` (`sv.ram_kept + enc_reserve`) and `open_slots()` so `budget=auto` streaming builds and slot sizing preserve exact headroom for a late first image while saving `~1.09–1.2 GiB` GPU memory during text-only sessions. Logs `NOTE vision: ... lazy (%.2f GiB on first image)` at startup and `NOTE vision: encoder loaded on first image (%.2f GiB in its ledger, %.0f ms)` once on the first valid image.

### Verification (AMD Strix Halo 128 GB, 0-ULP bit-exact)

- **Lazy `--vision` live A/B (`qwen4-35b-a3b` + `mmproj-BF16.gguf`, `v0.30.3` vs `v0.30.2`):**
  - Startup GPU delta `8,923 → 7,716 MiB` (**`−1,207 MiB`** before first image; `1.09 GiB` exact in vision ledger), boot `5,626 → 5,477 ms` (**`−149 ms`**).
  - Text-only turn and refused WebP image leave GPU usage unchanged (`7,749 MiB`, 0 bytes uploaded); first valid PNG loads once in **`121 ms`** (`8,954 MiB`), second PNG reuses resident weights without reload; **0-ULP bit-exact** tokens on both text and vision turns.
- **DS4 external `--engram` live E2E (`osmos-evo-1214-s` + `--q5k-dense`):**
  - 4-of-5 weight shards (no shard 5) + original `[6, 6]`-stamped Engram passed `osmos-api --check`, reported `Q5_K` + `engram: {quantization: "MXFP8", bpw: 8.25}` on `GET /v1/models`, and matched the `v0.30.2` stamped `[5, 5]` baseline **0-ULP bit-exact** across `decode_bench.py` (`S=1/2` plain `18.7 / 31.9` & drafted `27.3 / 43.6 tok/s`, identical `85/149` & `144/194` draft acceptance).
  - Legacy `v0.30.2` stamped 5-of-5 install (`osmos-evo-1214-s/osmos.json`) verified compatible via `osmos-api --check`.
- **Unit, sanitizer & GPU suites:** added `test_open_model_split` (`tests/test_gguf.c`), `test_ple_external_engram` (`tests/test_weights.c`), external `[6, 6]` Engram quant-report test (`tests/test_quant_report.c`), ext4 zero-copy + pre-stamped cache tests (`tools/install/test_install.py`), and `lazy_case` (`tests/gpu/test_vision_gpu.hip`: 0-byte create/bad-image, exact `1,170,755,988 B` match, 0-ULP vs eager, atomic OOM rollback). Passed `make tests`, `make asan` (ASan+UBSan+LSan), `make tsan` (TSan), `make api-test` (235 tests), `test_install.py` + `test_drive.py` (110 tests), `test_vision_gpu`, `test_ds4_safety_gpu`, `test_q4x_safety_gpu`, and `test_engine_ledger_gpu` (0 byte leaks across all installed packs).

## [0.30.2]: Opt-in DeepSeek-1214 `--q5k-dense` overlay, Unsloth `ud-iq1_m-1214` pack, and 0-ULP `kQ5_KR` GEMM/SwiGLU acceleration

Ships a 4.25 GB opt-in `--q5k-dense` `Q5_K` dense overlay that works across all three DeepSeek-V4.1-Flash-1214 packs (`−0.8 GiB` VRAM, `+7–10%` tiled decode, **156/164 (95.1%)** HumanEval-164 and **98/100 (98.0%)** GSM8K-100 on `osmos-evo-1214-s`), adds Unsloth's official **`ud-iq1_m-1214`** pack (**159/164 (97.0%)** HumanEval-164, #1 across all packs), and accelerates `kQ5_KR` / `kQ5_K` prompt GEMM and fused SwiGLU by **+10–66%** at strict **0-ULP bit-exactness** — eliminating the `--q5k-dense` prefill drag and cutting `4×8` agent wall time by **22.8 s** with **0 hash diffs** across all installed model families.

### Opt-in DeepSeek-V4.1-Flash-1214 `--q5k-dense` Overlay (`tools/install/{packs.json,manifest.py,layout.py,osmos_install.py,test_install.py}`)

- **Pinned overlay (`evo-1214-dense-q5k`):** `mrsirg97-rgb/osmos-evo-1214` @`b10d2d0c` `patches/DeepSeek-V4.1-Flash-1214-dense-Q5_K.gguf` (`4,253,301,856` bytes / `4.25 GB`, SHA-256 `1b73ab35...`) — 240 dense tensors across all 40 layers (`attn_kv`, `attn_output_a`, `attn_output_b`, `attn_q_a`, `attn_q_b`), `output.weight`, and L27–39 shared experts (`ffn_{gate,up,down}_shexp`) in `Q5_K` (tiled into `Q5_KR` on load).
- **Installer support (`--q5k-dense`):** wired into `osmos.json` `"overlay"` across **all three** DeepSeek-V4.1-Flash-1214 packs (`osmos-evo-1214-s`, `ud-iq1_m-1214`, `osmos-evo-1214`) with zero base-shard mutation and zero extra shard copies; fails closed if combined with `--abliterated` or requested on a pack without `dense_q5k` (`test_q5k_dense_overlay`).
- **Quality vs stock `Q8_0`/`Q6_K` dense:** `osmos-evo-1214` self-KL `0.01695` (`wiki10k`, top-1 `96.70%`, `ppl 2.0272 → 2.0302`) / `0.00959 ± 0.00012` (`rig_hold0..3`, top-1 `96.02%`); `osmos-evo-1214-s --q5k-dense` `wiki10k` ΔKLD `+0.00170 ± 0.00179` (< 1 SE) / `rig_hold0..3` ΔKLD `+0.00360`, **HumanEval-164 `156/164 (95.1%)`** (156/156 finished passed, 8 cut; +5 over stock `151/164`), **GSM8K-100 `98/100 (98.0%)`** (100/100 finished).

### New Pack: Unsloth `ud-iq1_m-1214` (`tools/install/packs.json`, `tools/install/test_install.py`)

- **Pinned pack (`ud-iq1_m-1214`, 24 total packs):** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` @`d84dcdef` (`UD-IQ1_M` weight shards `1..4`, `139.81 GB` total: `IQ1_S`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S` routed experts, zero `IQ1_M` tensors, `gpu_gib: 28`, 1M context, `rig` id `deepseek-1214-ud-m`, aliases `ds1214-m`, `ds1214-ud-m`).
- **Shared assets:** reuses the shared `202.8 GB` MXFP8 Engram at `[5, 5]`, `IQ2_XS` DSpark drafter, `picks-evo-1214`, XDNA 2 NPU support, and opt-in `--q5k-dense`.
- **Quality:** `wiki10k` KLD `0.22735 ± 0.00635` (top-1 `89.06%`, `ppl 2.1006` vs `osmos-evo-1214` `2.0272`), `rig_hold0..3` KLD `0.05662 ± 0.00074` (top-1 `91.10%`; with `--q5k-dense`: `0.05927`, `90.77%`), **HumanEval-164 `159/164 (97.0%)`** (159/159 finished passed, 5 cut — #1 across all packs), **GSM8K-100 `97/100 (97.0%)`** (100/100 finished).

### Strictly 0-ULP `kQ5_KR` / `kQ5_K` Prompt GEMM & Fused SwiGLU Acceleration (`kernels/quant_f16.h`, `kernels/mm.h`, `tests/gpu/test_mm_gpu.hip`)

- **Root cause:** `kQ5_KR` lacked specialized `decode_h` / `decode_hn` helpers, was excluded from `kRuns`, staged only `SP = 2` (`NR = 2`) in `gemm_body`, and staged `SP = 1` (`NR = 1`) in `gemm_swiglu_kernel` — incurring `2×` barriers and uncoalesced tile loads on every `Q5_KR` attention and shared-expert prompt projection.
- **Fix (0-ULP bit-exact, 0 extra VRAM):**
  - Added `decode_h<kQ5_KR>` (exact F32 `__fmaf_rn(d, (float)q, ndm)` + `osmos_keep`, 32-bit `qs` & 8-bit `qh` loads) and vectorized `decode_hn<kQ5_KR, 2/4>` (`N=4` loads `dd`/`sm` once per 32-value sub-block with coalesced 64-bit `qs` & 16-bit `qh` loads).
  - Enabled `kRuns<kQ5_KR>`, generalized `gemm_stage_slabs<T, S>()` and `stage_len` to `SP = 4` (`128 / SL`) for `kQ5_KR` and `kQ5_K` (leaving `kQ4_K` at `SP = 2` and `SL >= 64` at `SP = 1`), and enabled `SP = 4` (`NR = 4`, `4×` fewer barriers) in `gemm_swiglu_kernel` for `SL == 32 && kRuns<T>` — unlocking `NR = 4`, `RUNS = 1`, and 100% coalesced 16-row tile loads with zero occupancy penalty.
  - Added `q5kr_case()` to `tests/gpu/test_mm_gpu.hip` checking `mm_run(QUANT_Q5_KR)` and `mm_tokens_swiglu_x16(QUANT_Q5_KR)` bit-exact against `QTYPE_Q5_K` across `cols ∈ {256, 768, 1280, 2048}` (all `SP = 4` remainder tails) and `n = 1..257`.
- **Microbenchmark (gfx1151, `n=2048` except `output_head` `n=512`):** `attn_out_b` (`5120×8192`) `8,340 → 5,023 µs` (**+66.0%**, `34.2 TF`), `attn_out_a` (`4096×8192`) `6,346 → 4,147 µs` (**+53.0%**, `33.1 TF`), `shexp_down` (`5120×2048`) `1,476 → 1,277 µs` (**+15.6%**, beats `Q6_K`), `output_head` (`129280×5120`) `20.06 → 17.45 ms` (**+15.0%**, `38.9 TF`), `attn_q_a` (`1280×5120`) `878 → 780 µs` (**+12.6%**), `attn_q_b` (`32768×1280`) `5,961 → 5,440 µs` (**+9.6%**, beats `Q6_K`; `n=1` decode `103.9 → 90.5 µs` **+14.8%**), fused `shexp_g+u` (`2048×5120`) `2,815 → 2,546 µs` (**+10.6%**; `n=512` **+14.3%**).

### Benchmarks & Verification (AMD Strix Halo 128 GB, `performance` mode, 0 hash diffs)

- **Context-depth prefill (`0 → D`, `4K / 16K / 32K / 64K / 128K / 256K`) & plain decode (`4K → 128K`, `256K`):**
  - `osmos-evo-1214-s --q5k-dense`: prefill `183* /` **`464 / 595 / 652 / 637 / 571 tok/s`** (matches stock `Q8_0`/`Q6_K`); plain decode **`18.2 / 17.2 / 17.9 / 18.2 / 18.2`** (`−0.3%` 4K→128K, **`17.0`** @ 256K; **+9.6–10.0%** vs stock).
  - `ud-iq1_m-1214`: prefill `172* /` **`398 / 537 / 651 / 636 / 557 tok/s`**; plain decode **`15.1 / 15.6 / 16.4 / 16.0 / 15.6`** (`13.2` @ 256K).
  - `osmos-evo-1214 --q5k-dense`: prefill `133* /` **`402 / 538 / 620 / 580 / 528 tok/s`** (beats stock at 16K/64K/128K/256K); plain decode **`14.4 / 14.7 / 15.8 / 15.6 / 12.6`** (`13.5` @ 256K).
- **Multi-stream decode (`decode_bench.py`, `ctx=32K`, `S=1/2/4/8`, 0 hash diffs):**
  - `osmos-evo-1214-s --q5k-dense`: plain **`19.0 / 32.0 / 48.8 / 64.5 tok/s`**, drafted **`30.1 / 42.7 / 53.2 / 70.1 tok/s`**.
  - `ud-iq1_m-1214`: plain **`16.6 / 27.8 / 43.6 / 60.3 tok/s`**, drafted **`27.3 / 38.7 / 48.5 / 64.3 tok/s`** (`--q5k-dense`: plain `18.0 / 29.4 / 45.4 / 61.9`, drafted `25.4 / 36.9 / 50.5 / 66.5`).
  - `osmos-evo-1214 --q5k-dense`: plain **`16.8 / 26.6 / 41.2 / 55.2 tok/s`**, drafted **`23.1 / 33.5 / 45.8 / 55.5 tok/s`**.
- **4×8 concurrent coding agents (`agent_bench.py`, 32/32 turns):**
  - `osmos-evo-1214-s --q5k-dense`: **`334.7 s`** wall (−22.8 s vs pre-fix `357.5 s`), TTFT **`4.77 / 36.69 s`** (p95 −13.4 s vs pre-fix), turn done **`31.38 / 74.67 s`** (p50 −6.03 s vs stock `37.41 s`).
  - `ud-iq1_m-1214`: **`380.8 s`** wall (−8.5 s vs pre-fix), TTFT **`6.57 / 47.33 s`**, turn done **`35.25 / 91.03 s`**.
  - `osmos-evo-1214 --q5k-dense`: **`505.5 s`** wall (−16.6 s vs pre-fix), TTFT **`9.53 / 64.06 s`**, turn done **`52.35 / 119.18 s`**.
- **SSD-slot throughput (`throughput_bench.py`, `S=1/2/4/8`, 32/32 identical):**
  - `osmos-evo-1214-s --q5k-dense`: drafted **`34.4 / 51.6 / 63.3 / 71.6 tok/s`** (`386.8 s` S=8 wall; faster than stock at `S=1/2/4` and all `S=8` TTFT p50s), plain **`18.9 / 31.6 / 40.9 / 54.0 tok/s`** (`446.1 s`, −12.7 s vs stock).
  - `ud-iq1_m-1214`: drafted **`31.1 / 43.3 / 52.6 / 58.1 tok/s`** (`459.2 s` S=8 wall, 93% acc), plain **`17.2 / 27.2 / 36.6 / 47.4 tok/s`**.
  - `osmos-evo-1214 --q5k-dense`: drafted **`29.1 / 39.8 / 48.7 / 49.6 tok/s`** (`560.5 s` S=8 wall, 92% acc), plain **`17.3 / 27.3 / 35.5 / 42.7 tok/s`**.
- **Coding session replay (`session_bench.py --fast --plain`, 8/8 bit-exact):**
  - `osmos-evo-1214-s --q5k-dense`: **`47.6`** greedy (`63.0 s`) / **`38.8`** sampled (`64.2 s`) vs **`19.7`** plain, **`17.3 GiB`** GPU (`−0.8 GiB`).
  - `ud-iq1_m-1214`: **`42.2`** greedy (`69.4 s`) / **`38.3`** sampled (`73.3 s`) vs `17.5` plain, `17.9 GiB` (`--q5k-dense`: **`44.1`** greedy `64.1 s` / `36.7` sampled `69.9 s`, `18.8` plain, `17.3 GiB`).
  - `osmos-evo-1214 --q5k-dense`: **`35.9`** sampled (`84.5 s`) / `33.0` greedy (`82.2 s`) vs `17.9 / 18.2` plain, `17.3 GiB`.
- **Cross-family 0-ULP & test verification:**
  - Verified **0 hash diffs** and no speed regressions vs `v0.30.1` across `osmos1.7b` (`Q4_0`), `osmos35b` (`Q8_0`), `qwen4-35b-a3b-fp8` (`BF16R`), `minicpm5` (`Q8_0`), `inkling-2-mini` (`BF16`), `osmos-evo-1017` (`Q5_KR`), and `osmos-evo-1214-s --q5k-dense` (`Q5_KR`).
  - Passed full `make tests`, `make asan` (ASan+UBSan+LSan), `make tsan` (TSan), `make api-test` (235 tests), `test_install.py` + `test_drive.py` (109 tests), and 9/9 affected GPU test suites (`test_quant_gpu` 42.8M values, `test_mm_gpu`, `test_mv_gpu`, `test_qtype_gpu`, `test_gated_mean_gpu`, `test_x16_rows_gpu`, `test_vit_ops_gpu`, `test_ds4_safety_gpu`, `test_ink2_safety_gpu`).
  - Updated `README.md` (Quick Start leading with `osmos-evo-1214-s --q5k-dense`, all-1214 overlay note, 24-pack catalog, benchmark & quality tables), `tools/docs/make_charts.py`, and regenerated light/dark charts (`docs/charts/*.png`).

## [0.30.1]: Qwen4 1M QSA prefill fix (1,334–1,433 tok/s @ 1M), shared 128 MiB `Rowread` Engram cache, and `experts_plan` whole-fit fix

Eliminates the `512K → 1M` Qwen4 QSA indexer cliff discovered by community benchmarking ([JohannesBertens/strix-benchmarks `audit-20261213`](https://github.com/JohannesBertens/strix-benchmarks/blob/fd5315f4e1b65f13c06d952e2b979c1eee0a6daf/results/audit-20261213/UPDATE.md)), adds a bounded 128 MiB lock-sharded hot-row cache + single-flight intra-batch deduplicator to `Rowread` across all Engram-streamed families (`DS4`, `Q4x`, `Hy4`), fixes a fixed-point local-minimum bug in `experts_plan.c` that trapped near-budget whole-resident `--keep` builds in streaming mode, and refreshes the cross-pack benchmark sweep — **0 extra GPU VRAM** and **0-ULP bit-exact** (`0` hash diffs vs `v0.29`/`v0.30.0` across all installed packs).

### Qwen4 QSA `512K → 1M` Indexer Fix (`kernels/q4x_qsa.hip`, `include/osmos/gpu/q4x_ops.h`, `tools/bench/qxbench.hip`)

- **Root cause:** `q4x_ix_pick` capped a piece's scores at `4M` floats (16 MiB), so a piece was `4M / nv_max` tokens: past `nv_max = 131,072` (512K context at ratio 4) a piece fell below 32 tokens - under the old `kBlockedFrom = 32` - and every piece took the 10–17× slower plain `ix_score_kernel` instead of the blocked WMMA `ix_score_blocked_kernel` (on gfx1151 `QX_N=4096`: `116.9 ms @ 512K → 1,319.1 ms @ 516K → 2,509.4 ms @ 1024K`).
- **Fix (`q4x_ix_piece`, `kBlockedFrom = 9`, 0 extra VRAM, 0-ULP exact):**
  - Derived the tile size empirically across `piece ∈ {32, 64, 128}` and `n ∈ [1, 4096]` on gfx1151: `piece = 32` (`16–32 MiB`, resident in Strix Halo's 32 MiB MALL) stays strictly faster than larger pieces across `512K–1M`, and `ix_score_blocked_kernel` beats `ix_score_kernel` by `5.5–15.6×` for every `n >= 9`.
  - Added `q4x_ix_piece(n, nv_max, scratch_floats)`: a piece's cap is at least one whole `kBT` (32-token) tile (`32 * nv_max` floats, 32 MiB at 1M) within the scratch `q4x_ix_scratch` already sizes for 128 tokens at the build's context (0 extra VRAM), so pieces stay 32 tokens through 1M; and lowered `kBlockedFrom` from `32` to `9` so a step's shorter last piece takes the blocked kernel too.
  - Microbenchmark (`QX_N=4096 ./bin/bench/qxbench`, `0` bits differ across `4,194,268` scores): `511K: 116.76 ms`, **`516K: 117.27 ms` (10.9× speedup)**, **`1024K: 222.32 ms` (11.4× speedup)**.
- **End-to-end Qwen4 `512K → 1M` (`1,048,064` tokens, `performance` mode, 0 extra VRAM):**
  - `osmos35b`: `512K` **`1,846.6 tok/s`** (`283.9 s`, decode `39.3`) · **`1,048K` `1,433.1 tok/s`** (`731.4 s` / `12.2 min`, decode **`33.9 tok/s`**; `512K→1M` marginal **`1,171 tok/s`**).
  - `qwen4-35b-a3b-fp8`: `512K` **`1,760.2 tok/s`** (`297.9 s`, decode `25.5`) · **`1,048K` `1,379.4 tok/s`** (`759.8 s` / `12.7 min`, decode **`23.1 tok/s`**; marginal **`1,134 tok/s`**).
  - `qwen4-35b-a3b-gsq-iq3xxs`: `512K` **`1,699.5 tok/s`** (`308.5 s`, decode `41.8`) · **`1,048K` `1,340.5 tok/s`** (`781.8 s` / `13.0 min`, decode **`35.7 tok/s`**; marginal **`1,107 tok/s`**).
  - `qwen4-35b-a3b-q4`: `512K` **`1,701.8 tok/s`** (`308.1 s`, decode `38.4`) · **`1,048K` `1,333.6 tok/s`** (`785.9 s` / `13.1 min`, decode **`33.6 tok/s`**; marginal **`1,096 tok/s`**).

### Shared `Rowread` 128 MiB Hot-Row Cache & Single-Flight Dedup (`include/osmos/mem/rowread.h`, `src/mem/rowread.c`, `src/{ds4,q4x,hy4}/hip_*_{make,resident}.c`)

- Added `rowread_create_cached(threads, row_bytes, cache_bytes)`, `ROWREAD_CACHE_DEFAULT` (`128 MiB`, sized from empirical Zipf hit-rate knees across real DS4 & Qwen4 token corpora: `27–30%` DS4 / `52%` Qwen4 hit rate + `20–32%` intra-batch duplicate rows), `rowread_cache_bytes()`, and `rowread_stats()`.
- Implemented a fixed-allocation, 4-way set-associative, 256-stripe lock-sharded cache (SplitMix64 + Lemire multiply-shift) with per-way `ROW_INFLIGHT` single-flight coalescing (`waiters[w]` eviction pinning), O(1) `fstat(fd)` file-identity guard (`dev/ino/size/mtim` generation invalidation + closed-fd fail-closed bypass), unlocked `pread_full`, and EOF non-caching — zero heap allocations after `_create`.
- Wired into `DS4`, `Q4x`, and `Hy4` Engram readers and accounted honestly in host/fixed memory (`built(f)` / `f->fixed_bytes`).

### `experts_plan.c` Whole-Resident Local-Minimum Fix (`src/mem/experts_plan.c`, `tests/test_experts_plan.c`)

- Fixed a fixed-point convergence trap in `experts_plan()` where a build whose whole-resident footprint (`fixed + all + min(3 * largest, 2 * floor) + 4 * largest + 2 * grain`) fit inside `budget` within one layer's size (`floor`) stayed stuck at `stream_room = floor, n_warm < n_live` instead of switching to whole-resident GPU-routed mode (`whole = true`).

### Full Cross-Pack Rebenchmark Sweep & Verification (`performance` mode, 0 hash diffs vs `v0.29`/`v0.30.0`)

- **Multi-stream decode (`decode_bench.py`, 13/13 installed packs bit-exact):** `qwen4-gsq` `S=8` drafted **`355.3`**, `osmos35b` **`328.9`**, `qwen4-q4` **`295.3`**, `qwen4-fp8` **`213.0`**, `inkling-2-mini` (1M) **`99.4`**, `osmos-evo-1214-s` **`66.0`** tok/s.
- **SSD-slot throughput (`throughput_bench.py`, 32/32 identical):** `qwen4-gsq` `S=8` drafted `355.4 →` **`363.6 tok/s`**, `osmos35b` `334.0 →` **`337.3 tok/s`** (`84.3 s` wall), `qwen4-fp8` `232.1 →` **`233.4 tok/s`**, `minicpm5` `215.5 →` **`217.6 tok/s`** (`90.4 s`), `inkling-2-mini` `81.5 →` **`82.6 tok/s`** (`170.7 s`), `osmos-evo-1214-s` `28.4 / 56.3 / 73.5 →` **`30.5 / 57.9 / 74.7 tok/s`** (`S=1/4/8`).
- **4×8 concurrent agents (`agent_bench.py`, 32/32 turns):** `osmos35b` **`83.4 s`**, `qwen4-gsq` **`86.6 s`** (`6.28 s` p50 turn), `qwen4-fp8` **`98.0 s`**, `inkling-2-mini` **`143.5 s`**, `osmos-evo-1017-fast` **`324.2 s`** (vs `331 s`), `osmos-evo-1214-s` **`333.6 s`**.
- **Coding session replay (`session_bench.py --fast --plain`, 23/23 replays 0 hash diffs):** `qwen4-gsq` **`135.7 / 150.8`**, `osmos35b` **`112.2 / 132.4`**, `qwen4-q4` **`124.2`**, `qwen4-fp8` **`81.0 / 86.3`**, `minicpm5` **`76.3`** (`14.0 s`), `osmos-evo-1214-s` **`38.0 / 45.7`** tok/s.
- **Verification:** new unit & GPU regression tests (`test_rowread` 64-worker stress/dedup/fd-safety, `test_experts_plan` `whole_fit`, `test_multi_runs_gpu` `516K`/`1M` & `n=9..31` 0-ULP + 32-token piece through 1M), full `make tests`, `make asan` (ASan+UBSan+LSan), `make tsan` (TSan), `make api-test`, `test_install.py` (105/105), `test_drive.py`, and GPU test suite; refreshed `README.md` tables and regenerated all 10 light/dark charts (`docs/charts/*.png`).

## [0.30.0]: DeepSeek-V4.1-Flash-1214 flagship packs (`osmos-evo-1214`, `osmos-evo-1214-s`), parallel installer, and 0-ULP DS4 kernel acceleration

Day-0/Day-1 support for **DeepSeek-V4.1-Flash-1214** (768B, 1M context) on AMD Strix Halo 128 GB with two SHA-256-pinned packs, a 16-stream resumable parallel HTTPS Range downloader with shared-Engram CoW reflink isolation, and strictly **0-ULP bit-exact** DS4/shared-kernel optimizations across decode and prompt prefill. On Strix Halo (`gfx1151`, `performance` mode), **`osmos-evo-1214-s`** (all 384 experts intact, 124.7 GB) reaches **45.8 tok/s** single-stream session decode (**66.1 s** wall), **73.5 tok/s** drafted at `S=8` with SSD slot swaps (+21.3% over `osmos-evo-1017`), **330.7 s** on `4×8` concurrent coding agents (−68.8 s vs `osmos-evo-1017`), and **658 tok/s** prompt prefill through 128K; and full zero-1-bit **`osmos-evo-1214`** reaches **41.3 tok/s** single-stream session decode with **151/164 (92.1%)** HumanEval-164 and **97/100 (97.0%)** GSM8K-100.

### New DeepSeek-V4.1-Flash-1214 Packs (`tools/install/packs.json`, `tools/install/test_install.py`)

- **`osmos-evo-1214` (quality flagship, zero 1-bit):** pinned `mrsirg97-rgb/osmos-evo-1214` @`8866d945` (`154.85 GB` across 5 shards: `IQ2_XXS`/`IQ2_XS`/`Q2_K` routed experts + `Q8_0`/`Q6_K` dense, `wiki_kld: 0.1601`, `agent_kld: 0.0244`, `gpu_gib: 28`, 1M context, `osmos-picks.bin`, `IQ2_XS` DSpark drafter, shared `202.8 GB` MXFP8 Engram at `[6, 6]`, XDNA 2 NPU support).
- **`osmos-evo-1214-s` (Strix Halo 128 GB edition):** pinned `mrsirg97-rgb/osmos-evo-1214` @`7af1e957` (`124.69 GB` across 4 shards: all 384 experts intact, 82 `IQ1_S` + 38 `IQ2_XXS` routed experts + `Q8_0`/`Q6_K` dense, zero `IQ1_M`, `wiki_kld: 0.2926`, `agent_kld: 0.0354`, `gpu_gib: 26`, 1M context, `osmos-picks.bin`, shares DSpark & MXFP8 Engram at `[5, 5]` with `osmos-evo-1214`).
- Removed the ambiguous `osmos-evo` alias (`osmos-evo-1017` and `osmos-evo-1214` are distinct models; `osmos-evo-a` remains aliased to `osmos-evo-1017`).

### Parallel Installer & Shared-Engram CoW Fix (`tools/install/fetch.py`, `tools/install/layout.py`)

- **16-stream parallel HTTPS Range fetcher (`fetch.py`):** added a bounded-memory sliding-window (`192 MiB`) parallel Range downloader with crash-safe sequential `.part` resume, automatic signed CDN URL refresh, and live MB/s + ETA reporting; lowered `HF_CLI_MAX` to `256 MiB` so multi-gigabyte shards bypass stalled Xet transfers and stream reliably over parallel HTTP Range.
- **Shared-Engram multi-slot isolation (`layout.py`, `host.py`, `osmos_install.py`):** fixed installing two packs that share one cached `.hf` Engram table under different shard-count slots (e.g. `osmos-evo-1214` `[6, 6]` and `osmos-evo-1214-s` `[5, 5]`): an unclaimed installer-fetched table still holding its published stamp is re-stamped in place (zero extra disk on ext4 for single-pack installs), while a second conflicting slot (or a `--have` file) copies via `--reflink=auto` under `<models>/engram/<base>-<no>of<count>.gguf`, accounts for non-reflink copies in `host.disk()`, and cleans up partial copies into a `LayoutError` on copy failure (`test_shared_fetched_table_two_slots`, `test_table_copy_disk_estimate_and_error`; 105/105 installer tests passing).

### Strictly 0-ULP DS4 & Shared GPU Kernel Optimizations

- **Vectorized `decode_h` / `decode_hn` & `kRuns` (`kernels/quant_f16.h`, `kernels/mm.h`, `kernels/mm.hip`, `kernels/mm_group.h`, `include/osmos/gpu/mm.h`):**
  - Added vectorized 2×/4× F16 dequantizers for `kQ6_K`, `kQ2_K` (4-entry f16 LUT + `osmos_perm`), `kIQ1_M`, and `kIQ1_S`, and enabled `mm::kRuns` for all four types.
  - Added `GroupPlan<T>::kGemm` (`kIQ2_XXS`, `kIQ2_XS`, `kIQ1_M`) and `kGemmMid` (keeping 4-wave `group_ct`/`group_rm` for `n <= 64` while dispatching `group_gemm<2,2,2,4>` above `n > 64`), sequenced `wg`/`wu` in `group_swiglu_kernel` (cutting 64 VGPRs to 0 spills at `CT=2/4`), added `kQ5_KR` to `MM_DENSE_SWIGLU_TYPES`, and exported `mm_group_runs_swiglu`.
- **Single-launch `Q2_K` & full-range `L=32` fused `q8_experts` (`kernels/q8_launch.h`, `kernels/q8.h`, `kernels/q8.hip`, `kernels/q8_experts.hip`):**
  - Added `kQ2_K` to `kFused16` / `is_fused_type` for single-launch `group_tok_multi_16_kernel` on DS4 `exp_down`.
  - Added `gate_up_fused_body_32_seq` + `gate_up_multi_32_kernel<T, MAX_NT, WAVES_EU>` (`MAX_NT = 4, 8, 16`) with 0 VGPR spills across all DS4/DSpark types, lifting the `max_cnt <= 2` cap on `L=32` (`D=5120`) fused `gate+up+LDS-round` while keeping `cm <= 1..2` on the 95-VGPR 16-wave kernels when `by_count` splits are active.
- **DS4 FFN fusion (`src/ds4/ds4_impl.h`, `src/ds4/hip_ds4_make.c`, `src/ds4/hip_ds4_ffn.c`):**
  - Fused `shared_on` on prompt steps (`n > MM_BATCH_TOKENS`) via `mm_tokens_swiglu_x16` + `mm_tokens_x16`.
  - Enabled fused `mm_group_tile_runs_swiglu` / `mm_group_runs_swiglu` on prompt steps gated on `P > E_live * (4 * MM_TILE)` (verified bit-exact vs `v0.29.3`: `gsq-rco-coder` 16K prefill `519.4 → 564.1 tok/s` `+8.6%`, `osmos-evo-1017` `440.2 → 441.0 tok/s`, 0 hash diffs).
- **Regression tests (`tests/gpu/test_mm_gpu.hip`, `tests/gpu/test_q8_experts_gpu.hip`):** added synthetic 0-ULP coverage for `Q6_K`, `Q2_K`, `IQ2_XXS`, `IQ2_XS`, `IQ1_M`, `IQ1_S` `mm_group_swiglu` and `L=32` `q8_experts_round_fused` (`1..32` tokens, 650/650 bit-exact).

### Benchmarks & Quality (AMD Strix Halo 128 GB, `performance` mode, 0 hash diffs)

- **Context-depth prefill (`0 → D`, `4K / 16K / 32K / 64K / 128K / 256K`) & plain decode (`4K → 128K`, `256K`):**
  - `osmos-evo-1214-s`: prefill `196* /` **`460 / 575 / 658 / 658 / 579 tok/s`** (+9.3% vs `1017` at 128K); plain decode **`16.8 → 16.6`** (−1.0%, `15.6` @ 256K).
  - `osmos-evo-1214`: prefill `184* /` **`443 / 562 / 621 / 599 / 552 tok/s`**; plain decode **`14.7 → 14.3`** (−3.1%, `12.7` @ 256K).
- **Multi-stream decode (`decode_bench.py`, `ctx=32K`, `S=1/2/4/8`, 0 hash diffs):**
  - `osmos-evo-1214-s`: plain **`17.5 / 29.6 / 46.2 / 62.5 tok/s`**, drafted **`26.0 / 38.5 / 51.6 / 66.0 tok/s`**.
  - `osmos-evo-1214`: plain **`14.9 / 24.8 / 39.0 / 53.7 tok/s`**, drafted **`21.6 / 33.7 / 43.4 / 56.3 tok/s`**.
- **4×8 concurrent coding agents (`agent_bench.py`, 32/32 turns):**
  - `osmos-evo-1214-s`: **`330.7 s`** wall (−68.8 s vs `osmos-evo-1017`), TTFT **`4.56 / 36.13 s`**, turn done **`37.19 / 74.26 s`**.
  - `osmos-evo-1214`: **`448.3 s`** wall, TTFT **`7.49 / 44.33 s`**, turn done **`48.23 / 102.59 s`**.
- **SSD-slot throughput (`throughput_bench.py`, `S=1/2/4/8`, 32/32 identical):**
  - `osmos-evo-1214-s`: drafted **`28.4 / 45.1 / 56.3 / 73.5 tok/s`** (+21.3% vs `1017` at `S=8`, 95% draft acceptance), plain **`17.3 / 29.5 / 38.1 / 51.0 tok/s`**, **`380.6 s`** S=8 wall (−66.2 s vs `1017`).
  - `osmos-evo-1214`: drafted **`28.4 / 39.1 / 50.3 / 56.7 tok/s`**, plain **`15.5 / 25.7 / 34.0 / 42.9 tok/s`**, **`494.2 s`** S=8 wall.
- **Coding session replay (`session_bench.py --fast --plain`, 8/8 bit-exact):**
  - `osmos-evo-1214-s`: **`38.1`** sampled / **`45.8`** greedy vs `18.0` plain (**`69.9 s`** / **`66.1 s`** wall, `18.1 GiB`).
  - `osmos-evo-1214`: **`29.8`** sampled / **`41.3`** greedy vs `16.4 / 16.8` plain (**`86.2 s`** / **`72.8 s`** wall, `18.1 GiB`).
- **Quality evaluation (`ctx=16384`, `max_tokens=4096`, `effort=max`, 0 errors):**
  - `osmos-evo-1214-s`: HumanEval-164 **`151/164 (92.1%)`** (151/151 finished passed, 13 cut at `max_tokens`), GSM8K-100 **`98/100 (98.0%)`** (100/100 finished).
  - `osmos-evo-1214`: HumanEval-164 **`151/164 (92.1%)`**, GSM8K-100 **`97/100 (97.0%)`**.
- **Docs & charts (`README.md`, `tools/docs/make_charts.py`, `docs/charts/*.png`):** added `osmos-evo-1214` and `osmos-evo-1214-s` across Quick Start, 23-pack catalog, benchmark/quality tables, and regenerated light/dark charts.

## [0.29.3]: Pure 0-ULP prefill acceleration across Qwen4, `osmos35b`, and Qwen3.8

A strictly **0-ULP bit-exact** prefill optimization release for AMD Strix Halo (`gfx1151`), pushing all four Qwen4 packs past **2,315–2,637 tok/s** (and `osmos35b` / `qwen4-fp8` past **2,089–2,215 tok/s** even at 256K depth) while cutting `4×8` concurrent agent wall time by **4.7–8.7%**, p95 TTFT by **14.3–22.2%**, and SSD-slot `S=8` wall time by **5.2–6.9%** with **0 hash diffs vs `v0.29.0`/`v0.29.2`** (`prefill == decode`, `S=1..16`, plain == drafted).

### Strictly 0-ULP GPU Kernel & Q4x Prefill Optimizations

- **4K fused MoE & shared-expert prefill fusion (`src/q4x/hip_q4x_moe.c`, `hip_q4x_bufs.c`, `q4x_impl.h`):**
  - Enabled whole-step `fused_gu` (`mm_group_tile_runs_swiglu`) across `n <= 4096` prompt steps (when the step's rows fit in `b.x16`, already `hc * D` wide on Qwen4, else the old path) and reusing `b.x16` (`sh_x16_ready`) across `q4x_moe_shared`, `L->router`, and routed `fused_gu` without redundant `mm_x16_rows` passes.
  - Fused prompt-sized `q4x_moe_shared` (`n > 64`) via `mm_tokens_swiglu_x16` directly into `b.xe16` (eliminating F32 `b.shg`/`b.shu` round-trips), using `q4x_type(f, ...)` across `L->router`, `L->sh_gate`, `L->sh_up`, and `L->sh_down` so in-place `QUANT_BF16R` weights on `qwen4-35b-a3b-fp8` keep 0-ULP parity across all prompt lengths.
- **Dense & grouped WMMA GEMM pipelines (`kernels/mm.h`, `kernels/mm_group.h`, `kernels/mm.hip`):**
  - Added `kRuns<kQ2_0>`, 2D L2 swizzle (`kGM=8`) on `gemm_kernel`, and conditional 1-step `x16` `bc/bn` double-buffering (`PipeB=true` for low-grid shapes of at most `kLowGridBlocks = 40` blocks, gfx1151's CU count; wide shapes keep the single-buffered loop).
  - Upgraded `gemm_gated_mean_kernel` with coalesced writes, `PipeB=true`, and HIP `__builtin_nontemporal_load` on read-once `gm.xn`.
  - Replaced scalar epilogues in `gemm_swiglu_kernel` and `group_gemm_swiglu_kernel` with coalesced 512-byte `uint4` burst `hepi` stores; added `kBF16R` and `kQ6_K` to `MM_DENSE_SWIGLU_TYPES`.
  - Upgraded `group_gemm_kernel` with XOR-swizzled 32 KB LDS, `__launch_bounds__(256, 2)`, coalesced epilogue, matched Run 1 (`BN=32`) & Run 2 (`BN=64`) tile shapes, and 1-step `bc/bn` activation double-buffering across all `group_gemm*` variants.
- **Fast `Q2_0` dequant, `mv` pipelining, Hyper-Connections, DeltaNet & Dense FA256 (`kernels/quant_f16.h`, `quant.h`, `mv.h`, `mv.hip`, `block.h`, `q4x.hip`, `q4x_ssm.hip`, `attn_core_heads.h`, `src/q4x/hip_q4x_attn.c`):**
  - Added a 4-entry f16 LUT + `v_perm_b32` `Q2_0` decoding and vectorized `decode<kF32>`, plus chunk pipelining in `mv::narrow_kernel<T, R, 1, 4>`.
  - Added 2-token coalesced `hc_norm_inject2_kernel` (preloading `out` across `hc=4` streams for 4× fewer reads and writing `b->xn` non-temporally to preserve 32 MB MALL residency for `hc_down`), wave-0 fold in `block_sum<256>`, and 2-token coalesced `gated_norm2_kernel`.
  - Accelerated DeltaNet `delta_split8_body` (`+4` LDS padding, cached `kv[16]`, split hot/keep loop, VOPD dual-issue) and eliminated register spills in `fa256_d4_dense2_kernel` + dead `ao` F32 writes (`drop_ao`).
- **Regression tests (`tests/gpu/test_quant_gpu.hip`, `tests/gpu/test_q4x_safety_gpu.hip`):**
  - Exhaustive 65,536-scale `Q2_0` f16 LUT 0-ULP verification (`4,194,304` values).
  - 0-ULP parity guards for `gated_norm2_kernel`, coalesced `hepi` `mm_tokens_swiglu_x16` (`Q8_0`, `Q6_K` and `QUANT_BF16R` with mutation check), low-grid `PipeB=true` `gemm_kernel`, and model-backed FP8 `QUANT_BF16R` `q4x_moe_shared` + `q4x_moe` (`n=65` vs `n=1`).

### Benchmarks (AMD Strix Halo 128 GB, `performance` mode, 0 hash diffs vs `v0.29.0`/`v0.29.2`)

- **Context-depth prefill (`0 → D`, `4K / 16K / 32K / 64K / 128K / 256K`):**
  - `osmos35b`: **`2,622 / 2,637 / 2,599 / 2,547 / 2,423 / 2,215 tok/s`** (**+14.2% to +19.4%**, peak warm 4K `2,703 tok/s`).
  - `qwen4-35b-a3b-fp8`: **`2,441 / 2,426 / 2,393 / 2,347 / 2,261 / 2,089 tok/s`** (**+15.8% to +19.0%**).
  - `qwen4-35b-a3b-gsq-iq3xxs`: **`2,365 / 2,343 / 2,313 / 2,268 / 2,176 / 1,995 tok/s`** (**+12.9% to +15.6%**).
  - `qwen4-35b-a3b-q4`: **`2,316 / 2,295 / 2,264 / 2,217 / 2,137 / 1,949 tok/s`** (**+7.2% to +12.6%**).
  - `qwen38-ud-iq3_xxs`: **`1,320 / 1,312 / 1,298 / 1,273 / 1,231 tok/s`** (**+10.0% to +11.0%** through 128K).
- **4×8 concurrent coding agents (`agent_bench.py`, 32/32 turns, new records on all 5 packs):**
  - `osmos35b`: wall `90.7 →` **`83.9 s`** (−7.5%), TTFT p50/p95 `0.78 / 9.47 →` **`0.70 / 8.12 s`** (−14.3% p95), turn done `6.35 / 17.64 →` **`5.81 / 15.30 s`**.
  - `qwen4-gsq`: wall `95.4 →` **`87.1 s`** (−8.7%), TTFT p50/p95 `0.85 / 11.47 →` **`0.76 / 8.92 s`** (−22.2% p95), turn done `6.98 / 18.97 →` **`6.54 / 16.71 s`**.
  - `qwen4-q4`: wall `98.9 →` **`93.4 s`** (−5.6%), TTFT p50/p95 `0.88 / 11.19 →` **`0.95 / 9.47 s`** (−15.4% p95), turn done `8.54 / 19.06 →` **`7.55 / 16.99 s`**.
  - `qwen4-fp8`: wall `106.6 →` **`98.1 s`** (−8.0%), TTFT p50/p95 `0.79 / 11.27 →` **`0.73 / 8.89 s`** (−21.1% p95), turn done `8.94 / 20.15 →` **`7.57 / 17.94 s`**.
  - `qwen38-ud-iq3_xxs`: wall `149.2 →` **`142.2 s`** (−4.7%), TTFT p50/p95 `1.79 / 20.14 →` **`1.46 / 16.81 s`** (−16.5% p95), drafted `decode_bench` `S=8` `120.4 →` **`124.6 tok/s`** (+3.5%).
- **SSD-slot throughput `S=8` wall (`throughput_bench.py`, 32/32 identical):** `osmos35b` `91.8 →` **`87.0 s`**, `qwen4-gsq` `94.7 →` **`88.2 s`**, `qwen4-q4` `101.3 →` **`96.0 s`**, `qwen4-fp8` `114.4 →` **`106.8 s`**, `qwen38` `165.2 →` **`155.4 s`** (drafted `S=8` `120.0 →` **`123.9 tok/s`**).
- **Coding session replay (`session_bench.py --fast`, 8/8 exact vs baseline):** wall time improved across all 5 packs (`osmos35b` `13.0 →` **`12.2 s`**, `qwen4-gsq` `13.4 →` **`12.7 s`**, `qwen4-q4` `12.3 →` **`11.8 s`**, `qwen4-fp8` `15.9 →` **`15.1 s`**, `qwen38` `24.2 →` **`23.3 s`**).
- **Docs & charts (`README.md`, `tools/docs/make_charts.py`, `docs/charts/*.png`):** updated benchmark tables and regenerated light/dark charts.

## [0.29.2]: `osmos35b` Q2_0-QAT pack

- **New pack `osmos35b` (`tools/install/packs.json`, `tools/install/test_install.py`):**
  - Pinned `mrsirg97-rgb/osmos35b-GGUF` @`c243c954` `osmos35b-Q2_0-QAT-Q8_0.gguf` (`16,588,982,688` bytes, `15.45 GiB`, SHA-256 `2e2d96f4...`) — liberated + `v-r20` SFT + `EI2` post-trained Qwen4-35B-A3B (`34L` QAT `Q2_0` routed experts, `6L` `[0,1,3,4,14,39]` & inline MTP layer 40 in lossless `FP8_128`, `Q8_0` dense).
  - Attached to the shared SSD-streamed lossless BF16 Engram (`qwen4-35b-engram-bf16`), with 1M native context, measured `gpu_gib: 25` (`24.22 GiB` smallest build at `0.00 GiB` expert budget @ 1M ctx + inline MTP; `33.92 GiB` all-resident), `rig` id `osmos35b` (aliases `osmos-35b`, `osmos35b-q2`), and full Qwen4 add-on wiring (`--dflash2` on `hc_mixed`, `--vision` `qwen4-35b-mmproj-bf16`, `--recur` `alesha-v3-qwen4` / `loop4hc`).
- **Strix Halo (`gfx1151`, `performance` mode, 0 hash diffs across `S=1..16`, plain == inline MTP == `--dflash2`, and `--recur`):**
  - **Context-depth prefill (`0 → D`, `4K / 16K / 32K / 64K / 128K / 256K`):** **`2,234 / 2,208 / 2,207 / 2,162 / 2,082 / 1,939 tok/s`** (+6.6–9.7% faster than all other Qwen4 packs; >2,080 tok/s through 128K). Plain decode: **`51.2 / 50.8 / 50.8 / 49.4 / 47.3 / 43.9 tok/s`** (−7.7% 4K→128K).
  - **Multi-stream decode (`decode_bench.py`, `osmos-prompts`, `ctx=32K`, `S=1/2/4/8`):** plain **`51.6 / 92.5 / 151.4 / 228.8 tok/s`** (+17.5% over `qwen4-q4` at `S=8`); inline MTP drafted **`100.9 / 166.2 / 244.3 / 328.4 tok/s`** (+13.2% over `qwen4-q4` at `S=8`).
  - **Opt-in `--dflash2` (`decode_bench.py`, `qwen-prompts`, `S=1/2/4/8/16`):** **`76.1 / 129.5 / 167.1 / 243.0 / 303.0 tok/s`** (+3.0–7.9% over inline MTP `73.9 / 123.2 / 160.8 / 226.4 / 280.8` in the same runs, −1.5 GiB VRAM).
  - **Coding session replay (`session_bench.py --fast`, 8/8 exact):** inline MTP **`110.8`** sampled / **`128.8`** greedy vs `51.6 / 52.5` plain (`13.0 s` wall, `24.1 GiB`); `--dflash2` **`86.8`** greedy (`14.6 s` wall, `22.6 GiB`).
  - **4×8 concurrent agents (`agent_bench.py`, 32/32 turns):** **`90.7 s`** wall (fastest MoE pack), **`0.78 / 9.47 s`** TTFT p50 / p95 (fastest Qwen4 TTFT), **`6.35 / 17.64 s`** turn done p50 / p95 (fastest MoE turn-done).
  - **SSD-slot throughput (`throughput_bench.py`, `S=1/2/4/8`):** drafted **`161.8 / 215.8 / 285.3 / 335.3 tok/s`** (92% draft acceptance), plain **`51.7 / 91.7 / 131.4 / 180.6 tok/s`**, **`91.8 s`** S=8 wall (fastest Qwen4 S=8 wall).
  - **Add-ons verified:** `--vision` (`mmproj-BF16.gguf`) end-to-end via `osmos-api`; `--recur` `alesha-v3-qwen4` (`T=3`, `30.2 / 88.6 tok/s`, 0 diffs) and `loop4hc` (`T=3`, `29.5 / 79.1 tok/s`, 0 diffs).
- **Docs & charts (`README.md`, `tools/docs/make_charts.py`, `docs/charts/*.png`):** added `osmos35b` across Quick Start, pack catalog, benchmark tables, and regenerated light/dark charts.

## [0.29.1]: Qwen4-35B-A3B's DFlash2 drafter (opt-in)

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
- End-to-end speed against the inline MTP head: see the optimizations section below (faster on `decode_bench.py`, slower on the `session_bench.py` coding replay).

### Q4x DFlash2 engine fixes & `v0.29.0` integration

- Wired causal DFlash2 block masking into `v0.29.0`'s coalesced GQA-tiled `attn_tiled_body<GB>` and 8-lane batched `run_many()` kernels (`kernels/attn_core_draft.h`), verified 0-ULP across `GB=4/2/1/plain` and 4-lane `run_many` (`tests/gpu/test_attn_core_draft_gpu.hip`).
- Added `drafter_feature` support to fit hints (`tools/serve/fit_hint.c`), `drive.py`, and `session_bench.py --plain`, plus `v0.29.0` bounds hardening in `src/q4x/dflash_llama.c`.
- Fixed `q4x_seq_mark_load()` wiping DFlash2's 2,048-token KV ring on every `reads_apart` multi-turn continuation: tracks per-sequence high-water ring position and per-forward monotonic lineage (`DfCursor`, `MarkHeader.df_gen`) so intact ring slots `[max(df.lo, df.hi - df_ring), h.pos)` survive mark restoration while abandoned branches and rollbacks past seeded positions fail closed (`tests/test_q4x_dflash.c`, `tests/gpu/test_q4x_safety_gpu.hip`).
- Added `osmos_seed_window()` so `q4x` reports DFlash2's actual sliding window (`2048`) to `osmos-serve` instead of MTP's `native_ctx` (1M), avoiding wasted 5-layer K/V projections on prompt chunks older than the ring, and clamped oversized direct calls in `q4x_dflash_seed[_all]()`.

### Review fixes

- q4x's three-matrix call (`q4x_mat_n`, moved from the drafter's host to `hip_q4x_layers.c`) carries `ready` to every matrix when Q/K/V are not one type: the fused conv writes only `b.x16`, so K and V had been converted again from a stale `d->xc` (a mixed-quant drafter's drafts garbage, its output still verified). `test_q4x_safety_gpu` checks three target matrices of two types against a stale x.
- A DFlash2 file stating `hc_mixed` is refused for a target that captures no mixed taps (`Q4xDflashTarget.hc_mixed`: q4x's alone), in both readers - Ink2, LFM3 and MiniCPM5 had read it as the streams' mean.
- A mark saved while the drafter lags the target names no ring lineage (`df_cursor_mark_gen`): a rollback into the unseeded span bumps no generation, so its restore could keep another branch's rows.
- The F16 rings' writer (`q4x_df_k_rms_rope_ring_f16`) sets the drafter's f16 overflow flag for a key or value past f16's range, as `mm_x16` does (a NULL flag refused); every family's drafter host now hands the flag over whether or not its matrices take the matmul.
- `osmos-api` refuses `drafter_feature` without a drafter file (absent or `inline`); the bench drivers drop a pack's `drafter_feature` when `--dspark` replaces its drafter (`drive.with_drafter`, `override_flag`); `dflash2_gguf.py` refuses `rope_is_neox_style: false`.
- Tests: the `dflash_llama.c` refusals run in CI on a small written file (every key and tensor check, mutation-checked); 16 lanes drafted together == each alone; `test_recur_q4x_taps_gpu` removes its ~100 MB bridged adapter copy from `/tmp`; `tools/serve/test_drive.py` and `tools/convert/test_dflash2_gguf.py` in CI.

### DFlash2 single-stream & multi-agent optimizations (0-ULP target invariance)

- **Generalized split-K WMMA `attn_df16` & F16 KV rings (`kernels/attn_core_draft_g16.h`, `attn_core.hip`, `src/dflash/hip_dflash_core.c`):** extended `attn_df16` from fixed `G == 16` non-causal to any `1 <= G <= 16` with causal block masking (`Causal` template), enabled F16 KV rings (`df_ring_f16`, halving per-sequence KV ring VRAM and activating fused `q4x_df_k_rms_rope_ring_f16`), and fused `att_x16` directly into `L->out` (`test_attn_core_draft_gpu` **50/50 PASS**). Cuts 5-layer `nctx=2048` draft attention **9×** at `L=1` (`1.18 → 0.13 ms`) and **18×** at `L=8` (`10.6–12.9 → 0.66–0.70 ms`).
- **96K DFlash2 LM-head shortlist & 16-lane draft batches (`include/osmos/q4x/forward.h`, `src/q4x/`, `src/run/hip_engine_q4x.c`):** added `DfHost.head_vocab` / `Q4xOptions.df_vocab` (`Q4X_DF_VOCAB = 98304` for every q4x DFlash2 drafter, preserving full-vocab `df_vocab == 0` for oracles and full `g->n_vocab` in `q4x_df_select_lanes` so special-token anchors remain valid), cutting LM-head/top-k/softmax work by ~60% with no lost hits on the Qwen4 oracle fixture (22 of 567 drafts in `[65536, 92750]`, none `>= 98304`; drafts can no longer propose ids `>= 98304`, which may lower acceptance on text that uses them, never the output); raised `Q4X_DF_DRAFT_LANES` from `8` to `16` so `S=9..16` multi-agent rounds draft in a single weight pass.
- **Fused conv/norm & large-batch FFN (`kernels/q4x_dflash.hip`, `src/dflash/hip_dflash_core.c`):** added 0-ULP `q4x_df_conv_lanes_x16` and `q4x_df_conv_add_rms_x16` (including final-layer `skip_anchor` compaction directly into `d->x` and `h->x16`), eliminating 22 launches and 20 `N×D` DRAM round-trips per draft round; wired 0-ULP `mm_tokens_swiglu_x16` into `d->gate` (zero extra VRAM) for `N > MM_BATCH_TOKENS` (`L=9..16`), cutting `L=16` FFN cost from `1.75 → 1.02 ms`.
- **Wave-register ballot Top-K (`kernels/q4x_dflash.hip`):** replaced spilled per-thread `v[16]`/`id[16]` arrays and 32 KB LDS tree reduction in `q4x_df_topk[_fast]` with a 0-spill wave-register ballot scan (1 KB LDS), speeding up `q4x_df_topk_fast` **4.4–10.7×** (`331 → 31 µs` at `L=1`, `350 → 51 µs` at `L=8`, `875 → 200 µs` at `L=16`).
- **Strix Halo (`gfx1151`, `performance` mode, 0 hash diffs vs plain & inline MTP across `S=1..16`):**
  - `oseq_draft_all` (`nctx=2048`): `qwen4-gsq` `L=1/8/16` **`2.51 / 4.78 / 9.12 ms`** (`0.570 ms/lane` at `L=16`, **5.1–5.4× faster**); `qwen4-fp8` `L=1/8/16` **`3.53 / 5.70 / 9.06 ms`** (`0.566 ms/lane` at `L=16`, **4.8–6.0× faster**).
  - `decode_bench.py` (`prompt_len=2048`, `decode=128`, clean post-prefill tok/s, vs baseline DF2 / vs inline MTP):
    - `qwen4-gsq`: `S=1` **`89.2`** (+15.8% / **+4.6% vs MTP**), `S=2` **`147.2`** (steady `171.7`, +16.5% / **+6.2%**), `S=4` **`172.3`** (steady `263.3`, +24.5% / **+4.4%**), `S=8` **`253.0`** (+22.2% / **+4.7%**), `S=16` **`310.0`** (**+6.7% vs MTP** `290.6`).
    - `qwen4-q4`: `S=1` **`94.0`** (+13.1% / **+18.1% vs MTP**), `S=2` **`144.6`** (+13.1% / **+14.9%**), `S=4` **`155.3`** (+18.7% / **+9.8%**), `S=8` **`218.5`** (+16.8% / **+8.5%**).
    - `qwen4-fp8`: `S=1` **`51.5`** (+12.0% / **+10.3% vs MTP**), `S=2` **`74.6`** (+14.2%), `S=4` **`91.8`** (+13.3%), `S=8` **`148.4`** (+13.5% / **+4.1% vs MTP**), `S=16` **`194.1`** (**+8.6% vs MTP** `178.8`).
    - Looped `T=3` (`qwen4-gsq`): `S=1` **`65.1`** (+5.2% / **+9.4% vs MTP**), `S=4` **`103.7`** (steady `149.1`, +10.9% / **+6.5% vs MTP**).
  - `session_bench.py --fast` (`8/8` exact vs MTP): `qwen4-gsq` `82.9 →` **`96.0 tok/s`** (+15.8%), `qwen4-q4` `69.1 →` **`77.4 tok/s`** (+12.0%), `qwen4-fp8` `49.0 →` **`53.5 tok/s`** (+9.2%). Still below inline MTP on this replay (`150.6` / `122.0` / `85.1 tok/s` greedy, README session table), so inline MTP stays the default.

## [0.29.0]: Full-stack hardening, VRAM reclamation, `osmos-api`/`osmos-serve` UX & safety, and cross-family 0-ULP optimizations

A full-stack quality, correctness, `SCOPE.md` compliance, memory reclamation, UX, and strictly **0-ULP bit-exact** optimization release spanning the core engine, all 6 model families (`ds4`, `q4x`, `ink2`, `hy4`, `mc5`, `lfm3`+`lsa`), `osmos-api`, `osmos-serve`, `Slots`, and every test/benchmark harness. Verified **0 hash diffs vs `v0.28.1`** across all 6 model families (plain, drafted, and `--parallel`), **139/139** GPU tests passing, **0 leaks/races** under ASan+LSan+UBSan and TSan, **0.8–4.4 GiB** of VRAM reclaimed per pack, and **10/10** new `4×8` concurrent agent records on Strix Halo (`performance` mode).

### Part 1 — Core Engine & All 6 Model Families (0-ULP Bit-Exact)

- **Core safety, modularity & bloat reduction (`src/`, `kernels/`):**
  - Fixed boundary, overflow, alignment, NaN/Inf propagation, and fail-closed partial-init teardown bugs across `mrope`, `rope`, `fit`, `gguf`, `safetensors`, `dspark_index`, `weights_geo`, `engram`, `vision`, `tokenizer`/`pretok`, chat formatters/parsers, `mem`/`fetchq`/`reads`/`resident`/`kv_pool`/`moe_stage`, `recur`, `npu_xrt`, and shared GPU kernels (`attn_core`, `kvload`, `round`, `q8`, `mv`, `mm`, `mm_fp4`, `quant`, `npu_pack`, `moe_tiles`, `route`, `ops`, `lsa`, `vit`, `recur`, `port.h`).
  - Trimmed 530+ dead kernel instantiations (`q8.hip` runtime `act_kind` −404 instantiations, `mm.hip` −127, `attn_core_heads.h` −8, `lsa.hip` −9, `ds4` `NT={3,5,6,7}`), keeping `osmos-serve` flat at `41 MB` despite adding new specialized 0-ULP kernels across all 6 families. Split `quant_f16.h`, `q8_codes.h`, `x16.h`, `mm_group.h`, `ops_{hc,sample}.hip`, `hip_dflash_mem.c`, and shared chat/recur/vision helpers; removed 320 KB/thread TLS from `src/lsa/lsa.c`.
  - Lowered `GPU_WAIT_MAX_NS` to `250 µs` (`0–1%` idle CPU in `test_sleep_gpu`); added persistent CPU worker pool (`par.c`), ASCII/compact-BPE/zero-copy UTF-8 tokenizer fast paths, `O(N log N)` `json_dump` sort, `O(runs+chunk)` `moe_q8_entries`, `FADV_DONTNEED` + pad-only upload memset, and 0-ULP LDS/vectorized upgrades in `ops`, `route`, `recur`, `lsa`, `vit`, and `npu_pack`.
- **DeepSeek (`src/ds4/`, `kernels/attn*.hip`):**
  - Reclaimed ~0.85–1 GiB redundant scratch/resident memory; split `attn.hip` into `attn_{kv,score,score_dot4,select}.hip` and added `test_ds4_safety_gpu`.
  - 0-ULP optimizations: cross-layer `ckv_f`/`clist` caching, gated `any_unpack` & indexer/compressor fast paths, masked `dot4` indexer scoring, bitwise FP8/MXFP4 rounding + fused `rms`/`rope` FP4 (exhaustively verified across all 2³² F32 inputs), LDS trig caching, wave-shuffle prefix scans, ring-buffered DSpark fusions, coherent mapped overflow flag, and `L=32` fused Q8 round for `max_cnt <= 2`.
- **Qwen4 / Qwen3.8 (`src/q4x/`, `kernels/mm*.hip`, `kernels/attn_core*.h`, `kernels/q4x*.hip`):**
  - Fixed fail-closed overflow/stream drain on MTP/DFlash2/step errors, GGUF/DFlash/recur/PLE/QSA/MTP bounds, idempotent MTP seed/draft KV trim, and `h_seen` probe gating; added `test_q4x_safety_gpu`; reclaimed **2.3–2.9 GiB** VRAM via phase-aliased scratch and skipping unused Q8/MTP buffers.
  - 0-ULP decode & prefill optimizations: generalized `mm_group_swiglu` to `SL={32,64,128}` + adaptive `NR` across 16 MoE quant types; added `Q4_K`/`IQ4_XS` to dense `mm_gemm` with `SP=2` slabs; single-wave DeltaNet `SPLIT=8` (0 barriers) + arbitrary-`n` fused `q4x_ssm_prep_runs` + `y==NULL` `q4x_gated_norm`; 2-token packed `fa256_d4_dense2_kernel` (~45% faster dense causal `HD=256` attention); 256-thread register-cached `ix_pick_reg_kernel` (`~1.1 KB` LDS vs `34 KB`); coalesced GQA-tiled `attn_df` (0 spills) and 8-lane batched DFlash2.
- **Inkling-2 (`src/ink2/`, `kernels/ink2*.hip`):**
  - Hardened softcaps, `eps`/`tau`/`rope_base`, NaN/all-`-inf` guards, odd-aligned/subnormal KV5/KV8 quantization, pad-row zeroing, `ink2_moe_prep` fault gating, and fail-closed drain semantics; reclaimed **2.8–3.0 GiB** VRAM via phase-aliased scratch, shared DFlash2 `x16`, and lazy streamed-MoE staging.
  - 0-ULP optimizations: `L=16/32` fused `Q8_ACT_INK2` in `q8_experts`, prefill-gated `mm_group_swiglu_ink2` with `osmos_keep`, wave-parallel `kv8_wave`/`kv5_wave` + packed-f16 KV dequant, fused `ink2_attn_res`, register-shift-window `ink2_moe_conv`, 8-lane DFlash2 (`s_seed_all`), spill-free `attn_mtp`, ping-pong `ink2_mtp_markov_step_many`, and zero-barrier wave-owned `ink2_mtp_fold_pick_many`.
- **Hy4-flash (`src/hy4/`, `kernels/hy4*.hip`):**
  - Hardened geo/weights/alignment/NaN/non-fatal `kv_pool` OOM, added 6× compact checksummed marks via `state_parts`, chunked head upload (~45 MiB peak host RAM), and `test_hy4_{geo_,}safety[_gpu]`; reclaimed **2.3–4.4 GiB** VRAM by borrowing `f->scratch` for DFly2 and dropping dead duplicate buffers.
  - 0-ULP optimizations: fused `rms_hc_post + hc_dot`, widened `hy4_mla_q/out`, fused `ix_k_norm_put` & `route_tok_scored_q8`, `Q3_K`/`Q4_K`/`IQ4_XS` fused gate+up+round with count-bucket occupancy split, zero-spill MLA WMMA (`kMlaVRow=24`, aliased LDS), 2-launch chunked indexer top-k + persistent q-resident multi-run scoring, `MM_X16_ROWS_MAX=4096` whole-step prefill fusion, and −46 launches/draft on DFly2 (`hy4_mla_out_x16`, `hy4_dfly_cat_rms`, 2-launch `hy4_dfly_pick_fast`).
- **MiniCPM5 (`src/mc5/`, `kernels/q4x*.hip`, `kernels/attn_core*.h`):**
  - Fixed missing `osmos_keep` on non-INK2 `mm_group_tile_runs_swiglu`, KV/Q8/moe_tiles/64-bit attn bounds, `chat_mc5` JSON/tag escaping, and explicit `st_busy` drain tracking; added `test_mc5_{geo_,}safety[_gpu]`; reclaimed **~2.0 GiB** VRAM (phase-aliased scratch, dropped dead `j_attn`, exact attn scratch sizing, chunked `gpu_q8_rows` load).
  - 0-ULP optimizations: bank-conflict-free `attn_dec16` & `attn_df16`, 64-thread zero-LDS `q4x_qk_kv_put_runs`, vectorized `rms_add_rms` + fused `gather_sum_add_rms_x16` with inline tap write, single-launch `mm_x16_whole`, dead F32 write skips, cached `DfInvFreq`, `MAX_T`-specialized `q4x_df_markov_pick_embed`, and fused `q4x_df_conf_dots`.
- **LFM3 / `osmos1.7b` (`src/lfm3/`, `src/lsa/`, `kernels/lfm3*.hip`, `kernels/lsa.hip`, `kernels/attn_core_q35.h`):**
  - Split strict geo/weights validation (`geo.c`), unified NaN/Inf-propagating IEEE-rounded `Q8_0` in `block.h`/`kv_turn`, fixed `LsaCloser` slot-reuse race, added checksummed marks + cached identity + `sparse_from` decode split-invariance, hardened `chat_lfm3`/`chat_qwen_parse`, and added `test_lfm3_safety_gpu`; reclaimed **~0.8 GiB** VRAM via phase-aliased scratch and dropping unused `act`/`qr`/`kr`/LSA buffers.
  - 0-ULP optimizations: `mv.hip` `Q8` `cols==2048` tuning, fused 64T 2-barrier `qk_kv_put_norm128`, single-block LDS+DPP `attn_core_q35`, fused dense `mm_tokens_swiglu_x16`, 1-wave single-pass `fa128_win_single` (320 → 5 sliding launches), upgraded `fa_span_kernel`, dead F32 write skips, 8-wave parallel radix scan + wave-register bitonic sort + single-pass int4 gather + fused `lsa_index_kq_runs_gpu` in LSA, and batched 8-lane `lfm3_dflash_{seed,draft}_all`.

### Part 2 — `osmos-api` Safety, Zero Globals & Ergonomics (`tools/api/`, `tests/api/`)

- **Correctness & safety:** Fixed `JsonBuf` use-after-free on OOM, fail-closed `defuse()`, SSE keep-alive/disconnect stalls, bounded linger, non-blocking `engine_quit`, 4 MiB engine line cap, distinct vision `IMG` 4xx/503/500 statuses, typed 4xx/5xx error envelopes, linear `O(T)` answer scanner, and null media key stripping across SDK payloads.
- **Zero globals & modular layout:** Eliminated all mutable globals (`DialectStore`, `ApiIgnoreLog`, `boot_tag`), consolidated 5 family request files into `request_family.c`, and split oversized `config`/`http`/`engine`/`chat`/`main` modules behind strict DAG headers.
- **End-user ergonomics:** Added `--config <dir>` (auto-resolving `osmos.json`), `--flag=value`, `--check` dry-run validation, `--api-key` / `OSMOS_API_KEY` Bearer auth, `--max-body-mb <1..128>` (`32 MiB` default), `--port 0` + `--port-file`, `--host localhost` and IPv6 (`::1`, `::`), `GET`/`HEAD /v1/models/<id>`, `k`/`m` context suffixes, `completion_tokens_details.reasoning_tokens`, extended `/metrics`, and a startup summary line.
- **Tests:** Added pure-host `test_api_safety` C suite; hardened `tests/api/test_api.py` to **231/231** (0 skips, 0 temp-dir leaks, `--port 0`, SIGTERM teardown, ASan+TSan verified).

### Part 3 — `osmos-serve`, `Slots`, `fit` & Harnesses (`tools/serve/`, `src/serve/`, `src/run/fit.c`)

- **Protocol, scheduler & `fit` safety (`S1`–`S11`):** Checked `GEN` prefix before slicing; replaced `\x01` in-band error sentinel with typed `LineKind`; added self-pipe `SIGTERM`/`SIGINT` graceful shutdown and bounded `StdinReader` queue distinguishing OOM/EOF/IO; row-by-row NaN-immune rejected draft check; clean degradation on draft `osmos_kv_full` without uninitialized `memcpy`; rejected duplicate `GEN` keys and malformed numbers while preserving first valid `rid`; stripped drafts before Tier-4 eviction and counted answer-token page in admission; fixed `fit.c` `meminfo` `O_CLOEXEC`, cap clamping, and stale-hint clears.
- **Hardened `Slots` (`src/serve/slots_fs.c`, `slots_put.c`):** Moved static stamp into `Slots`, reused `osmos/model/fnv.h`, added per-identity non-blocking `flock`, switched to `dirfd`/`openat`/`O_NOFOLLOW`/`O_EXCL` with `0600`/`0700` modes, verified full hash+bounds before foreign-file checks, atomic non-destructive slot replacement, zero-copy meta streaming, and `O(1)` RAM/disk byte accounting. Moved `fsync(dirfd)` out of per-file `slots_commit_tmp()` into `slots_dir_sync()` called once at `slots_flush()`, preserving crash safety while eliminating mid-batch `btrfs` directory-sync stalls during SSD swaps.
- **XDG `v2` fit-hint cache (`tools/serve/fit_hint.c`):** Moved auto-fit hints out of model directories into `$XDG_CACHE_HOME/osmos/fit/` (`--fit-cache` override) using a checksummed `v2` format keyed by `realpath` + GPU identity, `O_NOFOLLOW` reads, atomic `mkostemps`+`fsync`+`rename` writes, and stale `.tmp` cleanup.
- **Shortest-remaining-first (`SRPT`) multi-chunk prefill scheduler (`tools/serve/multi.c`, [#112](https://github.com/mrsirg97-rgb/libosmos/issues/112)):** Replaced round-robin 4K chunk interleaving across concurrent `READING` lanes with shortest-remaining-tokens-first (oldest-admission tie-break, capping deferral of the oldest `READING` lane at `SERVE_SHORT_STREAK_MAX = 4` pieces for zero starvation). On `qwen38-ud-iq3_xxs` at full `512K` context (`--parallel 8`, 8 simultaneous cold `8.5K` prompts, `100%` resident thanks to `v0.29.0`'s `2.9 GiB` VRAM reclamation), first-stream TTFT drops **`31.66 → 7.65 s` (4.14× faster; `rid=1` `61.30 → 7.65 s`, 8.0× faster)**, p50 TTFT drops **`48.59 → 38.73 s` (−20.3%)**, and mean TTFT drops **`46.50 → 34.63 s` (−25.5%)** with **8/8 0-ULP bit-exact** outputs.
- **Modularity, UX & harnesses:** Split `tools/serve` into `cli`, `fit_hint`, `proto`, `stdin_reader`, `kv_sched`, `conv_read`, and `round_plan`; added `--drafter` alias, `Nk`/`Nm` suffixes, grouped `--help`, refcounted zero-copy `ServeRows` image cache, cached `O(lanes)` `multi_kv_free`, and 0-ULP ending-lane seed skip on reads-apart families. Hardened all 15 `tools/serve/*.py` scripts around `drive.py` context managers, `--config`, `TemporaryDirectory`, dual `steady`+`clean` metrics in `decode_bench.py`, and exact per-token timestamp `clean_decode()` in `throughput_bench.py`; added pure-host `test_serve_safety`. Narrowed `README.md` build requirements to ROCm/HIP 7.15+ (avoiding ROCm 7.2 `mm` f16 overflow per [#112](https://github.com/mrsirg97-rgb/libosmos/issues/112)).

### Behaviour changes (degenerate inputs and the public header; finite inputs' bits unchanged)

- **Q8_0 / lane rounding:** a block whose largest magnitude is above 0 but below ~3.7e-37 (its inverse scale overflows) now rounds to all zeros; before, `x * inf` was cast to int8 (undefined: saturated or NaN-derived bytes). CPU lane and GPU change together.
- **FP8 / FP4 blocks with a NaN:** `fp8_block`, `fp8_block_coded` and `fp4_kernel` now give the whole block NaN; before, a NaN was clamped to `-448 * s`. `fa_fold_coef` and the MLA split no longer produce NaN when every key is masked; `lane_exp(x < -104)` returns `+0` directly (the bits it already gave).
- **`include/osmos/run/engine.h`:** `osmos_batch_spans`, `osmos_sample` and `oseq_mark_is_state` removed (no in-tree callers; an API break for outside ones).
- **Stricter loads:** q4x refuses `ssm.conv_kernel` / `ple.conv_kernel` of 1 (the DeltaNet prep reads 4 taps).
- **`osmos-api`:** a `drafter` without `drafted_budget_gib` now sizes with `budget_gib` (was `--budget auto`); `max_tokens` is validated even beside `max_completion_tokens`; `/health` refuses a request body (400); an `--api-key` / `OSMOS_API_KEY` with edge whitespace is refused, and `OSMOS_API_KEY` is not passed on to `osmos-serve`.

### Verification & Strix Halo `performance`-mode Benchmarks (All 11 Shipped Packs)

- **Verification:** `make asan` (ASan+LSan+UBSan), `make tsan` (TSan), `make tests`, `tools/install/test_install.py` (**98/98**), `tests/api/test_api.py` (**231/231**, 0 skips), `make gpu-tests` (**139/139 PASS**), and **6-family / 9-pack 0-ULP bit-exact verification vs `v0.28.1`** (0 token diffs across plain, drafted, and `--parallel 2`; **8/8** exact vs `v0.18.0` `session-180` on `osmos1.7b`, `inkling-2-mini`, `hy4-flash`, and `osmos-evo-1017`).
- **Context-depth prefill (`4K → 128K/256K`, `v0.29.0`):** `osmos1.7b` **8,548 → 5,857 tok/s (+23–57%)**; all three `qwen4-35b-a3b` packs break **2,000+ tok/s** (`2,065 / 2,051 / 2,045` @ 4K through `1,818 / 1,804 / 1,767` @ 256K, **+5–8%**); `hy4-flash` **658 → 613 tok/s (+14–60%)**; `osmos-evo-1017` **426 → 615 → 602 tok/s (+12–19%)**; `osmos-evo-inkling` **388 → 267 tok/s (+10–17%)**; `inkling-2-mini` **1,506 → 809 tok/s (+4–11%)**; `minicpm5` **4,363 → 537 tok/s**; `qwen38-ud-iq3_xxs` **1,190 → 1,119 tok/s**; `gsq-rco-coder` **740 tok/s** @ 64K.
- **4×8 concurrent coding agents (`agent_bench.py`, 32/32 turns, 10/10 new records):** `osmos1.7b` **56.5 s (−25.2%)**, `qwen4-gsq` **95.4 s (−4.8%)**, `qwen4-q4` **98.9 s (−2.2%)**, `minicpm5` **99.5 s (−2.2%)**, `qwen4-fp8` **106.6 s (−6.8%)**, `inkling-2-mini` **144.5 s (−4.4%)**, `qwen38-ud-iq3_xxs` **149.2 s (−19.0%)**, `gsq-rco-coder` **294.4 s (−1.7%)**, `hy4-flash` **321.9 s (−10.3%)**, `osmos-evo-1017` **399.5 s (−11.9%)**.
- **Pure multi-stream decode (`decode_bench.py`, 0 hash diffs):** `osmos1.7b` `S=8` **606.8 tok/s (+11.4%)**, `qwen4-fp8` drafted `S=8` **214.4 tok/s (+7.5%)**, `qwen4-gsq` `S=1/8` **146.2 / 357.0 tok/s** (`384.4` steady), `qwen4-q4` **100.2 / 290.2 tok/s** (`305.8` steady), `gsq-rco-coder` drafted `S=8` **78.3 tok/s (+7.1%)**, `osmos-evo-1017` drafted `S=8` **65.8 tok/s (+3.6%)**, `hy4-flash` drafted `S=8` **54.3 tok/s (+4.2%)**, `osmos-evo-inkling` `S=4` **28.9 tok/s (+7.4%)**.
- **Coding session replay (`session_bench.py --fast`, 18/18 replays, 144/144 steps, 0 diffs) & VRAM reclaimed:** `osmos1.7b` **103.8 tok/s** (`7.5 s`, `5.5 GiB` **−0.8 GiB**), `qwen4-gsq` **134.5 / 150.6 greedy** (`23.5 GiB` **−2.3 GiB**), `qwen4-q4` **122.7** (`23.6 GiB` **−2.3 GiB**), `qwen4-fp8` **79.9 / 85.1 greedy** (`26.0 GiB` **−2.3 GiB**), `minicpm5` **76.1** (`12.0 GiB` **−2.0 GiB**), `inkling-2-mini` **81.5 / 87.3 greedy** (`28.0 GiB` **−2.8 GiB**), `qwen38-ud-iq3_xxs` **72.8** (`24.2 s`, `49.6 GiB` **−2.9 GiB**), `hy4-flash` **36.0** (`22.7 GiB` **−4.4 GiB**), `osmos-evo-inkling` **36.0** (`86.8 s`, `21.4 GiB` **−3.0 GiB**).
- **SSD-slot multi-conversation throughput (`throughput_bench.py`, exact per-token timestamp `clean_decode` + `slots_dir_sync`):** `osmos1.7b` **561.1 tok/s** (`37.1 s` **−18.1%**), `qwen4-gsq` **362.1**, `qwen4-q4` **283.8**, `qwen4-fp8` **235.5**, `minicpm5` **215.5** (`91.1 s`), `qwen38` **120.0**, `inkling-2-mini` **81.5**, `gsq-rco-coder` **78.0**, `osmos-evo-1017` **60.6** (`446.8 s` **−14.0%**), `hy4-flash` **54.6** (`311.8 s` **−5.3%**), `osmos-evo-inkling` `S=4` **32.5** (`256.6 s` **−19.4%**).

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
