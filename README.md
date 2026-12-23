# libosmos

Local AI inference engine in C, HIP, and CUDA for **AMD Strix Halo (128 GB)** and **NVIDIA Blackwell / CUDA GPUs**. No Python at runtime.

Run 1.7B–768B models at 256K–1M context — including multiple concurrent coding agents — behind a single OpenAI-compatible HTTP server (`osmos-api`). Every output is **bit-exact** across 1–16 concurrent streams, plain or speculatively drafted.

> ### This fork: what it adds to upstream libosmos
>
> [aiordanescu/libosmos](https://github.com/aiordanescu/libosmos) branch **`strix`** tracks upstream
> [mrsirg97-rgb/libosmos](https://github.com/mrsirg97-rgb/libosmos) tag `v0.37.0` (`7ba31410`).
> Our Strix Halo runs one model at a time on port 8081. Muse-Glimmer-1.5-30B uses W4A8,
> DFlash-2, vision and the `--liberated` adapter. Qwen4-35B-A3B uses stock GSQ-RCO IQ3_XXS, inline MTP and vision.
> Both use one lane and 1M context. DeepSeek-V4.1-Flash-1214 uses `osmos-evo-1214-s`,
> DSpark, external MXFP8 Engram, the 20.8 KB `--liberated` adapter, `--q5k-dense` and `--int4-dense` at 128K.
> NemoChonk-Nano-95B uses upstream's `nemochonk-nano-liberated` pack with `--q8-dense`, inline MTP and vision, one lane and 1M context.
> Each feature lands upstream through its own PR; every feature merged into `strix` updates this table in the same push.
>
> | Feature | What it does | Measured (Strix Halo) | Upstream |
> |---|---|---|---|
> | Nemotron-Labs-Cascade-3-30B-A3B (experimental) | NVIDIA's Mamba-2, attention and MoE model (18.9 GB) in [its own engine process](tools/cascade3/README.md), started by `osmos-api`: chats, tools, sampling, one conversation at a time. Not one of our stacks | 279-token prompt: first token 0.55 s, then 53 tok/s; 131,084 tokens read in 423 s | [#155](https://github.com/mrsirg97-rgb/libosmos/pull/155), in review |
>
> Upstream now (were this fork's rows): `--liberated` for DeepSeek-1214 (#157) and Muse-Glimmer (#161), generalized to every family as a runtime adapter
> (#166, `--adapter`) in v0.37.0; a cancelled long read that goes on from its last kept state (#163) in v0.35.4; the start two chats share kept as its own saved conversation (#159, #160;
> opt-in there, `--slot-shared`, and on for our DeepSeek stack) in v0.35.2; Qwen4's DFlash2 drafter (#123) and a DFlash2 drafter beside a looped core
> (#124) in v0.29.1; IQ3_S and the `qwen4-35b-a3b-gsq-iq3xxs` pack (#119) in v0.28.1; Qwen's 2026-12-07 MTP head
> (#116) and osmos-api `served_name` / `ignore_fields` (#117) in v0.27.1; image input, the contract (#115) and the
> native encoder (#114) in v0.28.0. Our prompt-path gate/up/SwiGLU fusion (#125) was superseded by v0.29.0's
> `mm_group_swiglu` kernels.

---

## Quick start

### 1. One-time Linux setup (Strix Halo 128 GB)

Unlock ~113 GiB of unified memory for the GPU (Linux defaults to a lower TTM cap):

```sh
echo 'options ttm pages_limit=29637704' | sudo tee /etc/modprobe.d/ttm.conf
# Reboot once to apply
```

Clone and verify your environment (ROCm 7.15+, TTM limit, `O_DIRECT`, power profile, disk):

```sh
git clone --recursive https://github.com/mrsirg97-rgb/libosmos.git
cd libosmos
python3 tools/install/osmos_install.py --doctor
```

> **Cooling:** keep the machine raised in open air. Sustained runs on a warm desk can throttle the GPU to ~925 MHz; open air holds ~2.6 GHz.

### 2. Install a model and start serving

Each command compiles the engine, downloads a SHA-256-verified pack, writes its defaults, and starts `osmos-api` on `http://127.0.0.1:8091`:

| Pack | Model | Size · Context | Install & serve |
| --- | --- | --- | --- |
| `muse-glimmer-1.5` | Muse-Glimmer-1.5-30B *(Meta dense W4A8 + DFlash2 + ViT-G/14)* | 17.6 GB · 1M | `python3 tools/install/osmos_install.py muse-glimmer-1.5 --serve` |
| `nemochonk-nano --q8-dense` | NemoChonk-Nano-95B *(Mistral 5, Q8_0 dense + MXFP4/MXFP8)* | 61.6 GB · 1M | `python3 tools/install/osmos_install.py nemochonk-nano --q8-dense --serve` |
| `nemochonk-nano-liberated` | NemoChonk-Nano-95B-liberated *(Mistral 5, lossless MXFP4 + BF16/Q8/Q5_K)* | 58.5 GB · 1M | `python3 tools/install/osmos_install.py nemochonk-nano-liberated --serve` |
| `nemochonk-nano-liberated-q1` | NemoChonk-Nano-95B-liberated *(QAT `IQ1_M` + `--kv-q4`, fits 1×32 GB GPU)* | 31.0 GB · 1M | `python3 tools/install/osmos_install.py nemochonk-nano-liberated-q1 --serve` |
| `nemochonk-flash --q5k-dense` | NemoChonk-Flash-422B *(Mistral 5, 24B active, Q5_KR + MXFP4)* | 265 GB · 1M | `python3 tools/install/osmos_install.py nemochonk-flash --q5k-dense --serve` |
| `osmos35b` | osmos35b (Q2 QAT + Q8 dense) | 57.5 GB · 1M | `python3 tools/install/osmos_install.py osmos35b --serve` |
| `qwen4-35b-a3b-gsq-iq3xxs` | Qwen4-35B-A3B (GSQ-RCO) | 56.5 GB · 1M | `python3 tools/install/osmos_install.py qwen4-35b-a3b-gsq-iq3xxs --serve` |
| `qwen4-35b-a3b-q4` | Qwen4-35B-A3B (Q4) | 65 GB · 1M | `python3 tools/install/osmos_install.py qwen4-35b-a3b-q4 --serve` |
| `qwen4-35b-a3b-fp8` | Qwen4-35B-A3B (Lossless FP8) | 81 GB · 1M | `python3 tools/install/osmos_install.py qwen4-35b-a3b-fp8 --serve` |
| `osmos-evo-inkling` | Inkling-2-Small | 158 GB · 512K | `python3 tools/install/osmos_install.py osmos-evo-inkling --serve` |
| `osmos-evo-1214-s --q5k-dense` | DeepSeek-V4.1-1214 768B *(Strix 128 GB flagship)* | 336 GB · 1M | `python3 tools/install/osmos_install.py osmos-evo-1214-s --q5k-dense --serve` |
| `ud-iq1_m-1214` | DeepSeek-V4.1-1214 768B *(Unsloth UD-IQ1_M)* | 347 GB · 1M | `python3 tools/install/osmos_install.py ud-iq1_m-1214 --serve` |
| `osmos-evo-1214` | DeepSeek-V4.1-1214 768B *(Q2 floor)* | 362 GB · 1M | `python3 tools/install/osmos_install.py osmos-evo-1214 --serve` |
| `ud-q2_k_xl-1214` | DeepSeek-V4.1-1214 768B *(Unsloth UD-Q2_K_XL, zero 1-bit)* | 407 GB · 1M | `python3 tools/install/osmos_install.py ud-q2_k_xl-1214 --serve` |
| `inkling-2-mini` | Inkling-2 26B | 20 GB · 1M | `python3 tools/install/osmos_install.py inkling-2-mini --serve` |
| `minicpm5` | MiniCPM5-15B | 17 GB · 512K | `python3 tools/install/osmos_install.py minicpm5 --serve` |
| `osmos1.7b-q8` | osmos1.7b (Q8_0 + DFlash2) | 2.0 GB · 512K | `python3 tools/install/osmos_install.py osmos1.7b-q8 --serve` |
| `osmos1.7b-q4` | osmos1.7b (Q4_0-QAT + DFlash2) | 1.3 GB · 512K | `python3 tools/install/osmos_install.py osmos1.7b-q4 --serve` |

> **DeepSeek-V4.1-1214 `--q5k-dense` overlay:** the opt-in 4.25 GB `Q5_K` dense overlay (`--q5k-dense`) works across all DeepSeek-V4.1-Flash-1214 packs (including `ud-q2_k_xl-1214` and lossless) without modifying base shards (`−0.8` to `−2.5 GiB` GPU memory). It is **recommended on `osmos-evo-1214-s`** (wins across greedy, sampled, plain, and multi-stream), on **`ud-q2_k_xl-1214`** (**32.1 tok/s** sampled / **34.3 tok/s** greedy), and on **`ud-iq1_m-1214`** for greedy / plain / S=4–8 workloads; on `osmos-evo-1214`, keep stock `Q8_0`/`Q6_K` dense (default) for greedy and multi-stream drafted workloads (`--q5k-dense` mainly helps sampled single-stream and long-context prefill there).
>
> **502 GB 100% Lossless DeepSeek-V4.1-Flash-1214 (`tools/convert/ds4_lossless_gguf.py`):** repack official `deepseek-ai/DeepSeek-V4.1-Flash-1214` safetensors bit-for-bit into standalone `MXFP4` routed experts + `MXFP8` dense + `BF16` embed/head (`299 GB` weights + shared `203 GB` lossless `MXFP8` Engram via `--engram`, zero quantization/pruning) and run locally on Strix Halo 128 GB at **12.0–13.6 tok/s** drafted (**15.2 tok/s** with opt-in `--q5k-dense`).
>
> **Meta Muse-Glimmer-1.5-30B (`muse-glimmer-1.5`):** SHA-256-pinned directly to Meta's official Apache 2.0 GGUFs (`meta-models/Muse-Glimmer-1.5-30B-GGUF`, zero re-hosting: `15.7 GB` INT4-QAT `Q4_K` trunk + `1.88 GB` DFlash-2 `B=16` drafter + opt-in `1.66 GB` `--vision` ViT-G/14 `mmproj`). Uniform `gs=256` `Q4_K` tensors across both the 30B trunk **and** all 36 DFlash-2 drafter layers repack in-place to tiled `FQ4` for native `gfx1151` **`W4A8`** (FIFO-pipelined double-buffered `v_wmma_i32_16x16x16_iu8` B-in-LDS + `M=2..16` LDS-buffered verify kernel + 1-pass split-wave SwiGLU + 8-subblock burst `sudot4` + async batched seeding + quantized `axsum` error cancellation: **`KLD 0.00040`** `F16` KV / **`0.00053`** `--kv-q8` / **`0.0082`** default `Q4_1` KV vs `W4A16`, `--no-int8` fallback), paired with hybrid 39× SWA-2048 `F16` + 13× Global NoPE paged **`Q4_1` KV** (**`4.06 GiB @ 1M`**, incremental SWA ring wrap, `WPE=8` 2× occupancy, union-LDS coalesced `float4` split-K merge, and 32 MB MALL-sized flush batches). Fits **100% all-resident at 1M context** in **`23.1 GiB`** (`19.9 GiB` plain), hitting **`114.3 tok/s`** greedy / **`95.3 tok/s`** sampled (`14.6` plain = **7.8×**) single-stream coding session (`31.0–31.6 s` wall), **`57.8 / 86.8 / 132.4 / 174.4 tok/s`** (`S=1/2/4/8` drafted, `142.3` clean, **`111.1`** plain `S=8`), **`662 tok/s`** 4K / **`480 tok/s`** 128K / **`392 tok/s`** 256K / **`351 tok/s`** 340K prefill (`−6.6%` decode drop `4K→128K`, `−12.8%` `4K→340K`), **`10/10` planted + `1/1` unplanted** EN+ZH subtle-needle recall at `128K`–`258K`, and **`92.1% HumanEval-164`** (`151/151` finished) / **`98.0% GSM8K-100`**, plus Harmony ATEM reasoning (`low`/`medium`/`high`/`xhigh`, pack default `high`), tool calling, and native GPU ViT-G/14 vision (`4096`-token Lanczos-3 + PNG alpha-over-white compositing, `264 ms` @ `448×448`).
>
> **Mistral 5 (`nemochonk-nano` 95B-A7B & `nemochonk-flash` 422B-A24B):** SHA-256-pinned packs on Hugging Face (`mrsirg97-rgb/NemoChonk-Nano-95B-A7B-Preview-GGUF` & `mrsirg97-rgb/NemoChonk-Flash-422B-A24B-Preview-GGUF`, lossless `MXFP4` routed experts + `BF16` GDP/dense/latent/`lm_head` (attention/shared: `MXFP8` on Nano, `BF16` on Flash) + inline MoE MTP drafter + Tekken v15, plus standalone converter `tools/convert/m5_gguf.py`). **Nano-95B** fits all-resident at **1M context** in **`60.1 GiB`** (`--q8-dense`, 4K `mean_KL 0.00044`) / **`62.4 GiB`** (lossless) / **`64.2 GiB`** (`--int4`, `KLD 0.117`) at **`63.8 tok/s`** sampled (`61.4` greedy, **`19.5–20.1 s`** wall on `--int4`; **`59.6 tok/s`** greedy / **`59.1 tok/s`** sampled, **`19.9–20.6 s`** wall on `--q8-dense`) coding session, **`2,067 / 1,184 / 800 tok/s`** (`--int4`) & **`2,007 / 1,108 / 721 tok/s`** (`--q8-dense`) 4K/512K/1M prefill, **`154.0 / 198.8 tok/s`** (`--int4`) & **`151.1 tok/s`** (`--q8-dense`, `S=8`) drafted decode, **10/10 planted + 1/1 unplanted multi-needle recall @ 1,015K** (`--int4` & lossless at `30.9–31.4 tok/s`), and **95.1–96.3% HumanEval-164** / **97.0–99.0% GSM8K-100**. **Flash-422B** (`237.4 GiB` lossless, 512 experts × 10 active) streams over NVMe with `osmos-picks.bin` + prefill router read-ahead at **1M context** (`40.9–58.9 GiB` min RAM; opt-in **`--q5k-dense`** repacks to coalesced `Q5_KR` on GPU at **`KLD 0.0160`**, freeing `~17 GiB` VRAM for `42.4%` resident = `86.7%` hit rate @ 108 GiB), reaching **11.7 tok/s** (`10.0` plain, `171.2 s` wall) coding session, **188.1 tok/s** 5,980-tok plain TTFT, and **12.7 tok/s** `S=4` plain (`11.6` drafted). Both packs support **`--q8-dense`** (state-boundary & MoE latent kept in `BF16`) and **`--vision`** (`BF16` Pixtral 30L).
>
> **Engine-Wide Runtime Liberation (`--adapter` / `--liberated`) & On-Device Extractor (`tools/convert/extract_adapter.py`):** apply rank `1..8` residual-direction adapters at runtime across **all 8 model families** (`muse-glimmer`, `deepseek41`, `mistral5`, `qwen4exp`, `minicpm5_moe`, `lfm3`, `hy_v4_flash`, `inkling2`) without touching or re-quantizing base weights — exact F32 orthogonal projection (`ops_project`, 0 spills, 0-ULP batch-size & `plain == drafted` invariant, ~`0.02–5 MiB` VRAM, composes cleanly with `--q5k-dense`, `--q8-dense`, and `--int4`/`--int4-dense`). Tune strength, active rank prefix, or layer range live via `--adapter-strength`, `--adapter-rank`, and `--adapter-layers` (or in `osmos.json`), convert any family's refusal-direction LoRA with `tools/install/adapter_lora.py`, or extract a multi-rank adapter directly on GPU from 32 contrastive prompt pairs in seconds with `python3 tools/convert/extract_adapter.py <model.gguf> <out.gguf> --rank 4`. On **DeepSeek-V4.1-Flash-1214**, `--liberated` now ships a **20.8 KB** runtime adapter across all 4 packs (`KLD 0.0216`, `96.17%` top-1, `1/10` JBB refused vs `10/10` stock, `~3%` plain decode).
>
> **Whole-engine dynamic dense quantization & on-device calibration (`--q8-dense`, `--q5k-dense`, `--calib`):** pass `--q8-dense` or `--q5k-dense` to **any pack across all 8 families** to quantize eligible high-precision dense weights on the fly on GPU at load time (streaming chunk-by-chunk directly into `Q8_0` or coalesced 16×256 tiled `Q5_KR` — **0 GB extra downloads**, never up-quantizing weights already at or below target bpw, and preserving each family's sensitive state-boundary projections in source precision). Pair `--q5k-dense` with **`--calib <imatrix.gguf>`** generated in 0.4–4 s on device via `make calibrate-dense` / `tools/convert/calibrate_dense.py` (100% `llama.cpp`-compatible GGUF v3 imatrix) to cut held-out `Q5_KR` KLD by **−9% to −36%** on 10 of 11 benchmarked AMD packs (`nemochonk-nano`: `−2.29 / −3.28 GiB`, `KLD 0.0020 / 0.0054`, **`+32–60%`** S=1 plain & **`66.2 tok/s`** / **`18.7 s`** agent session; `nemochonk-q1`: **`25.02 GiB`**, **`71.9 tok/s`** / **`18.3 s`** session, **`149.0 tok/s`** S=8 drafted with `--q8-dense`; `qwen4-35b-a3b-fp8`: `−1.67 / −2.29 GiB`, `KLD 0.0110 / 0.0301`, **`+35–55%`** S=1 plain & **`117.6 tok/s`** session; `minicpm5`: `−0.37 GiB`, `−36.5%` KLD, **`82.1 tok/s`** / **`14.6 s`** session & **`296.0 tok/s`** S=8 drafted; `inkling-2-mini`: `−0.95 / −1.17 GiB`, `KLD 0.0019 / 0.0036`, **`+33%`** S=1 plain; strict 0-ULP `plain == drafted` & `0` leaked GPU bytes; `--q5k` decode/session speeds measured prior to keeping K/V in source precision, within ~5% after).
>
> **Whole-engine opt-in W4A4 (`--int4` / `--int4-dense`):** pass `--int4` to any pack (all 8 families) to repack eligible dense projections and routed MoE experts in-place on GPU to `W4H32` (`RHT32` Walsh-Hadamard rotation + `gs=32` signed INT4, native `gfx1151` `iu4` WMMA, 0-ULP bit-exact across `S=1..16` and drafted/plain) while keeping state-boundary projections (`K/V`, post-mixer outputs, and residual/indexer/control gates) in source precision — cutting VRAM up to **1.70×–1.83×**, lifting decode **+28–72%**, and lifting long-context prefill up to **+28%** (`qwen4-35b-a3b-fp8 --int4`: `37.8 → 22.2 GiB`, **`102.4 / 115.8 tok/s`** coding session, **`87.1 / 324.3 tok/s`** drafted `S=1/8`, **`2,901 / 2,576 tok/s`** 4K/128K prefill, **`99.0%` GSM8K / `92.1%` HE**; `minicpm5 --int4`: `16.3 → 9.6 GiB`, **`91.0 / 97.9 tok/s`** session, **`131.5 / 410.5 tok/s`** drafted `S=1/8`, **`4,997 tok/s`** 4K prefill, **`97.0%` GSM8K / `78.7%` HE**; `nemochonk-nano --int4`: **`63.8 / 61.4 tok/s`** session, **`54.9 / 154.0 / 198.8 tok/s`** drafted `S=1/8/16`, **`2,067 / 1,794 / 800 tok/s`** 4K/128K/1M prefill, **10/10 · 1/1 @ 1M needle recall**, **`99.0%` GSM8K / `95.1%` HE**). On oversized MoEs whose W4H32 experts don't fit in RAM, `--int4` refuses cleanly with exact byte counts; pass **`--int4-dense`** to keep routed experts in source precision.

<details>
<summary>All 20 packs &amp; installer flags (<code>--int4</code>, <code>--int4-dense</code>, <code>--q5k-dense</code>, <code>--q8-dense</code>, <code>--calib</code>, <code>--dflash2</code>, <code>--vision</code>, <code>--recur</code>, <code>--liberated</code>, <code>--npu</code>)</summary>

| Pack | Size | Context | Notes |
| --- | --- | ---: | --- |
| `muse-glimmer-1.5` | 15.7 GB + 1.88 GB DFlash2 *(+1.66 GB `--vision`)* | 1M | Official Meta dense 30B INT4-QAT (`W4A8` `FQ4` trunk + `FQ4` DFlash-2 `B=16` + hybrid F16 SWA-2048 & `Q4_1` paged global KV; **23.1 GiB all-resident @ 1M**, **114.2** greedy / **95.3** sampled session, **174.4 tok/s** `S=8`, **662 / 480 / 392 / 351 tok/s** 4K/128K/256K/340K prefill, **98.0% GSM8K**); supports `--vision` (ViT-G/14), `--liberated` (27 KB runtime adapter) |
| `nemochonk-nano` | 58.5 GB *(+3.1 GB `--q8-dense`, +3.3 GB `--vision`)* | 1M | Lossless Mistral 5 95B-A7B (`MXFP4` experts + `MXFP8` attn/shared + `BF16` GDP/dense + inline MoE MTP; **60.1–64.2 GiB all-resident @ 1M**, **63.8 tok/s** session / **154.0** (`198.8` @ `S=16`) drafted / **2,067 / 800 tok/s** 4K/1M prefill w/ `--int4`, **10/10 · 1/1 @ 1M needle recall**, **95.1–96.3% HumanEval** / **97.0–99.0% GSM8K**); supports `--int4`, `--q8-dense`, `--vision` |
| `nemochonk-nano-liberated` | 58.5 GB *(+3.1 GB `--q8-dense`, +2.0 GB `--q5k-dense`, +3.3 GB `--vision`)* | 1M | Liberated lossless Mistral 5 95B-A7B (`MXFP4` routed experts + `BF16` dense + inline MoE MTP); supports `--int4`, `--q8-dense`, `--q5k-dense`, `--vision` |
| `nemochonk-nano-liberated-q1` | 31.0 GB *(+2.0 GB `--q5k-dense`, +3.1 GB `--q8-dense`, +3.3 GB `--vision`)* | 1M | Single-32 GB GPU 95B-A7B (`QAT-IQ1_M` routed experts + `Q5_K` dense overlay + native `--kv-q4` paged KV: **28.4 GiB @ 128K** on 1×RTX 5090, **216.9** drafted `S=1` / **521.7 tok/s** plain `S=8`, **46.9 s** 4×8 agents; on Strix Halo **30.6 GiB all-resident @ 1M**, **156.0** (`181.5` @ `S=16`) drafted / **135.2** (`176.3` @ `S=16`) plain, **137.2 s** 4×8 agents, **144.5 tok/s** SSD tput `S=8`) |
| `nemochonk-flash` | 254.9 GB *(+10.3 GB `--q5k-dense`, +15.9 GB `--q8-dense`, +3.4 GB `--vision`)* | 1M | Lossless Mistral 5 422B-A24B (512 experts × 10 active, `MXFP4` experts + `BF16` attn/shared/GDP/dense + inline MoE MTP + `osmos-picks.bin`; **11.7 tok/s** session / **188 tok/s** TTFT w/ `--q5k-dense`, `KLD 0.016`); supports `--q5k-dense`, `--q8-dense`, `--vision` |
| `osmos35b` | 16.6 GB + 41 GB Engram (SSD) | 1M | Q2_0-QAT + 6 FP8 layers + Q8_0 dense (~34 GiB all-resident); liberated + post-trained; supports `--dflash2`, `--vision`, `--recur` |
| `qwen4-35b-a3b-gsq-iq3xxs` | 15.5 GB + 41 GB Engram (SSD) | 1M | Fastest 35B MoE (~29 GiB RAM); supports `--dflash2`, `--vision`, `--recur` |
| `qwen4-35b-a3b-q4` | 23.7 GB + 41 GB Engram (SSD) | 1M | Fast Q4 Qwen4 (~37 GiB RAM); supports `--dflash2`, `--vision`, `--recur` |
| `qwen4-35b-a3b-fp8` | 39.8 GB + 41 GB Engram (SSD) | 1M | Lossless FP8 weights (~58 GiB RAM); supports `--dflash2`, `--vision`, `--recur`, `--liberated` |
| `osmos-evo-inkling` | 158 GB + 1.3 GB drafter | 512K | Inkling-2-Small (`Q8` KV) |
| `inkling-2-mini` | 20 GB + 0.4 GB drafter | 1M | All-resident 26B (`-liberated`, `-liberated-s` variants available) |
| `minicpm5` | 16 GB + 0.86 GB DSpark | 512K | All-resident `Q8_0` 15B MoE |
| `osmos1.7b-q8` | 1.85 GB + 0.19 GB DFlash2 | 512K | Fast `Q8_0` 1.7B helper (`Q4_0-QAT` DFlash2 + 512K D-LSA, ~8.1 GiB GPU); supports `--npu` |
| `osmos1.7b-q4` | 1.11 GB + 0.19 GB DFlash2 | 512K | Fastest `Q4_0-QAT` 1.7B helper (`Q4_0-QAT` DFlash2 + 512K D-LSA, ~7.5 GiB GPU; **302 tok/s** single-stream) |
| `osmos-evo-1214-s` | 124.7 GB + 203 GB Engram + 4.7 GB DSpark | 1M | Strix Halo 128 GB flagship 768B DeepSeek-V4.1-1214 (all 384 experts: `IQ1_S`/`IQ2_XXS` routed + `Q8_0`/`Q6_K` dense; supports `--q5k-dense`, `--liberated` 20.8 KB runtime adapter — composable) |
| `ud-iq1_m-1214` | 139.8 GB + 203 GB Engram + 4.7 GB DSpark | 1M | Unsloth 768B DeepSeek-V4.1-1214 `UD-IQ1_M` (`IQ1_S`/`IQ2_XXS`/`IQ2_XS`/`IQ2_S`, zero `IQ1_M`; **97.0% HumanEval**; shares Engram & DSpark; supports `--q5k-dense`, `--liberated`) |
| `osmos-evo-1214` | 154.8 GB + 203 GB Engram + 4.7 GB DSpark | 1M | Quality-flagship 768B DeepSeek-V4.1-1214 (zero 1-bit: `IQ2_XXS`/`IQ2_XS`/`Q2_K` experts + `Q8_0`/`Q6_K` dense; shares Engram & DSpark; supports `--q5k-dense`, `--liberated`) |
| `ud-q2_k_xl-1214` | 199.6 GB + 203 GB Engram + 4.7 GB DSpark | 1M | Unsloth 768B DeepSeek-V4.1-1214 `UD-Q2_K_XL` (`2.89 bpw`, zero 1-bit: `MXFP4`/`IQ3_S`/`IQ3_XXS`/`IQ2_S`/`IQ2_XS`/`IQ2_XXS` experts + `Q8_0`/`Q6_K` dense; shares Engram & DSpark; `guess=ON` + lookahead default; supports `--q5k-dense`, `--liberated`, `--npu`) |

Nemotron-Labs-Cascade-3-30B-A3B (Mamba-2, attention and MoE; 18.9 GB) runs on Strix Halo from its own engine process, experimental and not an installer pack: [tools/cascade3](tools/cascade3/README.md).

> **Deprecated installer packs (`v0.34.3`):** `hy4-flash`, `osmos-evo-hy4`, `osmos-evo-1017`, `osmos-evo-1017-fast`, `ud-iq1_s`, `ud-iq1_m`, `ud-iq2_xxs`, `gsq-rco-coder`, `gsq-rco-coder-uncensored`, `qwen38-ud-iq3_xxs`, and `qwen38-ud-q4_k_xl` (plus alias `osmos-evo-a`) are retired from the installer catalog (`osmos_install.py` prints a clear migration hint). All engine, kernel, dialect, and test support remains intact for existing local packs.

Installer flags:
- `--int4`: opt-in **whole-engine W4A4** (`W4H32`: deterministic `RHT32` Walsh-Hadamard rotation + `gs=32` symmetric signed INT4 at `4.50 bpw`, native `gfx1151` `v_wmma_i32_16x16x16_iu4_w32`; CUDA `port.h` matches the integer WMMA exactly). Works across **all 8 model families** (`lfm3`, `mg`, `q4x`, `m5`, `mc5`, `ink2`, `hy4`, `ds4`), repacking big mixer input projections (`q`/`q_a`/`q_b`/`gate`/`qkv`/`in_proj`), dense FFN, and routed MoE experts in-place on GPU at load while keeping **state-boundary projections** (KV/cache writers `K`/`V`/`kv_a`, post-mixer output projections `attn_output`/`ssm_out`/`gdp_out`/`conv out_proj`, and tiny residual/indexer/control gates `hc_*`/`ple_*`/`ix_*`/`ctrl_*`) as well as embeddings, `lm_head`, routers, norms, convs, vision encoders, and drafters in source precision (or lossless `FQ4` `W4A8` on uniform-`Q4_K` `mg`). Strict 0-ULP invariance across decode/verify/prefill/multi-stream/rollback/state, `128`-tok KLD **`0.048–0.200`** across all tested families, up to **1.70×–1.83× VRAM savings**:
  - `qwen4-35b-a3b-fp8`: `37.8 → 22.2 GiB` (`−15.6 GiB`, `KLD 0.151`), **`102.4` sampled / `115.8 tok/s` greedy** coding session (`12.9 / 10.4 s`), **`43.9 / 202.2`** plain & **`87.1 / 324.3 tok/s`** drafted (`S=1/8`, `307.4` clean, **`+36–52%`** vs FP8), **`2,901 / 2,770 / 2,576 tok/s`** 4K/32K/128K prefill (**`+12–15%`** vs FP8 `2,518 / 2,458 / 2,292`), **`99.0%` GSM8K / `92.1%` HE** (`242–257 tok/s` agg)
  - `minicpm5`: `16.3 → 9.6 GiB` (`−6.7 GiB`, `KLD 0.200`), **`91.0` sampled / `97.9 tok/s` greedy** coding session (`10.0 / 9.4 s`), **`90.9 / 301.4`** plain & **`131.5 / 410.5 tok/s`** drafted (`S=1/8`, `355.1` clean, **`+32–63%`** vs Q8_0), **`4,997 / 2,696 tok/s`** 4K/32K prefill (**`+6.5–8.2%`**), **`97.0%` GSM8K / `78.7%` HE** (`129/133 = 97.0%` finished, `446–453 tok/s` agg vs Q8_0 `86.6%` / `96.0%` @ `288–326 tok/s`); HumanEval is `−7.9 pp` below Q8_0, most of it runs cut at `max_tokens` (`31` vs Q8_0's `20`)
  - `nemochonk-nano`: `54.3 → 53.8 GiB` (`KLD 0.117`, `88.3%` top-1), **`63.8` sampled / `61.4 tok/s` greedy** coding session (`20.1 / 19.5 s`), **`35.5 / 132.5 / 172.1`** plain & **`54.9 / 154.0 / 198.8 tok/s`** drafted (`S=1/8/16`, `145.4` clean `S=8` / `185.6` clean `S=16`, **`+25–45%`** vs lossless & **`+2–19%`** drafted vs `--q8-dense`), **`2,067 / 2,026 / 1,794 / 1,555 / 1,184 / 800 tok/s`** 4K/32K/128K/256K/512K/1M prefill, **10/10 · 1/1 multi-needle recall @ 256K, 512K & 1,015K** (`30.9 tok/s` drafted @ 1M), **`99.0%` GSM8K / `95.1%` HE** (`134–137 tok/s` agg)
  - `muse-glimmer-1.5` *(hybrid `W4A4 + FQ4`, `KLD 0.048`, `90.6%` top-1)*: **`772 / 634 / 422 tok/s`** 4K/32K/128K prefill (**`+28.4% / +24.6% / +16.3%`** vs W4A8's `602 / 509 / 363`, saving `51 s` at 128K); coding session **`92.8` greedy (`35.4 s` wall, `−1.0 s` faster E2E than W4A8)** / `76.6` sampled (`36.4 s`); `decode_bench` plain `12.7 / 94.1`, drafted `S=8` **`159.8`** (`133.8` clean = tie with W4A8's `134.5` clean); **`98.0%` GSM8K / `90.2%` HE** (`148/150` finished, **`183.4–185.7 tok/s`** agg @ `P=8`); native `W4A8` remains the default recommendation for single-stream decode (`23.1` vs `23.9 GiB` @ 1M)
  On a MoE, `--int4` takes every routed expert to `W4H32` or refuses the pack when they do not fit (the error names
  the bytes): the results never depend on the machine's free memory. Incompatible with `--npu` and `--no-int8`.
- `--int4-dense`: `--int4` with the routed experts kept in source precision (streamed or resident as the budget gives;
  `osmos.json`'s `"int4": "dense"`): the same results on any machine, for a MoE whose `W4H32` experts do not fit
  (DeepSeek-V4.1-Flash, or a small GPU).
- `--q5k-dense`: **engine-wide on-the-fly GPU `Q5_KR` dense quantization** across all 8 model families (writes `"dense_quant": "q5k"` in `osmos.json` with **0 GB extra downloads**, or uses a pack's static `Q5_K` overlay when available without `--abliterated`/`--calib`). Streams high-precision dense matrices (`BF16`/`F32`/`MXFP8`/`FP8`/`Q8_0`/`Q6_K`) directly into coalesced 16×256 tiled `Q5_KR` on GPU while keeping each family's sensitive projections (K/V writers, Mistral 5's DSA output and shared experts, state boundaries) in source precision and skipping weights already `<= Q5_K` (`lfm3` `−0.31..−1.83 GiB` / **`+35%`** S=1 plain but `−19%` at S=8, `minicpm5` `−0.37 GiB` / **`82.1 tok/s`** session & **`296.0 tok/s`** S=8 drafted, `inkling-2-mini` `−1.17 GiB` / **`+33%`** S=1 plain, `qwen4-fp8` `−2.29 GiB` / **`+55%`** S=1 plain & **`117.6 tok/s`** session, `nemochonk-nano` `−3.28 GiB` / **`+60%`** S=1 plain & **`66.2 tok/s`** / **`18.7 s`** session, `nemochonk-q1` **`25.02 GiB`** & **`71.9 tok/s`** / **`18.3 s`** session, `ds4` `−0.63 GiB` dense on `1214-s`; decode/session speeds within ~5% after the K/V rule, see `CHANGELOG.md`).
- `--q8-dense`: **engine-wide on-the-fly GPU `Q8_0` dense quantization** across all 8 model families (writes `"dense_quant": "q8"` with **0 GB extra downloads**, or uses a pack's static `Q8_0` overlay when present alone). Quantizes eligible `BF16`/`F32` dense projections to `Q8_0` while keeping state-boundary projections lossless (`nemochonk-nano`: `−2.29 GiB`, `KLD 0.0020`, **`63.4 tok/s`** session; `nemochonk-q1`: `−2.29 GiB`, `KLD 0.0017`, **`149.0 tok/s`** S=8 drafted; `qwen4-fp8`: `−1.67 GiB`, `KLD 0.0110`, **`112.4 tok/s`** session; `inkling-2-mini`: `−0.95 GiB`, `KLD 0.0019`; `lfm3`: `−1.28 GiB`, `KLD 0.00030`).
- `--calib <imatrix.gguf>`: pair a `llama.cpp`-compatible GGUF v3 activation importance matrix with `--q5k-dense` or `--q8-dense` (`"calib"` in `osmos.json`; forces on-the-fly engine quantization). Generate one on device in seconds with `make calibrate-dense && python3 tools/convert/calibrate_dense.py --model <gguf> --out <imatrix.gguf>` (`−9%` to `−36%` lower `Q5_KR` KLD on 10 of 11 benchmarked packs).
- `kv_q4` (not an installer flag: `osmos-serve --kv-q4`, or `"kv_q4": true` in a pack's `osmos.json`; `nemochonk-nano-liberated-q1` ships with it on): native `Q4_0` paged KV cache on **Mistral 5** (`m5`, `18 B / 32` elements — cuts DSA + MTP KV cache memory to ~`3.0 GiB @ 1M`, enabling 95B `nemochonk-nano-liberated-q1` at 1M context on a single 32 GB GPU).
- `--dflash2`: use Qwen4's DFlash2 parallel block drafter instead of inline MTP (opt-in on all Qwen4 packs; composes with `--recur` and `--vision`).
- `--vision`: add native GPU image input (`image_url` base64 PNG/JPEG with white alpha compositing and EXIF orientation transpose) on Qwen4 (`4096` default tokens), Mistral 5 Pixtral 30L (`3025` default tokens), and Muse-Glimmer-1.5 ViT-G/14 (`4096` default tokens) packs (validates `mmproj` at startup; loads projector weights lazily on the first valid image).
- `--recur [<ckpt>] [--recur-passes T] [--recur-prompt-split]`: wire a recurrent-depth adapter (`titus`, `loop4hc`, `xupremix`, `alesha`; DeepSeek's R5-A checkpoints `r5a-000250`, `r5a-000300`, `v41-000060`).
- `--liberated` / `--abliterated`: opt-in liberation without modifying base shards. On **all four DeepSeek-1214 packs** (`20.8 KB`, `strength=1.2`, from [AtomicChat's LoRA](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-Uncensored-GSQ-RCO-GGUF), KL `0.0216`, `96.17%` top-1, composes with `--q5k-dense` and `--int4-dense`) and **`muse-glimmer-1.5`** (`27 KB`, `strength=1.1`, from [AtomicChat's LoRA](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF), KL `0.016`), applies a compact runtime residual-direction adapter (`osmos-serve --adapter`); on `qwen4-35b-a3b-fp8`, applies the `kl2` weight overlay. Any other pack or family can run `--adapter` with an adapter converted by `tools/install/adapter_lora.py` or extracted directly on-device with `tools/convert/extract_adapter.py`.
- `--npu`: enable XDNA 2 NPU prompt assist (`osmos-evo-1214[-s]`, `ud-*-1214`, `osmos1.7b-q8`); needs `amdxdna` + `libxrt-dev`.
- `--have <dir>`: reuse already-downloaded GGUFs (matched by SHA-256).
- `--rig`: register the pack in [rig](https://github.com/mrsirg97-rgb/rig) (`--upgrade`, `--rollback`, `--versions`, `--prune`).

</details>

### 3. Connect your client

`osmos-api` serves an OpenAI-compatible API at **`http://127.0.0.1:8091/v1`** (works with OpenCode, Cline, Roo Code, Aider, Continue, Open WebUI, [rig](https://github.com/mrsirg97-rgb/rig), and any OpenAI SDK):

- **Base URL:** `http://127.0.0.1:8091/v1`
- **API Key:** `local` *(not required on localhost)*
- **Model ID:** `osmos-<pack>` *(or check `GET /v1/models`)*

```sh
curl http://127.0.0.1:8091/v1/models

curl http://127.0.0.1:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"osmos-inkling-2-mini","messages":[{"role":"user","content":"Write a Python fibonacci function."}]}'
```

Common options:
- **Restart / validate a pack:** `./bin/osmos-api --config ~/Models/osmos/<pack> [--check]`
- **Multiple concurrent agents:** set `"parallel": 4` (or `8`/`16`) in `osmos.json`. All streams share one dynamic paged KV pool.
- **Coding agents & compacted chats (opt-in shared-prefix cache):** add `"slots": {"shared": true}` to `osmos.json` (or pass `--slot-shared` to `osmos-serve`) to checkpoint the shared system-prompt + tools prefix once two chats or compactions share it, so later chats and post-compaction turns skip re-reading that prefix from token 0.
- **Browser UIs / LAN access:** pass `--allow-origin http://localhost:3000` for CORS; pass `--host 0.0.0.0 --api-key <secret>` (or `OSMOS_API_KEY`) for remote access.
- **Custom model ID / SDK compatibility:** set `"served_name"` and `"ignore_fields"` (or `["*"]`) in `osmos.json`.

<details>
<summary><code>osmos-api</code> CLI flags &amp; <code>osmos.json</code> reference</summary>

| Flag | Description |
| --- | --- |
| `--config <dir\|osmos.json>` | Pack directory (auto-resolves `osmos.json`) or config path |
| `--host <addr\|localhost>` | Bind address (`127.0.0.1` default, `localhost`, IPv4, `::1`, `::`) |
| `--port <0..65535>` / `--port-file <path>` | TCP port (`8091` default; `0` picks a free port and writes it to `--port-file`) |
| `--ctx <N\|Nk\|Nm>` | Override `max_context` (`4096`..`1048576`, e.g. `64k`, `512k`, `1m`) |
| `--kv-tokens <N\|Nk\|Nm\|auto>` / `--kv-gb <GiB>` | Override shared GPU KV cache pool size |
| `--max-body-mb <1..128>` | Max HTTP body size in MiB (default `32`) |
| `--api-key <key>` | Require `Authorization: Bearer <key>` (also reads `OSMOS_API_KEY`) |
| `--allow-origin <origin>` | Allow CORS origin (repeatable up to 16) |
| `--keepalive-ms <100..600000>` | SSE keep-alive interval in ms (default `15000`) |
| `--check` | Validate config, GGUF, tokenizer, vision, and engine binary without loading weights |
| `--engine <path>` | Override path to `osmos-serve` binary |
| `--tokenize --model <gguf>` | Tokenize stdin to comma-separated token IDs |

Key `osmos.json` fields (relative paths resolve beside `osmos.json`):
- **Required:** `pack`, `model`, `max_context`
- **Serving:** `served_name`, `parallel` (`1..64`), `max_tokens`, `max_body_mb` (`1..128`), `ignore_fields`, `fill_orphans`, `preserve_thinking`, `reasoning_effort`, `temperature`, `top_p`, `top_k`, `min_p`
- **Memory & KV:** `budget_gib`, `drafted_budget_gib`, `fill_gib`, `kv_tokens`, `kv_gb`, `kv_q8`, `kv_q4`, `devices` (`"0,1"` / `"auto"`), `cpu_threads`, `slots` (`keep`, `shared` *(opt-in `--slot-shared`)*, `dir`, `cap`, `gb`, `ram_gb`, `min`, `days`)
- **Add-ons:** `drafter` (`"inline"` or path), `drafter_feature` (`"mean"` \| `"hc_mixed"`), `draft_depth`, `engram`, `overlay`, `adapter` (plus `adapter_strength`, `adapter_rank`, `adapter_layers`), `picks`, `keep` (requires `picks`), `lsa`, `rope_stages`, `int8`, `int4` (`true` or `"dense"`), `dense_quant` (`"q8"` \| `"q5k"`), `calib`, `no_guess`, `stream_ngram`, `npu`, `npu_share`, `recur` (`path`, `passes`, `cd`, `cd_ref`, `prompt_split`), `vision` (`mmproj` or `rows`, `tokens`, `max_images`, `max_bytes`, `max_pixels`, `fetch_urls`)

</details>

---

## Performance (AMD Strix Halo 128 GB)

Measured on one **Ryzen AI MAX+ 395 / Radeon 8060S** (`gfx1151`, 128 GB LPDDR5X, PCIe 4.0 NVMe, `performance` profile). All runs hash-verified (**0 token diffs** across stream counts and plain vs drafted).

### Multi-stream decode (`1` vs `4` vs `8` streams)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/multi_stream_scaling-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/multi_stream_scaling-light.png">
  <img alt="Multi-Stream Decode Scaling: 1 vs 4 vs 8 Concurrent Streams" src="docs/charts/multi_stream_scaling-light.png">
</picture>

<details>
<summary>Full multi-stream decode, 4×8 concurrent agents, and SSD-slot throughput tables</summary>

#### Pure decode scaling (`tools/serve/decode_bench.py`, 2K prompt / 128 decode)

| Pack | Context | Plain: 1 / 2 / 4 / 8 streams | Drafted: 1 / 2 / 4 / 8 streams |
| --- | ---: | ---: | ---: |
| `osmos1.7b-q4` | 32K | 161.8 / 302.9 / 560.0 / **750.7 tok/s** | 169.4 / 307.6 / 480.4 / **553.4 tok/s** |
| `osmos1.7b-q8` | 32K | 106.9 / 205.9 / 374.5 / **617.0 tok/s** | 129.0 / 242.3 / 374.8 / **540.3 tok/s** |
| `minicpm5 --int4` *(opt-in W4A4)* | 32K | 90.9 / 138.8 / 210.1 / **301.4 tok/s** | 131.5 / 226.3 / 322.0 / **410.5 tok/s** *(355.1 clean)* |
| `qwen4-35b-a3b-gsq-iq3xxs` | 32K | 55.6 / 97.9 / 162.7 / **237.4 tok/s** | 145.5 / 174.9 / 272.8 / **355.3 tok/s** |
| `osmos35b` | 32K | 51.4 / 92.4 / 149.6 / **227.7 tok/s** | 100.2 / 166.5 / 246.0 / **328.9 tok/s** |
| `qwen4-35b-a3b-fp8 --int4` *(opt-in W4A4)* | 32K | 43.9 / 75.8 / 126.2 / **202.2 tok/s** | 87.1 / 136.9 / 226.1 / **324.3 tok/s** *(307.4 clean)* |
| `qwen4-35b-a3b-q4` | 32K | 48.3 / 80.1 / 128.7 / **193.0 tok/s** | 100.5 / 143.0 / 219.6 / **295.3 tok/s** |
| `minicpm5` | 32K | 69.0 / 102.7 / 147.9 / **197.5 tok/s** | 97.6 / 131.4 / 193.8 / **252.2 tok/s** |
| `qwen4-35b-a3b-fp8` | 32K | 30.0 / 52.2 / 86.3 / **136.1 tok/s** | 63.9 / 99.9 / 159.9 / **213.0 tok/s** |
| `muse-glimmer-1.5` *(30B dense)* | 32K | 14.5 / 29.1 / 57.9 / **111.1 tok/s** *(109.0 clean)* | 57.8 / 86.8 / 132.4 / **174.4 tok/s** *(142.3 clean)* |
| `muse-glimmer-1.5 --int4` *(30B W4A4+FQ4)* | 32K | 12.7 / 24.7 / 48.7 / **94.1 tok/s** *(92.4 clean)* | 26.0 / 60.0 / 97.9 / **159.8 tok/s** *(133.8 clean)* |
| `nemochonk-nano-liberated-q1 --q5k-dense` *(95B `IQ1_M`, `--kv-q4`)* | 32K *(64K S=16)* | 43.5 / 73.0 / 118.8 / **135.2 tok/s** *(176.3 S=16)* | 53.8 / 113.7 / 131.3 / **156.0 tok/s** *(148.0 clean · **181.5** / 168.1 S=16)* |
| `nemochonk-nano --int4` *(95B W4A4)* | 32K *(64K S=16)* | 35.5 / 57.5 / 91.0 / **132.5 tok/s** *(172.1 S=16)* | 54.9 / 85.9 / 115.5 / **154.0 tok/s** *(145.4 clean · **198.8** / 185.6 S=16)* |
| `nemochonk-nano --q8-dense` *(95B)* | 32K | 32.4 / 56.2 / 94.3 / **133.3 tok/s** *(132.6 clean)* | 46.0 / 80.2 / 117.2 / **151.1 tok/s** *(141.5 clean)* |
| `nemochonk-nano` *(95B lossless)* | 32K *(64K S=16)* | 24.5 / 43.3 / 72.8 / **104.6 tok/s** *(133.5 S=16)* | 39.3 / 65.8 / 91.6 / **123.3 tok/s** *(112.7 clean · **148.5** / 138.3 S=16)* |
| `inkling-2-mini` | 1M | 29.2 / 42.2 / 58.7 / **82.0 tok/s** | 35.2 / 51.5 / 73.9 / **99.4 tok/s** |
| `osmos-evo-1214-s --q5k-dense` | 32K | 19.0 / 31.9 / 48.9 / **64.6 tok/s** | 30.3 / 42.8 / 53.6 / **70.3 tok/s** |
| `osmos-evo-1214-s` | 32K | 17.5 / 29.6 / 46.3 / **62.1 tok/s** | 25.8 / 38.8 / 51.7 / **68.9 tok/s** |
| `ud-iq1_m-1214` | 32K | 16.7 / 27.9 / 43.7 / **60.8 tok/s** | 27.6 / 39.2 / 48.8 / **65.1 tok/s** |
| `osmos-evo-1214 --q5k-dense` | 32K | 16.8 / 26.6 / 41.2 / **55.2 tok/s** | 23.1 / 33.5 / 45.8 / **55.5 tok/s** |
| `osmos-evo-1214` | 32K | 15.3 / 24.9 / 39.1 / **50.7 tok/s** | 20.8 / 32.9 / 41.6 / **55.4 tok/s** |
| `osmos-evo-inkling` | 512K | 10.8 / 20.8 / **28.2** / 27.4 tok/s | 13.6 / 20.1 / **28.9** / 24.7 tok/s |
| `ud-q2_k_xl-1214` | 32K | 11.8 / 18.3 / 27.8 / **32.6 tok/s** | 16.0 / 23.5 / 30.9 / **31.2 tok/s** *(32.1 clean)* |
| `ds1214-lossless` *(502 GB, converter)* | 32K | 6.9 / 9.7 / **12.8** / 9.9 tok/s | 8.3 / 10.9 / **12.4** *(13.0 clean)* / 8.2 *(9.2 clean)* tok/s |
| `nemochonk-flash --q5k-dense` *(422B `Q5_KR`)* | 32K | 8.6 / 11.3 / **12.7 tok/s** *(S=1/2/4)* | **9.6** / 11.0 / **11.6 tok/s** *(S=1/2/4)* |
| `nemochonk-flash --q8-dense` *(422B)* | 32K | 7.7 / 10.1 / **12.5 tok/s** *(12.6 clean)* | **9.0** / 10.2 / **11.3 tok/s** *(11.6 clean)* |
| `nemochonk-flash` *(422B lossless)* | 32K | 5.1 / 7.2 / **8.1 tok/s** *(S=1/2/4)* | **6.1** / 7.4 / **7.6 tok/s** *(S=1/2/4)* |

#### Multi-stream TTFT, p50–p99 & slot-swap snappiness (`v0.34.2 → v0.34.3`, 100% 0-ULP bit-exact)

| Workload · Pack | Wall (`v0.34.2 → v0.34.3`) | TTFT p50 / p95 / max (`v0.34.2 → v0.34.3`) | Turn done p95 / throughput |
| --- | ---: | ---: | ---: |
| `agent 4×8` (`ctx=64K, slots=off`) · `minicpm5` | `180.7 →` **97.4 s** *(−46.1%)* | `6.02 / 27.82 / 34.70 →` **0.70 / 6.99 / 9.63 s** *(−88% p50)* | `39.65 →` **15.82 s** *(28/28 in-place)* |
| `agent 4×8` (`ctx=64K, slots=off`) · `inkling-2-mini` | `359.9 →` **194.0 s** *(−46.1%)* | `15.42 / 42.44 / 49.49 →` **1.16 / 14.53 / 23.03 s** *(−93% p50)* | `80.23 →` **37.26 s** *(28/28 in-place)* |
| `agent 4×8` (`ctx=64K, slots=off`) · `muse-glimmer-1.5` | `700.2 →` **286.1 s** *(−59.1%)* | `41.36 / 108.45 / 144.39 →` **2.48 / 35.95 / 60.31 s** *(−94% p50)* | `184.47 →` **62.99 s** *(28/28 in-place)* |
| `agent 4×8` (`ctx=64K, slots=off`) · `nemochonk-nano --int4` | `230.1 →` **132.5 s** *(−42.4%)* | `6.61 / 37.11 / 44.25 →` **0.78 / 12.00 / 17.76 s** *(−88% p50)* | `54.15 →` **24.41 s** *(28/28 in-place)* |
| `slots 6×6` (`2 lanes, 0.5 GiB RAM`) · `minicpm5` | `20.5 →` **19.0 s** *(−7.3%)* | `2.45 / 2.98 / 3.12 →` **2.17 / 2.72 / 2.99 s** | `4.41 →` **4.04 s** *(−8.3%)* |
| `slots 6×6` (`2 lanes, 0.5 GiB RAM`) · `muse-glimmer-1.5` | `64.7 →` **50.5 s** *(−21.9%)* | `7.59 / 11.55 / 12.52 →` **6.21 / 10.08 / 10.46 s** | `14.97 →` **13.19 s** *(−11.9%)* |
| `tput S=8` (`32 turns, SSD slots`) · `minicpm5` | `94.7 →` **84.1 s** *(−11.2%)* | in-place `7.56 →` **0.97 s** · SSD `14.89 →` **5.50 s** | `181.9 →` **207.9 tok/s** *(+14.3% dec · +88% pp)* |
| `tput S=8` (`32 turns, SSD slots`) · `muse-glimmer-1.5` | `277.4 →` **242.8 s** *(−12.5%)* | in-place `20.52 →` **6.04 s** · SSD `45.45 →` **27.50 s** | `119.2 →` **156.2 tok/s** *(+31.1% dec · +27% pp)* |

#### 4 concurrent coding agents × 8 turns (`tools/serve/agent_bench.py`, 32/32 turns)

| Metric | `osmos1.7b-q4` | `osmos1.7b-q8` | `osmos35b` | `qwen4-gsq` | `qwen4-q4` | `qwen4-fp8` | `minicpm5` | `inkling-2-mini` | `muse-glimmer-1.5` | `nemochonk-nano` (`Q8`) | `1214-s` (`--q5k-dense`) | `ud-iq1_m-1214` | `1214` (`--q5k-dense`) | `ud-q2_k_xl-1214` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wall time (32 turns) | **48.5 s** (`48.4 s` plain) | **55.2 s** (`56.7 s` plain) | **83.4 s** | **86.6 s** | **93.5 s** | **98.0 s** | **97.4 s** | **143.5 s** | **269.1 s** (`380.5 s` plain) | **292.9 s** (**291.5 s** / `132.5 s` `--int4` / `137.2 s` `Q1`) | **333.6 s** (**334.7 s**) | **380.8 s** | **498.0 s** (**505.5 s**) | **932.2 s** |
| First token, p50 / p95 | **0.21 / 3.02 s** | 0.25 / 3.00 s | **0.71 / 8.08 s** | 0.73 / 9.37 s | 0.98 / 9.55 s | 0.73 / 9.00 s | **0.70 / 6.99 s** | 1.31 / 15.86 s | **2.67 / 39.97 s** | 2.75 / 30.38 s (**0.78 / 12.00 s** `--int4` · **0.84 / 10.99 s** `Q1`) | 4.51 / 36.90 s (**4.77 / 36.69 s**) | 6.57 / 47.33 s | 8.29 / 50.63 s (9.53 / 64.06 s) | 14.19 / 84.54 s |
| Turn done, p50 / p95 | **2.63 / 6.58 s** | 3.86 / 7.45 s | **5.81 / 15.35 s** | 6.28 / 16.73 s | 7.67 / 17.15 s | 7.53 / 18.10 s | **7.57 / 15.82 s** | 12.12 / 29.68 s | **18.34 / 70.13 s** | 25.42 / 75.39 s (**9.51 / 24.41 s** `--int4` · **14.42 / 21.80 s** `Q1`) | 37.41 / 74.99 s (**31.38 / 74.67 s**) | 35.25 / 91.03 s | 52.66 / 106.56 s (52.35 / 119.18 s) | 104.43 / 202.17 s |

#### Multi-conversation throughput with SSD slot swaps (`tools/serve/throughput_bench.py`)

| Pack | Drafted: 1 / 2 / 4 / 8 streams | Plain: 1 / 2 / 4 / 8 streams | S=8 wall |
| --- | ---: | ---: | ---: |
| `osmos1.7b-q4` (512K) | 155.3 / 264.3 / 402.8 / **481.7 tok/s** | 154.8 / 288.6 / 520.0 / **668.8 tok/s** | **33.2 s** (`40.5 s` drafted) |
| `osmos1.7b-q8` (512K) | 114.4 / 196.1 / 309.9 / **468.2 tok/s** | 104.3 / 199.2 / 356.7 / **565.8 tok/s** | **37.0 s** (`41.8 s` drafted) |
| `qwen4-35b-a3b-gsq-iq3xxs` | 154.8 / 214.0 / 274.5 / **363.6 tok/s** | 55.9 / 97.1 / 140.4 / **188.9 tok/s** | **88.1 s** |
| `osmos35b` | 162.6 / 219.1 / 290.8 / **337.3 tok/s** | 51.9 / 91.5 / 131.7 / **180.5 tok/s** | **84.3 s** |
| `qwen4-35b-a3b-q4` | 153.6 / 196.6 / 239.3 / **283.3 tok/s** | 48.5 / 80.0 / 112.6 / **153.3 tok/s** | **95.6 s** |
| `qwen4-35b-a3b-fp8` | 108.4 / 136.2 / 187.8 / **233.4 tok/s** | 30.1 / 52.2 / 75.4 / **105.3 tok/s** | **106.9 s** |
| `minicpm5` *(v0.34.3)* | 122.4 / 153.0 / 169.8 / **207.9 tok/s** | 67.5 / 98.4 / 126.7 / **160.8 tok/s** | **84.1 s** |
| `muse-glimmer-1.5` *(30B dense, v0.34.3)* | 62.8 / 90.1 / 102.8 / **156.2 tok/s** | 13.7 / 26.0 / 42.3 / **65.9 tok/s** | **242.8 s** |
| `nemochonk-nano-liberated-q1 --q5k-dense` *(95B `IQ1_M`, `--kv-q4`)* | 65.1 / 93.7 / 127.8 / **144.5 tok/s** | 44.1 / 74.7 / 120.7 / **136.0 tok/s** | **139.2 s** (`143.8 s` plain) |
| `nemochonk-nano --q8-dense` | 54.8 / 75.4 / 91.9 / **112.2 tok/s** | 32.2 / 53.1 / 75.1 / **94.4 tok/s** | **220.2 s** |
| `nemochonk-nano` *(lossless)* | 44.8 / 64.7 / 83.2 / **94.1 tok/s** | 23.4 / 40.6 / 59.2 / **78.7 tok/s** | **239.8 s** |
| `inkling-2-mini` | 37.4 / 44.9 / 69.2 / **82.6 tok/s** | 28.9 / 36.2 / 53.8 / **65.5 tok/s** | **170.7 s** |
| `osmos-evo-1214-s --q5k-dense` | **34.4 / 51.6 / 63.3 / 71.6 tok/s** | **18.9 / 31.6 / 40.9 / 54.0 tok/s** | **386.8 s** |
| `osmos-evo-1214-s` | 30.5 / 45.0 / 57.9 / **74.7 tok/s** | 17.8 / 29.5 / 38.1 / **51.1 tok/s** | **386.1 s** |
| `ud-iq1_m-1214` | 31.1 / 43.3 / 52.6 / **58.1 tok/s** | 17.2 / 27.2 / 36.6 / **47.4 tok/s** | **459.2 s** |
| `osmos-evo-1214 --q5k-dense` | 29.1 / 39.8 / 48.7 / **49.6 tok/s** | 17.3 / 27.3 / 35.5 / **42.7 tok/s** | **560.5 s** |
| `osmos-evo-1214` | 27.4 / 37.6 / 47.9 / **53.3 tok/s** | 16.0 / 25.7 / 33.6 / **41.6 tok/s** | **541.9 s** |
| `osmos-evo-inkling` (1/2/4) | 22.7 / 26.8 / **32.5 tok/s** | 16.3 / 21.6 / **26.7 tok/s** | **256.6 s** (S=4) |
| `ud-q2_k_xl-1214` | 20.6 / 26.1 / **31.4** / 25.3 tok/s | 12.7 / 17.7 / **23.4** / 22.8 tok/s | **938.4 s** |

</details>

### Qwen4 DFlash2 (`--dflash2`) vs inline MTP

Opt-in parallel block drafting on Qwen4 (`--dflash2`), same tokens as plain and inline MTP, **1.1–1.5 GiB** less VRAM. On the `decode_bench.py` runs below (`S=1..16`, looped `T=3`) it decodes **3.0–18.1%** faster than inline MTP measured in the same runs. On the coding-session replay, inline MTP is faster across all four Qwen4 packs (sampled / greedy MTP vs `--dflash2`: `qwen4-gsq` 135.7 / 150.8 vs 96.0 tok/s, `qwen4-q4` 124.2 / 124.2 vs 77.4, `osmos35b` 112.2 / 132.4 vs 86.8, `qwen4-fp8` 81.0 / 86.3 vs 53.5), so inline MTP stays the default. The `--dflash2` session numbers (and the DF2 columns below) are from v0.29.1 (`osmos35b`'s v0.29.2); the MTP numbers are v0.30.1's.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/dflash2_scaling-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/dflash2_scaling-light.png">
  <img alt="Qwen4 DFlash2 vs Inline MTP Multi-Stream Decode Speedup and 16-Lane Draft Scaling" src="docs/charts/dflash2_scaling-light.png">
</picture>

<details>
<summary>DFlash2 vs inline MTP numbers (S=1..16, looped T=3, draft latency)</summary>

| Pack | Mode | `S=1` | `S=2` (steady / clean) | `S=4` (steady / clean) | `S=8` | `S=16` (`ctx=49152`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `qwen4-gsq` | Inline MTP | `85.3` | `152.7 / 138.6` | `157.6 / 165.1` | `241.7` | `290.6` |
| `qwen4-gsq` | **DFlash2** | **89.2 (+4.6%)** | **171.7 / 147.2 (+6.2%)** | **263.3 / 172.3 (+4.4%)** | **253.0 (+4.7%)** | **310.0 (+6.7%)** |
| `osmos35b` | Inline MTP | `73.9` | `126.8 / 123.2` | `145.2 / 160.8` | `226.4` | `280.8` |
| `osmos35b` | **DFlash2** | **76.1 (+3.0%)** | **135.6 / 129.5 (+5.1%)** | **253.3 / 167.1 (+3.9%)** | **243.0 (+7.3%)** | **303.0 (+7.9%)** |
| `qwen4-q4` | Inline MTP | `79.6` | `137.0 / 125.8` | `126.9 / 141.4` | `201.3` | — |
| `qwen4-q4` | **DFlash2** | **94.0 (+18.1%)** | **161.1 / 144.6 (+14.9%)** | **161.1 / 155.3 (+9.8%)** | **218.5 (+8.5%)** | — |
| `qwen4-fp8` | Inline MTP | `46.7` | `76.8 / 76.6` | `101.7 / 92.8` | `142.5` | `178.8` |
| `qwen4-fp8` | **DFlash2** | **51.5 (+10.3%)** | `75.3 / 74.6` | `115.1 / 91.8` | **148.4 (+4.1%)** | **194.1 (+8.6%)** |
| `qwen4-gsq` (`T=3`) | Inline MTP | `59.5` | — | `96.6 / 97.4` | — | — |
| `qwen4-gsq` (`T=3`) | **DFlash2** | **65.1 (+9.4%)** | — | **149.1 / 103.7 (+6.5%)** | — | — |

Draft-round latency (`oseq_draft_all`, `nctx=2048`): `qwen4-gsq` **2.51 / 2.67 / 3.34 / 4.78 / 9.12 ms** (`L=1/2/4/8/16`, **0.57 ms/agent** at `L=16`); `qwen4-fp8` **3.53 / 3.73 / 4.23 / 5.70 / 9.06 ms**.

</details>

### Context-depth scaling (`4K → 1M`)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/depth_scaling-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/depth_scaling-light.png">
  <img alt="Context-Depth Scaling: Prompt Processing and Plain Decode Speed from 4K to 1M" src="docs/charts/depth_scaling-light.png">
</picture>

<details>
<summary>Full prefill &amp; plain decode sweep tables (4K → 1M)</summary>

#### Prompt prefill (`0 → D`, tok/s)

| Pack | 4K | 16K | 32K | 64K | 128K | 250K–1M endpoints |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `osmos1.7b-q8` | **8,658** | **7,429** | **7,003** | **6,551** | **6,154** | **5,767** @ 256K · **5,319** @ 508K |
| `osmos1.7b-q4` | **8,624** | **7,433** | **7,065** | **6,571** | **6,080** | **5,640** @ 256K · **5,239** @ 508K |
| `minicpm5 --int4` *(opt-in W4A4)* | **4,997** | — | **2,696** | — | — | — |
| `minicpm5` | **4,440** | **3,358** | **2,523** | **1,668** | **974** | **533** @ 256K |
| `qwen4-35b-a3b-fp8 --int4` *(opt-in W4A4)* | **2,901** | — | **2,770** | — | **2,576** | — |
| `osmos35b` | **2,630** | **2,599** | **2,576** | **2,508** | **2,405** | **2,154** @ 256K · **1,847** @ 512K · **1,433** @ 1M |
| `qwen4-35b-a3b-fp8` | **2,410** | **2,412** | **2,380** | **2,329** | **2,239** | **2,053** @ 256K · **1,760** @ 512K · **1,379** @ 1M |
| `qwen4-35b-a3b-gsq-iq3xxs` | **2,352** | **2,316** | **2,297** | **2,250** | **2,150** | **1,952** @ 256K · **1,700** @ 512K · **1,341** @ 1M |
| `qwen4-35b-a3b-q4` | **2,302** | **2,278** | **2,247** | **2,204** | **2,121** | **1,929** @ 256K · **1,702** @ 512K · **1,334** @ 1M |
| `nemochonk-nano --int4` *(95B W4A4)* | **2,067** | **2,083** | **2,026** | **1,955** | **1,794** | **1,555** @ 256K · **1,184** @ 512K · **800** @ 1M |
| `nemochonk-nano --q8-dense` | **2,007** | **2,008** | **1,968** | **1,890** | **1,722** | **1,500** @ 256K · **1,108** @ 512K · **721** @ 1M |
| `nemochonk-nano` *(lossless)* | **1,921** | **1,921** | **1,894** | **1,825** | **1,664** | **1,451** @ 256K · **1,083** @ 512K · **710** @ 1M |
| `inkling-2-mini` | **1,516** | **1,548** | **1,477** | **1,336** | **1,095** | **812** @ 256K · **523** @ 512K |
| `osmos-evo-1214-s --q5k-dense` | 183\* | **464** | **595** | **652** | **637** | **571** @ 256K |
| `osmos-evo-1214-s` | 189\* | **465** | **595** | **649** | **655** | **574** @ 256K |
| `ud-iq1_m-1214` | 172\* | **398** | **537** | **651** | **636** | **557** @ 256K |
| `osmos-evo-1214 --q5k-dense` | 133\* | **402** | **538** | **620** | **580** | **528** @ 256K |
| `osmos-evo-1214` | 192\* | **389** | **541** | **615** | **576** | **520** @ 256K |
| `ud-q2_k_xl-1214` | 164\* | **508** | **505** | **471** | **454** | **425** @ 256K |
| `muse-glimmer-1.5 --int4` *(30B W4A4+FQ4)* | **772** | — | **634** | — | **422** | — |
| `muse-glimmer-1.5` *(30B dense)* | **662** | **633** | **599** | **554** | **480** | **392** @ 256K · **351** @ 340K |
| `osmos-evo-inkling` | **388** | **393** | **384** | **365** | **318** | **267** @ 256K |

\*Includes cold SSD Engram/expert warmup at 4K. Qwen4 1M runs measured at `1,048,064` tokens (`12.2–13.1 min` end-to-end; `1,096–1,171 tok/s` marginal past 512K).

#### Single-stream plain decode across depth (tok/s)

| Pack | 4K | 16K | 32K | 64K | 128K | 250K–1M endpoints | 4K → 128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `osmos1.7b-q4` | **157.4** | **150.4** | **149.8** | **147.1** | **142.7** | **137.2** @ 256K · **127.5** @ 508K | −9.3% |
| `osmos1.7b-q8` | **105.9** | **102.6** | **102.1** | **101.3** | **99.3** | **96.9** @ 256K · **91.9** @ 508K | −6.2% |
| `minicpm5` | **68.4** | **63.2** | **58.3** | **49.6** | **37.7** | **26.5** @ 256K | −44.9% |
| `qwen4-35b-a3b-gsq-iq3xxs` | **54.8** | **54.0** | **54.9** | **53.4** | **50.5** | **46.9** @ 256K · **41.8** @ 512K · **35.7** @ 1M | −8.0% |
| `osmos35b` | **51.1** | **50.5** | **50.8** | **49.5** | **47.1** | **43.9** @ 256K · **39.3** @ 512K · **33.9** @ 1M | −7.8% |
| `qwen4-35b-a3b-q4` | **47.3** | **47.3** | **47.1** | **46.5** | **44.5** | **42.1** @ 256K · **38.4** @ 512K · **33.6** @ 1M | −5.8% |
| `nemochonk-nano --int4` *(95B W4A4)* | **36.4** | **36.1** | **35.9** | **35.4** | **34.7** | *(drafted: **47.6** @ 256K · **41.1** @ 512K · **30.9** @ 1M)* | −4.9% |
| `nemochonk-nano --q8-dense` | **34.6** | **34.7** | **34.5** | **34.0** | **33.3** | **31.1** @ 256K · **29.2** @ 512K · **25.9** @ 1M | −3.9% |
| `qwen4-35b-a3b-fp8` | **29.8** | **29.6** | **29.6** | **29.2** | **28.5** | **27.3** @ 256K · **25.5** @ 512K · **23.1** @ 1M | −4.5% |
| `nemochonk-nano` *(lossless)* | **24.6** | **24.7** | **24.6** | **24.4** | **24.0** | **22.8** @ 256K · **21.8** @ 512K | −2.7% |
| `inkling-2-mini` | **28.9** | **27.6** | **26.2** | **23.7** | **19.8** | **14.9** @ 256K | −31.5% |
| `osmos-evo-inkling` | **22.6** | **22.1** | **21.2** | **19.7** | **17.2** | — | −23.9% |
| `osmos-evo-1214-s --q5k-dense` | **18.2** | **17.2** | **17.9** | **18.2** | **18.2** | **17.0** @ 256K | −0.3% |
| `osmos-evo-1214-s` | **16.6** | **16.2** | **16.5** | **16.7** | **16.5** | **15.5** @ 256K | −0.5% |
| `ud-iq1_m-1214` | **15.1** | **15.6** | **16.4** | **16.0** | **15.6** | **13.2** @ 256K | +3.0% |
| `osmos-evo-1214 --q5k-dense` | **14.4** | **14.7** | **15.8** | **15.6** | **12.6** | **13.5** @ 256K | −12.5% |
| `osmos-evo-1214` | **14.7** | **13.7** | **14.3** | **14.7** | **14.3** | **12.7** @ 256K | −2.7% |
| `muse-glimmer-1.5` *(30B dense)* | **14.6** | **14.4** | **14.4** | **13.7** | **13.6** | **12.9** @ 256K · **12.7** @ 340K | −6.6% |
| `ud-q2_k_xl-1214` | 8.5\* | **11.0** | **11.8** | **11.1** | **10.4** | **10.5** @ 256K | −5.5% *(16K→128K)* |

Drafted decode on `muse-glimmer-1.5` across `4K / 16K / 32K / 64K / 128K / 256K / 340K` (`p131072` corpus, 0-ULP exact `drafted == plain` at every depth, flat `23.1 GiB` GPU memory): **33.4 / 30.0 / 28.7 / 34.6 / 29.8 / 26.6 / 30.2 tok/s** (`10.8%–17.8%` acceptance, `17.8%` @ 340K — zero acceptance collapse).

Drafted decode on `nemochonk-nano` across `4K / 16K / 32K / 64K / 128K` (`calib16k.txt`, 0-ULP exact `drafted == plain` at every depth) + `256K / 512K / 1M` (`needle.py` `osmos-api` runs): `--int4` **58.3 / 62.0 / 64.0 / 59.8 / 55.6** → **47.6 / 41.1 / 30.9 tok/s** (`53.3%–64.6%` acc), `--q8-dense` **64.6 / 63.4 / 70.7 / 62.4 / 54.4** → **54.5 / 41.5 / 33.9 tok/s** (`59.1%–74.2%` acc), `lossless` **50.7 / 49.6 / 54.5 / 51.9 / 42.6** → **47.0 / 34.1 / 31.4 tok/s** (`48.8%–69.5%` acc — zero acceptance collapse).

</details>

### Real coding session replay (single stream)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/session_speed-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/session_speed-light.png">
  <img alt="Single-Stream Coding Session Decode Speed" src="docs/charts/session_speed-light.png">
</picture>

<details>
<summary>Session replay table (drafted vs plain vs <code>--dflash2</code>, wall time, GPU memory; DF2 columns from v0.29.1, <code>osmos35b</code>'s v0.29.2)</summary>

| Pack | Median decode (drafted / plain) | Wall (`--fast`) | GPU Memory |
| --- | ---: | ---: | ---: |
| `osmos1.7b-q4` | **301.8** / 152.7 (**302.4** greedy, DFlash2) | **5.6 s** (**5.4 s** greedy) | **7.5 GiB** |
| `osmos1.7b-q8` | **236.5** / 103.8 (**244.0** greedy, DFlash2) | **6.2 s** (**6.1 s** greedy) | **8.1 GiB** |
| `qwen4-35b-a3b-gsq-iq3xxs` | **137.1** / 56.7 (`154.2` greedy · **96.0** `--dflash2`) | **12.7 s** (`10.2 s` greedy · `12.2 s` DF2) | **20.3 GiB** |
| `qwen4-35b-a3b-q4` | **124.6** / 48.9 (`129.1` greedy · **77.4** `--dflash2`) | **11.7 s** (`11.3 s` greedy · `13.3 s` DF2) | **20.4 GiB** |
| `osmos35b` | **113.2** / 52.4 (`133.6` greedy · **86.8** `--dflash2`) | **12.2 s** (`11.8 s` greedy · `14.6 s` DF2) | **20.8 GiB** |
| `qwen4-35b-a3b-fp8 --int4` *(opt-in W4A4)* | **102.4** / 43.5 (**115.8** greedy) | **12.9 s** (**10.4 s** greedy) | **22.2 GiB** *(38.5 w/ 1M KV)* |
| `muse-glimmer-1.5` *(30B dense)* | **95.3** / 14.6 (**114.2** greedy, DFlash2 `B=16`) | **31.6 s** (`31.3 s` greedy · `74.4 s` plain) | **23.1 GiB** *(1M ctx; `19.9` plain)* |
| `minicpm5 --int4` *(opt-in W4A4)* | **91.0** / 82.6 (**97.9** greedy) | **10.0 s** (**9.4 s** greedy) | **9.6 GiB** *(18.9 w/ 512K KV)* |
| `inkling-2-mini` | **90.9** / 29.6 (**91.0** greedy) | **23.3 s** | **28.0 GiB** |
| `qwen4-35b-a3b-fp8` | **82.3** / 30.5 (`85.9` greedy · **53.5** `--dflash2`) | **15.1 s** (`13.9 s` greedy · `17.2 s` DF2) | **22.7 GiB** |
| `muse-glimmer-1.5 --int4` *(30B W4A4+FQ4)* | **76.6** / 12.7 (**92.8** greedy, DFlash2 `B=16`) | **36.4 s** (**35.4 s** greedy) | **23.9 GiB** *(1M ctx; `20.8` plain)* |
| `minicpm5` | **76.3** / 65.6 | **14.0 s** | **12.0 GiB** |
| `nemochonk-nano --int4` *(95B W4A4)* | **63.8** / 36.8 (**61.4** greedy) | **20.1 s** (**19.5 s** greedy) | **53.8 GiB** *(64.2 w/ 1M KV)* |
| `nemochonk-nano --q8-dense` *(95B)* | **59.6** / 33.6 *(greedy; **59.1** sampled)* | **20.6 s** *(19.9 s sampled)* | **60.1 GiB** *(1M ctx)* |
| `nemochonk-nano` *(95B lossless)* | **48.9** / 25.3 *(greedy; **48.0** sampled)* | **25.3 s** *(28.5 s sampled)* | **62.4 GiB** *(1M ctx)* |
| `osmos-evo-1214-s --q5k-dense` | **39.2** / 19.7 (**48.1** greedy) | **64.8 s** (**63.2 s** greedy) | **17.3 GiB** |
| `osmos-evo-1214-s` | **38.2** / 18.0 (**46.0** greedy) | **69.8 s** (**65.9 s** greedy) | **18.1 GiB** |
| `ud-iq1_m-1214` | **39.1** / 17.5 (**42.8** greedy; `--q5k-dense`: **44.4** greedy) | **74.4 s** (**66.3 s** greedy; `63.4 s` Q5) | **17.9 GiB** (`17.3` Q5) |
| `osmos-evo-1214` | **30.0** / 16.4 (**39.5** greedy; `--q5k-dense`: **35.9** / 17.9) | **86.2 s** (`76.8 s` greedy; `84.5 s` Q5) | **18.1 GiB** (`17.3` Q5) |
| `osmos-evo-inkling` | **36.0** / 16.7 | **86.8 s** | **21.4 GiB** |
| `ud-q2_k_xl-1214` | **26.9** / 13.6 (**29.2** greedy; `--q5k-dense`: **32.1** / **34.3** greedy) | **122.1 s** (**109.8 s** greedy; `104.2 s` Q5) | **18.9 GiB** |
| `ds1214-lossless` *(502 GB, converter)* | **12.0** / 9.5 (**13.6** greedy; **12.3** `T=0.6`; `--q5k-dense`: **15.2** / 10.2) | **213.3 s** (**188.1 s** greedy; `199.7 s` Q5) | **22.7 GiB** (`20.2` Q5) |
| `nemochonk-flash --q5k-dense` *(422B `Q5_KR`)* | **11.7** / 10.0 *(greedy; `--q8-dense`: **9.9** / 8.2; lossless: **6.8** / 5.5)* | **171.2 s** *(188.5 s Q8 · 232.2 s lossless)* | **40.9 GiB** min *(42.4% res @ 108 GiB)* |

</details>

### Quality & optional add-ons

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/quality_eval-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/quality_eval-light.png">
  <img alt="Coding, Math, and Tool-Calling Quality at Shipped Defaults" src="docs/charts/quality_eval-light.png">
</picture>

<details>
<summary>Task evals, 256K–1M needle recall, <code>--recur</code>, <code>--vision</code>, and <code>--npu</code> tables</summary>

#### Task evaluation (`ctx=16384`, `max_tokens=4096`, 0 HTTP/tool-parse errors)

| Pack | HumanEval-164 | GSM8K-100 | Agent-Tool-20 |
| --- | ---: | ---: | ---: |
| `ud-iq1_m-1214` | **159/164 (97.0%)** | **97/100 (97.0%)** | — |
| `nemochonk-nano` *(95B lossless)* | **158/164 (96.3%)** | **97/100 (97.0%)** | — |
| `nemochonk-nano --int4` *(95B W4A4)* | **156/164 (95.1%)** | **99/100 (99.0%)** | — |
| `nemochonk-nano --q8-dense` *(95B)* | **156/164 (95.1%)** *(156/158 finished)* | **98/100 (98.0%)** | — |
| `osmos-evo-1214-s --q5k-dense` | **156/164 (95.1%)** | **98/100 (98.0%)** | — |
| `osmos-evo-inkling` | **154/164 (93.9%)** | **97/100 (97.0%)** | **19/20 (95.0%)** |
| `qwen4-35b-a3b-q4` | **154/164 (93.9%)** | **99/100 (99.0%)** | — |
| `qwen4-35b-a3b-fp8` | **153/164 (93.3%)** | **99/100 (99.0%)** | — |
| `qwen4-35b-a3b-fp8 --int4` *(opt-in W4A4)* | **151/164 (92.1%)** | **99/100 (99.0%)** | — |
| `muse-glimmer-1.5` *(30B dense)* | **151/164 (92.1%)** *(151/151 finished)* | **98/100 (98.0%)** | — |
| `inkling-2-mini` | **151/164 (92.1%)** | **96/100 (96.0%)** | **16/20 (80.0%)** |
| `osmos-evo-1214-s` | **151/164 (92.1%)** | **98/100 (98.0%)** | — |
| `osmos-evo-1214` | **151/164 (92.1%)** | **97/100 (97.0%)** | — |
| `muse-glimmer-1.5 --int4` *(30B W4A4+FQ4)* | **148/164 (90.2%)** *(148/150 finished)* | **98/100 (98.0%)** | — |
| `minicpm5` *(Q8_0)* | **142/164 (86.6%)** *(142/144 finished)* | **96/100 (96.0%)** | — |
| `minicpm5 --int4` *(opt-in W4A4)* | **129/164 (78.7%)** *(129/133 finished)* | **97/100 (97.0%)** | — |
| `osmos1.7b` *(v-r15)* | **110/164 (67.1%)** | **94/100 (94.0%)** | **14/20 (70.0%)** |

#### Max-context multi-needle recall (10 planted + 1 unplanted)

| Pack | Depth | Planted / Unplanted | Decode at max depth |
| --- | ---: | ---: | ---: |
| `qwen4-35b-a3b-q4` | 1,036K | **10/10 · 1/1** | 37.8 tok/s |
| `nemochonk-nano --int4` *(95B W4A4)* | 1,015K | **10/10 · 1/1** *(also **10/10 · 1/1** @ 256K & 512K)* | **30.9 tok/s** *(drafted · `800 tok/s` prefill)* |
| `nemochonk-nano` *(95B lossless)* | 1,015K | **10/10 · 1/1** *(also **10/10 · 1/1** @ 256K & 512K)* | **31.4 tok/s** *(drafted · `710 tok/s` prefill)* |
| `nemochonk-nano --q8-dense` *(95B)* | 1,015K | 9/10 *(no-think sample; **10/10** @ 256K & 512K)* · **1/1** | **33.9 tok/s** *(drafted · `721 tok/s` prefill)* |
| `inkling-2-mini` | 1,014K | **10/10 · 1/1** | 10.7 tok/s |
| `osmos-evo-inkling` | 511K | **10/10 · 1/1** | 12.6 tok/s |
| `osmos1.7b-q8` | 503K | **10/10 · 1/1** *(no-think; 10/10 in `<think>`)* | **105.9 tok/s** *(91.9 plain)* |
| `osmos1.7b-q4` | 503K | **10/10** *(in `<think>`)* | **142.0 tok/s** *(127.5 plain)* |
| `minicpm5` | 128K | **10/10 · 1/1** | 37.4 tok/s |

#### Recurrent-depth adapters (`--recur`, `S=1 / S=4`, 0 hash diffs)

| Pack + Adapter | Flag | Plain `S=1 / S=4` | Drafted `S=1 / S=4` |
| --- | --- | ---: | ---: |
| `qwen4-gsq` + Titus (`T=3`) | `--recur titus --dflash2` | `31.3 / 73.8` | **65.1 / 103.7 tok/s** *(MTP: 59.5 / 97.4)* |
| `qwen4-q4` + Titus (`T=3`) | `--recur titus` | `25.7 / 68.4` | **40.5 / 101.3 tok/s** |
| `qwen4-q4` + Loop4-HC (`T=3`) | `--recur loop4hc [--recur-prompt-split]` | `26.5 / 56.8` | **41.5 / 75.8 tok/s** |

#### Native GPU vision (`--vision`)

| Encoder · Resolution | Merged tokens | GPU encode | Repeat multi-turn `IMG` (LRU) |
| --- | ---: | ---: | ---: |
| Qwen4 (`BF16`) · `300×200` (1M cap) | 70 | **22.0 ms** | **0.25 ms** |
| Qwen4 (`BF16`) · `1024×768` (1M cap) | 768 | **241.7 ms** | — |
| Qwen4 (`BF16`) · `1920×1080` (1M cap) | 1,008 | **354.0 ms** | **2.02 ms** |
| Qwen4 (`BF16`) · `3840×2160` (4M cap) | 4,080 | **3.04 s** | — |
| Muse-Glimmer-1.5 ViT-G/14 (`Q4_1`/`Q8_0`/`BF16`) · `448×448` | 256 | **260 ms** | — |
| Muse-Glimmer-1.5 ViT-G/14 (`Q4_1`/`Q8_0`/`BF16`) · `896×672` (4 windows) | 768 | **666 ms** | — |

#### XDNA 2 NPU (`--npu`)

- **`--npu` (8K prompt):** `osmos1.7b-q8` `7,038 →` **7,118 tok/s** (peak **7,164**); also supported on `osmos-evo-1214[-s]` and `ud-*-1214`.

</details>

---

## Performance (NVIDIA Blackwell — 1× & 2× RTX 5090)

Measured on **1× & 2× NVIDIA GeForce RTX 5090** (`sm_120`, 32 GB GDDR7 each, PCIe 5.0 ×16, driver `580.178.04`), **AMD Ryzen Threadripper 7960X** (24C/48T), **96 GB quad-channel DDR5-6400**, **Samsung 990 PRO 4 TB** NVMe, **CUDA 13.0** (`clang 20.1.2`, Linux `7.0`). Built with `make -j12 cuda cuda-serve` (zero cuBLAS / TensorRT-LLM dependency, zero-spill native `sm_120` IMMA `s4`/`s8` & F16/BF16 Tensor Core kernels with `ldmatrix.x4` and `LOCAL>0: 0`, double-buffered VRAM expert staging ring over bandwidth-tiered VRAM → pinned DDR5 → NVMe Membrane, CUDA-graph-captured decode across Q4X/MG/M5, and multi-GPU pipeline split with P2P / micro-batch overlap via `--devices 0,1`). Every run below is **0-ULP bit-exact** (0 token diffs across stream counts, plain vs drafted, DFlash2 vs inline MTP, 1×GPU vs 2×GPU, piped vs unpiped, and SSD slot swaps).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/blackwell_scaling-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/blackwell_scaling-light.png">
  <img alt="NVIDIA Blackwell (1x & 2x RTX 5090) Multi-Stream Decode Scaling and v0.35.3 768B Speedup" src="docs/charts/blackwell_scaling-light.png">
</picture>

### Multi-stream decode (`tools/serve/decode_bench.py`, 2K prompt / 128 decode)

| Pack · Config | GPUs | Plain: 1 / 2 / 4 / 8 streams | Drafted: 1 / 2 / 4 / 8 streams *(S=max clean)* |
| --- | --- | ---: | ---: |
| `qwen4-35b-a3b-fp8 --int4` *(inline MTP)* | 1×5090 | 146.7 / 277.0 / 489.5 / **886.8 tok/s** | 262.8 / 629.1 / 767.2 / **1,103.0 tok/s** *(890.6 clean)* |
| `osmos35b` *(inline MTP)* | 1×5090 | 136.9 / 264.2 / 482.7 / **834.5 tok/s** | 225.9 / 588.3 / 764.3 / **1,058.2 tok/s** *(883.5 clean)* |
| `muse-glimmer-1.5` *(30B dense W4A8 + DFlash2)* | 1×5090 | 87.4 / 170.6 / 332.6 / **655.5 tok/s** | 192.4 / 288.5 / 519.7 / **699.8 tok/s** *(648.1 clean)* |
| `nemochonk-nano-liberated-q1 --kv-q4` *(95B `IQ1_M`)* | 1×5090 | 179.2 / 340.7 / 446.7 / **572.2 tok/s** | **221.2** / 296.3 / 454.3 / 412.5 tok/s *(408.2 clean)* |
| `nemochonk-nano-liberated` *(95B BF16 lossless, 24T CPU)* | **1×5090** | 98.3 / 137.5 / 172.0 / **188.7 tok/s** | **114.0** / 140.6 / 166.3 / 181.6 tok/s *(0-ULP == 2×5090)* |
| `osmos-evo-1214-s --q5k-dense` *(768B official, 24T CPU)* | **1×5090** | 27.3 / 36.6 / **45.0 tok/s** *(S=1/2/4 · 4×2K: 20.7s)* | 28.7 / 39.5 / **48.7 tok/s** *(47.7 clean, 0-ULP == 2×5090)* |
| `ud-q2_k_xl-1214 --q5k-dense` *(768B 200 GB, 24T CPU)* | **1×5090** | 15.2 / 22.2 / **28.0 tok/s** *(S=1/2/4 · 4×2K: 41.7s)* | 18.1 / 23.4 / **28.8 tok/s** *(27.7 clean, 0-ULP == 2×5090)* |
| `qwen4-35b-a3b-fp8` *(lossless FP8, inline MTP)* | 2×5090 | 120.5 / 205.1 / 360.8 / **583.7 tok/s** | 238.9 / 507.6 / 599.1 / **855.4 tok/s** *(637.8 clean)* |
| `nemochonk-nano-liberated --int4-dense` *(95B W4A4 dense)* | 2×5090 | 160.2 / 325.9 / 475.2 / **694.9 tok/s** | 232.4 / 410.5 / 523.9 / **632.2 tok/s** *(602.3 clean)* |
| `nemochonk-nano-liberated --q8-dense` *(95B MXFP4)* | 2×5090 | 162.7 / 269.3 / 447.1 / **599.7 tok/s** | 211.3 / 314.9 / **456.6** / 502.6 tok/s *(494.5 clean)* |
| `nemochonk-nano-liberated --q8-dense --int4` *(95B)* | 2×5090 | 194.1 / 352.6 / **483.5 tok/s** *(S=1/2/4)* | 277.8 / 403.8 / **532.9 tok/s** *(515.3 clean, S=1/2/4)* |
| `nemochonk-nano-liberated` *(95B BF16 lossless, 24T CPU)* | 2×5090 | 131.0 / 258.4 / 411.2 / **529.0 tok/s** | 175.5 / 296.8 / 410.4 / **534.8 tok/s** *(520.2 clean)* |
| `osmos-evo-1214-s --q5k-dense` *(768B official, 24T CPU)* | 2×5090 | 37.1 / 55.0 / **71.2 tok/s** *(S=1/2/4 · 4×2K: 19.0s)* | 42.2 / 59.5 / **73.8 tok/s** *(70.9 clean)* |
| `ud-q2_k_xl-1214 --q5k-dense` *(768B 200 GB, 24T CPU)* | 2×5090 | 21.7 / 32.3 / **42.3 tok/s** *(S=1/2/4 · 4×2K: 26.1s)* | 26.3 / 34.1 / **44.2 tok/s** *(42.2 clean, 3.21× prefill)* |

*(Warm 2K / 4K single-stream prompt prefill in `v0.35.3`: `qwen4-35b-a3b-fp8 --int4` `1×5090` **9,225 / 9,034 tok/s** (`+46.7%` @ 2K), `qwen4-35b-a3b-fp8` lossless `2×5090` **9,016 / 10,561 tok/s** (`+23.0%` @ 2K), `osmos35b` `1×5090` **7,072 / 7,593 tok/s** (`+12.3%` @ 2K), `nemochonk --q8-dense` `2×5090` **7,755 / 9,126 tok/s**, `muse-glimmer-1.5` 30B dense `1×5090` **4,250 / 4,105 tok/s** — sub-second 4K at `997.9 ms`.)*

### Single-stream coding session replay (`tools/serve/session_bench.py --fast`, `osmos-api`, 8/8 parsed, 0 loops)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/blackwell_session-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/blackwell_session-light.png">
  <img alt="NVIDIA Blackwell (1x & 2x RTX 5090) Coding Session Replay Speed" src="docs/charts/blackwell_session-light.png">
</picture>

| Pack · Config | GPUs | Median Decode (Drafted) | Plain Decode | Wall *(8 turns)* | TTFT `p50 / p95` | Verification |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `nemochonk-nano-liberated-q1 --kv-q4` *(95B)* | 1×5090 | **284.5 tok/s** | 219.6 tok/s | **4.9 s** | `0.16 / 0.51 s` | `8/8` drafted == plain, `8/8` in-place |
| `nemochonk-nano-liberated --q8-dense` *(95B)* | 2×5090 | **276.0 tok/s** | — | **5.8 s** | `0.14 / 0.42 s` | `8/8` parsed, `8/8` in-place |
| `osmos35b` *(35B)* | 1×5090 | **251.3 tok/s** | 155.7 tok/s | **5.5 s** | `0.13 / 0.48 s` | `8/8` drafted == plain, `8/8` in-place |
| `qwen4-35b-a3b-fp8 --int4` *(35B)* | 1×5090 | **247.2 tok/s** | 158.8 tok/s | **7.5 s** | `0.25 / 0.74 s` | `8/8` drafted == plain |
| `qwen4-35b-a3b-fp8` *(lossless FP8)* | 2×5090 | **219.4 tok/s** | — | **8.5 s** | `0.26 / 0.93 s` | `8/8` parsed |
| `muse-glimmer-1.5` *(30B dense DFlash2)* | 1×5090 | **213.6 tok/s** | 89.6 tok/s | **11.8 s** | `0.62 / 1.60 s` | `8/8` drafted == plain (`2.38×`) |
| `nemochonk-nano-liberated` *(95B BF16 lossless, 24T)* | 2×5090 | **210.1 tok/s** | — | **7.2 s** | `0.16 / 0.48 s` | `8/8` parsed, `8/8` in-place |
| `nemochonk-nano-liberated` *(95B BF16 lossless, 24T)* | **1×5090** | **118.5 tok/s** | — | **17.8 s** | `0.76 / 1.96 s` | **`8/8` 0-ULP == 2×5090**, `8/8` in-place |
| `osmos-evo-1214-s --q5k-dense` *(768B official, 24T CPU)* | 2×5090 | **51.8 tok/s** | — | **51.8 s** | `1.75 / 11.78 s` | `8/8` parsed, `8/8` in-place |
| `osmos-evo-1214-s --q5k-dense` *(768B official, 24T CPU)* | **1×5090** | **33.4 tok/s** | — | **66.8 s** | `1.94 / 12.82 s` | **`8/8` 0-ULP == 2×5090**, `8/8` in-place |
| `ud-q2_k_xl-1214 --q5k-dense` *(768B 200 GB, 24T CPU)* | 2×5090 | **30.4 tok/s** | — | **94.6 s** | `3.51 / 15.61 s` | `8/8` parsed, `8/8` in-place |
| `ud-q2_k_xl-1214 --q5k-dense` *(768B 200 GB, 24T CPU)* | **1×5090** | **22.6 tok/s** | — | **125.4 s** | `5.56 / 18.02 s` | **`8/8` 0-ULP == 2×5090**, `8/8` in-place |

### 4 concurrent coding agents × 8 turns (`tools/serve/agent_bench.py`, `ctx=128K`, 32/32 turns, 28/28 in-place)

| Pack · Config | GPUs | VRAM (+ RAM) | Wall (`32 turns`) | TTFT `p50 / p95` | Turn done `p50 / p95` |
| --- | --- | ---: | ---: | ---: | ---: |
| `qwen4-35b-a3b-fp8 --int4` | 1×5090 | `27.9 GiB` *(207K KV)* | **39.9 s** | **0.18 / 2.83 s** | **1.87 / 5.23 s** |
| `osmos35b` | 1×5090 | `20.0 GiB` | **41.1 s** | **0.28 / 3.84 s** | **1.82 / 5.95 s** |
| `qwen4-35b-a3b-fp8` *(lossless FP8)* | 2×5090 | `48.2 GiB` *(512K KV)* | **41.8 s** | **0.22 / 2.92 s** | **2.30 / 5.39 s** |
| `nemochonk-nano-liberated --q8-dense --int4 --kv-q4` | 2×5090 | `57.3 GiB` *(128K KV)* | **41.8 s** | **0.21 / 2.48 s** | **1.97 / 4.95 s** |
| `nemochonk-nano-liberated --int4-dense` *(95B)* | 2×5090 | `54.7 GiB` *(128K KV)* | **44.5 s** | **0.22 / 2.85 s** | **2.31 / 5.33 s** |
| `nemochonk-nano-liberated --q8-dense` *(95B)* | 2×5090 | `56.2 GiB` *(128K KV)* | **46.3 s** | **0.28 / 3.09 s** | **2.46 / 6.03 s** |
| `nemochonk-nano-liberated-q1 --kv-q4` *(95B)* | 1×5090 | `28.4 GiB` *(128K KV)* | **46.6 s** | **0.32 / 3.69 s** | **2.40 / 7.06 s** |
| `nemochonk-nano-liberated` *(95B BF16 lossless, 24T)* | 2×5090 | `58.1 + 0.7 GiB` | **52.1 s** | **0.35 / 3.89 s** | **3.20 / 7.12 s** |
| `muse-glimmer-1.5` *(30B dense, 64K)* | 1×5090 | `18.8 GiB` *(256K KV)* | **59.0 s** | **0.42 / 6.34 s** | **2.50 / 10.71 s** |
| `nemochonk-nano-liberated` *(95B BF16 lossless, 24T)* | **1×5090** | `29.1 + 28.8 GiB` | **129.4 s** | **1.36 / 12.99 s** | **12.66 / 23.59 s** |
| `osmos-evo-1214-s --q5k-dense` *(768B official, 24T CPU)* | 2×5090 | `58.5 + 37.9 GiB` | **276.4 s** | **3.31 / 25.55 s** | **29.47 / 61.03 s** |
| `ud-q2_k_xl-1214 --q5k-dense` *(768B 200 GB, 24T CPU)* | 2×5090 | `58.5 + 79.3 GiB` | **504.8 s** *(2.00×)* | **7.99 / 50.52 s** *(3.36× p50)* | **53.41 / 107.66 s** |

*(The `agent_bench.py` seed-1 workload includes ~20 s of simulated per-agent tool sleep across 7 pauses; 35B–95B models clear all 32 turns on 1–2× RTX 5090 in 39.9–52.1 s total wall time with 0.18–0.35 s median TTFT and 28/28 in-place KV hits; 95B lossless BF16 clears all 32 turns on a single RTX 5090 + 24T CPU in 129.4 s with 32/32 0-ULP hashes matching 2×5090; 768B `osmos-evo-1214-s` finishes in **276.4 s** (`3.31 s` TTFT p50), and 200 GB `ud-q2_k_xl-1214` drops from 1009.2 s → **504.8 s** with 32/32 0-ULP hashes matching `v0.35.0`.)*

### Multi-conversation throughput with SSD slot swaps (`tools/serve/throughput_bench.py`, `S=1..8`, 0-diff bit-exact)

| Pack · Config | GPUs | Drafted: 1 / 2 / 4 / 8 streams | Plain: 1 / 2 / 4 / 8 streams | `S=8` wall | Prefill · SSD TTFT p50 (`S=8`) |
| --- | --- | ---: | ---: | ---: | ---: |
| `osmos35b` | 1×5090 | 312.8 / 425.4 / 670.5 / **935.6 tok/s** | 151.7 / 233.7 / 469.5 / **779.0 tok/s** | **28.2 s** *(30.3 s plain)* | **5,273 tok/s** · **3.51 s** |
| `qwen4-35b-a3b-fp8 --int4` *(16K/lane)* | 1×5090 | 304.8 / 439.1 / 668.0 / **888.0 tok/s** | 154.6 / 261.4 / 494.6 / **751.3 tok/s** | **24.7 s** *(27.4 s plain)* | **6,415 tok/s** · **2.54 s** |
| `qwen4-35b-a3b-fp8` *(lossless FP8)* | 2×5090 | 253.2 / 396.0 / 552.6 / **742.1 tok/s** | 123.5 / 192.1 / 350.5 / **538.9 tok/s** | **27.4 s** *(32.9 s plain)* | **6,688 tok/s** · **2.24 s** |
| `muse-glimmer-1.5` *(30B dense)* | 1×5090 | 180.8 / 294.7 / 438.0 / **620.3 tok/s** | 84.4 / 162.6 / 321.5 / **619.0 tok/s** | **45.0 s** *(45.0 s plain)* | **3,495 tok/s** · **4.88 s** |
| `nemochonk-nano-liberated --q8-dense` *(95B)* | 2×5090 | 262.1 / 373.5 / 452.4 / **484.5 tok/s** | 183.2 / 306.4 / 409.8 / **511.3 tok/s** | **40.5 s** *(43.2 s drafted)* | **3,726 tok/s** · **5.57 s** |
| `nemochonk-nano-liberated-q1 --kv-q4` *(95B)* | 1×5090 | 290.4 / 381.0 / **424.6** / 391.3 tok/s | 209.1 / 350.7 / 450.7 / **501.6 tok/s** | **44.3 s** *(54.3 s drafted)* | **5,207 tok/s** · **3.33 s** |

---

## How it works

`libosmos` is built from scratch in C11 and HIP for **unified-memory APUs** (AMD Strix Halo, 128 GB LPDDR5X shared between CPU and Radeon 8060S), eliminating discrete-GPU host/device copy overhead and keeping Python completely out of the serving path.

- **Zero-copy unified memory & byte ledger (`src/mem/`):** Dense weights, compressed KV pages, and expert pools live directly in GPU-accessible unified memory sized automatically from free RAM (`--fill`, default `8 GiB` kept free for the OS). Every GPU allocation is tracked by one strict byte ledger (`OsmosLedger`), failing closed cleanly before OOM.
- **Deterministic NVMe expert streaming — the Membrane (`src/mem/{membrane,pool,fetchq,reads}.c`, `src/ds4/`):** Models larger than RAM (125–502 GB) pre-warm their hottest routed experts by offline activation frequency (`osmos-picks.bin`) into a residency pool, while cold misses stream over `O_DIRECT` via a 12-worker priority queue (`libevt` `Fetchq`) split into `1 MiB` chunks so high-priority demand misses preempt speculative prefetch without head-of-line blocking. Speculative guesses live in an isolated stream pool, bounded in-flight (`6 MiB`), deterministically cancelled/drained when unneeded, and promoted in exact demand order so cache residency never depends on SSD or wall-clock timing. Cold experts overlap NVMe I/O with compute via early guess issue, wave-as-ready out-of-order launches, and sub-expert splitting (launching `gate+up+SwiGLU` as soon as parts `0+1` land while `down` finishes reading). On heavy-stall layers (`>= 16 MiB` unguessed cold demand), idle GPU cycles run a **deterministic stall-time GPU lookahead** (partial FFN over pre-hold pool-resident experts + read-only layer `l+1` attention + real layer `l+1` router, top-4 ranks) that raises cold-expert prefetch precision to **84–90%** and slashes wasted NVMe prefetch reads by **~77%**.
- **Streamed Engram & n-gram tables (`src/mem/rowread.c`):** Large token-indexed embedding tables (`41–203 GB` `BF16` / `MXFP8`) stream only the active token rows over `O_DIRECT` through a host LRU cache, keeping them completely out of GPU RAM.
- **0-ULP RDNA3 (`gfx1151`) HIP kernels (`kernels/`):** Custom HIP kernels replace rocBLAS/hipBLASLt on the hot path—`wmma` FP16/BF16 GEMMs for prefill, opt-in whole-engine **`W4A4`** (`W4H32`: `RHT32` + `gs=32` signed INT4 repack + `v_wmma_i32_16x16x16_iu4_w32` & grouped MoE kernels across all 8 families), native **`W4A8`** (`FQ4` uniform-`gs=256` INT4 repack + `v_wmma_i32_16x16x16_iu8` B-in-LDS + `sudot4`) for Muse-Glimmer-1.5, quantized `int8`-activation routed-expert decode (`q8_experts`), native bit-exact `MXFP4`/`MXFP8` E8M0 decoders, and vectorized `Q4_0`/`Q4_1`/`Q5_KR`/`IQ1_S`–`IQ3_XXS` matvecs. Fixed accumulation orders (such as ascending expert-ID gather-sum) and hardware overflow guards guarantee **0-ULP bit-exact** outputs across `1–16` concurrent streams and between plain and speculatively drafted runs.
- **Batched speculative drafting & margin-calibrated dynamic verification (`src/{ds4,dflash,q4x,ink2,hy4,mc5,lfm3,m5,mg}/`, `include/osmos/run/draft.h`):** Supports DSpark (DeepSeek, MiniCPM5), DFlash2 parallel block drafters (Qwen4 `B=8`, `osmos1.7b`, Muse-Glimmer-1.5 `B=16` with tile-aware multi-lane confidence policy), inline MTP (Qwen4, Qwen3.8, Inkling-2, Mistral 5 with Tekken v15 `Q4_0` shortlist head), and DFly2 (Hy4-flash), drafting all active lanes in a single pass (`oseq_draft_all`). Under heavy NVMe streaming (`<65%` residency, e.g. `ud-q2_k_xl-1214` and 502 GB lossless), DS4 DSpark combines its confidence logit with the top-1 vs top-2 output-head logit margin (`ops_argmax_add_margin`) and stops drafting at the deterministic expected tokens-per-cost optimum (`DraftDepth`), saving tens of gigabytes of wasted cold SSD reads while preserving near-resident fast-skip speed on `<160 GB` packs.
- **1M-context paged KV cache & sparse/hybrid attention (`src/mem/kv_pool.c`, `kernels/attn_*.hip`, `kernels/m5_*.hip`, `src/lsa/`):** Concurrent streams share one dynamically paged KV pool with 4-tier reclamation (idle eviction → draft-page trim → lossless reading preemption → youngest-lane refusal). Each architecture runs its native long-context attention at full accuracy: FP4 compressed latent KV + two-stage sparse index selection (DeepSeek, Hy4-flash), hybrid 39× SWA-2048 `F16` + 13× Global NoPE paged `Q4_1` KV (`4.06 GiB @ 1M`, Muse-Glimmer-1.5), hybrid Householder-3 Gated DeltaProduct + 4-head FP8 Lightning Indexer sparse MQA + Wide Residual (Mistral 5), hybrid DeltaNet/Gated-SSM + sliding-window + full attention (Qwen4, Qwen3.8, MiniCPM5), and distilled 512K Latent Sparse Attention (`D-LSA`, `osmos1.7b`).
- **Two-process native serving & prefix slots (`tools/api/`, `tools/serve/`, `src/serve/{slots,slots_async}.c`, `src/mem/hip_state_parts.c`):** `osmos-api` (OpenAI HTTP/SSE frontend with `http_stream_open_raw_h` `sendmsg` header+frame coalescing and one-pass `tokenizer_encode_mark`) drives `osmos-serve` (GPU worker) over a framed pipe with background `LINE_GEN` parsing (`stdin_reader`), multi-lane `auto_kv` sizing, SRPT batched adaptive 4-page chunked prefill (`SERVE_INTERLEAVE_CHUNK_PAGES = 4`) with wait-queue backfilling and lazy KV reclamation, confidence-ranked multi-lane draft budgeting (`draft_rank_alloc`), and non-destructive RAM + async-spilled NVMe conversation prefix slots backed by ledger-tracked pinned async DMA (`STATE_CHUNK`) and 4-lane xxh64-style streaming checksums (`StatePartsHash`) for instant multi-turn cache hits.

---

## Build & test

**AMD Strix Halo (`gfx1151`, ROCm / HIP 7.15+)** *(avoid ROCm 7.2, which triggers false f16 range overflows)*:

```sh
make -j16 && make -j16 serve api       # libosmos.a, libosmos_hip.a, bin/osmos-serve, bin/osmos-api
make tests && make asan && make tsan   # host unit tests & sanitizers
make api-test && python3 tools/install/test_install.py
make gpu-tests                         # GPU & whole-model bit-exactness suites
```

**NVIDIA Blackwell / CUDA (`sm_120`, CUDA 13.0 + Clang 20+):**

```sh
make -j12 cuda cuda-serve api          # libosmos.a, libosmos_cuda.a, bin/cuda/osmos-serve, bin/osmos-api
CUDA_VISIBLE_DEVICES=0 make -j12 cuda-tests  # CUDA kernel & engine bit-exactness suites
# Serve multi-GPU / tiered CPU offload: pass --devices 0,1 (or auto) and --cpu-threads <N>
```

<details>
<summary>Reproducing benchmarks &amp; repository layout</summary>

```sh
powerprofilesctl set performance

python3 tools/serve/decode_bench.py --config ~/Models/osmos/<pack>/osmos.json --prompts <dir> --streams 1,2,4,8
python3 tools/serve/throughput_bench.py --config ~/Models/osmos/<pack>/osmos.json --prompts <dir> --streams 1,2,4,8
python3 tools/serve/agent_bench.py --only osmos --config ~/Models/osmos/<pack>/osmos.json --prompts <dir>
python3 tools/serve/session_bench.py --fixture <fixture.json> --config ~/Models/osmos/<pack>/osmos.json --pack <pack> --plain
python3 tools/docs/make_charts.py      # regenerate docs/charts/*.png
```

| Path | Role |
| --- | --- |
| `include/osmos/` | Public C headers |
| `src/model/`, `src/mem/`, `src/run/` | GGUF, weights, `KvPool`, expert membrane cache, unified engine |
| `src/{ds4,q4x,ink2,hy4,lfm3,mc5,m5,mg,lsa}/` | Model family implementations |
| `src/{dflash,recur,vision,serve,text,cpu,npu}/` | Drafters, looped adapters, vision, slots, tokenizers, CPU/NPU lanes |
| `kernels/` | HIP/CUDA kernels |
| `tests/`, `tests/gpu/`, `tests/api/` | Host, GPU, and HTTP API test suites |
| `tools/`, `oracle/`, `docs/` | `osmos-api`, `osmos-serve`, installer, benchmarks, docs |

</details>

---

## Docs, credits & license

- **Docs:** [DESIGN.md](DESIGN.md) (architecture & kernel notes) · [CHANGELOG.md](CHANGELOG.md) (release notes & contributor credits) · [CONTRIBUTING.md](CONTRIBUTING.md)
- **Upstream libraries & models:** [libevt](https://github.com/mrsirg97-rgb/libevt), [Project Maya](https://github.com/mw00/project-maya), [llama.cpp](https://github.com/ggml-org/llama.cpp), [vLLM](https://github.com/vllm-project/vllm), [Talus](https://github.com/nsbradley88/talus-public), [STBLarge](https://github.com/joyzhang14-14/STBLarge), [stb_image](https://github.com/nothings/stb), [Meta](https://huggingface.co/meta-models), [DeepSeek](https://github.com/deepseek-ai), [Mistral AI](https://huggingface.co/mistralai), [Qwen](https://huggingface.co/Qwen), [OpenBMB](https://huggingface.co/openbmb), [Thinking Machines](https://huggingface.co/thinkingmachines), [Liquid AI](https://huggingface.co/LiquidAI), [Tencent](https://huggingface.co/tencent) / [AngelSlim](https://huggingface.co/AngelSlim), [RadixArk](https://huggingface.co/RadixArk), [unsloth](https://huggingface.co/unsloth), [ISTA-DASLab](https://huggingface.co/ISTA-DASLab), [PG-19](https://huggingface.co/datasets/deepmind/pg19).
- **License:** MIT ([LICENSE](LICENSE)); third-party material keeps its own license.
