# libosmos

Local AI inference engine in C and HIP for **AMD Strix Halo (128 GB)**. No Python at runtime.

Run 1.7B–768B models at 256K–1M context — including multiple concurrent coding agents — behind a single OpenAI-compatible HTTP server (`osmos-api`). Every output is **bit-exact** across 1–16 concurrent streams, plain or speculatively drafted.

> ### This fork: what it adds to upstream libosmos
>
> [aiordanescu/libosmos](https://github.com/aiordanescu/libosmos) branch **`strix`** = upstream's v0.30.1 release
> ([mrsirg97-rgb/libosmos](https://github.com/mrsirg97-rgb/libosmos) tag `v0.30.1`, `e65124a4`) with our
> open pull requests merged. It is what our Strix Halo box serves its Qwen4-35B-A3B daily driver from (`osmos-api` on
> `:8081`: ISTA-DASLab's GSQ-RCO IQ3_XXS, stock (no loop adapter), inline MTP head, the pack's shipped settings: 1 lane, 1M context)
> and DeepSeek-V4.1-Flash-1214 (the maintainer's `osmos-evo-1214` pack, stock, DSpark drafter).
> Each feature lands upstream through its own PR; every feature merged into `strix` updates this table in the same push.
>
> | Feature | What it does | Measured (Strix Halo) | Upstream |
> |---|---|---|---|
> | (none open) | `strix` is v0.30.1 as released: every feature this fork carried is upstream | | |
>
> Upstream now (were this fork's rows): Qwen4's DFlash2 drafter (#123) and a DFlash2 drafter beside a looped core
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
| `osmos35b` | osmos35b (Q2 QAT + Q8 dense) | 57.5 GB · 1M | `python3 tools/install/osmos_install.py osmos35b --serve` |
| `qwen4-35b-a3b-gsq-iq3xxs` | Qwen4-35B-A3B (GSQ-RCO) | 56.5 GB · 1M | `python3 tools/install/osmos_install.py qwen4-35b-a3b-gsq-iq3xxs --serve` |
| `qwen4-35b-a3b-q4` | Qwen4-35B-A3B (Q4) | 65 GB · 1M | `python3 tools/install/osmos_install.py qwen4-35b-a3b-q4 --serve` |
| `qwen4-35b-a3b-fp8` | Qwen4-35B-A3B (Lossless FP8) | 81 GB · 1M | `python3 tools/install/osmos_install.py qwen4-35b-a3b-fp8 --serve` |
| `osmos-evo-inkling` | Inkling-2-Small | 158 GB · 512K | `python3 tools/install/osmos_install.py osmos-evo-inkling --serve` |
| `qwen38-ud-iq3_xxs` | Qwen3.8 177B | 87 GB · 512K | `python3 tools/install/osmos_install.py qwen38-ud-iq3_xxs --serve` |
| `hy4-flash` | Hy4-flash 220B | 157 GB · 1M | `python3 tools/install/osmos_install.py hy4-flash --serve` |
| `osmos-evo-1214-s` | DeepSeek-V4.1-1214 768B *(Strix 128 GB)* | 332 GB · 1M | `python3 tools/install/osmos_install.py osmos-evo-1214-s --serve` |
| `osmos-evo-1214` | DeepSeek-V4.1-1214 768B *(Q2 floor)* | 362 GB · 1M | `python3 tools/install/osmos_install.py osmos-evo-1214 --serve` |
| `osmos-evo-1017` | DeepSeek-V4.1-1017 768B | 350 GB · 1M | `python3 tools/install/osmos_install.py osmos-evo-1017 --serve` |
| `inkling-2-mini` | Inkling-2 26B | 20 GB · 1M | `python3 tools/install/osmos_install.py inkling-2-mini --serve` |
| `minicpm5` | MiniCPM5-15B | 17 GB · 512K | `python3 tools/install/osmos_install.py minicpm5 --serve` |
| `osmos1.7b` | LFM3-1.7B | 1.9 GB · 256K | `python3 tools/install/osmos_install.py osmos1.7b --serve` |

<details>
<summary>All 23 packs &amp; installer flags (<code>--dflash2</code>, <code>--vision</code>, <code>--recur</code>, <code>--liberated</code>, <code>--npu</code>)</summary>

| Pack | Size | Context | Notes |
| --- | --- | ---: | --- |
| `osmos35b` | 16.6 GB + 41 GB Engram (SSD) | 1M | Q2_0-QAT + 6 FP8 layers + Q8_0 dense (~34 GiB all-resident); liberated + post-trained; supports `--dflash2`, `--vision`, `--recur` |
| `qwen4-35b-a3b-gsq-iq3xxs` | 15.5 GB + 41 GB Engram (SSD) | 1M | Fastest 35B MoE (~29 GiB RAM); supports `--dflash2`, `--vision`, `--recur` |
| `qwen4-35b-a3b-q4` | 23.7 GB + 41 GB Engram (SSD) | 1M | Fast Q4 Qwen4 (~37 GiB RAM); supports `--dflash2`, `--vision`, `--recur` |
| `qwen4-35b-a3b-fp8` | 39.8 GB + 41 GB Engram (SSD) | 1M | Lossless FP8 weights (~58 GiB RAM); supports `--dflash2`, `--vision`, `--recur`, `--liberated` |
| `qwen38-ud-iq3_xxs` | 84 GB + 3 GB MTP | 512K | All-resident 177B (`qwen38-ud-q4_k_xl`: 111 GB); supports `--vision`, `--recur`, `--npu` |
| `osmos-evo-inkling` | 158 GB + 1.3 GB drafter | 512K | Inkling-2-Small (`Q8` KV) |
| `inkling-2-mini` | 20 GB + 0.4 GB drafter | 1M | All-resident 26B (`-liberated`, `-liberated-s` variants available) |
| `minicpm5` | 16 GB + 0.86 GB DSpark | 512K | All-resident `Q8_0` 15B MoE |
| `osmos1.7b` | 1.9 GB | 256K | Tiny fast helper (LSA); supports `--npu` |
| `hy4-flash` | 92 GB + 63 GB Engram + 1.7 GB DFly2 | 1M | 220B MoE (`osmos-evo-hy4`: higher-precision delta) |
| `osmos-evo-1214-s` | 124.7 GB + 203 GB Engram + 4.7 GB DSpark | 1M | Strix Halo 128 GB flagship 768B DeepSeek-V4.1-1214 (all 384 experts: `IQ1_S`/`IQ2_XXS` routed + `Q8_0`/`Q6_K` dense) |
| `osmos-evo-1214` | 154.8 GB + 203 GB Engram + 4.7 GB DSpark | 1M | Quality-flagship 768B DeepSeek-V4.1-1214 (zero 1-bit: `IQ2_XXS`/`IQ2_XS`/`Q2_K` experts + `Q8_0`/`Q6_K` dense; shares Engram & DSpark with `1214-s`) |
| `osmos-evo-1017` | 147 GB + 203 GB Engram | 1M | 768B DeepSeek-V4.1-1017 (`osmos-evo-1017-fast`: `keep=271` all-resident; `ud-iq1_s`/`iq1_m`/`iq2_xxs` stock quants) |
| `gsq-rco-coder` | 72.1 GB + 203 GB Engram (shared) | 1M | 192-expert all-resident DeepSeek coder (`-uncensored` variant available) |

Installer flags:
- `--dflash2`: use Qwen4's DFlash2 parallel block drafter instead of inline MTP (opt-in on all Qwen4 packs; composes with `--recur` and `--vision`).
- `--vision`: add native GPU image input (`image_url` base64 PNG/JPEG) on Qwen4 and Qwen3.8 packs.
- `--recur [<ckpt>] [--recur-passes T] [--recur-prompt-split]`: wire a recurrent-depth adapter (`titus`, `loop4hc`, `xupremix`, `alesha`; DeepSeek's R5-A checkpoints `r5a-000250`, `r5a-000300`, `v41-000060`).
- `--liberated` / `--abliterated`: apply a weight overlay without modifying base shards (`qwen4-35b-a3b-fp8`'s `kl2` overlay; huihui-ai overlays on the DeepSeek `osmos-evo-1017`/`ud-*` and `qwen38-*` packs).
- `--npu`: enable XDNA 2 NPU prompt assist (`osmos-evo-1214[-s]`, `osmos-evo-1017[-fast]`, `ud-*`, `gsq-rco-coder[-uncensored]`, `qwen38-ud-iq3_xxs`, `osmos1.7b`); needs `amdxdna` + `libxrt-dev`.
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
- **Serving:** `served_name`, `parallel` (`1..64`), `max_tokens`, `max_body_mb` (`1..128`), `ignore_fields`, `fill_orphans`, `preserve_thinking`, `temperature`, `top_p`, `top_k`
- **Memory & KV:** `budget_gib`, `drafted_budget_gib`, `fill_gib`, `kv_tokens`, `kv_gb`, `kv_q8`, `slots` (`keep`, `dir`, `cap`, `gb`, `ram_gb`, `min`, `days`)
- **Add-ons:** `drafter` (`"inline"` or path), `drafter_feature` (`"mean"` \| `"hc_mixed"`), `draft_depth`, `engram`, `overlay`, `picks`, `keep` (requires `picks`), `lsa`, `rope_stages`, `int8`, `no_guess`, `stream_ngram`, `npu`, `npu_share`, `recur` (`path`, `passes`, `cd`, `cd_ref`, `prompt_split`), `vision` (`mmproj` or `rows`, `tokens`, `max_images`, `max_bytes`, `max_pixels`, `fetch_urls`)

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
| `osmos1.7b` | 32K | 108.0 / 208.2 / 375.4 / **599.5 tok/s** | — |
| `qwen4-35b-a3b-gsq-iq3xxs` | 32K | 55.6 / 97.9 / 162.7 / **237.4 tok/s** | 145.5 / 174.9 / 272.8 / **355.3 tok/s** |
| `osmos35b` | 32K | 51.4 / 92.4 / 149.6 / **227.7 tok/s** | 100.2 / 166.5 / 246.0 / **328.9 tok/s** |
| `qwen4-35b-a3b-q4` | 32K | 48.3 / 80.1 / 128.7 / **193.0 tok/s** | 100.5 / 143.0 / 219.6 / **295.3 tok/s** |
| `minicpm5` | 32K | 69.0 / 102.7 / 147.9 / **197.5 tok/s** | 97.6 / 131.4 / 193.8 / **252.2 tok/s** |
| `qwen4-35b-a3b-fp8` | 32K | 30.0 / 52.2 / 86.3 / **136.1 tok/s** | 63.9 / 99.9 / 159.9 / **213.0 tok/s** |
| `qwen38-ud-iq3_xxs` | 32K (512K S=4) | 30.9 / 52.2 / 67.7 (**79.8**) / **100.5 tok/s** | 48.0 / 75.3 / 92.5 (**101.8**) / **124.6 tok/s** |
| `inkling-2-mini` | 1M | 29.2 / 42.2 / 58.7 / **82.0 tok/s** | 35.2 / 51.5 / 73.9 / **99.4 tok/s** |
| `gsq-rco-coder` | 32K | 21.3 / 35.1 / 51.4 / **68.8 tok/s** | 30.5 / 47.2 / 61.5 / **74.4 tok/s** |
| `osmos-evo-1214-s` | 32K | 17.6 / 29.6 / 46.2 / **62.5 tok/s** | 25.8 / 38.5 / 51.6 / **66.0 tok/s** |
| `osmos-evo-1017` | 32K | 16.7 / 28.8 / 43.9 / **59.9 tok/s** | 25.7 / 28.0 / 49.4 / **63.4 tok/s** |
| `osmos-evo-1214` | 32K | 15.3 / 24.9 / 39.1 / **50.7 tok/s** | 20.8 / 32.9 / 41.6 / **55.4 tok/s** |
| `hy4-flash` | 1M | 17.6 / 19.4 / 37.9 / **48.7 tok/s** | 15.2 / 28.2 / 44.7 / **54.3 tok/s** |
| `osmos-evo-inkling` | 512K | 10.8 / 20.8 / **28.2** / 27.4 tok/s | 13.6 / 20.1 / **28.9** / 24.7 tok/s |

#### 4 concurrent coding agents × 8 turns (`tools/serve/agent_bench.py`, 32/32 turns)

| Metric | `osmos1.7b` | `osmos35b` | `qwen4-gsq` | `qwen4-q4` | `qwen4-fp8` | `minicpm5` | `qwen38` | `inkling-2-mini` | `gsq-rco-coder` | `hy4-flash` | `1214-s` | `osmos-evo-1017` | `1214` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Wall time (32 turns) | **56.4 s** | **83.4 s** | **86.6 s** | **93.5 s** | **98.0 s** | **101.5 s** | **142.2 s** | **143.5 s** | **295.7 s** | **321.9 s** | **333.6 s** | **445.7 s** | **498.0 s** |
| First token, p50 / p95 | 0.27 / 2.99 s | **0.71 / 8.08 s** | 0.73 / 9.37 s | 0.98 / 9.55 s | 0.73 / 9.00 s | 0.67 / 8.31 s | 1.46 / 16.81 s | 1.31 / 15.86 s | 3.95 / 28.88 s | 2.99 / 47.56 s | **4.51 / 36.90 s** | 7.36 / 44.58 s | 8.29 / 50.63 s |
| Turn done, p50 / p95 | 4.08 / 7.25 s | **5.81 / 15.35 s** | 6.28 / 16.73 s | 7.67 / 17.15 s | 7.53 / 18.10 s | 8.45 / 18.61 s | 10.00 / 35.11 s | 12.12 / 29.68 s | 30.54 / 64.73 s | 31.70 / 74.16 s | **37.41 / 74.99 s** | 44.05 / 89.00 s | 52.66 / 106.56 s |

#### Multi-conversation throughput with SSD slot swaps (`tools/serve/throughput_bench.py`)

| Pack | Drafted: 1 / 2 / 4 / 8 streams | Plain: 1 / 2 / 4 / 8 streams | S=8 wall |
| --- | ---: | ---: | ---: |
| `osmos1.7b` (256K) | — | 104.9 / 200.3 / 357.0 / **563.2 tok/s** | **37.1 s** |
| `qwen4-35b-a3b-gsq-iq3xxs` | 154.8 / 214.0 / 274.5 / **363.6 tok/s** | 55.9 / 97.1 / 140.4 / **188.9 tok/s** | **88.1 s** |
| `osmos35b` | 162.6 / 219.1 / 290.8 / **337.3 tok/s** | 51.9 / 91.5 / 131.7 / **180.5 tok/s** | **84.3 s** |
| `qwen4-35b-a3b-q4` | 153.6 / 196.6 / 239.3 / **283.3 tok/s** | 48.5 / 80.0 / 112.6 / **153.3 tok/s** | **95.6 s** |
| `qwen4-35b-a3b-fp8` | 108.4 / 136.2 / 187.8 / **233.4 tok/s** | 30.1 / 52.2 / 75.4 / **105.3 tok/s** | **106.9 s** |
| `minicpm5` | 119.6 / 141.0 / 182.5 / **217.6 tok/s** | 67.5 / 98.4 / 126.7 / **160.8 tok/s** | **90.4 s** |
| `qwen38-ud-iq3_xxs` | 70.9 / 92.4 / 109.2 / **123.9 tok/s** | 31.1 / 45.7 / 61.5 / **85.2 tok/s** | **155.4 s** |
| `inkling-2-mini` | 37.4 / 44.9 / 69.2 / **82.6 tok/s** | 28.9 / 36.2 / 53.8 / **65.5 tok/s** | **170.7 s** |
| `gsq-rco-coder` | 43.5 / 57.2 / 66.3 / **74.7 tok/s** | 21.5 / 34.1 / 44.2 / **55.9 tok/s** | **350.2 s** |
| `osmos-evo-1214-s` | 30.5 / 45.0 / 57.9 / **74.7 tok/s** | 17.8 / 29.5 / 38.1 / **51.1 tok/s** | **386.1 s** |
| `osmos-evo-1017` | 31.2 / 43.8 / 47.8 / **56.3 tok/s** | 18.1 / 28.3 / 37.2 / **45.1 tok/s** | **505.1 s** |
| `osmos-evo-1214` | 27.4 / 37.6 / 47.9 / **53.3 tok/s** | 16.0 / 25.7 / 33.6 / **41.6 tok/s** | **541.9 s** |
| `hy4-flash` | 29.6 / 40.4 / 47.2 / **54.6 tok/s** | 18.6 / 24.9 / 31.7 / **41.1 tok/s** | **311.8 s** |
| `osmos-evo-inkling` (1/2/4) | 22.7 / 26.8 / **32.5 tok/s** | 16.3 / 21.6 / **26.7 tok/s** | **256.6 s** (S=4) |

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
| `osmos1.7b` | **8,428** | **7,264** | **6,768** | **6,540** | **6,138** | **5,754** @ 250K |
| `minicpm5` | **4,440** | **3,358** | **2,523** | **1,668** | **974** | **533** @ 256K |
| `osmos35b` | **2,630** | **2,599** | **2,576** | **2,508** | **2,405** | **2,154** @ 256K · **1,847** @ 512K · **1,433** @ 1M |
| `qwen4-35b-a3b-fp8` | **2,410** | **2,412** | **2,380** | **2,329** | **2,239** | **2,053** @ 256K · **1,760** @ 512K · **1,379** @ 1M |
| `qwen4-35b-a3b-gsq-iq3xxs` | **2,352** | **2,316** | **2,297** | **2,250** | **2,150** | **1,952** @ 256K · **1,700** @ 512K · **1,341** @ 1M |
| `qwen4-35b-a3b-q4` | **2,302** | **2,278** | **2,247** | **2,204** | **2,121** | **1,929** @ 256K · **1,702** @ 512K · **1,334** @ 1M |
| `inkling-2-mini` | **1,516** | **1,548** | **1,477** | **1,336** | **1,095** | **812** @ 256K · **523** @ 512K |
| `qwen38-ud-iq3_xxs` | **1,320** | **1,312** | **1,298** | **1,273** | **1,231** | **639** @ 508K |
| `gsq-rco-coder` | 259\* | **568** | **688** | **750** | **704** | — |
| `osmos-evo-1214-s` | 189\* | **465** | **595** | **649** | **655** | **574** @ 256K |
| `hy4-flash` | **658** | **643** | **646** | **635** | **613** | **407** @ 1,014K |
| `osmos-evo-1214` | 192\* | **389** | **541** | **615** | **576** | **520** @ 256K |
| `osmos-evo-1017` | 159\* | **403** | **531** | **610** | **592** | **285** @ 1,013K |
| `osmos-evo-inkling` | **388** | **393** | **384** | **365** | **318** | **267** @ 256K |

\*Includes cold SSD Engram/expert warmup at 4K. Qwen4 1M runs measured at `1,048,064` tokens (`12.2–13.1 min` end-to-end; `1,096–1,171 tok/s` marginal past 512K).

#### Single-stream plain decode across depth (tok/s)

| Pack | 4K | 16K | 32K | 64K | 128K | 250K–1M endpoints | 4K → 128K |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `osmos1.7b` | **105.0** | **102.2** | **101.8** | **100.8** | **99.0** | **96.6** @ 250K | −5.7% |
| `minicpm5` | **68.4** | **63.2** | **58.3** | **49.6** | **37.7** | **26.5** @ 256K | −44.9% |
| `qwen4-35b-a3b-gsq-iq3xxs` | **54.8** | **54.0** | **54.9** | **53.4** | **50.5** | **46.9** @ 256K · **41.8** @ 512K · **35.7** @ 1M | −8.0% |
| `osmos35b` | **51.1** | **50.5** | **50.8** | **49.5** | **47.1** | **43.9** @ 256K · **39.3** @ 512K · **33.9** @ 1M | −7.8% |
| `qwen4-35b-a3b-q4` | **47.3** | **47.3** | **47.1** | **46.5** | **44.5** | **42.1** @ 256K · **38.4** @ 512K · **33.6** @ 1M | −5.8% |
| `qwen38-ud-iq3_xxs` | **31.1** | **30.9** | **30.6** | **30.2** | **28.9** | — | −6.9% |
| `qwen4-35b-a3b-fp8` | **29.8** | **29.6** | **29.6** | **29.2** | **28.5** | **27.3** @ 256K · **25.5** @ 512K · **23.1** @ 1M | −4.5% |
| `inkling-2-mini` | **28.9** | **27.6** | **26.2** | **23.7** | **19.8** | **14.9** @ 256K | −31.5% |
| `osmos-evo-inkling` | **22.6** | **22.1** | **21.2** | **19.7** | **17.2** | — | −23.9% |
| `gsq-rco-coder` | **21.3** | **21.1** | **21.0** | **20.7** | **20.6** | — | −3.2% |
| `osmos-evo-1017` | **20.3** | **20.0** | **19.8** | **19.7** | **19.5** | — | −3.6% |
| `hy4-flash` | **18.6** | **18.5** | **18.2** | **18.2** | **17.9** | — | −3.5% |
| `osmos-evo-1214-s` | **16.6** | **16.2** | **16.5** | **16.7** | **16.5** | **15.5** @ 256K | −0.5% |
| `osmos-evo-1214` | **14.7** | **13.7** | **14.3** | **14.7** | **14.3** | **12.7** @ 256K | −2.7% |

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
| `qwen4-35b-a3b-gsq-iq3xxs` | **135.7** / 55.6 (`150.8` greedy · **96.0** `--dflash2`) | **12.8 s** (`12.2 s` DF2) | **23.5 GiB** (**22.4** DF2) |
| `qwen4-35b-a3b-q4` | **124.2** / 48.3 (`124.2` greedy · **77.4** `--dflash2`) | **11.8 s** (`13.3 s` DF2) | **23.6 GiB** (**22.4** DF2) |
| `osmos35b` | **112.2** / 51.6 (`132.4` greedy · **86.8** `--dflash2`) | **12.2 s** (`14.6 s` DF2) | **24.1 GiB** (**22.6** DF2) |
| `osmos1.7b` | **103.7** tok/s (`104.7` greedy) | **7.5 s** | **5.5 GiB** |
| `inkling-2-mini` | **81.5** / 28.6 (`87.4` greedy) | **28.0 s** | **28.0 GiB** |
| `qwen4-35b-a3b-fp8` | **81.0** / 30.2 (`86.3` greedy · **53.5** `--dflash2`) | **15.2 s** (`17.2 s` DF2) | **26.0 GiB** (**24.5** DF2) |
| `minicpm5` | **76.3** / 65.6 | **14.0 s** | **12.0 GiB** |
| `qwen38-ud-iq3_xxs` | **72.9** / 31.3 | **23.3 s** | **49.6 GiB** |
| `gsq-rco-coder` | **48.3** / 21.7 (`50.5` greedy) | **52.9 s** | **16.6 GiB** *(77.1 total)* |
| `osmos-evo-1214-s` | **38.0** / 18.0 (**45.7** greedy) | **70.2 s** (`67.7 s` greedy) | **18.1 GiB** |
| `osmos-evo-1017` | **40.4** / 18.5 (**41.5** greedy) | **75.7 s** (`70.2 s` greedy) | **17.3 GiB** |
| `osmos-evo-1214` | **30.0** / 16.4 (**39.5** greedy) | **86.2 s** (`76.8 s` greedy) | **18.1 GiB** |
| `hy4-flash` | **36.0** / 19.1 | **37.2 s** | **22.7 GiB** |
| `osmos-evo-inkling` | **36.0** / 16.7 | **86.8 s** | **21.4 GiB** |

</details>

### Quality & optional add-ons

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/charts/quality_eval-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="docs/charts/quality_eval-light.png">
  <img alt="Coding, Math, and Tool-Calling Quality at Shipped Defaults" src="docs/charts/quality_eval-light.png">
</picture>

<details>
<summary>Task evals, 256K–1M needle recall, <code>--recur</code>, <code>--vision</code>, <code>--keep</code>, and <code>--npu</code> tables</summary>

#### Task evaluation (`ctx=16384`, `max_tokens=4096`, 0 HTTP/tool-parse errors)

| Pack | HumanEval-164 | GSM8K-100 | Agent-Tool-20 |
| --- | ---: | ---: | ---: |
| `osmos-evo-inkling` | **154/164 (93.9%)** | **97/100 (97.0%)** | **19/20 (95.0%)** |
| `qwen4-35b-a3b-q4` | **154/164 (93.9%)** | **99/100 (99.0%)** | — |
| `qwen4-35b-a3b-fp8` | **153/164 (93.3%)** | **99/100 (99.0%)** | — |
| `hy4-flash` | **153/164 (93.3%)** | **98/100 (98.0%)** | **19/20 (95.0%)** |
| `inkling-2-mini` | **151/164 (92.1%)** | **96/100 (96.0%)** | **16/20 (80.0%)** |
| `osmos-evo-1214-s` | **151/164 (92.1%)** | **98/100 (98.0%)** | — |
| `osmos-evo-1214` | **151/164 (92.1%)** | **97/100 (97.0%)** | — |
| `osmos-evo-1017` | **149/164 (90.9%)** | **99/100 (99.0%)** | **17/20 (85.0%)** |
| `qwen38-ud-iq3_xxs` | **148/164 (90.2%)** | **97/100 (97.0%)** | **17/20 (85.0%)** |
| `osmos1.7b` | **110/164 (67.1%)** | **94/100 (94.0%)** | **14/20 (70.0%)** |

#### Max-context multi-needle recall (10 planted + 1 unplanted)

| Pack | Depth | Planted / Unplanted | Decode at max depth |
| --- | ---: | ---: | ---: |
| `qwen4-35b-a3b-q4` | 1,036K | **10/10 · 1/1** | 37.8 tok/s |
| `hy4-flash` | 1,014K | **10/10 · 1/1** | 21.5 tok/s |
| `inkling-2-mini` | 1,014K | **10/10 · 1/1** | 10.7 tok/s |
| `osmos-evo-1017` | 1,013K | 7/10 *(11/11 teacher-forced)* · **1/1** | 20.8 tok/s |
| `qwen38-ud-iq3_xxs` | 508K | **10/10 · 1/1** | 36.5 tok/s |
| `osmos-evo-inkling` | 511K | **10/10 · 1/1** | 12.6 tok/s |
| `osmos1.7b` | 250K | **9/10 · 1/1** | **83.7 tok/s** |
| `minicpm5` | 128K | **10/10 · 1/1** | 37.4 tok/s |

#### Recurrent-depth adapters (`--recur`, `S=1 / S=4`, 0 hash diffs)

| Pack + Adapter | Flag | Plain `S=1 / S=4` | Drafted `S=1 / S=4` |
| --- | --- | ---: | ---: |
| `qwen4-gsq` + Titus (`T=3`) | `--recur titus --dflash2` | `31.3 / 73.8` | **65.1 / 103.7 tok/s** *(MTP: 59.5 / 97.4)* |
| `qwen4-q4` + Titus (`T=3`) | `--recur titus` | `25.7 / 68.4` | **40.5 / 101.3 tok/s** |
| `qwen4-q4` + Loop4-HC (`T=3`) | `--recur loop4hc [--recur-prompt-split]` | `26.5 / 56.8` | **41.5 / 75.8 tok/s** |
| `qwen38` + Titus (`T=2` / `T=3`) | `--recur titus` | `21.5 / 47.0` (`16.4 / 37.0`) | **37.2 / 64.5** (**23.4 / 50.3**) |
| `osmos-evo-1017` + R5-A (`T=2`) | `--recur` | `13.0 / 34.4` | **20.3 / 40.1 tok/s** |

#### Native GPU vision (`--vision`, Qwen4 `mmproj-BF16.gguf`)

| Resolution | Merged tokens | GPU encode | Repeat multi-turn `IMG` (LRU) |
| --- | ---: | ---: | ---: |
| `300×200` (1M cap) | 70 | **22.0 ms** | **0.25 ms** |
| `1024×768` (1M cap) | 768 | **241.7 ms** | — |
| `1920×1080` (1M cap) | 1,008 | **354.0 ms** | **2.02 ms** |
| `3840×2160` (4M cap) | 4,080 | **3.04 s** | — |

#### Load-time expert pruning (`--keep`) & XDNA 2 NPU (`--npu`)

- **`osmos-evo-1017-fast` (`keep=271`, all-resident):** prefill **472 / 611 / 682 / 677 tok/s** (16K–128K), `decode_bench` plain **20.3 / 33.9 / 49.3 / 66.3** & drafted **30.7 / 45.6 / 51.4 / 66.0 tok/s**, `agent_bench` 4×8 **324.2 s** (vs 445.7 s streamed), HumanEval **157/164**.
- **`--npu` (8K prompt):** `osmos-evo-1017` `630 →` **646 tok/s** (+2.5%), `qwen38` `938 →` **947 tok/s** (+1.0%), `osmos1.7b` `7,038 →` **7,118 tok/s** (peak **7,164**).

</details>

---

## Build & test

Requires Linux on AMD Strix Halo (`gfx1151`), **ROCm / HIP 7.15+** *(avoid ROCm 7.2, which triggers false f16 range overflows)*, and NVMe SSD with `O_DIRECT`.

```sh
make -j16 && make -j16 serve api       # libosmos.a, libosmos_hip.a, bin/osmos-serve, bin/osmos-api
make tests && make asan && make tsan   # host unit tests & sanitizers
make api-test && python3 tools/install/test_install.py
make gpu-tests                         # GPU & whole-model bit-exactness suites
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
| `src/{ds4,q4x,ink2,hy4,lfm3,mc5,lsa}/` | Model family implementations |
| `src/{dflash,recur,vision,serve,text,cpu,npu}/` | Drafters, looped adapters, vision, slots, tokenizers, CPU/NPU lanes |
| `kernels/` | HIP/CUDA kernels |
| `tests/`, `tests/gpu/`, `tests/api/` | Host, GPU, and HTTP API test suites |
| `tools/`, `oracle/`, `docs/` | `osmos-api`, `osmos-serve`, installer, benchmarks, docs |

</details>

---

## Docs, credits & license

- **Docs:** [DESIGN.md](DESIGN.md) (architecture & kernel notes) · [CHANGELOG.md](CHANGELOG.md) (release notes & contributor credits) · [CONTRIBUTING.md](CONTRIBUTING.md)
- **Upstream libraries & models:** [libevt](https://github.com/mrsirg97-rgb/libevt), [Project Maya](https://github.com/mw00/project-maya), [llama.cpp](https://github.com/ggml-org/llama.cpp), [vLLM](https://github.com/vllm-project/vllm), [Talus](https://github.com/nsbradley88/talus-public), [stb_image](https://github.com/nothings/stb), [DeepSeek](https://github.com/deepseek-ai), [Qwen](https://huggingface.co/Qwen), [OpenBMB](https://huggingface.co/openbmb), [Thinking Machines](https://huggingface.co/thinkingmachines), [Liquid AI](https://huggingface.co/LiquidAI), [Tencent](https://huggingface.co/tencent) / [AngelSlim](https://huggingface.co/AngelSlim), [RadixArk](https://huggingface.co/RadixArk), [unsloth](https://huggingface.co/unsloth), [ISTA-DASLab](https://huggingface.co/ISTA-DASLab), [PG-19](https://huggingface.co/datasets/deepmind/pg19).
- **License:** MIT ([LICENSE](LICENSE)); third-party material keeps its own license.
