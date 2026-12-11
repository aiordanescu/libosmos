# DFlash2 on Qwen4-35B-A3B: what v0.28.1 does with it, and the plan

Qwen4-35B-A3B has a published DFlash2 block drafter (RadixArk/Qwen4-35B-A3B-Dflash2; as llama.cpp GGUFs in
unsloth/Qwen4-35B-A3B-GGUF `MTP/dflash-*` and gufo-org/Qwen4-35B-A3B-DFlash2-GGUF). The three Qwen4 packs
(`qwen4-35b-a3b-q4`, `-fp8`, `-gsq-iq3xxs`) draft with the inline MTP head only. This note records what happens when
v0.28.1 is handed the drafter, and the changes that make it run. Status lines are kept current as the work lands.

## 1. What v0.28.1 does (measured on a Strix Halo box, stock `qwen4-35b-a3b-gsq-iq3xxs`)

| Source (pinned) | Result |
|---|---|
| unsloth `3260a77d`, `MTP/dflash-Qwen4-35B-A3B-Q4_K_M.gguf` | refused at load: `qwen4exp: general.architecture: a value this build does not run` |
| gufo-org `66d7eb47`, `Qwen4-35B-A3B-DFlash2-Q4_K_M.gguf` | the same refusal |
| RadixArk `162f0a55` (BF16 safetensors) through `tools/convert/dflash2_gguf.py` | the converter refuses: `not the layers osmos's drafter runs: every one sliding, none causal` |

Why:

1. **The file's layout.** Both published GGUFs are llama.cpp's: `general.architecture = dflash`, `dflash.*` keys,
   `selector_hidden` / `selector_predecessor` / `selector_successor`, `enc.output_norm`. `e_create`
   (`src/run/hip_engine_q4x.c`) builds DFlash2 for architecture `dflash2` alone; any other file goes to
   `q4x_mtp_create`, which refuses it. `q4x_dflash_create_for` reads architecture `dflash` as DSpark, whose keys
   (`dflash.sample_from_anchor`, `dflash.has_confidence_head`, `markov_w1`) these files do not have.
2. **Causal attention inside the block.** The checkpoint's config has `is_causal: true` (the GGUFs:
   `dflash.attention.causal = true`). The DFlash2 kernel here attends both ways inside its window
   (`Q4xDflashGeometry.window`: "its layers are not causal"). The converter refuses for that reason, and would next
   trip on `num_target_layers: null` (the target has 40).
3. **The tap's feature.** The drafter is trained on the hc-mixed attention input at checkpoint ids
   `[19, 23, 27, 31, 35]`: the input of layers 20, 24, 28, 32 and 36 after each layer's `hc_attn` mix (gufo's file
   records `dflash.target_layers = [20, 24, 28, 32, 36]`, `dflash.target_feature = hc_mixed`). A tap here is layer
   l's output residual, the mean of its hc streams (`q4x_tap`, after `q4x_moe`, `hip_q4x_step.c`). The layer lines
   up (the output of 19 is the input of 20); the feature does not.

   Checked against the references (2026-12-10). sglang (`qwen4_exp.py` b98ec870) captures in layer id + 1
   (`qwen3_vl.py`'s `set_dflash_layers_to_capture`: `val + 1`) the return of `_prepare_attn_stage`: the
   `GatedResidual.mix` read the attention consumes (`hyperconnection.py` e2eceb4f), D wide, from the streams after
   the per-stream `hc_norm`, gated, combined; Qwen4's layers have no `input_layernorm` of their own (deleted in
   `qwen4_exp.py`: "the gated reads normalize the streams themselves"), and a PLE layer adds its embedding before the
   read. gufo (`dflash2.hpp` 62636348: "the layer's mixed read, the hyper-connection mix its attention consumes") the
   same. That is `b.mixed` after `q4x_mix(hc_attn_*)` here: `q4x_hc_gated_mean` of the normed streams `b.xn`, after
   `q4x_ple` on the PLE layer. llama.cpp (`qwen4exp.cpp` d521ac52) names the same tensor `hc_mixed` but feeds a
   DFlash drafter `hc_stream_mean` of the layer's input streams (`t_layer_inp`): today's mean feature, not the one
   the drafter was trained on.

The weights themselves map: RadixArk's 81 tensors match the converter's names one for one. Shapes: D 2048, 5 layers,
block 8, window 2048, selector rank 256 / top-k 16, mask token 248077.

## 2. The changes

Additions to `Q4xDflashGeometry`, after `final_tap`:

```c
#define Q4X_DF_FEATURE_MEAN 0     /* layer taps[i]'s output residual, its hc streams' mean (today's) */
#define Q4X_DF_FEATURE_HC_MIXED 1 /* the hc-mixed attention input of layer taps[i] + 1 (after its hc_attn mix) */
  bool causal; /* inside a round's block, place i attends the block's places <= i; the context in the window stays
                  visible to every place. false: both ways (Qwen3.8's, Inkling-2's) */
  int feature; /* what a tap is: Q4X_DF_FEATURE_* */
```

GGUF keys (architecture `dflash2`): `dflash2.attention.causal` (bool; absent: false) and `dflash2.target_feature`
(string, `mean` or `hc_mixed`; absent: `mean`). `taps[]` keep the checkpoint's ids in both kinds (the layer whose
output is the feature's place): for `hc_mixed` the rows are captured in layer `taps[i] + 1`, after its `hc_attn` mix.
Every existing drafter (Qwen3.8-Flash-Next, Inkling-2, MiniCPM5's DSpark) keeps its bits: absent keys mean today's
behavior.

| Part | Where | Status |
|---|---|---|
| Converter: `is_causal: true` written as the key, `target_block_count` from the target when the config has null, the feature kind recorded | `tools/convert/dflash2_gguf.py` | done (branch `dflash2-qwen4-a`): `--target-block-count 40 --target-feature hc_mixed`; Q8_0 (BF16 matrices the drafter's reader refuses, as before) |
| Geometry: the two fields read and checked | `src/q4x/dflash.c`, `include/osmos/q4x/dflash.h` | done (`test_q4x_dflash`) |
| Causal mask inside the block; the oracle the same | the attention core's DFlash kernel (`kernels/attn_core_draft.h` `attn_df`, `AttnCoreDesc.causal`; `q4x_df_attn` moved there), `oracle/q4x_dflash.py`, `test_q4x_dflash_ops_gpu`, `test_q4x_dflash_qwen4_gpu` | done; the drafter end to end against the oracle: see the branch's last commit |
| `hc_mixed` taps: the mixed rows captured in `layer_part` of layer `taps[i] + 1`, at the sub-batch's row offset | `src/q4x/hip_q4x_step.c` (`q4x_tap_mixed`), `src/q4x/q4x_impl.h`, `test_q4x_taps_mixed_gpu` | done (branch `dflash2-qwen4-b`) |
| The published GGUFs read directly (llama.cpp's `dflash` layout with `selector_*` tensors), routed by `e_create` | `src/q4x/dflash_llama.c`, `include/osmos/q4x/dflash_llama.h`, `src/run/hip_engine_q4x.c`, `test_q4x_dflash_llama` | done (branch `dflash2-qwen4-d`): unsloth `3260a77d` `MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf` loads, every tensor a role; no `target_feature` key there, so it runs with the streams' mean (what llama.cpp feeds it). The Q4_K_M files (unsloth's, gufo's) are refused by name: the selector's codebooks must be Q8_0 |
| An opt-in drafter on the Qwen4 packs (the inline MTP head stays the default) | `tools/install/packs.json`, the installer | done (branch `dflash2-qwen4-d`): `--dflash2` lays out drafter kind `dflash2` from the pack's `dflash2` key (`qwen4-35b-dflash2-q8`, the Q8_0 file above); the packs keep `drafter_kind: inline` |
| End to end on stock: drafted == plain, bit for bit; accepted tokens a round; 1 / 4 / 8 lanes against the MTP head | `e_create`, osmos-serve (`tools/serve/decode_bench.py`) | drafted == plain at 1 and 4 lanes with the pinned unsloth Q8_0 file (1,024-token prompts, 128 greedy tokens): with the packs' `hc_mixed` accepted / drafted 84 / 116 at 1 lane (43 steps, 2.95 tokens a step), 329 / 403 at 4, the converted file's own counts; read as the file records (the mean) 67 / 109 (60 steps, 2.12) and 248 / 355; speed against the MTP head not run yet |

### The causal mask, from the references

With `is_causal: true`, block place *i* (the anchor at place 0, at position P; masks after it) attends the context
rows at positions P + *i* - 2047 .. P - 1 (each place's own window: key *k* visible to query *q* iff
q - 2048 < k <= q) and the block's places 0 .. *i*, itself included. The context is the target's taps before the
anchor only (`hidden_norm(fc(taps))` through each layer's k / v projection, k norm and rope); the anchor has no
context row. Nothing else changes with `is_causal`: the dynamic convolutions stay inside the block (place 0 has no
place before it), the drafts are places 1 .., the selector the same. Sources: SpecForge `masks.py` (the training
mask: `qp >= kp`, `|qp - kp| < window`), sglang `models/dflash.py` (is_causal: `AttentionType.DECODER`, else
`ENCODER_ONLY`) and its DFlash worker (the block a target-verify extend at the prefix length, window left 2047),
llama.cpp `common/speculative.cpp` (the block `[id_last, mask x 7]` at n .. n + 7, `dflash.attention.causal`, absent
false), gufo `dflash2.hip` (`key - nctx > row` unseen). gufo alone measures the context window from the anchor for
every place (a few more old rows for places 1 .. 7 once the context passes ~2041 tokens); osmos follows the others.

The feature, settled by counts (section 4): `hc_mixed`. The pinned file records none, so the packs state it:
`"dflash2_feature": "hc_mixed"` beside `"dflash2"`, which `--dflash2` writes as `osmos.json`'s `drafter_feature`
(osmos-serve's `--drafter-feature`, `OsmosOptions.drafter_feature`). `q4x_dflash_llama_create` applies it only where
the file has no `target_feature`; a file that states another is refused by name. Absent everywhere: the streams'
mean, as before. dflash2_gguf.py's layout carries its own key and refuses the option.

What cuts the drafts a round: the per-draft confidence floor `OSMOS_DRAFT_CONF_MIN` 0.1 (and the cumulative one
a little), not the cost-depth rule of #109, which runs in the MTP path alone. The floors stay: with both off,
hc_mixed needs 6 % fewer rounds (857 against 911) for 41 % more verified rows (1.87 a token against 1.33).

Still open: an outside reference for the drafter fed the hc-mixed input (`test_q4x_taps_mixed_gpu` checks where the
rows land, against the forward's own probe; the counts below are the end-to-end evidence).

## 3. Beside a looped core (a second PR, stacked on this one)

v0.28.1 refuses a DFlash2 drafter beside `--recur` (`hip_q4x_recur.c`: "its taps a layer's one visit; a looped core
visits it T times"; `src/recur/schedule.c` refuses a tap inside the core). The rule now: **a tap reads its layer's
last visit, in both feature kinds** (`RecurVisit.later`, `docs/recur-q4x-notes.md` section 4):

- `mean`: layer `taps[i]`'s output on its last visit (a core layer's pass `T - 1`, any other layer's one visit).
- `hc_mixed`: layer `taps[i] + 1`'s `hc_attn` mix on that layer's last visit; when `taps[i] + 1` is the coda's first
  layer (Qwen4's 27 beside Titus's `[12, 28)` core), its one visit. With Titus's core, Qwen4's taps 19 and 23 read
  layers 20 and 24 on pass `T - 1`; 27, 31 and 35 read layers 28, 32 and 36, each visited once.

Verification runs the looped forward, so drafted == plain holds by construction and is tested; what changes is how
many drafts are accepted, which is measured, not assumed (the drafter was trained on the stock model's features). The
inline MTP head stays the default beside a loop.

Open: under Loop4-HC's Prompt-Split a prompt row's core taps read pass `T - 1`, while the layers after the core read
pass 0's exit for those rows (`RECUR_IN_SPLIT`): the drafter is seeded from prompt features of another kind than it
drafts on, and at a tap on `core_end - 1` the two feature kinds disagree for a prompt row. Bits are unaffected;
acceptance there is not measured.

| Part | Where | Status |
|---|---|---|
| `RecurVisit.later`: a layer's visits but its last | `include/osmos/recur/schedule.h`, `src/recur/schedule.c`, `tests/test_recur_schedule.c` | done, tested |
| The q4x refusal lifted; `mean` taps on the last visit | `src/q4x/hip_q4x_recur.c`, `layer()` in `src/q4x/hip_q4x_step.c` | done (`test_recur_q4x_taps_gpu`: stock, T 2, T 3) |
| `hc_mixed` capture on the last visit | `q4x_tap_mixed` in `src/q4x/hip_q4x_step.c` | done (`test_recur_q4x_taps_gpu`: stock, T 2, T 3) |
| The installer lets the DFlash2 drafter (`drafter_kind` `dflash2`, as `--dflash2` lays Qwen4's out) beside `--recur`; MiniCPM5's DSpark (`dflash`) stays refused there (no adapter) | `tools/install/manifest.py` `RECUR_DRAFTERS` | done (`test_install`: `--dflash2 --recur` on `qwen4-35b-a3b-gsq-iq3xxs` fetches the drafter with Titus's checkpoint) |
| `recur_taps_ok` still refuses a core tap for DeepSeek's forward, which has not defined its visit | `src/recur/schedule.c` | kept |
| Drafted == plain with Qwen4's DFlash2 drafter beside alesha-v3's loop (stock, T 2, T 3; 1 / 4 / 8 streams, a saved state, a mark, a rollback, a second turn) | `test_recur_q4x_draft` | done, bit for bit on `qwen4-35b-a3b-gsq-iq3xxs`; at every config at least 40 % of drafts accepted (stock 59.0 %, T 2 66.2 %, T 3 63.4 %), the taps zeroed before each seed falling under it (the mutation) |
| End to end through osmos-serve with the pinned unsloth file beside Titus's loop, T 3 | `tools/serve/decode_bench.py` | drafted == plain at 1 and 4 lanes: with the packs' `hc_mixed` accepted / drafted 86 / 122 (41 steps) and 348 / 406; read as the file records (mean) 66 / 106 (61 steps) and 253 / 355 |
| No drafter: every recur golden line the base's bits (`test_recur_q4x_golden`, 400 lines, 16 configs, against `5fc993e0`'s on `qwen4-35b-a3b-gsq-iq3xxs`) | | done |
| Speed beside a loop (tokens a second against the inline MTP head) | | not run |
| Flash-Next adapters' `dflash_bridges.*` (a rank-64 correction on taps 25, 35, 45) | `src/recur/fmt_v3_map.c` | accepted unused without a drafter; a drafter's taps beside them refused by name (`q4x_recur_make`, `recur_unused`) until they are wired (`test_recur_q4x_taps_gpu`: a copy of Titus's adapter with one such tensor) |

## 4. Numbers

Counts, not speed: stock `qwen4-35b-a3b-gsq-iq3xxs` with its streamed Engram, one lane, greedy, osmos-serve, five
prompts (code, prose, short, a thinking prompt, a longer code prompt), 3,342 tokens in every cell, the default floors;
the drafter RadixArk's checkpoint converted to Q8_0 (the same tensors as the pinned file), its feature set per row.
A round is one verify of the lane. Drafted == plain in every cell.

| Drafter | Rounds | Tokens a round | Accepted drafts a round | Accepted share | Verified rows a token |
|---|---|---|---|---|---|
| inline MTP head (the default, its cost-depth rule) | 933 | 3.58 | 2.58 | 66.9 % | 1.36 |
| DFlash2, `hc_mixed` taps | 911 | 3.67 | 2.67 | 68.8 % | 1.33 |
| DFlash2, `mean` taps (the pinned file read as it records) | 1,267 | 2.64 | 1.64 | 58.7 % | 1.44 |

By rounds, DFlash2 with the right tap is about even with the inline MTP head on stock: 2.4 % fewer rounds, about the
same rows. It beats the MTP head on the short, thinking and long-code prompts and loses on code and prose. Speed
(tokens a second) is not measured yet.

Outside reference, gufo's own engine on Strix Halo (UD-Q4_K_XL): DFlash2 Q4_K_M is 8-10 % over the built-in
MTP head on short answers (1 user 134.6 vs 124.6 tok/s, 8 users 241.9 vs 219.6) and 5-15 % slower on long-context
summaries. The MTP baseline on this build, stock `qwen4-35b-a3b-gsq-iq3xxs`, one lane: code 132.7, prose 81.7 tok/s.
