#ifndef OSMOS_VISION_MMPROJ_H
#define OSMOS_VISION_MMPROJ_H
/* a vision projector's GGUF (llama.cpp's mmproj: general.architecture "clip") read and checked whole: its shape from
   its metadata, every tensor claimed at the shape and type the encoder runs, nothing left over. qwen3vl_merger is the
   one projector it takes; another is refused by its name */
#include <stdbool.h>
#include <stdint.h>

#include "osmos/err.h"
#include "osmos/model/gguf.h"

#define MMPROJ_QWEN3VL "qwen3vl_merger"
#define MMPROJ_MAX_LAYERS 64
#define MMPROJ_ROPE_THETA 10000.0f /* the encoder's rotary base: transformers' and llama.cpp's (not in the file) */

typedef struct MmprojShape
{
  uint32_t n_embd, n_ff, n_head, head_dim, n_layer;
  uint32_t patch, merge;    /* a patch's pixels a side; patches a merged token a side */
  uint32_t pos_side;        /* the learned position table's side (its rows pos_side^2) */
  uint32_t proj_dim;        /* a merged token's width: the language model's n_embd */
  float eps;                /* the layer norms' */
  float mean[3], std[3];    /* the pixels' normalization */
} MmprojShape;

typedef struct MmprojLayer
{
  const GgufTensor *ln1_w, *ln1_b, *qkv_w, *qkv_b, *out_w, *out_b;
  const GgufTensor *ln2_w, *ln2_b, *up_w, *up_b, *down_w, *down_b;
} MmprojLayer;

typedef struct Mmproj
{
  Gguf *g;
  MmprojShape s;
  const GgufTensor *patch_w0, *patch_w1, *patch_b, *pos;
  const GgufTensor *post_w, *post_b, *fc1_w, *fc1_b, *fc2_w, *fc2_b;
  MmprojLayer layer[MMPROJ_MAX_LAYERS];
} Mmproj;

/* the file read and checked (NULL, why said: not a projector, a projector type not qwen3vl_merger, a shape or tensor
   it does not run - each named) */
Mmproj *mmproj_create(const char *path, char err[OSMOS_ERR]);
void mmproj_destroy(Mmproj *m);

#endif

/*
mmproj_create
  the metadata: clip.has_vision_encoder true, clip.projector_type "qwen3vl_merger", clip.use_gelu true (the blocks' GELU
  the tanh one: the models' hidden_act gelu_pytorch_tanh), no deepstack layer (clip.vision.is_deepstack_layers all
  false - Qwen4-35B-A3B's and Qwen3.8-Flash-Next's), clip.vision.{embedding_length, feed_forward_length, block_count,
  attention.head_count, patch_size, spatial_merge_size (2), attention.layer_norm_epsilon, image_mean, image_std,
  projection_dim}. head_dim = n_embd / n_head, a multiple of 4 (the rotary's quarters).
  the tensors (llama.cpp's names, dims innermost first): v.patch_embd.weight and .weight.1 [patch, patch, 3, n_embd]
  F32 (Conv3d's two temporal slices), v.patch_embd.bias, v.position_embd.weight [n_embd, side^2] F32, each block's
  ln1 / ln2 (weight, bias) F32, attn_qkv [n_embd, 3 n_embd], attn_out [n_embd, n_embd], ffn_up [n_embd, n_ff],
  ffn_down [n_ff, n_embd] BF16 with F32 biases, v.post_ln (the merger's norm), mm.0 [4 n_embd, 4 n_embd] and mm.2
  [4 n_embd, proj_dim] BF16 with F32 biases. any other tensor is refused.
*/
