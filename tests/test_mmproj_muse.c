/* Muse-Glimmer-1.5 mmproj parser + host preprocessing tests (osmos/vision/mmproj.h, osmos/vision/muse.h) */
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "gguf_writer.h"
#include "osmos/model/qtype.h"
#include "osmos/vision/mmproj.h"
#include "osmos/vision/muse.h"

enum
{
  E = 64,
  FF = 128,
  MM_MID = 64,
  HEADS = 4,
  LAYERS = 2,
  PATCH = 4,
  SIDE = 4,
  PROJ = 64
};

static void kv_key(Buf *w, const char *k, uint32_t type) { str(w, k), u32(w, type); }
static void kv_str(Buf *w, const char *k, const char *v) { kv_key(w, k, GGUF_STRING), str(w, v); }
static void kv_u32(Buf *w, const char *k, uint32_t v) { kv_key(w, k, GGUF_UINT32), u32(w, v); }
static void kv_f32(Buf *w, const char *k, float v) { kv_key(w, k, GGUF_FLOAT32), put(w, &v, 4); }
static void kv_bool(Buf *w, const char *k, uint8_t v) { kv_key(w, k, GGUF_BOOL), put(w, &v, 1); }
static void kv_f32s(Buf *w, const char *k, const float *v, uint64_t n)
{
  kv_key(w, k, GGUF_ARRAY), u32(w, GGUF_FLOAT32), u64(w, n), put(w, v, n * 4);
}

static Spec qspec(const char *name, uint32_t type, uint32_t nd, uint64_t d0, uint64_t d1, uint64_t d2, uint64_t d3)
{
  Spec s = {strdup(name), type, nd, {d0, d1, d2, d3}, 0};
  uint64_t n = 1;
  for (uint32_t i = 0; i < nd; i++)
    n *= s.dims[i];
  s.bytes = gguf_bytes(type, n);
  assert(s.bytes > 0);
  return s;
}

typedef struct MuseVariant
{
  const char *projector, *drop, *extra, *bad_type;
  uint32_t pos_rows, mm1_rows;
  int gelu_mode; /* 0 = true, 1 = omitted (llama.cpp Q8_0 mmproj), -1 = false (refused) */
} MuseVariant;

static const char *write_muse_mmproj(const MuseVariant *v)
{
  Buf kv = {0};
  const float mean[3] = {0.5f, 0.5f, 0.5f};
  kv_str(&kv, "general.architecture", "clip");
  kv_bool(&kv, "clip.has_vision_encoder", 1);
  kv_str(&kv, "clip.vision.projector_type", v->projector);
  if (v->gelu_mode != 1)
    kv_bool(&kv, "clip.use_gelu", v->gelu_mode == 0 ? 1 : 0);
  kv_u32(&kv, "clip.vision.embedding_length", E);
  kv_u32(&kv, "clip.vision.feed_forward_length", FF);
  kv_u32(&kv, "clip.vision.block_count", LAYERS);
  kv_u32(&kv, "clip.vision.attention.head_count", HEADS);
  kv_u32(&kv, "clip.vision.patch_size", PATCH);
  kv_u32(&kv, "clip.vision.spatial_merge_size", 2);
  kv_u32(&kv, "clip.vision.image_size", 64);
  kv_u32(&kv, "clip.vision.projection_dim", PROJ);
  kv_f32(&kv, "clip.vision.attention.layer_norm_epsilon", 1e-5f);
  kv_f32s(&kv, "clip.vision.image_mean", mean, 3);
  kv_f32s(&kv, "clip.vision.image_std", mean, 3);

  Spec t[96];
  int n = 0;
  t[n++] = qspec("v.patch_embd.weight", QTYPE_F32, 4, PATCH, PATCH, 3, E);
  t[n++] = qspec("v.patch_embd.weight.1", QTYPE_F32, 4, PATCH, PATCH, 3, E);
  t[n++] = qspec("v.position_embd.weight", QTYPE_F32, 2, E, v->pos_rows, 0, 0);
  t[n++] = qspec("v.pre_ln.weight", QTYPE_F32, 1, E, 0, 0, 0);
  t[n++] = qspec("v.pre_ln.bias", QTYPE_F32, 1, E, 0, 0, 0);
  for (int l = 0; l < LAYERS; l++)
  {
    char b[64];
#define T(part, type, nd, a, c)                                                        \
  snprintf(b, sizeof b, "v.blk.%d.%s", l, part);                                       \
  t[n++] = qspec(b, strcmp(b, v->bad_type ? v->bad_type : "") ? type : QTYPE_F16, nd, a, c, 0, 0);
    T("ln1.weight", QTYPE_F32, 1, E, 0) T("ln1.bias", QTYPE_F32, 1, E, 0)
    T("attn_q.weight", QTYPE_Q4_1, 2, E, E) T("attn_q.bias", QTYPE_F32, 1, E, 0)
    T("attn_k.weight", QTYPE_Q4_1, 2, E, E) T("attn_k.bias", QTYPE_F32, 1, E, 0)
    T("attn_v.weight", QTYPE_Q8_0, 2, E, E) T("attn_v.bias", QTYPE_F32, 1, E, 0)
    T("attn_out.weight", QTYPE_Q4_1, 2, E, E) T("attn_out.bias", QTYPE_F32, 1, E, 0)
    T("ln2.weight", QTYPE_F32, 1, E, 0) T("ln2.bias", QTYPE_F32, 1, E, 0)
    T("ffn_up.weight", QTYPE_Q4_1, 2, E, FF) T("ffn_up.bias", QTYPE_F32, 1, FF, 0)
    T("ffn_down.weight", QTYPE_Q8_0, 2, FF, E) T("ffn_down.bias", QTYPE_F32, 1, E, 0)
#undef T
  }
  t[n++] = qspec("v.post_ln.weight", QTYPE_F32, 1, E, 0, 0, 0);
  t[n++] = qspec("v.post_ln.bias", QTYPE_F32, 1, E, 0, 0, 0);
  t[n++] = qspec("mm.0.weight", QTYPE_BF16, 2, 4 * E, MM_MID, 0, 0);
  t[n++] = qspec("mm.1.weight", QTYPE_BF16, 2, MM_MID, v->mm1_rows, 0, 0);
  t[n++] = qspec("mm.2.weight", QTYPE_BF16, 2, MM_MID, PROJ, 0, 0);
  if (v->extra)
    t[n++] = qspec(v->extra, QTYPE_F32, 1, E, 0, 0, 0);

  int m = 0;
  for (int i = 0; i < n; i++)
    if (!v->drop || strcmp(t[i].name, v->drop))
      t[m++] = t[i];
    else
      free((char *)t[i].name);

  Buf file = model(t, m, 32, 0, 0, &kv, v->gelu_mode == 1 ? 14 : 15);
  const char *path = write_file("muse_mmproj.gguf", &file);
  for (int i = 0; i < m; i++)
    free((char *)t[i].name);
  free(kv.b), free(file.b);
  return path;
}

static void refused(MuseVariant v, const char *want, const char *what)
{
  char err[OSMOS_ERR] = "";
  Mmproj *m = mmproj_create(write_muse_mmproj(&v), err);
  if (m || !strstr(err, want))
    printf("  %s: %s (wanted \"%s\")\n", what, m ? "taken" : err, want), assert(0);
}

static void test_host_helpers(void)
{
  char err[OSMOS_ERR] = "";
  uint32_t h = 0, w = 0;
  /* muse_resize: exact multiple kept, 4-candidate AR-minimizing grid, extreme AR clamped, small image >= factor */
  assert(muse_resize(448, 672, 28, 1024ull * 28 * 28, &h, &w, err));
  assert(h == 448 && w == 672);
  assert(muse_resize(2000, 1000, 28, 1024ull * 28 * 28, &h, &w, err));
  assert(h % 28 == 0 && w % 28 == 0 && (uint64_t)h * w <= 1024ull * 28 * 28 && h > w);
  /* 2400x1600 @ 4096 tokens: 2400/28=85.71, 1600/28=57.14 -> ceil(85.71)=86, floor(57.14)=57? 86*57=4902 > 4096 ->
     rescaled to sqrt(4096/1.5)=52.26 x 78.38 -> best AR candidate (52, 78) = 4056 tokens (exact 3:2 AR!) */
  assert(muse_resize(1600, 2400, 28, 4096ull * 28 * 28, &h, &w, err));
  assert(h == 52 * 28 && w == 78 * 28 && (uint64_t)(h / 28) * (w / 28) == 4056);
  /* extreme thin banner 10000x20: must stay under max_pixels and >= factor */
  assert(muse_resize(20, 10000, 28, 4096ull * 28 * 28, &h, &w, err));
  assert(h >= 28 && w >= 28 && h % 28 == 0 && w % 28 == 0 && (uint64_t)h * w <= 4096ull * 28 * 28);
  assert(muse_resize(10, 10, 28, 1024ull * 28 * 28, &h, &w, err));
  assert(h == 28 && w == 28);
  assert(!muse_resize(0, 100, 28, 1024ull * 28 * 28, &h, &w, err));
  assert(!muse_resize(100, 100, 28, 100, &h, &w, err));

  /* muse_sp_perm: non-multiple of win (gh=36, gw=50, win=32 -> 4 windows: 1024, 576, 128, 72) */
  const uint32_t gh = 36, gw = 50, n = gh * gw;
  int32_t *sp = malloc(n * 4), *inv = malloc(n * 4), *rw = malloc(n * 4), *rh = malloc(n * 4);
  int32_t *wlo = malloc(n * 4), *whi = malloc(n * 4);
  assert(sp && inv && rw && rh && wlo && whi);
  muse_sp_perm(gh, gw, 32, sp, inv, rw, rh, wlo, whi);
  for (uint32_t i = 0; i < n; i++)
  {
    assert(sp[i] >= 0 && (uint32_t)sp[i] < n);
    assert(inv[sp[i]] == (int32_t)i);
    assert(sp[inv[i]] == (int32_t)i);
    assert(rw[i] == (sp[i] % (int32_t)gw) + 1);
    assert(rh[i] == (sp[i] / (int32_t)gw) + 1);
    assert(wlo[i] <= (int32_t)i && (int32_t)i < whi[i] && whi[i] <= (int32_t)n);
    if (i > 0)
      assert(wlo[i] >= wlo[i - 1] && whi[i] >= whi[i - 1]);
  }
  assert(wlo[0] == 0 && whi[0] == 1024);
  assert(wlo[1024] == 1024 && whi[1024] == 1600);
  assert(wlo[1600] == 1600 && whi[1600] == 1728);
  assert(wlo[1728] == 1728 && whi[1728] == 1800);
  free(sp), free(inv), free(rw), free(rh), free(wlo), free(whi);

  /* muse_pos_taps: exact identity when gh == gw == side == 4, and align_corners=false when gh=2, gw=4, side=4 */
  int32_t sp4[16], idx[64];
  float wt[64];
  muse_sp_perm(4, 4, 4, sp4, NULL, NULL, NULL, NULL, NULL);
  muse_pos_taps(4, 4, 4, sp4, idx, wt);
  for (uint32_t i = 0; i < 16; i++)
  {
    assert(idx[4 * i] == (int32_t)i && fabsf(wt[4 * i] - 1.0f) < 1e-6f);
    assert(fabsf(wt[4 * i + 1]) < 1e-6f && fabsf(wt[4 * i + 2]) < 1e-6f && fabsf(wt[4 * i + 3]) < 1e-6f);
  }
  int32_t sp24[8];
  muse_sp_perm(2, 4, 4, sp24, NULL, NULL, NULL, NULL, NULL);
  muse_pos_taps(2, 4, 4, sp24, idx, wt);
  /* row 0 of 2 mapping into side=4: src = (0+0.5)*4/2 - 0.5 = 0.5 -> taps (0, 1) with weights (0.5, 0.5) */
  assert(idx[0] == 0 && idx[2] == 4 && fabsf(wt[0] - 0.5f) < 1e-6f && fabsf(wt[2] - 0.5f) < 1e-6f);
  /* row 1 of 2 mapping into side=4: src = (1+0.5)*4/2 - 0.5 = 2.5 -> taps (2, 3) with weights (0.5, 0.5) */
  assert(idx[4 * 4] == 8 && idx[4 * 4 + 2] == 12 && fabsf(wt[4 * 4] - 0.5f) < 1e-6f &&
         fabsf(wt[4 * 4 + 2] - 0.5f) < 1e-6f);

  /* muse_patches: CHW normalization + sp_perm order on a 4x8 image with patch=2, win=2 */
  uint8_t rgb[4 * 8 * 3];
  for (size_t i = 0; i < sizeof rgb; i++)
    rgb[i] = (uint8_t)(i & 255u);
  VisionImage im = {8, 4, rgb};
  int32_t sp_im[8];
  muse_sp_perm(2, 4, 2, sp_im, NULL, NULL, NULL, NULL, NULL);
  /* window 0: (0,0)=0, (0,1)=1, (1,0)=4, (1,1)=5; window 1: (0,2)=2, (0,3)=3, (1,2)=6, (1,3)=7 */
  assert(sp_im[2] == 4 && sp_im[4] == 2);
  float px[8 * 12];
  const float mean[3] = {0.5f, 0.5f, 0.5f}, std[3] = {0.5f, 0.5f, 0.5f};
  assert(muse_patches(&im, 2, sp_im, mean, std, px, err));
  /* check token t=2 -> orig=4 -> gy=1, gx=0 -> pixel (py=2, px=0), channel 0..2 */
  const uint8_t *p0 = rgb + (2 * 8 + 0) * 3;
  for (int c = 0; c < 3; c++)
  {
    const float want = ((float)p0[c] - 127.5f) / 127.5f;
    assert(fabsf(px[2 * 12 + c * 4 + 0] - want) < 1e-6f);
  }
}

int main(void)
{
  printf("[test_mmproj_muse] start\n");
  assert(mkdtemp(dir));
  const MuseVariant good = {MMPROJ_MUSE, NULL, NULL, NULL, SIDE * SIDE, MM_MID, 0};
  char err[OSMOS_ERR] = "";
  Mmproj *m = mmproj_create(write_muse_mmproj(&good), err);
  if (!m)
    printf("  good muse mmproj failed: %s\n", err), assert(0);
  assert(m->s.kind == MMPROJ_KIND_MUSE && m->s.n_embd == E && m->s.n_ff == FF && m->s.n_head == HEADS);
  assert(m->s.head_dim == E / HEADS && m->s.n_layer == LAYERS && m->s.patch == PATCH && m->s.merge == 2);
  assert(m->s.pos_side == SIDE && m->s.mm_mid == MM_MID && m->s.proj_dim == PROJ);
  assert(m->patch_w0 && m->patch_w1 && !m->patch_b && m->pos && m->pre_w && m->pre_b);
  assert(m->post_w && m->post_b && m->fc1_w && m->fc1b_w && m->fc2_w);
  assert(m->layer[0].q_w->type == QTYPE_Q4_1 && m->layer[0].v_w->type == QTYPE_Q8_0);
  assert(m->layer[0].down_w->type == QTYPE_Q8_0 && m->fc1_w->type == QTYPE_BF16);
  mmproj_destroy(m);
  printf("  synthetic muse-glimmer-1.5 mmproj: ok\n");

  MuseVariant v = good;
  v.gelu_mode = 1;
  m = mmproj_create(write_muse_mmproj(&v), err);
  if (!m)
    printf("  omitted clip.use_gelu failed: %s\n", err), assert(0);
  mmproj_destroy(m);
  v = good, v.gelu_mode = -1, refused(v, "clip.use_gelu", "explicit false clip.use_gelu");
  v = good, v.drop = "v.pre_ln.bias", refused(v, "v.pre_ln.bias: missing", "missing pre_ln.bias");
  v = good, v.drop = "mm.1.weight", refused(v, "mm.1.weight: missing", "missing mm.1.weight");
  v = good, v.extra = "v.extra.weight", refused(v, "a tensor this projector does not have", "extra tensor");
  v = good, v.bad_type = "v.blk.0.attn_q.weight", refused(v, "a type its reader does not take", "F16 attn_q");
  v = good, v.pos_rows = 15, refused(v, "not a square grid", "non-square pos");
  v = good, v.mm1_rows = MM_MID + 16, refused(v, "mm.1.weight", "mismatched mm.1 dims");
  printf("  refusals: ok\n");

  test_host_helpers();
  printf("  host helpers (resize, sp_perm, pos_taps, patches): ok\n");

  const char *real = "/home/sirg/Models/muse-glimmer-1.5/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf";
  if (access(real, R_OK) == 0)
  {
    Mmproj *rm = mmproj_create(real, err);
    if (!rm)
      printf("  real muse mmproj failed: %s\n", err), assert(0);
    assert(rm->s.kind == MMPROJ_KIND_MUSE && rm->s.n_embd == 1536 && rm->s.n_ff == 8960);
    assert(rm->s.n_head == 16 && rm->s.head_dim == 96 && rm->s.n_layer == 50);
    assert(rm->s.patch == 14 && rm->s.merge == 2 && rm->s.pos_side == 32 && rm->s.mm_mid == 4096);
    assert(rm->s.proj_dim == 6656 && fabsf(rm->s.eps - 1e-5f) < 1e-7f);
    assert(rm->layer[49].q_w->type == QTYPE_Q4_1 && rm->layer[49].v_w->type == QTYPE_Q8_0);
    assert(rm->layer[49].down_w->type == QTYPE_Q8_0 && rm->fc2_w->type == QTYPE_BF16);
    mmproj_destroy(rm);
    printf("  real mmproj-Muse-Glimmer-1.5-30B-INT4.gguf (810 tensors): ok\n");
  }

  char path[512];
  snprintf(path, sizeof path, "%s/muse_mmproj.gguf", dir);
  unlink(path);
  rmdir(dir);
  printf("[test_mmproj_muse] ok\n");
  return 0;
}
