/* Ink2Forward's and Ink2Seq's insides (osmos/ink2/forward.h) */
#pragma once
#include <stdbool.h>
#include <stdint.h>

#include "osmos/dflash/dflash_core.h"
#include "osmos/gpu/attn_core.h"
#include "osmos/gpu/bufs.h"
#include "osmos/gpu/calib_tap.h"
#include "osmos/gpu/mat_dispatch.h"
#include "osmos/gpu/mm.h"
#include "osmos/gpu/overflow.h"
#include "osmos/gpu/step_common.h"
#include "osmos/gpu/upload.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/ink2/forward.h"
#include "osmos/ink2/mtp.h"
#include "osmos/mem/experts.h"
#include "osmos/mem/host_slots.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/mem/kv_pool_hip.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/mem/membrane.h"
#include "osmos/mem/moe_stage.h"
#include "osmos/model/moe_route.h"
#include "osmos/run/adapter_gpu.h"

/* a conv tail's rows past its 2 keep: a step of at most these appended in place (a decode's, a drafted round's); a
   larger step's inputs read from the step's buffer, the tail keeping their last keep rows (ink2_tail_put) */
#define INK2_TAIL_STEP 64u
/* sliding-window per-sequence tail margin past keep (wk): decode/verify/small chunks append in place; runs larger than
   this stage into shared Phase-A2 scratch f->sw_k/f->sw_v, shrinking per-sequence VRAM from ~1.57 GiB to ~243 MiB */
#define INK2_WIN_STEP 512u
#define INK2_BX16 6u /* decode mm_batch f16 slots: 0..1 k/v norms, 2..4 loop ctrl concats, 5 loop ctrl gates */
#define INK2_TYPE_W4A4 0x77346134u /* sentinel type for dense weights repacked in-place to W4H32 */

typedef struct Ink2Dev
{
  float *attn_res_q, *ffn_res_q, *attn_norm, *q_norm, *k_norm, *v_norm, *ffn_norm;
  void *q, *k, *v, *rel, *out, *gate, *sink, *router, *k_conv_proj, *v_conv_proj;
  float *q_clip, *rel_clip, *rel_proj, *router_bias;
  float *k_conv, *v_conv, *out_conv, *ffn_out_conv;
  float *scale[3]; /* host: each expert's gate, up, down scale (freed after upload on whole builds) */
  void *ctrl_down[INK2_CTRLS], *ctrl_gain[INK2_CTRLS], *ctrl_forget[INK2_CTRLS];
  float *msg_q;
} Ink2Dev;

typedef struct Ink2Tail
{
  void *d;
  uint32_t row, esize;
  uint32_t keep, cap, held;
} Ink2Tail;

typedef struct Ink2MtpDev
{
  void *wq[INK2_MTP_MAX_LAYERS], *wk[INK2_MTP_MAX_LAYERS], *wv[INK2_MTP_MAX_LAYERS], *wkc[INK2_MTP_MAX_LAYERS],
      *wvc[INK2_MTP_MAX_LAYERS], *wo[INK2_MTP_MAX_LAYERS], *wgate[INK2_MTP_MAX_LAYERS], *wup[INK2_MTP_MAX_LAYERS],
      *wdown[INK2_MTP_MAX_LAYERS];
  float *in_norm[INK2_MTP_MAX_LAYERS], *post_norm[INK2_MTP_MAX_LAYERS], *dflare[INK2_MTP_MAX_LAYERS],
      *q_norm[INK2_MTP_MAX_LAYERS], *k_norm[INK2_MTP_MAX_LAYERS], *k_norm_ctx[INK2_MTP_MAX_LAYERS];
  float *alpha;
  float *mask, *norm, *m_dflare, *w_sp, *w_hf, *rnn_b, *fold_b;
  void *w1, *fold;
  float *taps; /* persistent across step -> seed */
  /* transient seed & draft buffers: aliased inside Ink2Forward.scratch (100% disjoint from ink2_step) */
  float *mix, *kctx, *vctx, *x, *res, *nrm, *q, *kb, *vb, *att, *ob, *g, *u, *hf, *inv, *vec, *p, *state, *latent,
      *corr, *base, *lg, *scr, *f_rnn;
  void *x16;
  /* coherent mapped control/output buffers (host pointers in GpuBufs; device views via hipHostGetDevicePointer) */
  int32_t *pos, *prev, *ids, *overflow;
  float *probs;
  int32_t *pin_pos, *pin_y, *pin_ids, *pin_overflow;
  float *pin_probs;
  void *ev;
  OverflowFlag ovf;
  AttnCore *attn[INK2_MTP_MAX_LAYERS];
} Ink2MtpDev;

enum
{
  INK2_CONV_K,
  INK2_CONV_V,
  INK2_CONV_OUT,
  INK2_CONV_FFN,
  INK2_CONVS
};

struct Ink2Seq
{
  Ink2Forward *f;
  int32_t pos;
  uint32_t reach, prompt_end;
  bool failed;
  void *conv_slab, *win_slab;
  uint64_t conv_slab_bytes, win_slab_bytes;
  Ink2Tail conv[INK2_MAX_LAYERS][INK2_CONVS];
  Ink2Tail kw[INK2_MAX_LAYERS], vw[INK2_MAX_LAYERS];
  KvSeqPages kv;
  uint16_t *mk[INK2_MTP_MAX_LAYERS], *mv[INK2_MTP_MAX_LAYERS];
  uint32_t mrows[INK2_MTP_MAX_LAYERS];
  float *mlast;
  bool mlast_ok;
  int32_t mfrom, mend, tap_pos0;
  uint32_t tap_row0, tap_n;
  uint64_t tap_step;
  float *dk[Q4X_DFLASH_MAX_LAYERS], *dv[Q4X_DFLASH_MAX_LAYERS];
  DfCursor df;
};

#define INK2_PF_N 9

struct Ink2Forward
{
  OsmosLedger *ledger;
  struct
  {
    bool on;
    double total[2][INK2_PF_N], step[INK2_PF_N], at;
    uint64_t tokens[2], steps[2];
  } pf;
  GpuBufs bufs;
  void **dense_dev; /* raw dense matrices uploaded via gpu_upload_table (+ Q5_K repack) */
  uint64_t dense_bytes;
  OsmosDenseQuant dq_mode;
  const OsmosCalib *dq_calib;
  bool has_calib;
  uint64_t calib_hash;
  uint32_t *dq_m;
  GpuDqStats dq_stats;
  uint64_t identity;
  uint64_t steps;
  uint64_t passes;
  const Ink2Weights *w;
  const Ink2Mtp *mtp;
  const Q4xDflash *df;
  void **df_dev;
  DfBuf df_buf;
  uint64_t df_scratch_end;
  float *df_taps;
  int32_t *df_overflow, *df_pin_overflow;
  OverflowFlag df_ovf;
  DfOvfTracker df_ovf_tr;
  uint64_t df_gen_next;
  uint32_t df_ring;
  bool df_all_mm;
  ink2_tap_fn tap;
  void *tap_arg;
  /* loop persistent + aliased buffers */
  float *pre_h, *bank, *bank_out, *msg, *ctl, *ccat, *cgate, *cgain, *cforget;
  void *bx16;
  uint64_t bx16_off[INK2_BX16];
  float *cgate3, *cgain3, *cforget3;
  uint32_t maxbank;
  bool ctrl_down_all_mm;
  Ink2MtpDev md;
  KvPool *kv_pool;
  void *k_pool[INK2_MAX_LAYERS], *v_pool[INK2_MAX_LAYERS];
  uint16_t *mk_pool[INK2_MTP_MAX_LAYERS], *mv_pool[INK2_MTP_MAX_LAYERS];
  uint64_t kv_bytes;
  bool kv_full;
  uint32_t max_ctx, max_tokens, maxb, vocab, win_step;
  Ink2Dev L[INK2_MAX_LAYERS];
  void *embed, *output;
  float *embed_norm, *out_res_q, *out_norm;
  uint64_t pinned_bytes, fixed_bytes;
  uint64_t *picks;
  bool v8, bf16_mm, router16, whole, no_int8, reading, int4, int4_dense, w4a4_experts;
  bool q8_ok[INK2_MAX_LAYERS], q8_any, step_q8;
  uint8_t *w4_m;         /* [w->model->n_tensors]: 1 if dense_dev[i] is repacked in-place to W4H32 */
  W4a4Experts w4_ex;     /* resident GPU W4H32 slabs for routed experts when w4a4_experts is true */
  uint8_t *w4_x_q;       /* persistent dense W4A4 activation nibbles */
  float *w4_x_sx;        /* persistent dense W4A4 activation scales */
  /* Phase B scratch pointers for W4A4 routed experts (carved from f->scratch) */
  float *w4_eu;
  uint8_t *w4_q;
  float *w4_sx;
  int32_t *w4_gidx, *w4_sidx, *w4_cnt, *w4_xrow;
  const void **w4_wptr;
  /* whole-build persistent GPU expert metadata */
  const void **exp_tab;
  float *scale_tab;
  uint32_t *picks_d;
  uint64_t *picks_all;
  /* whole-build per-step MoE tables (inside Phase B scratch) */
  const void **t_ptr;
  int32_t *t_cnt, *t_gidx, *t_hidx, *t_where, *t_off;
  uint32_t *t_xg, *t_yg, *t_xd, *t_yd;
  float *t_sg, *t_su, *t_a;
  int32_t *q_gidx, *q_sidx, *q_cnt, *q_xrow;
  float *q_xd, *q_hd;
  const void **q_wptr;
  int8_t *q_x, *q_h;
  uint32_t t_entries;
  /* experts membrane */
  int *fds;
  HostSlots *slots, *stream;
  Membrane *mem;
  /* phase-aliased scratch arena */
  void *scratch;
  uint64_t scratch_bytes;
  /* sliding-window large-run staging & compaction buffer (Phase A2 scratch) */
  uint16_t *sw_k, *sw_v;
  uint32_t sw_rows;
  void *sw_stage;
  uint64_t sw_stage_bytes;
  void *fa_sc;
  uint64_t fa_bytes;
  /* step buffers (persistent + scratch-aliased pointers) */
  int32_t *ids_d, *pin_tok;
  float *h, *blocks, *a3, *xn, *kn, *vn, *q, *k, *v, *rel, *gate, *sink, *att, *dyn, *o, *r, *moe, *logit, *tmp,
      *res_sc, *eg, *eu, *ed, *head, *logits;
  int32_t *pick, *hpick, *gid, *gpick, *hgpick;
  float *gw;
  const float *m_a;
  const int32_t *m_row;
  void *x16, *xe16;
  OverflowFlag ovf;
  int32_t *overflow, *pin_overflow;
  uint32_t head_rows;
  AttnCore *attn[2];
  /* streamed-only MoE host/pinned/device staging (NULL when f->whole) */
  uint32_t *m_at, *m_by, *m_run;
  int32_t *m_gidx, *m_hidx;
  MoeEntry *m_ent;
  const void *(*m_ex)[POOL_PARTS];
  bool *m_cold;
  uint8_t *m_host, *m_build;
  void *m_dev;
  void *amax;
  int32_t *slot;
  uint32_t logit_rows, n_slots, n, x16_rows;
  void *st;
  void *wait_ev;
  bool st_busy; /* true while async work on f->st (e.g., conv_slab memset or DFlash2 seed) may be in flight */
  OsmosAdapterGpu ad;
};

enum
{
  PF_IN,
  PF_ATTN,
  PF_FULL,
  PF_MID,
  PF_MOE,
  PF_WAIT,
  PF_ROUTE,
  PF_XK,
  PF_HEAD,
  PF_N
};
_Static_assert(PF_N == INK2_PF_N, "the profile's sections: Ink2Forward's pf");

static inline uint64_t ink2_table_entries(uint64_t P, uint64_t E) { return P + E; }
static inline uint64_t ink2_table_slots(uint64_t P, uint64_t E) { return P + E * (MM_TILE - 1); }
static inline uint64_t ink2_table_bytes(uint64_t P, uint64_t E)
{
  return ink2_table_entries(P, E) * (3 * sizeof(void *) + 5 * 4) + ink2_table_slots(P, E) * 2 * 4 + P * 4 * 4 +
         16 * MOE_STAGE_ALIGN;
}

/* hip_ink2_make.c */
double ink2_pf_now(void);
void ink2_pf(Ink2Forward *f, int b);

#define INK2_SPIN_TOKENS 64u /* max tokens per step for busy-spin stream wait (else sleep-backoff) */

/* hip_ink2_bufs.c */
bool ink2_dalloc(Ink2Forward *f, void **p, uint64_t bytes);
bool ink2_room_left_past(Ink2Forward *f, uint64_t more, const char *after, char *err);
bool ink2_room_left(Ink2Forward *f, const char *after, char *err);
bool ink2_buffers(Ink2Forward *f, char *err);
bool ink2_kv_pool_make(Ink2Forward *f, uint32_t kv_tokens, char *err);
bool ink2_stream_bufs_make(Ink2Forward *f, char *err);
uint64_t ink2_mtp_attn_scratch_one(const Ink2Forward *f, uint32_t B);
uint64_t ink2_mtp_scratch_bytes(const Ink2Forward *f);
void ink2_mtp_bind_scratch(Ink2Forward *f);

/* hip_ink2_resident.c */
bool ink2_up_host(Ink2Forward *f, const float *v, uint64_t n, float **out);
bool ink2_up_f32_of(Ink2Forward *f, const Gguf *g, const GgufTensor *t, float **out);
bool ink2_up_raw_of(Ink2Forward *f, const Gguf *g, const GgufTensor *t, bool allow_repack, void **out);
bool ink2_upload(Ink2Forward *f, char *err);
bool ink2_experts(Ink2Forward *f, uint64_t room, uint64_t budget, const uint64_t *picks, char *err);
bool ink2_whole_tables(Ink2Forward *f, char *err);

/* hip_ink2_mat.c */
bool ink2_repacks_q5k(const GgufTensor *t);
bool ink2_is_w4(const Ink2Forward *f, const GgufTensor *t);
uint32_t ink2_dq_type(const Ink2Forward *f, const GgufTensor *t);
uint32_t ink2_type(const GgufTensor *t);
uint32_t ink2_mat_type(const Ink2Forward *f, const GgufTensor *t);
bool ink2_mm_takes(const Ink2Forward *f, uint32_t type, uint32_t rows, uint32_t cols);
bool ink2_mv(const GgufTensor *t, const void *w, const float *x, uint32_t n, float *y, void *st);
bool ink2_mat(Ink2Forward *f, const GgufTensor *t, const void *w, const float *x, uint32_t n, float *y);
bool ink2_mat2(Ink2Forward *f, const GgufTensor *t0, const void *w0, float *y0, const GgufTensor *t1, const void *w1,
               float *y1, const float *x, uint32_t n, bool ready);
bool ink2_rms_for(Ink2Forward *f, const GgufTensor *t, const float *x, const float *w, uint32_t n, float *y,
                  bool *ready);

/* hip_ink2_seq.c / hip_ink2_state.c */
uint32_t ink2_conv_need(const Ink2Forward *f);
uint32_t ink2_win_need(const Ink2Forward *f, int32_t pos);
void *ink2_tail_row(const Ink2Tail *t, uint32_t r);
bool ink2_tail_room(Ink2Tail *t, uint32_t n, void *stage, uint64_t stage_bytes, void *st);
const void *ink2_tail_last(const Ink2Tail *t, uint32_t k);
void *ink2_tail_claim(Ink2Tail *t, uint32_t n);
bool ink2_tail_put(Ink2Tail *t, const float *x, uint32_t n, void *st);
void ink2_seq_settle(Ink2Seq *s, int32_t pos);
uint64_t ink2_compute_identity(const Ink2Forward *f);

/* hip_ink2_ctrl.c / hip_ink2_moe.c / hip_ink2_layer.c */
bool ink2_conv_put(Ink2Tail *t, const float *x, uint32_t n, uint32_t ch, uint32_t taps, const float *w, float res,
                   float scale, const float *add, float *y, void *st);
bool ink2_proj_can_batch(const Ink2Forward *f, const Ink2Layer *L, uint32_t n);
bool ink2_proj_batch(Ink2Forward *f, const Ink2Layer *L, const Ink2Dev *d, bool full, bool apart, const float *aq,
                     const float *ak, const float *av, const float *q_norm, const float *k_norm, const float *v_norm,
                     uint32_t n, float *dyn_k, float *dyn_v, const void *ctrls, bool *sink_done, bool *ok);
bool ink2_control(Ink2Forward *f, const Ink2Layer *L, const Ink2Dev *d, int c, const float *x, const float *m,
                  uint32_t n, float *out);
bool ink2_controls3(Ink2Forward *f, const Ink2Layer *L, const Ink2Dev *d, const float *const *x, const float *m,
                    uint32_t n, float *out, bool *ok);
bool ink2_moe(Ink2Forward *f, int l, int next_l, uint32_t n, char *err);
bool ink2_run_layer(Ink2Forward *f, Ink2Seq *const *seqs, const uint32_t *lens, const uint32_t *at, uint32_t runs,
                    uint32_t n, int step, int l, int next_l, int slot, bool looped, uint32_t *nb, uint32_t nbank,
                    float res_scale, float conv_res, float conv_scale, float dyn_scale, char *err);

/* hip_ink2_draft_make.c / hip_ink2_draft.c */
uint32_t ink2_mtp_ring_rows(const Ink2Forward *f, int l);
AttnCoreDesc ink2_mtp_desc(const Ink2Forward *f, int l, uint32_t B);
bool ink2_mtp_up(Ink2Forward *f, char *err);
bool ink2_mtp_seq_make(Ink2Seq *s);
void ink2_mtp_seq_free(Ink2Seq *s);
bool ink2_mtp_tap(Ink2Forward *f, int slot, const float *x, uint32_t n);

/* hip_ink2_dflash.c */
bool ink2_df_make(Ink2Forward *f, char *err);
void ink2_df_free(Ink2Forward *f);
bool ink2_df_tap(Ink2Forward *f, int slot, const float *x, uint32_t n);
bool ink2_df_seq_make(Ink2Seq *s);
void ink2_df_seq_free(Ink2Seq *s);
bool ink2_df_seed_all(Ink2Forward *f, Ink2Seq *const *s, const int32_t *from, const int32_t *to, uint32_t lanes,
                      char err[OSMOS_ERR]);
bool ink2_df_draft_all(Ink2Forward *f, Ink2Seq *const *s, const int32_t *y, uint32_t lanes, uint32_t max,
                       float conf_min, float cum_min, int32_t *drafts, float *conf, uint32_t stride, int *counts,
                       char err[OSMOS_ERR]);
