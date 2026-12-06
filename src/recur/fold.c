/* an adapter's values into the kernels' layouts (osmos/recur/fold.h): read from its file, transposed, gated per pass,
   Gated DeltaNet value heads moved to the GGUF's order */
#include <fcntl.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "osmos/model/qtype.h"
#include "osmos/recur/fold.h"

bool recur_tensor_f32(const Gguf *f, const GgufTensor *t, float *out, char err[OSMOS_ERR])
{
  if (t->type != QTYPE_F32 && t->type != QTYPE_BF16)
    return osmos_fail(err, "%s: F32 or BF16", t->name);
  const int fd = open(f->paths[t->file], O_RDONLY);
  if (fd < 0)
    return osmos_fail(err, "%s: cannot open", f->paths[t->file]);
  const uint64_t n = gguf_values(t);
  void *raw = t->type == QTYPE_F32 ? (void *)out : malloc(t->bytes);
  bool ok = raw && pread(fd, raw, t->bytes, (off_t)t->offset) == (ssize_t)t->bytes;
  close(fd);
  if (ok && t->type == QTYPE_BF16)
    for (uint64_t i = 0; i < n; i++)
    {
      const uint32_t bits = (uint32_t)((const uint16_t *)raw)[i] << 16;
      memcpy(&out[i], &bits, 4);
    }
  if (raw != out)
    free(raw);
  return ok || osmos_fail(err, "%s: its %llu bytes could not be read", t->name, (unsigned long long)t->bytes);
}

uint32_t recur_vhead_tiled(uint32_t v, uint32_t k_heads, uint32_t v_heads)
{
  const uint32_t R = v_heads / k_heads;
  return (v % R) * k_heads + v / R;
}

/* a tensor's values, malloc'd (NULL, why in err) */
static float *values(const RecurAdapter *ad, const GgufTensor *t, char *err)
{
  float *v = malloc(sizeof *v * gguf_values(t));
  if (!v)
    return osmos_fail(err, "recur: out of memory"), NULL;
  if (!recur_tensor_f32(ad->file, t, v, err))
    return free(v), NULL;
  return v;
}

/* [rows][cols] to [cols][rows] */
static float *transposed(const float *m, uint64_t rows, uint64_t cols)
{
  float *t = malloc(sizeof *t * rows * cols);
  if (t)
    for (uint64_t r = 0; r < rows; r++)
      for (uint64_t c = 0; c < cols; c++)
        t[c * rows + r] = m[r * cols + c];
  return t;
}

bool recur_fold_bridge(const RecurAdapter *ad, int bi, RecurBridgeHost *out, char err[OSMOS_ERR])
{
  memset(out, 0, sizeof *out);
  if (bi < 0 || bi >= ad->n_bridges)
    return osmos_fail(err, "recur: no bridge %d", bi);
  const RecurBridge *b = &ad->bridge[bi];
  const uint64_t D = (uint64_t)ad->hc * ad->d;
  float *a = values(ad, b->part[RECUR_A], err), *bb = a ? values(ad, b->part[RECUR_B], err) : NULL;
  bool ok = a && bb && (out->a = transposed(a, b->rank, b->in)) && (out->b = transposed(bb, D, b->rank));
  free(a), free(bb);
  ok = ok && (out->norm1 = values(ad, b->part[RECUR_NORM1], err));
  ok = ok && (!b->part[RECUR_NORM2] || (out->norm2 = values(ad, b->part[RECUR_NORM2], err)));
  for (uint64_t i = 0; ok && b->norm_offset && i < D; i++) /* GroupedOnePlusRMSNorm's (1.0 + weight) */
  {
    out->norm1[i] = 1.0f + out->norm1[i];
    if (out->norm2)
      out->norm2[i] = 1.0f + out->norm2[i];
  }
  ok = ok && (!b->part[RECUR_Q_PROJ] || ((out->q_proj = values(ad, b->part[RECUR_Q_PROJ], err)) &&
                                         (out->k_proj = values(ad, b->part[RECUR_K_PROJ], err))));
  if (!ok)
    return recur_bridge_host_free(out), osmos_fail(err, "recur: bridge %d could not be folded", bi);
  return true;
}

/* tanh rounded once from double: libm's tanhf differs between C libraries in the last bit (the same adapter folded
   on two hosts then gave two engines' bits); double's, rounded to float, is the correctly rounded value but in cases
   far rarer than any gate */
static float recur_fold_tanh(float v) { return (float)tanh((double)v); }

/* base + pass[pi] + rem[ri] over width values (pass and rem [rows][width]), tanh'd when asked */
static float *gate(const RecurAdapter *ad, const GgufTensor *base, const GgufTensor *pass, const GgufTensor *rem,
                   int pi, int ri, uint64_t width, bool th, char *err)
{
  float *g = values(ad, base, err), *p = g ? values(ad, pass, err) : NULL, *r = p ? values(ad, rem, err) : NULL;
  if (r)
    for (uint64_t i = 0; i < width; i++)
    {
      const float v = g[i] + p[(uint64_t)pi * width + i] + r[(uint64_t)ri * width + i];
      g[i] = th ? recur_fold_tanh(v) : v;
    }
  free(p), free(r);
  if (!r)
    return free(g), NULL;
  return g;
}

bool recur_fold_pass(const RecurAdapter *ad, int bi, int T, int pass, RecurPassHost *out, char err[OSMOS_ERR])
{
  memset(out, 0, sizeof *out);
  if (bi < 0 || bi >= ad->n_bridges || T < 2 || T > RECUR_PASSES_MAX || pass < 1 || pass >= T)
    return osmos_fail(err, "recur: bridge %d, pass %d of %d: no such pass", bi, pass, T);
  const RecurBridge *b = &ad->bridge[bi];
  const int pi = recur_slot(ad, pass - 1), ri = recur_slot(ad, T - 1 - pass);
  const uint64_t D = (uint64_t)ad->hc * ad->d, HQ = (uint64_t)ad->hc * ad->query;
  bool ok = (out->g1 = gate(ad, b->part[RECUR_G1], b->part[RECUR_G1_PASS], b->part[RECUR_G1_REM], pi, ri, D,
                            b->tanh_g1, err)) &&
            (out->g2 = gate(ad, b->part[RECUR_G2], b->part[RECUR_G2_PASS], b->part[RECUR_G2_REM], pi, ri, D,
                            b->tanh_g2, err));
  if (ok && b->part[RECUR_Q_PASS])
  {
    float *qp = values(ad, b->part[RECUR_Q_PASS], err), *qr = qp ? values(ad, b->part[RECUR_Q_REM], err) : NULL;
    float *b0 = qr ? values(ad, b->part[RECUR_BIAS0], err) : NULL, *sb = b0 ? values(ad, b->part[RECUR_SLOT_BIAS], err) : NULL;
    out->K = (uint32_t)pass + 1;
    out->q_hor = sb ? malloc(sizeof *out->q_hor * HQ) : NULL;
    out->bias = out->q_hor ? malloc(sizeof *out->bias * out->K * ad->hc) : NULL;
    ok = out->bias != NULL;
    for (uint64_t i = 0; ok && i < HQ; i++)
      out->q_hor[i] = qp[(uint64_t)pi * HQ + i] + qr[(uint64_t)ri * HQ + i];
    for (uint32_t j = 0; ok && j < out->K; j++)
      for (uint32_t c = 0; c < ad->hc; c++)
        out->bias[j * ad->hc + c] = j ? sb[(uint64_t)recur_slot(ad, (int)j - 1) * ad->hc + c] : b0[c];
    free(qp), free(qr), free(b0), free(sb);
  }
  if (!ok)
    return recur_pass_host_free(out), osmos_fail(err, "recur: bridge %d pass %d could not be folded", bi, pass);
  return true;
}

/* the GGUF row (or input column) of the checkpoint's index i of a Gated DeltaNet site; i itself where not a value head */
static uint32_t tiled_index(const Q4xGeometry *g, RecurQ4xSite s, uint32_t i)
{
  const uint32_t KH = (uint32_t)g->ssm_groups, VH = (uint32_t)g->ssm_v_heads, VD = (uint32_t)(g->ssm_inner / VH);
  const uint32_t KD = (uint32_t)(g->ssm_groups * g->ssm_state);
  if (KH == 0 || VH % KH)
    return i;
  switch (s)
  {
  case RECUR_LIN_QKV:
    return i < 2 * KD ? i : 2 * KD + recur_vhead_tiled((i - 2 * KD) / VD, KH, VH) * VD + (i - 2 * KD) % VD;
  case RECUR_LIN_Z:
  case RECUR_LIN_OUT: return recur_vhead_tiled(i / VD, KH, VH) * VD + i % VD;
  case RECUR_LIN_A:
  case RECUR_LIN_B: return recur_vhead_tiled(i, KH, VH);
  default: return i;
  }
}

bool recur_fold_lora(const RecurAdapter *ad, int li, const Q4xGeometry *g, int T, int pass, RecurLoraHost *out,
                     bool *zero, char err[OSMOS_ERR])
{
  memset(out, 0, sizeof *out);
  *zero = false;
  if (li < 0 || li >= ad->n_lora)
    return osmos_fail(err, "recur: no LoRA %d", li);
  const RecurLora *l = &ad->lora[li];
  if (l->core ? T < 2 || T > RECUR_PASSES_MAX || pass < 1 || pass >= T : pass != 0)
    return osmos_fail(err, "recur: LoRA %d (%s, layer %d): pass %d of %d", li, recur_q4x_site_name(l->site), l->layer,
                      pass, T);
  const uint32_t R = l->rank;
  float *A = values(ad, l->a, err), *B = A ? values(ad, l->b, err) : NULL, *gp = NULL, *gr = NULL;
  bool ok = B != NULL;
  if (ok && l->core)
    ok = (gp = values(ad, l->pass_gate, err)) && (gr = values(ad, l->rem_gate, err));
  float gate[RECUR_RANK_MAX];
  const int pi = l->core ? recur_slot(ad, pass - 1) : 0, ri = l->core ? recur_slot(ad, T - 1 - pass) : 0;
  for (uint32_t r = 0; ok && r < R; r++)
    gate[r] = l->core ? 1.0f + gp[(uint64_t)pi * R + r] + gr[(uint64_t)ri * R + r] : 1.0f;
  bool all_zero = true;
  for (uint64_t i = 0; ok && i < (uint64_t)l->out * R; i++)
    all_zero = all_zero && B[i] == 0.0f;
  if (ok && !all_zero)
  {
    out->a = malloc(sizeof *out->a * l->in * R), out->b = malloc(sizeof *out->b * l->out * R);
    ok = out->a && out->b;
    const bool rows = l->site != RECUR_LIN_OUT; /* out_proj moves its inputs; the others their outputs */
    for (uint32_t i = 0; ok && i < l->in; i++)
      for (uint32_t r = 0; r < R; r++)
        out->a[(uint64_t)(rows ? i : tiled_index(g, l->site, i)) * R + r] = A[(uint64_t)r * l->in + i];
    for (uint32_t o = 0; ok && o < l->out; o++)
      for (uint32_t r = 0; r < R; r++)
        out->b[(uint64_t)r * l->out + (rows ? tiled_index(g, l->site, o) : o)] = B[(uint64_t)o * R + r] * gate[r];
    out->in = l->in, out->out = l->out, out->rank = R, out->scale = l->scale;
  }
  free(A), free(B), free(gp), free(gr);
  *zero = ok && all_zero;
  if (!ok)
    return recur_lora_host_free(out), osmos_fail(err, "recur: LoRA %d could not be folded", li);
  return true;
}

void recur_bridge_host_free(RecurBridgeHost *h)
{
  free(h->norm1), free(h->norm2), free(h->a), free(h->b), free(h->q_proj), free(h->k_proj);
  memset(h, 0, sizeof *h);
}

void recur_pass_host_free(RecurPassHost *p)
{
  free(p->g1), free(p->g2), free(p->q_hor), free(p->bias);
  memset(p, 0, sizeof *p);
}

void recur_lora_host_free(RecurLoraHost *l)
{
  free(l->a), free(l->b);
  memset(l, 0, sizeof *l);
}
