/* an adapter's values into the kernels' layouts (osmos/recur/fold.h): read from its file, transposed, gated per pass,
   Gated DeltaNet value heads moved to the GGUF's order */
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/model/qtype.h"
#include "osmos/model/tensor.h"
#include "osmos/recur/fold.h"

bool recur_tensor_f32(const Gguf *f, const GgufTensor *t, float *out, char err[OSMOS_ERR])
{
  if (t->type != QTYPE_F32 && t->type != QTYPE_BF16)
    return osmos_fail(err, "%s: F32 or BF16", t->name);
  const uint64_t n = gguf_values(t);
  void *raw = t->type == QTYPE_F32 ? (void *)out : malloc(t->bytes);
  const bool ok = raw && tensor_read(f, t, raw);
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
  if (!k_heads || v_heads < k_heads)
    return v;
  const uint32_t R = v_heads / k_heads;
  return (v % R) * k_heads + v / R;
}

/* a tensor's values, malloc'd (NULL, why in err) */
static float *values(const RecurTensor *t, char *err)
{
  if (!t->t || !t->file)
    return osmos_fail(err, "recur: a part missing"), NULL;
  float *v = malloc(sizeof *v * gguf_values(t->t));
  if (!v)
    return osmos_fail(err, "recur: out of memory"), NULL;
  if (!recur_tensor_f32(t->file, t->t, v, err))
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

bool recur_fold_bridge(const RecurSpec *ad, int bi, RecurBridgeHost *out, char err[OSMOS_ERR])
{
  memset(out, 0, sizeof *out);
  if (bi < 0 || bi >= ad->n_bridges)
    return osmos_fail(err, "recur: no bridge %d", bi);
  const RecurBridge *b = &ad->bridge[bi];
  const RecurTensor *part = b->part[0];
  const uint64_t D = (uint64_t)ad->hc * ad->d;
  if (b->kind == RECUR_ENTRY_R5A)
    return osmos_fail(err, "recur: bridge %d: R5-A's entry is uploaded as stored, not folded", bi);
  float *a = values(&part[RECUR_A], err), *bb = a ? values(&part[RECUR_B], err) : NULL;
  bool ok = a && bb && (out->a = transposed(a, b->rank, b->in)) && (out->b = transposed(bb, D, b->rank));
  free(a), free(bb);
  ok = ok && (out->norm1 = values(&part[RECUR_NORM1], err));
  ok = ok && (!part[RECUR_NORM2].t || (out->norm2 = values(&part[RECUR_NORM2], err)));
  for (uint64_t i = 0; ok && b->norm_offset && i < D; i++) /* GroupedOnePlusRMSNorm's (1.0 + weight) */
  {
    out->norm1[i] = 1.0f + out->norm1[i];
    if (out->norm2)
      out->norm2[i] = 1.0f + out->norm2[i];
  }
  ok = ok && (!part[RECUR_Q_PROJ].t || ((out->q_proj = values(&part[RECUR_Q_PROJ], err)) &&
                                        (out->k_proj = values(&part[RECUR_K_PROJ], err))));
  if (!ok)
    return recur_bridge_host_free(out), osmos_fail(err, "recur: bridge %d could not be folded", bi);
  return true;
}

/* tanh rounded once from double: libm's tanhf differs between C libraries in the last bit (the same adapter folded
   on two hosts then gave two engines' bits); double's, rounded to float, is the correctly rounded value but in cases
   far rarer than any gate */
static float recur_fold_tanh(float v) { return (float)tanh((double)v); }

/* base + pass[pi] + rem[ri] over width values (pass and rem [rows][width]), tanh'd when asked */
static float *gate(const RecurTensor *base, const RecurTensor *pass, const RecurTensor *rem, int pi, int ri,
                   uint64_t width, bool th, char *err)
{
  float *g = values(base, err), *p = g ? values(pass, err) : NULL, *r = p ? values(rem, err) : NULL;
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

bool recur_fold_pass(const RecurSpec *ad, int bi, int T, int pass, RecurPassHost *out, char err[OSMOS_ERR])
{
  memset(out, 0, sizeof *out);
  if (bi < 0 || bi >= ad->n_bridges || T < 2 || T > RECUR_PASSES_MAX || pass < 1 || pass >= T)
    return osmos_fail(err, "recur: bridge %d, pass %d of %d: no such pass", bi, pass, T);
  const RecurBridge *b = &ad->bridge[bi];
  const RecurTensor *part = b->part[0];
  if (b->kind == RECUR_ENTRY_R5A)
    return osmos_fail(err, "recur: bridge %d: R5-A's entry has no folded gates", bi);
  const int pi = recur_slot(ad, pass - 1), ri = recur_slot(ad, T - 1 - pass);
  const uint64_t D = (uint64_t)ad->hc * ad->d, HQ = (uint64_t)ad->hc * ad->query;
  bool ok = (out->g1 = gate(&part[RECUR_G1], &part[RECUR_G1_PASS], &part[RECUR_G1_REM], pi, ri, D, b->tanh_g1, err)) &&
            (out->g2 = gate(&part[RECUR_G2], &part[RECUR_G2_PASS], &part[RECUR_G2_REM], pi, ri, D, b->tanh_g2, err));
  if (ok && part[RECUR_Q_PASS].t)
  {
    float *qp = values(&part[RECUR_Q_PASS], err), *qr = qp ? values(&part[RECUR_Q_REM], err) : NULL;
    float *b0 = qr ? values(&part[RECUR_BIAS0], err) : NULL, *sb = b0 ? values(&part[RECUR_SLOT_BIAS], err) : NULL;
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

static uint32_t recur_perm_index(const RecurSite *s, uint32_t i)
{
  if (s->perm == RECUR_PERM_NONE || i < s->perm_at || !s->perm_k || !s->perm_w || s->perm_v % s->perm_k)
    return i;
  const uint32_t j = i - s->perm_at, w = s->perm_w;
  return j / w >= s->perm_v ? i : s->perm_at + recur_vhead_tiled(j / w, s->perm_k, s->perm_v) * w + j % w;
}

static bool fold_lora_range(const RecurSpec *ad, int li, const RecurModel *m, int T, int p0, int p_end, float **a_out,
                            float *b_out[RECUR_PASSES_MAX], uint32_t *in_out, uint32_t *out_dim, uint32_t *rank_out,
                            float *scale_out, bool *zero, char err[OSMOS_ERR])
{
  const RecurLora *l = &ad->lora[li];
  const RecurSite *site = &m->site[l->site];
  const bool core = !l->coda;
  const uint32_t R = l->rank, in = site->in, nout = site->out;
  float *A = values(&l->a[0], err), *B = A ? values(&l->b[0], err) : NULL, *gp = NULL, *gr = NULL;
  bool ok = B != NULL;
  if (ok && core)
    ok = (gp = values(&l->pass_gate, err)) && (gr = values(&l->rem_gate, err));
  bool all_zero = true;
  for (uint64_t i = 0; ok && i < (uint64_t)nout * R; i++)
    all_zero = all_zero && B[i] == 0.0f;
  if (ok && !all_zero)
  {
    const bool ins = site->perm == RECUR_PERM_VHEAD_TILED_IN; /* out_proj moves its inputs; the others their outputs */
    *a_out = malloc(sizeof **a_out * in * R);
    ok = *a_out != NULL;
    for (uint32_t i = 0; ok && i < in; i++)
    {
      const uint64_t dst_i = ins ? recur_perm_index(site, i) : i;
      for (uint32_t r = 0; r < R; r++)
        (*a_out)[dst_i * R + r] = A[(uint64_t)r * in + i];
    }
    for (int p = p0; ok && p < p_end; p++)
    {
      float gate[RECUR_RANK_MAX];
      const int pi = core ? recur_slot(ad, p - 1) : 0, ri = core ? recur_slot(ad, T - 1 - p) : 0;
      for (uint32_t r = 0; r < R; r++)
        gate[r] = core ? 1.0f + gp[(uint64_t)pi * R + r] + gr[(uint64_t)ri * R + r] : 1.0f;
      float *bp = malloc(sizeof *bp * nout * R);
      if (!(ok = bp != NULL))
        break;
      b_out[p] = bp;
      for (uint32_t o = 0; o < nout; o++)
      {
        const uint32_t dst_o = ins ? o : recur_perm_index(site, o);
        for (uint32_t r = 0; r < R; r++)
          bp[(uint64_t)r * nout + dst_o] = B[(uint64_t)o * R + r] * gate[r];
      }
    }
    *in_out = in, *out_dim = nout, *rank_out = R, *scale_out = l->scale;
  }
  free(A), free(B), free(gp), free(gr);
  *zero = ok && all_zero;
  if (!ok)
  {
    free(*a_out), *a_out = NULL;
    for (int p = 0; p < RECUR_PASSES_MAX; p++)
      free(b_out[p]), b_out[p] = NULL;
    return osmos_fail(err, "recur: LoRA %d could not be folded", li);
  }
  return true;
}

bool recur_fold_lora(const RecurSpec *ad, int li, const RecurModel *m, int T, int pass, RecurLoraHost *out,
                     bool *zero, char err[OSMOS_ERR])
{
  memset(out, 0, sizeof *out);
  *zero = false;
  if (li < 0 || li >= ad->n_lora || ad->lora[li].site >= m->n_sites || ad->format != RECUR_FMT_V3)
    return osmos_fail(err, "recur: no alesha-v3 LoRA %d", li);
  const RecurLora *l = &ad->lora[li];
  const RecurSite *site = &m->site[l->site];
  if (!l->coda ? T < 2 || T > RECUR_PASSES_MAX || pass < 1 || pass >= T : pass != 0)
    return osmos_fail(err, "recur: LoRA %d (%s, layer %d): pass %d of %d", li, site->name, l->layer, pass, T);
  float *bs[RECUR_PASSES_MAX] = {0};
  if (!fold_lora_range(ad, li, m, T, pass, pass + 1, &out->a, bs, &out->in, &out->out, &out->rank, &out->scale, zero,
                       err))
    return false;
  out->b = bs[pass];
  return true;
}

bool recur_fold_lora_all(const RecurSpec *ad, int li, const RecurModel *m, int T, float **a_out,
                         float *b_out[RECUR_PASSES_MAX], uint32_t *in_out, uint32_t *out_dim, uint32_t *rank_out,
                         float *scale_out, bool *zero, char err[OSMOS_ERR])
{
  *a_out = NULL, *in_out = 0, *out_dim = 0, *rank_out = 0, *scale_out = 0.0f, *zero = false;
  memset(b_out, 0, RECUR_PASSES_MAX * sizeof *b_out);
  if (li < 0 || li >= ad->n_lora || ad->lora[li].site >= m->n_sites || ad->format != RECUR_FMT_V3)
    return osmos_fail(err, "recur: no alesha-v3 LoRA %d", li);
  const RecurLora *l = &ad->lora[li];
  const RecurSite *site = &m->site[l->site];
  const bool core = !l->coda;
  if (core && (T < 2 || T > RECUR_PASSES_MAX))
    return osmos_fail(err, "recur: LoRA %d (%s, layer %d): T %d", li, site->name, l->layer, T);
  return fold_lora_range(ad, li, m, T, core ? 1 : 0, core ? T : 1, a_out, b_out, in_out, out_dim, rank_out, scale_out,
                         zero, err);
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
