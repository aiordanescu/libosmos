/* the q4x loop adapters' CPU reference (osmos/recur/ref.h) against the references' own modules: every case of
   tools/convert/recur_q4x_cases.py (~/osmos-oracle/recur-cases) - its adapter file opened by its format's loader, folded
   for its pass (osmos/recur/fold.h), run, and held to loopedqwen-next's / Loop4-HC's output within F32's rounding,
   its mutation far off. a RECUR_BREAK=1 build fails here. skipped without the cases */
#include <stdint.h>
#include <unistd.h>

#include "recur_cases.h"

static int n_run, n_skipped;

static void bridge_case(const RcCase *c, const RecurModel *g)
{
  RecurSpec *a = rc_open(c, g);
  const int bi = atoi(c->what);
  char err[OSMOS_ERR] = "";
  RecurBridgeHost w;
  RecurPassHost p;
  RC_CHECK(recur_fold_bridge(a, bi, &w, err) && recur_fold_pass(a, bi, c->T, c->p, &p, err));
  const bool hist = !strcmp(c->kind, "hist"), entry = !strcmp(c->kind, "v3_entry");
  RcArray base = rc_array(c->name, hist ? "base" : entry ? "anchor" : "x");
  RcArray other = rc_array(c->name, hist ? "prev0" : entry ? "s" : "m");
  RcArray out = rc_array(c->name, "out"), mut = rc_array(c->name, "mut");
  RC_CHECK(base.v && out.v && (other.v || (hist && c->p == 0)));
  const uint32_t n = (uint32_t)base.ne[1];
  float *got = (float *)malloc(sizeof *got * base.n);
  if (hist)
  {
    RcArray prev[RECUR_CAND_MAX];
    const float *pv[RECUR_CAND_MAX];
    for (int j = 0; j < c->p; j++)
    {
      char nm[16];
      snprintf(nm, sizeof nm, "prev%d", j);
      prev[j] = rc_array(c->name, nm), pv[j] = prev[j].v;
      RC_CHECK(pv[j]);
    }
    const RecurHistDev h = rc_hist(a, bi, &w, &p);
    RC_CHECK(recur_ref_hist(&h, base.v, pv, (uint32_t)c->p + 1, n, NULL, got));
    rc_held(c->name, got, &out, &mut, base.v);
    /* Prompt-Split rows: the base, bit for bit; the others' bits as without flags */
    int32_t prompt[RC_TOKENS_MAX] = {1, 0, 1, 0, 0, 1, 0, 0};
    float *split = (float *)malloc(sizeof *split * base.n);
    RC_CHECK(recur_ref_hist(&h, base.v, pv, (uint32_t)c->p + 1, n, prompt, split));
    const size_t row = base.n / n;
    for (uint32_t t = 0; t < n; t++)
      RC_CHECK(!memcmp(split + t * row, prompt[t] ? base.v + t * row : got + t * row, row * 4));
    free(split);
    for (int j = 0; j < c->p; j++)
      free(prev[j].v);
  }
  else
  {
    const RecurGatedDev e = rc_gated(a, bi, &w, &p);
    RC_CHECK(entry ? recur_ref_v3_entry(&e, base.v, other.v, n, got) : recur_ref_v3_mixer(&e, base.v, other.v, n, got));
    rc_held(c->name, got, &out, &mut, base.v);
  }
  free(got), free(base.v), free(other.v), free(out.v), free(mut.v);
  recur_bridge_host_free(&w), recur_pass_host_free(&p), recur_spec_close(a);
}

static void lora_case(const RcCase *c, const RecurModel *g)
{
  RecurSpec *a = rc_open(c, g);
  char err[OSMOS_ERR] = "";
  RecurLoraHost l;
  bool zero = true;
  RC_CHECK(recur_fold_lora(a, rc_lora(a, g, c->what), g, c->T, c->p, &l, &zero, err) && !zero);
  RcArray x = rc_array(c->name, "x"), out = rc_array(c->name, "out"), mut = rc_array(c->name, "mut");
  const uint32_t n = (uint32_t)x.ne[1];
  RC_CHECK(x.ne[0] == l.in && out.ne[0] == l.out);
  float *y = (float *)calloc(out.n, sizeof *y);
  const RecurLoraDev d = {l.a, l.b, l.in, l.out, l.rank, 1, l.scale};
  RC_CHECK(recur_ref_lora_add(&d, x.v, l.in, n, y, l.out));
  rc_held(c->name, y, &out, &mut, NULL);
  free(y), free(x.v), free(out.v), free(mut.v);
  recur_lora_host_free(&l), recur_spec_close(a);
}

static void cd_case(const RcCase *c, const RecurModel *g)
{
  RcArray fin = rc_array(c->name, "fin"), ref = rc_array(c->name, "ref"), out = rc_array(c->name, "out");
  RcArray mut = rc_array(c->name, "mut");
  const bool stream = !strcmp(c->what, "stream");
  const uint32_t d = stream ? g->d : (uint32_t)fin.ne[0];
  float *got = (float *)malloc(sizeof *got * fin.n);
  RC_CHECK(recur_ref_cd(fin.v, ref.v, c->omega, fin.n / d, d, got));
  rc_held(c->name, got, &out, &mut, fin.v);
  free(got), free(fin.v), free(ref.v), free(out.v), free(mut.v);
}

int main(void)
{
  printf("[test_recur_ref_q4x] start\n");
  char list[1100];
  snprintf(list, sizeof list, "%s/cases.txt", rc_dir());
  FILE *f = fopen(list, "r");
  if (!f)
    return printf("[test_recur_ref_q4x] skipped: no cases (tools/convert/recur_q4x_cases.py --out %s)\n", rc_dir()), 0;
  const Q4xGeometry q = rc_qwen4();
  Q4xRecurModel qm;
  q4x_recur_model(&q, &qm);
  const RecurModel *g = &qm.m;
  RcCase c;
  while (rc_next(f, &c))
  {
    if (strcmp(c.kind, "cd") && access(c.path, R_OK))
    {
      printf("  %-36s skipped: no %s\n", c.name, c.path);
      n_skipped++;
      continue;
    }
    if (!strcmp(c.kind, "lora"))
      lora_case(&c, g);
    else if (!strcmp(c.kind, "cd"))
      cd_case(&c, g);
    else
      bridge_case(&c, g);
    n_run++;
  }
  fclose(f);
  RC_CHECK(n_run > 0);
  if (rc_failed)
    return printf("[test_recur_ref_q4x] FAILED: %d failed checks over %d cases\n", rc_failed, n_run), 1;
  printf("[test_recur_ref_q4x] ok: %d cases held, %d skipped\n", n_run, n_skipped);
  return 0;
}
