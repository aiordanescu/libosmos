#include <stdio.h>
#include <string.h>
#include <unistd.h>

#include "osmos/run/fit.h"
#include "serve.h"
#include "osmos/err.h"

/* the engine whole - the model's forward and drafter (osmos_create), every lane's conversation - built at a budget,
   or sized to this machine (osmos/run/fit.h's fit_sized): built with the dense weights alone, then again with the
   room each build left, but the headroom, given to experts - each build holds everything but more experts, so what it
   leaves is what they may take, on any machine, context, lane count or drafter */

void serve_unbuild(Server *sv, Conv *conv, int lanes)
{
  for (int i = 0; i < lanes; i++)
    conv_destroy(&conv[i]);
  osmos_destroy(sv->e);
  sv->e = NULL;
}

static bool build(Server *sv, Conv *conv, int lanes, const OsmosModel *m, const OsmosOptions *o, char err[OSMOS_ERR])
{
  if (!(sv->e = osmos_create(m, o, err)))
    return false;
  for (int i = 0; i < lanes; i++)
    if (!conv_create(&conv[i], sv))
    {
      osmos_fail(err, "%s", conv[i].err);
      serve_unbuild(sv, conv, lanes);
      return false;
    }
  return true;
}

typedef struct Sizing
{
  Server *sv;
  Conv *conv;
  int lanes;
  const OsmosModel *m;
  OsmosOptions o;
} Sizing;

static bool sized_build(void *ctx, uint64_t budget, uint64_t *built, uint64_t *room, char err[OSMOS_ERR])
{
  Sizing *z = ctx;
  char ferr[OSMOS_ERR] = "";
  z->o.budget = budget;
  if (!build(z->sv, z->conv, z->lanes, z->m, &z->o, ferr) || !osmos_room(z->sv->e, room))
  {
    serve_unbuild(z->sv, z->conv, z->lanes); /* the failed build's own (fit_sized unbuilt the ones before it) */
    return osmos_fail(err, "%s", ferr[0] ? ferr : "the GPU's free memory could not be read"), false;
  }
  OsmosStats st;
  osmos_stats(z->sv->e, &st);
  *built = st.budget;
  out("NOTE sizing: a build at %.2f GiB took %.2f, left %.2f GiB\n", (double)budget / (1ull << 30),
      (double)*built / (1ull << 30), (double)*room / (1ull << 30));
  return true;
}

static void sized_unbuild(void *ctx)
{
  Sizing *z = ctx;
  serve_unbuild(z->sv, z->conv, z->lanes);
}

bool serve_build(Server *sv, Conv *conv, int lanes, const OsmosModel *m, OsmosOptions o, char err[OSMOS_ERR])
{
  if (o.budget || !osmos_facts(m).streams) /* a budget given: as it is; a family streaming none: once, at 0 */
    return build(sv, conv, lanes, m, &o, err);
  Sizing z = {sv, conv, lanes, m, o};
  uint64_t budget = 0, room = 0;
  char ferr[OSMOS_ERR] = "";
  FitHint hint = {0, 0, 0, 0, false};
  uint64_t start_room = 0; /* the room before any build: the hint's build alone, no dense one (fit_sized_hint) */
  if (!osmos_machine_room(sv->ram_kept, &start_room))
    start_room = 0;
  FILE *hf = sv->fit_hint[0] ? fopen(sv->fit_hint, "r") : NULL;
  unsigned long long dr = 0, hb = 0, sr = 0, kr = 0;
  int cap = 0;
  unsigned hk = 0; /* keep auto's count, frozen: the start that sized it the same model as every one after */
  const int got = hf ? fscanf(hf, "%llu %llu %llu %llu %d %u", &dr, &hb, &sr, &kr, &cap, &hk) : 0;
  if (got >= 5)
    hint = (FitHint){dr, hb, sr, kr, cap != 0};
  if (got == 6 && hk && o.keep == OSMOS_KEEP_AUTO)
    z.o.keep = hk, sv->keep_frozen = true;
  if (hf)
    fclose(hf);
  if (hint.budget)
    out("NOTE sizing: the last start's budget first (%.2f GiB, %s)\n", (double)hint.budget / (1ull << 30), sv->fit_hint);
  if (!fit_sized_hint(sized_build, sized_unbuild, &z, FIT_HEADROOM, start_room, &hint, &budget, ferr))
    return osmos_fail(err, "%s; the smallest build does not fit (a smaller --fill, pack or --max-context)", ferr);
  if (sv->fit_hint[0]) /* (not kept: the next start sizes as this one did) */
  {
    char tmp[sizeof sv->fit_hint + 32];
    const int tw = snprintf(tmp, sizeof tmp, "%s.%ld.tmp", sv->fit_hint, (long)getpid());
    FILE *w = tw > 0 && (size_t)tw < sizeof tmp ? fopen(tmp, "w") : NULL;
    OsmosStats st;
    osmos_stats(sv->e, &st);
    const unsigned keep = o.keep == OSMOS_KEEP_AUTO ? st.keep : 0; /* (0: none frozen - every expert, or keep given) */
    const bool ok =
        w && fprintf(w, "%llu %llu %llu %llu %d %u\n", (unsigned long long)hint.dense_room,
                     (unsigned long long)hint.budget, (unsigned long long)hint.start_room,
                     (unsigned long long)hint.room, hint.capped ? 1 : 0, keep) > 0;
    const bool kept = w && !fclose(w) && ok && !rename(tmp, sv->fit_hint);
    if (!kept)
      remove(tmp), out("NOTE sizing: the hint not kept (%s)\n", sv->fit_hint);
  }
  osmos_room(sv->e, &room);
  out("NOTE the budget sized to this GPU: %.2f GiB (%.2f GiB left free; %.2f GiB of RAM kept free, --fill)\n",
      (double)budget / (1ull << 30), (double)room / (1ull << 30), (double)sv->ram_kept / (1ull << 30));
  return true;
}
