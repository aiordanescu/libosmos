/* osmos/gpu/moe_stage_gpu.h: shared GPU MoE routing-table staging and membrane expert acquisition */
#include <stdlib.h>
#include <string.h>

#include <hip/hip_runtime_api.h>

#include "osmos/gpu/mm.h"
#include "osmos/gpu/moe_stage_gpu.h"
#include "osmos/run/gpu.h"

void moe_stage_caps(uint64_t n, uint32_t K, uint32_t E, uint64_t *moe_cap_out, uint64_t *moe_dev_cap_out)
{
  const uint64_t nk = n * (uint64_t)K;
  const uint64_t ecap = moe_read_entries(n, K, E);
  const uint64_t scap = moe_read_slots(n, K, E);
  const uint64_t moe_cap =
      (3u * nk + 2u * scap + 5u * ecap + 3u * (uint64_t)E) * 4u + 3u * ecap * sizeof(void *) + 16u * MOE_STAGE_ALIGN;
  Q4xExpertBounds bd;
  q4x_expert_bounds((uint32_t)nk, E, &bd);
  const uint64_t whole_cap = (5u * (uint64_t)bd.entries + 2u * (uint64_t)bd.slots + 3u * (uint64_t)E) * 4u +
                             3u * (uint64_t)bd.entries * sizeof(void *) + 16u * MOE_STAGE_ALIGN;
  if (moe_cap_out)
    *moe_cap_out = moe_cap;
  if (moe_dev_cap_out)
    *moe_dev_cap_out = moe_cap > whole_cap ? moe_cap : whole_cap;
}

bool moe_stage_host_alloc(MoeHostScratch *sc, GpuBufs *bufs, OsmosLedger *l, uint64_t n, uint32_t K, uint32_t E,
                          uint64_t moe_cap, char err[OSMOS_ERR])
{
  if (!sc || !bufs)
    return osmos_fail(err, "moe_stage_host_alloc: invalid arguments");
  const uint64_t nk = n * (uint64_t)K;
  const uint64_t ecap = moe_read_entries(n, K, E);
  const uint64_t scap = moe_read_slots(n, K, E);
  sc->moe_cap = moe_cap;
  const bool ok = (sc->h_rcnt = malloc(ecap * 4u)) && (sc->h_rgidx = malloc(scap * 4u)) &&
                  (sc->h_rhidx = malloc(scap * 4u)) && (sc->moe_build = malloc(moe_cap)) &&
                  (sc->h_estart = malloc(((size_t)E + 1u) * 4u)) && (sc->h_run = malloc((size_t)E * 16u)) &&
                  (sc->h_ent = malloc(ecap * sizeof *sc->h_ent)) && (sc->h_sidx = malloc(nk * 4u)) &&
                  (sc->h_by = malloc(nk * 4u)) && gpu_bufs_host(bufs, l, &sc->moe_pin, moe_cap) &&
                  gpu_bufs_host(bufs, l, &sc->pin_idx, nk * 4u) &&
                  gpu_bufs_host(bufs, l, &sc->pin_w, nk * sizeof(float));
  return ok || gpu_fail_alloc(l, err, "out of memory (streamed MoE staging)");
}

void moe_stage_host_free(MoeHostScratch *sc)
{
  if (!sc)
    return;
  free(sc->h_rcnt), free(sc->h_rgidx), free(sc->h_rhidx), free(sc->moe_build);
  free(sc->h_estart), free(sc->h_run), free(sc->h_ent), free(sc->h_sidx), free(sc->h_by);
  sc->h_rcnt = sc->h_rgidx = sc->h_rhidx = sc->h_sidx = NULL;
  sc->h_estart = sc->h_run = sc->h_by = NULL;
  sc->h_ent = NULL;
  sc->moe_build = NULL;
}

bool moe_experts_begin(Membrane *mem, bool whole, const void *const *h_tab, uint32_t ml, uint32_t E,
                       const MoeRoute *rt, uint32_t picks, char err[OSMOS_ERR])
{
  if (whole)
    return true;
  char local[OSMOS_ERR] = "";
  char *merr = err ? err : local;
  if (!membrane_visit(mem, ml, picks >= E, merr))
    return false;
  for (uint32_t j = 0; picks < E && j < rt->runs; j++)
  {
    if (h_tab && h_tab[(uint64_t)ml * 3u * E + rt->expert[j]])
      continue; /* Tier 0 VRAM resident: never tracked in membrane */
    for (uint32_t q = 0; q < rt->count[j]; q++)
      membrane_score(mem, ml * E + rt->expert[j]);
  }
  for (uint32_t j = 0; j < rt->runs; j++) /* hold every distinct non-VRAM pick first so cold reads overlap */
  {
    if (h_tab && h_tab[(uint64_t)ml * 3u * E + rt->expert[j]])
      continue;
    if (!membrane_hold(mem, ml * E + rt->expert[j], merr))
      return false;
  }
  return true;
}

bool moe_experts_finish(Membrane *mem, bool whole, const void *const *h_tab, uint32_t ml, uint32_t E,
                        const MoeRoute *rt, const void *(*h_ex)[3], char err[OSMOS_ERR])
{
  if (whole)
  {
    for (uint32_t j = 0; j < rt->runs; j++)
      for (int k = 0; k < 3; k++)
        h_ex[j][k] = h_tab[((uint64_t)ml * 3 + (uint64_t)k) * E + rt->expert[j]];
    return true;
  }
  char local[OSMOS_ERR] = "";
  char *merr = err ? err : local;
  for (uint32_t j = 0; j < rt->runs; j++)
  {
    const uint64_t base = (uint64_t)ml * 3u * E + rt->expert[j];
    if (h_tab && h_tab[base])
    {
      for (int k = 0; k < 3; k++)
        h_ex[j][k] = h_tab[base + (uint64_t)k * E];
      continue;
    }
    if (!membrane_wait(mem, ml * E + rt->expert[j], h_ex[j], merr))
      return false;
  }
  return true;
}

bool moe_experts_in_memory(Membrane *mem, bool whole, const void *const *h_tab, uint32_t ml, uint32_t E,
                           const MoeRoute *rt, uint32_t picks, const void *(*h_ex)[3], char err[OSMOS_ERR])
{
  return moe_experts_begin(mem, whole, h_tab, ml, E, rt, picks, err) &&
         moe_experts_finish(mem, whole, h_tab, ml, E, rt, h_ex, err);
}

bool moe_stage_carve_tiles(MoeStage *st, const Q4xExpertBounds *bd, uint32_t E, Q4xExpertTiles *et)
{
  return moe_stage_carve(st, (uint64_t)bd->entries * 4, (void **)&et->cnt) &&
         moe_stage_carve(st, (uint64_t)bd->entries * 4, (void **)&et->xg) &&
         moe_stage_carve(st, (uint64_t)bd->entries * 4, (void **)&et->yg) &&
         moe_stage_carve(st, (uint64_t)bd->entries * 4, (void **)&et->xd) &&
         moe_stage_carve(st, (uint64_t)bd->entries * 4, (void **)&et->yd) &&
         moe_stage_carve(st, (uint64_t)bd->entries * sizeof(void *), (void **)&et->ptr[0]) &&
         moe_stage_carve(st, (uint64_t)bd->entries * sizeof(void *), (void **)&et->ptr[1]) &&
         moe_stage_carve(st, (uint64_t)bd->entries * sizeof(void *), (void **)&et->ptr[2]) &&
         moe_stage_carve(st, (uint64_t)bd->slots * 4, (void **)&et->gidx) &&
         moe_stage_carve(st, (uint64_t)bd->slots * 4, (void **)&et->hidx) &&
         moe_stage_carve(st, (uint64_t)3 * E * 4, (void **)&et->off);
}

bool moe_stage_picks(const int32_t *d_idx, const float *d_w, uint32_t nk, uint32_t K, uint32_t E, MoeHostScratch *sc,
                     void *stream, void *wait_ev, bool drain, MoeRoute *rt, char err[OSMOS_ERR])
{
  hipStream_t s = (hipStream_t)stream;
  if (hipMemcpyAsync(sc->pin_idx, d_idx, (size_t)nk * 4, hipMemcpyDeviceToHost, s) != hipSuccess ||
      hipMemcpyAsync(sc->pin_w, d_w, (size_t)nk * sizeof(float), hipMemcpyDeviceToHost, s) != hipSuccess ||
      !(drain ? gpu_stream_drain(stream) : gpu_stream_wait(wait_ev, stream, true)))
    return osmos_fail(err, "moe stage: router picks copy/sync failed");
  for (uint32_t m = 0; m < nk; m++) /* duplicate expert pick within a token: router fault */
    for (uint32_t p = m - m % K; p < m; p++)
      if (sc->pin_idx[p] == sc->pin_idx[m])
        return osmos_fail(err, "moe stage: duplicate expert pick within a token");
  *rt = (MoeRoute){sc->h_by, (uint32_t *)sc->h_sidx, sc->h_run, sc->h_run + E, sc->h_run + 2 * E, sc->h_run + 3 * E,
                   sc->h_rgidx, sc->h_rhidx, sc->h_estart, 0, 0};
  return moe_route(sc->pin_idx, nk, K, E, MM_TILE, rt) || osmos_fail(err, "moe stage: invalid router picks");
}

static bool stage_read_impl(Membrane *mem, bool whole, const void *const *h_tab, uint32_t ml, uint32_t E, uint32_t nk,
                            uint32_t d_in, uint32_t d_ff, const MoeRoute *rt, MoeHostScratch *sc, void *stream,
                            bool held, uint32_t *entries, MoeReadTab *out, char err[OSMOS_ERR])
{
  uint32_t e_n = 0;
  if (!moe_entries(rt, MM_MAX_TOKENS, sc->h_ent, &e_n))
    return osmos_fail(err, "moe stage: failed to plan read entries");
  if (!(held ? moe_experts_finish(mem, whole, h_tab, ml, E, rt, sc->h_ex, err)
             : moe_experts_in_memory(mem, whole, h_tab, ml, E, rt, nk, sc->h_ex, err)))
    return false;
  MoeStage st = {sc->moe_build, sc->moe_dev, 0, sc->moe_cap};
  int32_t *sidx = moe_stage_carve(&st, (uint64_t)nk * 4, (void **)&out->sidx);
  float *wsel = moe_stage_carve(&st, (uint64_t)nk * sizeof(float), (void **)&out->wsel);
  const void **wg = moe_stage_carve(&st, (uint64_t)e_n * sizeof(void *), (void **)&out->wg);
  const void **wu = moe_stage_carve(&st, (uint64_t)e_n * sizeof(void *), (void **)&out->wu);
  const void **wd = moe_stage_carve(&st, (uint64_t)e_n * sizeof(void *), (void **)&out->wd);
  int32_t *rcnt = moe_stage_carve(&st, (uint64_t)e_n * 4, (void **)&out->rcnt);
  uint32_t *rx = moe_stage_carve(&st, (uint64_t)e_n * 4, (void **)&out->rx);
  uint32_t *ry = moe_stage_carve(&st, (uint64_t)e_n * 4, (void **)&out->ry);
  uint32_t *rxd = moe_stage_carve(&st, (uint64_t)e_n * 4, (void **)&out->rxd);
  uint32_t *ryd = moe_stage_carve(&st, (uint64_t)e_n * 4, (void **)&out->ryd);
  int32_t *rgidx = moe_stage_carve(&st, (uint64_t)rt->slots * 4, (void **)&out->rgidx);
  int32_t *rhidx = moe_stage_carve(&st, (uint64_t)rt->slots * 4, (void **)&out->rhidx);
  if (!sidx || !wsel || !wg || !wu || !wd || !rcnt || !rx || !ry || !rxd || !ryd || !rgidx || !rhidx)
    return osmos_fail(err, "moe stage: read table exceeded scratch capacity");
  memcpy(sidx, sc->h_sidx, (size_t)nk * 4);
  for (uint32_t q = 0; q < nk; q++)
    wsel[q] = sc->pin_w[rt->by[q]];
  for (uint32_t k = 0; k < e_n; k++)
  {
    const MoeEntry *en = &sc->h_ent[k];
    const uint32_t slot = rt->slot0[en->run] + en->off, row = rt->start[en->run] + en->off;
    wg[k] = sc->h_ex[en->run][0], wu[k] = sc->h_ex[en->run][1], wd[k] = sc->h_ex[en->run][2];
    sc->h_rcnt[k] = rcnt[k] = (int32_t)en->cnt;
    rx[k] = slot * d_in, ry[k] = row * d_ff, rxd[k] = slot * d_ff, ryd[k] = row * d_in;
  }
  memcpy(rgidx, sc->h_rgidx, (size_t)rt->slots * 4);
  memcpy(rhidx, sc->h_rhidx, (size_t)rt->slots * 4);
  *entries = e_n;
  memcpy(sc->moe_pin, sc->moe_build, st.used);
  return hipMemcpyAsync(sc->moe_dev, sc->moe_pin, st.used, hipMemcpyHostToDevice, (hipStream_t)stream) == hipSuccess ||
         osmos_fail(err, "moe stage: read table H2D upload failed");
}

bool moe_stage_read(Membrane *mem, bool whole, const void *const *h_tab, uint32_t ml, uint32_t E, uint32_t nk,
                    uint32_t d_in, uint32_t d_ff, const MoeRoute *rt, MoeHostScratch *sc, void *stream,
                    uint32_t *entries, MoeReadTab *out, char err[OSMOS_ERR])
{
  return stage_read_impl(mem, whole, h_tab, ml, E, nk, d_in, d_ff, rt, sc, stream, false, entries, out, err);
}

bool moe_stage_read_held(Membrane *mem, bool whole, const void *const *h_tab, uint32_t ml, uint32_t E, uint32_t nk,
                         uint32_t d_in, uint32_t d_ff, const MoeRoute *rt, MoeHostScratch *sc, void *stream,
                         uint32_t *entries, MoeReadTab *out, char err[OSMOS_ERR])
{
  return stage_read_impl(mem, whole, h_tab, ml, E, nk, d_in, d_ff, rt, sc, stream, true, entries, out, err);
}

static bool stage_decode_impl(Membrane *mem, bool whole, const void *const *h_tab, uint32_t ml, uint32_t E, uint32_t nk,
                              uint32_t K, uint32_t chunk, const MoeRoute *rt, MoeHostScratch *sc, void *stream,
                              bool held, MoeDecTab *out, char err[OSMOS_ERR])
{
  if (!(held ? moe_experts_finish(mem, whole, h_tab, ml, E, rt, sc->h_ex, err)
             : moe_experts_in_memory(mem, whole, h_tab, ml, E, rt, nk, sc->h_ex, err)))
    return false;
  const uint32_t ne = moe_q8_entries(rt, chunk, NULL, false, sc->h_ent);
  MoeStage st = {sc->moe_build, sc->moe_dev, 0, sc->moe_cap};
  int32_t *gidx = moe_stage_carve(&st, (uint64_t)nk * 4, (void **)&out->gidx);
  int32_t *sidx = moe_stage_carve(&st, (uint64_t)nk * 4, (void **)&out->sidx);
  float *wsel = moe_stage_carve(&st, (uint64_t)nk * sizeof(float), (void **)&out->wsel);
  int32_t *cnt = moe_stage_carve(&st, (uint64_t)ne * 4, (void **)&out->cnt);
  int32_t *xrow = moe_stage_carve(&st, (uint64_t)ne * 4, (void **)&out->xrow);
  const void **wg = moe_stage_carve(&st, (uint64_t)ne * sizeof(void *), (void **)&out->wg);
  const void **wu = moe_stage_carve(&st, (uint64_t)ne * sizeof(void *), (void **)&out->wu);
  const void **wd = moe_stage_carve(&st, (uint64_t)ne * sizeof(void *), (void **)&out->wd);
  if (!gidx || !sidx || !wsel || !cnt || !xrow || !wg || !wu || !wd)
    return osmos_fail(err, "moe stage: decode table exceeded scratch capacity");
  memcpy(sidx, sc->h_sidx, (size_t)nk * 4);
  for (uint32_t q = 0; q < nk; q++)
    gidx[q] = (int32_t)(rt->by[q] / K), wsel[q] = sc->pin_w[rt->by[q]];
  for (uint32_t m = 0; m < ne; m++)
  {
    const MoeEntry *en = &sc->h_ent[m];
    sc->h_rcnt[m] = cnt[m] = (int32_t)en->cnt, xrow[m] = (int32_t)(rt->start[en->run] + en->off);
    wg[m] = sc->h_ex[en->run][0], wu[m] = sc->h_ex[en->run][1], wd[m] = sc->h_ex[en->run][2];
  }
  out->ne = ne;
  memcpy(sc->moe_pin, sc->moe_build, st.used);
  return hipMemcpyAsync(sc->moe_dev, sc->moe_pin, st.used, hipMemcpyHostToDevice, (hipStream_t)stream) == hipSuccess ||
         osmos_fail(err, "moe stage: decode table H2D upload failed");
}

bool moe_stage_decode(Membrane *mem, bool whole, const void *const *h_tab, uint32_t ml, uint32_t E, uint32_t nk,
                      uint32_t K, uint32_t chunk, const MoeRoute *rt, MoeHostScratch *sc, void *stream, MoeDecTab *out,
                      char err[OSMOS_ERR])
{
  return stage_decode_impl(mem, whole, h_tab, ml, E, nk, K, chunk, rt, sc, stream, false, out, err);
}

bool moe_stage_decode_held(Membrane *mem, bool whole, const void *const *h_tab, uint32_t ml, uint32_t E, uint32_t nk,
                           uint32_t K, uint32_t chunk, const MoeRoute *rt, MoeHostScratch *sc, void *stream,
                           MoeDecTab *out, char err[OSMOS_ERR])
{
  return stage_decode_impl(mem, whole, h_tab, ml, E, nk, K, chunk, rt, sc, stream, true, out, err);
}
