/* Shared GPU upload / apply helper for OsmosAdapter (osmos/run/adapter_gpu.h) */
#include <hip/hip_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/gpu/ops.h"
#include "osmos/mem/ledger_hip.h"
#include "osmos/run/adapter_gpu.h"

void osmos_adapter_gpu_free(OsmosAdapterGpu *g, OsmosLedger *ledger)
{
  if (!g)
    return;
  if (g->dev_rows)
    (void)ledger_free(ledger, g->dev_rows);
  free(g->attn_block);
  free(g->ffn_block);
  free(g->engram_block);
  memset(g, 0, sizeof *g);
}

bool osmos_adapter_gpu_upload(const OsmosAdapter *ad, const OsmosAdapterOverride *ov, OsmosLedger *ledger,
                              OsmosAdapterGpu *out, char err[OSMOS_ERR])
{
  osmos_clear(err);
  if (!out)
    return osmos_fail(err, "adapter_gpu: NULL output");
  memset(out, 0, sizeof *out);
  if (!ad)
    return true;

  float strength = 0.0f;
  uint32_t rank = 0;
  int lo = 0, hi = 0;
  uint64_t identity = 0;
  if (!osmos_adapter_resolve(ad, ov, &strength, &rank, &lo, &hi, &identity, err))
    return false;

  const uint32_t L = (uint32_t)ad->n_layers, D = (uint32_t)ad->n_embd;
  int32_t *remap = malloc((size_t)ad->n_blocks * sizeof *remap);
  out->attn_block = malloc((size_t)L * sizeof *out->attn_block);
  out->ffn_block = malloc((size_t)L * sizeof *out->ffn_block);
  out->engram_block = malloc((size_t)L * sizeof *out->engram_block);
  if (!remap || !out->attn_block || !out->ffn_block || !out->engram_block)
    return free(remap), osmos_adapter_gpu_free(out, ledger), osmos_fail(err, "out of memory");

  for (uint32_t i = 0; i < ad->n_blocks; i++)
    remap[i] = -1;
  uint32_t n_used = 0;
#define MAP_BLK(src_idx)                                                                                               \
  ((src_idx) < 0 ? -1 : (remap[(src_idx)] >= 0 ? remap[(src_idx)] : (remap[(src_idx)] = (int32_t)(n_used++))))

  out->embed_block = MAP_BLK(ad->embed_block);
  for (uint32_t l = 0; l < L; l++)
  {
    const bool active = (int)l >= lo && (int)l < hi;
    out->attn_block[l] = active ? MAP_BLK(ad->attn_block[l]) : -1;
    out->ffn_block[l] = active ? MAP_BLK(ad->ffn_block[l]) : -1;
    out->engram_block[l] = active ? MAP_BLK(ad->engram_block[l]) : -1;
  }
#undef MAP_BLK

  out->n_embd = D, out->n_layers = L, out->rank = rank, out->sites = ad->sites;
  out->strength = strength, out->layer_start = lo, out->layer_end = hi, out->identity = identity;
  if (!n_used)
    return free(remap), true;

  const size_t blk_elems = (size_t)rank * (size_t)D;
  const size_t src_stride = (size_t)ad->rank * (size_t)D;
  const uint64_t bytes = (uint64_t)n_used * (uint64_t)blk_elems * sizeof(float);
  float *staged = malloc((size_t)bytes);
  if (!staged)
    return free(remap), osmos_adapter_gpu_free(out, ledger), osmos_fail(err, "out of memory");
  for (uint32_t i = 0; i < ad->n_blocks; i++)
    if (remap[i] >= 0)
      memcpy(staged + (size_t)remap[i] * blk_elems, ad->rows + (size_t)i * src_stride, blk_elems * sizeof(float));
  free(remap);

  void *dev = NULL;
  const hipError_t ae = ledger_malloc(ledger, &dev, (size_t)bytes);
  if (!ledger_check(ledger, ae, err, "adapter"))
    return free(staged), osmos_adapter_gpu_free(out, ledger), false;
  out->dev_rows = (float *)dev, out->bytes = bytes;
  const hipError_t ce = hipMemcpy(out->dev_rows, staged, (size_t)bytes, hipMemcpyHostToDevice);
  free(staged);
  if (ce != hipSuccess)
    return osmos_adapter_gpu_free(out, ledger), osmos_fail(err, "adapter: GPU upload failed");
  return true;
}

bool osmos_adapter_gpu_apply(const OsmosAdapterGpu *g, OsmosAdapterSite site, int layer, float *y, uint32_t n,
                             uint32_t stride, void *stream)
{
  if (!g || !g->dev_rows || !n)
    return true;
  int32_t blk = -1;
  switch (site)
  {
  case OSMOS_SITE_EMBED:
    blk = g->embed_block;
    break;
  case OSMOS_SITE_ATTN:
    if (layer >= g->layer_start && layer < g->layer_end && layer >= 0 && (uint32_t)layer < g->n_layers)
      blk = g->attn_block[layer];
    break;
  case OSMOS_SITE_FFN:
    if (layer >= g->layer_start && layer < g->layer_end && layer >= 0 && (uint32_t)layer < g->n_layers)
      blk = g->ffn_block[layer];
    break;
  case OSMOS_SITE_ENGRAM:
    if (layer >= g->layer_start && layer < g->layer_end && layer >= 0 && (uint32_t)layer < g->n_layers)
      blk = g->engram_block[layer];
    break;
  default:
    return false;
  }
  if (blk < 0)
    return true;
  const float *u = g->dev_rows + (uint64_t)blk * (uint64_t)g->rank * (uint64_t)g->n_embd;
  return ops_project(y, u, g->strength, n, g->n_embd, stride, g->rank, stream);
}

void osmos_adapter_gpu_note(const OsmosAdapterGpu *g, char *out, size_t cap)
{
  if (!out || !cap)
    return;
  out[0] = '\0';
  if (!g || !g->dev_rows)
    return;
  char sites[64] = "";
  size_t at = 0;
  const struct
  {
    uint32_t bit;
    const char *name;
  } tbl[] = {
      {OSMOS_ADAPTER_EMBED, "embed"},         {OSMOS_ADAPTER_ATTN, "attn"},     {OSMOS_ADAPTER_FFN, "ffn"},
      {OSMOS_ADAPTER_FFN_SHEXP, "ffn_shexp"}, {OSMOS_ADAPTER_ENGRAM, "engram"},
  };
  for (size_t i = 0; i < sizeof tbl / sizeof *tbl; i++)
    if (g->sites & tbl[i].bit)
      at += (size_t)snprintf(sites + at, at < sizeof sites ? sizeof sites - at : 0, "%s%s", at ? "," : "", tbl[i].name);
  snprintf(out, cap, "rank=%u strength=%.4g sites=%s layers=%d:%d (%.2f MiB)", g->rank, (double)g->strength,
           sites[0] ? sites : "none", g->layer_start, g->layer_end, (double)g->bytes / (1024.0 * 1024.0));
}
