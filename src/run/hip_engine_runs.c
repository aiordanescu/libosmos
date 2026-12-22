/* the families' shared engine glue (engine_impl.h): a batch's runs, the GPU's room, picks files */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include <hip/hip_runtime_api.h>

#include "engine_impl.h"
#include "osmos/gpu/w4a4.h"
#include "osmos/run/gpu.h"

bool osmos_runs_consecutive(OsmosSeq *const *seqs, uint32_t n, char err[OSMOS_ERR])
{
  const OsmosSeq *seen[OSMOS_FAMILY_RUNS];
  uint32_t n_seen = 0;
  for (uint32_t i = 0; i < n; i++)
  {
    if (i > 0 && seqs[i] == seqs[i - 1])
      continue;
    for (uint32_t j = 0; j < n_seen; j++)
      if (seen[j] == seqs[i])
        return osmos_fail(err, "a sequence's tokens not consecutive in the batch"), false;
    if (n_seen < OSMOS_FAMILY_RUNS)
      seen[n_seen++] = seqs[i];
    else
      for (uint32_t j = 0; j + 1 < i; j++)
        if (seqs[j] == seqs[i])
          return osmos_fail(err, "a sequence's tokens not consecutive in the batch"), false;
  }
  return true;
}

uint32_t osmos_runs(OsmosSeq *const *seqs, uint32_t n, uint32_t at, uint32_t first[OSMOS_FAMILY_RUNS],
                    uint32_t len[OSMOS_FAMILY_RUNS], uint32_t *runs)
{
  uint32_t r = 0, k = 0;
  for (; at + k < n && r < OSMOS_FAMILY_RUNS; r++)
  {
    uint32_t m = 1;
    while (at + k + m < n && seqs[at + k + m] == seqs[at + k])
      m++;
    first[r] = at + k, len[r] = m, k += m;
  }
  *runs = r;
  return k;
}

bool osmos_gpu_room(uint64_t *bytes)
{
  size_t free_b = 0, total = 0;
  if (hipMemGetInfo(&free_b, &total) != hipSuccess)
    return false;
  *bytes = free_b;
  return true;
}

uint64_t *osmos_read_picks(const char *path, size_t n, char err[OSMOS_ERR])
{
  if (!path || !n)
    return osmos_fail(err, "the picks file could not be read, or is not this model's"), NULL;
  FILE *pf = fopen(path, "rb");
  if (!pf)
    return osmos_fail(err, "the picks file could not be read, or is not this model's"), NULL;
  uint64_t *p = malloc(n * sizeof *p);
  const bool ok = p && fread(p, sizeof *p, n, pf) == n && fgetc(pf) == EOF && !ferror(pf);
  fclose(pf);
  if (!ok)
    return free(p), osmos_fail(err, "the picks file could not be read, or is not this model's"), NULL;
  return p;
}

void osmos_gguf_bytes(const Gguf *g, const Gguf *extra, uint64_t *raw_out, uint64_t *int4_out)
{
  uint64_t raw = 0, w4 = 0;
  const Gguf *gs[2] = {g, extra};
  for (int k = 0; k < 2; k++)
  {
    const Gguf *x = gs[k];
    if (!x)
      continue;
    for (int i = 0; i < x->n_files; i++)
      raw += x->sizes[i];
    for (size_t i = 0; i < x->n_tensors; i++)
    {
      const GgufTensor *t = &x->tensors[i];
      uint64_t tb = t->bytes;
      if (k == 0 && t->n_dims >= 2 && (t->dims[0] % W4A4_GROUP) == 0 && (t->dims[1] % W4A4_TILE_ROWS) == 0 &&
          strcmp(t->name, "token_embd.weight") != 0 && strcmp(t->name, "output.weight") != 0 &&
          w4a4_takes(t->type, (uint32_t)t->dims[1], (uint32_t)t->dims[0]))
      {
        const uint64_t v = gguf_values(t);
        const uint64_t packed = (v / ((uint64_t)W4A4_TILE_ROWS * W4A4_GROUP)) * W4A4_SUBTILE_BYTES;
        if (packed)
          tb = packed;
      }
      w4 += tb;
    }
  }
  if (raw_out)
    *raw_out = raw;
  if (int4_out)
    *int4_out = w4;
}

uint64_t osmos_file_bytes(const char *path)
{
  if (!path || !path[0])
    return 0;
  struct stat st;
  return stat(path, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 ? (uint64_t)st.st_size : 0;
}

bool osmos_resolve_devices(const char *spec, uint64_t need, int out_devs[OSMOS_MAX_GPUS], uint32_t *out_n,
                           char err[OSMOS_ERR])
{
  *out_n = 0;
  if (!spec || !spec[0])
    return true;
  const int ng = gpu_device_count();
  bool is_auto = false;
  if (!mem_parse_devices(spec, ng, out_devs, out_n, &is_auto, err))
    return false;
  if (!is_auto)
    return true;
  if (ng <= 0)
    return osmos_fail(err, "devices: no GPU devices available");
  if (!gpu_auto_devices(need, out_devs, OSMOS_MAX_GPUS, out_n))
    return osmos_fail(err, "devices: could not query GPU device info");
  return true;
}
