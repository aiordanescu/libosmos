#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include "ds4_impl.h"
#include "lane.h"
#include "osmos/cpu/lane.h"
#include "osmos/err.h"

/* the lane's CPU half (ForwardOptions' cpu_threads): its pool, the model's files mapped read-only for its workers (the
   page cache's pages, read in place: no copy), and the buffers it hands rows through - the GPU maps them */

static bool refused(Forward *f, char *err, const char *why)
{
  fwd_cpu_destroy(f);
  return osmos_fail(err, "%s", why);
}

bool fwd_cpu_create(Forward *f, int threads, const int *cores, char *err)
{
  const Geometry *g = f->g;
  const uint64_t D = (uint64_t)g->n_embd, S = (uint64_t)f->max_tokens, K = (uint64_t)g->n_used;
  const uint64_t E = (uint64_t)g->n_experts, pairs = f->lane_pairs, rows = f->lane_rows;
  uint64_t toks = (E > 1 && K) ? ((E - 1) / K < S ? (E - 1) / K : S) : 1;
  if (!toks)
    toks = 1;
  int auto_cores[CPU_LANE_THREADS_MAX];
  const int *pin = cores ? cores : (cpu_lane_pick_cores(threads, auto_cores) ? auto_cores : NULL);
  if (!(f->cpu = cpu_lane_create(threads, pin, (uint32_t)pairs, (uint32_t)D, (uint32_t)g->expert_ff)))
    return refused(f, err, "the CPU lane's pool (its threads, a core it cannot be pinned to, or a CPU without AVX-512 VNNI)");
  for (int i = 0; i < f->w->n_files; i++)
  {
    struct stat st;
    void *m = fstat(f->fds[i], &st) == 0 ? mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, f->fds[i], 0)
                                         : MAP_FAILED;
    if (m == MAP_FAILED)
      return refused(f, err, "a model file could not be mapped (the CPU lane)");
    f->map[i] = m, f->map_len[i] = (uint64_t)st.st_size;
  }
  const unsigned mapped = hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable; /* the GPU reads what the CPU wrote, uncached */
  if (ledger_host_malloc(f->ledger, (void **)&f->cpu_xf, toks * D * sizeof(float), hipHostMallocPortable) != hipSuccess ||
      ledger_host_malloc(f->ledger, (void **)&f->cpu_rw, pairs * sizeof(float), hipHostMallocPortable) != hipSuccess ||
      !(f->cpu_x = malloc(pairs * D * sizeof(float))) || !(f->cpu_w = malloc(pairs * sizeof(float))) ||
      ledger_host_malloc(f->ledger, (void **)&f->cpu_y, rows * D * sizeof(float), mapped) != hipSuccess ||
      ledger_host_malloc(f->ledger, (void **)&f->cpu_seq, sizeof(uint32_t), mapped) != hipSuccess ||
      hipHostGetDevicePointer((void **)&f->cpu_y_dev, f->cpu_y, 0) != hipSuccess ||
      hipHostGetDevicePointer((void **)&f->cpu_seq_dev, f->cpu_seq, 0) != hipSuccess ||
      !(f->on_cpu = calloc(f->n_expert_units, sizeof *f->on_cpu)))
    return refused(f, err, "memory refused (the CPU lane's buffers)");
  *f->cpu_seq = 0, f->cpu_value = 0;
  return true;
}

void fwd_cpu_destroy(Forward *f)
{
  cpu_lane_destroy(f->cpu); /* (waits for a job under way: nothing below is in use after it) */
  f->cpu = NULL;
  for (int i = 0; i < FWD_MAX_FILES; i++)
    if (f->map[i])
      munmap((void *)f->map[i], f->map_len[i]), f->map[i] = NULL;
  void *pin[] = {f->cpu_xf, f->cpu_rw, f->cpu_y, f->cpu_seq}; /* (made in fwd_cpu_create, given back here: its
                                                                 own failure's or the forward's end) */
  for (int i = 0; i < 4; i++)
    if (pin[i])
      ledger_host_free(f->ledger, pin[i]);
  free(f->cpu_x), free(f->cpu_w), free(f->on_cpu);
  f->cpu_xf = f->cpu_rw = f->cpu_x = f->cpu_w = f->cpu_y = NULL, f->cpu_seq = NULL, f->on_cpu = NULL;
}

bool fwd_cpu_takes(const Forward *f, uint32_t unit, uint32_t picks)
{
  if (!f->cpu || (f->live && !f->live[unit]) || !fwd_small(f, picks) || fwd_vram_ready(f, unit, NULL))
    return false;
  if (!f->mem)
    return false;
  /* Discrete GPUs: CPU offloads Tier-1 pinned-RAM experts (fast DDR5 AVX-512, zero mmap faults) while Membrane's
     O_DIRECT + wave-streaming readers handle Tier-2 cold NVMe misses. APUs: CPU handles cold misses only. */
  if (ledger_is_discrete(f->ledger) ? !membrane_in_memory(f->mem, unit) : membrane_in_memory(f->mem, unit))
    return false;
  const LayerWeights *L = &f->w->layer[unit / (uint32_t)f->g->n_experts]; /* the contract's types (cpu_lane's) */
  return lane_q8_types(L->exp_gate->type, L->exp_up->type, L->exp_down->type) && L->exp_gate->type == L->exp_up->type;
}

bool fwd_cpu_parts(const Forward *f, uint32_t unit, const void *part[POOL_PARTS])
{
  const PoolUnit *u = &f->units[unit];
  for (int p = 0; p < u->n_parts; p++)
  {
    /* the part's file: its fd the model's buffered one or (the pool reads O_DIRECT) its direct twin - one of the
       model's or no part at all (refused: never a map past the files') */
    int i = 0;
    while (i < f->w->n_files && f->fds[i] != u->part[p].fd && f->dfds[i] != u->part[p].fd)
      i++;
    if (i == f->w->n_files || !f->map[i] || u->part[p].offset > f->map_len[i] ||
        u->part[p].bytes > f->map_len[i] - u->part[p].offset)
      return false;
    part[p] = f->map[i] + u->part[p].offset;
    /* its pages asked for now, all at once: the workers' first touches find them read, or reading */
    static uintptr_t page = 0;
    if (!page)
      page = (uintptr_t)sysconf(_SC_PAGESIZE);
    const uintptr_t at = (uintptr_t)part[p] & ~(page - 1);
    (void)madvise((void *)at, (uintptr_t)part[p] + u->part[p].bytes - at, MADV_WILLNEED);
  }
  return true;
}

uint64_t forward_cpu_picks(const Forward *f) { return f ? f->cpu_picks : 0; }

bool fwd_cpu_submit(Forward *f, int l, uint32_t picks, uint32_t nc, const int32_t *tok, const int32_t *pair,
                    char *err)
{
  const LayerWeights *L = &f->w->layer[l];
  const uint32_t D = f->g->n_embd;
  if (!cpu_lane_wait(f->cpu)) /* (the last job: long posted, the stream past its wait) */
    return osmos_fail(err, "the CPU lane's experts failed");
  for (uint32_t k = 0; k < nc; k++)
    for (uint32_t t = 0; t < f->cpu_e[k].cnt; t++)
    {
      const uint32_t r = f->cpu_e[k].row0 + t;
      memcpy(f->cpu_x + (uint64_t)r * D, f->cpu_xf + (uint64_t)tok[r] * D, D * sizeof(float)),
          f->cpu_w[r] = f->cpu_rw[pair[r]];
    }
  Forward *root = f->root ? f->root : f;
  const CpuLaneJob job = {L->exp_gate->type, L->exp_down->type, D, f->g->expert_ff, f->g->clamp_exp[l], f->cpu_x,
                          f->cpu_w, picks, f->cpu_e, nc, f->cpu_y, f->cpu_seq, ++root->cpu_value};
  if (!cpu_lane_submit(f->cpu, &job))
    return osmos_fail(err, "the CPU lane refused a layer's experts");
  for (uint32_t k = 0; k < nc; k++)
    root->cpu_picks += f->cpu_e[k].cnt;
  return true;
}
