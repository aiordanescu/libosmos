#define _GNU_SOURCE
#include <immintrin.h>
#include <pthread.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "lane.h"
#include "osmos/cpu/lane.h"
#include "osmos/cpu/q8.h"

/* the pool: workers asleep between jobs (a condition), within one moving through its phases together (a spinning
   barrier: a phase is short) - x to int8; gate, up, the activation and its int8 rounding fused per 32-row block;
   down. each phase's rows split evenly over the workers, the experts' rows one range: any split the same bits */

#define QK 256
#define LANE_SPIN_IDLE_NS 2000000ull /* 2 ms user-space spin before sleeping in futex (covers inter-layer gaps) */

static uint64_t lane_now_ns(void)
{
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

struct CpuLane
{
  int n;
  pthread_t th[CPU_LANE_THREADS_MAX];
  uint32_t max_rows, dim, ff;
  int8_t *q, *qh;          /* the rows of x, then the activations, as int8 */
  float *qd, *qhd;         /* their blocks' scales */
  float *g, *u, *h;        /* each row's gate, up and activation */
  pthread_mutex_t mu;
  pthread_cond_t wake, idle;
  CpuLaneJob job;
  bool job_m5;             /* 2-part M5 clamped-relu2 mode (cpu_lane_submit_m5) */
  bool x_pre_rounded;      /* small job: submit_impl already quantized j->x in L1 */
  uint64_t gen;            /* jobs given out: a worker runs each once (atomic) */
  bool busy, quit, all_ok; /* busy/quit atomic; all_ok written before busy=false */
  int sleeping, waiters;   /* atomic counts of threads sleeping on wake / idle condvars */
  int left;                /* workers yet to finish the job (atomic) */
  bool failed;             /* a step refused (atomic) */
  int arrived;             /* the barrier: workers at it, and its phase (atomic) */
  unsigned phase;
};

/* every worker here before any goes on: the last one turns the phase */
static void barrier(CpuLane *c)
{
  const unsigned ph = __atomic_load_n(&c->phase, __ATOMIC_ACQUIRE);
  if (__atomic_add_fetch(&c->arrived, 1, __ATOMIC_ACQ_REL) == c->n)
  {
    __atomic_store_n(&c->arrived, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&c->phase, ph + 1, __ATOMIC_RELEASE);
    return;
  }
  while (__atomic_load_n(&c->phase, __ATOMIC_ACQUIRE) == ph)
    _mm_pause();
}

static void fail(CpuLane *c) { __atomic_store_n(&c->failed, true, __ATOMIC_RELAXED); }

/* worker id's share of `total` items */
static void share(int id, int n, uint64_t total, uint64_t *a, uint64_t *b)
{
  *a = (uint64_t)((__uint128_t)total * (uint64_t)id / (uint64_t)n);
  *b = (uint64_t)((__uint128_t)total * (uint64_t)(id + 1) / (uint64_t)n);
}

/* expert rows a .. b of the experts' rows laid end to end (each `rows` long): fn on each expert's part */
typedef void (*part_fn)(CpuLane *c, const CpuLaneExpert *e, uint32_t r0, uint32_t r1);

static void parts(CpuLane *c, uint32_t rows, uint64_t a, uint64_t b, part_fn fn)
{
  for (uint32_t k = (uint32_t)(a / rows); k < c->job.n_e && (uint64_t)k * rows < b; k++)
  {
    const uint64_t lo = (uint64_t)k * rows, r0 = a > lo ? a - lo : 0, r1 = b < lo + rows ? b - lo : rows;
    fn(c, &c->job.e[k], (uint32_t)r0, (uint32_t)r1);
  }
}

static float cpu_clamped_relu2(float x, float clamp_scale, float inv_clamp, float scale)
{
  return lane_clamped_relu2(x, clamp_scale, inv_clamp) * scale;
}

static void gate_up(CpuLane *c, const CpuLaneExpert *e, uint32_t r0, uint32_t r1)
{
  const CpuLaneJob *j = &c->job;
  const uint32_t D = j->dim, F = j->ff, nr = r1 - r0;
  const int8_t *q = c->q + (uint64_t)e->row0 * D;
  const float *qd = c->qd + (uint64_t)e->row0 * (D / LANE_Q8_VALUES);
  float *u = c->u + (uint64_t)e->row0 * F, *h = c->h + (uint64_t)e->row0 * F;
  if (c->job_m5)
  {
    if (!cpu_q8_rows(j->type_gu, e->up, D, r0, r1, q, qd, e->cnt, u, F))
      return fail(c);
    const float inv_clamp = 1.0f / j->lim;
    for (uint32_t t = 0; t < e->cnt; t++)
    {
      const uint32_t row = e->row0 + t;
      const float sc = j->scale[row];
      float *ht = h + (uint64_t)t * F;
      const float *ut = u + (uint64_t)t * F;
      for (uint32_t r = r0; r < r1; r++)
        ht[r] = cpu_clamped_relu2(ut[r], j->lim, inv_clamp, sc);
      if (!cpu_q8_round(ht + r0, 1, nr, nr, c->qh + (uint64_t)row * F + r0,
                        c->qhd + (uint64_t)row * (F / LANE_Q8_VALUES) + r0 / LANE_Q8_VALUES))
        return fail(c);
    }
    return;
  }
  float *g = c->g + (uint64_t)e->row0 * F;
  if (!cpu_q8_rows(j->type_gu, e->gate, D, r0, r1, q, qd, e->cnt, g, F) ||
      !cpu_q8_rows(j->type_gu, e->up, D, r0, r1, q, qd, e->cnt, u, F))
    return fail(c);
  for (uint32_t t = 0; t < e->cnt; t++)
  {
    const uint32_t row = e->row0 + t;
    const float sc = j->scale[row];
    float *ht = h + (uint64_t)t * F;
    const float *gt = g + (uint64_t)t * F, *ut = u + (uint64_t)t * F;
    for (uint32_t r = r0; r < r1; r++)
      ht[r] = lane_swiglu(gt[r], ut[r], j->lim, sc);
    if (!cpu_q8_round(ht + r0, 1, nr, nr, c->qh + (uint64_t)row * F + r0,
                      c->qhd + (uint64_t)row * (F / LANE_Q8_VALUES) + r0 / LANE_Q8_VALUES))
      return fail(c);
  }
}

static void down(CpuLane *c, const CpuLaneExpert *e, uint32_t r0, uint32_t r1)
{
  const CpuLaneJob *j = &c->job;
  const uint32_t D = j->dim, F = j->ff;
  if (!cpu_q8_rows(j->type_down, e->down, F, r0, r1, c->qh + (uint64_t)e->row0 * F,
                   c->qhd + (uint64_t)e->row0 * (F / LANE_Q8_VALUES), e->cnt, j->y + (uint64_t)e->row0 * D, D))
    fail(c);
}

static void run(CpuLane *c, int id)
{
  const CpuLaneJob *j = &c->job;
  const uint32_t D = j->dim, F = j->ff;
  uint64_t a, b;
  if (!c->x_pre_rounded)
  {
    uint32_t idx = 0;
    for (uint32_t k = 0; k < j->n_e; k++) /* only rows owned by this job's experts: x to int8 */
      for (uint32_t t = 0; t < j->e[k].cnt; t++, idx++)
        if (idx % (uint32_t)c->n == (uint32_t)id)
        {
          const uint32_t r = j->e[k].row0 + t;
          if (!cpu_q8_round(j->x + (uint64_t)r * D, 1, D, D, c->q + (uint64_t)r * D,
                            c->qd + (uint64_t)r * (D / LANE_Q8_VALUES)))
            fail(c);
        }
    barrier(c);
  }
  /* Split gate_up in 32-row Q8-block units so each worker fuses h -> qh/qhd in L1 with zero barrier #2 */
  share(id, c->n, (uint64_t)j->n_e * (F / LANE_Q8_VALUES), &a, &b);
  parts(c, F, a * LANE_Q8_VALUES, b * LANE_Q8_VALUES, gate_up);
  barrier(c);
  share(id, c->n, (uint64_t)j->n_e * D, &a, &b);
  parts(c, D, a, b, down);
}

typedef struct Arg
{
  CpuLane *c;
  int id;
} Arg;

static void *worker(void *p)
{
  Arg *arg = p;
  CpuLane *c = arg->c;
  const int id = arg->id;
  free(arg);
  uint64_t seen = 0;
  for (;;)
  {
    /* Spin up to LANE_SPIN_IDLE_NS (~2 ms) between layers to avoid futex wake latency, then sleep cleanly at idle */
    bool got = false;
    uint64_t spin_t0 = 0;
    for (uint32_t spin = 0;;)
    {
      if (__atomic_load_n(&c->gen, __ATOMIC_ACQUIRE) != seen)
      {
        got = true;
        break;
      }
      if (__atomic_load_n(&c->quit, __ATOMIC_ACQUIRE))
        return NULL;
      _mm_pause();
      if ((++spin & 2047u) == 0u)
      {
        const uint64_t now = lane_now_ns();
        if (!spin_t0)
          spin_t0 = now;
        else if (now - spin_t0 >= LANE_SPIN_IDLE_NS)
          break;
      }
    }
    if (!got)
    {
      pthread_mutex_lock(&c->mu);
      __atomic_fetch_add(&c->sleeping, 1, __ATOMIC_SEQ_CST);
      while (__atomic_load_n(&c->gen, __ATOMIC_SEQ_CST) == seen && !__atomic_load_n(&c->quit, __ATOMIC_ACQUIRE))
        pthread_cond_wait(&c->wake, &c->mu);
      __atomic_fetch_sub(&c->sleeping, 1, __ATOMIC_RELAXED);
      const bool quit = __atomic_load_n(&c->quit, __ATOMIC_ACQUIRE);
      pthread_mutex_unlock(&c->mu);
      if (quit)
        return NULL;
    }
    seen = __atomic_load_n(&c->gen, __ATOMIC_ACQUIRE);
    run(c, id);
    if (__atomic_sub_fetch(&c->left, 1, __ATOMIC_ACQ_REL) == 0) /* the last one done: post, then the pool idle */
    {
      const bool failed = __atomic_load_n(&c->failed, __ATOMIC_RELAXED);
      __atomic_store_n(c->job.seq, c->job.value | (failed ? CPU_LANE_FAILED : 0), __ATOMIC_RELEASE);
      c->all_ok = c->all_ok && !failed;
      __atomic_store_n(&c->busy, false, __ATOMIC_SEQ_CST);
      if (__atomic_load_n(&c->waiters, __ATOMIC_SEQ_CST) > 0)
      {
        pthread_mutex_lock(&c->mu);
        pthread_cond_broadcast(&c->idle);
        pthread_mutex_unlock(&c->mu);
      }
    }
  }
}

CpuLane *cpu_lane_create(int threads, const int *cores, uint32_t max_rows, uint32_t dim, uint32_t ff)
{
  if (threads < 1 || threads > CPU_LANE_THREADS_MAX || !max_rows || !dim || dim % QK || !ff || ff % QK ||
      !cpu_q8_ready())
    return NULL;
  CpuLane *c = calloc(1, sizeof *c);
  if (!c)
    return NULL;
  c->max_rows = max_rows, c->dim = dim, c->ff = ff, c->all_ok = true;
  const uint64_t rd = (uint64_t)max_rows * dim, rf = (uint64_t)max_rows * ff;
  if (rf > SIZE_MAX / sizeof(float))
    return free(c), NULL;
  c->q = malloc(rd), c->qh = malloc(rf);
  c->qd = malloc(rd / LANE_Q8_VALUES * sizeof(float)), c->qhd = malloc(rf / LANE_Q8_VALUES * sizeof(float));
  c->g = malloc(rf * sizeof(float)), c->u = malloc(rf * sizeof(float)), c->h = malloc(rf * sizeof(float));
  pthread_mutex_init(&c->mu, NULL), pthread_cond_init(&c->wake, NULL), pthread_cond_init(&c->idle, NULL);
  if (!c->q || !c->qh || !c->qd || !c->qhd || !c->g || !c->u || !c->h)
    return cpu_lane_destroy(c), NULL;
  for (int i = 0; i < threads; i++)
  {
    /* pinned before it starts: its attributes carry the CPU (a core past the set, or one the kernel refuses: none) */
    pthread_attr_t at;
    bool attr = false, ok = pthread_attr_init(&at) == 0;
    attr = ok;
    if (ok && cores)
    {
      cpu_set_t set;
      CPU_ZERO(&set);
      ok = cores[i] >= 0 && cores[i] < CPU_SETSIZE;
      if (ok)
        CPU_SET(cores[i], &set);
      ok = ok && pthread_attr_setaffinity_np(&at, sizeof set, &set) == 0;
    }
    Arg *a = ok ? malloc(sizeof *a) : NULL;
    if (a)
      *a = (Arg){c, i};
    ok = a && pthread_create(&c->th[i], &at, worker, a) == 0;
    if (attr)
      pthread_attr_destroy(&at);
    if (!ok)
      return free(a), cpu_lane_destroy(c), NULL;
    c->n = i + 1;
  }
  return c;
}

void cpu_lane_destroy(CpuLane *c)
{
  if (!c)
    return;
  cpu_lane_wait(c);
  pthread_mutex_lock(&c->mu);
  __atomic_store_n(&c->quit, true, __ATOMIC_RELEASE);
  pthread_cond_broadcast(&c->wake);
  pthread_mutex_unlock(&c->mu);
  for (int i = 0; i < c->n; i++)
    pthread_join(c->th[i], NULL);
  pthread_mutex_destroy(&c->mu), pthread_cond_destroy(&c->wake), pthread_cond_destroy(&c->idle);
  free(c->q), free(c->qh), free(c->qd), free(c->qhd), free(c->g), free(c->u), free(c->h);
  free(c);
}

static bool valid(const CpuLane *c, const CpuLaneJob *j, bool m5)
{
  if (!lane_q8_type(j->type_gu) || !lane_q8_type(j->type_down) || j->dim != c->dim || j->ff != c->ff || !j->x ||
      !j->scale || !j->e || !j->n_e || !j->y || !j->seq || !j->n_rows || j->n_rows > c->max_rows ||
      (m5 && !(j->lim > 0.0f)))
    return false;
  for (uint32_t k = 0; k < j->n_e; k++)
  {
    if ((!m5 && !j->e[k].gate) || !j->e[k].up || !j->e[k].down || !j->e[k].cnt || j->e[k].row0 > j->n_rows ||
        j->e[k].cnt > j->n_rows - j->e[k].row0)
      return false;
    const uint32_t a0 = j->e[k].row0, a1 = a0 + j->e[k].cnt;
    for (uint32_t m = 0; m < k; m++)
    {
      const uint32_t b0 = j->e[m].row0, b1 = b0 + j->e[m].cnt;
      if (a0 < b1 && b0 < a1)
        return false;
    }
  }
  return true;
}

static bool submit_impl(CpuLane *c, const CpuLaneJob *job, bool m5)
{
  if (!c || !job || !valid(c, job, m5))
    return false;
  if (__atomic_exchange_n(&c->busy, true, __ATOMIC_ACQ_REL))
    return false;
  uint32_t total_rows = 0;
  for (uint32_t k = 0; k < job->n_e; k++)
    total_rows += job->e[k].cnt;
  const bool pre_round = total_rows <= 16u && (uint64_t)total_rows * job->dim <= 16384ull;
  if (pre_round)
  {
    const uint32_t D = job->dim;
    for (uint32_t k = 0; k < job->n_e; k++)
      for (uint32_t t = 0; t < job->e[k].cnt; t++)
      {
        const uint32_t r = job->e[k].row0 + t;
        if (!cpu_q8_round(job->x + (uint64_t)r * D, 1, D, D, c->q + (uint64_t)r * D,
                          c->qd + (uint64_t)r * (D / LANE_Q8_VALUES)))
        {
          __atomic_store_n(&c->busy, false, __ATOMIC_SEQ_CST);
          if (__atomic_load_n(&c->waiters, __ATOMIC_SEQ_CST) > 0)
          {
            pthread_mutex_lock(&c->mu);
            pthread_cond_broadcast(&c->idle);
            pthread_mutex_unlock(&c->mu);
          }
          return false;
        }
      }
  }
  c->job = *job, c->job_m5 = m5, c->x_pre_rounded = pre_round;
  __atomic_store_n(&c->failed, false, __ATOMIC_RELAXED);
  __atomic_store_n(&c->left, c->n, __ATOMIC_RELEASE);
  __atomic_store_n(&c->gen, c->gen + 1, __ATOMIC_SEQ_CST);
  if (__atomic_load_n(&c->sleeping, __ATOMIC_SEQ_CST) > 0)
  {
    pthread_mutex_lock(&c->mu);
    pthread_cond_broadcast(&c->wake);
    pthread_mutex_unlock(&c->mu);
  }
  return true;
}

bool cpu_lane_submit(CpuLane *c, const CpuLaneJob *job) { return submit_impl(c, job, false); }
bool cpu_lane_submit_m5(CpuLane *c, const CpuLaneJob *job) { return submit_impl(c, job, true); }

bool cpu_lane_wait(CpuLane *c)
{
  if (!c)
    return false;
  for (int spin = 0; spin < 512 && __atomic_load_n(&c->busy, __ATOMIC_ACQUIRE); spin++)
    _mm_pause();
  if (__atomic_load_n(&c->busy, __ATOMIC_ACQUIRE))
  {
    pthread_mutex_lock(&c->mu);
    __atomic_fetch_add(&c->waiters, 1, __ATOMIC_SEQ_CST);
    while (__atomic_load_n(&c->busy, __ATOMIC_SEQ_CST))
      pthread_cond_wait(&c->idle, &c->mu);
    __atomic_fetch_sub(&c->waiters, 1, __ATOMIC_RELAXED);
    pthread_mutex_unlock(&c->mu);
  }
  const bool ok = c->all_ok;
  c->all_ok = true;
  return ok;
}

bool cpu_lane_pick_cores(int threads, int *cores)
{
  if (threads < 1 || threads > CPU_LANE_THREADS_MAX || !cores)
    return false;
  cpu_set_t mask;
  if (sched_getaffinity(0, sizeof mask, &mask) != 0)
    return false;
  int prim[CPU_SETSIZE], smt[CPU_SETSIZE];
  int n_prim = 0, n_smt = 0;
  for (int cpu = 0; cpu < CPU_SETSIZE; cpu++)
  {
    if (!CPU_ISSET(cpu, &mask))
      continue;
    int first_sib = cpu;
    char path[96];
    snprintf(path, sizeof path, "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", cpu);
    FILE *fp = fopen(path, "r");
    if (fp)
    {
      int v = cpu;
      if (fscanf(fp, "%d", &v) == 1 && v >= 0)
        first_sib = v;
      fclose(fp);
    }
    if (first_sib == cpu)
      prim[n_prim++] = cpu;
    else
      smt[n_smt++] = cpu;
  }
  if (n_prim + n_smt < threads)
    return false;
  /* When fewer workers than physical cores are requested, leave prim[0] free for CUDA/host submission */
  const int p_off = (threads < n_prim) ? 1 : 0;
  int out = 0;
  for (int i = p_off; i < n_prim && out < threads; i++)
    cores[out++] = prim[i];
  for (int i = 0; i < p_off && out < threads; i++)
    cores[out++] = prim[i];
  for (int i = 0; i < n_smt && out < threads; i++)
    cores[out++] = smt[i];
  return out == threads;
}
