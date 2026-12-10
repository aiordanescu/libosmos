// q8_experts (include/osmos/gpu/q8.h): a family's routed experts through the int8 lane at a decode - x rounded, gate
// and up and the activation, h rounded, down
#include "q8_launch.h"

extern "C" {
#include "osmos/gpu/mv.h"
#include "osmos/gpu/ops.h"
#include "osmos/gpu/q8.h"
}

extern "C" bool q8_experts_round_fused(uint32_t gate_type, uint32_t up_type, uint32_t d, uint32_t ff, int act) {
  return gate_type == up_type && LANE_Q8_LANES(d) == 16 && ff && !(ff % LANE_Q8_VALUES) &&
         (gate_type == quant::kQ8_0 ||  // (Q8_0 either activation; the rest the lane's alone)
          (act == Q8_ACT_LANE &&
           (gate_type == quant::kQ4_K || gate_type == quant::kIQ3_S || gate_type == quant::kIQ3_XXS ||
            gate_type == quant::kIQ2_S || gate_type == quant::kIQ2_XXS || gate_type == quant::kIQ2_XS ||
            gate_type == quant::kIQ1_M)));
}

static bool iq_round_fused(const Q8Experts* e, int act) {
  return e->max_cnt <= 2 && act == q8::kActLane && e->gate_type == e->up_type &&
         (e->gate_type == quant::kIQ1_M || e->gate_type == quant::kIQ2_XXS || e->gate_type == quant::kIQ2_XS) &&
         LANE_Q8_LANES(e->d) == 32 && e->ff && !(e->ff % LANE_Q8_VALUES);
}

extern "C" bool q8_experts(const Q8Experts* e, void* stream) {
  const hipStream_t s = (hipStream_t) stream;
  if (!e || !e->n || !e->max_cnt || e->max_cnt > Q8_MAX_TOKENS) return false;
  const bool fused = e->gate_type == e->up_type;
  const int act = e->act == Q8_ACT_INK2 ? q8::kActInk2 : q8::kActLane;
  const bool fuse_round = q8_experts_round_fused(e->gate_type, e->up_type, e->d, e->ff, e->act) || iq_round_fused(e, act);
  if (!q8_takes(e->gate_type) || !q8_takes(e->up_type) || !q8_takes(e->down_type) || (!e->h && !fuse_round) ||
      !e->hq || !e->hqd || !e->h_rows || !e->y || (e->act != Q8_ACT_LANE && e->act != Q8_ACT_INK2) ||
      (!fused && (act != q8::kActLane || !e->ga || !e->up || !e->scale || e->win)))
    return false;
  const q8::ActArgs args = {e->scale, e->win, e->lim, e->sg, e->su, e->gcap, e->ucap};
  bool ok = !e->x || q8_round(e->x, e->x_rows, e->d, e->d, e->xq, e->xqd, stream);
  // each role over the table: a run of one host count a launch, or every count at once (exact)
  const auto each = [&](auto role) {
    if (!e->h_cnt) return role(0u, e->n, e->max_cnt, true);
    bool r = true;
    for (uint32_t a = 0, z; r && a < e->n; a = z) {
      for (z = a + 1; z < e->n && e->h_cnt[z] == e->h_cnt[a];) z++;
      if (e->h_cnt[a] > 0) r = role(a, z - a, (uint32_t) e->h_cnt[a], false);
    }
    return r;
  };
  if (fused)
    ok = ok && each([&](uint32_t a, uint32_t n, uint32_t c, bool exact) {
           const q8::GateUp g = {e->wg + a, e->wu + a, e->cnt + a, e->xrow + a, e->xin,
                                 n,         e->ff,     e->d,       e->xq,       e->xqd,
                                 act,       args,      fuse_round ? nullptr : e->h, e->ff,
                                 fuse_round ? e->hq : nullptr,     fuse_round ? e->hqd : nullptr};
           return q8::gate_up(e->gate_type, g, c, exact, e->by_count, exact ? e->max_entries : 0u, s);
         });
  else
    ok = ok &&
         each([&](uint32_t a, uint32_t n, uint32_t c, bool exact) {
           const uint32_t cap = exact ? e->max_entries : 0u;
           return q8::group(e->gate_type, e->wg + a, e->cnt + a, e->xrow + a, e->xin, n, c, e->ff, e->d, e->xq,
                            e->xqd, e->ga, e->ff, exact, e->by_count, cap, s) &&
                  q8::group(e->up_type, e->wu + a, e->cnt + a, e->xrow + a, e->xin, n, c, e->ff, e->d, e->xq,
                            e->xqd, e->up, e->ff, exact, e->by_count, cap, s);
         }) &&
         ops_swiglu_lane(e->ga, e->up, e->ff, e->lim, e->scale, e->h_rows, e->h, stream);
  if (!fuse_round)
    ok = ok && (fused && e->h_cnt
                    ? q8::round_entries(e->h, e->xrow, e->cnt, e->n, e->max_cnt, e->ff, e->ff, e->hq, e->hqd, s)
                    : q8_round(e->h, e->h_rows, e->ff, e->ff, e->hq, e->hqd, stream));
  return ok && each([&](uint32_t a, uint32_t n, uint32_t c, bool exact) {
           return q8::group(e->down_type, e->wd + a, e->cnt + a, e->xrow + a, NULL, n, c, e->d, e->ff, e->hq, e->hqd,
                            e->y, e->d, exact, e->by_count, exact ? e->max_entries : 0u, s);
         });
}
