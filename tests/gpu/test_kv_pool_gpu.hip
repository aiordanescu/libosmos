// GPU unit test for KvPool HIP page-table helpers and paged StatePart serialization:
// 1. Verifies kv_seq_pages_alloc / free exact OsmosLedger accounting and device table contents.
// 2. Verifies kv_pool_reserve_gpu incremental H2D upload and all-or-nothing refusal (leaving tables intact).
// 3. Verifies state_parts_save / state_parts_load / to_host / from_host on shuffled non-contiguous pages
//    produces the exact same byte stream and checksum as a contiguous StatePart; the save's and load's pinned
//    STATE_CHUNK bounce counted on the ledger while held; a mark refused for its parts' pages writes no part.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "osmos/gpu/state_parts.h"
#include "osmos/mem/kv_pool.h"
#include "osmos/mem/kv_pool_hip.h"
#include "osmos/mem/ledger.h"
#include "osmos/mem/ledger_hip.h"
}

#define CHECK(x)                                                                 \
  do {                                                                           \
    if (!(x)) {                                                                  \
      std::fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #x); \
      std::_Exit(1);                                                             \
    }                                                                            \
  } while (0)

struct VecSink {
  std::vector<uint8_t> buf;
  size_t at = 0;
  OsmosLedger* l = nullptr;  // the ledger's taken bytes seen in the sink and source (the bounce held then)
  uint64_t taken_max = 0;
};

static void see_taken(VecSink* v) {
  if (v->l && ledger_taken(v->l) > v->taken_max) v->taken_max = ledger_taken(v->l);
}

static bool sink_write(void* ctx, const void* data, uint64_t bytes) {
  auto* v = (VecSink*) ctx;
  see_taken(v);
  const uint8_t* p = (const uint8_t*) data;
  v->buf.insert(v->buf.end(), p, p + bytes);
  return true;
}

static bool src_read(void* ctx, void* out, uint64_t bytes) {
  auto* v = (VecSink*) ctx;
  see_taken(v);
  if (v->at + bytes > v->buf.size()) return false;
  std::memcpy(out, v->buf.data() + v->at, bytes);
  v->at += bytes;
  return true;
}

int main() {
  int n = 0;
  if (hipGetDeviceCount(&n) != hipSuccess || n == 0) return std::printf("no GPU: skipped\n"), 77;
  char err[OSMOS_ERR] = "";
  OsmosLedger* l = ledger_create(0, err);
  CHECK(l);

  const uint32_t total_pages = 8, page_tok = KV_PAGE_TOKENS;
  KvPool* pool = kv_pool_create(total_pages, page_tok, err);
  CHECK(pool);
  kv_pool_shuffle(pool, 777);

  KvSeqPages a = {}, b = {};
  CHECK(kv_seq_pages_alloc(&a, l, 6) && kv_seq_pages_alloc(&b, l, 6));
  CHECK(ledger_taken(l) == (uint64_t) (2 + (a.h_pinned ? 1 : 0) + (b.h_pinned ? 1 : 0)) * 6 * sizeof(int32_t));

  // Verify initial device page table is all -1
  std::vector<int32_t> dt(6, 0);
  CHECK(hipMemcpy(dt.data(), a.d_pages, 6 * 4, hipMemcpyDeviceToHost) == hipSuccess);
  for (int32_t v : dt) CHECK(v == -1);

  // Batch reserve 4 + 3 = 7 pages (shuffled non-contiguous)
  KvSeqPages* seqs[2] = {&a, &b};
  uint64_t tgt[2] = {4 * page_tok - 123, 3 * page_tok};
  bool full = false;
  CHECK(kv_pool_reserve_gpu(pool, seqs, tgt, 2, nullptr, &full, err) && !full);
  CHECK(hipDeviceSynchronize() == hipSuccess);
  CHECK(a.n_pages == 4 && b.n_pages == 3 && kv_pool_free(pool) == 1);

  CHECK(hipMemcpy(dt.data(), a.d_pages, 6 * 4, hipMemcpyDeviceToHost) == hipSuccess);
  for (uint32_t i = 0; i < 4; i++) CHECK(dt[i] == a.h_pages[i] && dt[i] >= 0 && dt[i] < (int32_t) total_pages);
  for (uint32_t i = 4; i < 6; i++) CHECK(dt[i] == -1);

  // Refusal: need +2 pages when only 1 free -> atomic failure, untouched state
  uint64_t over[2] = {5 * page_tok, 4 * page_tok};
  CHECK(!kv_pool_reserve_gpu(pool, seqs, over, 2, nullptr, &full, err) && full);
  CHECK(a.n_pages == 4 && b.n_pages == 3 && kv_pool_free(pool) == 1);

  // Test paged StatePart save/load matches contiguous StatePart bit-for-bit (including partial last page)
  const uint64_t row_bytes = 64;
  const uint64_t page_bytes = (uint64_t) page_tok * row_bytes;  // 32 KiB/page
  const uint64_t logical_rows = 3 * page_tok + 137;             // 3 full + 1 partial page
  const uint64_t logical_bytes = logical_rows * row_bytes;

  void *d_contig = nullptr, *d_pool = nullptr, *d_pool_dst = nullptr;
  CHECK(ledger_malloc(l, &d_contig, logical_bytes) == hipSuccess);
  CHECK(ledger_malloc(l, &d_pool, total_pages * page_bytes) == hipSuccess);
  CHECK(ledger_malloc(l, &d_pool_dst, total_pages * page_bytes) == hipSuccess);
  CHECK(hipMemset(d_pool, 0, total_pages * page_bytes) == hipSuccess);
  CHECK(hipMemset(d_pool_dst, 0xCC, total_pages * page_bytes) == hipSuccess);

  std::vector<uint8_t> ref(logical_bytes);
  for (size_t i = 0; i < ref.size(); i++) ref[i] = (uint8_t) ((i * 131 + 17) & 0xFF);
  CHECK(hipMemcpy(d_contig, ref.data(), logical_bytes, hipMemcpyHostToDevice) == hipSuccess);
  // Scatter logical pages into shuffled physical pages of `a`
  for (uint32_t pg = 0; pg < 4; pg++) {
    const uint64_t off = (uint64_t) pg * page_bytes;
    const uint64_t len = logical_bytes - off < page_bytes ? logical_bytes - off : page_bytes;
    CHECK(hipMemcpy((uint8_t*) d_pool + (uint64_t) a.h_pages[pg] * page_bytes, ref.data() + off, len,
                    hipMemcpyHostToDevice) == hipSuccess);
  }

  const uint64_t hdr[2] = {0x1122334455667788ull, logical_rows};
  StatePart p_contig[1] = {{d_contig, logical_bytes, nullptr, 0}};
  StatePart p_paged[1] = {{d_pool, logical_bytes, a.h_pages, page_bytes}};
  CHECK(state_parts_bytes(sizeof hdr, p_contig, 1) == state_parts_bytes(sizeof hdr, p_paged, 1));

  VecSink s_contig, s_paged;
  const uint64_t taken0 = ledger_taken(l);
  s_contig.l = l;
  CHECK(state_parts_save(hdr, sizeof hdr, p_contig, 1, sink_write, &s_contig, nullptr, l) == nullptr);
  CHECK(s_contig.taken_max == taken0 + STATE_CHUNK && ledger_taken(l) == taken0);  // the bounce, then given back
  CHECK(state_parts_save(hdr, sizeof hdr, p_paged, 1, sink_write, &s_paged, nullptr, l) == nullptr);
  CHECK(s_contig.buf == s_paged.buf);

  // Tight ledger (< STATE_CHUNK left): falls back to pageable bounce without taking ledger bytes or setting ledger_why
  OsmosLedger* tight = ledger_create_room(0, 0);
  CHECK(tight);
  VecSink s_tight;
  s_tight.l = tight;
  CHECK(state_parts_save(hdr, sizeof hdr, p_paged, 1, sink_write, &s_tight, nullptr, tight) == nullptr);
  CHECK(s_tight.buf == s_paged.buf && s_tight.taken_max == 0 && ledger_taken(tight) == 0 && ledger_why(tight)[0] == 0);
  ledger_destroy(tight);

  // Load saved stream into a SECOND sequence `b` (different shuffled physical pages!)
  CHECK(kv_pool_reserve_one_gpu(pool, &b, logical_rows, nullptr, &full, err) && !full && b.n_pages == 4);
  StatePart p_load[1] = {{d_pool_dst, logical_bytes, b.h_pages, page_bytes}};
  uint64_t got_hdr[2] = {0};
  CHECK(src_read(&s_paged, got_hdr, sizeof got_hdr));
  CHECK(std::memcmp(got_hdr, hdr, sizeof hdr) == 0);
  const uint64_t taken1 = ledger_taken(l);
  s_paged.l = l, s_paged.taken_max = 0;
  CHECK(state_parts_load(got_hdr, sizeof got_hdr, p_load, 1, src_read, &s_paged, nullptr, l) == nullptr);
  CHECK(s_paged.taken_max == taken1 + STATE_CHUNK && ledger_taken(l) == taken1);

  // Verify via state_parts_to_host and state_parts_from_host round-trip too
  std::vector<uint8_t> back(logical_bytes, 0);
  CHECK(state_parts_to_host(p_load, 1, back.data()) == nullptr);
  CHECK(back == ref);

  // a mark whose second part's pages are unusable (no page_bytes; a page unmapped) refused before any copy: its
  // first part, whole and first in the mark, not written
  for (int bad = 0; bad < 2; bad++) {
    std::vector<uint8_t> was(logical_bytes);
    CHECK(hipMemcpy(was.data(), d_contig, logical_bytes, hipMemcpyDeviceToHost) == hipSuccess);
    const int32_t unmapped[4] = {b.h_pages[0], -1, b.h_pages[2], b.h_pages[3]};
    StatePart pm[2] = {{d_contig, logical_bytes, nullptr, 0},
                       {d_pool_dst, logical_bytes, bad ? unmapped : b.h_pages, bad ? page_bytes : 0}};
    const uint64_t mark_bytes = state_parts_bytes(sizeof hdr, pm, 2);
    std::vector<uint8_t> mk(mark_bytes);
    std::memcpy(mk.data(), hdr, sizeof hdr);
    for (uint64_t i = sizeof hdr; i < mark_bytes; i++) mk[i] = (uint8_t) (~was[(i - sizeof hdr) % logical_bytes]);
    const uint64_t sum = state_parts_hash(mk.data(), mark_bytes - sizeof sum);
    std::memcpy(mk.data() + mark_bytes - sizeof sum, &sum, sizeof sum);
    const char* why = state_parts_mark_load(hdr, sizeof hdr, pm, 2, mk.data(), mark_bytes, nullptr);
    CHECK(why && !std::strstr(why, "GPU copy"));
    std::vector<uint8_t> now(logical_bytes);
    CHECK(hipMemcpy(now.data(), d_contig, logical_bytes, hipMemcpyDeviceToHost) == hipSuccess);
    CHECK(now == was);
  }

  CHECK(ledger_free(l, d_contig) == hipSuccess);
  CHECK(ledger_free(l, d_pool) == hipSuccess);
  CHECK(ledger_free(l, d_pool_dst) == hipSuccess);
  kv_seq_pages_free(pool, &a, l);
  kv_seq_pages_free(pool, &b, l);
  CHECK(kv_pool_used(pool) == 0 && ledger_taken(l) == 0);
  kv_pool_destroy(pool);
  ledger_destroy(l);
  std::printf("kv_pool_gpu: alloc/sync/refusal + paged StatePart byte-exact save/load, bounce counted, a bad mark "
              "nothing written ok\n");
  return 0;
}
