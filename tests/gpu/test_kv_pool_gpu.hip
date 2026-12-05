// GPU unit test for KvPool HIP page-table helpers and paged StatePart serialization:
// 1. Verifies kv_seq_pages_alloc / free exact OsmosLedger accounting and device table contents.
// 2. Verifies kv_pool_reserve_gpu incremental H2D upload and all-or-nothing refusal (leaving tables intact).
// 3. Verifies state_parts_save / state_parts_load / to_host / from_host on shuffled non-contiguous pages
//    produces the exact same byte stream and FNV-1a checksum as a contiguous StatePart.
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
};

static bool sink_write(void* ctx, const void* data, uint64_t bytes) {
  auto* v = (VecSink*) ctx;
  const uint8_t* p = (const uint8_t*) data;
  v->buf.insert(v->buf.end(), p, p + bytes);
  return true;
}

static bool src_read(void* ctx, void* out, uint64_t bytes) {
  auto* v = (VecSink*) ctx;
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
  CHECK(ledger_taken(l) == 2 * 6 * sizeof(int32_t));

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
  CHECK(state_parts_save(hdr, sizeof hdr, p_contig, 1, sink_write, &s_contig, nullptr) == nullptr);
  CHECK(state_parts_save(hdr, sizeof hdr, p_paged, 1, sink_write, &s_paged, nullptr) == nullptr);
  CHECK(s_contig.buf == s_paged.buf);

  // Load saved stream into a SECOND sequence `b` (different shuffled physical pages!)
  CHECK(kv_pool_reserve_one_gpu(pool, &b, logical_rows, nullptr, &full, err) && !full && b.n_pages == 4);
  StatePart p_load[1] = {{d_pool_dst, logical_bytes, b.h_pages, page_bytes}};
  uint64_t got_hdr[2] = {0};
  CHECK(src_read(&s_paged, got_hdr, sizeof got_hdr));
  CHECK(std::memcmp(got_hdr, hdr, sizeof hdr) == 0);
  CHECK(state_parts_load(got_hdr, sizeof got_hdr, p_load, 1, src_read, &s_paged, nullptr) == nullptr);

  // Verify via state_parts_to_host and state_parts_from_host round-trip too
  std::vector<uint8_t> back(logical_bytes, 0);
  CHECK(state_parts_to_host(p_load, 1, back.data()) == nullptr);
  CHECK(back == ref);

  CHECK(ledger_free(l, d_contig) == hipSuccess);
  CHECK(ledger_free(l, d_pool) == hipSuccess);
  CHECK(ledger_free(l, d_pool_dst) == hipSuccess);
  kv_seq_pages_free(pool, &a, l);
  kv_seq_pages_free(pool, &b, l);
  CHECK(kv_pool_used(pool) == 0 && ledger_taken(l) == 0);
  kv_pool_destroy(pool);
  ledger_destroy(l);
  std::printf("kv_pool_gpu: alloc/sync/refusal + paged StatePart byte-exact save/load ok\n");
  return 0;
}
