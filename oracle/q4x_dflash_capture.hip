// q4x_dflash_capture: the target's taps for oracle/q4x_dflash.py (DFlash2's reference): a prompt's greedy continuation
// decoded, then one batch over prompt + continuation with the probe keeping each of layers 5, 15, 25, 35, 45's output
// (l_last) averaged over its hc streams - [token][5][2560] f32 to <out>.feat - and the ids to <out>.ids; the batch's
// argmax checked against the decoded tokens. run with the int8 decode off (OSMOS_Q8=0), as the test does:
//
//   hipcc -O2 -Iinclude -Ikernels --offload-arch=gfx1151 oracle/q4x_dflash_capture.hip -Llib -losmos_hip -losmos \
//         -lhsa-runtime64 -Wl,-rpath,/opt/rocm/lib -o q4x_dflash_capture
//   OSMOS_Q8=0 q4x_dflash_capture <Qwen first shard> <ids file: the prompt's, comma-separated> <P> <G> <out prefix>
//
// dflash2-chat: ~/osmos-oracle/dflash2-chat's own ids.txt as the prompt (its first P = 43), G = 320.
// another drafter's taps: CAPTURE_LAYERS its layers (comma-separated, at most 8; Qwen4-35B-A3B's DFlash2:
// 19,23,27,31,35), the width the model's - [token][n][D]. the feature is the hc streams' mean (Q4X_DF_FEATURE_MEAN).
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
extern "C" {
#include "osmos/err.h"
#include "osmos/model/gguf.h"
#include "osmos/q4x/forward.h"
#include "osmos/q4x/weights.h"
}
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #x); std::exit(1); } } while (0)
static int kLayers[8] = {5, 15, 25, 35, 45};  // CAPTURE_SHIFT: each moved by it (-1: the layers' inputs)
static int kN = 5;                             // CAPTURE_LAYERS: another list
struct Cap { std::vector<float> feat; uint32_t n, hc, D; };
static void probe(const char* step, int layer, int, void* raw, uint64_t n, bool, void* arg) {
  float* dev = (float*) raw;
  Cap* c = (Cap*) arg;
  if (std::strcmp(step, "l_last")) return;
  int k = -1;
  for (int i = 0; i < kN; i++) if (kLayers[i] == layer) k = i;
  if (k < 0) return;
  std::vector<float> h(n);
  CHECK(hipMemcpy(h.data(), dev, n * 4, hipMemcpyDeviceToHost) == hipSuccess);
  CHECK(n == (uint64_t) c->n * c->hc * c->D);
  for (uint32_t t = 0; t < c->n; t++)
    for (uint32_t d = 0; d < c->D; d++) {
      double s = 0;
      for (uint32_t q = 0; q < c->hc; q++) s += h[((uint64_t) t * c->hc + q) * c->D + d];
      c->feat[((uint64_t) t * kN + k) * c->D + d] = (float) (s / c->hc);
    }
}
int main(int argc, char** argv) {
  CHECK(argc == 6);  // model ids.txt P G out-prefix
  if (const char* ls = std::getenv("CAPTURE_LAYERS")) {
    kN = 0;
    for (const char* p = ls; *p && kN < 8; p = std::strchr(p, ',') ? std::strchr(p, ',') + 1 : p + std::strlen(p))
      kLayers[kN++] = std::atoi(p);
  }
  if (const char* sh = std::getenv("CAPTURE_SHIFT"))
    for (int& l : kLayers) l += std::atoi(sh);
  const uint32_t P = atoi(argv[3]), G = atoi(argv[4]), N = P + G;
  std::vector<int32_t> ids;
  FILE* fp = std::fopen(argv[2], "r");
  for (int32_t x; fp && ids.size() < P && std::fscanf(fp, "%d,", &x) == 1;) ids.push_back(x);
  CHECK(ids.size() == P);
  char gerr[OSMOS_ERR] = "", werr[OSMOS_ERR] = "", err[OSMOS_ERR] = "";
  Gguf* g = gguf_create(argv[1], gerr);
  CHECK(g);
  Q4xWeights* w = q4x_weights_create(g, nullptr, werr);
  CHECK(w);
  Q4xForward* f = q4x_forward_create(w, nullptr, 4096, 2048, err);
  if (!f) std::fprintf(stderr, "%s\n", err);
  CHECK(f);
  Q4xSeq* s = q4x_seq_create(f, err);
  CHECK(s && q4x_batch(f, s, ids.data(), P, 0, err));
  int32_t t;
  CHECK(q4x_greedy(f, P - 1, 1, &t, err));
  for (uint32_t i = 0; i < G; i++) {
    ids.push_back(t);
    CHECK(q4x_batch(f, s, &t, 1, 0, err) && q4x_greedy(f, 0, 1, &t, err));
  }
  ids.push_back(t);  // the token after the last: the last position's pick
  q4x_seq_destroy(s);
  Cap c{std::vector<float>((uint64_t) N * kN * w->geo.n_embd), N, (uint32_t) w->geo.hc, (uint32_t) w->geo.n_embd};
  Q4xSeq* s2 = q4x_seq_create(f, err);
  q4x_forward_probe(f, probe, &c);
  CHECK(s2 && q4x_batch(f, s2, ids.data(), N, 0, err));
  q4x_forward_probe(f, nullptr, nullptr);
  std::vector<int32_t> pick(N);
  CHECK(q4x_greedy(f, 0, N, pick.data(), err));
  uint32_t same = 0;
  for (uint32_t i = P - 1; i < N; i++) same += pick[i] == ids[i + 1];
  std::printf("capture: %u tokens (%u prompt, %u decoded); the batch's picks the decode's at %u of %u\n", N, P, G, same, G + 1);
  std::string pre = argv[5];
  FILE* fo = std::fopen((pre + ".feat").c_str(), "wb");
  CHECK(fo && std::fwrite(c.feat.data(), 4, c.feat.size(), fo) == c.feat.size());
  std::fclose(fo);
  FILE* fi = std::fopen((pre + ".ids").c_str(), "w");
  for (size_t i = 0; i < ids.size(); i++) std::fprintf(fi, "%d%s", ids[i], i + 1 < ids.size() ? "," : "\n");
  std::fclose(fi);
  return 0;
}
