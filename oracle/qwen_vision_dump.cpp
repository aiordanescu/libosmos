// qwen_vision_dump: llama.cpp's own forward of a prompt with images (mtmd, the model's mmproj), the reference q4x's
// image path is held to (DESIGN.md, "image input"). the prompt's text tokenized by the model's tokenizer with mtmd's
// media markers, each image encoded by mtmd (its rows dumped: the rows the engine is fed), every chunk decoded as
// mtmd_helper_eval_chunk_single does - each text token's logits kept - then n greedy tokens, each one's logits kept.
//
//   qwen_vision_dump <first shard> <mmproj> <case file> <out dir> <n>
//   case file: "image <path>" lines (in the prompt's order), then "prompt" and the prompt's text to the end, each
//              image at a "<__media__>"
//   out: ids.txt (the prompt's ids, an image's tokens its image pad's), images.txt ("<at> <rows> <t> <h> <w>" an
//        image, its rows img<k>.f32: [rows][n_embd] F32), pos.txt (each prompt token's t h w: llama.cpp's M-RoPE
//        positions), rows.txt (the prompt rows whose logits are kept: its text tokens'), gen.txt (the greedy tokens),
//        logits.f32 ([rows.txt's rows, then each greedy token's][n_vocab] F32: a greedy token's row the logits after it)
//   QWEN_VISION_KV=q8_0: the cache in Q8_0 (keys and values; flash attention), as osmos keeps it
//   QWEN_VISION_ROWS=<dir>: each image's rows <dir>/img<k>.f32 (another encoder's: osmos-vision's, transformers', of
//              the grid mtmd makes) in place of mtmd's - llama.cpp's forward on the rows the engine reads (the rows
//              written to out are those)
//
// build: g++ -std=c++17 -O2 oracle/qwen_vision_dump.cpp -I<llama.cpp>/include -I<llama.cpp>/ggml/include
//        -I<llama.cpp>/tools/mtmd -L<llama.cpp>/build-hip/bin -lmtmd -lllama -lggml -lggml-base
//        -Wl,-rpath,<llama.cpp>/build-hip/bin -o bin/qwen_vision_dump
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

static void die(const char* why) {
  std::fprintf(stderr, "qwen_vision_dump: %s\n", why);
  std::exit(1);
}

static llama_token token_of(const llama_vocab* v, const char* text) {
  llama_token t[4];
  const int n = llama_tokenize(v, text, (int32_t) std::strlen(text), t, 4, false, true);
  if (n != 1) die("the image pad not one token");
  return t[0];
}

int main(int argc, char** argv) {
  if (argc != 6) die("usage: qwen_vision_dump <first shard> <mmproj> <case file> <out dir> <n>");
  const std::string out = argv[4];
  const int n_gen = std::atoi(argv[5]);
  std::vector<std::string> images;
  std::string prompt;
  {
    // the prompt: the file after its "prompt" line, verbatim - its last newlines kept (a line-by-line join dropped
    // the final one: "</think>\n\n" read as "</think>\n", the first answer token's row then off the template's)
    std::ifstream f(argv[3], std::ios::binary);
    std::stringstream all;
    all << f.rdbuf();
    const std::string s = all.str();
    size_t at = 0;
    while (at < s.size()) {
      const size_t nl = s.find('\n', at);
      const std::string line = s.substr(at, nl == std::string::npos ? std::string::npos : nl - at);
      at = nl == std::string::npos ? s.size() : nl + 1;
      if (line == "prompt") {
        prompt = s.substr(at);
        break;
      }
      if (line.rfind("image ", 0) == 0) images.push_back(line.substr(6));
    }
    if (prompt.empty()) die("no prompt in the case file");
  }
  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = 999;
  llama_model* model = llama_model_load_from_file(argv[1], mp);
  if (!model) die("the model did not load");
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const int n_vocab = llama_vocab_n_tokens(vocab);
  llama_context_params cp = llama_context_default_params();
  cp.n_ctx = 16384, cp.n_batch = 4096, cp.n_ubatch = 4096;
  cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
  if (const char* kv = std::getenv("QWEN_VISION_KV"); kv && !std::strcmp(kv, "q8_0"))
    cp.type_k = GGML_TYPE_Q8_0, cp.type_v = GGML_TYPE_Q8_0;
  llama_context* lctx = llama_init_from_model(model, cp);
  if (!lctx) die("no context");
  mtmd_context_params mcp = mtmd_context_params_default();
  mcp.use_gpu = true, mcp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED, mcp.print_timings = false;
  mtmd_context* mctx = mtmd_init_from_file(argv[2], model, mcp);
  if (!mctx || !mtmd_decode_use_mrope(mctx)) die("the mmproj did not load, or its decoder takes no M-RoPE");
  std::vector<mtmd_bitmap*> bitmaps;
  for (const std::string& p : images) {
    mtmd_helper_bitmap_wrapper w = mtmd_helper_bitmap_init_from_file(mctx, p.c_str(), false, mtmd_helper_init_opt_default());
    if (!w.bitmap) die("an image did not decode");
    bitmaps.push_back(w.bitmap);
  }
  if (std::strcmp(mtmd_get_marker(mctx), "<__media__>")) die("mtmd's media marker not the case files' <__media__>");
  mtmd_input_text text = {prompt.c_str(), prompt.size(), false, true};
  mtmd_input_chunks* chunks = mtmd_input_chunks_init();
  if (mtmd_tokenize(mctx, chunks, &text, (const mtmd_bitmap**) bitmaps.data(), bitmaps.size()) != 0)
    die("mtmd_tokenize refused the prompt (markers not the images' count?)");

  const llama_token pad = token_of(vocab, "<|image_pad|>");
  std::vector<llama_token> ids;
  std::vector<int> rows;                    // the prompt rows whose logits are kept
  std::vector<std::vector<float>> logits;   // theirs, then each greedy token's
  std::vector<std::array<int, 3>> pos;      // each prompt token's (t, h, w)
  FILE* fimg = std::fopen((out + "/images.txt").c_str(), "w");
  llama_batch_ext* batch = llama_batch_ext_init(lctx);
  llama_pos n_past = 0;
  int n_img = 0;
  for (size_t c = 0; c < mtmd_input_chunks_size(chunks); c++) {
    const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks, c);
    if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
      size_t n = 0;
      const llama_token* t = mtmd_input_chunk_get_tokens_text(chunk, &n);
      for (size_t i0 = 0; i0 < n; i0 += cp.n_batch) {
        llama_batch_ext_clear(batch);
        std::vector<int> idx;
        for (size_t i = i0; i < n && i < i0 + cp.n_batch; i++) {
          const int k = llama_batch_ext_add_token(batch, 0, t[i]);
          if (k < 0) die("a text batch refused a token");
          const llama_pos p = n_past++;
          llama_batch_ext_set_pos(batch, k, &p);
          llama_batch_ext_set_output_logits(batch, k, true);
          idx.push_back(k);
          rows.push_back((int) ids.size()), ids.push_back(t[i]), pos.push_back({p, p, p});
        }
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) die("a text batch failed");
        for (int k : idx) {
          const float* l = llama_get_logits_ith(lctx, k);
          logits.emplace_back(l, l + n_vocab);
        }
      }
      continue;
    }
    const mtmd_image_tokens* it = mtmd_input_chunk_get_tokens_image(chunk);
    if (!it || mtmd_encode_chunk(mctx, chunk) != 0) die("an image did not encode");
    const size_t n = mtmd_image_tokens_get_n_tokens(it);
    const int embd = llama_model_n_embd_inp(model);
    const float* e = mtmd_get_output_embd(mctx);
    std::vector<float> given;  // QWEN_VISION_ROWS: another encoder's rows of this grid
    if (const char* rd = std::getenv("QWEN_VISION_ROWS")) {
      const std::string f = std::string(rd) + "/img" + std::to_string(n_img) + ".f32";
      std::ifstream in(f, std::ios::binary | std::ios::ate);
      if (!in || (size_t) in.tellg() != n * embd * sizeof(float)) die("QWEN_VISION_ROWS: an image's rows not its grid's");
      given.resize(n * embd);
      in.seekg(0).read((char*) given.data(), (std::streamsize) (given.size() * sizeof(float)));
      e = given.data();
    }
    std::vector<mtmd_decoder_pos> rel(n);
    mtmd_helper_image_get_decoder_pos(it, 0, rel.data());
    uint32_t gt = 0, gh = 0, gw = 0;
    for (const auto& r : rel) gt = std::max(gt, r.t + 1), gh = std::max(gh, r.y + 1), gw = std::max(gw, r.x + 1);
    for (size_t i = 0; i < n; i++)  // raster order (t, h, w): the grid the engine is told
      if (rel[i].t != i / (gh * gw) || rel[i].y != i / gw % gh || rel[i].x != i % gw) die("image rows not in raster order");
    if ((size_t) gt * gh * gw != n) die("an image's rows not its grid");
    char name[64];
    std::snprintf(name, sizeof name, "/img%d.f32", n_img++);
    FILE* fr = std::fopen((out + name).c_str(), "wb");
    if (!fr || std::fwrite(e, sizeof(float) * embd, n, fr) != n) die("an image's rows not written");
    std::fclose(fr);
    std::fprintf(fimg, "%zu %zu %u %u %u\n", ids.size(), n, gt, gh, gw);
    for (size_t i = 0; i < n; i++)
      ids.push_back(pad), pos.push_back({(int) (n_past + rel[i].t), (int) (n_past + rel[i].y), (int) (n_past + rel[i].x)});
    llama_pos next = n_past;
    if (mtmd_helper_decode_image_chunk(mctx, lctx, chunk, (float*) e, n_past, 0, cp.n_batch, &next, nullptr, nullptr) != 0)
      die("an image's rows did not decode");
    n_past = next;
  }
  std::fclose(fimg);
  std::vector<llama_token> gen;
  for (int g = 0; g < n_gen; g++) {
    const std::vector<float>& l = logits.back();
    const llama_token y = (llama_token) (std::max_element(l.begin(), l.end()) - l.begin());
    gen.push_back(y);
    if (llama_vocab_is_eog(vocab, y)) break;
    llama_batch_ext_clear(batch);
    const int k = llama_batch_ext_add_token(batch, 0, y);
    const llama_pos p = n_past++;
    llama_batch_ext_set_pos(batch, k, &p);
    llama_batch_ext_set_output_logits(batch, k, true);
    if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) die("a greedy step failed");
    const float* lo = llama_get_logits_ith(lctx, k);
    logits.emplace_back(lo, lo + n_vocab);
  }
  const auto list = [&](const char* file, const auto& v) {
    FILE* f = std::fopen((out + file).c_str(), "w");
    for (size_t i = 0; i < v.size(); i++) std::fprintf(f, "%s%d", i ? "," : "", (int) v[i]);
    std::fprintf(f, "\n");
    std::fclose(f);
  };
  list("/ids.txt", ids), list("/rows.txt", rows), list("/gen.txt", gen);
  FILE* fp = std::fopen((out + "/pos.txt").c_str(), "w");
  for (const auto& p : pos) std::fprintf(fp, "%d %d %d\n", p[0], p[1], p[2]);
  std::fclose(fp);
  FILE* fl = std::fopen((out + "/logits.f32").c_str(), "wb");
  for (const auto& l : logits) std::fwrite(l.data(), sizeof(float), l.size(), fl);
  std::fclose(fl);
  std::printf("ids %zu (images %d), rows %zu, greedy %zu, vocab %d\n", ids.size(), n_img, rows.size(), gen.size(),
              n_vocab);
  llama_batch_ext_free(batch);
  mtmd_input_chunks_free(chunks);
  for (mtmd_bitmap* b : bitmaps) mtmd_bitmap_free(b);
  mtmd_free(mctx);
  llama_free(lctx);
  llama_model_free(model);
  return 0;
}
