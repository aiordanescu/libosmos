#pragma once
#include "attention.h"
#include "ops.h"
#include "products.h"
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>
extern "C"
{
#include "osmos/gpu/ops.h"
#include "osmos/run/engine.h"
}

inline void ok(hipError_t e)
{
  if (e != hipSuccess)
    throw std::runtime_error(hipGetErrorString(e));
}
template <class T = float> T *alloc(size_t n)
{
  if (n > SIZE_MAX / sizeof(T))
    throw std::runtime_error("device allocation overflow");
  T *p;
  ok(hipMalloc(&p, n * sizeof(T)));
  ok(hipMemset(p, 0, n * sizeof(T)));
  return p;
}

// What a conversation leaves behind besides its tokens. Keys and values are held in whole spans (attention.h).
constexpr size_t state_size = size_t(mamba_blocks) * inner * state, history_size = size_t(mamba_blocks) * channels * (taps - 1);
constexpr size_t whole_spans(size_t positions) { return (positions + kSpan - 1) / kSpan * kSpan; }
struct Memory
{
  float *states = alloc(state_size), *history = alloc(history_size), *keys, *values;
  size_t stride; // floats a block's keys (or values) take
  explicit Memory(int cap) : stride(whole_spans(cap) * kv)
  {
    keys = alloc(attention_blocks * stride);
    values = alloc(attention_blocks * stride);
  }
  static size_t bytes(int cap)
  {
    return sizeof(float) * (state_size + history_size + 2 * attention_blocks * whole_spans(cap) * kv);
  }
  void copy(const Memory &from, size_t positions)
  {
    auto move = [](float *to, const float *source, size_t n)
    { ok(hipMemcpy(to, source, n * sizeof(float), hipMemcpyDeviceToDevice)); };
    move(states, from.states, state_size);
    move(history, from.history, history_size);
    for (int i = 0; i < attention_blocks; ++i)
    {
      move(keys + i * stride, from.keys + i * stride, whole_spans(positions) * kv);
      move(values + i * stride, from.values + i * stride, whole_spans(positions) * kv);
    }
  }
  void clear()
  {
    ok(hipMemset(states, 0, state_size * sizeof(float)));
    ok(hipMemset(history, 0, history_size * sizeof(float)));
  }
};

class Model
{
public:
  Memory memory;
  int pos = 0;
  float *last = alloc(hidden); // the last row read, before the output norm: what pick reads
  Model(const char *path, const Gguf *g, int cap) : memory(cap), shares(alloc(share_size(cap))) { load(path, g); }

  // Device bytes past the weights for copies conversations: refused before anything is allocated.
  static size_t bytes(int cap, int copies)
  {
    return copies * (Memory::bytes(cap) + hidden * sizeof(float)) + share_size(cap) * sizeof(float);
  }

  void forward(const int *tokens, int n)
  {
    ok(hipMemcpy(ids, tokens, n * sizeof(int), hipMemcpyHostToDevice));
    embed<<<dim3(hidden / 128, n), 128>>>(at("token_embd.weight"), ids, x);
    int m = 0, att = 0;
    for (int l = 0; schedule[l]; ++l)
    {
      prefix = "blk." + std::to_string(l) + ".";
      rms<<<n, 256>>>(x, floats("attn_norm.weight"), y, hidden, 1);
      if (schedule[l] == 'M')
        mamba(m++, n);
      else if (schedule[l] == 'E')
        moe(n);
      else
        attend(att++, n);
    }
    prefix.clear();
    ok(hipMemcpy(last, x + size_t(n - 1) * hidden, hidden * sizeof(float), hipMemcpyDeviceToDevice));
    pos += n;
    ok(hipGetLastError());
  }

  // The token after the last row: greedy at temperature 0, else drawn as osmos-serve draws it.
  int pick(const OsmosSampling &s)
  {
    rms<<<1, 256>>>(last, floats("output_norm.weight"), y, hidden, 1);
    dense("output.weight", y, logits, hidden, vocab, 1);
    const float u = s.temperature > 0 ? ops_draw_uniform(s.seed, pos) : 0;
    const bool drawn = s.temperature > 0 ? ops_sample_batch(logits, vocab, 1, vocab, s.temperature, s.top_p, s.top_k,
                                                            s.min_p, &u, picked, scratch, nullptr)
                                         : ops_argmax(logits, vocab, 1, vocab, picked, scratch, nullptr);
    int id = -1;
    ok(hipMemcpy(&id, picked, sizeof id, hipMemcpyDeviceToHost));
    if (!drawn || id < 0 || id >= vocab)
      throw std::runtime_error("no token to pick: logits not finite");
    return id;
  }
  std::vector<float> read_logits() const
  {
    std::vector<float> host(vocab);
    ok(hipMemcpy(host.data(), logits, vocab * sizeof(float), hipMemcpyDeviceToHost));
    return host;
  }

private:
  static size_t share_size(int cap) { return whole_spans(cap) / kSpan * heads_q * kShare; }
  std::unordered_map<std::string, byte_t *> weights;
  std::string prefix;
  int *ids = alloc<int>(max_chunk), *index = alloc<int>(max_chunk * active), *picked = alloc<int>(1);
  float *x = alloc(max_chunk * hidden), *y = alloc(max_chunk * hidden), *a = alloc(max_chunk * active * width),
        *b = alloc(max_chunk * active * hidden), *mixed = alloc(max_chunk * inner), *shared = alloc(max_chunk * shared_width),
        *scores = alloc(max_chunk * experts), *coef = alloc(max_chunk * active), *rows = alloc(max_chunk * kv),
        *logits = alloc(vocab), *shares;
  Routes *routes = alloc<Routes>(1);
  void *scratch = alloc<byte_t>(std::max(ops_argmax_scratch(1), ops_sample_scratch(1)));

  byte_t *at(const char *key) const { return weights.at(prefix + key); }
  float *floats(const char *key) const { return (float *)at(key); }

  void load(const char *path, const Gguf *g)
  {
    FILE *file = fopen(path, "rb");
    if (!file)
      throw std::runtime_error("cannot open weights");
    std::vector<byte_t> buf(16 << 20);
    for (size_t i = 0; i < g->n_tensors; ++i)
    {
      const auto &t = g->tensors[i];
      byte_t *p = weights[t.name] = alloc<byte_t>(t.bytes);
      if (fseeko(file, t.offset, SEEK_SET))
        throw std::runtime_error(t.name);
      for (size_t j = 0; j < t.bytes; j += buf.size())
      {
        const size_t n = std::min(buf.size(), size_t(t.bytes - j));
        if (fread(buf.data(), 1, n, file) != n)
          throw std::runtime_error(t.name);
        ok(hipMemcpy(p + j, buf.data(), n, hipMemcpyHostToDevice));
      }
    }
    fclose(file);
  }

  void dense(const char *key, const float *from, float *to, int cols, int out, int n, bool add = false, bool relu = false)
  {
    if (n > 1)
      dense_rows<kTile><<<dim3(out / kBlockRows, (n + kTile - 1) / kTile), kBlock>>>(at(key), from, to, cols, out, n, add, relu);
    else
      dense_rows<1><<<out / kBlockRows, kBlock>>>(at(key), from, to, cols, out, n, add, relu);
  }
  void mamba(int m, int n)
  {
    dense("ssm_in.weight", y, a, hidden, projection, n);
    conv<<<channels / 128, 128>>>(a, memory.history + size_t(m) * channels * (taps - 1), floats("ssm_conv1d.weight"),
                                  floats("ssm_conv1d.bias"), b, n);
    scan<<<inner / 4, 128>>>(a, b, memory.states + size_t(m) * inner * state, floats("ssm_a"), floats("ssm_d"),
                             floats("ssm_dt.bias"), mixed, n);
    rms<<<n * groups, 256>>>(mixed, floats("ssm_norm.weight"), b, inner / groups, groups);
    dense("ssm_out.weight", b, x, inner, hidden, n, true);
  }
  void moe(int n)
  {
    gate<<<dim3(experts / 4, n), 128>>>(floats("ffn_gate_inp.weight"), y, scores);
    select_routes<<<n, 32>>>(scores, floats("exp_probs_b.bias"), index, coef);
    group_routes<<<1, experts>>>(index, routes, n);
    expert_rows<false><<<dim3(width / kBlockRows, experts), kBlock>>>(at("ffn_up_exps.weight"), y, a, routes);
    expert_rows<true><<<dim3(hidden / kBlockRows, experts), kBlock>>>(at("ffn_down_exps.weight"), a, b, routes);
    dense("ffn_up_shexp.weight", y, shared, hidden, shared_width, n, false, true);
    dense("ffn_down_shexp.weight", shared, x, shared_width, hidden, n, true);
    mix<<<dim3(hidden / 128, n), 128>>>(x, b, coef);
  }
  void attend(int i, int n)
  {
    float *k = memory.keys + i * memory.stride, *v = memory.values + i * memory.stride;
    dense("attn_q.weight", y, a, hidden, inner, n);
    dense("attn_k.weight", y, rows, hidden, kv, n);
    dense("attn_v.weight", y, v + size_t(pos) * kv, hidden, kv, n);
    store_keys<<<dim3(kv / 128, n), 128>>>(rows, k, pos);
    if (n > 1)
      prompt_attention<<<dim3(heads_q, (n + kQueryRows - 1) / kQueryRows), 32 * kQueryRows / kQueries>>>(a, k, v, b, pos, n);
    else
    {
      one_shares<<<dim3(kv / head_dim, pos / kSpan + 1), 512>>>(a, k, v, shares, pos);
      one_join<<<heads_q, 32>>>(shares, b, pos);
    }
    dense("attn_output.weight", b, x, inner, hidden, n, true);
  }
};
