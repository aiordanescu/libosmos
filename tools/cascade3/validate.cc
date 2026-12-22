#include "cascade.h"
#include <cstring>
#include <stdexcept>

void validate(const Gguf *g)
{
  if (!gguf_arch(g) || strcmp(gguf_arch(g), "nemotron_h_moe") || g->n_files != 1)
    throw std::runtime_error("expected single-file nemotron_h_moe");
  auto check = [&](std::string key, int expected)
  {
    int64_t n;
    if (!gguf_int(gguf_kv(g, ("nemotron_h_moe." + key).c_str()), 0, &n) || n != expected)
      throw std::runtime_error("unexpected " + key);
  };
  check("block_count", sizeof(schedule) - 1);
  check("embedding_length", hidden);
  check("attention.head_count", inner / head_dim);
  check("attention.key_length", head_dim);
  check("attention.value_length", head_dim);
  auto layout = gguf_kv(g, "nemotron_h_moe.attention.head_count_kv");
  if (!layout || layout->type != GGUF_ARRAY || layout->n != sizeof(schedule) - 1)
    throw std::runtime_error("expected per-block KV head counts");
  for (size_t i = 0; i < layout->n; ++i)
  {
    int64_t count;
    if (!gguf_int(layout, i, &count) || count != (schedule[i] == '*' ? kv / head_dim : 0))
      throw std::runtime_error("unexpected KV layout");
  }
  auto eps = gguf_kv(g, "nemotron_h_moe.attention.layer_norm_rms_epsilon");
  if (!eps || eps->type != GGUF_FLOAT32 || eps->v.f != 1e-5f)
    throw std::runtime_error("unexpected RMS epsilon");
  auto pre = gguf_kv(g, "tokenizer.ggml.pre");
  int64_t eos;
  if (!pre || pre->type != GGUF_STRING || strcmp(pre->v.s, "tekken") ||
      !gguf_int(gguf_kv(g, "tokenizer.ggml.eos_token_id"), 0, &eos) || eos != 11)
    throw std::runtime_error("expected Cascade Tekken tokenizer and EOS 11");
  check("vocab_size", vocab);
  check("ssm.inner_size", inner);
  check("ssm.conv_kernel", taps);
  check("expert_count", experts);
  check("expert_shared_count", 1);
  check("expert_feed_forward_length", width);
  check("expert_shared_feed_forward_length", shared_width);
  check("ssm.group_count", groups);
  check("ssm.state_size", state);
  check("ssm.time_step_rank", heads);
  check("expert_used_count", active);
  check("expert_group_count", 1);
  auto scale = gguf_kv(g, "nemotron_h_moe.expert_weights_scale");
  auto norm = gguf_kv(g, "nemotron_h_moe.expert_weights_norm");
  if (!scale || scale->type != GGUF_FLOAT32 || scale->v.f != 2.5 || !norm || norm->type != GGUF_BOOL ||
      !norm->v.u)
    throw std::runtime_error("unexpected expert scaling");
  std::string prefix;
  size_t count = 0;
  auto tensor = [&](const char *key, int type, int x, int y = 0, int z = 0)
  {
    auto name = prefix + key;
    auto t = gguf_tensor(g, name.c_str());
    if (!t || t->type != unsigned(type) ||
        t->n_dims != unsigned(z   ? 3
                              : y ? 2
                                  : 1) ||
        t->dims[0] != unsigned(x) || (y && t->dims[1] != unsigned(y)) || (z && t->dims[2] != unsigned(z)))
      throw std::runtime_error("unexpected or absent " + name);
    ++count;
  };
  constexpr int f32 = 0, q4 = 2, q8 = 8;
  tensor("token_embd.weight", q8, hidden, vocab);
  tensor("output.weight", q8, hidden, vocab);
  tensor("output_norm.weight", f32, hidden);
  for (int i = 0; schedule[i]; ++i)
  {
    prefix = "blk." + std::to_string(i) + ".";
    tensor("attn_norm.weight", f32, hidden);
    switch (schedule[i])
    {
    case 'M':
      tensor("ssm_in.weight", q8, hidden, projection);
      tensor("ssm_out.weight", q8, inner, hidden);
      tensor("ssm_conv1d.weight", f32, taps, channels);
      tensor("ssm_conv1d.bias", f32, channels);
      tensor("ssm_a", f32, 1, heads);
      tensor("ssm_d", f32, 1, heads);
      tensor("ssm_dt.bias", f32, heads);
      tensor("ssm_norm.weight", f32, inner / groups, groups);
      break;
    case 'E':
      tensor("ffn_gate_inp.weight", f32, hidden, experts);
      tensor("exp_probs_b.bias", f32, experts);
      tensor("ffn_up_exps.weight", q4, hidden, width, experts);
      tensor("ffn_down_exps.weight", q4, width, hidden, experts);
      tensor("ffn_up_shexp.weight", q8, hidden, shared_width);
      tensor("ffn_down_shexp.weight", q8, shared_width, hidden);
      break;
    case '*':
      tensor("attn_q.weight", q8, hidden, inner);
      tensor("attn_k.weight", q8, hidden, kv);
      tensor("attn_v.weight", q8, hidden, kv);
      tensor("attn_output.weight", q8, inner, hidden);
    }
  }
  if (count != g->n_tensors)
    throw std::runtime_error("unexpected extra tensor");
}
