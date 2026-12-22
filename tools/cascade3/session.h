#pragma once
#include "model.h"
#include <algorithm>
#include <charconv>
#include <iostream>
#include <poll.h>
#include <string>
extern "C"
{
#include "osmos/serve/gen.h"
}

// A prompt read so far, kept apart from decode: a reply never advances it, so another request can start from it.
struct Snapshot
{
  std::vector<int> prefix;
  Memory memory;
  float *last = alloc(hidden);
  explicit Snapshot(int cap) : memory(cap) {}
  bool starts(const std::vector<int> &prompt) const
  {
    return !prefix.empty() && prefix.size() <= prompt.size() && std::equal(prefix.begin(), prefix.end(), prompt.begin());
  }
  void keep(const Model &m, const std::vector<int> &prompt)
  {
    prefix.assign(prompt.begin(), prompt.begin() + m.pos);
    memory.copy(m.memory, prefix.size());
    ok(hipMemcpy(last, m.last, hidden * sizeof(float), hipMemcpyDeviceToDevice));
  }
  void restore(Model &m) const
  {
    m.memory.copy(memory, prefix.size());
    ok(hipMemcpy(m.last, last, hidden * sizeof(float), hipMemcpyDeviceToDevice));
    m.pos = int(prefix.size());
  }
};

struct Request
{
  long long rid = 0;
  int gen = 0;
  std::vector<int> prompt;
  OsmosSampling sampling = {};
};

inline int positive(const std::string &value, int maximum)
{
  int result = 0;
  const char *end = value.data() + value.size();
  const auto parsed = std::from_chars(value.data(), end, result);
  if (parsed.ec != std::errc() || parsed.ptr != end || result < 1 || result > maximum)
    throw std::runtime_error("invalid positive integer or value over limit");
  return result;
}

// A GEN line as a request, or why it is refused (its rid kept when it names one).
inline std::string parse_gen(std::string line, Request &r, int cap)
{
  Gen g;
  char why[256] = "";
  std::string refused;
  if (!gen_parse(line.data(), &g, why, sizeof why))
    refused = why;
  else if (!g.has_rid)
    refused = "GEN needs rid=<id>";
  else if (g.n_img || g.spec == 1)
    refused = "Cascade 3 reads text, without a drafter";
  else if (!g.n || g.max_new < 1 || g.max_new >= cap || g.n > uint32_t(cap - g.max_new))
    refused = "prompt and max_new do not fit the context";
  else if (std::any_of(g.ids, g.ids + g.n, [](int32_t id) { return id < 0 || id >= vocab; }))
    refused = "a token outside the vocabulary";
  else
    r.prompt.assign(g.ids, g.ids + g.n), r.gen = int(g.max_new), r.sampling = g.samp;
  r.rid = g.rid;
  gen_free(&g);
  return refused;
}

enum class Heard
{
  nothing,
  stop,
  quit
};
// What stdin says while a request runs: its STOP, or the end.
inline Heard listen(long long rid)
{
  pollfd fd{0, POLLIN, 0};
  while (poll(&fd, 1, 0) > 0)
  {
    std::string line;
    if (!std::getline(std::cin, line) || line == "QUIT")
      return Heard::quit;
    if (line == "STOP " + std::to_string(rid))
      return Heard::stop;
    if (line.rfind("STOP ", 0))
      throw std::runtime_error("expected serial GEN");
  }
  return Heard::nothing;
}

inline int server_context(int argc, char **argv)
{
  int cap = 0;
  for (int i = 3; i < argc; ++i)
  {
    const std::string flag = argv[i];
    if (flag == "--no-guess")
      continue;
    if (++i >= argc)
      throw std::runtime_error("missing engine argument");
    const std::string value = argv[i];
    if (flag == "--max-context")
      cap = positive(value, limit);
    else if (!(flag == "--parallel" && value == "1") && !(flag == "--eos" && value == std::to_string(eos)) &&
             !(flag == "--budget" && value == "auto") && flag != "--answer-after" && flag != "--max-tokens")
      throw std::runtime_error("unsupported Cascade option " + flag + " " + value);
  }
  if (cap < 1)
    throw std::runtime_error("Cascade needs --max-context");
  return cap;
}
