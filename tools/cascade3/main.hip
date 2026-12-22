#include "session.h"
#include <chrono>

namespace
{
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t) { return std::chrono::duration<double>(Clock::now() - t).count(); }

Model *open_model(const char *path, int cap, int copies)
{
  char err[OSMOS_ERR];
  Gguf *g = gguf_create(path, err);
  if (!g)
    throw std::runtime_error(err);
  validate(g);
  int64_t trained;
  if (!gguf_int(gguf_kv(g, "nemotron_h_moe.context_length"), 0, &trained) || cap > trained)
    throw std::runtime_error("requested context exceeds model context");
  // 1 GiB covers a chunk's buffers (under 128 MiB), allocation rounding and the runtime.
  size_t free_bytes, total_bytes, need = (size_t(1) << 30) + Model::bytes(cap, copies);
  ok(hipMemGetInfo(&free_bytes, &total_bytes));
  for (size_t i = 0; i < g->n_tensors; ++i)
    need += g->tensors[i].bytes;
  if (need > free_bytes)
    throw std::runtime_error("insufficient free HIP memory for model, context and scratch");
  Model *m = new Model(path, g, cap);
  gguf_destroy(g);
  return m;
}

// One prompt's greedy ids to stdout, its times to stderr; CASCADE_LOGITS names a file for the first step's logits.
int run_once(const char *path, int chunk, int gen)
{
  std::vector<int> prompt;
  for (int id; std::cin >> id;)
  {
    if (id < 0 || id >= vocab || prompt.size() >= size_t(limit - gen))
      throw std::runtime_error("invalid token or length");
    prompt.push_back(id);
  }
  if (!std::cin.eof() || prompt.empty())
    throw std::runtime_error("invalid prompt");
  Model &m = *open_model(path, int(prompt.size()) + gen, 1);
  const OsmosSampling greedy = {};
  const auto start = Clock::now();
  while (m.pos < int(prompt.size()))
    m.forward(prompt.data() + m.pos, std::min(chunk, int(prompt.size()) - m.pos));
  int id = m.pick(greedy);
  const double read = since(start);
  const auto logits = m.read_logits();
  if (const char *to = getenv("CASCADE_LOGITS"))
  {
    FILE *dump = fopen(to, "wbx");
    if (!dump || fwrite(logits.data(), sizeof(float), vocab, dump) != vocab || fclose(dump))
      throw std::runtime_error("cannot create logits dump");
  }
  fprintf(stderr, "prompt=%zu chunk=%d first=%d logit=%.8g ttft_s=%.6f\n", prompt.size(), chunk, id, logits[id], read);
  const auto decode = Clock::now();
  int made = 1;
  for (printf("%d", id); made < gen && id != eos; ++made)
  {
    m.forward(&id, 1);
    id = m.pick(greedy);
    printf(" %d", id);
  }
  puts("");
  fprintf(stderr, "decode_steps=%d seconds=%.6f\n", made - 1, since(decode));
  return 0;
}

class Server
{
public:
  Server(const char *path, int cap) : m(*open_model(path, cap, 3)), slots{Snapshot(cap), Snapshot(cap)}, cap(cap) {}
  void loop()
  {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setvbuf(stdin, nullptr, _IONBF, 0);
    printf("READY %d stop multi=1\n", cap);
    for (std::string line; std::getline(std::cin, line) && line != "QUIT";)
    {
      Request r;
      if (line == "RESET")
      {
        for (auto &slot : slots)
          slot.prefix.clear();
        puts("RESET");
      }
      else if (line.rfind("STOP ", 0)) // a STOP here is for a request that already ended
      {
        const std::string refused = parse_gen(line, r, cap);
        if (!refused.empty())
          printf("ERR %lld %s\n", r.rid, refused.c_str());
        else if (!answer(r))
          return;
      }
    }
  }

private:
  Model &m;
  Snapshot slots[2];
  int cap, victim = 0;

  // The longest kept start of the prompt, or an empty state.
  int resume(const std::vector<int> &prompt)
  {
    int from = -1;
    for (int i = 0; i < 2; ++i)
      if (slots[i].starts(prompt) && (from < 0 || slots[i].prefix.size() > slots[from].prefix.size()))
        from = i;
    m.pos = 0;
    if (from < 0)
      m.memory.clear();
    else
      slots[from].restore(m);
    return from < 0 ? victim : from;
  }

  // Rows held so far of the prompt's: osmos-api keeps a waiting client's stream open on these.
  void progress(long long rid, int length, int reused, double seconds) const
  {
    printf("PP %lld %d %d %.6f %.6f %d %s\n", rid, m.pos, length, seconds * 1000, (m.pos - reused) / seconds, reused,
           reused ? "ram" : "none");
  }

  bool answer(const Request &r) // false: the input ended
  {
    const auto start = Clock::now();
    const int slot = resume(r.prompt), reused = m.pos, length = int(r.prompt.size());
    Heard heard = Heard::nothing;
    while (m.pos < length && heard == Heard::nothing)
    {
      m.forward(r.prompt.data() + m.pos, std::min(max_chunk, length - m.pos));
      ok(hipDeviceSynchronize());
      heard = listen(r.rid);
      if (m.pos < length && heard == Heard::nothing)
        progress(r.rid, length, reused, since(start));
    }
    if (heard == Heard::quit)
      return false;
    if (m.pos != reused) // a read stopped part-way is kept too: the same prompt goes on from there
      slots[slot].keep(m, r.prompt);
    victim = 1 - slot;
    int id = heard == Heard::nothing ? m.pick(r.sampling) : eos, made = 0;
    const double read = since(start);
    if (heard == Heard::nothing)
      progress(r.rid, length, reused, read);
    const auto decode = Clock::now();
    while (heard == Heard::nothing)
    {
      printf("T %lld %d\n", r.rid, id);
      if (++made >= r.gen || id == eos)
        break;
      heard = listen(r.rid);
      if (heard != Heard::nothing)
        break;
      m.forward(&id, 1);
      id = m.pick(r.sampling);
    }
    if (heard == Heard::quit)
      return false;
    printf("DONE %lld %d %d %.6f %.6f %s 0 0 %d 0 0\n", r.rid, made, length, read * 1000, since(decode) * 1000,
           heard == Heard::stop ? "cancel" : id == eos ? "stop" : "length", reused);
    return true;
  }
};
} // namespace

int main(int argc, char **argv)
try
{
  if (argc >= 3 && !strcmp(argv[1], "--model"))
    return Server(argv[2], server_context(argc, argv)).loop(), 0;
  if (argc != 4)
    throw std::runtime_error("usage: osmos-serve-cascade3 MODEL CHUNK NEW_TOKENS < ids");
  return run_once(argv[1], positive(argv[2], max_chunk), positive(argv[3], limit - 1));
}
catch (const std::exception &e)
{
  fprintf(stderr, "%s\n", e.what());
  return 1;
}
