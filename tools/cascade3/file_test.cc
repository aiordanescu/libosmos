#include "cascade.h"
#include <cstdio>
#include <stdexcept>

// The model's file alone: every tensor and the block schedule refused when one number is off.
static bool refused(const Gguf *g)
{
  try
  {
    validate(g);
  }
  catch (const std::runtime_error &)
  {
    return true;
  }
  return false;
}

int main(int argc, char **argv)
{
  if (argc != 2)
    return 77;
  char err[OSMOS_ERR];
  Gguf *g = gguf_create(argv[1], err);
  if (!g)
    return fprintf(stderr, "%s\n", err), 1;
  if (refused(g))
    return puts("the model's own file refused"), 1;
  size_t missed = 0;
  for (size_t i = 0; i < g->n_tensors; ++i)
  {
    ++g->tensors[i].dims[0];
    missed += !refused(g);
    --g->tensors[i].dims[0];
  }
  for (size_t i = 0; i < g->n_kv; ++i)
    if (std::string(g->kv[i].key) == "nemotron_h_moe.attention.head_count_kv")
    {
      --g->kv[i].n;
      missed += !refused(g);
      ++g->kv[i].n;
    }
  printf("%zu shapes and the schedule changed one at a time, %zu taken\n", size_t(g->n_tensors), missed);
  gguf_destroy(g);
  return missed != 0;
}
