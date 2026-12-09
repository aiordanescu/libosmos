#ifndef OSMOS_SERVE_GEN_H
#define OSMOS_SERVE_GEN_H
/* osmos-serve's GEN line: GEN <max_new> [rid= spec= mark= temp= top_p= top_k= seed=] <id,id,...> - every number
   its field's whole: digits to its end, no sign where none belongs, within its range; a float finite */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "osmos/run/engine.h"

typedef struct Gen
{
  long long max_new, rid;
  bool has_rid;
  int spec;     /* spec=0 / 1, or -1 (not given): as the server was started */
  int32_t *ids; /* malloc'd (gen_free) */
  uint32_t n;
  uint32_t mark;      /* mark=: a point besides the prompt's (Conv.user), 0 none */
  OsmosSampling samp; /* temp=, top_p=, top_k=, seed=: temperature 0 (not given) greedy */
} Gen;

/* line (written into: its tokens cut) parsed into g; false with why (wn bytes) - g's ids then none */
bool gen_parse(char *line, Gen *g, char *why, size_t wn);
void gen_free(Gen *g);
/* a request id (GEN's rid=, STOP's): a whole number, 0 or more */
bool gen_rid(const char *s, long long *rid);
/* a GEN line's rid= from its first 512 bytes, the line's len bytes whatever they hold (cut short, a NUL, a CR): framed
   mode's ERR <rid> for a line refused before it was parsed. false when none */
bool gen_line_rid(const char *buf, size_t len, long long *rid);

#endif
