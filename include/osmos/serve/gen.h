#ifndef OSMOS_SERVE_GEN_H
#define OSMOS_SERVE_GEN_H
/* osmos-serve's GEN line: GEN <max_new> [rid= spec= mark= cache= temp= top_p= top_k= min_p= seed= img=
   think_budget= think_close= think_force= think_open= think_ban= think_force2= think_multi=] <id,id,...> - every
   number its field's whole: digits to its end, no sign where none belongs, within its range; a float finite */
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "osmos/run/engine.h"

#define GEN_IMAGES_MAX 64   /* img='s images a GEN names at most (osmos-api's own cap below it: vision.max_images) */
#define GEN_THINK_SEQ_MAX 16 /* max token IDs in think_open / think_force / think_force2 (<= OSMOS_MAX_BLOCK) */

/* an image a GEN's prompt holds (img=<at>:<hash>): its rows at the prompt's tokens at .. (as many as its grid's), the
   image osmos-serve was given under that hash (an IMG line's: owned by the GEN once it is taken) */
typedef struct GenImage
{
  uint32_t at;
  uint64_t hash;   /* its bytes' 64-bit FNV-1a (osmos-api's): the image's identity */
  int32_t pad;     /* the prompt's token at its rows (the dialect's image placeholder) */
  OsmosImage im;   /* its rows and grid (data: rows, owned) */
  float *rows;
  void *rows_ref;           /* optional refcount handle released via rows_free(rows_ref); else free(rows) */
  void (*rows_free)(void *);
} GenImage;

typedef struct Gen
{
  long long max_new, rid;
  bool has_rid;
  int spec;      /* spec=0 / 1, or -1 (not given): as the server was started */
  bool no_cache; /* cache=0: skip in-lane and slot prefix reuse and do not save to Slots */
  int32_t *ids; /* malloc'd (gen_free) */
  uint32_t n;
  uint32_t mark;      /* mark=: a point besides the prompt's (Conv.user), 0 none */
  OsmosSampling samp; /* temp=, top_p=, top_k=, seed=: temperature 0 (not given) greedy */
  GenImage *img;      /* img=<at>:<hash>,...: n_img of them, at ascending (their rows osmos-serve's to give) */
  uint32_t n_img;
  uint32_t think_budget; /* think_budget=: max reasoning tokens before forcing close (0: unlimited) */
  int32_t think_close;   /* think_close=: single token ID closing reasoning (-1 when think_budget == 0) */
  int32_t think_ban;     /* think_ban=: token ID banned on the first sample after think_force (-1: none) */
  int32_t think_open[GEN_THINK_SEQ_MAX];
  int32_t think_force[GEN_THINK_SEQ_MAX];
  int32_t think_force2[GEN_THINK_SEQ_MAX];
  uint8_t n_think_open, n_think_force, n_think_force2;
  bool think_multi; /* think_multi=1: track subsequent reasoning blocks in same turn, fallback think_force2 */
} Gen;

/* line (written into: its tokens cut) parsed into g; false with why (wn bytes) - g's ids then none */
bool gen_parse(char *line, Gen *g, char *why, size_t wn);
void gen_free(Gen *g);
/* a request id (GEN's rid=, STOP's): a whole number, 0 or more */
bool gen_rid(const char *s, long long *rid);
/* a GEN line's rid= from its first 4096 bytes, the line's len bytes whatever they hold (cut short, a NUL, a CR): framed
   mode's ERR <rid> for a line refused before it was parsed. false when none */
bool gen_line_rid(const char *buf, size_t len, long long *rid);
/* an IMG line: IMG [rid=<r>] <16-hex-hash> <path> (line written into: its tokens cut); on failure preserves any parsed
   rid= in out->has_rid / out->rid so framed mode can still emit ERR <rid> */
typedef struct ImgCmd
{
  long long rid;
  bool has_rid;
  char hash_hex[17];
  uint64_t hash;
  const char *path;
} ImgCmd;
bool img_parse(char *line, ImgCmd *out, char *why, size_t wn);
/* a prompt position's key in a conversation's held tokens (osmos-serve's prefix cache and slots): a token's, its id;
   an image row's, a negative number from its image's hash and its row - so a prefix holds the same images, not
   images of the same size */
int32_t gen_key(uint64_t hash, uint32_t row);
/* g's ids made its keys (each image's rows gen_key's, its placeholder kept in its pad), each image's rows taken
   whole: false with why for images out of order, over each other, past the prompt, or rows not one placeholder */
bool gen_keys(Gen *g, char *why, size_t wn);

#endif
