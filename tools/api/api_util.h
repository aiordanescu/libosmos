/* Shared pure helpers for osmos-api (time, monotonic condvars, hex, ASCII whitespace, EOS strip, scaled ints) */
#pragma once

#include <errno.h>
#include <pthread.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>

#define API_OOM_ERROR_BODY \
  "{\"error\": {\"message\": \"out of memory\", \"type\": \"server_error\", \"param\": null, \"code\": null}}"

/* scrub sensitive memory in a way the compiler cannot dead-store-eliminate */
static inline void api_scrub(void *p, size_t n)
{
  if (!p)
    return;
  volatile unsigned char *vp = (volatile unsigned char *)p;
  while (n--)
    *vp++ = 0;
}

/* non-blocking peer disconnect probe: true on EOF or socket error, false if alive or fd < 0 */
static inline bool api_fd_closed(int fd)
{
  if (fd < 0)
    return false;
  char c;
  ssize_t k;
  do
    k = recv(fd, &c, 1, MSG_PEEK | MSG_DONTWAIT);
  while (k < 0 && errno == EINTR);
  return k == 0 || (k < 0 && errno != EAGAIN && errno != EWOULDBLOCK);
}

static inline int64_t api_now_ms(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (int64_t)t.tv_sec * 1000 + t.tv_nsec / 1000000;
}

static inline double api_now_s(void)
{
  struct timespec t;
  clock_gettime(CLOCK_MONOTONIC, &t);
  return (double)t.tv_sec + 1e-9 * (double)t.tv_nsec;
}

static inline void api_cond_init_monotonic(pthread_cond_t *cv)
{
  pthread_condattr_t cattr;
  pthread_condattr_init(&cattr);
  pthread_condattr_setclock(&cattr, CLOCK_MONOTONIC);
  pthread_cond_init(cv, &cattr);
  pthread_condattr_destroy(&cattr);
}

static inline int api_hex_val(unsigned char c)
{
  if (c >= '0' && c <= '9')
    return c - '0';
  if (c >= 'a' && c <= 'f')
    return c - 'a' + 10;
  if (c >= 'A' && c <= 'F')
    return c - 'A' + 10;
  return -1;
}

static inline bool api_is_ascii_ws(unsigned char c) { return c == ' ' || c == '\t' || c == '\r' || c == '\n'; }

static inline bool api_all_ascii_ws(const char *s, size_t n)
{
  for (size_t i = 0; i < n; i++)
    if (!api_is_ascii_ws((unsigned char)s[i]))
      return false;
  return true;
}

/* return n minus trailing eos bytes when shape[0..n) ends with eos */
static inline size_t api_strip_eos(const char *shape, size_t n, const char *eos)
{
  if (!shape || !eos)
    return n;
  const size_t elen = strlen(eos);
  return n >= elen && !memcmp(shape + n - elen, eos, elen) ? n - elen : n;
}

/* strip primary eos or alternate eos2 (when non-NULL) from shape[0..n) */
static inline size_t api_strip_eos2(const char *shape, size_t n, const char *eos, const char *eos2)
{
  const size_t n1 = api_strip_eos(shape, n, eos);
  return n1 != n ? n1 : api_strip_eos(shape, n, eos2);
}

/* parse unsigned integer with optional k/K (1024) or m/M (1048576) suffix in [lo, hi];
   allow_bare=false requires an explicit k/m suffix (for osmos.json string fields) */
static inline bool api_parse_scaled_u64(const char *s, size_t len, bool allow_bare, unsigned long long lo,
                                        unsigned long long hi, unsigned long long *out)
{
  if (!s || !len || s[0] < '0' || s[0] > '9' || memchr(s, '\0', len))
    return false;
  errno = 0;
  char *end = NULL;
  const unsigned long long base = strtoull(s, &end, 10);
  if (errno || end == s)
    return false;
  const size_t rem = (size_t)((s + len) - end);
  unsigned long long mul = 0;
  if (rem == 0)
    mul = allow_bare ? 1ull : 0ull;
  else if (rem == 1 && (*end == 'k' || *end == 'K'))
    mul = 1024ull;
  else if (rem == 1 && (*end == 'm' || *end == 'M'))
    mul = 1048576ull;
  if (!mul || base > hi / mul)
    return false;
  const unsigned long long n = base * mul;
  if (n < lo || n > hi)
    return false;
  *out = n;
  return true;
}
