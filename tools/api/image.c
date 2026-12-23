/* chat request images (image.h): RFC 2397 data: URL parsing (case-insensitive with params), whitespace-tolerant
   RFC 4648 base64, PNG/JPEG header validation, user+tool role support, and explicit OOM vs refusal errors */
#define _GNU_SOURCE
#include "image.h"

#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <unistd.h>

#include "api_util.h"
#include "osmos/model/fnv.h"
#include "osmos/vision/image.h"

static bool is(const char *s, const char *lit) { return s && !strcmp(s, lit); }

/* image part test: ignore JSON_NULL values on image / image_url keys (breaks SDKs that serialize null optionals) */
static bool image_part(const Json *p)
{
  if (!p || p->type != JSON_OBJECT)
    return false;
  const char *type = json_str(p, "type");
  const Json *im = json_get(p, "image"), *iu = json_get(p, "image_url");
  return is(type, "image") || is(type, "image_url") || is(type, "input_image") || (im && im->type != JSON_NULL) ||
         (iu && iu->type != JSON_NULL);
}

static const Json *url_of(const Json *p)
{
  const Json *u = json_get(p, "image_url");
  if (u && u->type == JSON_OBJECT)
    u = json_get(u, "url");
  if (!u || u->type == JSON_NULL)
    u = json_get(p, "image");
  return u && u->type == JSON_STRING ? u : NULL;
}

static int b64(unsigned char c)
{
  return c >= 'A' && c <= 'Z'   ? c - 'A'
         : c >= 'a' && c <= 'z' ? c - 'a' + 26
         : c >= '0' && c <= '9' ? c - '0' + 52
         : c == '+'             ? 62
         : c == '/'             ? 63
                                : -1;
}

/* RFC 4648 base64 ignoring ASCII whitespace/newlines; sets *oom true on allocation failure */
static bool decode(const char *s, size_t n, size_t cap, uint8_t **out, size_t *len, bool *oom)
{
  size_t nb = 0;
  char last[2] = {0, 0};
  for (size_t i = 0; i < n; i++)
  {
    const unsigned char c = (unsigned char)s[i];
    if (api_is_ascii_ws(c))
      continue;
    last[0] = last[1], last[1] = (char)c;
    nb++;
  }
  if (!nb || (nb % 4) != 0)
    return false;
  const size_t pad = last[1] == '=' ? (last[0] == '=' ? 2 : 1) : 0;
  const size_t bytes = (nb / 4) * 3 - pad;
  if (bytes > cap)
    return false;
  *out = malloc(bytes ? bytes : 1);
  if (!*out)
    return *oom = true, false;
  size_t w = 0, seen = 0;
  int qbuf[4];
  int qi = 0;
  for (size_t i = 0; i < n; i++)
  {
    const unsigned char c = (unsigned char)s[i];
    if (api_is_ascii_ws(c))
      continue;
    const bool padded = seen >= nb - pad;
    const int v = padded ? (c == '=' ? 0 : -1) : b64(c);
    if (v < 0)
      return free(*out), *out = NULL, false;
    qbuf[qi++] = v, seen++;
    if (qi == 4)
    {
      const uint32_t q = (uint32_t)qbuf[0] << 18 | (uint32_t)qbuf[1] << 12 | (uint32_t)qbuf[2] << 6 | (uint32_t)qbuf[3];
      const uint8_t b[3] = {(uint8_t)(q >> 16), (uint8_t)(q >> 8), (uint8_t)q};
      for (int k = 0; k < 3 && w < bytes; k++)
        (*out)[w++] = b[k];
      if (seen == nb && pad && (q & ((1u << (8 * pad)) - 1)))
        return free(*out), *out = NULL, false;
      qi = 0;
    }
  }
  *len = bytes;
  return true;
}

/* parse RFC 2397 data: header before comma: case-insensitive image/png or image/jpeg (jpg), optional ;k=v params,
   ending with ;base64 */
static const char *parse_data_mime(const char *s, size_t head)
{
  if (head < 12 || strncasecmp(s, "data:", 5) != 0)
    return NULL;
  const char *p = s + 5, *end = s + head;
  const char *semi = memchr(p, ';', (size_t)(end - p));
  if (!semi)
    return NULL;
  const size_t mlen = (size_t)(semi - p);
  const char *mime = mlen == 9 && !strncasecmp(p, "image/png", 9)    ? "png"
                     : mlen == 10 && !strncasecmp(p, "image/jpeg", 10) ? "jpeg"
                     : mlen == 9 && !strncasecmp(p, "image/jpg", 9)    ? "jpeg"
                                                                       : NULL;
  if (!mime)
    return NULL;
  bool saw_base64 = false;
  p = semi + 1;
  while (p < end)
  {
    const char *next = memchr(p, ';', (size_t)(end - p));
    const char *seg_end = next ? next : end;
    const size_t slen = (size_t)(seg_end - p);
    if (!slen)
      return NULL;
    if (!next)
    {
      if (slen != 6 || strncasecmp(p, "base64", 6) != 0)
        return NULL;
      saw_base64 = true;
    }
    else
    {
      /* RFC 2397 parameter: key=value (non-empty key before '=') */
      const char *eq = memchr(p, '=', slen);
      if (!eq || eq == p || eq + 1 >= seg_end)
        return NULL;
    }
    p = next ? next + 1 : end;
  }
  return saw_base64 ? mime : NULL;
}

static uint32_t be16(const uint8_t *p) { return (uint32_t)p[0] << 8 | p[1]; }
static uint32_t be32(const uint8_t *p)
{
  return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3];
}

static const char *format_of(const uint8_t *b, size_t n, uint32_t *w, uint32_t *h)
{
  static const uint8_t png[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n'};
  if (n >= 24 && !memcmp(b, png, 8) && be32(b + 8) == 13 && !memcmp(b + 12, "IHDR", 4))
    return *w = be32(b + 16), *h = be32(b + 20), "png";
  if (n < 4 || b[0] != 0xff || b[1] != 0xd8)
    return NULL;
  for (size_t i = 2; i + 4 <= n;)
  {
    if (b[i] != 0xff)
      return NULL;
    const uint8_t m = b[i + 1];
    if (m == 0xff)
    {
      i++;
      continue;
    }
    if (m == 0xd8 || (m >= 0xd0 && m <= 0xd7) || m == 0x01)
    {
      i += 2;
      continue;
    }
    const uint32_t len = be16(b + i + 2);
    if (len < 2 || i + 2 + len > n)
      return NULL;
    if (m >= 0xc0 && m <= 0xcf && m != 0xc4 && m != 0xc8 && m != 0xcc)
      return len >= 7 ? (*h = be16(b + i + 5), *w = be16(b + i + 7), "jpeg") : NULL;
    if (m == 0xda || m == 0xd9)
      return NULL;
    i += 2 + len;
  }
  return NULL;
}

static bool one(const ApiVision *cfg, const Json *url, ApiImage *im, bool *oom, char err[OSMOS_ERR])
{
  const char *s = url->s;
  const size_t n = url->len;
  if (memchr(s, '\0', n))
    return osmos_fail(err, "an image URL holds a NUL byte");
  if ((n >= 7 && !strncasecmp(s, "http://", 7)) || (n >= 8 && !strncasecmp(s, "https://", 8)))
    return osmos_fail(err, "an image URL is not fetched here: send the image as a data: URL (base64)");
  if (n < 5 || strncasecmp(s, "data:", 5))
    return osmos_fail(err, "an image URL: a data: URL is taken (data:image/png;base64,...)");
  const char *comma = memchr(s, ',', n);
  if (!comma)
    return osmos_fail(err, "an image's data: URL has no data");
  const size_t head = (size_t)(comma - s);
  const char *mime = parse_data_mime(s, head);
  if (!mime)
    return osmos_fail(err, "an image's data: URL: image/png or image/jpeg, base64 (data:image/png;base64,...)");
  if (!decode(comma + 1, n - head - 1, cfg->max_bytes, &im->bytes, &im->n, oom))
    return *oom ? osmos_fail(err, "out of memory")
                : osmos_fail(err, "an image's data: not base64, or past %zu bytes", cfg->max_bytes);
  im->format = format_of(im->bytes, im->n, &im->width, &im->height);
  if (!im->format || strcmp(im->format, mime))
    return osmos_fail(err, "an image's bytes not the %s its URL says (PNG and JPEG are taken)", mime);
  if (!im->width || !im->height || im->width > VISION_IMAGE_SIDE_MAX || im->height > VISION_IMAGE_SIDE_MAX ||
      (uint64_t)im->width * im->height > cfg->max_pixels)
    return osmos_fail(err, "an image of %ux%u: no pixels or past %llu", im->width, im->height,
                      (unsigned long long)cfg->max_pixels);
  im->hash = fnv(im->bytes, im->n, FNV_SEED);
  return true;
}

bool api_images_read_ordered(const ApiVision *cfg, const Json *messages, const size_t *order, ApiImages *out, bool *oom,
                             char err[OSMOS_ERR])
{
  memset(out, 0, sizeof *out);
  if (oom)
    *oom = false;
  for (size_t i = 0; messages && messages->type == JSON_ARRAY && i < messages->n; i++)
  {
    const size_t idx = order ? order[i] : i;
    const Json *m = idx < messages->n ? messages->item[idx] : NULL, *c = json_get(m, "content");
    for (size_t k = 0; c && c->type == JSON_ARRAY && k < c->n; k++)
    {
      const Json *p = c->item[k];
      if (!image_part(p))
        continue;
      if (!cfg->on)
        return api_images_free(out), osmos_fail(err, "an image: this server reads text alone (no vision configured)");
      const char *role = json_str(m, "role");
      if (!is(role, "user") && !is(role, "tool"))
        return api_images_free(out),
               osmos_fail(err, "an image in a %s message: images are taken in user or tool messages",
                          role ? role : "role-less");
      if (out->n >= cfg->max_images)
        return api_images_free(out), osmos_fail(err, "more than %u images in a request", cfg->max_images);
      const Json *url = url_of(p);
      if (!url)
        return api_images_free(out), osmos_fail(err, "an image part without a URL (image_url.url)");
      ApiImage *v = realloc(out->v, (out->n + 1) * sizeof *v);
      if (!v)
      {
        if (oom)
          *oom = true;
        return api_images_free(out), osmos_fail(err, "out of memory");
      }
      out->v = v;
      memset(&out->v[out->n], 0, sizeof *out->v);
      bool dec_oom = false;
      if (!one(cfg, url, &out->v[out->n++], &dec_oom, err))
      {
        if (oom)
          *oom = dec_oom;
        return api_images_free(out), false;
      }
    }
  }
  return true;
}

bool api_images_read_ex(const ApiVision *cfg, const Json *messages, ApiImages *out, bool *oom, char err[OSMOS_ERR])
{
  return api_images_read_ordered(cfg, messages, NULL, out, oom, err);
}

bool api_images_read(const ApiVision *cfg, const Json *messages, ApiImages *out, char err[OSMOS_ERR])
{
  return api_images_read_ex(cfg, messages, out, NULL, err);
}

void api_images_free(ApiImages *im)
{
  for (size_t i = 0; i < im->n; i++)
    free(im->v[i].bytes);
  free(im->v);
  memset(im, 0, sizeof *im);
}

bool api_image_file(const ApiVision *cfg, const ApiImage *im, char path[PATH_MAX], char err[OSMOS_ERR])
{
  if (snprintf(path, PATH_MAX, "%s/%016llx-XXXXXX", cfg->dir, (unsigned long long)im->hash) >= PATH_MAX)
    return osmos_fail(err, "the images' directory's path too long");
  const int fd = mkostemp(path, O_CLOEXEC);
  if (fd < 0)
    return osmos_fail(err, "an image's file not made (%s)", strerror(errno));
  size_t at = 0;
  while (at < im->n)
  {
    const ssize_t k = write(fd, im->bytes + at, im->n - at);
    if (k < 0 && errno == EINTR)
      continue;
    if (k <= 0)
    {
      const int se = errno;
      return close(fd), unlink(path), osmos_fail(err, "an image's file not written (%s)", strerror(se));
    }
    at += (size_t)k;
  }
  return close(fd) == 0 || (unlink(path), osmos_fail(err, "an image's file not written (%s)", strerror(errno)));
}

void api_vision_cleanup(ApiVision *cfg)
{
  if (!cfg || !cfg->dir[0])
    return;
  DIR *d = opendir(cfg->dir);
  if (d)
  {
    struct dirent *e;
    while ((e = readdir(d)))
    {
      if (!strcmp(e->d_name, ".") || !strcmp(e->d_name, ".."))
        continue;
      char p[PATH_MAX];
      if (snprintf(p, sizeof p, "%s/%s", cfg->dir, e->d_name) < (int)sizeof p)
        (void)unlink(p);
    }
    closedir(d);
  }
  (void)rmdir(cfg->dir);
  cfg->dir[0] = 0;
}
