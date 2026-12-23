/* pure-host auto-fit hint cache: XDG cache dir (0700), versioned + FNV-checksummed format,
   symlink-safe atomic writes, stale .tmp sweep, realpath + R5-A subdir + GPU identity hashing */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "fit_hint.h"
#include "osmos/model/fnv.h"
#include "osmos/version.h"
#include "osmos/vision/vision.h"
#include "serve.h"

#define FIT_HINT_VERSION 2u
#define FIT_HINT_STALE_SEC 3600L
#define FIT_HINT_MAX_BYTES 256
#define FIT_HINT_SUBDIR_DEPTH 2

static uint64_t mix_str(uint64_t h, const char *s)
{
  return fnv(s ? s : "", s ? strlen(s) + 1 : 1, h);
}

static uint64_t mix_canon_str(uint64_t h, const char *path)
{
  if (!path || !path[0])
    return mix_str(h, "");
  char resolved[PATH_MAX];
  const char *use = realpath(path, resolved) ? resolved : path;
  return mix_str(h, use);
}

static int cmp_strp(const void *a, const void *b)
{
  return strcmp(*(const char *const *)a, *(const char *const *)b);
}

/* hash file metadata; for directories recurse up to max_depth (covers R5-A core/ and coda/ subdirs) */
static uint64_t hash_path_depth(uint64_t h, const char *path, int depth, bool *ok)
{
  if (!path || !path[0])
    return h;
  h = fnv_file(path, h);
  struct stat st;
  if (depth <= 0 || stat(path, &st) != 0 || !S_ISDIR(st.st_mode))
    return h;
  DIR *d = opendir(path);
  if (!d)
    return *ok = false, h;
  char **names = NULL;
  size_t n = 0, cap = 0;
  for (struct dirent *de; (de = readdir(d));)
  {
    if (de->d_name[0] == '.')
      continue;
    if (n == cap)
    {
      const size_t nc = cap ? cap * 2 : 16;
      char **p = realloc(names, nc * sizeof *p);
      if (!p)
      {
        *ok = false;
        break;
      }
      names = p, cap = nc;
    }
    if (!(names[n] = strdup(de->d_name)))
    {
      *ok = false;
      break;
    }
    n++;
  }
  closedir(d);
  if (n > 1)
    qsort(names, n, sizeof *names, cmp_strp);
  char sub[PATH_MAX];
  for (size_t i = 0; i < n; i++)
  {
    const int w = snprintf(sub, sizeof sub, "%s/%s", path, names[i]);
    if (w > 0 && (size_t)w < sizeof sub)
      h = hash_path_depth(h, sub, depth - 1, ok);
    else
      *ok = false;
    free(names[i]);
  }
  free(names);
  return h;
}

static uint64_t hash_model_shards(uint64_t h, const char *first, bool *ok)
{
  h = hash_path_depth(h, first, 0, ok);
  const char *tag = strstr(first, "-00001-of-");
  if (!tag)
    return h;
  char *end = NULL;
  const unsigned long total = strtoul(tag + 10, &end, 10);
  if (!end || end == tag + 10 || total < 2 || total > 1000)
    return h;
  const size_t pre = (size_t)(tag - first);
  const int digits = (int)(end - (tag + 10));
  char sib[PATH_MAX];
  for (unsigned long i = 2; i <= total; i++)
  {
    const int w = snprintf(sib, sizeof sib, "%.*s-%05lu-of-%0*lu%s", (int)pre, first, i, digits, total, end);
    if (w > 0 && (size_t)w < sizeof sib)
      h = fnv_file(sib, h);
    else
      *ok = false;
  }
  return h;
}

bool serve_vision_id(const char *mmproj, uint32_t tokens, const char *rows, uint64_t *id_out)
{
  if (!id_out)
    return false;
  *id_out = 0;
  if (!mmproj && !rows)
    return true;
  const char *path = mmproj ? mmproj : rows;
  bool ok = true;
  uint64_t h = mix_canon_str(mix_str(FNV_SEED, mmproj ? "mmproj" : "rows"), path);
  h = hash_path_depth(h, path, 1, &ok);
  if (!ok)
    return false;
  *id_out = mmproj ? fnv_u64(OSMOS_VISION_PIXELS_VERSION, fnv(&tokens, sizeof tokens, h)) : h;
  return true;
}

static bool mkdir_p_0700(const char *dir)
{
  char buf[PATH_MAX];
  const int w = snprintf(buf, sizeof buf, "%s", dir);
  if (w <= 0 || (size_t)w >= sizeof buf)
    return false;
  /* strip trailing slashes so O_NOFOLLOW checks the directory leaf itself rather than following a symlinked dir/ */
  size_t len = (size_t)w;
  while (len > 1 && buf[len - 1] == '/')
    buf[--len] = '\0';
  for (char *p = buf + 1; *p; p++)
    if (*p == '/')
    {
      *p = '\0';
      if (mkdir(buf, 0700) != 0 && errno != EEXIST)
        return false;
      *p = '/';
    }
  if (mkdir(buf, 0700) != 0 && errno != EEXIST)
    return false;
  /* the hints' own folder: a directory of ours no one else may write (a /tmp fallback another user made first, or
     one group- / world-writable, or a symlink, could hold a planted budget - its checksum is no secret) */
  const int dfd = open(buf, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (dfd < 0)
    return false;
  struct stat st;
  const bool good = fstat(dfd, &st) == 0 && S_ISDIR(st.st_mode) && st.st_uid == geteuid() &&
                    !(st.st_mode & (S_IWGRP | S_IWOTH));
  close(dfd);
  return good;
}

static void sweep_stale_tmp(const char *dir)
{
  DIR *d = opendir(dir);
  if (!d)
    return;
  const time_t now = time(NULL);
  char p[PATH_MAX];
  for (struct dirent *de; (de = readdir(d));)
  {
    const size_t l = strlen(de->d_name);
    if (strncmp(de->d_name, "osmos-fit-", 10) != 0 || l < 15 || strcmp(de->d_name + l - 4, ".tmp") != 0)
      continue;
    const int w = snprintf(p, sizeof p, "%s/%s", dir, de->d_name);
    if (w <= 0 || (size_t)w >= sizeof p)
      continue;
    struct stat st;
    if (lstat(p, &st) == 0 && S_ISREG(st.st_mode) && (st.st_mtime < 0 || now - st.st_mtime > FIT_HINT_STALE_SEC))
      (void)unlink(p);
  }
  closedir(d);
}

static bool resolve_cache_dir(const char *override, char out[PATH_MAX])
{
  int w = 0;
  if (override && override[0])
    w = snprintf(out, PATH_MAX, "%s", override);
  else
  {
    const char *xdg = getenv("XDG_CACHE_HOME");
    const char *home = getenv("HOME");
    if (xdg && xdg[0] == '/')
      w = snprintf(out, PATH_MAX, "%s/osmos/fit", xdg);
    else if (home && home[0] == '/')
      w = snprintf(out, PATH_MAX, "%s/.cache/osmos/fit", home);
    else
      w = snprintf(out, PATH_MAX, "/tmp/osmos-fit-%lu", (unsigned long)geteuid());
  }
  return w > 0 && (size_t)w < PATH_MAX && mkdir_p_0700(out);
}

bool serve_fit_hint_path(char *out, size_t cap, const char *cache_dir, const char *gpu_id, const OsmosFiles *files,
                         const OsmosOptions *o, int lanes, const char *mmproj, uint32_t vision_tokens)
{
  if (!out || !cap || !files || !files->model || !o)
    return false;
  out[0] = '\0';
  struct stat st;
  if (stat(files->model, &st) != 0)
    return false;
  char dir[PATH_MAX];
  if (!resolve_cache_dir(cache_dir, dir))
    return false;
  sweep_stale_tmp(dir);
  bool ok = true;
  uint64_t h = FNV_SEED;
  h = mix_str(h, OSMOS_VERSION);
  h = mix_str(h, gpu_id ? gpu_id : "");
  h = hash_model_shards(h, files->model, &ok);
  h = mix_canon_str(h, files->model);
  h = mix_canon_str(h, files->table);
  h = hash_path_depth(h, files->table, 0, &ok);
  h = mix_canon_str(h, files->overlay);
  h = hash_path_depth(h, files->overlay, 0, &ok);
  h = mix_canon_str(h, files->lsa);
  h = hash_path_depth(h, files->lsa, 0, &ok);
  h = mix_canon_str(h, files->adapter);
  h = hash_path_depth(h, files->adapter, 0, &ok);
  if (files->adapter)
  {
    const float as = o->adapter_strength == 0.0f ? 0.0f : o->adapter_strength;
    uint32_t as_bits = 0;
    memcpy(&as_bits, &as, sizeof as_bits);
    const uint64_t ad_nums[] = {as_bits, o->adapter_rank};
    h = fnv(ad_nums, sizeof ad_nums, h);
    h = mix_str(h, o->adapter_layers);
  }
  h = mix_canon_str(h, o->picks);
  h = hash_path_depth(h, o->picks, 0, &ok);
  if (o->drafter && strcmp(o->drafter, "inline") != 0)
  {
    h = mix_canon_str(h, o->drafter);
    h = hash_path_depth(h, o->drafter, 1, &ok);
  }
  else
    h = mix_str(h, o->drafter);
  if (o->drafter_feature)
    h = mix_str(h, o->drafter_feature);
  h = mix_canon_str(h, o->npu);
  h = hash_path_depth(h, o->npu, 1, &ok);
  h = mix_str(h, o->rope_stages);
  uint32_t share_bits = 0;
  memcpy(&share_bits, &o->npu_share, sizeof share_bits);
  const uint64_t nums[] = {(uint64_t)lanes,           o->max_ctx,     o->max_tokens,       o->fill,
                           o->kv_tokens,              o->kv_bytes,    share_bits,          (uint64_t)o->no_guess,
                           (uint64_t)o->stream_ngram, (uint64_t)o->kv_q8, (uint64_t)o->profile, (uint64_t)o->no_int8,
                           (uint64_t)o->int4,         o->keep,            (uint64_t)o->vision,
                           (uint64_t)o->int4_dense,   (uint64_t)o->kv_q4, (uint64_t)(o->cpu_threads > 0 ? o->cpu_threads : 0),
                           (uint64_t)o->dense_quant};
  h = fnv(nums, sizeof nums, h);
  if (o->calib && o->calib[0])
  {
    h = mix_canon_str(h, o->calib);
    h = hash_path_depth(h, o->calib, 0, &ok);
  }
  if (o->devices)
    h = mix_str(h, o->devices);
  if (o->recur)
  {
    const float cd = o->recur_cd == 0.0f ? 0.0f : o->recur_cd;
    const bool cd_first = cd != 0.0f && o->recur_cd_first;
    uint32_t cd_bits = 0;
    memcpy(&cd_bits, &cd, sizeof cd_bits);
    const uint64_t recur_nums[] = {o->recur_passes, cd_bits, (uint64_t)cd_first, (uint64_t)o->recur_prompt_split};
    h = mix_canon_str(h, o->recur);
    h = hash_path_depth(h, o->recur, FIT_HINT_SUBDIR_DEPTH, &ok);
    h = fnv(recur_nums, sizeof recur_nums, h);
    const size_t rl = strlen(o->recur);
    if (rl > 12 && !strcmp(o->recur + rl - 12, ".safetensors"))
    {
      char sidecar[PATH_MAX];
      const int sw = snprintf(sidecar, sizeof sidecar, "%.*s.json", (int)(rl - 12), o->recur);
      if (sw > 0 && (size_t)sw < sizeof sidecar)
        h = fnv_file(sidecar, h);
    }
  }
  if (mmproj)
  {
    h = mix_canon_str(h, mmproj);
    h = hash_path_depth(h, mmproj, 0, &ok);
    h = fnv(&vision_tokens, sizeof vision_tokens, h);
  }
  if (!ok)
    return false;
  const int w = snprintf(out, cap, "%s/osmos-fit-%016llx", dir, (unsigned long long)h);
  if (w <= 0 || (size_t)w >= cap)
    return out[0] = '\0', false;
  return true;
}

static uint64_t hint_checksum(const uint64_t v[5])
{
  const uint64_t ver = FIT_HINT_VERSION;
  return fnv(v, 5 * sizeof *v, fnv(&ver, sizeof ver, FNV_SEED));
}

bool serve_fit_hint_read(const char *path, FitHint *hint_out)
{
  if (!path || !path[0] || !hint_out)
    return false;
  const int fd = open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0)
    return false;
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size <= 0 || st.st_size > FIT_HINT_MAX_BYTES)
  {
    close(fd);
    return false;
  }
  char buf[FIT_HINT_MAX_BYTES + 1];
  const ssize_t n = read(fd, buf, (size_t)st.st_size);
  close(fd);
  if (n != st.st_size)
    return false;
  buf[n] = '\0';
  bool ok = strncmp(buf, "v2 ", 3) == 0 && memchr(buf, '\0', (size_t)n) == NULL;
  uint64_t v[5] = {0};
  const uint64_t lim = (uint64_t)INT64_MAX / 2;
  const char *p = buf + 3;
  for (int i = 0; ok && i < 5; i++)
  {
    while (*p == ' ')
      p++;
    if (*p < '0' || *p > '9')
      ok = false;
    else
    {
      char *end = NULL;
      errno = 0;
      const unsigned long long x = strtoull(p, &end, 10);
      if (errno || end == p || (i < 4 ? x > lim : x > 1) || (*end != ' ' && *end != '\n'))
        ok = false;
      else
        v[i] = (uint64_t)x, p = end;
    }
  }
  while (ok && *p == ' ')
    p++;
  if (ok)
  {
    const size_t hl = strspn(p, "0123456789abcdef");
    if (hl != 16 || (p[16] != '\n' && p[16] != '\0') || (p[16] == '\n' && p[17] != '\0'))
      ok = false;
    else
    {
      const uint64_t got = strtoull(p, NULL, 16);
      ok = got == hint_checksum(v) && v[0] > 0 && v[1] > 0 && v[1] != FIT_BUDGET_NOW;
    }
  }
  if (!ok)
  {
    out("NOTE sizing: removing corrupt fit hint (%s)\n", path);
    (void)unlink(path);
    return false;
  }
  *hint_out = (FitHint){v[0], v[1], v[2], v[3], v[4] != 0};
  return true;
}

bool serve_fit_hint_write(const char *path, const FitHint *hint)
{
  if (!path || !path[0] || !hint || !hint->dense_room || !hint->budget || hint->budget == FIT_BUDGET_NOW)
    return false;
  char tmp[PATH_MAX + 64];
  const int tw = snprintf(tmp, sizeof tmp, "%s.%ld.XXXXXX.tmp", path, (long)getpid());
  if (tw <= 0 || (size_t)tw >= sizeof tmp)
    return false;
  const int fd = mkostemps(tmp, 4, O_CLOEXEC);
  if (fd < 0)
    return false;
  const uint64_t v[5] = {hint->dense_room, hint->budget, hint->start_room, hint->room, hint->capped ? 1ull : 0ull};
  const uint64_t sum = hint_checksum(v);
  FILE *w = fdopen(fd, "w");
  if (!w)
  {
    close(fd), (void)unlink(tmp);
    return false;
  }
  const bool wrote = fprintf(w, "v2 %llu %llu %llu %llu %llu %016llx\n", (unsigned long long)v[0],
                             (unsigned long long)v[1], (unsigned long long)v[2], (unsigned long long)v[3],
                             (unsigned long long)v[4], (unsigned long long)sum) > 0 &&
                     fflush(w) == 0 && fsync(fileno(w)) == 0;
  const bool closed = fclose(w) == 0;
  if (!wrote || !closed || rename(tmp, path) != 0)
  {
    (void)unlink(tmp);
    return false;
  }
  const char *slash = strrchr(path, '/');
  if (slash && slash > path)
  {
    char dir[PATH_MAX];
    const size_t dl = (size_t)(slash - path);
    if (dl < sizeof dir)
    {
      memcpy(dir, path, dl), dir[dl] = '\0';
      const int dfd = open(dir, O_RDONLY | O_DIRECTORY | O_CLOEXEC);
      if (dfd >= 0)
        (void)fsync(dfd), close(dfd);
    }
  }
  return true;
}
