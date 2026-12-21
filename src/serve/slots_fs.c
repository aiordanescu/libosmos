/* safe dirfd/openat file I/O, per-identity flock, atomic writes and directory indexing (slots_impl.h) */
#define _DEFAULT_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include "slots_impl.h"

static bool join_name(const char *stem, const char *ext, char *out, size_t cap)
{
  const int w = snprintf(out, cap, "%s%s", stem, ext);
  return w > 0 && (size_t)w < cap;
}

static bool has_ext(const char *name, const char *ext)
{
  const size_t a = strlen(name), b = strlen(ext);
  return a > b && !strcmp(name + a - b, ext);
}

static bool valid_stem(const char *stem, size_t len)
{
  if (len != 37 || memcmp(stem, "slot-", 5) != 0)
    return false;
  for (size_t i = 5; i < 37; i++)
  {
    const char c = stem[i];
    if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f')))
      return false;
  }
  return true;
}

void slots_dir_sync(const Slots *s)
{
  if (s && s->dirfd >= 0)
    (void)fsync(s->dirfd);
}

bool slots_dir_open(Slots *s, char *err)
{
  if (mkdir(s->dir, 0700) != 0 && errno != EEXIST)
    return slots_fail(err, "the folder cannot be made");
  const int dfd = open(s->dir, O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC);
  if (dfd < 0)
    return slots_fail(err, errno == ELOOP || errno == ENOTDIR ? "the slot path is not a directory"
                                                              : "the folder cannot be read");
  struct stat st;
  if (fstat(dfd, &st) != 0 || !S_ISDIR(st.st_mode))
    return close(dfd), slots_fail(err, "the folder cannot be read");
  char lock_name[48];
  snprintf(lock_name, sizeof lock_name, ".lock-%016llx", (unsigned long long)s->o.identity);
  const int lfd = openat(dfd, lock_name, O_CREAT | O_RDWR | O_NOFOLLOW | O_CLOEXEC, 0600);
  if (lfd < 0)
    return close(dfd), slots_fail(err, "the slot folder lock cannot be opened");
  if (flock(lfd, LOCK_EX | LOCK_NB) != 0)
  {
    const int e = errno;
    close(lfd), close(dfd);
    return slots_fail(err, e == EWOULDBLOCK || e == EAGAIN
                               ? "another server with this model identity already holds this slot folder"
                               : "the slot folder lock failed");
  }
  s->dirfd = dfd, s->lockfd = lfd;
  return true;
}

void slots_dir_close(Slots *s)
{
  if (s->lockfd >= 0)
    close(s->lockfd), s->lockfd = -1;
  if (s->dirfd >= 0)
    close(s->dirfd), s->dirfd = -1;
}

void slots_unlink_entry_fd(int dirfd, const char *name)
{
  if (dirfd < 0)
    return;
  char fn[SLOTS_NAME_CAP + 16];
  if (join_name(name, ".bin", fn, sizeof fn))
    (void)unlinkat(dirfd, fn, 0);
  if (join_name(name, ".meta", fn, sizeof fn))
    (void)unlinkat(dirfd, fn, 0);
}

void slots_unlink_entry(const Slots *s, const char *name) { slots_unlink_entry_fd(s->dirfd, name); }

FILE *slots_open_tmp_seq(int dirfd, const char *target, uint64_t seq, char *tmp, size_t cap)
{
  if (dirfd < 0)
    return NULL;
  for (int attempt = 0; attempt < 8; attempt++)
  {
    const int w = snprintf(tmp, cap, "%s.%ld.%llu.%d.tmp", target, (long)getpid(), (unsigned long long)seq, attempt);
    if (w <= 0 || (size_t)w >= cap)
      return NULL;
    const int fd = openat(dirfd, tmp, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0)
    {
      if (errno == EEXIST)
        continue;
      return NULL;
    }
    FILE *f = fdopen(fd, "wb");
    if (!f)
    {
      close(fd);
      (void)unlinkat(dirfd, tmp, 0);
      return NULL;
    }
    return f;
  }
  return NULL;
}

FILE *slots_open_tmp(Slots *s, const char *target, char *tmp, size_t cap)
{
  return slots_open_tmp_seq(s->dirfd, target, ++s->tmp_seq, tmp, cap);
}

bool slots_commit_tmp_fd(int dirfd, FILE *f, const char *tmp, const char *target, bool ok)
{
  if (!f)
    return false;
  /* Transient KV cache: atomic tmp + renameat without per-turn fsync (dir synced on slots_flush) */
  if (ok && fflush(f) != 0)
    ok = false;
  if (fclose(f) != 0)
    ok = false;
  if (!ok || renameat(dirfd, tmp, dirfd, target) != 0)
  {
    (void)unlinkat(dirfd, tmp, 0);
    return false;
  }
  return true;
}

bool slots_commit_tmp(const Slots *s, FILE *f, const char *tmp, const char *target, bool ok)
{
  return slots_commit_tmp_fd(s->dirfd, f, tmp, target, ok);
}

bool slots_write_bin_fd(int dirfd, const char *name, uint64_t seq, const void *buf, uint64_t bytes)
{
  char target[SLOTS_NAME_CAP + 16], tmp[SLOTS_NAME_CAP + 64];
  if (!join_name(name, ".bin", target, sizeof target))
    return false;
  FILE *f = slots_open_tmp_seq(dirfd, target, seq, tmp, sizeof tmp);
  if (!f)
    return false;
  const bool ok = fwrite(buf, 1, bytes, f) == bytes;
  return slots_commit_tmp_fd(dirfd, f, tmp, target, ok);
}

bool slots_write_bin(Slots *s, const char *name, const void *buf, uint64_t bytes)
{
  return slots_write_bin_fd(s->dirfd, name, ++s->tmp_seq, buf, bytes);
}

/* zero-copy streaming .meta write: incremental FNV over Meta + tokens, written directly without temp buffer */
bool slots_write_meta_fd(int dirfd, uint64_t identity, const char *name, uint64_t seq, const int32_t *tokens,
                         uint32_t n, uint64_t bytes, uint64_t used)
{
  char target[SLOTS_NAME_CAP + 16], tmp[SLOTS_NAME_CAP + 64];
  if (!join_name(name, ".meta", target, sizeof target))
    return false;
  const Meta m = {SLOTS_META_MAGIC, identity, bytes, used, n, 0};
  const uint64_t tb = (uint64_t)n * sizeof *tokens;
  uint64_t sum = fnv(&m, sizeof m, FNV_SEED);
  sum = fnv(tokens, tb, sum);
  FILE *f = slots_open_tmp_seq(dirfd, target, seq, tmp, sizeof tmp);
  if (!f)
    return false;
  const bool ok = fwrite(&m, sizeof m, 1, f) == 1 && fwrite(tokens, 1, tb, f) == tb &&
                  fwrite(&sum, sizeof sum, 1, f) == 1;
  return slots_commit_tmp_fd(dirfd, f, tmp, target, ok);
}

bool slots_write_meta(Slots *s, const Entry *e)
{
  return slots_write_meta_fd(s->dirfd, s->o.identity, e->name, ++s->tmp_seq, e->tokens, e->n, e->bytes, e->used);
}

FILE *slots_open_bin_read(const Slots *s, const char *name)
{
  char fn[SLOTS_NAME_CAP + 16];
  if (s->dirfd < 0 || !join_name(name, ".bin", fn, sizeof fn))
    return NULL;
  const int fd = openat(s->dirfd, fn, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0)
    return NULL;
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode))
    return close(fd), NULL;
  FILE *f = fdopen(fd, "rb");
  if (!f)
    close(fd);
  return f;
}

/* a .meta read and verified: fstat regular+size before malloc, checksum checked BEFORE declaring *foreign */
static bool read_meta(const Slots *s, const char *fn, Meta *m, int32_t **tokens, bool *foreign)
{
  *foreign = false;
  *tokens = NULL;
  const int fd = openat(s->dirfd, fn, O_RDONLY | O_NOFOLLOW | O_CLOEXEC);
  if (fd < 0)
    return false;
  struct stat st;
  if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < (off_t)(sizeof *m + sizeof(uint64_t)))
    return close(fd), false;
  FILE *f = fdopen(fd, "rb");
  if (!f)
    return close(fd), false;
  bool ok = fread(m, sizeof *m, 1, f) == 1 && m->magic == SLOTS_META_MAGIC && m->pad == 0 && m->bytes > 0 &&
            m->n > 0 && m->n <= SLOTS_META_MAX_TOKENS;
  const uint64_t tb = ok ? (uint64_t)m->n * sizeof **tokens : 0;
  ok = ok && (uint64_t)st.st_size == sizeof *m + tb + sizeof(uint64_t);
  *tokens = ok ? malloc(tb) : NULL;
  uint64_t sum = 0;
  ok = ok && *tokens && fread(*tokens, 1, tb, f) == tb && fread(&sum, sizeof sum, 1, f) == 1 && fgetc(f) == EOF;
  fclose(f);
  if (ok)
  {
    uint64_t h = fnv(m, sizeof *m, FNV_SEED);
    h = fnv(*tokens, tb, h);
    ok = h == sum;
  }
  if (!ok)
    return free(*tokens), *tokens = NULL, false;
  if (m->identity != s->o.identity)
    return free(*tokens), *tokens = NULL, *foreign = true, false;
  return true;
}

/* a file older than an hour (or negative pre-1970 mtime): another server's write would be newer */
static bool stale_at(int dirfd, const char *fn, uint64_t now)
{
  struct stat st;
  if (fstatat(dirfd, fn, &st, AT_SYMLINK_NOFOLLOW) != 0)
    return false;
  if (st.st_mtim.tv_sec < 0)
    return true;
  const uint64_t m = (uint64_t)st.st_mtim.tv_sec * 1000000000ull + (uint64_t)st.st_mtim.tv_nsec;
  return now > m && now - m > SLOTS_STALE_NS;
}

static DIR *open_dir_scan(int dirfd)
{
  const int dupfd = openat(dirfd, ".", O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (dupfd < 0)
    return NULL;
  DIR *d = fdopendir(dupfd);
  if (!d)
    close(dupfd);
  return d;
}

bool slots_index_dir(Slots *s, char *err)
{
  DIR *d = open_dir_scan(s->dirfd);
  if (!d)
    return slots_fail(err, "the folder cannot be read");
  const uint64_t now = slots_now_ns();
  for (struct dirent *de; (de = readdir(d));)
  {
    const char *nm = de->d_name;
    if (strncmp(nm, "slot-", 5) != 0)
      continue;
    if (has_ext(nm, ".tmp"))
    {
      if (stale_at(s->dirfd, nm, now))
        (void)unlinkat(s->dirfd, nm, 0);
      continue;
    }
    if (!has_ext(nm, ".meta"))
      continue;
    const size_t ls = strlen(nm) - strlen(".meta");
    if (!valid_stem(nm, ls))
    {
      (void)unlinkat(s->dirfd, nm, 0);
      continue;
    }
    char stem[SLOTS_NAME_CAP], bin_fn[SLOTS_NAME_CAP + 16];
    memcpy(stem, nm, ls), stem[ls] = 0;
    if (!join_name(stem, ".bin", bin_fn, sizeof bin_fn))
      continue;
    Meta m;
    int32_t *t = NULL;
    bool foreign = false;
    struct stat st;
    bool ok = read_meta(s, nm, &m, &t, &foreign);
    if (foreign)
      continue;
    ok = ok && fstatat(s->dirfd, bin_fn, &st, AT_SYMLINK_NOFOLLOW) == 0 && S_ISREG(st.st_mode) && st.st_size >= 0 &&
         (uint64_t)st.st_size == m.bytes;
    if (ok)
    {
      char want[SLOTS_NAME_CAP];
      slots_name_of(s, t, m.n, want);
      ok = !strcmp(stem, want); /* reject renamed/aliased .meta files */
    }
    const bool future_bad = ok && m.used > now && m.used - now > SLOTS_FUTURE_SKEW_NS;
    if (ok && s->o.days > 0)
    {
      if (future_bad || (now > m.used && (double)(now - m.used) > s->o.days * 86400e9))
        ok = false;
    }
    if (!ok)
    {
      free(t);
      slots_unlink_entry(s, stem);
      continue;
    }
    if (!slots_grow(s))
    {
      free(t), closedir(d);
      return slots_fail(err, "out of memory");
    }
    const uint64_t clamped_used = m.used > now ? now : m.used;
    if (clamped_used > s->last_stamp)
      s->last_stamp = clamped_used;
    Entry *e = &s->e[s->n++];
    *e = (Entry){t, m.n, NULL, NULL, m.bytes, clamped_used, {0}};
    memcpy(e->name, stem, ls + 1);
    s->dir_bytes += m.bytes;
  }
  closedir(d);
  /* pass 2: orphan .bin files (check faccessat before scanning s->e[] to stay O(N)) */
  if (!(d = open_dir_scan(s->dirfd)))
    return slots_fail(err, "the folder cannot be read");
  for (struct dirent *de; (de = readdir(d));)
  {
    const char *nm = de->d_name;
    if (strncmp(nm, "slot-", 5) != 0 || !has_ext(nm, ".bin"))
      continue;
    const size_t ls = strlen(nm) - 4;
    if (ls >= SLOTS_NAME_CAP)
      continue;
    char mf[SLOTS_NAME_CAP + 16];
    snprintf(mf, sizeof mf, "%.*s.meta", (int)ls, nm);
    if (faccessat(s->dirfd, mf, F_OK, AT_SYMLINK_NOFOLLOW) == 0)
      continue;
    bool known = false;
    for (uint32_t i = 0; i < s->n && !known; i++)
      known = strlen(s->e[i].name) == ls && !memcmp(s->e[i].name, nm, ls);
    if (!known && stale_at(s->dirfd, nm, now))
      (void)unlinkat(s->dirfd, nm, 0);
  }
  closedir(d);
  slots_trim_dir(s, -1);
  return true;
}
