#ifndef OSMOS_MEM_FD_IO_H
#define OSMOS_MEM_FD_IO_H
/* full EINTR-retrying pread helper shared across src/mem/ and src/model/ */
#include <errno.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <unistd.h>

static inline bool fd_pread_full(int fd, void *dst, uint64_t len, uint64_t off)
{
  uint64_t got = 0;
  while (got < len)
  {
    const ssize_t n = pread(fd, (uint8_t *)dst + got, (size_t)(len - got), (off_t)(off + got));
    if (n < 0)
    {
      if (errno == EINTR)
        continue;
      return false;
    }
    if (n == 0)
      return false;
    got += (uint64_t)n;
  }
  return true;
}

#endif
