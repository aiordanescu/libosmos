#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "osmos/gpu/state_parts.h"

/* state_parts_hash (0.34.3): a saved state's and a mark's sum - a damaged one refused, never loaded. each of a word's
   bits, its top ones too (an fp16/bf16 element's sign), moves the sum, alone and in pairs in the same lane; the sum the
   same however the bytes arrive (the save's and load's STATE_CHUNK pieces, a tail not a whole block) */

enum
{
  kBytes = 4096 + 19,                            /* whole blocks and a tail */
  kWords = (kBytes / 8) & ~3,                    /* the words of the whole blocks: 4 lanes */
  kLanes = STATE_PARTS_HASH_BLOCK / 8,           /* a block's words, one a lane */
  kPairStride = kLanes * 50,                     /* two words of one lane, 50 blocks apart */
};

static uint64_t sum_of(const uint8_t *b) { return state_parts_hash(b, kBytes); }

static void flip(uint8_t *b, size_t word, unsigned bit) { b[word * 8 + bit / 8] ^= (uint8_t)(1u << (bit % 8)); }

int main(void)
{
  printf("[test_state_hash] start\n");
  uint8_t *b = malloc(kBytes);
  assert(b);
  for (size_t i = 0; i < kBytes; i++)
    b[i] = (uint8_t)(i * 131 + 17);
  const uint64_t base = sum_of(b);

  /* every bit of a word, alone */
  for (size_t w = 0; w < kLanes * 2; w++)
    for (unsigned bit = 0; bit < 64; bit++)
    {
      flip(b, w, bit);
      assert(sum_of(b) != base);
      flip(b, w, bit);
    }
  /* the same bit of two words in one lane (the top bits: a multiply only carries upward, so a plain word FNV cancels
     these) */
  for (unsigned bit = 0; bit < 64; bit++)
    for (size_t w = 0; w + kPairStride < (size_t)kWords; w += kPairStride / 2 + 1)
    {
      flip(b, w, bit), flip(b, w + kPairStride, bit);
      assert(sum_of(b) != base);
      flip(b, w, bit), flip(b, w + kPairStride, bit);
    }
  /* a tail byte's every bit */
  for (unsigned bit = 0; bit < 8; bit++)
  {
    b[kBytes - 1] ^= (uint8_t)(1u << bit);
    assert(sum_of(b) != base);
    b[kBytes - 1] ^= (uint8_t)(1u << bit);
  }
  printf("  every bit alone, same-lane pairs of each bit, the tail's: each moves the sum\n");

  /* the same sum however the bytes are cut */
  const size_t cuts[] = {1, 7, 31, 32, 33, 100, 1000};
  for (size_t c = 0; c < sizeof cuts / sizeof *cuts; c++)
  {
    StatePartsHash h;
    state_parts_hash_init(&h);
    for (size_t at = 0; at < kBytes; at += cuts[c])
    {
      state_parts_hash_update(&h, NULL, 0); /* empty update with partial tail must be a clean no-op */
      state_parts_hash_update(&h, b + at, kBytes - at < cuts[c] ? kBytes - at : cuts[c]);
    }
    assert(state_parts_hash_final(&h) == base);
  }
  printf("  pieces of 1..1000 bytes: the one sum\n");
  free(b);
  printf("[test_state_hash] ok\n");
  return 0;
}
