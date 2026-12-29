/*
 * Search of the seeds of Steghide (see steghide_search in stego_tools.py).
 *
 * For each seed of [start, start+count), the first embedded bits are
 * computed with the generator of Steghide (value = A*value + C) and the
 * selection k = j + floor((n-j) * value/2^32), and the seed is discarded at
 * the first bit that differs from the magic number and version 0. The rare
 * repetitions of the selection are ignored here: the candidates are then
 * checked exactly in Python.
 *
 * Built by Aletheia on first use: cc -O3 -shared -fPIC
 */

#include <stdint.h>

#define STEGHIDE_A 1367208549u
#define STEGHIDE_C 1u
#define STEGHIDE_MAGIC 0x73688Du
#define NBITS_EXPECTED 25

int steghide_scan(const uint8_t *values, uint32_t n, int spv, int mod,
                  uint64_t start, uint64_t count, uint32_t *out, int maxout)
{
    int nbits = (mod == 2) ? 1 : 2;
    uint8_t expected[NBITS_EXPECTED];
    int found = 0;
    uint64_t s;

    if (n < (uint32_t)(spv*NBITS_EXPECTED))
        return 0;
    for (int i = 0; i < 24; i++)
        expected[i] = (STEGHIDE_MAGIC >> i) & 1;
    expected[24] = 0;

    for (s = start; s < start + count; s++) {
        uint32_t v = (uint32_t)s;
        uint32_t j = 0;
        int bit = 0, ok = 1;
        while (ok && bit < NBITS_EXPECTED) {
            unsigned ev = 0;
            for (int t = 0; t < spv; t++) {
                v = STEGHIDE_A * v + STEGHIDE_C;
                uint64_t k = j + (uint64_t)((double)(n - j) * ((double)v / 4294967296.0));
                if (k > n - 1)
                    k = n - 1;
                ev += values[k];
                j++;
            }
            ev %= (unsigned)mod;
            for (int b = 0; b < nbits && bit < NBITS_EXPECTED; b++, bit++) {
                if (((ev >> b) & 1u) != expected[bit]) {
                    ok = 0;
                    break;
                }
            }
        }
        if (ok) {
            if (found < maxout)
                out[found] = (uint32_t)s;
            found++;
        }
    }
    return found;
}
