// Real-world kernels for the hardware corpus, compiled by gcc and clang at several optimization
// and ISA levels (programs.py) so the emulator sees the instruction mixes compilers actually
// emit: vectorized loops, jump tables, magic-number division, bit tricks, recursion.
//
// Freestanding: no libc. Every kernel has the signature
//   uint64_t kernel(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg)
// with `in` pointing at 64 KiB of seeded data, `out` at zeroed memory, and returns a value
// that depends on everything it computed. Inputs must not provoke undefined behavior: the
// hardware result is the oracle, so a kernel that depends on an unspecified value (ctz of
// zero, signed overflow, uninitialized memory) would make the oracle wrong.

#include <stddef.h>
#include <stdint.h>

#define KERNEL __attribute__((noinline, used)) uint64_t
#define MIN(a, b) ((a) < (b) ? (a) : (b))

// The compilers may call these for struct copies and loop idioms.
__attribute__((used)) void *memcpy(void *restrict d, const void *restrict s, size_t n) {
    uint8_t *dp = d;
    const uint8_t *sp = s;
    while (n--) *dp++ = *sp++;
    return d;
}
__attribute__((used)) void *memmove(void *d, const void *s, size_t n) {
    uint8_t *dp = d;
    const uint8_t *sp = s;
    if (dp < sp)
        while (n--) *dp++ = *sp++;
    else
        while (n--) dp[n] = sp[n];
    return d;
}
__attribute__((used)) void *memset(void *d, int c, size_t n) {
    uint8_t *dp = d;
    while (n--) *dp++ = (uint8_t)c;
    return d;
}
__attribute__((used)) int memcmp(const void *a, const void *b, size_t n) {
    const uint8_t *x = a, *y = b;
    for (; n; n--, x++, y++)
        if (*x != *y) return *x - *y;
    return 0;
}

// libm, for the builds that do not inline the builtins (-O0, or no SSE4.1 for floor/ceil).
__attribute__((used)) double sqrt(double x) {
    __asm__("sqrtsd %1, %0" : "=x"(x) : "x"(x));
    return x;
}
__attribute__((used)) long double sqrtl(long double x) {
    __asm__("fsqrt" : "+t"(x));
    return x;
}
__attribute__((used)) double floor(double x) {
    if (!(x > -4503599627370496.0 && x < 4503599627370496.0)) return x;
    double t = (double)(int64_t)x;
    return t > x ? t - 1 : t;
}
__attribute__((used)) double ceil(double x) {
    if (!(x > -4503599627370496.0 && x < 4503599627370496.0)) return x;
    double t = (double)(int64_t)x;
    return t < x ? t + 1 : t;
}

static uint64_t load64(const uint8_t *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}
static uint32_t load32(const uint8_t *p) {
    uint32_t v;
    memcpy(&v, p, 4);
    return v;
}
static uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}

KERNEL k_sort_insertion(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)arg;
    n = MIN(n, 300);
    int32_t *a = (int32_t *)out;
    for (uint64_t i = 0; i < n; i++) a[i] = (int32_t)load32(in + 4 * i);
    for (uint64_t i = 1; i < n; i++) {
        int32_t key = a[i];
        int64_t j = (int64_t)i - 1;
        while (j >= 0 && a[j] > key) {
            a[j + 1] = a[j];
            j--;
        }
        a[j + 1] = key;
    }
    return a[0] ^ ((uint64_t)a[n ? n - 1 : 0] << 32);
}

static void quicksort(uint64_t *a, int64_t lo, int64_t hi) {
    while (lo < hi) {
        uint64_t pivot = a[lo + (hi - lo) / 2];
        int64_t i = lo, j = hi;
        while (i <= j) {
            while (a[i] < pivot) i++;
            while (a[j] > pivot) j--;
            if (i <= j) {
                uint64_t t = a[i];
                a[i++] = a[j];
                a[j--] = t;
            }
        }
        if (j - lo < hi - i) {
            quicksort(a, lo, j);
            lo = i;
        } else {
            quicksort(a, i, hi);
            hi = j;
        }
    }
}

KERNEL k_sort_quick(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    n = MIN(n, 2000);
    uint64_t *a = (uint64_t *)out;
    for (uint64_t i = 0; i < n; i++) a[i] = load64(in + 8 * i) >> (arg & 63);
    quicksort(a, 0, (int64_t)n - 1);
    uint64_t h = 0;
    for (uint64_t i = 0; i < n; i++) h = mix(h, a[i]);
    return h;
}

KERNEL k_sort_merge(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)arg;
    n = MIN(n, 2048);
    uint32_t *a = (uint32_t *)out, *b = a + 2048;
    for (uint64_t i = 0; i < n; i++) a[i] = load32(in + 4 * i);
    for (uint64_t width = 1; width < n; width *= 2) {
        for (uint64_t lo = 0; lo < n; lo += 2 * width) {
            uint64_t mid = MIN(lo + width, n), hi = MIN(lo + 2 * width, n);
            uint64_t i = lo, j = mid, k = lo;
            while (i < mid && j < hi) b[k++] = a[i] <= a[j] ? a[i++] : a[j++];
            while (i < mid) b[k++] = a[i++];
            while (j < hi) b[k++] = a[j++];
        }
        uint32_t *t = a;
        a = b;
        b = t;
    }
    uint64_t h = 0;
    for (uint64_t i = 0; i < n; i++) h = h * 31 + a[i];
    return h;
}

KERNEL k_sort_radix(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)arg;
    n = MIN(n, 4096);
    uint32_t *a = (uint32_t *)out, *b = a + 4096;
    for (uint64_t i = 0; i < n; i++) a[i] = load32(in + 4 * i);
    for (int shift = 0; shift < 32; shift += 8) {
        uint32_t count[257] = {0};
        for (uint64_t i = 0; i < n; i++) count[((a[i] >> shift) & 0xff) + 1]++;
        for (int i = 0; i < 256; i++) count[i + 1] += count[i];
        for (uint64_t i = 0; i < n; i++) b[count[(a[i] >> shift) & 0xff]++] = a[i];
        uint32_t *t = a;
        a = b;
        b = t;
    }
    return a[0] + ((uint64_t)a[n / 2] << 20) + ((uint64_t)a[n - 1] << 40);
}

static uint32_t crc_table[256];
KERNEL k_crc32_table(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)out;
    (void)arg;
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = c & 1 ? 0xedb88320u ^ (c >> 1) : c >> 1;
        crc_table[i] = c;
    }
    uint32_t crc = ~0u;
    for (uint64_t i = 0; i < n; i++) crc = crc_table[(crc ^ in[i]) & 0xff] ^ (crc >> 8);
    return ~crc;
}

KERNEL k_crc32c_bitwise(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)out;
    (void)arg;
    n = MIN(n, 4096);
    uint32_t crc = ~0u;
    for (uint64_t i = 0; i < n; i++) {
        crc ^= in[i];
        for (int k = 0; k < 8; k++) crc = (crc >> 1) ^ (0x82f63b78u & -(crc & 1));
    }
    return ~crc;
}

KERNEL k_adler_fnv_murmur(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)out;
    uint32_t a = 1, b = 0;
    for (uint64_t i = 0; i < n; i++) {
        a = (a + in[i]) % 65521;
        b = (b + a) % 65521;
    }
    uint64_t fnv = 0xcbf29ce484222325ull;
    for (uint64_t i = 0; i < n; i++) fnv = (fnv ^ in[i]) * 0x100000001b3ull;
    uint64_t h = arg;
    for (uint64_t i = 0; i + 8 <= n; i += 8) {
        uint64_t k = load64(in + i);
        k *= 0x87c37b91114253d5ull;
        k = (k << 31) | (k >> 33);
        k *= 0x4cf5ad432745937full;
        h ^= k;
        h = ((h << 27) | (h >> 37)) * 5 + 0x52dce729;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    return ((uint64_t)b << 16 | a) ^ fnv ^ h;
}

static uint64_t rotl(uint64_t x, int b) { return (x << b) | (x >> (64 - b)); }
KERNEL k_siphash(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)out;
    uint64_t k0 = arg, k1 = ~arg;
    uint64_t v0 = 0x736f6d6570736575ull ^ k0, v1 = 0x646f72616e646f6dull ^ k1;
    uint64_t v2 = 0x6c7967656e657261ull ^ k0, v3 = 0x7465646279746573ull ^ k1;
#define SIPROUND                                                                              \
    do {                                                                                      \
        v0 += v1; v1 = rotl(v1, 13); v1 ^= v0; v0 = rotl(v0, 32);                             \
        v2 += v3; v3 = rotl(v3, 16); v3 ^= v2;                                                \
        v0 += v3; v3 = rotl(v3, 21); v3 ^= v0;                                                \
        v2 += v1; v1 = rotl(v1, 17); v1 ^= v2; v2 = rotl(v2, 32);                             \
    } while (0)
    uint64_t i = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t m = load64(in + i);
        v3 ^= m;
        SIPROUND;
        SIPROUND;
        v0 ^= m;
    }
    uint64_t last = n << 56;
    for (uint64_t j = 0; i + j < n; j++) last |= (uint64_t)in[i + j] << (8 * j);
    v3 ^= last;
    SIPROUND;
    SIPROUND;
    v0 ^= last;
    v2 ^= 0xff;
    SIPROUND;
    SIPROUND;
    SIPROUND;
    SIPROUND;
    return v0 ^ v1 ^ v2 ^ v3;
}

static const uint32_t SHA256_K[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
static uint32_t ror32(uint32_t x, int b) { return (x >> b) | (x << (32 - b)); }
KERNEL k_sha256(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)arg;
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                     0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    n &= ~63ull;
    for (uint64_t block = 0; block < n; block += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            const uint8_t *p = in + block + 4 * i;
            w[i] = (uint32_t)p[0] << 24 | p[1] << 16 | p[2] << 8 | p[3];
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = ror32(w[i - 15], 7) ^ ror32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = ror32(w[i - 2], 17) ^ ror32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t t1 = hh + (ror32(e, 6) ^ ror32(e, 11) ^ ror32(e, 25)) + ((e & f) ^ (~e & g)) +
                          SHA256_K[i] + w[i];
            uint32_t t2 = (ror32(a, 2) ^ ror32(a, 13) ^ ror32(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    }
    memcpy(out, h, 32);
    return (uint64_t)h[0] << 32 | h[7];
}

KERNEL k_base64(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)arg;
    static const char alphabet[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    n = MIN(n, 3000);
    uint64_t o = 0;
    for (uint64_t i = 0; i + 3 <= n; i += 3) {
        uint32_t v = in[i] << 16 | in[i + 1] << 8 | in[i + 2];
        out[o++] = alphabet[v >> 18];
        out[o++] = alphabet[(v >> 12) & 63];
        out[o++] = alphabet[(v >> 6) & 63];
        out[o++] = alphabet[v & 63];
    }
    // decode it back and check
    int8_t lookup[256];
    for (int i = 0; i < 256; i++) lookup[i] = -1;
    for (int i = 0; i < 64; i++) lookup[(uint8_t)alphabet[i]] = (int8_t)i;
    uint64_t errors = 0, back = o;
    for (uint64_t i = 0; i + 4 <= o; i += 4) {
        uint32_t v = (uint32_t)lookup[out[i]] << 18 | (uint32_t)lookup[out[i + 1]] << 12 |
                     (uint32_t)lookup[out[i + 2]] << 6 | (uint32_t)lookup[out[i + 3]];
        uint64_t src = i / 4 * 3;
        out[back++] = (uint8_t)(v >> 16);
        out[back++] = (uint8_t)(v >> 8);
        out[back++] = (uint8_t)v;
        errors += (uint8_t)(v >> 16) != in[src];
    }
    return o << 32 | errors;
}

KERNEL k_utf8(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)out;
    // fold random bytes toward plausible UTF-8, then validate and count code points
    uint8_t buf[4096];
    n = MIN(n, sizeof buf);
    for (uint64_t i = 0; i < n; i++) {
        uint8_t b = in[i];
        buf[i] = (arg & 1) ? (b < 0xc0 ? (b & 0x7f) : b) : b;
    }
    uint64_t points = 0, invalid = 0;
    for (uint64_t i = 0; i < n;) {
        uint8_t c = buf[i];
        int len = c < 0x80 ? 1 : c < 0xc2 ? 0 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : c < 0xf5 ? 4 : 0;
        if (!len || i + len > n) {
            invalid++;
            i++;
            continue;
        }
        int ok = 1;
        for (int k = 1; k < len; k++) ok &= (buf[i + k] & 0xc0) == 0x80;
        if (ok) {
            points++;
            i += len;
        } else {
            invalid++;
            i++;
        }
    }
    return points << 32 | invalid;
}

KERNEL k_itoa_atoi(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)arg;
    n = MIN(n / 8, 400);
    uint64_t o = 0, sum = 0;
    for (uint64_t i = 0; i < n; i++) {
        int64_t v = (int64_t)load64(in + 8 * i) >> (i % 60);
        char tmp[24];
        int len = 0;
        uint64_t u = v < 0 ? -(uint64_t)v : (uint64_t)v;
        do {
            tmp[len++] = (char)('0' + u % 10);
            u /= 10;
        } while (u);
        if (v < 0) out[o++] = '-';
        while (len) out[o++] = tmp[--len];
        out[o++] = ' ';
    }
    // parse it back, with a radix that is not a power of two too
    int64_t current = 0;
    int negative = 0;
    for (uint64_t i = 0; i < o; i++) {
        uint8_t c = out[i];
        if (c == '-') negative = 1;
        else if (c == ' ') {
            sum = sum * 7 + (uint64_t)(negative ? -current : current);
            current = 0;
            negative = 0;
        } else current = current * 10 + (c - '0');
    }
    return sum ^ o;
}

KERNEL k_divisions(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)out;
    n = MIN(n / 8, 1000);
    uint64_t h = 0;
    uint64_t divisor = (arg | 1) & 0xffffffff;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t x = load64(in + 8 * i);
        int64_t s = (int64_t)x;
        uint32_t x32 = (uint32_t)x;
        int32_t s32 = (int32_t)x;
        h = mix(h, x / 7 + x % 7 + x / 1000000007 + x32 / 3 + x32 % 641);
        h = mix(h, (uint64_t)(s / 13) + (uint64_t)(s % 13) + (uint64_t)(s32 / -5) + (uint64_t)(s32 % 9));
        h = mix(h, x / divisor + x % divisor + x32 / (uint32_t)(divisor | 2));
        if (s != INT64_MIN) h = mix(h, (uint64_t)(s / (int64_t)(divisor | 1)));
        h = mix(h, (uint64_t)(((unsigned __int128)x * 0xcccccccccccccccdull) >> 64));
    }
    return h;
}

KERNEL k_bignum_mul(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)arg;
    uint64_t words = MIN(n / 16, 48);
    const uint64_t *a = (const uint64_t *)in, *b = (const uint64_t *)(in + 8 * words);
    uint64_t *r = (uint64_t *)out;
    for (uint64_t i = 0; i < 2 * words; i++) r[i] = 0;
    for (uint64_t i = 0; i < words; i++) {
        unsigned __int128 carry = 0;
        for (uint64_t j = 0; j < words; j++) {
            unsigned __int128 t = (unsigned __int128)a[i] * b[j] + r[i + j] + carry;
            r[i + j] = (uint64_t)t;
            carry = t >> 64;
        }
        r[i + words] = (uint64_t)carry;
    }
    // and a subtraction with borrow
    uint64_t borrow = 0;
    for (uint64_t i = 0; i < words; i++) {
        unsigned __int128 t = (unsigned __int128)r[i] - a[i] - borrow;
        r[i] = (uint64_t)t;
        borrow = (uint64_t)(t >> 64) & 1;
    }
    uint64_t h = borrow;
    for (uint64_t i = 0; i < 2 * words; i++) h = mix(h, r[i]);
    return h;
}

KERNEL k_matmul_f32(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)arg;
    uint64_t size = MIN(n, 24);
    float a[24][24], b[24][24], c[24][24];
    for (uint64_t i = 0; i < size; i++)
        for (uint64_t j = 0; j < size; j++) {
            a[i][j] = (float)(int8_t)in[i * size + j] / 16.0f;
            b[i][j] = (float)(int8_t)in[1024 + i * size + j] * 0.25f;
        }
    for (uint64_t i = 0; i < size; i++)
        for (uint64_t j = 0; j < size; j++) {
            float s = 0;
            for (uint64_t k = 0; k < size; k++) s += a[i][k] * b[k][j];
            c[i][j] = s;
        }
    memcpy(out, c, sizeof c);
    uint64_t h = 0;
    for (uint64_t i = 0; i < size; i++)
        for (uint64_t j = 0; j < size; j++) {
            uint32_t bits;
            memcpy(&bits, &c[i][j], 4);
            h = mix(h, bits);
        }
    return h;
}

KERNEL k_matmul_f64(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)arg;
    uint64_t size = MIN(n, 20);
    double a[20][20], b[20][20], c[20][20];
    for (uint64_t i = 0; i < size; i++)
        for (uint64_t j = 0; j < size; j++) {
            a[i][j] = (double)(int32_t)load32(in + 4 * (i * size + j)) / 3.0;
            b[i][j] = (double)(int16_t)load32(in + 2048 + 4 * (i * size + j)) * 1e-3;
        }
    for (uint64_t i = 0; i < size; i++)
        for (uint64_t j = 0; j < size; j++) {
            double s = 0;
            for (uint64_t k = 0; k < size; k++) s += a[i][k] * b[k][j];
            c[i][j] = s;
        }
    memcpy(out, c, sizeof c);
    return (uint64_t)(int64_t)(c[0][0] * 1000.0) ^ (uint64_t)(int64_t)c[size - 1][size - 1];
}

KERNEL k_saxpy_dot(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    n = MIN(n, 2000);
    float *y = (float *)out;
    const float alpha = (float)(arg % 100) / 7.0f;
    for (uint64_t i = 0; i < n; i++) y[i] = (float)in[i] - 128.0f;
    for (uint64_t i = 0; i < n; i++) y[i] = alpha * ((float)in[i + 4096] * 0.5f) + y[i];
    double dot = 0;
    for (uint64_t i = 0; i < n; i++) dot += (double)y[i] * (double)in[i + 8192];
    float mn = y[0], mx = y[0];
    for (uint64_t i = 1; i < n; i++) {
        mn = y[i] < mn ? y[i] : mn;
        mx = y[i] > mx ? y[i] : mx;
    }
    return (uint64_t)(int64_t)dot ^ ((uint64_t)(int64_t)(mx - mn) << 40);
}

KERNEL k_mandelbrot(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)in;
    uint64_t size = MIN(n, 40);
    uint64_t total = 0;
    double scale = 3.0 / (double)size, shift = (double)(arg % 16) / 64.0;
    for (uint64_t y = 0; y < size; y++)
        for (uint64_t x = 0; x < size; x++) {
            double cr = (double)x * scale - 2.0 + shift, ci = (double)y * scale - 1.5;
            double zr = 0, zi = 0;
            int it = 0;
            while (it < 64 && zr * zr + zi * zi < 4.0) {
                double t = zr * zr - zi * zi + cr;
                zi = 2 * zr * zi + ci;
                zr = t;
                it++;
            }
            out[y * size + x] = (uint8_t)it;
            total += (uint64_t)it;
        }
    return total;
}

KERNEL k_sieve(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)in;
    (void)arg;
    uint64_t limit = MIN(n * 4, 60000);
    for (uint64_t i = 0; i < limit; i++) out[i] = 1;
    out[0] = out[1] = 0;
    for (uint64_t i = 2; i * i < limit; i++)
        if (out[i])
            for (uint64_t j = i * i; j < limit; j += i) out[j] = 0;
    uint64_t count = 0, last = 0;
    for (uint64_t i = 0; i < limit; i++)
        if (out[i]) {
            count++;
            last = i;
        }
    return count << 32 | last;
}

KERNEL k_hash_table(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)arg;
    uint64_t *keys = (uint64_t *)out;
    uint32_t *values = (uint32_t *)(out + 8 * 1024);
    n = MIN(n / 8, 700);
    for (uint64_t i = 0; i < 1024; i++) keys[i] = 0;
    uint64_t probes = 0;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t k = (load64(in + 8 * i) % 5000) + 1;  // repeats on purpose
        uint64_t slot = (k * 0x9e3779b97f4a7c15ull) >> 54;
        while (keys[slot] && keys[slot] != k) {
            slot = (slot + 1) & 1023;
            probes++;
        }
        keys[slot] = k;
        values[slot]++;
    }
    uint64_t h = probes;
    for (uint64_t i = 0; i < 1024; i++) h = mix(h, keys[i] * 3 + values[i]);
    return h;
}

KERNEL k_strings(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    // text over a small alphabet, then naive search, KMP and edit distance
    n = MIN(n, 2000);
    char *text = (char *)out;
    for (uint64_t i = 0; i < n; i++) text[i] = (char)('a' + in[i] % 4);
    text[n] = 0;
    char pattern[8];
    uint64_t plen = 3 + arg % 5;
    for (uint64_t i = 0; i < plen; i++) pattern[i] = (char)('a' + in[5000 + i] % 4);
    uint64_t naive = 0;
    for (uint64_t i = 0; i + plen <= n; i++) {
        uint64_t j = 0;
        while (j < plen && text[i + j] == pattern[j]) j++;
        naive += j == plen;
    }
    int64_t fail[8];
    fail[0] = -1;
    for (uint64_t i = 1; i < plen; i++) {
        int64_t k = fail[i - 1];
        while (k >= 0 && pattern[k + 1] != pattern[i]) k = fail[k];
        fail[i] = pattern[k + 1] == pattern[i] ? k + 1 : -1;
    }
    uint64_t kmp = 0;
    int64_t q = -1;
    for (uint64_t i = 0; i < n; i++) {
        while (q >= 0 && pattern[q + 1] != text[i]) q = fail[q];
        if (pattern[q + 1] == text[i]) q++;
        if (q == (int64_t)plen - 1) {
            kmp++;
            q = fail[q];
        }
    }
    uint64_t la = MIN(n, 60), lb = MIN(n / 2, 50);
    uint16_t row[61];
    for (uint64_t j = 0; j <= la; j++) row[j] = (uint16_t)j;
    for (uint64_t i = 1; i <= lb; i++) {
        uint16_t prev = row[0];
        row[0] = (uint16_t)i;
        for (uint64_t j = 1; j <= la; j++) {
            uint16_t cur = row[j];
            uint16_t cost = text[n - i] != text[j - 1];
            uint16_t best = prev + cost;
            if (row[j] + 1 < best) best = row[j] + 1;
            if (row[j - 1] + 1 < best) best = row[j - 1] + 1;
            row[j] = best;
            prev = cur;
        }
    }
    return naive << 40 | kmp << 20 | row[la];
}

KERNEL k_bits(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)out;
    (void)arg;
    n = MIN(n / 8, 1000);
    uint64_t h = 0;
    for (uint64_t i = 0; i < n; i++) {
        uint64_t x = load64(in + 8 * i) | 1ull << (i % 64);  // never zero for ctz/clz
        uint64_t r = x;
        r = (r >> 1 & 0x5555555555555555ull) | (r & 0x5555555555555555ull) << 1;
        r = (r >> 2 & 0x3333333333333333ull) | (r & 0x3333333333333333ull) << 2;
        r = (r >> 4 & 0x0f0f0f0f0f0f0f0full) | (r & 0x0f0f0f0f0f0f0f0full) << 4;
        r = __builtin_bswap64(r);
        h = mix(h, (uint64_t)__builtin_popcountll(x) | (uint64_t)__builtin_ctzll(x) << 8 |
                       (uint64_t)__builtin_clzll(x) << 16 | (uint64_t)__builtin_parityll(x) << 24);
        h = mix(h, r ^ (x & -x) ^ (x & (x - 1)) ^ (uint64_t)__builtin_bswap32((uint32_t)x));
        h = mix(h, (x >> (i % 64)) | (x << ((64 - i % 64) % 64)));
    }
    return h;
}

KERNEL k_rle_lz(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    // data with runs and repeats: low bits of the input
    uint8_t src[2048];
    n = MIN(n, sizeof src);
    for (uint64_t i = 0; i < n; i++) src[i] = in[i] & (arg & 1 ? 3 : 15);
    uint64_t o = 0;
    for (uint64_t i = 0; i < n;) {
        uint64_t best_len = 0, best_dist = 0;
        uint64_t start = i > 255 ? i - 255 : 0;
        for (uint64_t j = start; j < i; j++) {
            uint64_t len = 0;
            while (i + len < n && len < 18 && src[j + len] == src[i + len]) len++;
            if (len > best_len) {
                best_len = len;
                best_dist = i - j;
            }
        }
        if (best_len >= 3) {
            out[o++] = 0x80 | (uint8_t)(best_len - 3);
            out[o++] = (uint8_t)best_dist;
            i += best_len;
        } else {
            out[o++] = src[i++];
        }
    }
    // decompress and verify
    uint8_t *back = out + 4096;
    uint64_t b = 0;
    for (uint64_t i = 0; i < o;) {
        if (out[i] & 0x80) {
            uint64_t len = (out[i] & 0x7f) + 3, dist = out[i + 1];
            for (uint64_t k = 0; k < len; k++, b++) back[b] = back[b - dist];
            i += 2;
        } else back[b++] = out[i++];
    }
    return o << 32 | (b == n && !memcmp(back, src, n));
}

// A tiny bytecode interpreter: a switch the compilers turn into a jump table.
KERNEL k_vm(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)out;
    int64_t stack[64];
    int sp = 0;
    int64_t acc = (int64_t)arg;
    n = MIN(n, 5000);
    for (uint64_t pc = 0; pc < n; pc++) {
        uint8_t op = in[pc] % 12;
        switch (op) {
        case 0: if (sp < 64) stack[sp++] = acc; break;
        case 1: if (sp > 0) acc = stack[--sp]; break;
        case 2: acc += in[pc] >> 4; break;
        case 3: acc = (int64_t)((uint64_t)acc * 3); break;
        case 4: acc ^= acc >> 7; break;
        case 5: if (sp > 0) acc = (int64_t)((uint64_t)acc + (uint64_t)stack[sp - 1]); break;
        case 6: acc = acc < 0 ? -(acc + 1) : acc; break;
        case 7: acc = (int64_t)((uint64_t)acc << 1); break;
        case 8: if ((acc & 3) == 0 && pc + 2 < n) pc++; break;
        case 9: acc = acc / 3; break;
        case 10: acc = acc % 1000003; break;
        default: acc = ~acc; break;
        }
    }
    return (uint64_t)acc ^ (uint64_t)sp << 56;
}

static int queens(int n, int row, uint32_t cols, uint32_t d1, uint32_t d2) {
    if (row == n) return 1;
    int count = 0;
    uint32_t free = ~(cols | d1 | d2) & ((1u << n) - 1);
    while (free) {
        uint32_t bit = free & -free;
        free ^= bit;
        count += queens(n, row + 1, cols | bit, (d1 | bit) << 1, (d2 | bit) >> 1);
    }
    return count;
}
static uint64_t ackermann(uint64_t m, uint64_t n) {
    if (m == 0) return n + 1;
    if (n == 0) return ackermann(m - 1, 1);
    return ackermann(m - 1, ackermann(m, n - 1));
}
KERNEL k_recursion(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)in;
    (void)out;
    int size = 4 + (int)(arg % 5);
    return (uint64_t)queens(size, 0, 0, 0, 0) << 32 | ackermann(2, MIN(n, 200) % 50);
}

struct node {
    struct node *next;
    uint64_t value;
};
KERNEL k_linked_list(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)arg;
    n = MIN(n / 8, 1000);
    struct node *nodes = (struct node *)out, *head = 0;
    for (uint64_t i = 0; i < n; i++) {
        nodes[i].value = load64(in + 8 * i);
        // insert in sorted order
        struct node **p = &head;
        while (*p && (*p)->value < nodes[i].value) p = &(*p)->next;
        nodes[i].next = *p;
        *p = &nodes[i];
    }
    // reverse it
    struct node *prev = 0;
    while (head) {
        struct node *next = head->next;
        head->next = prev;
        prev = head;
        head = next;
    }
    uint64_t h = 0;
    for (struct node *p = prev; p; p = p->next) h = mix(h, p->value);
    return h;
}

KERNEL k_image(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    // 3x3 box blur, a histogram and a saturating brighten over an 8-bit image
    uint64_t width = 64, height = MIN(n / 64, 64);
    for (uint64_t y = 1; y + 1 < height; y++)
        for (uint64_t x = 1; x + 1 < width; x++) {
            uint32_t s = 0;
            for (int dy = -1; dy <= 1; dy++)
                for (int dx = -1; dx <= 1; dx++) s += in[(y + dy) * width + x + dx];
            out[y * width + x] = (uint8_t)(s / 9);
        }
    uint32_t histogram[256] = {0};
    for (uint64_t i = 0; i < width * height; i++) histogram[in[i]]++;
    uint8_t add = (uint8_t)arg;
    for (uint64_t i = 0; i < width * height; i++) {
        uint32_t v = (uint32_t)in[i] + add;
        out[8192 + i] = v > 255 ? 255 : (uint8_t)v;
    }
    int16_t *conv = (int16_t *)(out + 16384);
    for (uint64_t i = 0; i + 4 < width * height; i++)
        conv[i] = (int16_t)(in[i] * 3 - in[i + 1] * 2 + in[i + 4]);
    uint64_t h = 0;
    for (int i = 0; i < 256; i++) h = mix(h, histogram[i]);
    return h;
}

KERNEL k_prefix_reduce(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)arg;
    n = MIN(n / 4, 4000);
    int32_t *prefix = (int32_t *)out;
    int32_t running = 0;
    int64_t sum = 0;
    int32_t mn = INT32_MAX, mx = INT32_MIN;
    uint32_t umx = 0;
    for (uint64_t i = 0; i < n; i++) {
        int32_t v = (int32_t)load32(in + 4 * i) >> 8;
        running += v;
        prefix[i] = running;
        sum += v;
        mn = v < mn ? v : mn;
        mx = v > mx ? v : mx;
        umx = (uint32_t)v > umx ? (uint32_t)v : umx;
    }
    int16_t *transposed = (int16_t *)(out + 16384);
    for (int r = 0; r < 32; r++)
        for (int c = 0; c < 32; c++) transposed[c * 32 + r] = (int16_t)in[r * 32 + c];
    return (uint64_t)sum ^ ((uint64_t)(uint32_t)mn << 32) ^ (uint64_t)(uint32_t)mx ^ umx;
}

KERNEL k_float_conv(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    (void)arg;
    n = MIN(n / 8, 500);
    uint64_t h = 0;
    double *results = (double *)out;
    for (uint64_t i = 0; i < n; i++) {
        int32_t a = (int32_t)load32(in + 8 * i);
        uint32_t b = load32(in + 8 * i + 4);
        double d = (double)a / ((double)(b | 1) * 1e-5);
        float f = (float)d;
        double s = __builtin_sqrt(d < 0 ? -d : d);
        // conversions that stay in range
        int64_t back = (d > -9e18 && d < 9e18) ? (int64_t)d : 0;
        uint32_t ub = (f >= 0 && f < 4e9f) ? (uint32_t)f : 0;
        results[i] = s + (double)f;
        uint64_t bits;
        memcpy(&bits, &results[i], 8);
        h = mix(h, bits ^ (uint64_t)back ^ ub);
        h = mix(h, (uint64_t)(int64_t)__builtin_floor(d) ^ (uint64_t)(int64_t)__builtin_ceil(s));
    }
    return h;
}

KERNEL k_long_double(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    // x87 extended precision, as glibc's long double code uses it
    (void)arg;
    n = MIN(n / 8, 200);
    long double acc = 1.0L;
    for (uint64_t i = 0; i < n; i++) {
        long double v = (long double)(int64_t)load64(in + 8 * i) / 3.0L;
        acc = acc * 0.999L + v * 1e-19L;
        if (i % 7 == 0) acc = __builtin_sqrtl(acc < 0 ? -acc : acc);
    }
    memcpy(out, &acc, 10);
    return (uint64_t)(int64_t)(acc * 1e6L);
}

KERNEL k_struct_copy(const uint8_t *in, uint64_t n, uint8_t *out, uint64_t arg) {
    struct record {
        uint64_t id;
        uint32_t flags;
        uint16_t kind;
        uint8_t tag[13];
        double weight;
    } records[64];
    n = MIN(n / sizeof(struct record), 64);
    memcpy(records, in + (arg % 64), n * sizeof(struct record));
    for (uint64_t i = 0; i + 1 < n; i++) {
        if ((records[i].kind & 3) == 0) {
            struct record t = records[i];
            records[i] = records[i + 1];
            records[i + 1] = t;
        }
        records[i].flags |= records[i].tag[i % 13];
    }
    memmove(out, records, n * sizeof(struct record));
    memmove(out + 3, out, 100);
    return n * sizeof(struct record) + out[50];
}
