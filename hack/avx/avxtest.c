// Vector-heavy userland for a `--verify` lockstep boot (hack/avx/run.sh): string and memory
// functions written with AVX2 or AVX-512 intrinsics, auto-vectorized integer and float loops
// (FMA included), AES-NI/VAES and PCLMULQDQ/VPCLMULQDQ, permutes, ternary logic, compress and
// popcount. Built twice, -march=haswell and -march=x86-64-v4 plus the AVX-512 extensions the
// emulator offers. Each test checks what it can against a scalar reference and prints a
// checksum, so a run without --verify can be compared between the JIT and --no-jit too.
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#define BUFFER 16384
#define PAGE 4096

static uint64_t rng_state = 0x9e3779b97f4a7c15ull;
static uint64_t next(void) {
    rng_state ^= rng_state >> 12;
    rng_state ^= rng_state << 25;
    rng_state ^= rng_state >> 27;
    return rng_state * 0x2545f4914f6cdd1dull;
}

static uint64_t mix(uint64_t hash, uint64_t value) {
    hash ^= value + 0x9e3779b97f4a7c15ull + (hash << 6) + (hash >> 2);
    return hash;
}

static uint64_t hash_bytes(const void *data, size_t length) {
    const uint8_t *bytes = data;
    uint64_t hash = length;
#pragma GCC novector
    for (size_t i = 0; i < length; i++) hash = mix(hash, bytes[i]);
    return hash;
}

static int failures;
static void report(const char *name, int ok, uint64_t checksum) {
    if (!ok) failures++;
    printf("AVXTEST %-24s %s %016llx\n", name, ok ? "ok  " : "FAIL", (unsigned long long)checksum);
}

static uint8_t source[BUFFER] __attribute__((aligned(PAGE)));
static uint8_t destination[BUFFER] __attribute__((aligned(PAGE)));
static uint8_t reference[BUFFER] __attribute__((aligned(PAGE)));

static void fill_random(uint8_t *buffer, size_t length) {
#pragma GCC novector
    for (size_t i = 0; i < length; i++) buffer[i] = (uint8_t)next();
}

#ifdef __AVX512BW__
static void vector_memcpy(void *to, const void *from, size_t length) {
    uint8_t *d = to;
    const uint8_t *s = from;
    while (length >= 64) {
        _mm512_storeu_si512(d, _mm512_loadu_si512(s));
        d += 64, s += 64, length -= 64;
    }
    __mmask64 tail = _bzhi_u64(~0ull, (unsigned)length);
    _mm512_mask_storeu_epi8(d, tail, _mm512_maskz_loadu_epi8(tail, s));
}

static void vector_memset(void *to, int value, size_t length) {
    uint8_t *d = to;
    __m512i fill = _mm512_set1_epi8((char)value);
    while (length >= 64) {
        _mm512_storeu_si512(d, fill);
        d += 64, length -= 64;
    }
    _mm512_mask_storeu_epi8(d, _bzhi_u64(~0ull, (unsigned)length), fill);
}

// Aligned 64-byte loads never cross a page, so reading before and past the string is safe.
static size_t vector_strlen(const char *string) {
    uintptr_t base = (uintptr_t)string & ~(uintptr_t)63;
    unsigned skip = (uintptr_t)string & 63;
    __mmask64 zeros = _mm512_testn_epi8_mask(_mm512_load_si512((const void *)base),
                                             _mm512_set1_epi8(-1)) >> skip;
    if (zeros) return _tzcnt_u64(zeros);
    for (size_t offset = 64;; offset += 64) {
        zeros = _mm512_cmpeq_epi8_mask(_mm512_load_si512((const void *)(base + offset)),
                                       _mm512_setzero_si512());
        if (zeros) return offset - skip + _tzcnt_u64(zeros);
    }
}

static const void *vector_memchr(const void *data, int value, size_t length) {
    const uint8_t *p = data;
    __m512i needle = _mm512_set1_epi8((char)value);
    while (length) {
        size_t chunk = length < 64 ? length : 64;
        __mmask64 valid = _bzhi_u64(~0ull, (unsigned)chunk);
        __mmask64 hit = _mm512_mask_cmpeq_epi8_mask(valid, _mm512_maskz_loadu_epi8(valid, p), needle);
        if (hit) return p + _tzcnt_u64(hit);
        p += chunk, length -= chunk;
    }
    return 0;
}

static int vector_memcmp(const void *a, const void *b, size_t length) {
    const uint8_t *x = a, *y = b;
    while (length) {
        size_t chunk = length < 64 ? length : 64;
        __mmask64 valid = _bzhi_u64(~0ull, (unsigned)chunk);
        __mmask64 differ = _mm512_mask_cmpneq_epi8_mask(valid, _mm512_maskz_loadu_epi8(valid, x),
                                                        _mm512_maskz_loadu_epi8(valid, y));
        if (differ) {
            unsigned at = _tzcnt_u64(differ);
            return x[at] - y[at];
        }
        x += chunk, y += chunk, length -= chunk;
    }
    return 0;
}
#else
static void vector_memcpy(void *to, const void *from, size_t length) {
    uint8_t *d = to;
    const uint8_t *s = from;
    while (length >= 32) {
        _mm256_storeu_si256((__m256i *)d, _mm256_loadu_si256((const __m256i *)s));
        d += 32, s += 32, length -= 32;
    }
    if (length >= 16) {
        _mm_storeu_si128((__m128i *)d, _mm_loadu_si128((const __m128i *)s));
        d += 16, s += 16, length -= 16;
    }
    while (length--) *d++ = *s++;
}

static void vector_memset(void *to, int value, size_t length) {
    uint8_t *d = to;
    __m256i fill = _mm256_set1_epi8((char)value);
    while (length >= 32) {
        _mm256_storeu_si256((__m256i *)d, fill);
        d += 32, length -= 32;
    }
    while (length--) *d++ = (uint8_t)value;
}

static size_t vector_strlen(const char *string) {
    uintptr_t base = (uintptr_t)string & ~(uintptr_t)31;
    unsigned skip = (uintptr_t)string & 31;
    uint32_t zeros = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(
                         _mm256_load_si256((const __m256i *)base), _mm256_setzero_si256())) >> skip;
    if (zeros) return _tzcnt_u32(zeros);
    for (size_t offset = 32;; offset += 32) {
        zeros = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(
            _mm256_load_si256((const __m256i *)(base + offset)), _mm256_setzero_si256()));
        if (zeros) return offset - skip + _tzcnt_u32(zeros);
    }
}

static const void *vector_memchr(const void *data, int value, size_t length) {
    const uint8_t *p = data;
    __m256i needle = _mm256_set1_epi8((char)value);
    while (length >= 32) {
        uint32_t hit = (uint32_t)_mm256_movemask_epi8(
            _mm256_cmpeq_epi8(_mm256_loadu_si256((const __m256i *)p), needle));
        if (hit) return p + _tzcnt_u32(hit);
        p += 32, length -= 32;
    }
    for (; length; p++, length--)
        if (*p == (uint8_t)value) return p;
    return 0;
}

static int vector_memcmp(const void *a, const void *b, size_t length) {
    const uint8_t *x = a, *y = b;
    while (length >= 32) {
        uint32_t same = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(
            _mm256_loadu_si256((const __m256i *)x), _mm256_loadu_si256((const __m256i *)y)));
        if (same != 0xffffffffu) {
            unsigned at = _tzcnt_u32(~same);
            return x[at] - y[at];
        }
        x += 32, y += 32, length -= 32;
    }
    for (; length; x++, y++, length--)
        if (*x != *y) return *x - *y;
    return 0;
}
#endif

static void test_memcpy(void) {
    uint64_t checksum = 0;
    int ok = 1;
    for (int round = 0; round < 400; round++) {
        size_t length = next() % 700;
        // Offsets near the end of a page make the loads and stores straddle it.
        size_t from = (round & 1) ? PAGE - (next() % 96) : next() % (BUFFER - 1024);
        size_t to = (round & 2) ? 2 * PAGE - (next() % 96) : next() % (BUFFER - 1024);
        fill_random(destination, BUFFER);
        memcpy(reference, destination, BUFFER);
        vector_memcpy(destination + to, source + from, length);
#pragma GCC novector
        for (size_t i = 0; i < length; i++) reference[to + i] = source[from + i];
        ok &= memcmp(destination, reference, BUFFER) == 0;
        checksum = mix(checksum, hash_bytes(destination + to, length));
    }
    report("memcpy", ok, checksum);
}

static void test_memset(void) {
    uint64_t checksum = 0;
    int ok = 1;
    for (int round = 0; round < 400; round++) {
        size_t length = next() % 700;
        size_t to = (round & 1) ? PAGE - (next() % 96) : next() % (BUFFER - 1024);
        int value = (int)next();
        fill_random(destination, BUFFER);
        memcpy(reference, destination, BUFFER);
        vector_memset(destination + to, value, length);
#pragma GCC novector
        for (size_t i = 0; i < length; i++) reference[to + i] = (uint8_t)value;
        ok &= memcmp(destination, reference, BUFFER) == 0;
        checksum = mix(checksum, hash_bytes(destination, BUFFER));
    }
    report("memset", ok, checksum);
}

static size_t scalar_strlen(const char *s) {
    size_t n = 0;
#pragma GCC novector
    while (s[n]) n++;
    return n;
}

static void test_strings(void) {
    uint64_t checksum = 0;
    int ok = 1;
    for (int round = 0; round < 600; round++) {
        size_t start = (round & 1) ? PAGE - 1 - (next() % 128) : next() % (BUFFER / 2);
        size_t length = next() % 1000;
#pragma GCC novector
        for (size_t i = 0; i < length; i++) destination[start + i] = (uint8_t)(next() % 255 + 1);
        destination[start + length] = 0;
        size_t got = vector_strlen((const char *)destination + start);
        ok &= got == scalar_strlen((const char *)destination + start);
        int needle = (int)(next() % 256);
        const uint8_t *hit = vector_memchr(destination + start, needle, length);
        const uint8_t *expect = 0;
#pragma GCC novector
        for (size_t i = 0; i < length; i++)
            if (destination[start + i] == (uint8_t)needle) {
                expect = destination + start + i;
                break;
            }
        ok &= hit == expect;
        memcpy(reference, destination + start, length);
        if (length && (round % 3)) reference[next() % length] ^= (uint8_t)(1 + next() % 255);
        int compared = vector_memcmp(destination + start, reference, length);
        int expected = 0;
#pragma GCC novector
        for (size_t i = 0; i < length; i++)
            if (destination[start + i] != reference[i]) {
                expected = destination[start + i] - reference[i];
                break;
            }
        ok &= compared == expected;
        checksum = mix(mix(mix(checksum, got), hit ? (uint64_t)(hit - destination) : ~0ull),
                       (uint64_t)compared);
    }
    report("strlen-memchr-memcmp", ok, checksum);
}

// Auto-vectorized: gcc turns these into ymm or zmm loops (with -mprefer-vector-width=512).
#define FLOATS 4096
static float xs[FLOATS], ys[FLOATS], zs[FLOATS];
static double xd[FLOATS], yd[FLOATS];
static int32_t xi[FLOATS], yi[FLOATS];
static int16_t xh[FLOATS], yh[FLOATS];

__attribute__((noinline)) static void saxpy(float a, const float *x, float *y, int n) {
    for (int i = 0; i < n; i++) y[i] = a * x[i] + y[i];
}

__attribute__((noinline)) static double dot(const double *x, const double *y, int n) {
    double sum = 0;
    for (int i = 0; i < n; i++) sum += x[i] * y[i];
    return sum;
}

__attribute__((noinline)) static void float_kernels(int n) {
    for (int i = 0; i < n; i++) {
        float x = xs[i], y = ys[i];
        zs[i] = __builtin_sqrtf(x * x + y * y) / (1.0f + (x > y ? x : y));
    }
}

__attribute__((noinline)) static void conversions(int n) {
    for (int i = 0; i < n; i++) {
        xs[i] = (float)xi[i] * 0.25f;
        yi[i] = (int32_t)(ys[i] * 1000.0f);
        xd[i] = (double)xs[i];
    }
}

__attribute__((noinline)) static int64_t integer_kernels(int n) {
    int64_t sum = 0;
    int32_t low = INT32_MAX, high = INT32_MIN;
    for (int i = 0; i < n; i++) {
        int32_t value = xi[i] * 3 - (yi[i] >> 3);
        yi[i] = value < 0 ? -value : value;
        sum += value;
        low = value < low ? value : low;
        high = value > high ? value : high;
        xh[i] = (int16_t)(xh[i] * yh[i] + (xh[i] >> 2));
    }
    return sum ^ ((int64_t)low << 32) ^ high;
}

__attribute__((noinline)) static void byte_kernels(uint8_t *out, const uint8_t *in, int n) {
    for (int i = 0; i < n; i++) {
        uint8_t c = in[i];
        out[i] = (c >= 'a' && c <= 'z') ? c - 32 : (uint8_t)(c ^ (c >> 3));
    }
}

static uint32_t float_bits(float value) {
    uint32_t bits;
    memcpy(&bits, &value, 4);
    return bits;
}

static void test_autovectorized(void) {
    uint64_t checksum = 0;
    for (int i = 0; i < FLOATS; i++) {
        xs[i] = (float)(int32_t)next() / 65536.0f;
        ys[i] = (float)(int32_t)next() / 1048576.0f;
        xd[i] = (double)(int64_t)next() / 4294967296.0;
        yd[i] = (double)(int32_t)next() / 1024.0;
        xi[i] = (int32_t)next() >> 4;
        yi[i] = (int32_t)next();
        xh[i] = (int16_t)next();
        yh[i] = (int16_t)next();
    }
    for (int round = 0; round < 40; round++) {
        int n = FLOATS - (round * 37) % 101;
        saxpy(1.5f + round, xs, ys, n);
        checksum = mix(checksum, (uint64_t)(dot(xd, yd, n) * 1e6));
        float_kernels(n);
        conversions(n);
        checksum = mix(checksum, (uint64_t)integer_kernels(n));
        byte_kernels(destination, source, BUFFER - round);
        checksum = mix(checksum, hash_bytes(destination, 256));
        for (int i = 0; i < n; i += 97) checksum = mix(mix(checksum, float_bits(zs[i])), (uint64_t)yi[i]);
    }
    report("autovectorized", 1, checksum);
}

static uint64_t m128_hash(uint64_t hash, __m128i value) {
    return mix(mix(hash, (uint64_t)_mm_cvtsi128_si64(value)),
               (uint64_t)_mm_extract_epi64(value, 1));
}

static void test_aes_clmul(void) {
    uint64_t checksum = 0;
    __m128i state = _mm_set_epi64x((long long)next(), (long long)next());
    __m128i key = _mm_set_epi64x((long long)next(), (long long)next());
    __m128i hash = _mm_setzero_si128();
    for (int round = 0; round < 2000; round++) {
        state = _mm_aesenc_si128(state, key);
        state = _mm_aesenclast_si128(state, _mm_shuffle_epi32(key, 0x39));
        key = _mm_aesdec_si128(key, state);
        key = _mm_xor_si128(key, _mm_aeskeygenassist_si128(state, 0x1b));
        __m128i product = (round & 1) ? _mm_clmulepi64_si128(state, key, 0x11)
                                      : _mm_clmulepi64_si128(state, key, 0x00);
        hash = _mm_xor_si128(hash, _mm_clmulepi64_si128(product, hash, 0x01));
        hash = _mm_xor_si128(hash, product);
    }
    checksum = m128_hash(m128_hash(checksum, state), hash);
#if defined(__VAES__) && defined(__AVX512F__)
    __m512i wide = _mm512_set_epi64((long long)next(), (long long)next(), (long long)next(),
                                    (long long)next(), (long long)next(), (long long)next(),
                                    (long long)next(), (long long)next());
    __m512i wide_key = _mm512_broadcast_i32x4(key);
    __m256i half = _mm512_castsi512_si256(wide);
    for (int round = 0; round < 1000; round++) {
        wide = _mm512_aesenc_epi128(wide, wide_key);
        wide = _mm512_aesdeclast_epi128(wide, _mm512_rol_epi32(wide_key, 7));
        half = _mm256_aesenc_epi128(half, _mm512_castsi512_si256(wide));
        wide_key = _mm512_clmulepi64_epi128(wide, wide_key, 0x10);
        wide_key = _mm512_xor_si512(wide_key, _mm512_clmulepi64_epi128(wide, wide, 0x01));
        wide_key = _mm512_ternarylogic_epi64(wide_key, wide, _mm512_castsi256_si512(half), 0x96);
    }
    for (int lane = 0; lane < 4; lane++) {
        __m128i part = _mm512_extracti32x4_epi32(wide, 0);
        wide = _mm512_alignr_epi64(wide, wide, 2);
        checksum = m128_hash(checksum, part);
    }
    checksum = m128_hash(checksum, _mm256_extracti128_si256(half, 1));
#endif
    report("aes-clmul", 1, checksum);
}

static void test_permutes(void) {
    uint64_t checksum = 0;
    int ok = 1;
    fill_random(source, BUFFER);
    for (int round = 0; round < 1500; round++) {
        const uint8_t *p = source + (next() % (BUFFER - 128));
        __m256i a = _mm256_loadu_si256((const __m256i *)p);
        __m256i b = _mm256_loadu_si256((const __m256i *)(p + 32));
        __m256i shuffled = _mm256_shuffle_epi8(a, b);
        __m256i permuted = _mm256_permutevar8x32_epi32(a, b);
        __m256i blended = _mm256_blendv_epi8(a, b, shuffled);
        __m256i packed = _mm256_packus_epi16(_mm256_srai_epi16(a, 3), _mm256_slli_epi16(b, 2));
        __m256i sums = _mm256_sad_epu8(a, b);
        __m256i mul = _mm256_mulhi_epi16(a, b);
        __m256i madd = _mm256_maddubs_epi16(a, b);
        __m256i shifted = _mm256_sllv_epi32(a, _mm256_and_si256(b, _mm256_set1_epi32(31)));
        __m256i gathered = _mm256_i32gather_epi32((const int *)source,
                                                  _mm256_and_si256(b, _mm256_set1_epi32(0xfff)), 4);
        __m256i all = _mm256_xor_si256(
            _mm256_xor_si256(_mm256_xor_si256(shuffled, permuted), _mm256_xor_si256(blended, packed)),
            _mm256_xor_si256(_mm256_xor_si256(sums, mul), _mm256_xor_si256(madd, shifted)));
        all = _mm256_add_epi64(all, gathered);
        uint64_t lanes[4];
        _mm256_storeu_si256((__m256i *)lanes, all);
        for (int i = 0; i < 4; i++) checksum = mix(checksum, lanes[i]);
        checksum = mix(checksum, (uint32_t)_mm256_movemask_epi8(all));
#ifdef __AVX512F__
        __m512i x = _mm512_loadu_si512(p);
        __m512i y = _mm512_loadu_si512(p + 64);
        __mmask16 mask16 = (__mmask16)next();
        __mmask64 mask64 = next();
        __m512i r = _mm512_mask_add_epi32(x, mask16, x, y);
        r = (round & 1) ? _mm512_ternarylogic_epi32(r, x, y, 0xca)
                        : _mm512_ternarylogic_epi32(r, x, y, 0x1e);
        r = _mm512_xor_si512(r, _mm512_permutexvar_epi32(y, x));
        r = _mm512_xor_si512(r, _mm512_maskz_compress_epi32(mask16, y));
        r = _mm512_xor_si512(r, _mm512_maskz_expand_epi32(mask16, x));
        r = _mm512_add_epi64(r, _mm512_popcnt_epi64(y));
        r = _mm512_mask_blend_epi8(mask64, r, _mm512_shuffle_epi8(x, y));
        r = _mm512_xor_si512(r, _mm512_permutexvar_epi8(y, x));
        r = _mm512_xor_si512(r, _mm512_gf2p8affine_epi64_epi8(x, y, 0x63));
        r = _mm512_add_epi16(r, _mm512_maskz_subs_epi16((__mmask32)mask64, x, y));
        __m512 floats = _mm512_mask_fmadd_ps(_mm512_cvtepi32_ps(_mm512_srai_epi32(x, 8)), mask16,
                                              _mm512_set1_ps(0.5f),
                                              _mm512_cvtepi32_ps(_mm512_srai_epi32(y, 8)));
        r = _mm512_xor_si512(r, _mm512_cvttps_epi32(floats));
        __mmask16 compared = _mm512_cmp_epi32_mask(x, y, _MM_CMPINT_LT);
        uint64_t wide_lanes[8];
        _mm512_storeu_si512(wide_lanes, r);
        for (int i = 0; i < 8; i++) checksum = mix(checksum, wide_lanes[i]);
        checksum = mix(mix(checksum, compared), _mm512_reduce_add_epi64(r));
        // compress then expand under the same mask gives back the masked lanes.
        __m512i round_trip = _mm512_maskz_expand_epi32(mask16, _mm512_maskz_compress_epi32(mask16, x));
        ok &= _mm512_cmpneq_epi32_mask(round_trip, _mm512_maskz_mov_epi32(mask16, x)) == 0;
#endif
    }
    report("permutes", ok, checksum);
}

int main(void) {
#ifdef __AVX512F__
    const char *variant = "avx512";
#else
    const char *variant = "avx2";
#endif
    printf("AVXTEST start %s\n", variant);
    fill_random(source, BUFFER);
    test_memcpy();
    test_memset();
    test_strings();
    test_autovectorized();
    test_aes_clmul();
    test_permutes();
    printf("AVXTEST done %s failures=%d\n", variant, failures);
    return failures != 0;
}
