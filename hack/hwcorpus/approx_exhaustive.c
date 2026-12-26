// Checks rcpps, rsqrtps, vrcp14ps and vrsqrt14ps on every one of the 2^32 single-precision inputs,
// and their scalar and double-precision relatives on many, against what both vendors document. The
// arithmetic of every bound is on integers. Prints one JSON object per instruction; approx.py runs
// it and keeps what it says in approx.json.
//
// approx_exhaustive [DOUBLES [TABLE_DIRECTORY]]: DOUBLES inputs for the double forms.

#include <immintrin.h>
#include <inttypes.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef unsigned __int128 u128;

#define SIGN 0x80000000u
#define INFINITY_BITS 0x7f800000u
#define INDEFINITE 0xffc00000u
#define QUIET 0x00400000u
#define MXCSR_FLAGS 0x3fu
#define MXCSR_DEFAULT 0x1f80u
#define FNV_OFFSET 0xcbf29ce484222325ull
#define FNV_PRIME 0x100000001b3ull
#define LANES 16
// rcpps flushes a tiny result to zero, and whether a result near 2^-126 is tiny depends on its
// error: up to 2^126 (1 - 1.5 x 2^-12) none can be, from 2^126 (1 + 1.5 x 2^-12) on all are.
#define RCP_SURELY_KEPT 0x7e7fe800u
#define RCP_SURELY_FLUSHED 0x7e800c00u

enum { RCP, RSQRT, RCP14, RSQRT14, INSTRUCTIONS };
static const char *const names[] = {"rcpps", "rsqrtps", "vrcp14ps", "vrsqrt14ps"};
static const char *const double_names[] = {0, 0, "vrcp14pd", "vrsqrt14pd"};

static void apply(int instruction, const uint32_t *in, uint32_t *out) {
    __m512 x = _mm512_loadu_ps(in), r;
    switch (instruction) {
    case RCP:
        for (int half = 0; half < 2; half++)
            _mm256_storeu_ps((float *)out + 8 * half, _mm256_rcp_ps(_mm256_loadu_ps((float *)in + 8 * half)));
        return;
    case RSQRT:
        for (int half = 0; half < 2; half++)
            _mm256_storeu_ps((float *)out + 8 * half, _mm256_rsqrt_ps(_mm256_loadu_ps((float *)in + 8 * half)));
        return;
    case RCP14: r = _mm512_rcp14_ps(x); break;
    default: r = _mm512_rsqrt14_ps(x); break;
    }
    _mm512_storeu_ps(out, r);
}

static uint32_t apply_scalar(int instruction, uint32_t in) {
    __m128 x = _mm_castsi128_ps(_mm_cvtsi32_si128(in)), r;
    switch (instruction) {
    case RCP: r = _mm_rcp_ss(x); break;
    case RSQRT: r = _mm_rsqrt_ss(x); break;
    case RCP14: r = _mm_rcp14_ss(x, x); break;
    default: r = _mm_rsqrt14_ss(x, x); break;
    }
    return _mm_cvtsi128_si32(_mm_castps_si128(r));
}

// value = significand x 2^exponent
static void split(uint32_t bits, uint64_t *significand, int *exponent) {
    int field = bits >> 23 & 0xff;
    *significand = bits & 0x7fffff;
    if (field)
        *significand |= 0x800000, *exponent = field - 150;
    else
        *exponent = -149;
}

// The largest error seen, as numerator x 2^-60 (rcp: |1 - r x|; rsqrt: |1 - r^2 x|, twice the
// relative error to first order).
#define ERROR_SCALE 60

static uint64_t error_of(int square, uint64_t x, int x_exponent, uint64_t r, int r_exponent) {
    u128 product = square ? (u128)r * r * x : (u128)r * x;
    int exponent = x_exponent + (square ? 2 : 1) * r_exponent;
    // product x 2^exponent is about 1, so exponent is about -(bits of product).
    u128 one = (u128)1 << -exponent;
    u128 difference = product > one ? product - one : one - product;
    int shift = -exponent - ERROR_SCALE;
    if (shift <= 0)
        return difference << -shift;
    return (difference >> shift) + ((difference & (((u128)1 << shift) - 1)) != 0);
}

struct summary {
    uint64_t digest, worst, worst_input, bad, finite, increases;
};

// What the result must be exactly, or 0 (never one) when it is an approximation.
static uint32_t exact_result(int instruction, uint32_t x) {
    uint32_t sign = x & SIGN, magnitude = x & ~SIGN;
    int is_14 = instruction >= RCP14, root = instruction & 1;
    if (magnitude > INFINITY_BITS)
        return x | QUIET;
    // rcpps and rsqrtps take a denormal for zero whatever MXCSR.DAZ says; the 14-bit ones only do
    // with DAZ, which is clear here.
    if (magnitude == 0 || (!is_14 && magnitude < 0x00800000))
        return sign | INFINITY_BITS;
    if (root && sign)
        return INDEFINITE;
    return 0;
}

static struct summary singles(int instruction) {
    struct summary s = {.digest = FNV_OFFSET};
    uint32_t in[LANES], out[LANES], previous = 0;
    int is_14 = instruction >= RCP14, root = instruction & 1;
    for (uint64_t base = 0; base < 1ull << 32; base += LANES) {
        for (int lane = 0; lane < LANES; lane++)
            in[lane] = base + lane;
        apply(instruction, in, out);
        for (int lane = 0; lane < LANES; lane++) {
            uint32_t x = in[lane], r = out[lane], magnitude = x & ~SIGN;
            s.digest = (s.digest ^ r) * FNV_PRIME;
            uint32_t exact = exact_result(instruction, x);
            if (exact) {
                s.bad += r != exact;
                previous = 0;
                continue;
            }
            if (magnitude == INFINITY_BITS) {
                s.bad += r != (x & SIGN);
                previous = 0;
                continue;
            }
            // Monotonic: a larger magnitude never gives a larger result.
            if (previous && magnitude != 1 && (r & ~SIGN) > (previous & ~SIGN))
                s.increases++;
            previous = r;
            if ((r & SIGN) != (root ? 0 : x & SIGN)) {
                s.bad++;
                continue;
            }
            uint32_t size = r & ~SIGN;
            // A result out of range: 1/x overflows below 2^-128 and is tiny above 2^126.
            if (!root && magnitude <= 0x00200000) {
                s.bad += is_14 && size != INFINITY_BITS;
                continue;
            }
            if (!root && !is_14 && magnitude > RCP_SURELY_KEPT && (size == 0 || magnitude >= RCP_SURELY_FLUSHED)) {
                s.bad += size != 0;
                continue;
            }
            uint64_t xs, rs;
            int xe, re;
            split(magnitude, &xs, &xe);
            split(size, &rs, &re);
            uint64_t error = error_of(root, xs, xe, rs, re);
            s.finite++;
            if (error > s.worst)
                s.worst = error, s.worst_input = x;
        }
    }
    return s;
}

static uint64_t next(uint64_t *state) {
    uint64_t z = *state += 0x9e3779b97f4a7c15ull;
    z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ z >> 27) * 0x94d049bb133111ebull;
    return z ^ z >> 31;
}

static struct summary doubles(int instruction, uint64_t count) {
    struct summary s = {.digest = FNV_OFFSET};
    uint64_t state = instruction, in[8], out[8];
    int root = instruction & 1;
    for (uint64_t done = 0; done < count; done += 8) {
        for (int lane = 0; lane < 8; lane++) {
            // Exponents whose reciprocal is a normal number.
            uint64_t random = next(&state);
            in[lane] = (random & 0x800fffffffffffffull) | (uint64_t)(1 + (random >> 52 & 0x7ff) % 2044) << 52;
            if (root)
                in[lane] &= ~(1ull << 63);
        }
        __m512d x = _mm512_loadu_pd(in);
        _mm512_storeu_pd(out, root ? _mm512_rsqrt14_pd(x) : _mm512_rcp14_pd(x));
        for (int lane = 0; lane < 8; lane++) {
            uint64_t r = out[lane];
            s.digest = (s.digest ^ r) * FNV_PRIME;
            // The low 25 bits of the result are clear (`bad` counts exceptions), so its significand
            // fits the 128 bits of r^2 x.
            uint64_t rs = (r & 0xfffffffffffffull) | 1ull << 52, xs = (in[lane] & 0xfffffffffffffull) | 1ull << 52;
            s.bad += (rs & 0x1ffffff) != 0 || (r ^ (root ? 0 : in[lane])) >> 63;
            uint64_t error = error_of(root, xs, (int)(in[lane] >> 52 & 0x7ff) - 1075, rs >> 25, (int)(r >> 52 & 0x7ff) - 1050);
            s.finite++;
            if (error > s.worst)
                s.worst = error, s.worst_input = in[lane];
        }
    }
    return s;
}

// How many leading fraction bits decide the result, and whether the exponent only scales it (rcp:
// by 2^-n; rsqrt: by 2^-n for each 2n).
static void structure(int instruction, const char *directory) {
    int root = instruction & 1;
    uint32_t in[LANES], out[LANES];
    uint32_t *table = malloc((1 << 24) * sizeof *table);
    // The binades of 1 and 2, enough for both parities.
    for (uint32_t base = 0; base < 1 << 24; base += LANES) {
        for (int lane = 0; lane < LANES; lane++)
            in[lane] = 0x3f800000 + base + lane;
        apply(instruction, in, table + base);
    }
    int bits;
    for (bits = 23; bits > 0; bits--) {
        uint32_t step = 1u << (24 - bits), changes = 0;
        for (uint32_t i = 0; i < 1 << 24 && !changes; i += step)
            changes = table[i] != table[i + step / 2];
        for (uint32_t i = 0; i < 1 << 24 && !changes; i++)
            changes = table[i] != table[i & ~(step - 1)];
        if (changes)
            break;
    }
    uint64_t unscaled = 0;
    for (int field = 1; field < 255; field++) {
        int offset = root ? (field - 127) & 1 : 0;
        int scale = root ? (field - 127 - offset) / 2 : field - 127;
        for (uint32_t base = 0; base < 1 << 23; base += LANES) {
            for (int lane = 0; lane < LANES; lane++)
                in[lane] = (uint32_t)field << 23 | (base + lane);
            apply(instruction, in, out);
            for (int lane = 0; lane < LANES; lane++) {
                int64_t expected = (int64_t)table[(offset << 23) + base + lane] - ((int64_t)scale << 23);
                // Only where the scaled result is a normal number.
                if (expected >= 0x00800000 && expected < INFINITY_BITS)
                    unscaled += out[lane] != expected;
            }
        }
    }
    uint32_t low_bits = 0;
    for (uint32_t i = 0; i < 1 << 24; i++)
        low_bits |= table[i];
    printf(", \"deciding_fraction_bits\": %d, \"unscaled\": %" PRIu64 ", \"clear_low_bits\": %d", bits, unscaled, __builtin_ctz(low_bits));
    if (directory && bits < 16) {
        char path[4096];
        snprintf(path, sizeof path, "%s/%s.table", directory, names[instruction]);
        FILE *f = fopen(path, "wb");
        for (uint32_t i = 0; i < 1 << 24; i += 1 << (23 - bits))
            fwrite(&table[i], sizeof *table, 1, f);
        fclose(f);
    }
    free(table);
}

int main(int count, char **arguments) {
    uint64_t double_inputs = count > 1 ? strtoull(arguments[1], 0, 0) : 1 << 24;
    const char *directory = count > 2 ? arguments[2] : 0;
    for (int instruction = 0; instruction < INSTRUCTIONS; instruction++) {
        _mm_setcsr(MXCSR_DEFAULT);
        struct summary s = singles(instruction);
        uint64_t scalar_differs = 0, state = instruction;
        for (int i = 0; i < 1 << 24; i++) {
            uint32_t in[LANES] = {next(&state)}, out[LANES];
            apply(instruction, in, out);
            scalar_differs += apply_scalar(instruction, in[0]) != out[0];
        }
        printf("{\"instruction\": \"%s\", \"inputs\": %" PRIu64 ", \"digest\": \"%016" PRIx64 "\", \"finite\": %" PRIu64
               ", \"worst_error_2^-60\": %" PRIu64 ", \"worst_input\": \"%08" PRIx64 "\", \"exceptions_to_exact_rules\": %" PRIu64
               ", \"increases\": %" PRIu64 ", \"scalar_differs\": %" PRIu64,
               names[instruction], (uint64_t)1 << 32, s.digest, s.finite, s.worst, s.worst_input, s.bad, s.increases, scalar_differs);
        structure(instruction, directory);
        printf(", \"mxcsr_flags\": %u}\n", _mm_getcsr() & MXCSR_FLAGS);
        fflush(stdout);
        if (!double_names[instruction])
            continue;
        _mm_setcsr(MXCSR_DEFAULT);
        s = doubles(instruction, double_inputs);
        printf("{\"instruction\": \"%s\", \"inputs\": %" PRIu64 ", \"digest\": \"%016" PRIx64
               "\", \"worst_error_2^-60\": %" PRIu64 ", \"worst_input\": \"%016" PRIx64 "\", \"exceptions_to_exact_rules\": %" PRIu64
               ", \"mxcsr_flags\": %u}\n",
               double_names[instruction], double_inputs, s.digest, s.worst, s.worst_input, s.bad, _mm_getcsr() & MXCSR_FLAGS);
        fflush(stdout);
    }
    return 0;
}
