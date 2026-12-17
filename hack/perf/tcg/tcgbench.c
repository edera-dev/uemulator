/*
 * Fixed-work guest workloads for the QEMU TCG comparison (hack/perf/tcg/run.py). Each subcommand
 * does the same amount of work every time and prints a checksum, so the host times it between the
 * BEGIN and END markers /init prints and can tell a wrong answer from a fast one. Static, built by
 * image.py with x86_64-linux-musl-gcc:
 *
 *   tcgbench gen FILE MIB          compressible, deterministic text (the gzip and openssl input)
 *   tcgbench int | fp              scalar integer (sieve, sort, hash, CRC) and double (n-body, Mandelbrot)
 *   tcgbench memcpy | memset | memread | latency
 *   tcgbench vec sse2|avx2|avx512  the same kernels at each width; exits 2 when the CPU lacks the ISA
 *   tcgbench cpu                   which of those ISAs CPUID offers
 *
 * The vector kernels are intrinsics under a target attribute, not autovectorized loops, so every
 * emulator runs exactly the instructions named. The rest is built for baseline x86-64 (no -march)
 * so no guest takes a different path through it.
 */
#define _GNU_SOURCE
#include <immintrin.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* Working sets: VECTOR_FLOATS * 4 B = 32 KiB per array fits L1/L2, so the vector rows measure
 * arithmetic; MEMORY_BYTES is far past any cache, so the memory rows measure the softmmu path. */
#define VECTOR_FLOATS 8192
#define VECTOR_REPS 60000
#define MEMORY_BYTES (64u << 20)
/* rep movs and rep stos run far faster than a load loop on both emulators, so they repeat more. */
#define COPY_REPS 320
#define READ_REPS 96
#define LATENCY_STEPS (20u * 1000 * 1000)
#define SIEVE_LIMIT 4000000
#define SIEVE_REPS 6
#define SORT_COUNT 1000000
#define HASH_SLOTS (1u << 20)
#define HASH_OPS 6000000
#define CRC_BYTES (16u << 20)
#define CRC_REPS 4
#define NBODY_STEPS 2000000
#define MANDEL_SIZE 600
#define MANDEL_ITER 200

static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static uint64_t xorshift(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    return *s = x;
}

static void *must_alloc(size_t n) {
    void *p = aligned_alloc(64, n);
    if (!p) { perror("aligned_alloc"); exit(1); }
    return p;
}

static void report(const char *name, uint64_t checksum, double started) {
    printf("%s checksum %016llx guest %.3f s\n", name, (unsigned long long)checksum, now() - started);
}

/* Words drawn from a small vocabulary with a skewed choice compress about 3:1 under gzip -6,
 * like source code or logs; urandom would not compress at all. */
static int gen(const char *path, unsigned mib) {
    static const char *words[] = {"the", "emulator", "translates", "guest", "blocks", "into", "host",
        "code", "and", "caches", "them", "by", "physical", "address", "page", "fault", "interrupt",
        "register", "memory", "vector", "kernel", "boot", "loader", "firmware", "device", "queue"};
    FILE *f = fopen(path, "w");
    if (!f) { perror(path); return 1; }
    uint64_t s = 0x9e3779b97f4a7c15ull, written = 0, target = (uint64_t)mib << 20;
    unsigned column = 0;
    while (written < target) {
        uint64_t r = xorshift(&s);
        const char *w = words[(r % 26) * (r % 26) / 26];
        int n = fprintf(f, "%s%llu ", w, (unsigned long long)(r >> 32) % 1000);
        written += n;
        column += n;
        if (column > 72) { fputc('\n', f); written++; column = 0; }
    }
    return fclose(f) != 0;
}

static int compare_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

static int bench_int(void) {
    double t = now();
    uint64_t sum = 0, s = 1;

    char *composite = must_alloc(SIEVE_LIMIT + 1);
    for (int rep = 0; rep < SIEVE_REPS; rep++) {
        memset(composite, 0, SIEVE_LIMIT + 1);
        for (uint32_t i = 2; (uint64_t)i * i <= SIEVE_LIMIT; i++)
            if (!composite[i])
                for (uint32_t j = i * i; j <= SIEVE_LIMIT; j += i) composite[j] = 1;
        for (uint32_t i = 2; i <= SIEVE_LIMIT; i++) sum += !composite[i];
    }
    free(composite);

    uint32_t *values = must_alloc(SORT_COUNT * sizeof *values);
    for (int i = 0; i < SORT_COUNT; i++) values[i] = (uint32_t)xorshift(&s);
    qsort(values, SORT_COUNT, sizeof *values, compare_u32);
    for (int i = 0; i < SORT_COUNT; i += 997) sum = sum * 31 + values[i];
    free(values);

    /* Open addressing with linear probing: branchy, data-dependent loads. */
    uint64_t *slots = calloc(HASH_SLOTS, sizeof *slots);
    for (uint32_t i = 0; i < HASH_OPS; i++) {
        uint64_t key = (xorshift(&s) % (HASH_SLOTS / 2)) | 1;
        uint32_t h = (uint32_t)((key * 0x9e3779b97f4a7c15ull) >> 44) & (HASH_SLOTS - 1);
        while (slots[h] && slots[h] != key) h = (h + 1) & (HASH_SLOTS - 1);
        if (slots[h]) sum++;
        else slots[h] = key;
    }
    free(slots);

    /* Bytewise table CRC-32: a load, a shift and a xor per byte, no PCLMUL or SSE4.2. */
    uint32_t table[256];
    for (uint32_t i = 0; i < 256; i++) {
        uint32_t c = i;
        for (int k = 0; k < 8; k++) c = c & 1 ? 0xedb88320u ^ (c >> 1) : c >> 1;
        table[i] = c;
    }
    uint8_t *bytes = must_alloc(CRC_BYTES);
    for (uint32_t i = 0; i < CRC_BYTES; i++) bytes[i] = (uint8_t)(i * 2654435761u >> 24);
    for (int rep = 0; rep < CRC_REPS; rep++) {
        uint32_t crc = ~0u;
        for (uint32_t i = 0; i < CRC_BYTES; i++) crc = table[(crc ^ bytes[i]) & 0xff] ^ (crc >> 8);
        sum += ~crc;
    }
    free(bytes);
    report("int", sum, t);
    return 0;
}

static int bench_fp(void) {
    double t = now();
    /* Five bodies, the Computer Language Benchmarks Game's n-body without its data. */
    enum { BODIES = 5 };
    double px[BODIES], py[BODIES], pz[BODIES], vx[BODIES], vy[BODIES], vz[BODIES], m[BODIES];
    for (int i = 0; i < BODIES; i++) {
        px[i] = i * 1.1; py[i] = i * -0.7; pz[i] = i * 0.3;
        vx[i] = 0.01 * i; vy[i] = -0.02 * i; vz[i] = 0.005; m[i] = 1.0 + i;
    }
    const double dt = 0.001;
    for (int step = 0; step < NBODY_STEPS; step++) {
        for (int i = 0; i < BODIES; i++)
            for (int j = i + 1; j < BODIES; j++) {
                double dx = px[i] - px[j], dy = py[i] - py[j], dz = pz[i] - pz[j];
                double d2 = dx * dx + dy * dy + dz * dz + 0.01;
                double mag = dt / (d2 * __builtin_sqrt(d2));
                vx[i] -= dx * m[j] * mag; vy[i] -= dy * m[j] * mag; vz[i] -= dz * m[j] * mag;
                vx[j] += dx * m[i] * mag; vy[j] += dy * m[i] * mag; vz[j] += dz * m[i] * mag;
            }
        for (int i = 0; i < BODIES; i++) { px[i] += dt * vx[i]; py[i] += dt * vy[i]; pz[i] += dt * vz[i]; }
    }
    uint64_t inside = 0;
    for (int y = 0; y < MANDEL_SIZE; y++)
        for (int x = 0; x < MANDEL_SIZE; x++) {
            double cr = 3.0 * x / MANDEL_SIZE - 2.0, ci = 2.0 * y / MANDEL_SIZE - 1.0, zr = 0, zi = 0;
            int k = 0;
            while (k < MANDEL_ITER && zr * zr + zi * zi < 4.0) {
                double next = zr * zr - zi * zi + cr;
                zi = 2 * zr * zi + ci;
                zr = next;
                k++;
            }
            inside += k;
        }
    /* The positions are rounded so the checksum is the same across exact-IEEE implementations. */
    uint64_t sum = inside;
    for (int i = 0; i < BODIES; i++) sum = sum * 31 + (uint64_t)(int64_t)(px[i] * 1e6);
    report("fp", sum, t);
    return 0;
}

static int bench_memory(const char *which) {
    uint8_t *a = must_alloc(MEMORY_BYTES), *b = must_alloc(MEMORY_BYTES);
    memset(a, 1, MEMORY_BYTES);
    memset(b, 2, MEMORY_BYTES);
    uint64_t sum = 0;
    double t = now();
    if (!strcmp(which, "memcpy")) {
        for (int i = 0; i < COPY_REPS; i++) {
            memcpy(i & 1 ? a : b, i & 1 ? b : a, MEMORY_BYTES);
            __asm__ volatile("" ::: "memory");
        }
        sum = a[12345] + b[MEMORY_BYTES - 1];
    } else if (!strcmp(which, "memset")) {
        for (int i = 0; i < COPY_REPS; i++) {
            memset(b, i, MEMORY_BYTES);
            __asm__ volatile("" ::: "memory");
        }
        sum = b[777];
    } else if (!strcmp(which, "memread")) {
        /* Plain 64-bit loads, no SIMD: the guest's load path, one access per 8 bytes. */
        const volatile uint64_t *words = (const uint64_t *)a;
        for (int i = 0; i < READ_REPS; i++)
            for (size_t k = 0; k < MEMORY_BYTES / 8; k++) sum += words[k];
    } else {
        /* One random cycle through every cache line of a: each load's address is the previous
         * load's value, so nothing overlaps and every access pays the full lookup. */
        const size_t lines = MEMORY_BYTES / 64;
        uint32_t *order = must_alloc(lines * sizeof *order);
        for (size_t i = 0; i < lines; i++) order[i] = (uint32_t)i;
        uint64_t s = 7;
        for (size_t i = lines - 1; i > 0; i--) {
            size_t j = xorshift(&s) % (i + 1);
            uint32_t tmp = order[i]; order[i] = order[j]; order[j] = tmp;
        }
        for (size_t i = 0; i < lines; i++)
            *(uint64_t *)(a + (size_t)order[i] * 64) = (uint64_t)order[(i + 1) % lines] * 64;
        free(order);
        t = now();
        uint64_t at = 0;
        for (uint32_t i = 0; i < LATENCY_STEPS; i++) at = *(volatile uint64_t *)(a + at);
        sum = at;
    }
    report(which, sum, t);
    return 0;
}

/* Each width runs the same four kernels over the same data: a float dot product, saxpy, an int32
 * sum and a count of bytes equal to a value (the memchr shape). */
static float xs[VECTOR_FLOATS] __attribute__((aligned(64))), ys[VECTOR_FLOATS] __attribute__((aligned(64)));
static int32_t ints[VECTOR_FLOATS] __attribute__((aligned(64)));
static uint8_t text[VECTOR_FLOATS * 4] __attribute__((aligned(64)));

static uint64_t fold(float dot, int64_t isum, uint64_t matches) {
    /* Summation order differs by width, so the float part is rounded before it enters. */
    return (uint64_t)(int64_t)(dot * 1e-3f) * 1000003u + (uint64_t)isum * 31 + matches + (uint64_t)(int64_t)ys[17];
}

__attribute__((target("sse2"))) static uint64_t kernels_sse2(void) {
    float dot = 0; int64_t isum = 0; uint64_t matches = 0;
    for (int rep = 0; rep < VECTOR_REPS; rep++) {
        __m128 acc = _mm_setzero_ps(), a = _mm_set1_ps(1e-6f);
        __m128i iacc = _mm_setzero_si128(), needle = _mm_set1_epi8('e');
        for (int i = 0; i < VECTOR_FLOATS; i += 4) {
            __m128 x = _mm_load_ps(xs + i), y = _mm_load_ps(ys + i);
            acc = _mm_add_ps(acc, _mm_mul_ps(x, y));
            _mm_store_ps(ys + i, _mm_add_ps(_mm_mul_ps(a, x), y));
            iacc = _mm_add_epi32(iacc, _mm_load_si128((const __m128i *)(ints + i)));
        }
        for (int i = 0; i < (int)sizeof text; i += 16) {
            __m128i bytes = _mm_load_si128((const __m128i *)(text + i));
            matches += __builtin_popcount(_mm_movemask_epi8(_mm_cmpeq_epi8(bytes, needle)));
        }
        float lanes[4]; int32_t ilanes[4];
        _mm_storeu_ps(lanes, acc); _mm_storeu_si128((__m128i *)ilanes, iacc);
        dot += lanes[0] + lanes[1] + lanes[2] + lanes[3];
        isum += (int64_t)ilanes[0] + ilanes[1] + ilanes[2] + ilanes[3];
    }
    return fold(dot, isum, matches);
}

__attribute__((target("avx2,fma"))) static uint64_t kernels_avx2(void) {
    float dot = 0; int64_t isum = 0; uint64_t matches = 0;
    for (int rep = 0; rep < VECTOR_REPS; rep++) {
        __m256 acc = _mm256_setzero_ps(), a = _mm256_set1_ps(1e-6f);
        __m256i iacc = _mm256_setzero_si256(), needle = _mm256_set1_epi8('e');
        for (int i = 0; i < VECTOR_FLOATS; i += 8) {
            __m256 x = _mm256_load_ps(xs + i), y = _mm256_load_ps(ys + i);
            acc = _mm256_fmadd_ps(x, y, acc);
            _mm256_store_ps(ys + i, _mm256_fmadd_ps(a, x, y));
            iacc = _mm256_add_epi32(iacc, _mm256_load_si256((const __m256i *)(ints + i)));
        }
        for (int i = 0; i < (int)sizeof text; i += 32) {
            __m256i bytes = _mm256_load_si256((const __m256i *)(text + i));
            matches += __builtin_popcount(_mm256_movemask_epi8(_mm256_cmpeq_epi8(bytes, needle)));
        }
        float lanes[8]; int32_t ilanes[8];
        _mm256_storeu_ps(lanes, acc); _mm256_storeu_si256((__m256i *)ilanes, iacc);
        for (int k = 0; k < 8; k++) { dot += lanes[k]; isum += ilanes[k]; }
    }
    return fold(dot, isum, matches);
}

__attribute__((target("avx512f,avx512bw"))) static uint64_t kernels_avx512(void) {
    float dot = 0; int64_t isum = 0; uint64_t matches = 0;
    for (int rep = 0; rep < VECTOR_REPS; rep++) {
        __m512 acc = _mm512_setzero_ps(), a = _mm512_set1_ps(1e-6f);
        __m512i iacc = _mm512_setzero_si512(), needle = _mm512_set1_epi8('e');
        for (int i = 0; i < VECTOR_FLOATS; i += 16) {
            __m512 x = _mm512_load_ps(xs + i), y = _mm512_load_ps(ys + i);
            acc = _mm512_fmadd_ps(x, y, acc);
            _mm512_store_ps(ys + i, _mm512_fmadd_ps(a, x, y));
            iacc = _mm512_add_epi32(iacc, _mm512_load_si512(ints + i));
        }
        for (int i = 0; i < (int)sizeof text; i += 64)
            matches += __builtin_popcountll(_mm512_cmpeq_epi8_mask(_mm512_load_si512(text + i), needle));
        dot += _mm512_reduce_add_ps(acc);
        isum += _mm512_reduce_add_epi32(iacc);
    }
    return fold(dot, isum, matches);
}

static int bench_vector(const char *width) {
    __builtin_cpu_init();
    uint64_t (*kernels)(void);
    if (!strcmp(width, "sse2")) kernels = kernels_sse2;
    else if (!strcmp(width, "avx2") && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) kernels = kernels_avx2;
    else if (!strcmp(width, "avx512") && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) kernels = kernels_avx512;
    else { printf("vec-%s unsupported\n", width); return 2; }
    for (int i = 0; i < VECTOR_FLOATS; i++) {
        xs[i] = (float)(i % 97) * 0.5f;
        ys[i] = (float)(i % 31) * 0.25f;
        ints[i] = i * 7 - 1000;
    }
    for (size_t i = 0; i < sizeof text; i++) text[i] = "the emulator translates guest code"[i % 34];
    double t = now();
    uint64_t sum = kernels();
    char name[32];
    snprintf(name, sizeof name, "vec-%s", width);
    report(name, sum, t);
    return 0;
}

int main(int argc, char **argv) {
    if (argc >= 4 && !strcmp(argv[1], "gen")) return gen(argv[2], (unsigned)atoi(argv[3]));
    if (argc >= 2 && !strcmp(argv[1], "int")) return bench_int();
    if (argc >= 2 && !strcmp(argv[1], "fp")) return bench_fp();
    if (argc >= 2 && (!strcmp(argv[1], "memcpy") || !strcmp(argv[1], "memset") ||
                      !strcmp(argv[1], "memread") || !strcmp(argv[1], "latency")))
        return bench_memory(argv[1]);
    if (argc >= 3 && !strcmp(argv[1], "vec")) return bench_vector(argv[2]);
    if (argc >= 2 && !strcmp(argv[1], "cpu")) {
        __builtin_cpu_init();
        printf("cpu sse4.2=%d avx=%d avx2=%d fma=%d avx512f=%d avx512bw=%d aes=%d pclmul=%d sha=%d vaes=%d\n",
               __builtin_cpu_supports("sse4.2"), __builtin_cpu_supports("avx"), __builtin_cpu_supports("avx2"),
               __builtin_cpu_supports("fma"), __builtin_cpu_supports("avx512f"), __builtin_cpu_supports("avx512bw"),
               __builtin_cpu_supports("aes"), __builtin_cpu_supports("pclmul"), __builtin_cpu_supports("sha"),
               __builtin_cpu_supports("vaes"));
        return 0;
    }
    fprintf(stderr, "usage: tcgbench gen FILE MIB | int | fp | memcpy | memset | memread | latency | vec sse2|avx2|avx512 | cpu\n");
    return 1;
}
