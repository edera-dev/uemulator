// Loops the compilers turn into vector code, for every element type, and the same shapes written
// with the vector extensions both compilers share.
#include "compiled.h"

#define ARRAYS(T)                                                                                  \
    const u32 count = MIN(n, 75);                                                                  \
    const T *restrict a = (const T *)(in + sizeof(T) * (u32)(arg & 3));                            \
    const T *restrict b = (const T *)(in + 0x1000);                                                \
    T *restrict c = (T *)(out + sizeof(T) * (u32)(arg >> 2 & 7)), *restrict d = c + 96

#define ARITHMETIC(name, T, U, W)                                                                  \
    KERNEL name##_map(PARAMS) {                                                                    \
        UNUSED;                                                                                    \
        ARRAYS(T);                                                                                 \
        T *restrict e = d + 96;                                                                    \
        for (u32 i = 0; i < count; i++) c[i] = (T)((U)a[i] + (U)b[i]);                             \
        for (u32 i = 0; i < count; i++) d[i] = (T)((U)a[i] * (U)b[i] - (U)c[i]);                   \
        for (u32 i = 0; i < count; i++) e[i] = (T)((a[i] & ~b[i]) | (c[i] ^ d[i]));                \
        for (u32 i = 0; i < count; i++) c[i] = (T)((U)c[i] >> 3) ^ (T)((U)d[i] << 2) ^ (T)(a[i] >> 1); \
        for (u32 i = 0; i < count; i++) d[i] = (T)((U)d[i] + (U)(T)(b[i] >> (e[i] & (sizeof(T) * 8 - 1)))); \
        return count + (u64)c[5];                                                                  \
    }                                                                                              \
    KERNEL name##_choose(PARAMS) {                                                                 \
        UNUSED;                                                                                    \
        ARRAYS(T);                                                                                 \
        T *restrict e = d + 96;                                                                    \
        const T key = (T)arg;                                                                      \
        for (u32 i = 0; i < count; i++) c[i] = a[i] < b[i] ? a[i] : b[i];                          \
        for (u32 i = 0; i < count; i++) d[i] = a[i] > b[i] ? a[i] : b[i];                          \
        for (u32 i = 0; i < count; i++) e[i] = a[i] == key ? b[i] : (T)(a[i] < 0 ? (U)-(U)a[i] : (U)a[i]); \
        for (u32 i = 0; i < count; i++)                                                            \
            if (c[i] != d[i]) e[i] = (T)((U)d[i] - (U)c[i]);                                       \
        for (u32 i = 0; i < count; i++) c[i] = (T)(d[i] >= key) - (T)(e[i] != 7);                  \
        return count;                                                                              \
    }                                                                                              \
    KERNEL name##_reduce(PARAMS) {                                                                 \
        UNUSED;                                                                                    \
        ARRAYS(T);                                                                                 \
        U sum = 0, product = 1, all = (U)-1, any = 0, parity = 0;                                  \
        W wide = 0, dot = 0;                                                                       \
        T low = a[0], high = a[0];                                                                 \
        u32 equal = 0;                                                                             \
        for (u32 i = 0; i < count; i++) sum = (U)(sum + (U)a[i]);                                  \
        for (u32 i = 0; i < count; i++) product = (U)(product * (U)(a[i] | 1));                    \
        for (u32 i = 0; i < count; i++) all &= (U)(a[i] | b[i]), any |= (U)a[i], parity ^= (U)b[i]; \
        for (u32 i = 0; i < count; i++) wide = (W)((u64)wide + (u64)a[i]);                         \
        for (u32 i = 0; i < count; i++) dot = (W)((u64)dot + (u64)((W)a[i] * (W)b[i]));            \
        for (u32 i = 0; i < count; i++) low = a[i] < low ? a[i] : low, high = a[i] > high ? a[i] : high; \
        for (u32 i = 0; i < count; i++) equal += a[i] == b[i];                                     \
        c[0] = (T)sum, c[1] = (T)product, c[2] = (T)all, c[3] = (T)any, c[4] = (T)parity;          \
        c[5] = low, c[6] = high, d[0] = 0;                                                         \
        return mix((u64)wide, (u64)dot) + equal;                                                   \
    }                                                                                              \
    KERNEL name##_move(PARAMS) {                                                                   \
        UNUSED;                                                                                    \
        ARRAYS(T);                                                                                 \
        for (u32 i = 0; i < count; i++) c[i] = a[count - i];                                       \
        for (u32 i = 0; i < count / 2; i++) d[2 * i] = a[i], d[2 * i + 1] = b[i];                  \
        for (u32 i = 0; i < count / 2; i++) c[i] = (T)((U)c[i] + (U)b[2 * i + 1]);                 \
        for (u32 i = 0; i + 2 < count; i += 3) {                                                   \
            T t = d[i];                                                                            \
            d[i] = d[i + 2], d[i + 2] = t, d[i + 1] = (T)i;                                        \
        }                                                                                          \
        T *restrict e = d + 96;                                                                    \
        for (u32 i = 0; i < count; i++) e[i] = a[((const u8 *)b)[i]];                              \
        T *restrict f = e + 256;                                                                   \
        for (u32 i = 0; i < count; i++) f[in[i]] = b[i];                                           \
        for (u32 i = 0; i < count; i++) e[i] = (T)((U)e[i] + (U)i * 3);                            \
        T kept = 0;                                                                                \
        u32 used = 0;                                                                              \
        for (u32 i = 0; i < count; i++)                                                            \
            if (a[i] > b[i]) f[256 + used++] = a[i];                                               \
        for (u32 i = 0; i < count; i++) kept = (T)((U)kept + (U)e[i]), e[i] = kept;                \
        return used;                                                                               \
    }
ARITHMETIC(k_i8, i8, u8, i32)
ARITHMETIC(k_u8, u8, u8, u32)
ARITHMETIC(k_i16, i16, u32, i64)
ARITHMETIC(k_u16, u16, u32, u64)
ARITHMETIC(k_i32, i32, u32, i64)
ARITHMETIC(k_u32, u32, u32, u64)
ARITHMETIC(k_i64, i64, u64, u64)
ARITHMETIC(k_u64, u64, u64, u64)

KERNEL k_widths(PARAMS) {
    UNUSED;
    // widening, narrowing, saturating, averaging and multiplying high
    const u32 count = MIN(n, 70);
    const i8 *restrict a8 = (const i8 *)in;
    const u8 *restrict u8s = in + 0x800;
    const i16 *restrict a16 = (const i16 *)(in + 0x1000), *restrict b16 = (const i16 *)(in + 0x1800);
    const i32 *restrict a32 = (const i32 *)(in + 0x2000);
    const u64 *restrict a64 = (const u64 *)(in + 0x3000);
    i16 *restrict o16 = (i16 *)out;
    i32 *restrict o32 = (i32 *)(out + 0x400);
    u8 *restrict o8 = out + 0x800;
    i64 *restrict o64 = (i64 *)(out + 0xc00);
    u32 *restrict p32 = (u32 *)(out + 0x1000);
    for (u32 i = 0; i < count; i++) o16[i] = (i16)(a8[i] + u8s[i]);
    for (u32 i = 0; i < count; i++) o32[i] = a16[i] * b16[i] + a8[i];
    for (u32 i = 0; i < count; i++) o64[i] = (i64)a32[i] * a16[i];
    for (u32 i = 0; i < count; i++) {
        i32 s = a16[i] + b16[i];
        o16[i] = (i16)(s > 32767 ? 32767 : s < -32768 ? -32768 : s);
    }
    for (u32 i = 0; i < count; i++) o8[i] = (u8)(o16[i] < 0 ? 0 : o16[i] > 255 ? 255 : o16[i]);
    for (u32 i = 0; i < count; i++) o8[i] = (u8)((o8[i] + u8s[i] + 1) >> 1);
    for (u32 i = 0; i < count; i++) o16[i] = (i16)((a16[i] * b16[i]) >> 16);
    for (u32 i = 0; i < count; i++) p32[i] = (u32)(a64[i] >> 17);
    for (u32 i = 0; i < count; i++) p32[i] ^= (u32)a16[i] & 0xffff;
    for (u32 i = 0; i < count; i++) o64[i] += (i64)(a64[i] >> 40) - a8[i];
    u32 difference = 0;
    for (u32 i = 0; i < count; i++) difference += (u32)(u8s[i] > in[i] ? u8s[i] - in[i] : in[i] - u8s[i]);
    u32 squares = 0;
    for (u32 i = 0; i < count; i++) squares += (u32)(a8[i] * u8s[i]);
    i32 pairs = 0;
    for (u32 i = 0; i < count; i++) pairs += (a16[i] >> 4) * (b16[i] >> 4) / 16;
    return difference + ((u64)squares << 32) + (u64)(i64)pairs;
}

#define FLOAT_LOOPS(name, T, I, INPUT, MIX, SQRT, FLOOR)                                           \
    KERNEL name(PARAMS) {                                                                          \
        UNUSED;                                                                                    \
        const u32 count = MIN(n, 66);                                                              \
        T a[70], b[70], c[70], *restrict d = (T *)out;                                             \
        I *restrict e = (I *)(out + 0x400);                                                        \
        for (u32 i = 0; i < 70; i++) a[i] = INPUT(in + 4 * i), b[i] = INPUT(in + 4 * i + 2) + (T)0.125; \
        for (u32 i = 0; i < count; i++) c[i] = a[i] * b[i] + (T)2;                                 \
        for (u32 i = 0; i < count; i++) d[i] = (a[i] - c[i]) / (b[i] * b[i] + 1);                  \
        for (u32 i = 0; i < count; i++) d[i] = a[i] < b[i] ? d[i] : -d[i];                         \
        for (u32 i = 0; i < count; i++) c[i] = SQRT(a[i] < 0 ? -a[i] : a[i]);                      \
        for (u32 i = 0; i < count; i++) d[i] += FLOOR(b[i]) * (T)0.5;                              \
        for (u32 i = 0; i < count; i++) e[i] = (I)(i32)a[i] + (I)(c[i] > 3);                       \
        for (u32 i = 0; i < count; i++) d[i] = d[i] + (T)(i32)e[i] * (T)0.25;                      \
        for (u32 i = 0; i < count; i++)                                                            \
            if (b[i] >= 0) d[i] = d[i] * 2;                                                        \
        T sum = 0, high = a[0], low = b[0];                                                        \
        for (u32 i = 0; i < count; i++) sum += d[i];                                               \
        for (u32 i = 0; i < count; i++) high = a[i] > high ? a[i] : high, low = b[i] < low ? b[i] : low; \
        u32 at = 0;                                                                                \
        for (u32 i = 0; i < count; i++) at += a[i] == b[i] || c[i] <= (T)1.5;                      \
        for (u32 i = 0; i < count; i++) c[i] = a[in[i] % 70] - b[count - i];                       \
        for (u32 i = 0; i + 1 < count; i += 2) { /* complex products */                            \
            T r = c[i] * a[i] - c[i + 1] * a[i + 1], m = c[i] * a[i + 1] + c[i + 1] * a[i];        \
            c[i] = r, c[i + 1] = m;                                                                \
        }                                                                                          \
        for (u32 i = 0; i < count; i++) d[80 + i] = c[i];                                          \
        /* a zero's sign may differ between min(0, -0) and max(0, -0) */                           \
        return MIX(MIX(MIX(arg, sum), high + 1), low + 1) + at;                                    \
    }
FLOAT_LOOPS(k_loops_f32, f32, i32, small_f32, mix_f32, __builtin_sqrtf, __builtin_floorf)
FLOAT_LOOPS(k_loops_f64, f64, i64, small_f64, mix_f64, __builtin_sqrt, __builtin_floor)

KERNEL k_mixed_loops(PARAMS) {
    UNUSED;
    const u32 count = MIN(n, 60);
    f32 *restrict f = (f32 *)out;
    f64 *restrict g = (f64 *)(out + 0x200);
    i32 *restrict w = (i32 *)(out + 0x600);
    u8 *restrict bytes = out + 0x800;
    i64 *restrict q = (i64 *)(out + 0xa00);
    u16 *restrict s = (u16 *)(out + 0xe00);
    for (u32 i = 0; i < count; i++) f[i] = (f32)(i16)load16(in + 2 * i) * 0.5f;
    for (u32 i = 0; i < count; i++) g[i] = (f64)f[i] + in[i];
    for (u32 i = 0; i < count; i++) f[i] = (f32)(g[i] * 0.3);
    for (u32 i = 0; i < count; i++) w[i] = (i32)g[i] - (i32)f[i];
    for (u32 i = 0; i < count; i++) bytes[i] = (u8)((u32)w[i] >> 3);
    for (u32 i = 0; i < count; i++) f[i] += (f32)load32(in + 4 * i);
    for (u32 i = 0; i < count; i++) q[i] = (i64)(g[i] * 1000);
    for (u32 i = 0; i < count; i++) g[i] += (f64)(q[i] >> 3) + (f64)(load64(in + 8 * i) >> 12);
    for (u32 i = 0; i < count; i++) s[i] = (u16)(i32)(f[i] < 60000 ? f[i] < 0 ? 0 : f[i] : 60000);
    return count + arg;
}

KERNEL k_filters(PARAMS) {
    UNUSED;
    // image work: blur, blend, a threshold, a histogram, a transpose
    enum { W = 24, H = 10 };
    const u8 *restrict pixels = in + n % 64;
    u8 *restrict blurred = out, *restrict turned = out + 0x200, *restrict blended = out + 0x400;
    u16 row[W];
    u32 histogram[16] = {0};
    for (u32 y = 1; y + 1 < H; y++) {
        for (u32 x = 0; x < W; x++)
            row[x] = (u16)(pixels[(y - 1) * W + x] + 2 * pixels[y * W + x] + pixels[(y + 1) * W + x]);
        for (u32 x = 1; x + 1 < W; x++) blurred[y * W + x] = (u8)((row[x - 1] + 2 * row[x] + row[x + 1] + 8) >> 4);
    }
    for (u32 y = 0; y < H; y++)
        for (u32 x = 0; x < W; x++) turned[x * H + y] = blurred[y * W + x];
    for (u32 i = 0; i < W * H; i++) blended[i] = (u8)((pixels[i] * 77 + blurred[i] * 179 + 128) >> 8);
    for (u32 i = 0; i < W * H; i++) blended[i] = blended[i] > 100 ? 255 : blended[i];
    for (u32 i = 0; i < W * H; i++) histogram[blended[i] >> 4]++;
    memcpy(out + 0x600, histogram, sizeof histogram);
    u16 *restrict packed = (u16 *)(out + 0x800);  // RGB565 and back to grey
    for (u32 i = 0; i < 60; i++)
        packed[i] = (u16)((pixels[3 * i] >> 3) << 11 | (pixels[3 * i + 1] >> 2) << 5 | pixels[3 * i + 2] >> 3);
    u32 grey = 0;
    for (u32 i = 0; i < 60; i++) grey += (packed[i] >> 11) * 9u + (packed[i] >> 5 & 63) * 9u + (packed[i] & 31) * 3u;
    return grey + arg;
}

KERNEL k_bit_loops(PARAMS) {
    UNUSED;
    const u32 count = MIN(n, 64);
    const u32 *restrict a = (const u32 *)in;
    const u64 *restrict q = (const u64 *)(in + 0x400);
    u32 *restrict c = (u32 *)out;
    u64 *restrict d = (u64 *)(out + 0x200);
    u16 *restrict s = (u16 *)(out + 0x600);
    for (u32 i = 0; i < count; i++) c[i] = (u32)__builtin_popcount(a[i]);
    for (u32 i = 0; i < count; i++) d[i] = (u64)__builtin_popcountll(q[i]) + rotl64(q[i], 13);
    for (u32 i = 0; i < count; i++) c[i] += rotl32(a[i], a[i + 1]) ^ __builtin_bswap32(a[i]);
    for (u32 i = 0; i < count; i++) d[i] ^= (q[i] & q[i + 1]) | (~q[i] & q[i + 2]);
    for (u32 i = 0; i < count; i++) d[i] ^= q[i] ^ q[i + 3] ^ q[i + 5];
    for (u32 i = 0; i < count; i++) c[i] ^= 1u << (a[i] & 31) | a[i] >> (a[i + 2] & 31);
    for (u32 i = 0; i < count; i++) d[i] += q[i] << (q[i + 1] & 63) ^ (u64)((i64)q[i] >> (q[i + 2] & 63));
    for (u32 i = 0; i < count; i++) s[i] = __builtin_bswap16(((const u16 *)in)[i]);
    for (u32 i = 0; i < count; i++) c[i] += a[i] ? (u32)__builtin_clz(a[i]) : 32;
    u64 all = 0;
    for (u32 i = 0; i < count; i++) all += (a[i] & 0x80000000u) != 0;
    return all + arg;
}

typedef u8 b16 __attribute__((vector_size(16)));
typedef i8 c16 __attribute__((vector_size(16)));
typedef u16 h8 __attribute__((vector_size(16)));
typedef i16 s8 __attribute__((vector_size(16)));
typedef u32 w4 __attribute__((vector_size(16)));
typedef i32 i4 __attribute__((vector_size(16)));
typedef u64 q2 __attribute__((vector_size(16)));
typedef f32 f4 __attribute__((vector_size(16)));
typedef f64 d2 __attribute__((vector_size(16)));
typedef u32 w8 __attribute__((vector_size(32)));
typedef i64 l4 __attribute__((vector_size(32)));
typedef f32 f8 __attribute__((vector_size(32)));
typedef u8 b64 __attribute__((vector_size(64)));
typedef i32 i16s __attribute__((vector_size(64)));
typedef u32 w16 __attribute__((vector_size(64)));
typedef u64 q8 __attribute__((vector_size(64)));
typedef f64 d8 __attribute__((vector_size(64)));

KERNEL k_shuffles128(PARAMS) {
    UNUSED;
    b16 x, y = {0};
    w4 total = {(u32)arg, 1, 2, 3};
    for (u32 i = 0; i < 1 + n % 4; i++) {
        memcpy(&x, in + 16 * i, 16);
        y ^= __builtin_shufflevector(x, y, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6, 22, 7, 23);
        y += __builtin_shufflevector(x, y, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20);
        h8 s = (h8)x * (h8)y;
        s = __builtin_shufflevector(s, s, 2, 0, 3, 1, 4, 5, 6, 7) + __builtin_shufflevector(s, (h8)x, 0, 9, 2, 11, 4, 13, 6, 15);
        w4 w = (w4)s;
        w = __builtin_shufflevector(w, total, 3, 2, 5, 4) - __builtin_shufflevector(w, w, 1, 1, 3, 3);
        total += w ^ (w4)__builtin_shufflevector((q2)x, (q2)w, 1, 2);
        total[i & 3] += x[i * 3 & 15] + s[i & 7];
        i4 mask = (i4)total > (i4)w;
        total = (total & (w4)mask) | (w & ~(w4)mask);
        c16 low = (c16)x < (c16)y;
        s8 high = (s8)x >= (s8)y;
        total ^= (w4)low + (w4)high;
        total = total >> 3 | total << ((w4){1, 2, 3, 4} + i);
    }
    memcpy(out, &total, 16);
    memcpy(out + 16, &y, 16);
    return total[0] + (u64)total[3];
}

KERNEL k_shuffles_wide(PARAMS) {
    UNUSED;
    w8 a, b;
    b64 x;
    q8 q;
    memcpy(&a, in, 32), memcpy(&b, in + 40, 32), memcpy(&x, in + 64 + n % 8, 64), memcpy(&q, in + 200, 64);
    a = __builtin_shufflevector(a, b, 0, 8, 1, 9, 4, 12, 5, 13) + __builtin_shufflevector(a, b, 7, 6, 5, 4, 3, 2, 1, 0);
    b ^= __builtin_shufflevector(a, a, 4, 5, 6, 7, 0, 1, 2, 3) * b;
    l4 wide = __builtin_convertvector(__builtin_shufflevector(b, b, 1, 3, 5, 7), l4);
    wide = (wide & 0xffffffffffff) * (l4){3, -5, 7, -9} + ((l4)a > (l4)b);
    i16s d = (i16s)x;
    d = (i16s)((w16)d * 3 + __builtin_shufflevector((w16)d, (w16)q, 16, 1, 18, 3, 20, 5, 22, 7, 24, 9, 26, 11, 28, 13, 30, 15));
    i16s larger = d > (i16s)q;
    d = (d & larger) | ((i16s)q & ~larger);
    x = __builtin_shufflevector((b64)d, x, 63, 1, 61, 3, 59, 5, 57, 7, 55, 9, 53, 11, 51, 13, 49, 15, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79,
                                16, 17, 18, 19, 20, 21, 22, 23, 100, 101, 102, 103, 104, 105, 106, 107, 0, 0, 0, 0, 2, 2, 2, 2, 40, 41, 42, 43, 44, 45, 46, 47);
    q = (q << 7) ^ (q >> ((q8)d & 63)) ^ (q8)x;
    q[n & 7] = arg;
    memcpy(out, &a, 32), memcpy(out + 32, &b, 32), memcpy(out + 64, &wide, 32), memcpy(out + 128, &d, 64);
    memcpy(out + 192, &x, 64), memcpy(out + 256, &q, 64);
    return q[0] ^ (u64)wide[2];
}

KERNEL k_vector_floats(PARAMS) {
    UNUSED;
    f4 a, b;
    f8 c;
    d8 e;
    d2 g = {small_f64(in + 90), 2};
    for (u32 i = 0; i < 4; i++) a[i] = small_f32(in + 2 * i), b[i] = small_f32(in + 2 * i + 8) + 0.5f;
    for (u32 i = 0; i < 8; i++) c[i] = small_f32(in + 2 * i + 20), e[i] = small_f64(in + 4 * i + n % 8);
    u64 h = arg;
    for (u32 k = 0; k < 3; k++) {
        f4 t = __builtin_shufflevector(a, b, 0, 4, 1, 5) * __builtin_shufflevector(a, b, 2, 3, 6, 7);
        a = t - b * 0.25f, b = (f4)(((i4)(a < b) & (i4)a) | (~(i4)(a < b) & (i4)b));
        b = b * 0.5f + 1.0f;
        c = __builtin_shufflevector(c, c, 1, 0, 3, 2, 5, 4, 7, 6) - c * 0.125f;
        c = c + __builtin_shufflevector(a, b, 0, 1, 2, 3, 4, 5, 6, 7);
        e = e / (1.0 + e * e) + __builtin_convertvector(c, d8);
        e = __builtin_shufflevector(e, e, 7, 6, 5, 4, 3, 2, 1, 0);
        g += __builtin_shufflevector(e, e, 1, 6) * g[k & 1];
        i4 n4 = __builtin_convertvector(a * 16.0f, i4);
        a += __builtin_convertvector(n4 >> 2, f4);
    }
    for (u32 i = 0; i < 4; i++) h = mix_f32(h, a[i]), h = mix_f32(h, b[i]);
    for (u32 i = 0; i < 8; i++) h = mix_f32(h, c[i]), h = mix_f64(h, e[i]);
    return mix_f64(mix_f64(h, g[0]), g[1]);
}

KERNEL k_matrix_blocks(PARAMS) {
    UNUSED;
    enum { D = 9 };
    const i32 *restrict a = (const i32 *)in, *restrict b = (const i32 *)(in + 0x400);
    i32 *restrict c = (i32 *)out;
    i16 *restrict t = (i16 *)(out + 0x400);
    f32 m[D * D], *restrict f = (f32 *)(out + 0x800);
    for (u32 i = 0; i < D; i++)
        for (u32 j = 0; j < D; j++) {
            u32 sum = 0;
            for (u32 k = 0; k < D; k++) sum += (u32)a[i * D + k] * (u32)b[k * D + j];
            c[i * D + j] = (i32)sum;
        }
    for (u32 i = 0; i < D * D; i++) m[i] = (f32)(i16)load16(in + 2 * i + n % 8);
    for (u32 i = 0; i < D; i++)
        for (u32 k = 0; k < D; k++)
            for (u32 j = 0; j < D; j++) f[i * D + j] += m[i * D + k] * m[k * D + j];
    for (u32 i = 0; i < 8; i++)
        for (u32 j = 0; j < 8; j++) t[j * 8 + i] = (i16)load16(in + 2 * (i * 8 + j));
    return (u32)c[D] + arg;
}
