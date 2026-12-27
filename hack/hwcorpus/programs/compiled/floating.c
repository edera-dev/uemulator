// Floating point that means the same whoever compiles it: no contraction, no reassociation, and
// NaNs made canonical before they are hashed. On the x87 the results carry excess precision, so
// compiled.py does not compare those builds with the others.
#include "compiled.h"

#define ABS(x) ((x) < 0 ? -(x) : (x))

#define ELEMENTARY(name, T, INPUT, MIX, SQRT)                                                      \
    KERNEL name(PARAMS) {                                                                          \
        UNUSED;                                                                                    \
        u64 h = arg;                                                                               \
        T sum = 0, lost = 0, mean = 0, spread = 0;                                                 \
        for (u32 i = 0; i < MIN(n, 24); i++) {                                                     \
            T x = INPUT(in + 4 * i), y = INPUT(in + 4 * i + 2) + (T)0.5;                           \
            T t = x - (T)(i32)x, series = 1;                                                       \
            for (int k = 8; k; k--) series = 1 + series * t / (T)k; /* exp */                      \
            T s = t * t, sine = t * (1 - s / 6 * (1 - s / 20 * (1 - s / 42)));                     \
            T a = ABS(y) + 1, root = a, inverse = 1 / a;                                           \
            for (int k = 0; k < 4; k++) root = (T)0.5 * (root + a / root);                         \
            inverse = inverse * (2 - a * inverse);                                                 \
            T corrected = x - lost, next = sum + corrected; /* Kahan */                            \
            lost = (next - sum) - corrected, sum = next;                                           \
            T away = x - mean; /* Welford */                                                       \
            mean += away / (T)(i + 1), spread += away * (x - mean);                                \
            h = MIX(h, series), h = MIX(h, sine), h = MIX(h, root), h = MIX(h, inverse);           \
            h = MIX(h, SQRT(a) - x * y + x / y);                                                   \
        }                                                                                          \
        h = MIX(h, sum), h = MIX(h, mean);                                                         \
        return MIX(h, spread);                                                                     \
    }
ELEMENTARY(k_elementary_f32, f32, small_f32, mix_f32, __builtin_sqrtf)
ELEMENTARY(k_elementary_f64, f64, small_f64, mix_f64, __builtin_sqrt)

#define LINEAR(name, T, INPUT, MIX)                                                                \
    KERNEL name(PARAMS) {                                                                          \
        UNUSED;                                                                                    \
        enum { D = 4 };                                                                            \
        T a[D][D + 1], product[D][D], norm = 0;                                                    \
        for (u32 i = 0; i < D; i++)                                                                \
            for (u32 j = 0; j <= D; j++) a[i][j] = INPUT(in + 4 * (i * 5 + j) + n % 64) + (i == j ? 300 : 0); \
        for (u32 i = 0; i < D; i++)                                                                \
            for (u32 j = 0; j < D; j++) {                                                          \
                product[i][j] = 0;                                                                 \
                for (u32 k = 0; k < D; k++) product[i][j] += a[i][k] * a[k][j];                    \
                norm += product[i][j] * product[i][j];                                             \
            }                                                                                      \
        for (u32 c = 0; c < D; c++) { /* Gauss, with pivots */                                     \
            u32 pivot = c;                                                                         \
            for (u32 r = c + 1; r < D; r++)                                                        \
                if (ABS(a[r][c]) > ABS(a[pivot][c])) pivot = r;                                    \
            for (u32 k = 0; k <= D; k++) {                                                         \
                T t = a[c][k];                                                                     \
                a[c][k] = a[pivot][k], a[pivot][k] = t;                                            \
            }                                                                                      \
            if (a[c][c] == 0) continue;                                                            \
            for (u32 r = 0; r < D; r++) {                                                          \
                if (r == c) continue;                                                              \
                T f = a[r][c] / a[c][c];                                                           \
                for (u32 k = c; k <= D; k++) a[r][k] -= f * a[c][k];                               \
            }                                                                                      \
        }                                                                                          \
        u64 h = MIX(arg, norm);                                                                    \
        for (u32 i = 0; i < D; i++) h = MIX(h, a[i][i] != 0 ? a[i][D] / a[i][i] : 0);              \
        return h;                                                                                  \
    }
LINEAR(k_linear_f32, f32, small_f32, mix_f32)
LINEAR(k_linear_f64, f64, small_f64, mix_f64)

#define SIGNAL(name, T, INPUT, MIX, SQRT)                                                          \
    KERNEL name(PARAMS) {                                                                          \
        UNUSED;                                                                                    \
        enum { N = 16 };                                                                           \
        T re[N], im[N], state[2] = {0, 0}, filtered[N];                                            \
        for (u32 i = 0; i < N; i++) {                                                              \
            u32 r = (i & 1) << 3 | (i & 2) << 1 | (i & 4) >> 1 | i >> 3;                           \
            re[r] = INPUT(in + 4 * i + n % 32), im[r] = 0;                                         \
        }                                                                                          \
        T cosine = -1, sine = 0;                                                                   \
        for (u32 half = 1; half < N; half *= 2) {                                                  \
            T wr = 1, wi = 0;                                                                      \
            for (u32 j = 0; j < half; j++) {                                                       \
                for (u32 i = j; i < N; i += 2 * half) {                                            \
                    T tr = re[i + half] * wr - im[i + half] * wi;                                  \
                    T ti = re[i + half] * wi + im[i + half] * wr;                                  \
                    re[i + half] = re[i] - tr, im[i + half] = im[i] - ti;                          \
                    re[i] += tr, im[i] += ti;                                                      \
                }                                                                                  \
                T t = wr * cosine - wi * sine;                                                     \
                wi = wr * sine + wi * cosine, wr = t;                                              \
            }                                                                                      \
            sine = -SQRT((1 - cosine) / 2), cosine = SQRT((1 + cosine) / 2);                       \
        }                                                                                          \
        for (u32 i = 0; i < N; i++) { /* a biquad and a short convolution */                       \
            T w = INPUT(in + 4 * i) - state[0] * (T)-1.5 - state[1] * (T)0.625;                    \
            filtered[i] = w * (T)0.25 + state[0] * (T)0.5 + state[1] * (T)0.25;                    \
            state[1] = state[0], state[0] = w;                                                     \
        }                                                                                          \
        u64 h = arg;                                                                               \
        for (u32 i = 0; i < N; i++) h = MIX(h, re[i]), h = MIX(h, im[i]);                          \
        for (u32 i = 0; i + 4 <= N; i++)                                                           \
            h = MIX(h, filtered[i] + filtered[i + 1] * 3 - filtered[i + 2] * 3 - filtered[i + 3]); \
        return h;                                                                                  \
    }
SIGNAL(k_signal_f32, f32, small_f32, mix_f32, __builtin_sqrtf)
SIGNAL(k_signal_f64, f64, small_f64, mix_f64, __builtin_sqrt)

#define SIMULATION(name, T, INPUT, MIX, SQRT)                                                      \
    KERNEL name(PARAMS) {                                                                          \
        UNUSED;                                                                                    \
        struct body { T x, y, z, vx, vy, vz, mass; } b[3];                                         \
        for (u32 i = 0; i < 3; i++) {                                                              \
            const u8 *p = in + 24 * i + n % 16;                                                    \
            b[i] = (struct body){INPUT(p), INPUT(p + 4), INPUT(p + 8), 0, 0, 0, ABS(INPUT(p + 12)) + 1}; \
        }                                                                                          \
        for (u32 step = 0; step < 4; step++) {                                                     \
            for (u32 i = 0; i < 3; i++)                                                            \
                for (u32 j = i + 1; j < 3; j++) {                                                  \
                    T dx = b[i].x - b[j].x, dy = b[i].y - b[j].y, dz = b[i].z - b[j].z;            \
                    T d2 = dx * dx + dy * dy + dz * dz + (T)0.01;                                  \
                    T f = (T)0.125 / (d2 * SQRT(d2));                                              \
                    b[i].vx -= dx * b[j].mass * f, b[i].vy -= dy * b[j].mass * f, b[i].vz -= dz * b[j].mass * f; \
                    b[j].vx += dx * b[i].mass * f, b[j].vy += dy * b[i].mass * f, b[j].vz += dz * b[i].mass * f; \
                }                                                                                  \
            for (u32 i = 0; i < 3; i++)                                                            \
                b[i].x += b[i].vx / 8, b[i].y += b[i].vy / 8, b[i].z += b[i].vz / 8;               \
        }                                                                                          \
        T low = 0, high = 100, target = ABS(INPUT(in)); /* bisection */                            \
        for (u32 i = 0; i < 20; i++) {                                                             \
            T middle = (low + high) / 2;                                                           \
            if (middle * middle * middle < target) low = middle;                                   \
            else high = middle;                                                                    \
        }                                                                                          \
        u64 h = MIX(arg, low);                                                                     \
        for (u32 i = 0; i < 3; i++) h = MIX(h, b[i].x), h = MIX(h, b[i].y), h = MIX(h, b[i].z);    \
        return h;                                                                                  \
    }
SIMULATION(k_simulation_f32, f32, small_f32, mix_f32, __builtin_sqrtf)
SIMULATION(k_simulation_f64, f64, small_f64, mix_f64, __builtin_sqrt)

// Every pair of special values: comparisons, minimum and maximum, and the plain operations.
#define SPECIALS(name, T, LOAD, MIX, COPYSIGN, FMIN, FMAX)                                         \
    KERNEL name(PARAMS) {                                                                          \
        UNUSED;                                                                                    \
        u64 h = arg;                                                                               \
        T best = 0;                                                                                \
        u32 ordered = 0;                                                                           \
        for (u32 i = 0; i < MIN(n, 30); i++) {                                                     \
            T a, b;                                                                                \
            LOAD(&a, in + 8 * i, sizeof a);                                                        \
            LOAD(&b, in + 8 * i + 8, sizeof b);                                                    \
            u32 bits = (u32)(a < b) | (u32)(a <= b) << 1 | (u32)(a > b) << 2 | (u32)(a >= b) << 3 | \
                       (u32)(a == b) << 4 | (u32)(a != b) << 5 | (u32)(a != a) << 6;               \
            bits |= (u32)__builtin_isunordered(a, b) << 7 | (u32)__builtin_isless(a, b) << 8 |     \
                    (u32)__builtin_islessgreater(a, b) << 9 | (u32)__builtin_isgreaterequal(a, b) << 10; \
            bits |= (u32)!!__builtin_isinf(a) << 11 | (u32)!!__builtin_isnan(b) << 12 |            \
                    (u32)!!__builtin_isfinite(a) << 13 | (u32)!!__builtin_signbit(b) << 14;        \
            if (a > best) best = a;                                                                \
            if (!(a <= b)) ordered++;                                                              \
            if (a == a && b == b) h = MIX(h, a < b ? a : b), h = MIX(h, a > b ? a : b);            \
            if (a == a && b == b && a != b) h = MIX(h, FMIN(a, b)), h = MIX(h, FMAX(a, b));        \
            h = MIX(h, a + b), h = MIX(h, a - b), h = MIX(h, a * b), h = MIX(h, a / b);            \
            if (a == a) h = MIX(h, COPYSIGN(a, b)), h = MIX(h, -a), h = MIX(h, ABS(a));            \
            h = mix(h, bits);                                                                      \
        }                                                                                          \
        return MIX(h, best) + ordered;                                                             \
    }
SPECIALS(k_specials_f32, f32, memcpy, mix_f32, __builtin_copysignf, __builtin_fminf, __builtin_fmaxf)
SPECIALS(k_specials_f64, f64, memcpy, mix_f64, __builtin_copysign, __builtin_fmin, __builtin_fmax)

#define ROUNDINGS(name, T, INPUT, MIX, s)                                                          \
    KERNEL name(PARAMS) {                                                                          \
        UNUSED;                                                                                    \
        u64 h = arg;                                                                               \
        for (u32 i = 0; i < MIN(n, 20); i++) {                                                     \
            T x = INPUT(in + 4 * i) / 16 + (T)(in[i] & 3) / 2;                                     \
            h = MIX(h, __builtin_floor##s(x)), h = MIX(h, __builtin_ceil##s(x));                   \
            h = MIX(h, __builtin_trunc##s(x)), h = MIX(h, __builtin_rint##s(x));                   \
            h = MIX(h, __builtin_nearbyint##s(x) * 3 - __builtin_floor##s(x + (T)0.5));            \
            h = mix(h, (u64)(i64)__builtin_llrint##s(x) + (u64)(i64)__builtin_floor##s(x));        \
            h = MIX(h, x - __builtin_trunc##s(x));                                                 \
        }                                                                                          \
        return h;                                                                                  \
    }
ROUNDINGS(k_rounding_f32, f32, small_f32, mix_f32, f)
ROUNDINGS(k_rounding_f64, f64, small_f64, mix_f64, )

KERNEL k_conversions(PARAMS) {
    UNUSED;
    // between every integer width and both formats, each in range
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 24); i++) {
        u64 q = load64(in + 8 * i);
        u32 shift = in[i] & 63;
        i64 s = (i64)q >> shift;
        u64 u = q >> shift;
        f64 d = (f64)s, e = (f64)u;
        f32 f = (f32)s, g = (f32)u;
        h = mix_f64(h, d), h = mix_f64(h, e), h = mix_f32(h, f), h = mix_f32(h, g);
        h = mix_f64(h, (f64)(i32)q), h = mix_f64(h, (f64)(u32)q), h = mix_f32(h, (f32)(i32)q);
        h = mix_f32(h, (f32)(u32)q), h = mix_f32(h, (f32)(i8)q), h = mix_f64(h, (f64)(u16)q);
        if (d < 9e18 && d > -9e18) h = mix(h, (u64)(i64)(d * 0.75));
        if (e < 1.8e19) h = mix(h, (u64)(e * 0.5));
        if (f < 9e18f && f > -9e18f) h = mix(h, (u64)(i64)f);
        if (g < 1.8e19f) h = mix(h, (u64)g);
        f64 small = (f64)(i32)q / 3;
        h = mix(h, (u64)(i64)(i32)small + (u64)(i64)(i8)(i32)(small / 1e8) + (u16)(ABS(small) / 1e5));
        if (small >= 0) h = mix(h, (u32)(small * 5.5));
        h = mix_f32(h, (f32)small), h = mix_f64(h, (f64)(f32)small * 2);
    }
    return h;
}

KERNEL k_decimal(PARAMS) {
    UNUSED;
    // a value to its shortest digits by trial, and digits to a value
    u64 h = arg;
    u8 *p = out;
    for (u32 i = 0; i < MIN(n, 6); i++) {
        f64 v = ABS(small_f64(in + 4 * i)) + 0.001, scale = 1;
        int exponent = 0;
        while (v / scale >= 10) scale *= 10, exponent++;
        while (v / scale < 1) scale /= 10, exponent--;
        f64 left = v / scale, back = 0;
        u8 digits[17];
        u32 used = 0;
        do {
            i32 digit = (i32)left;
            digits[used++] = (u8)digit;
            left = (left - digit) * 10;
            back = 0;
            for (u32 k = used; k--;) back = back / 10 + digits[k];
        } while (used < 12 && ABS(back * scale - v) > v * 1e-9);
        for (u32 k = 0; k < used; k++) {
            *p++ = (u8)('0' + digits[k]);
            if (!k) *p++ = '.';
        }
        *p++ = 'e', *p++ = exponent < 0 ? '-' : '+', *p++ = (u8)('0' + ABS(exponent));
        h = mix_f64(h, back * scale);
    }
    return h;
}

KERNEL k_colors(PARAMS) {
    UNUSED;
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 16); i++) {
        f32 r = in[3 * i] / 255.0f, g = in[3 * i + 1] / 255.0f, b = in[3 * i + 2] / 255.0f;
        f32 high = MAX(MAX(r, g), b), low = MIN(MIN(r, g), b), range = high - low, hue = 0;
        if (range > 0) hue = high == r ? (g - b) / range + (g < b ? 6 : 0) : high == g ? (b - r) / range + 2 : (r - g) / range + 4;
        f32 luma = 0.299f * r + 0.587f * g + 0.114f * b;
        f32 linear = luma <= 0.04045f ? luma / 12.92f : luma * luma * 0.8f + luma * 0.2f;
        out[4 * i] = (u8)(hue * 42.5f), out[4 * i + 1] = (u8)(range * 255 + 0.5f);
        out[4 * i + 2] = (u8)(high * 255), out[4 * i + 3] = (u8)(linear * 255.0f + 0.5f);
        h = mix_f32(h, linear);
    }
    return h;
}

KERNEL k_bits_of_floats(PARAMS) {
    UNUSED;
    // exponents taken apart and put together through integer registers
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 24); i++) {
        f64 x;
        memcpy(&x, in + 8 * i, 8);
        u64 bits = load64(&x);
        int exponent = (int)(bits >> 52 & 2047);
        if (exponent == 0 || exponent == 2047) continue;
        u64 half = (bits & ~(2047ull << 52)) | 1022ull << 52;
        f64 fraction;
        memcpy(&fraction, &half, 8);
        h = mix_f64(h, fraction), h = mix(h, (u64)(i64)(exponent - 1022));
        u64 power = (u64)(1023 + in[i] % 40) << 52;
        f64 scale;
        memcpy(&scale, &power, 8);
        h = mix_f64(h, fraction * scale + 0.5);
        f32 f = (f32)fraction;
        u32 guess = 0x5f3759df - (load32(&f) >> 1);  // the inverse square root of 1999
        f32 y;
        memcpy(&y, &guess, 4);
        y = ABS(y);
        y = y * (1.5f - ABS(f) * 0.5f * y * y);
        h = mix_f32(h, y);
    }
    return h;
}

static NOINLINE f64 variadic_sum(u32 count, ...) {
    __builtin_va_list list;
    __builtin_va_start(list, count);
    f64 sum = 0;
    for (u32 i = 0; i < count; i++) sum = sum * 0.5 + (i % 3 == 2 ? (f64)__builtin_va_arg(list, i32) : __builtin_va_arg(list, f64));
    __builtin_va_end(list);
    return sum;
}
struct pair { f32 a, b; };
struct half { f64 a; i32 b; };
static NOINLINE struct pair make_pair(f32 a, f64 b, f32 c) { return (struct pair){a * c, (f32)b}; }
static NOINLINE struct half make_half(struct pair p, i32 b) { return (struct half){(f64)p.a + p.b, b}; }
static NOINLINE f64 nine(f64 a, f32 b, f64 c, f32 d, f64 e, f32 f, f64 g, f32 h, f64 i, f32 j) {
    return a + b * c - d * e + f * g - h * i + j;
}
KERNEL k_float_calls(PARAMS) {
    UNUSED;
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 8); i++) {
        f64 x = small_f64(in + 4 * i);
        f32 y = small_f32(in + 2 * i);
        struct pair p = make_pair(y, x, 2);
        struct half q = make_half(p, in[i]);
        h = mix_f64(h, variadic_sum(8, x, 1.5, (i32)i, (f64)y, q.a, q.b, 2.25, x));
        h = mix_f64(h, nine(x, y, q.a, p.a, 1, p.b, x, 3, y, 5) + q.b);
    }
    return h;
}

// Extended precision: the x87 in both word sizes, whatever else the options say.
static u64 mix_long(u64 h, long double v) {
    if (v != v) return mix(h, CANONICAL_NAN);
    return mix(mix(h, load64(&v)), load16((const u8 *)&v + 8));
}
KERNEL k_extended(PARAMS) {
    UNUSED;
    u64 h = arg;
    long double sum = 0, product = 1;
    for (u32 i = 0; i < MIN(n, 20); i++) {
        long double x = (long double)(i64)load64(in + 8 * i) / 3, y = (long double)small_f64(in + 4 * i) + 0.25L;
        sum += x * 1e-6L - y;
        product = product * (1 + 1 / (y * y + 1));
        if (x > y) sum -= 1;
        if (__builtin_signbit(x)) product = -product;
        h = mix_long(h, x / y), h = mix_long(h, __builtin_sqrtl(ABS(x)) + (long double)in[i]);
        h = mix_f64(h, (f64)sum), h = mix_f32(h, (f32)product);
        if (ABS(x) < 9e18L) h = mix(h, (u64)(i64)x + (u64)(i64)(i32)(y));
        h += (u64)(x < y) + (u64)(x >= sum) * 2 + (u64)(x == y) * 4 + (u64)!!__builtin_isnan(y) * 8;
        h = mix_long(h, x < y ? x : y), h = mix_long(h, __builtin_fabsl(y) - __builtin_floorl(y));
    }
    return mix_long(mix_long(h, sum), product);
}
KERNEL k_extended_specials(PARAMS) {
    UNUSED;
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 20); i++) {
        f64 a, b;
        memcpy(&a, in + 8 * i, 8);
        memcpy(&b, in + 8 * i + 8, 8);
        long double x = a, y = b;
        h = mix_long(h, x + y), h = mix_long(h, x - y), h = mix_long(h, x * y), h = mix_long(h, x / y);
        h = mix_long(h, x * x * x * x), h = mix_long(h, x + 1);
        h = mix_f64(h, (f64)(x * y)), h = mix_f32(h, (f32)(x - y));
        h += (u64)(x < y) + (u64)(x == y) * 2 + (u64)!(x > y) * 4 + (u64)!!__builtin_isinf(x) * 8;
    }
    return h;
}

#if defined __SSE2__
KERNEL k_half(PARAMS) {
    UNUSED;
    // _Float16 as storage and as arithmetic: F16C, or the functions of runtime.c
    u64 h = arg;
    _Float16 sum = 0;
    for (u32 i = 0; i < MIN(n, 30); i++) {
        _Float16 a, b;
        memcpy(&a, in + 2 * i, 2);
        memcpy(&b, in + 2 * i + 40, 2);
        _Float16 r = a * b;
        sum = (_Float16)(sum + (_Float16)small_f32(in + 2 * i));
        h = mix_f32(h, (f32)r), h = mix_f32(h, (f32)a), h = mix_f64(h, (f64)(_Float16)(a - b));
        h += (u64)(a < b) + (u64)(a == b) * 2;
        if (r != r) r = 0;
        STORE(out + 2 * i, r);
        STORE(out + 100 + 2 * i, (_Float16)small_f64(in + 4 * i));
    }
    return mix_f32(h, (f32)sum);
}
#endif

KERNEL k_mandelbrot(PARAMS) {
    UNUSED;
    u32 total = 0;
    for (u32 y = 0; y < 4; y++)
        for (u32 x = 0; x < 8; x++) {
            f64 cr = x * 0.375 - 2 + in[n % 64] / 1024.0, ci = y * 0.5 - 1, zr = 0, zi = 0;
            u32 i = 0;
            for (; i < 20 && zr * zr + zi * zi <= 4; i++) {
                f64 t = zr * zr - zi * zi + cr;
                zi = 2 * zr * zi + ci, zr = t;
            }
            out[y * 8 + x] = (u8)i;
            total += i;
        }
    return total + arg;
}
