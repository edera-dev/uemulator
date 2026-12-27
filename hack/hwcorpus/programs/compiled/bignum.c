// Arithmetic wider than a register, software floating point, and finite fields.
#include "compiled.h"

#define LIMBS 8

#define CARRY_CHAIN(name, T)                                                                       \
    KERNEL name(PARAMS) {                                                                          \
        UNUSED;                                                                                    \
        T a[LIMBS], b[LIMBS], sum[LIMBS], difference[LIMBS];                                       \
        memcpy(a, in + n % 64, sizeof a);                                                          \
        memcpy(b, in + 256, sizeof b);                                                             \
        T carry = (T)(arg & 1), borrow = (T)(arg >> 1 & 1);                                        \
        for (u32 round = 0; round < 3; round++) {                                                  \
            for (u32 i = 0; i < LIMBS; i++) {                                                      \
                T partial = (T)(a[i] + b[i]);                                                      \
                T c = partial < a[i];                                                              \
                sum[i] = (T)(partial + carry);                                                     \
                carry = (T)(c | (sum[i] < partial));                                               \
                T less = a[i] < b[i];                                                              \
                partial = (T)(a[i] - b[i]);                                                        \
                difference[i] = (T)(partial - borrow);                                             \
                borrow = (T)(less | (partial < borrow));                                           \
            }                                                                                      \
            memcpy(a, sum, sizeof a);                                                              \
            memcpy(b, difference, sizeof b);                                                       \
        }                                                                                          \
        memcpy(out, a, sizeof a);                                                                  \
        memcpy(out + 128, b, sizeof b);                                                            \
        return (u64)carry * 2 + borrow;                                                            \
    }
CARRY_CHAIN(k_carry_u8, u8)
CARRY_CHAIN(k_carry_u16, u16)
CARRY_CHAIN(k_carry_u32, u32)
CARRY_CHAIN(k_carry_u64, u64)

KERNEL k_bignum_divide(PARAMS) {
    UNUSED;
    // Knuth's algorithm D on 32-bit limbs, then the quotient in decimal
    enum { M = 6, N = 3 };
    u32 u[M + 1], v[N], q[M - N + 1];
    memcpy(u, in + n % 32, M * 4);
    memcpy(v, in + 128, N * 4);
    v[N - 1] |= 1;
    u32 s = (u32)__builtin_clz(v[N - 1]);
    for (u32 i = N - 1; i > 0; i--) v[i] = (u32)(((u64)v[i] << 32 | v[i - 1]) << s >> 32);
    v[0] <<= s;
    u[M] = (u32)((u64)u[M - 1] << s >> 32);
    for (u32 i = M - 1; i > 0; i--) u[i] = (u32)(((u64)u[i] << 32 | u[i - 1]) << s >> 32);
    u[0] <<= s;
    for (int j = M - N; j >= 0; j--) {
        u64 top = (u64)u[j + N] << 32 | u[j + N - 1];
        u64 guess = top / v[N - 1], rest = top % v[N - 1];
        while (guess >> 32 || guess * v[N - 2] > (rest << 32 | u[j + N - 2])) {
            guess--, rest += v[N - 1];
            if (rest >> 32) break;
        }
        i64 borrow = 0, t;
        for (int i = 0; i < N; i++) {
            u64 p = guess * v[i];
            t = (i64)u[i + j] - borrow - (i64)(p & 0xffffffff);
            u[i + j] = (u32)t;
            borrow = (i64)(p >> 32) - (t >> 32);
        }
        t = (i64)u[j + N] - borrow;
        u[j + N] = (u32)t;
        q[j] = (u32)guess;
        if (t < 0) {
            q[j]--;
            u64 carry = 0;
            for (int i = 0; i < N; i++) {
                carry += (u64)u[i + j] + v[i];
                u[i + j] = (u32)carry;
                carry >>= 32;
            }
            u[j + N] += (u32)carry;
        }
    }
    u32 digits = 0;
    for (int nonzero = 1; nonzero;) {
        u64 r = 0;
        nonzero = 0;
        for (int i = M - N; i >= 0; i--) {
            r = r << 32 | q[i];
            q[i] = (u32)(r / 1000000000u);
            r %= 1000000000u;
            nonzero |= q[i] != 0;
        }
        for (u32 i = 0; i < 9; i++, r /= 10) out[digits++] = (u8)('0' + r % 10);
    }
    return u[0] + (u64)u[1] * 3 + (u64)u[2] * 5 + digits + arg;
}

KERNEL k_montgomery(PARAMS) {
    UNUSED;
    // modular exponentiation, 128 bits in 32-bit limbs
    enum { L = 4 };
    u32 m[L], x[L], acc[L];
    memcpy(m, in + n % 64, 16);
    memcpy(x, in + 80, 16);
    m[0] |= 1, m[L - 1] |= 0x80000000u, x[L - 1] &= 0x7fffffff;
    u32 inverse = 1;
    for (int i = 0; i < 5; i++) inverse *= 2 - m[0] * inverse;
    memcpy(acc, x, 16);
    u32 exponent = (u32)arg & 0x3f;
    for (u32 round = 0; round < 7; round++, exponent >>= 1) {
        u32 *factor = exponent & 1 ? x : acc;
        u32 t[L + 2] = {0};
        for (u32 i = 0; i < L; i++) {
            u64 carry = 0;
            for (u32 j = 0; j < L; j++) {
                carry += (u64)acc[j] * factor[i] + t[j];
                t[j] = (u32)carry;
                carry >>= 32;
            }
            carry += t[L];
            t[L] = (u32)carry;
            t[L + 1] = (u32)(carry >> 32);
            u32 k = t[0] * -inverse;
            carry = (u64)k * m[0] + t[0];
            carry >>= 32;
            for (u32 j = 1; j < L; j++) {
                carry += (u64)k * m[j] + t[j];
                t[j - 1] = (u32)carry;
                carry >>= 32;
            }
            carry += t[L];
            t[L - 1] = (u32)carry;
            t[L] = t[L + 1] + (u32)(carry >> 32);
        }
        u32 reduced[L], borrow = 0;
        for (u32 j = 0; j < L; j++) {
            u64 d = (u64)t[j] - m[j] - borrow;
            reduced[j] = (u32)d;
            borrow = (u32)(d >> 63);
        }
        u32 mask = -(u32)(t[L] >= borrow);
        for (u32 j = 0; j < L; j++) acc[j] = (reduced[j] & mask) | (t[j] & ~mask);
    }
    memcpy(out, acc, 16);
    return acc[0] ^ (u64)acc[3] << 32;
}

#ifdef __SIZEOF_INT128__
KERNEL k_int128(PARAMS) {
    UNUSED;
    u128 h = arg;
    for (u32 i = 0; i < MIN(n, 16); i++) {
        u128 a = (u128)load64(in + 16 * i) << 64 | load64(in + 16 * i + 8);
        i128 b = (i128)(a ^ h) >> (in[i] & 63);
        u32 s = in[i + 1] & 127;
        h += a * (u128)b;
        h ^= a << s | a >> (-s & 127);
        h -= (u128)(b >> (s & 63));
        h += (u128)((i128)a < b) + ((a > (u128)b) ? a : 5) + (a == (u128)b);
        if ((i64)a) h += a / (u64)a + a % 10;
        if (b) h ^= (u128)((i128)a / b) + (u128)((i128)a % b);
        i128 r;
        h += (u128)__builtin_add_overflow((i128)a, b, &r);
        h ^= (u128)r;
        h += (u128)__builtin_mul_overflow((i128)a, (i64)b, &r);
        h ^= (u128)r;
    }
    STORE(out, h);
    return (u64)(h >> 64) ^ (u64)h;
}

KERNEL k_curve_field(PARAMS) {
    UNUSED;
    // multiplication modulo 2^255 - 19 on five limbs of 51 bits
    const u64 mask = (1ull << 51) - 1;
    u64 f[5], g[5];
    for (u32 i = 0; i < 5; i++) f[i] = load64(in + 8 * i + n % 8) & mask, g[i] = load64(in + 8 * i + 64) & mask;
    for (u32 round = 0; round < 6; round++) {
        u128 r[5];
        for (u32 i = 0; i < 5; i++) {
            r[i] = 0;
            for (u32 j = 0; j < 5; j++) r[i] += (u128)f[j] * (j <= i ? g[i - j] : g[5 + i - j] * 19);
        }
        u64 carry = 0;
        for (u32 i = 0; i < 5; i++) {
            r[i] += carry;
            f[i] = (u64)r[i] & mask;
            carry = (u64)(r[i] >> 51);
        }
        f[0] += carry * 19;
        f[1] += f[0] >> 51;
        f[0] &= mask;
    }
    memcpy(out, f, sizeof f);
    return f[0] + f[4] + arg;
}
#endif

KERNEL k_poly_authenticator(PARAMS) {
    UNUSED;
    // Poly1305's shape: 26-bit limbs, products of 64 bits
    u32 r[5], h[5] = {0};
    for (u32 i = 0; i < 5; i++) r[i] = load32(in + 3 * i) >> i & (i ? 0x3ffc0ff : 0x3ffffff);
    for (u32 at = 0; at + 16 <= MIN(n, 160); at += 16) {
        const u8 *m = in + 64 + at;
        h[0] += load32(m) & 0x3ffffff;
        h[1] += load32(m + 3) >> 2 & 0x3ffffff;
        h[2] += load32(m + 6) >> 4 & 0x3ffffff;
        h[3] += load32(m + 9) >> 6;
        h[4] += load32(m + 12) >> 8 | 1 << 24;
        u64 d[5], c = 0;
        for (u32 i = 0; i < 5; i++) {
            d[i] = 0;
            for (u32 j = 0; j < 5; j++) d[i] += (u64)h[j] * (j <= i ? r[i - j] : r[5 + i - j] * 5);
        }
        for (u32 i = 0; i < 5; i++) d[i] += c, h[i] = (u32)d[i] & 0x3ffffff, c = d[i] >> 26;
        h[0] += (u32)c * 5;
        h[1] += h[0] >> 26;
        h[0] &= 0x3ffffff;
    }
    memcpy(out, h, sizeof h);
    return h[0] + ((u64)h[1] << 26) + arg;
}

// IEEE single precision in integers, to nearest, without NaN payloads: add and multiply.
static u32 soft_pack(u32 sign, int exponent, u64 fraction) {
    // fraction has its leading one at bit 40 or is zero; the result has it at bit 23
    if (!fraction) return sign;
    u32 lz = (u32)__builtin_clzll(fraction);
    fraction <<= lz, exponent += 23 - (int)lz;  // leading one at bit 63
    int shift = 40;
    if (exponent <= 0) shift += 1 - exponent, exponent = 0;
    if (shift > 63) return sign;
    u64 kept = fraction >> shift, rest = fraction << (64 - shift);
    kept += rest > 1ull << 63 || (rest == 1ull << 63 && (kept & 1));
    u64 bits = exponent ? ((u64)(exponent - 1) << 23) + kept : kept;
    return bits >= 0x7f800000 ? sign | 0x7f800000 : sign | (u32)bits;
}
static u32 soft_multiply(u32 a, u32 b) {
    u32 sign = (a ^ b) & 0x80000000u;
    int ea = a >> 23 & 255, eb = b >> 23 & 255;
    u32 fa = a & 0x7fffff, fb = b & 0x7fffff;
    if (ea == 255 || eb == 255) {
        if ((ea == 255 && fa) || (eb == 255 && fb) || !(ea | fa) || !(eb | fb)) return 0x7fc00000;
        return sign | 0x7f800000;
    }
    if (ea) fa |= 0x800000; else ea = 1;
    if (eb) fb |= 0x800000; else eb = 1;
    return soft_pack(sign, ea + eb - 127 - 23 + 17, (u64)fa * fb);
}
static u32 soft_add(u32 a, u32 b) {
    if ((a & 0x7fffffff) < (b & 0x7fffffff)) {
        u32 t = a;
        a = b, b = t;
    }
    int ea = a >> 23 & 255, eb = b >> 23 & 255;
    u64 fa = a & 0x7fffff, fb = b & 0x7fffff;
    if (ea == 255) {
        if (fa || (eb == 255 && (fb || (a ^ b) >> 31))) return 0x7fc00000;
        return a;
    }
    if (ea) fa |= 0x800000; else ea = 1;
    if (eb) fb |= 0x800000; else eb = 1;
    fa <<= 32, fb <<= 32;
    int d = ea - eb;
    fb = d > 60 ? fb != 0 : fb >> d | ((fb & ((1ull << d) - 1)) != 0);
    u64 sum = (a ^ b) >> 31 ? fa - fb : fa + fb;
    if (!sum) return a & b & 0x80000000u;
    return soft_pack(a & 0x80000000u, ea - 15, sum);
}

KERNEL k_soft_float(PARAMS) {
    UNUSED;
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 24); i++) {
        u32 a = load32(in + 4 * i), b = load32(in + 4 * i + 400);
        h = mix(h, (u64)soft_multiply(a, b) << 32 | soft_add(a, b));
        STORE(out + 4 * i, soft_add(a, a ^ 0x80000001u));
    }
    return h;
}

KERNEL k_galois(PARAMS) {
    UNUSED;
    u8 logs[256], powers[256];
    u32 x = 1;
    memset(logs, 0, sizeof logs);
    for (u32 i = 0; i < 255; i++) {
        powers[i] = (u8)x;
        logs[x] = (u8)i;
        x = x << 1 ^ (x & 0x80 ? 0x11d : 0);
    }
    powers[255] = powers[0];
    // Reed-Solomon parity of a short message
    u8 parity[8] = {0};
    for (u32 i = 0; i < MIN(n, 32); i++) {
        u8 feedback = in[i] ^ parity[0];
        for (u32 j = 0; j < 7; j++)
            parity[j] = (u8)(parity[j + 1] ^ (feedback ? powers[(logs[feedback] + j * 5 + 3) % 255] : 0));
        parity[7] = feedback ? powers[(logs[feedback] + 40) % 255] : 0;
    }
    memcpy(out, parity, 8);
    return load64(parity) + arg;
}

KERNEL k_carryless(PARAMS) {
    UNUSED;
    // GHASH's field, a bit at a time
    u64 zh = 0, zl = 0, hh = load64(in + 8), hl = load64(in);
    for (u32 block = 0; block < 1 + n % 3; block++) {
        u64 xh = zh ^ load64(in + 16 * block + 24), xl = zl ^ load64(in + 16 * block + 16);
        u64 vh = hh, vl = hl;
        zh = zl = 0;
        for (u32 i = 0; i < 128; i++) {
            if ((i < 64 ? xh << i : xl << (i - 64)) >> 63) zh ^= vh, zl ^= vl;
            u64 low = vl & 1;
            vl = vl >> 1 | vh << 63;
            vh = vh >> 1 ^ (low ? 0xe100000000000000ull : 0);
        }
    }
    return zh ^ rotl64(zl, 17) ^ arg;
}
