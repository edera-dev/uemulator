// Integer arithmetic of every width: number theory, bit manipulation, fixed point, generators.
#include "compiled.h"

KERNEL k_gcd(PARAMS) {
    UNUSED;
    u64 h = arg;
    n = MIN(n, 24);
    for (u32 i = 0; i < n; i++) {
        u64 a = load64(in + 8 * i) | 1, b = load32(in + 4 * i) | 1ull;
        u32 x = (u32)(a >> 32) | 1, y = (u32)b;
        while (b) {
            u64 t = a % b;
            a = b;
            b = t;
        }
        // Stein's
        while (x != y) {
            if (x > y) x -= y, x >>= __builtin_ctz(x);
            else y -= x, y >>= __builtin_ctz(y);
        }
        h = mix(h, a ^ (u64)x << 32);
    }
    return h;
}

static u64 multiply_modulo(u64 a, u64 b, u64 m) {
#ifdef __SIZEOF_INT128__
    return (u64)((u128)a * b % m);
#else
    u64 r = 0;
    for (a %= m; b; b >>= 1) {
        if (b & 1) r = r >= m - a ? r - (m - a) : r + a;
        a = a >= m - a ? a - (m - a) : a + a;
    }
    return r;
#endif
}

KERNEL k_miller_rabin(PARAMS) {
    UNUSED;
    static const u8 WITNESSES[] = {2, 3, 5, 7};
    u64 candidate = (load64(in) >> (n % 40)) | 1, found = 0;
    for (u32 tried = 0; tried < 3; tried++, candidate += 2) {
        u64 d = candidate - 1;
        if (candidate < 9) continue;
        u32 r = (u32)__builtin_ctzll(d);
        d >>= r;
        int prime = 1;
        for (u32 w = 0; w < COUNT(WITNESSES) && prime; w++) {
            u64 x = 1, base = WITNESSES[w];
            for (u64 e = d; e; e >>= 1) {
                if (e & 1) x = multiply_modulo(x, base, candidate);
                base = multiply_modulo(base, base, candidate);
            }
            if (x == 1 || x == candidate - 1) continue;
            prime = 0;
            for (u32 i = 1; i < r && !prime; i++) {
                x = multiply_modulo(x, x, candidate);
                prime = x == candidate - 1;
            }
        }
        found = mix(found, candidate * 2 + (u64)prime);
    }
    return found ^ arg;
}

KERNEL k_roots(PARAMS) {
    UNUSED;
    u64 h = 0;
    for (u32 i = 0; i < MIN(n, 12); i++) {
        u64 x = load64(in + 8 * i) >> (i * 5), root = 0;
        for (u64 bit = 1ull << 62; bit; bit >>= 2) {
            if (x >= root + bit) x -= root + bit, root = (root >> 1) + bit;
            else root >>= 1;
        }
        u32 v = load32(in + 4 * i), cube = 0;
        for (int s = 30; s >= 0; s -= 3) {
            cube += cube;
            u32 b = 3 * cube * (cube + 1) + 1;
            if (v >> s >= b) v -= b << s, cube++;
        }
        h = mix(h, root + ((u64)cube << 32) + x);
    }
    return h + arg;
}

KERNEL k_collatz(PARAMS) {
    UNUSED;
    u64 total = 0;
    for (u32 i = 0; i < MIN(n, 6); i++) {
        u64 x = in[i] + 1u;
        u32 steps = 0;
        while (x != 1) {
            x = x & 1 ? x * 3 + 1 : x / 2;
            steps++;
        }
        total = total * 31 + steps;
    }
    return total ^ arg;
}

KERNEL k_bit_counts(PARAMS) {
    UNUSED;
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 60); i++) {
        u64 q = load64(in + 8 * i);
        u32 d = load32(in + 4 * i + 1);
        u16 w = load16(in + 2 * i);
        u32 r = (u32)__builtin_popcountll(q) + (u32)__builtin_popcount(d) * 65u;
        r += (u32)(q ? __builtin_clzll(q) : 64) << 3;
        r += (u32)(q ? __builtin_ctzll(q) : 64) << 5;
        r += (u32)(d ? __builtin_clz(d) : 32) << 7;
        r += (u32)(d ? __builtin_ctz(d) : 32) << 9;
        r += (u32)__builtin_ffs((i32)d) << 11;
        r += (u32)__builtin_ffsll((i64)q) << 13;
        r += (u32)__builtin_parity(d) << 15 | (u32)__builtin_parityll(q) << 16;
        r += w ? (u32)(15 - (__builtin_clz(w) ^ 31)) << 17 : 0;
        r += (u32)__builtin_clrsb((i32)d) << 21;
        r ^= (u32)__builtin_clrsbll((i64)q) << 25;
        h = mix(h, r);
    }
    return h;
}

KERNEL k_bit_tricks(PARAMS) {
    UNUSED;
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 40); i++) {
        u64 x = load64(in + 8 * i), y = load64(in + 8 * i + 3);
        u32 a = (u32)x, b = (u32)y;
        h = mix(h, (x & (x - 1)) + (x & -x) + (x ^ (x - 1)) + (~x & (x + 1)));  // blsr blsi blsmsk
        h = mix(h, (a & (a - 1)) + (a & -a) + (a ^ (a - 1)) + (a | (a - 1)));
        h = mix(h, (~x & y) + (x | ~y) + ~(x ^ y));
        h = mix(h, (~a & b) + (x >> (b & 63)) + (y << (a & 63)) + (u64)((i64)x >> (b & 63)));
        h = mix(h, (a >> (b & 31)) + (b << (a & 31)) + (u32)((i32)a >> (b & 31)));
        h = mix(h, (x & ((1ull << (b & 63)) - 1)) + (a & ((1u << (b & 31)) - 1)));  // bzhi
        h = mix(h, (x >> (b & 31) & 0xfff) + (x >> 13 & 0x3ff) + (a >> 5 & 0x7f));  // bextr
        h = mix(h, (x | 1ull << (b & 63)) ^ (y & ~(1ull << (a & 63))));                // bts btr
        h = mix(h, (a ^ 1u << (b & 31)) + (x >> (a & 63) & 1) + ((b >> (a & 31) & 1) ? 77 : 5));
    }
    return h;
}

KERNEL k_bit_permutations(PARAMS) {
    UNUSED;
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 24); i++) {
        u64 x = load64(in + 8 * i);
        u64 r = x;
        r = (r >> 1 & 0x5555555555555555ull) | (r & 0x5555555555555555ull) << 1;
        r = (r >> 2 & 0x3333333333333333ull) | (r & 0x3333333333333333ull) << 2;
        r = (r >> 4 & 0x0f0f0f0f0f0f0f0full) | (r & 0x0f0f0f0f0f0f0f0full) << 4;
        r = __builtin_bswap64(r);
        u64 m = (u32)x;  // Morton order, and back
        m = (m | m << 16) & 0x0000ffff0000ffffull;
        m = (m | m << 8) & 0x00ff00ff00ff00ffull;
        m = (m | m << 4) & 0x0f0f0f0f0f0f0f0full;
        m = (m | m << 2) & 0x3333333333333333ull;
        m = (m | m << 1) & 0x5555555555555555ull;
        u64 g = x ^ x >> 1;  // Gray code, and back
        for (u32 s = 32; s; s >>= 1) g ^= g >> s;
        u64 t = x;  // transpose of an 8 by 8 bit matrix
        u64 swap = (t ^ t >> 7) & 0x00aa00aa00aa00aaull;
        t ^= swap ^ swap << 7;
        swap = (t ^ t >> 14) & 0x0000cccc0000ccccull;
        t ^= swap ^ swap << 14;
        swap = (t ^ t >> 28) & 0x00000000f0f0f0f0ull;
        t ^= swap ^ swap << 28;
        u32 v = (u32)x | 1, low = v & -v, ripple = v + low;  // the next number with as many bits
        u32 next = ripple ? (((ripple ^ v) >> 2) / low) | ripple : 0;
        h = mix(h, r) + mix(h, m) + (g == x) + next;
        h = mix(h, t);
        h = mix(h, ((u64)__builtin_bswap32((u32)x) << 16) + __builtin_bswap16((u16)x));
    }
    return h;
}

#define ROTATIONS(name, T, bits)                                                                   \
    KERNEL name(PARAMS) {                                                                          \
        UNUSED;                                                                                    \
        T a = (T)arg, b = (T)(arg >> 7);                                                           \
        for (u32 i = 0; i < MIN(n, 50); i++) {                                                     \
            T x = (T)load64(in + 3 * i);                                                           \
            u32 c = in[i] % bits;                                                                  \
            a = (T)(a + x);                                                                        \
            a = (T)(a << c | a >> ((bits - c) % bits));                                            \
            b = (T)(b ^ x);                                                                        \
            b = (T)(b >> c | b << ((bits - c) % bits));                                            \
            a = (T)(a << 3 | a >> (bits - 3)), b = (T)(b << (bits - 1) | b >> 1);                  \
            out[i] = (u8)(a ^ b);                                                                  \
        }                                                                                          \
        return (u64)a << 1 ^ b;                                                                    \
    }
ROTATIONS(k_rotate8, u8, 8)
ROTATIONS(k_rotate16, u16, 16)
ROTATIONS(k_rotate32, u32, 32)
ROTATIONS(k_rotate64, u64, 64)

KERNEL k_funnel(PARAMS) {
    UNUSED;
    // shifts across two words, constant and variable: shld, shrd
    u64 high = arg, low = ~arg;
    for (u32 i = 0; i < MIN(n, 40); i++) {
        u32 c = in[i] & 63;
        u64 x = load64(in + 8 * i);
        if (c) high = high << c | low >> (64 - c), low = low << c | x >> (64 - c);
        high ^= high << 13 | low >> 51;
        low += low >> 9 | high << 55;
        u32 a = (u32)high, b = (u32)low, s = in[i + 1] & 31;
        if (s) a = a << s | b >> (32 - s), b = b >> s | a << (32 - s);
        high += a >> 5 | b << 27;
        low ^= (u64)a << 32 | b;
    }
    return mix(high, low);
}

#define DIVISIONS(name, T, W)                                                                      \
    KERNEL name(PARAMS) {                                                                          \
        UNUSED;                                                                                    \
        u64 h = arg;                                                                               \
        for (u32 i = 0; i < MIN(n, 20); i++) {                                                     \
            T x = (T)load64(in + 8 * i);                                                           \
            u64 q = 0;                                                                             \
            q += (u64)(W)(x / (T)3) + (u64)(W)(x % (T)5) * 3 + (u64)(W)(x / (T)7) * 5;             \
            q += (u64)(W)(x / (T)10) * 7 + (u64)(W)(x % (T)10) * 11 + (u64)(W)(x / (T)16) * 13;    \
            q += (u64)(W)(x % (T)32) * 17 + (u64)(W)(x / (T)25) * 19 + (u64)(W)(x / (T)100) * 23;  \
            q += (u64)(W)(x % (T)127) * 29 + (u64)(W)(x / (T)-3) * 31 + (u64)(W)(x / (T)11) * 37;  \
            q += (u64)(x % (T)12 == 0) + (u64)(x % (T)9 == 4) * 2 + (u64)(x % (T)8 == 1) * 4;      \
            T d = (T)(load64(in + 5 * i + 1) | 1);                                                 \
            if (d != (T)-1) q += (u64)(W)(x / d) * 41 + (u64)(W)(x % d) * 43;                      \
            h = mix(h, q);                                                                         \
        }                                                                                          \
        return h;                                                                                  \
    }
DIVISIONS(k_divide_i8, i8, i64)
DIVISIONS(k_divide_u8, u8, u64)
DIVISIONS(k_divide_i16, i16, i64)
DIVISIONS(k_divide_u16, u16, u64)
DIVISIONS(k_divide_i32, i32, i64)
DIVISIONS(k_divide_u32, u32, u64)
DIVISIONS(k_divide_i64, i64, i64)
DIVISIONS(k_divide_u64, u64, u64)

#define CHECKED(name, T, U)                                                                        \
    KERNEL name(PARAMS) {                                                                          \
        UNUSED;                                                                                    \
        const T top = (T)(U)((U)~(U)0 >> ((T)-1 < 0)), bottom = (T)(U)~(U)top;                     \
        u64 h = arg;                                                                               \
        u32 overflows = 0;                                                                         \
        T sum = 1;                                                                                 \
        for (u32 i = 0; i < MIN(n, 40); i++) {                                                     \
            T a = (T)load64(in + 8 * i), b = (T)load64(in + 5 * i), r;                             \
            if (__builtin_add_overflow(a, b, &r)) overflows++, r = (T)-1 < 0 && a < 0 ? bottom : top; \
            h = mix(h, (u64)r);                                                                    \
            if (__builtin_sub_overflow(a, b, &r)) overflows += 3, r = (T)-1 < 0 && a >= 0 ? top : bottom; \
            h = mix(h, (u64)r);                                                                    \
            if (__builtin_mul_overflow(a, b, &r)) overflows += 5;                                  \
            h = mix(h, (u64)r);                                                                    \
            if (__builtin_mul_overflow(sum, (T)3, &sum)) sum = 1;                                  \
            if (__builtin_add_overflow(sum, (T)1, &sum)) sum = 0;                                  \
            h += (u64)(a < b) + (u64)(a <= b) * 2 + (u64)(a == b) * 4 + (u64)(a > 0) * 8;          \
            T low = a < b ? a : b, high = a < b ? b : a;                                           \
            h = mix(h, (u64)(U)(high - (U)low) + (u64)(a < 0 ? (U)-(U)a : (U)a));                  \
        }                                                                                          \
        return h + overflows + (u64)sum;                                                           \
    }
CHECKED(k_checked_i8, i8, u8)
CHECKED(k_checked_u8, u8, u8)
CHECKED(k_checked_i16, i16, u16)
CHECKED(k_checked_u16, u16, u16)
CHECKED(k_checked_i32, i32, u32)
CHECKED(k_checked_u32, u32, u32)
CHECKED(k_checked_i64, i64, u64)
CHECKED(k_checked_u64, u64, u64)

KERNEL k_narrow(PARAMS) {
    UNUSED;
    // byte and word arithmetic in memory, in registers and across the two: partial registers
    u8 bytes[16];
    u16 words[16];
    memcpy(bytes, in, 16);
    memcpy(words, in + 16, 32);
    u8 a = (u8)arg;
    u16 b = (u16)(arg >> 8);
    for (u32 i = 0; i < MIN(n, 64); i++) {
        u32 at = i & 15;
        bytes[at] = (u8)(bytes[at] + a);
        words[at] = (u16)(words[at] - b);
        a = (u8)(a * 5 + bytes[(at + 3) & 15]);
        b = (u16)(b ^ words[(at + 7) & 15]);
        bytes[at ^ 1]++;
        words[at ^ 1]--;
        bytes[at] = (u8)-bytes[at];
        words[at] = (u16)~words[at];
        bytes[(at + 5) & 15] &= 0x7f;
        words[(at + 5) & 15] |= 0x101;
        bytes[(at + 6) & 15] <<= 1;
        words[(at + 6) & 15] >>= 3;
        a = (u8)(a + (b >> 8));
        b = (u16)(b << 8 | (u8)(b >> 8));
        if (bytes[at] > a) a ^= 0x55;
        if ((i16)words[at] < (i16)b) b = (u16)(b + 9);
        if ((i8)bytes[at] <= (i8)a) b--;
    }
    memcpy(out, bytes, 16);
    memcpy(out + 16, words, 32);
    return (u64)a << 16 | b;
}

struct packed {
    u32 a : 3, b : 11, c : 1;
    i32 d : 7, e : 10;
    u64 f : 37, g : 27;
    i64 h : 5, i : 49;
    u8 j : 4, k : 4;
};

KERNEL k_bit_fields(PARAMS) {
    UNUSED;
    struct packed p = {0};
    u64 h = 0;
    for (u32 i = 0; i < MIN(n, 40); i++) {
        u64 x = load64(in + 8 * i);
        p.a += (u32)x;
        p.b ^= (u32)(x >> 3);
        p.c = !p.c;
        p.d = (i32)(x >> 14 & 0x3f) - 32;
        p.e = (i32)(x >> 20 & 0x1ff) - p.d;
        p.f = p.f * 3 + (x >> 5);
        p.g -= (u32)x & 0xfff;
        p.h = (i64)(x >> 60) - 8;
        p.i = (i64)(x >> 16) - p.h;
        p.j++;
        p.k = (u8)(p.j ^ p.a);
        h = mix(h, p.a + p.b * 8ull + p.c + (u64)p.d + (u64)p.e + p.f + p.g + (u64)p.h + (u64)p.i + p.j * 16u + p.k);
    }
    return h ^ arg;
}

KERNEL k_fixed_point(PARAMS) {
    UNUSED;
    u64 h = arg;
    i32 *results = (i32 *)out;
    for (u32 i = 0; i < MIN(n, 24); i++) {
        i32 a = (i32)load32(in + 4 * i) >> 4, b = ((i32)load32(in + 4 * i + 64) >> 10) | 1;
        i32 product = (i32)(((i64)a * b + 0x8000) >> 16);
        i64 quotient = ((i64)a * 65536) / b;
        i32 clamped = quotient > 0x7fffffff ? 0x7fffffff : quotient < -0x7fffffff ? -0x7fffffff : (i32)quotient;
        // sine by a parabola, angle in 1/65536 turns
        i32 angle = (i32)(i16)a, folded = angle < 0 ? -angle : angle;
        i32 sine = (i32)(((i64)angle * (32768 - folded)) >> 12);
        i16 q15 = (i16)a, r15 = (i16)b;
        i32 rounded = ((i32)q15 * r15 + 0x4000) >> 15;
        if (rounded > 32767) rounded = 32767;
        results[i] = product ^ sine;
        h = mix(h, (u64)(i64)clamped + (u64)(i64)rounded);
    }
    return h;
}

KERNEL k_generators(PARAMS) {
    UNUSED;
    u32 lfsr = (u32)arg | 1, lcg = (u32)(arg >> 32), xorshift = lfsr * 7 + 1;
    u16 galois = (u16)(arg | 1);
    u64 weyl = arg, pcg = arg ^ 0x853c49e6748fea9bull, star = arg | 1, h = 0;
    u32 xo[4] = {1, load32(in), load32(in + 4), load32(in + 8)};
    for (u32 i = 0; i < MIN(n, 80); i++) {
        lfsr = lfsr >> 1 ^ (-(lfsr & 1) & 0xedb88320u);
        galois = (u16)(galois >> 1 ^ (-(galois & 1) & 0xb400));
        lcg = lcg * 1103515245u + 12345;
        xorshift ^= xorshift << 13, xorshift ^= xorshift >> 17, xorshift ^= xorshift << 5;
        weyl = (weyl ^ (weyl >> 31)) * 0xbf58476d1ce4e5b9ull + 0x9e3779b97f4a7c15ull;
        u64 old = pcg;
        pcg = old * 6364136223846793005ull + 1442695040888963407ull;
        u32 permuted = rotr32((u32)((old >> 18 ^ old) >> 27), (u32)(old >> 59));
        star ^= star >> 12, star ^= star << 25, star ^= star >> 27;
        u32 result = rotl32(xo[1] * 5, 7) * 9, t = xo[1] << 9;
        xo[2] ^= xo[0], xo[3] ^= xo[1], xo[1] ^= xo[2], xo[0] ^= xo[3], xo[2] ^= t;
        xo[3] = rotl32(xo[3], 11);
        h = mix(h, lfsr + galois + (u64)lcg * 2 + xorshift + weyl + permuted);
        h = mix(h, star * 2685821657736338717ull + result);
    }
    return h;
}

KERNEL k_twister(PARAMS) {
    UNUSED;
    enum { SIZE = 39, MIDDLE = 19 };
    u32 state[SIZE];
    state[0] = (u32)arg;
    for (u32 i = 1; i < SIZE; i++) state[i] = 1812433253u * (state[i - 1] ^ state[i - 1] >> 30) + i;
    for (u32 round = 0; round < 2; round++)
        for (u32 i = 0; i < SIZE; i++) {
            u32 y = (state[i] & 0x80000000u) | (state[(i + 1) % SIZE] & 0x7fffffffu);
            state[i] = state[(i + MIDDLE) % SIZE] ^ y >> 1 ^ (y & 1 ? 0x9908b0dfu : 0);
        }
    u64 h = 0;
    for (u32 i = 0; i < MIN(n, SIZE); i++) {
        u32 y = state[i];
        y ^= y >> 11, y ^= y << 7 & 0x9d2c5680u, y ^= y << 15 & 0xefc60000u, y ^= y >> 18;
        h = mix(h, y);
        STORE(out + 4 * i, y);
    }
    return h;
}

KERNEL k_calendar(PARAMS) {
    UNUSED;
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 12); i++) {
        i64 seconds = (i64)load64(in + 8 * i) >> 22;
        i64 days = seconds / 86400;
        i32 left = (i32)(seconds % 86400);
        if (left < 0) left += 86400, days--;
        i32 z = (i32)(days % 146097);
        if (z < 0) z += 146097;
        z += 60 - 60 % 7;
        i32 of_era = z % 146097;
        i32 year = (of_era - of_era / 1460 + of_era / 36524 - of_era / 146096) / 365;
        i32 day = of_era - (365 * year + year / 4 - year / 100);
        i32 month = (5 * day + 2) / 153;
        day -= (153 * month + 2) / 5 - 1;
        month += month < 10 ? 3 : -9;
        u8 stamp[8] = {(u8)(year % 100), (u8)month, (u8)day, (u8)(left / 3600), (u8)(left / 60 % 60),
                       (u8)(left % 60), (u8)((days % 7 + 11) % 7), (u8)((year % 4 == 0 && year % 100) || year % 400 == 0)};
        memcpy(out + 8 * i, stamp, 8);
        h = mix(h, load64(stamp));
    }
    return h;
}

KERNEL k_hilbert(PARAMS) {
    UNUSED;
    u64 h = 0;
    for (u32 i = 0; i < MIN(n, 20); i++) {
        u32 x = in[i], y = in[i + 100], d = 0;
        for (u32 s = 128; s; s /= 2) {
            u32 rx = (x & s) > 0, ry = (y & s) > 0;
            d += s * s * ((3 * rx) ^ ry);
            if (!ry) {
                if (rx) x = 255 - x, y = 255 - y;
                u32 t = x;
                x = y, y = t;
            }
        }
        h = mix(h, d);
    }
    return h ^ arg;
}

// Every comparison of two values as a value, as a branch and as a choice between two.
#define COMPARISONS(name, T)                                                                       \
    KERNEL name(PARAMS) {                                                                          \
        UNUSED;                                                                                    \
        u64 h = arg;                                                                               \
        T best = (T)load64(in);                                                                    \
        u32 at = 0, runs = 0;                                                                      \
        for (u32 i = 0; i < MIN(n, 40); i++) {                                                     \
            T a = (T)load64(in + 8 * i), b = (T)load64(in + 8 * i + 8);                            \
            u32 bits = (u32)(a < b) | (u32)(a > b) << 1 | (u32)(a <= b) << 2 | (u32)(a >= b) << 3 | \
                       (u32)(a == b) << 4 | (u32)(a != b) << 5 | (u32)((a & b) == 0) << 6 |        \
                       (u32)(a + 0 == 0) << 7 | (u32)((T)(a & 4) != 0) << 8;                       \
            if (a > best) best = a, at = i;                                                        \
            if (a < b) runs++;                                                                     \
            else if (a == b) runs += 100;                                                          \
            else runs ^= 0x55;                                                                     \
            if ((T)(a ^ b) >= 0) runs += 7;                                                        \
            h = mix(h, bits + (u64)(a >= b ? a : b) + (u64)(a < (T)100 ? runs : at));              \
        }                                                                                          \
        return h + (u64)best + at + runs;                                                          \
    }
COMPARISONS(k_compare_i8, i8)
COMPARISONS(k_compare_u8, u8)
COMPARISONS(k_compare_i16, i16)
COMPARISONS(k_compare_u16, u16)
COMPARISONS(k_compare_i32, i32)
COMPARISONS(k_compare_u32, u32)
COMPARISONS(k_compare_i64, i64)
COMPARISONS(k_compare_u64, u64)

KERNEL k_multiplies(PARAMS) {
    UNUSED;
    // constants a compiler turns into lea, shifts and adds, and the ones it does not
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 24); i++) {
        u32 a = load32(in + 4 * i);
        u64 b = load64(in + 8 * i);
        i16 c = (i16)a;
        h = mix(h, a * 3 + a * 5 + a * 9 + (u64)(a * 10) + a * 11 + a * 12 + a * 25 + a * 27 + (u64)(a * 37));
        h = mix(h, b * 3 + b * 7 + b * 15 + b * 17 + b * 41 + b * 73 + b * 81 + b * 100 + b * 1000 + b * 0x10001);
        h = mix(h, (u64)(u32)(c * 77) + (u64)((i64)c * c) + b * 0x123456789abcdefull + (u64)a * (u32)(b >> 32));
        h = mix(h, (u64)((i64)(i32)a * (i32)(b >> 32)) + a * -5u + (a << 4) + a + (b << 5) - b);
        u32 at = (a & 7) + (u32)(b & 3) * 8;
        h += in[at * 4 + 5] + in[at + 9] + load16(in + at * 2 + 1) + load64(in + at * 8 + 3);
    }
    return h;
}
