// The support functions gcc and clang call: string functions, 64-bit and 128-bit division, bit
// counts, overflow checks, conversions and the small libm. Written here because there is no 32-bit
// or x32 libgcc on the recording host, and so that the corpus holds no code from elsewhere.
// Built with -ffreestanding -fno-builtin so that no function becomes a call to itself.
#include "compiled.h"
#undef memcpy
#undef memmove
#undef memset
#undef memcmp
#define RUNTIME __attribute__((used, noinline))

RUNTIME void *memcpy(void *restrict d, const void *restrict s, usize n) {
    u8 *dp = d;
    const u8 *sp = s;
    while (n--) *dp++ = *sp++;
    return d;
}
RUNTIME void *memmove(void *d, const void *s, usize n) {
    u8 *dp = d;
    const u8 *sp = s;
    if ((uptr)dp < (uptr)sp)
        while (n--) *dp++ = *sp++;
    else
        while (n--) dp[n] = sp[n];
    return d;
}
RUNTIME void *memset(void *d, int c, usize n) {
    u8 *dp = d;
    while (n--) *dp++ = (u8)c;
    return d;
}
RUNTIME int memcmp(const void *a, const void *b, usize n) {
    const u8 *x = a, *y = b;
    for (; n; n--, x++, y++)
        if (*x != *y) return *x - *y;
    return 0;
}
RUNTIME int bcmp(const void *a, const void *b, usize n) { return memcmp(a, b, n); }
RUNTIME usize strlen(const char *s) {
    usize n = 0;
    while (s[n]) n++;
    return n;
}
RUNTIME __attribute__((noreturn)) void abort(void) { __builtin_trap(); }

typedef unsigned int word;
// clang -Oz calls these. In halves, for a double-word shift would be a call to the function itself.
#define SHIFTS(LEFT, RIGHT, ARITHMETIC, D, W, SW, BITS)                                              \
    typedef union { D whole; struct { W low, high; }; } halves_##BITS;                               \
    RUNTIME D LEFT(D value, int count) {                                                             \
        halves_##BITS v = {value};                                                                   \
        if (count & BITS) v.high = v.low << (count & (BITS - 1)), v.low = 0;                         \
        else if (count) v.high = v.high << count | v.low >> (BITS - count), v.low <<= count;         \
        return v.whole;                                                                              \
    }                                                                                                \
    RUNTIME D RIGHT(D value, int count) {                                                            \
        halves_##BITS v = {value};                                                                   \
        if (count & BITS) v.low = v.high >> (count & (BITS - 1)), v.high = 0;                        \
        else if (count) v.low = v.low >> count | v.high << (BITS - count), v.high >>= count;         \
        return v.whole;                                                                              \
    }                                                                                                \
    RUNTIME D ARITHMETIC(D value, int count) {                                                       \
        halves_##BITS v = {value};                                                                   \
        W sign = (W)((SW)v.high >> (BITS - 1));                                                      \
        if (count & BITS) v.low = (W)((SW)v.high >> (count & (BITS - 1))), v.high = sign;            \
        else if (count) v.low = v.low >> count | v.high << (BITS - count), v.high = (W)((SW)v.high >> count); \
        return v.whole;                                                                              \
    }
#ifdef __SIZEOF_INT128__
SHIFTS(__ashlti3, __lshrti3, __ashrti3, u128, u64, i64, 64)
#else
SHIFTS(__ashldi3, __lshrdi3, __ashrdi3, u64, word, int, 32)
#endif
RUNTIME int __popcountsi2(word x) {
    x -= x >> 1 & 0x55555555;
    x = (x & 0x33333333) + (x >> 2 & 0x33333333);
    return (int)(((x + (x >> 4)) & 0x0f0f0f0f) * 0x01010101 >> 24);
}
RUNTIME int __popcountdi2(u64 x) { return __popcountsi2((word)x) + __popcountsi2((word)(x >> 32)); }
RUNTIME int __paritysi2(word x) {
    x ^= x >> 16;
    x ^= x >> 8;
    x ^= x >> 4;
    return 0x6996 >> (x & 15) & 1;
}
RUNTIME int __paritydi2(u64 x) { return __paritysi2((word)x ^ (word)(x >> 32)); }
RUNTIME int __clzsi2(word x) {
    int n = 0;
    while (!(x & 0x80000000u)) x <<= 1, n++;
    return n;
}
RUNTIME int __ctzsi2(word x) {
    int n = 0;
    while (!(x & 1)) x >>= 1, n++;
    return n;
}
RUNTIME int __clzdi2(u64 x) { return x >> 32 ? __clzsi2((word)(x >> 32)) : 32 + __clzsi2((word)x); }
RUNTIME int __ctzdi2(u64 x) { return (word)x ? __ctzsi2((word)x) : 32 + __ctzsi2((word)(x >> 32)); }
RUNTIME int __ffsdi2(u64 x) { return x ? __ctzdi2(x) + 1 : 0; }
RUNTIME int __ffssi2(word x) { return x ? __ctzsi2(x) + 1 : 0; }
RUNTIME int __clrsbsi2(int x) {
    word y = (word)(x < 0 ? ~x : x);
    return y ? __clzsi2(y) - 1 : 31;
}
RUNTIME int __clrsbdi2(i64 x) {
    u64 y = (u64)(x < 0 ? ~x : x);
    return y ? __clzdi2(y) - 1 : 63;
}
RUNTIME u64 __bswapdi2(u64 x) {
    u64 r = 0;
    for (int i = 0; i < 8; i++, x >>= 8) r = r << 8 | (x & 0xff);
    return r;
}
RUNTIME u32 __bswapsi2(u32 x) { return x >> 24 | (x >> 8 & 0xff00) | (x << 8 & 0xff0000) | x << 24; }

#define DIVISION(name, U, S, divmod, udiv, umod, sdiv, smod, sdivmod)                              \
    RUNTIME U divmod(U a, U b, U *rest) {                                                          \
        U q = 0, r = 0;                                                                            \
        if (b > a) {                                                                               \
            if (rest) *rest = a;                                                                   \
            return 0;                                                                              \
        }                                                                                          \
        for (int i = (int)sizeof(U) * 8 - 1; i >= 0; i--) {                                        \
            U top = r >> (sizeof(U) * 8 - 1);                                                      \
            r = r << 1 | (a >> i & 1);                                                             \
            if (top || r >= b) r -= b, q |= (U)1 << i;                                             \
        }                                                                                          \
        if (rest) *rest = r;                                                                       \
        return q;                                                                                  \
    }                                                                                              \
    RUNTIME U udiv(U a, U b) { return divmod(a, b, 0); }                                           \
    RUNTIME U umod(U a, U b) {                                                                     \
        U r;                                                                                       \
        divmod(a, b, &r);                                                                          \
        return r;                                                                                  \
    }                                                                                              \
    RUNTIME S sdiv(S a, S b) {                                                                     \
        U q = divmod(a < 0 ? -(U)a : (U)a, b < 0 ? -(U)b : (U)b, 0);                               \
        return (S)((a < 0) != (b < 0) ? -q : q);                                                   \
    }                                                                                              \
    RUNTIME S smod(S a, S b) {                                                                     \
        U r;                                                                                       \
        divmod(a < 0 ? -(U)a : (U)a, b < 0 ? -(U)b : (U)b, &r);                                    \
        return (S)(a < 0 ? -r : r);                                                                \
    }                                                                                              \
    RUNTIME S sdivmod(S a, S b, S *rest) {                                                         \
        S q = sdiv(a, b);                                                                          \
        *rest = (S)((U)a - (U)q * (U)b);                                                           \
        return q;                                                                                  \
    }
DIVISION(di, u64, i64, __udivmoddi4, __udivdi3, __umoddi3, __divdi3, __moddi3, __divmoddi4)
#ifdef __SIZEOF_INT128__
DIVISION(ti, u128, i128, __udivmodti4, __udivti3, __umodti3, __divti3, __modti3, __divmodti4)
#endif

#define OVERFLOW(U, S, multiply)                                                                   \
    RUNTIME S multiply(S a, S b, int *overflow) {                                                  \
        S r = (S)((U)a * (U)b);                                                                    \
        S least = (S)((U)1 << (sizeof(U) * 8 - 1));                                                \
        *overflow = a && ((a == -1 && b == least) || (a != -1 && r / a != b));                     \
        return r;                                                                                  \
    }
OVERFLOW(u64, i64, __mulodi4)
#ifdef __SIZEOF_INT128__
OVERFLOW(u128, i128, __muloti4)
#endif

// -ftrapv
#define TRAPPING(S, add, sub, mul, neg)                                                            \
    RUNTIME S add(S a, S b) {                                                                      \
        S r;                                                                                       \
        if (__builtin_add_overflow(a, b, &r)) abort();                                             \
        return r;                                                                                  \
    }                                                                                              \
    RUNTIME S sub(S a, S b) {                                                                      \
        S r;                                                                                       \
        if (__builtin_sub_overflow(a, b, &r)) abort();                                             \
        return r;                                                                                  \
    }                                                                                              \
    RUNTIME S mul(S a, S b) {                                                                      \
        S r;                                                                                       \
        if (__builtin_mul_overflow(a, b, &r)) abort();                                             \
        return r;                                                                                  \
    }                                                                                              \
    RUNTIME S neg(S a) {                                                                           \
        S r;                                                                                       \
        if (__builtin_sub_overflow((S)0, a, &r)) abort();                                          \
        return r;                                                                                  \
    }
TRAPPING(i32, __addvsi3, __subvsi3, __mulvsi3, __negvsi2)
TRAPPING(i64, __addvdi3, __subvdi3, __mulvdi3, __negvdi2)
RUNTIME i32 __absvsi2(i32 a) { return a < 0 ? __negvsi2(a) : a; }
RUNTIME i64 __absvdi2(i64 a) { return a < 0 ? __negvdi2(a) : a; }

#ifdef __SSE2__
RUNTIME f64 sqrt(f64 x) {
    __asm__("sqrtsd %1, %0" : "=x"(x) : "x"(x));
    return x;
}
RUNTIME f32 sqrtf(f32 x) {
    __asm__("sqrtss %1, %0" : "=x"(x) : "x"(x));
    return x;
}
#elif !defined NO_FLOAT
RUNTIME f64 sqrt(f64 x) { __asm__("fsqrt" : "+t"(x)); return x; }
RUNTIME f32 sqrtf(f32 x) { __asm__("fsqrt" : "+t"(x)); return x; }
#endif

#ifndef NO_FLOAT
RUNTIME long double sqrtl(long double x) { __asm__("fsqrt" : "+t"(x)); return x; }
// Rounding by the integer unit of the x87, in the mode of the control word given.
static long double rounded(long double x, u16 mode) {
    u16 old, control;
    __asm__ volatile("fnstcw %0" : "=m"(old));
    control = (u16)((old & ~0xc00) | mode);
    __asm__ volatile("fldcw %1\n frndint\n fldcw %2" : "+t"(x) : "m"(control), "m"(old));
    return x;
}
#define ROUNDING(name, mode)                                                                       \
    RUNTIME f64 name(f64 x) { return (f64)rounded(x, mode); }                                      \
    RUNTIME f32 name##f(f32 x) { return (f32)rounded(x, mode); }                                   \
    RUNTIME long double name##l(long double x) { return rounded(x, mode); }
ROUNDING(rint, 0)
ROUNDING(nearbyint, 0)
ROUNDING(roundeven, 0)
ROUNDING(floor, 0x400)
ROUNDING(ceil, 0x800)
ROUNDING(trunc, 0xc00)
#define EXTREMES(T, suffix)                                                                        \
    RUNTIME T fmin##suffix(T a, T b) { return a != a ? b : b != b ? a : a < b ? a : b; }           \
    RUNTIME T fmax##suffix(T a, T b) { return a != a ? b : b != b ? a : a > b ? a : b; }           \
    RUNTIME T fmod##suffix(T a, T b) {                                                             \
        long double x = a, y = b;                                                                  \
        __asm__("1: fprem\n fnstsw %%ax\n testb $4, %%ah\n jne 1b" : "+t"(x) : "u"(y) : "ax", "cc"); \
        return (T)x;                                                                               \
    }
EXTREMES(f32, f)
EXTREMES(f64, )
EXTREMES(long double, l)
#define TO_INTEGER(T, name)                                                                        \
    RUNTIME i64 name(T x) {                                                                        \
        i64 r;                                                                                     \
        long double v = x;                                                                         \
        __asm__("fistpll %0" : "=m"(r) : "t"(v) : "st");                                           \
        return r;                                                                                  \
    }
TO_INTEGER(f64, llrint)
TO_INTEGER(f32, llrintf)
RUNTIME long lrint(f64 x) { return (long)llrint(x); }
RUNTIME long lrintf(f32 x) { return (long)llrintf(x); }

// 64-bit integers and floating point without 64-bit registers
#define TWO63 9223372036854775808.0
#define UNSIGNED_CONVERSION(T, from, to)                                                           \
    RUNTIME T from(u64 x) { return (T)((long double)(u32)(x >> 32) * 4294967296.0L + (long double)(u32)x); } \
    RUNTIME u64 to(T x) {                                                                          \
        if (!(x >= 1)) return 0;                                                                   \
        if (x < (T)TWO63) return (u64)(i64)x;                                                      \
        return (u64)(i64)(x - (T)TWO63) ^ 1ull << 63;                                              \
    }
UNSIGNED_CONVERSION(f64, __floatundidf, __fixunsdfdi)
UNSIGNED_CONVERSION(f32, __floatundisf, __fixunssfdi)
UNSIGNED_CONVERSION(long double, __floatundixf, __fixunsxfdi)
#endif

#if defined __SSE2__ && !defined NO_FLOAT
// _Float16, where there is no F16C.
RUNTIME f32 __extendhfsf2(_Float16 half) {
    u32 h = load16(&half), sign = (h & 0x8000) << 16, exponent = h >> 10 & 31, fraction = h & 0x3ff, bits;
    if (exponent == 31) bits = 0x7f800000 | fraction << 13 | (fraction ? 0x400000 : 0);
    else if (exponent) bits = (exponent + 112) << 23 | fraction << 13;
    else if (!fraction) bits = 0;
    else {
        int shift = __clzsi2(fraction) - 21;
        bits = (u32)(113 - shift) << 23 | (fraction << shift & 0x3ff) << 13;
    }
    bits |= sign;
    f32 r;
    __builtin_memcpy(&r, &bits, 4);
    return r;
}
static _Float16 to_half(u64 fraction, int exponent, u32 sign, int special) {
    // `fraction` has the leading one at bit 62, the value is fraction * 2^(exponent - 62).
    u32 bits;
    if (special) bits = 0x7c00 | (fraction ? 0x200 | (u32)(fraction >> 52 & 0x3ff) : 0);
    else if (!fraction) bits = 0;
    else {
        int shift = 52, biased = exponent + 15;
        if (biased <= 0) shift += 1 - biased, biased = 0;
        if (shift > 63) bits = 0;
        else {
            u64 kept = fraction >> shift, rest = fraction << (64 - shift);
            kept += rest > 1ull << 63 || (rest == 1ull << 63 && (kept & 1));
            bits = biased ? (u32)(((u64)(biased - 1) << 10) + kept) : (u32)kept;
            if (bits > 0x7c00) bits = 0x7c00;
        }
    }
    u16 half = (u16)(bits | sign);
    _Float16 r;
    __builtin_memcpy(&r, &half, 2);
    return r;
}
RUNTIME _Float16 __truncdfhf2(f64 x) {
    u64 bits = load64(&x), fraction = bits & ((1ull << 52) - 1);
    int exponent = (int)(bits >> 52 & 2047);
    u32 sign = (u32)(bits >> 48 & 0x8000);
    if (exponent == 2047) return to_half(fraction << 10, 0, sign, 1);
    if (!exponent) return to_half(0, 0, sign, 0);
    return to_half((fraction | 1ull << 52) << 10, exponent - 1023, sign, 0);
}
RUNTIME _Float16 __truncsfhf2(f32 x) { return __truncdfhf2(x); }
RUNTIME f64 __extendhfdf2(_Float16 x) { return __extendhfsf2(x); }
#endif
#if defined __SSE2__ && !defined NO_FLOAT
RUNTIME int __eqhf2(_Float16 a, _Float16 b) { return !(__extendhfsf2(a) == __extendhfsf2(b)); }
RUNTIME int __nehf2(_Float16 a, _Float16 b) { return !(__extendhfsf2(a) == __extendhfsf2(b)); }
#endif
