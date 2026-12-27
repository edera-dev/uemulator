// What the compilers call for 64-bit arithmetic in 32-bit code. libgcc's own needs a multilib
// install, and which version that is would change the recorded programs.
typedef unsigned long long u64;
typedef long long s64;

static u64 divide(u64 a, u64 b, u64 *remainder) {
    u64 quotient = 0, rest = 0;
    for (int bit = 63; bit >= 0; bit--) {
        rest = rest << 1 | (a >> bit & 1);
        if (rest >= b) {
            rest -= b;
            quotient |= 1ull << bit;
        }
    }
    if (remainder) *remainder = rest;
    return quotient;
}

u64 __udivmoddi4(u64 a, u64 b, u64 *remainder) { return divide(a, b, remainder); }
u64 __udivdi3(u64 a, u64 b) { return divide(a, b, 0); }
u64 __umoddi3(u64 a, u64 b) {
    u64 remainder;
    divide(a, b, &remainder);
    return remainder;
}
s64 __divdi3(s64 a, s64 b) {
    u64 quotient = divide(a < 0 ? -(u64)a : (u64)a, b < 0 ? -(u64)b : (u64)b, 0);
    return (a < 0) != (b < 0) ? -quotient : quotient;
}
s64 __divmoddi4(s64 a, s64 b, s64 *remainder) {
    s64 quotient = __divdi3(a, b);
    *remainder = a - quotient * b;
    return quotient;
}
s64 __moddi3(s64 a, s64 b) { return a - __divdi3(a, b) * b; }
int __popcountdi2(u64 a) {
    int count = 0;
    for (; a; a &= a - 1) count++;
    return count;
}
int __popcountsi2(unsigned a) { return __popcountdi2(a); }
int __ctzdi2(u64 a) { return (unsigned)a ? __builtin_ctz(a) : 32 + __builtin_ctz(a >> 32); }
int __clzdi2(u64 a) { return a >> 32 ? __builtin_clz(a >> 32) : 32 + __builtin_clz(a); }
u64 __bswapdi2(u64 a) {
    return (u64)__builtin_bswap32(a) << 32 | __builtin_bswap32(a >> 32);
}
