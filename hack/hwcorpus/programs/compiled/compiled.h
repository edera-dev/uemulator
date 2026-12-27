// What every file of compiled kernels shares. No system header: the same source builds hosted (so
// that memcpy, strlen and sqrt are builtins the compiler knows) for x86-64, x32 and i386 without a
// libc for any of them. runtime.c has the functions the compilers call.
//
// A kernel is a function of `in` (64 KiB of seeded bytes), `n` (small), and `arg`; it may write
// `out` (64 KiB, zero at first), and what it leaves there and returns must not depend on the
// compiler, the options or the word size: compiled.py compares the builds with each other on the
// host, so undefined behaviour or an uninitialised byte shows before the emulator is asked.
#pragma once

typedef __INT8_TYPE__ i8;
typedef __UINT8_TYPE__ u8;
typedef __INT16_TYPE__ i16;
typedef __UINT16_TYPE__ u16;
typedef __INT32_TYPE__ i32;
typedef __UINT32_TYPE__ u32;
typedef __INT64_TYPE__ i64;
typedef __UINT64_TYPE__ u64;
typedef __SIZE_TYPE__ usize;
typedef __UINTPTR_TYPE__ uptr;
typedef float f32;
typedef double f64;
#ifdef __SIZEOF_INT128__
typedef __int128 i128;
typedef unsigned __int128 u128;
#endif

// The entry stubs call by the plain convention, whatever -mabi, -mrtd or -mregparm says.
#ifdef __x86_64__
#define PLAIN_CALL __attribute__((sysv_abi))
#else
#define PLAIN_CALL __attribute__((cdecl, regparm(0)))
#endif
#define KERNEL __attribute__((noinline, used)) PLAIN_CALL u64
#define PARAMS const u8 *in, u32 n, u8 *out, u64 arg
#define UNUSED (void)in, (void)n, (void)out, (void)arg
#define NOINLINE __attribute__((noinline))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define COUNT(array) (sizeof(array) / sizeof *(array))

#define memcpy __builtin_memcpy
#define memmove __builtin_memmove
#define memset __builtin_memset
#define memcmp __builtin_memcmp

#define LOADER(name, type)                                                                         \
    static inline type name(const void *p) {                                                       \
        type v;                                                                                    \
        memcpy(&v, p, sizeof v);                                                                   \
        return v;                                                                                  \
    }
LOADER(load16, u16)
LOADER(load32, u32)
LOADER(load64, u64)
#define STORE(p, value)                                                                            \
    do {                                                                                           \
        __typeof__(value) stored = (value);                                                        \
        memcpy((p), &stored, sizeof stored);                                                       \
    } while (0)

static inline u64 mix(u64 h, u64 v) {
    h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
    return h;
}
static inline u32 rotl32(u32 x, u32 r) { return x << (r & 31) | x >> (-r & 31); }
static inline u32 rotr32(u32 x, u32 r) { return x >> (r & 31) | x << (-r & 31); }
static inline u64 rotl64(u64 x, u32 r) { return x << (r & 63) | x >> (-r & 63); }
static inline u64 rotr64(u64 x, u32 r) { return x >> (r & 63) | x << (-r & 63); }

// Which operand's NaN an operation returns depends on the order the compiler chose.
#define CANONICAL_NAN 0x7ff8000000000000ull
static inline u64 mix_f64(u64 h, f64 v) { return mix(h, v != v ? CANONICAL_NAN : load64(&v)); }
static inline u64 mix_f32(u64 h, f32 v) { return mix(h, v != v ? CANONICAL_NAN : load32(&v)); }
// Finite operands of moderate size from any bytes.
static inline f64 small_f64(const u8 *p) { return (f64)(i32)load32(p) * (1.0 / 65536.0); }
static inline f32 small_f32(const u8 *p) { return (f32)(i16)load16(p) * (1.0f / 256.0f); }
