// Instructions compilers emit only when asked by name, through intrinsics, each group present in
// the builds that enable it.
#include "compiled.h"
#undef memcpy
#undef memmove
#undef memset
#undef memcmp
#define _MM_MALLOC_H_INCLUDED
#define __MM_MALLOC_H
#include <immintrin.h>

#define LOAD(at) _mm_loadu_si128((const __m128i *)(in + (at)))
#define LOAD256(at) _mm256_loadu_si256((const __m256i *)(in + (at)))
#define LOAD512(at) _mm512_loadu_si512(in + (at))
#define SAVE(at, v) _mm_storeu_si128((__m128i *)(out + (at)), v)
#define SAVE256(at, v) _mm256_storeu_si256((__m256i *)(out + (at)), v)
#define SAVE512(at, v) _mm512_storeu_si512(out + (at), v)

#ifdef __MMX__
KERNEL k_mmx(PARAMS) {
    UNUSED;
    __m64 a, b, sum = _mm_setzero_si64();
    for (u32 i = 0; i < MIN(n, 20); i++) {
        __builtin_memcpy(&a, in + 8 * i, 8);
        __builtin_memcpy(&b, in + 8 * i + 80, 8);
        sum = _mm_add_pi16(sum, _mm_madd_pi16(a, b));
        sum = _mm_xor_si64(sum, _mm_unpacklo_pi8(a, b));
        sum = _mm_subs_pu8(sum, _mm_unpackhi_pi16(a, b));
        sum = _mm_adds_pi16(sum, _mm_packs_pi32(a, b));
        sum = _mm_or_si64(sum, _mm_and_si64(_mm_cmpgt_pi8(a, b), _mm_cmpeq_pi16(a, b)));
        sum = _mm_add_pi32(_mm_slli_pi16(sum, 3), _mm_srli_si64(sum, 5));
        sum = _mm_sub_pi8(sum, _mm_andnot_si64(a, _mm_srai_pi32(b, 7)));
        sum = _mm_add_pi8(sum, _mm_mulhi_pi16(a, _mm_packs_pu16(b, a)));
        sum = _mm_xor_si64(sum, _mm_mullo_pi16(sum, _mm_set1_pi16((i16)i)));
    }
    u64 r;
    __builtin_memcpy(&r, &sum, 8);
    _mm_empty();
    return r + arg;
}
#endif

#ifdef __SSE2__
KERNEL k_sse2(PARAMS) {
    UNUSED;
    __m128i sum = _mm_set1_epi32((i32)arg);
    __m128d d = _mm_set_pd(1.5, small_f64(in));
    __m128 f = _mm_set_ps(1, 2, small_f32(in), 4);
    u32 bits = 0;
    for (u32 i = 0; i < MIN(n, 12); i++) {
        __m128i a = LOAD(16 * i), b = LOAD(16 * i + 7);
        sum = _mm_add_epi64(sum, _mm_sad_epu8(a, b));
        sum = _mm_xor_si128(sum, _mm_mul_epu32(a, b));
        sum = _mm_adds_epu16(sum, _mm_avg_epu8(a, b));
        sum = _mm_sub_epi16(sum, _mm_max_epi16(a, _mm_min_epu8(a, b)));
        sum = _mm_add_epi8(sum, _mm_packus_epi16(a, b));
        sum = _mm_xor_si128(sum, _mm_shufflelo_epi16(_mm_slli_si128(a, 3), 0x1b));
        sum = _mm_xor_si128(sum, _mm_shufflehi_epi16(_mm_srli_si128(b, 5), 0x4e));
        sum = _mm_insert_epi16(sum, _mm_extract_epi16(a, 5), 2);
        bits = bits * 5 + (u32)_mm_movemask_epi8(_mm_cmplt_epi8(a, b)) + (u32)_mm_comieq_sd(d, d);
        d = _mm_add_sd(_mm_unpackhi_pd(d, _mm_cvtepi32_pd(a)), _mm_shuffle_pd(d, d, 1));
        d = _mm_mul_pd(d, _mm_set1_pd(1.0 / 1024));
        f = _mm_add_ps(_mm_movehl_ps(f, _mm_cvtepi32_ps(b)), _mm_shuffle_ps(f, f, 0x93));
        f = _mm_mul_ps(f, _mm_set1_ps(1.0f / 4096));
        bits += (u32)_mm_movemask_ps(f) + (u32)_mm_movemask_pd(d) * 16;
        sum = _mm_xor_si128(sum, _mm_cvtps_epi32(f));
        sum = _mm_xor_si128(sum, _mm_cvttpd_epi32(d));
        f = _mm_cvtsd_ss(f, d);
        d = _mm_cvtss_sd(d, f);
        _mm_stream_si128((__m128i *)out + i, sum);
        _mm_maskmoveu_si128(a, b, (char *)out + 256 + 16 * i);
        _mm_prefetch((const char *)in + i, _MM_HINT_T0);
    }
    _mm_sfence(), _mm_mfence(), _mm_lfence();
    _mm_clflush(out);
    u32 kept = _mm_getcsr();
    _mm_setcsr(kept | _MM_ROUND_UP);
    __asm__("" : "+x"(f)); // the compilers move arithmetic across the change of rounding
    f = _mm_div_ps(f, _mm_set1_ps(3));
    __asm__("" : "+x"(f));
    _mm_setcsr(kept);
    _mm_storeu_ps((f32 *)(out + 0x300), f);
    _mm_storeu_pd((f64 *)(out + 0x310), d);
    SAVE(0x320, sum);
    return bits;
}
#endif

#if defined __SSE4_2__
KERNEL k_sse4(PARAMS) {
    UNUSED;
    __m128i sum = _mm_set1_epi32((i32)arg);
    __m128 f = _mm_set_ps(1, 2, small_f32(in), 4);
    __m128d d = _mm_set_pd(1.5, small_f64(in));
    u32 crc = (u32)arg, bits = 0;
    for (u32 i = 0; i < MIN(n, 12); i++) {
        __m128i a = LOAD(16 * i), b = LOAD(16 * i + 9);
        sum = _mm_add_epi8(sum, _mm_shuffle_epi8(a, b));
        sum = _mm_xor_si128(sum, _mm_alignr_epi8(a, b, 7));
        sum = _mm_add_epi32(sum, _mm_maddubs_epi16(a, b));
        sum = _mm_xor_si128(sum, _mm_hadd_epi16(a, _mm_hsubs_epi16(a, b)));
        sum = _mm_sub_epi32(sum, _mm_sign_epi32(_mm_abs_epi8(a), b));
        sum = _mm_add_epi16(sum, _mm_mulhrs_epi16(a, b));
        sum = _mm_xor_si128(sum, _mm_blendv_epi8(a, b, sum));
        sum = _mm_add_epi64(sum, _mm_mul_epi32(a, b));
        sum = _mm_xor_si128(sum, _mm_mullo_epi32(a, _mm_cvtepi8_epi32(b)));
        sum = _mm_max_epu32(sum, _mm_cvtepu16_epi64(a));
        sum = _mm_xor_si128(sum, _mm_minpos_epu16(b));
        sum = _mm_add_epi8(sum, _mm_mpsadbw_epu8(a, b, 5));
        sum = _mm_xor_si128(sum, _mm_packus_epi32(a, b));
        sum = _mm_insert_epi32(sum, _mm_extract_epi8(a, 9), 3);
        sum = _mm_xor_si128(sum, _mm_cmpgt_epi64(a, b));
        sum = _mm_xor_si128(sum, _mm_blend_epi16(a, _mm_cmpistrm(a, b, 0x44), 0x5a));
        bits = bits * 7 + (u32)_mm_testz_si128(a, b) + (u32)_mm_testc_si128(a, sum) * 2;
        bits += (u32)_mm_cmpestri(a, (i32)i, b, 11, 0x0c) + (u32)_mm_cmpistri(a, b, 0x18) * 16;
        bits += (u32)_mm_cmpistrc(a, b, 0) + (u32)_mm_cmpestrz(a, 5, b, (i32)i, 2);
        crc = _mm_crc32_u8(crc, in[i]);
        crc = _mm_crc32_u16(crc, load16(in + i));
        crc = _mm_crc32_u32(crc, load32(in + i));
        f = _mm_insert_ps(_mm_hadd_ps(f, _mm_cvtepi32_ps(b)), f, 0x61);
        f = _mm_blend_ps(_mm_dp_ps(f, f, 0x73), _mm_moveldup_ps(f), 6);
        f = _mm_mul_ps(_mm_addsub_ps(f, _mm_movehdup_ps(f)), _mm_set1_ps(1.0f / 1048576));
        f = _mm_round_ps(f, _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC);
        d = _mm_round_sd(_mm_movedup_pd(d), _mm_hsub_pd(d, d), _MM_FROUND_TO_POS_INF);
        d = _mm_blendv_pd(d, _mm_dp_pd(d, d, 0x31), _mm_castsi128_pd(b));
        d = _mm_mul_pd(d, _mm_set1_pd(0.001));
        SAVE(16 * i, sum);
    }
    _mm_storeu_ps((f32 *)(out + 0x300), f);
    _mm_storeu_pd((f64 *)(out + 0x310), d);
    return (u64)crc << 32 | bits;
}
#endif

#ifdef __AES__
KERNEL k_aes_ni(PARAMS) {
    UNUSED;
    __m128i key = LOAD(0), state = LOAD(16 + n % 16), back;
    __m128i keys[4];
    for (u32 i = 0; i < 4; i++) {
        keys[i] = key;
        __m128i t = i & 1 ? _mm_aeskeygenassist_si128(key, 0x1b) : _mm_aeskeygenassist_si128(key, 1);
        key = _mm_xor_si128(key, _mm_slli_si128(key, 4));
        key = _mm_xor_si128(key, _mm_shuffle_epi32(t, 0xff));
    }
    for (u32 i = 0; i < 4; i++) state = _mm_aesenc_si128(state, keys[i]);
    back = state = _mm_aesenclast_si128(state, key);
    for (u32 i = 0; i < 4; i++) back = _mm_aesdec_si128(back, _mm_aesimc_si128(keys[i]));
    back = _mm_aesdeclast_si128(back, key);
    SAVE(0, state);
    SAVE(16, back);
    return arg;
}
#endif

#ifdef __PCLMUL__
KERNEL k_folding(PARAMS) {
    UNUSED;
    __m128i x = LOAD(0), k = _mm_set_epi64x(0x154442bd4, 0x1c6e41596);
    for (u32 i = 1; i < 2 + n % 8; i++) {
        __m128i low = _mm_clmulepi64_si128(x, k, 0x00), high = _mm_clmulepi64_si128(x, k, 0x11);
        x = _mm_xor_si128(_mm_xor_si128(low, high), LOAD(16 * i));
        x = _mm_xor_si128(x, _mm_clmulepi64_si128(x, k, 0x10));
        x = _mm_xor_si128(x, _mm_clmulepi64_si128(k, x, 0x01));
    }
    SAVE(0, x);
    return arg;
}
#endif

#ifdef __SHA__
KERNEL k_sha_ni(PARAMS) {
    UNUSED;
    __m128i a = LOAD(0), b = LOAD(16), m = LOAD(32 + n % 16), k = LOAD(64);
    for (u32 i = 0; i < 4; i++) {
        __m128i t = _mm_sha256msg2_epu32(_mm_add_epi32(_mm_sha256msg1_epu32(m, k), b), a);
        b = _mm_sha256rnds2_epu32(b, a, _mm_add_epi32(t, k));
        a = _mm_sha256rnds2_epu32(a, b, _mm_shuffle_epi32(t, 0x0e));
        m = _mm_sha1msg2_epu32(_mm_xor_si128(_mm_sha1msg1_epu32(m, a), k), b);
        k = _mm_sha1nexte_epu32(a, m);
        a = _mm_sha1rnds4_epu32(a, k, 0);
        a = _mm_sha1rnds4_epu32(a, m, 1);
        b = _mm_sha1rnds4_epu32(b, k, 2);
        b = _mm_sha1rnds4_epu32(b, m, 3);
    }
    SAVE(0, a), SAVE(16, b), SAVE(32, m), SAVE(48, k);
    return arg;
}
#endif

#if defined __BMI2__ && defined __BMI__ && defined __LZCNT__
KERNEL k_bmi(PARAMS) {
    UNUSED;
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 20); i++) {
        u32 a = load32(in + 4 * i), b = load32(in + 4 * i + 50);
        h = mix(h, _pdep_u32(a, b) + (u64)_pext_u32(a, b) + _bzhi_u32(a, b & 63) + _bextr_u32(a, b & 31, b >> 8 & 31));
        h = mix(h, _lzcnt_u32(a) + _tzcnt_u32(b) + _andn_u32(a, b) + (u64)_blsr_u32(a) + _blsi_u32(b) + _blsmsk_u32(a));
        h = mix(h, rotr32(a, 9) + (u64)__lzcnt16((u16)a) + (u64)__builtin_popcount(b));
        h = mix(h, (u64)a * b);
    }
    return h;
}
#ifdef __x86_64__
KERNEL k_bmi64(PARAMS) {
    UNUSED;
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 20); i++) {
        u64 x = load64(in + 8 * i), y = load64(in + 8 * i + 100);
        u32 a = (u32)h, b = a >> 7;
        h += _pdep_u64(x, y) ^ _pext_u64(x, y) ^ _bzhi_u64(x, a & 127) ^ _bextr_u64(x, b & 63, 20);
        h ^= _lzcnt_u64(x) + _tzcnt_u64(y) + _andn_u64(x, y) + _blsr_u64(x) + _blsi_u64(y) + _blsmsk_u64(x) + rotr64(x, 33);
    }
    return h;
}
#endif
#endif

KERNEL k_carry_intrinsics(PARAMS) {
    UNUSED;
    u32 a[8], b[8], c[8], d[8];
    __builtin_memcpy(a, in + n % 32, 32);
    __builtin_memcpy(b, in + 64, 32);
    u8 carry = (u8)(arg & 1), borrow = carry;
    for (u32 i = 0; i < 8; i++) carry = _addcarry_u32(carry, a[i], b[i], &c[i]);
    for (u32 i = 0; i < 8; i++) borrow = _subborrow_u32(borrow, a[i], b[i], &d[i]);
    __builtin_memcpy(out, c, 32);
    __builtin_memcpy(out + 32, d, 32);
#ifdef __ADX__
#define ADD_CARRY _addcarryx_u32
#else
#define ADD_CARRY _addcarry_u32
#endif
    u8 x = 0, y = 0;
    for (u32 i = 0; i < 8; i++) x = ADD_CARRY(x, a[i], d[i], &a[i]), y = ADD_CARRY(y, b[i], c[i], &b[i]);
    __builtin_memcpy(out + 64, a, 32);
    __builtin_memcpy(out + 96, b, 32);
    carry = (u8)(carry + x * 4 + y * 8);
    return carry + borrow * 2ull;
}

#ifdef __MOVBE__
KERNEL k_movbe(PARAMS) {
    UNUSED;
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 30); i++) {
        h = mix(h, (u64)__builtin_bswap16(load16(in + i)) + __builtin_bswap32(load32(in + 3 * i)) + __builtin_bswap64(load64(in + 5 * i)));
        u32 w = __builtin_bswap32((u32)h);
        u16 s = __builtin_bswap16((u16)(h >> 9));
        u64 q = __builtin_bswap64(h);
        __builtin_memcpy(out + 14 * i, &w, 4), __builtin_memcpy(out + 14 * i + 4, &s, 2), __builtin_memcpy(out + 14 * i + 6, &q, 8);
    }
    return h;
}
#endif

#if defined __AVX2__
KERNEL k_avx2(PARAMS) {
    UNUSED;
    __m256i sum = _mm256_set1_epi32((i32)arg);
    __m256d d = _mm256_set1_pd(small_f64(in));
    __m256 f = _mm256_set1_ps(small_f32(in));
    u32 bits = 0;
    for (u32 i = 0; i < MIN(n, 8); i++) {
        __m256i a = LOAD256(32 * i), b = LOAD256(32 * i + 11);
        sum = _mm256_add_epi8(sum, _mm256_shuffle_epi8(a, b));
        sum = _mm256_xor_si256(sum, _mm256_permute2x128_si256(a, b, 0x21));
        sum = _mm256_add_epi64(sum, _mm256_permute4x64_epi64(b, 0x8d));
        sum = _mm256_xor_si256(sum, _mm256_permutevar8x32_epi32(a, b));
        sum = _mm256_add_epi32(sum, _mm256_sllv_epi32(a, _mm256_srlv_epi32(b, _mm256_set1_epi32(26))));
        sum = _mm256_xor_si256(sum, _mm256_srav_epi32(a, _mm256_and_si256(b, _mm256_set1_epi32(31))));
        sum = _mm256_add_epi16(sum, _mm256_alignr_epi8(a, b, 9));
        sum = _mm256_xor_si256(sum, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a, 1)));
        sum = _mm256_inserti128_si256(sum, _mm_broadcastw_epi16(LOAD(i)), 1);
        __m256i index = _mm256_and_si256(b, _mm256_set1_epi32(255));
        sum = _mm256_add_epi32(sum, _mm256_i32gather_epi32((const int *)in, index, 4));
        sum = _mm256_xor_si256(sum, _mm256_mask_i32gather_epi64(a, (const void *)in, _mm256_castsi256_si128(index), b, 8));
        sum = _mm256_xor_si256(sum, _mm256_maskload_epi32((const int *)(in + 5 * i), b));
        _mm256_maskstore_epi64((void *)(out + 0x100 + 32 * i), a, sum);
        bits = bits * 3 + (u32)_mm256_movemask_epi8(sum) + (u32)_mm256_testz_si256(a, b);
        d = _mm256_mul_pd(_mm256_add_pd(d, _mm256_cvtepi32_pd(LOAD(i))), _mm256_set1_pd(1.0 / 4096));
        d = _mm256_blendv_pd(_mm256_permute_pd(d, 6), _mm256_hadd_pd(d, d), _mm256_cmp_pd(d, _mm256_setzero_pd(), _CMP_NLE_UQ));
        f = _mm256_permutevar_ps(_mm256_add_ps(f, _mm256_cvtepi32_ps(a)), b);
        f = _mm256_mul_ps(_mm256_insertf128_ps(f, _mm256_cvtpd_ps(d), 0), _mm256_set1_ps(1.0f / 65536));
        f = _mm256_blend_ps(f, _mm256_broadcast_ss((const f32 *)&d), 0x81);
        f = _mm256_or_ps(_mm256_and_ps(f, _mm256_cmp_ps(f, f, _CMP_ORD_Q)), _mm256_setzero_ps());
        SAVE256(32 * i, sum);
    }
    _mm256_storeu_ps((f32 *)(out + 0x300), f);
    _mm256_storeu_pd((f64 *)(out + 0x320), d);
    _mm256_zeroupper();
    return bits;
}
#endif

// with the x87 for scalars the builtins are library calls
#if defined __FMA__ && defined __SSE2_MATH__
KERNEL k_fused(PARAMS) {
    UNUSED;
    u64 h = arg;
    __m256d d = _mm256_set1_pd(0.5);
    __m256 f = _mm256_set1_ps(0.25f);
    for (u32 i = 0; i < MIN(n, 16); i++) {
        f64 a = small_f64(in + 4 * i), b = small_f64(in + 4 * i + 2), c = small_f64(in + 4 * i + 1);
        f32 x = small_f32(in + i), y = small_f32(in + i + 7);
        h = mix_f64(h, __builtin_fma(a, b, c)), h = mix_f64(h, __builtin_fma(-a, b, c)), h = mix_f64(h, __builtin_fma(a, b, -c));
        h = mix_f32(h, __builtin_fmaf(x, y, (f32)c)), h = mix_f32(h, -__builtin_fmaf(x, y, (f32)c));
        d = _mm256_fmaddsub_pd(d, _mm256_set1_pd(a / 65536), _mm256_set_pd(a, b, c, 1));
        d = _mm256_fmsubadd_pd(_mm256_set1_pd(b / 65536), d, _mm256_set_pd(c, 1, a, b));
        d = _mm256_fnmadd_pd(d, _mm256_set1_pd(c / 65536), d);
        f = _mm256_fnmsub_ps(f, _mm256_set1_ps(x / 256), _mm256_set1_ps(y));
        f = _mm256_fmadd_ps(_mm256_set1_ps(y / 256), f, _mm256_set1_ps(x));
    }
    _mm256_storeu_pd((f64 *)out, d);
    _mm256_storeu_ps((f32 *)(out + 32), f);
    return h;
}
#endif

#if defined __AVX512F__ && defined __AVX512BW__ && defined __AVX512VL__ && defined __AVX512DQ__ && defined __AVX512CD__
KERNEL k_avx512(PARAMS) {
    UNUSED;
    __m512i sum = _mm512_set1_epi32((i32)arg);
    __m512d d = _mm512_set1_pd(small_f64(in));
    __m512 f = _mm512_set1_ps(small_f32(in));
    u64 bits = 0;
    for (u32 i = 0; i < MIN(n, 6); i++) {
        __m512i a = LOAD512(64 * i), b = LOAD512(64 * i + 13);
        __mmask64 k = _mm512_cmpgt_epu8_mask(a, b);
        __mmask16 w = _mm512_test_epi32_mask(a, b);
        __mmask8 q = _mm512_cmp_epi64_mask(a, b, _MM_CMPINT_NLT);
        sum = _mm512_mask_add_epi8(sum, k, a, b);
        sum = _mm512_xor_si512(sum, _mm512_maskz_sub_epi32(w, a, b));
        sum = _mm512_ternarylogic_epi64(sum, a, b, 0x96);
        sum = _mm512_add_epi32(sum, _mm512_maskz_compress_epi32(w, a));
        sum = _mm512_xor_si512(sum, _mm512_mask_expand_epi64(b, q, a));
        sum = _mm512_add_epi32(sum, _mm512_conflict_epi32(_mm512_and_si512(a, _mm512_set1_epi32(7))));
        sum = _mm512_xor_si512(sum, _mm512_lzcnt_epi64(b));
        sum = _mm512_permutex2var_epi32(sum, a, b);
        sum = _mm512_xor_si512(sum, _mm512_permutexvar_epi16(a, b));
        sum = _mm512_add_epi64(sum, _mm512_mullo_epi64(a, b));
        sum = _mm512_xor_si512(sum, _mm512_rolv_epi32(a, b));
        sum = _mm512_xor_si512(sum, _mm512_alignr_epi32(a, b, 5));
        sum = _mm512_mask_mov_epi16(sum, (__mmask32)k, _mm512_abs_epi16(a));
        sum = _mm512_xor_si512(sum, _mm512_shuffle_i32x4(a, b, 0x4e));
        sum = _mm512_xor_si512(sum, _mm512_movm_epi8(_kxor_mask64(k, _kshiftli_mask64(k, 9))));
        __m512i index = _mm512_and_si512(b, _mm512_set1_epi32(255));
        sum = _mm512_mask_i32gather_epi32(sum, w, index, (const void *)in, 2);
        _mm512_mask_i32scatter_epi32(out + 0x400, w, index, sum, 4);
        _mm512_mask_storeu_epi8(out + 0x100 + 64 * i, k, a);
        _mm512_mask_cvtepi32_storeu_epi8(out + 0x300 + 16 * i, w, sum);
        SAVE256(0x380 + 32 * (i & 1), _mm512_cvtusepi32_epi16(sum));
        bits = bits * 9 + k + w + _ktestz_mask16_u8(w, (__mmask16)k) + _kortestc_mask8_u8(q, (__mmask8)w);
        bits += (u64)_mm512_reduce_max_epi32(a) + (u32)_mm512_movepi32_mask(sum) + _mm512_kunpackb(w, (__mmask16)k);
        d = _mm512_mul_pd(_mm512_add_pd(d, _mm512_cvtepi64_pd(a)), _mm512_set1_pd(0x1p-40));
        d = _mm512_mask_getmant_pd(d, q, _mm512_add_pd(d, _mm512_set1_pd(2)), _MM_MANT_NORM_1_2, _MM_MANT_SIGN_src);
        d = _mm512_roundscale_pd(_mm512_scalef_pd(d, _mm512_set1_pd(3)), 0x21);
        d = _mm512_add_round_pd(d, _mm512_set1_pd(0.1), _MM_FROUND_TO_ZERO | _MM_FROUND_NO_EXC);
        f = _mm512_mul_ps(_mm512_add_ps(f, _mm512_cvtepu32_ps(b)), _mm512_set1_ps(0x1p-20f));
        f = _mm512_range_ps(f, _mm512_getexp_ps(_mm512_add_ps(f, _mm512_set1_ps(1))), 4);
        f = _mm512_fmadd_round_ps(f, f, _mm512_set1_ps(0.3f), _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC);
        f = _mm512_fixupimm_ps(f, f, _mm512_set1_epi32(0x01234567), 0);
        bits += _mm512_fpclass_pd_mask(d, 0x51) + _mm512_cmp_ps_mask(f, _mm512_set1_ps(1), _CMP_LT_OQ);
        sum = _mm512_xor_si512(sum, _mm512_cvttps_epu32(_mm512_abs_ps(_mm512_mul_ps(f, _mm512_set1_ps(100)))));
        SAVE(0x3c0, _mm_mask_blend_epi16((__mmask8)k, LOAD(i), LOAD(i + 40)));
        SAVE512(64 * i, sum);
    }
    _mm512_storeu_ps(out + 0x280, f);
    _mm512_storeu_pd(out + 0x2c0, d);
    return bits;
}
#endif

#if defined __AVX512VBMI__ && defined __AVX512VBMI2__ && defined __AVX512IFMA__ && defined __AVX512BITALG__ && \
    defined __AVX512VPOPCNTDQ__ && defined __AVX512VNNI__ && defined __GFNI__ && defined __VAES__ && defined __VPCLMULQDQ__
KERNEL k_avx512_later(PARAMS) {
    UNUSED;
    __m512i sum = _mm512_set1_epi32((i32)arg);
    u64 bits = 0;
    for (u32 i = 0; i < MIN(n, 6); i++) {
        __m512i a = LOAD512(64 * i), b = LOAD512(64 * i + 9);
        __mmask64 k = _mm512_bitshuffle_epi64_mask(a, b);
        sum = _mm512_xor_si512(sum, _mm512_permutex2var_epi8(a, b, sum));
        sum = _mm512_add_epi8(sum, _mm512_multishift_epi64_epi8(a, b));
        sum = _mm512_xor_si512(sum, _mm512_mask_compress_epi8(a, k, b));
        sum = _mm512_add_epi16(sum, _mm512_maskz_expand_epi16((__mmask32)k, a));
        sum = _mm512_xor_si512(sum, _mm512_shldv_epi32(sum, a, b));
        sum = _mm512_add_epi16(sum, _mm512_shrdi_epi16(a, b, 5));
        sum = _mm512_madd52lo_epu64(sum, a, b);
        sum = _mm512_xor_si512(sum, _mm512_madd52hi_epu64(sum, b, a));
        sum = _mm512_add_epi8(sum, _mm512_popcnt_epi8(a));
        sum = _mm512_add_epi64(sum, _mm512_popcnt_epi64(b));
        sum = _mm512_dpbusd_epi32(sum, a, b);
        sum = _mm512_dpwssds_epi32(sum, a, b);
        sum = _mm512_xor_si512(sum, _mm512_gf2p8affine_epi64_epi8(a, b, 0x63));
        sum = _mm512_xor_si512(sum, _mm512_gf2p8mul_epi8(a, sum));
        sum = _mm512_gf2p8affineinv_epi64_epi8(sum, a, 5);
        sum = _mm512_aesenc_epi128(sum, a);
        sum = _mm512_aesdeclast_epi128(sum, b);
        sum = _mm512_xor_si512(sum, _mm512_clmulepi64_epi128(a, b, 0x10));
        _mm512_mask_compressstoreu_epi8(out + 0x200 + 64 * i, k, sum);
        bits = bits * 5 + k;
        SAVE512(64 * i, sum);
    }
    return bits;
}
#endif

#if defined __AVXVNNI__ && defined __F16C__
KERNEL k_avx_vnni(PARAMS) {
    UNUSED;
    __m256i sum = _mm256_set1_epi32((i32)arg);
    for (u32 i = 0; i < 1 + n % 6; i++) {
        __m256i a = LOAD256(32 * i), b = LOAD256(32 * i + 5);
        sum = _mm256_dpbusd_avx_epi32(sum, a, b);
        sum = _mm256_dpwssds_avx_epi32(sum, a, b);
        __m256 f = _mm256_cvtph_ps(LOAD(16 * i));
        f = _mm256_mul_ps(_mm256_and_ps(f, _mm256_cmp_ps(f, f, _CMP_ORD_Q)), _mm256_set1_ps(3));
        sum = _mm256_xor_si256(sum, _mm256_castsi128_si256(_mm256_cvtps_ph(f, _MM_FROUND_TO_ZERO)));
    }
    SAVE256(0, sum);
    return arg;
}
#endif

KERNEL k_string_instructions(PARAMS) {
    UNUSED;
    // rep movs, stos, cmps and scas through inline assembly, as libraries write them
    const void *source = in;
    void *to = out;
    uptr count = 3 + n % 60;
    __asm__ volatile("rep movsb" : "+D"(to), "+S"(source), "+c"(count) : : "memory");
    count = 1 + n % 20;
    __asm__ volatile("rep stosl" : "+D"(to), "+c"(count) : "a"((u32)arg) : "memory");
    const void *a = in, *b = out;
    uptr left = 40;
    u8 equal;
    __asm__ volatile("repe cmpsb\n sete %3" : "+S"(a), "+D"(b), "+c"(left), "=q"(equal) : : "memory", "cc");
    const void *scan = in;
    uptr limit = 200;
    __asm__ volatile("repne scasb" : "+D"(scan), "+c"(limit) : "a"((u32)in[n % 100]) : "memory", "cc");
    source = in + 100, count = 5;
    __asm__ volatile("rep movsl" : "+D"(to), "+S"(source), "+c"(count) : : "memory");
    source = in + 50, count = 4;
    __asm__ volatile("rep movsw" : "+D"(to), "+S"(source), "+c"(count) : : "memory");
    return left | (u64)limit << 16 | (u64)equal << 32 | (u64)((uptr)to - (uptr)out) << 40;
}
