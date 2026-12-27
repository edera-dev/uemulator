// Hashes, checksums and ciphers. Constants that a standard derives are derived here too.
#include "compiled.h"

KERNEL k_crc(PARAMS) {
    UNUSED;
    // reflected CRC-32 by four tables, CRC-16 by one, CRC-64 by the bit
    static u32 tables[4][256];
    static u16 small[256];
    for (u32 i = 0; i < 256; i++) {
        u32 c = i;
        u16 d = (u16)(i << 8);
        for (u32 k = 0; k < 8; k++) {
            c = c >> 1 ^ (c & 1 ? 0xedb88320u : 0);
            d = (u16)(d << 1 ^ (d & 0x8000 ? 0x1021 : 0));
        }
        tables[0][i] = c;
        small[i] = d;
    }
    for (u32 t = 1; t < 4; t++)
        for (u32 i = 0; i < 256; i++) tables[t][i] = tables[t - 1][i] >> 8 ^ tables[0][tables[t - 1][i] & 255];
    u32 crc = ~(u32)arg, at = 0;
    n = MIN(n, 200);
    for (; at + 4 <= n; at += 4) {
        crc ^= load32(in + at);
        crc = tables[3][crc & 255] ^ tables[2][crc >> 8 & 255] ^ tables[1][crc >> 16 & 255] ^ tables[0][crc >> 24];
    }
    for (; at < n; at++) crc = crc >> 8 ^ tables[0][(crc ^ in[at]) & 255];
    u16 crc16 = 0xffff;
    u64 crc64 = ~0ull;
    for (u32 i = 0; i < n; i++) crc16 = (u16)(crc16 << 8 ^ small[crc16 >> 8 ^ in[i]]);
    for (u32 i = 0; i < MIN(n, 12); i++) {
        crc64 ^= in[i];
        for (u32 k = 0; k < 8; k++) crc64 = crc64 >> 1 ^ (-(crc64 & 1) & 0xc96c5795d7870f42ull);
    }
    // the tables are static: leave the image as it was
    memset(tables, 0, sizeof tables);
    memset(small, 0, sizeof small);
    return mix(crc64, (u64)crc << 16 | crc16);
}

KERNEL k_md4_md5(PARAMS) {
    UNUSED;
    static const u8 TURNS[16] = {7, 12, 17, 22, 5, 9, 14, 20, 4, 11, 16, 23, 6, 10, 15, 21};
    u32 s[4] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476};
    for (u32 block = 0; block < 1 + n % 2; block++) {
        u32 a = s[0], b = s[1], c = s[2], d = s[3], key = (u32)arg;
        for (u32 i = 0; i < 64; i++) {
            u32 f, g;
            switch (i / 16) {
            case 0: f = (b & c) | (~b & d), g = i; break;
            case 1: f = (d & b) | (~d & c), g = 5 * i + 1; break;
            case 2: f = b ^ c ^ d, g = 3 * i + 5; break;
            default: f = c ^ (b | ~d), g = 7 * i; break;
            }
            key = key * 0x915f77f5u + 0x2545f491u;
            f += a + key + load32(in + 64 * block + 4 * (g % 16));
            a = d, d = c, c = b;
            b += rotl32(f, TURNS[i / 16 * 4 + i % 4]);
        }
        s[0] += a, s[1] += b, s[2] += c, s[3] += d;
    }
    memcpy(out, s, 16);
    return load64(out) ^ load64(out + 8);
}

KERNEL k_sha1(PARAMS) {
    UNUSED;
    u32 w[80], s[5] = {0x67452301, 0xefcdab89, 0x98badcfe, 0x10325476, 0xc3d2e1f0};
    for (u32 i = 0; i < 16; i++) w[i] = __builtin_bswap32(load32(in + 4 * i + n % 16));
    for (u32 i = 16; i < 80; i++) w[i] = rotl32(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    u32 a = s[0], b = s[1], c = s[2], d = s[3], e = s[4];
    for (u32 i = 0; i < 80; i++) {
        u32 f, k;
        if (i < 20) f = (b & c) | (~b & d), k = 0x5a827999;
        else if (i < 40) f = b ^ c ^ d, k = 0x6ed9eba1;
        else if (i < 60) f = (b & c) | (b & d) | (c & d), k = 0x8f1bbcdc;
        else f = b ^ c ^ d, k = 0xca62c1d6;
        u32 t = rotl32(a, 5) + f + e + k + w[i];
        e = d, d = c, c = rotl32(b, 30), b = a, a = t;
    }
    s[0] += a, s[1] += b, s[2] += c, s[3] += d, s[4] += e;
    for (u32 i = 0; i < 5; i++) STORE(out + 4 * i, __builtin_bswap32(s[i]));
    return load64(out) + arg;
}

KERNEL k_sha512(PARAMS) {
    UNUSED;
    u64 w[16], s[8];
    for (u32 i = 0; i < 8; i++) s[i] = (arg + i) * 0x9e3779b97f4a7c15ull;
    for (u32 i = 0; i < 16; i++) w[i] = __builtin_bswap64(load64(in + 8 * i + n % 8));
    for (u32 i = 0; i < 40; i++) {
        u64 a = s[-i & 7], b = s[(1 - i) & 7], c = s[(2 - i) & 7], e = s[(4 - i) & 7];
        u64 f = s[(5 - i) & 7], g = s[(6 - i) & 7], *h = &s[(7 - i) & 7];
        if (i >= 16) {
            u64 x = w[(i + 1) & 15], y = w[(i + 14) & 15];
            w[i & 15] += w[(i + 9) & 15] + (rotr64(x, 1) ^ rotr64(x, 8) ^ x >> 7) +
                         (rotr64(y, 19) ^ rotr64(y, 61) ^ y >> 6);
        }
        *h += (rotr64(e, 14) ^ rotr64(e, 18) ^ rotr64(e, 41)) + (g ^ (e & (f ^ g))) + w[i & 15] +
              0x428a2f98d728ae22ull * (i + 1);
        s[(3 - i) & 7] += *h;
        *h += (rotr64(a, 28) ^ rotr64(a, 34) ^ rotr64(a, 39)) + ((a & b) | (c & (a | b)));
    }
    memcpy(out, s, 64);
    return s[0] ^ s[5];
}

KERNEL k_blake(PARAMS) {
    UNUSED;
    static const u8 ORDER[2][16] = {{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15},
                                    {14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3}};
    u32 v[16], m[16];
    memcpy(m, in + n % 64, 64);
    for (u32 i = 0; i < 16; i++) v[i] = (u32)arg * (i + 1) ^ 0x6a09e667;
    for (u32 round = 0; round < 6; round++) {
        const u8 *order = ORDER[round & 1];
        for (u32 i = 0; i < 8; i++) {
            u32 *a = &v[i & 3], *b = &v[4 + ((i + (i >> 2)) & 3)];
            u32 *c = &v[8 + ((i + 2 * (i >> 2)) & 3)], *d = &v[12 + ((i + 3 * (i >> 2)) & 3)];
            *a += *b + m[order[2 * i]], *d = rotr32(*d ^ *a, 16);
            *c += *d, *b = rotr32(*b ^ *c, 12);
            *a += *b + m[order[2 * i + 1]], *d = rotr32(*d ^ *a, 8);
            *c += *d, *b = rotr32(*b ^ *c, 7);
        }
    }
    for (u32 i = 0; i < 8; i++) v[i] ^= v[i + 8];
    memcpy(out, v, 32);
    return load64(out);
}

KERNEL k_chacha(PARAMS) {
    UNUSED;
    u32 state[16], x[16];
    memcpy(state, "expand 32-byte k", 16);
    memcpy(state + 4, in, 48);
    n = MIN(n, 130);
    for (u32 at = 0; at < n; at += 64) {
        memcpy(x, state, 64);
        for (u32 i = 0; i < 80; i++) {
            u32 c = i & 3, turn = i >> 2 & 1;
            u32 *a = x + c, *b = x + 4 + ((c + turn) & 3), *y = x + 8 + ((c + 2 * turn) & 3), *d = x + 12 + ((c + 3 * turn) & 3);
            *a += *b, *d = rotl32(*d ^ *a, 16);
            *y += *d, *b = rotl32(*b ^ *y, 12);
            *a += *b, *d = rotl32(*d ^ *a, 8);
            *y += *d, *b = rotl32(*b ^ *y, 7);
        }
        for (u32 i = 0; i < 16; i++) x[i] += state[i];
        state[12]++;
        for (u32 i = 0; i < 64 && at + i < n; i++) out[at + i] = in[128 + at + i] ^ (u8)(x[i / 4] >> i % 4 * 8);
    }
    return load64(out) ^ arg;
}

KERNEL k_keccak(PARAMS) {
    UNUSED;
    u64 a[25], c[5];
    memcpy(a, in + n % 32, sizeof a);
    u8 lfsr = 1;
    for (u32 round = 0; round < 6; round++) {
        for (u32 x = 0; x < 5; x++) c[x] = a[x] ^ a[x + 5] ^ a[x + 10] ^ a[x + 15] ^ a[x + 20];
        for (u32 x = 0; x < 5; x++) {
            u64 d = c[(x + 4) % 5] ^ rotl64(c[(x + 1) % 5], 1);
            for (u32 y = 0; y < 25; y += 5) a[x + y] ^= d;
        }
        u32 x = 1, y = 0;
        u64 current = a[1];
        for (u32 t = 0; t < 24; t++) {
            u32 next = (2 * x + 3 * y) % 5;
            x = y, y = next;
            u64 kept = a[x + 5 * y];
            a[x + 5 * y] = rotl64(current, (t + 1) * (t + 2) / 2);
            current = kept;
        }
        for (u32 row = 0; row < 25; row += 5) {
            memcpy(c, a + row, sizeof c);
            for (u32 i = 0; i < 5; i++) a[row + i] = c[i] ^ (~c[(i + 1) % 5] & c[(i + 2) % 5]);
        }
        for (u32 j = 0; j < 7; j++) {
            if (lfsr & 1) a[0] ^= 1ull << ((1 << j) - 1);
            lfsr = (u8)(lfsr << 1 ^ (lfsr >> 7) * 0x71);
        }
    }
    memcpy(out, a, sizeof a);
    return a[0] ^ a[24] ^ arg;
}

static u8 times2(u8 x) { return (u8)(x << 1 ^ (x >> 7) * 0x1b); }

KERNEL k_aes_soft(PARAMS) {
    UNUSED;
    u8 sbox[256], p = 1, q = 1;
    do {
        p = (u8)(p ^ times2(p));
        q ^= (u8)(q << 1), q ^= (u8)(q << 2), q ^= (u8)(q << 4), q ^= (u8)((q >> 7) * 9);
        u32 r = q * 0x101u;
        sbox[p] = (u8)(q ^ r >> 7 ^ r >> 6 ^ r >> 5 ^ r >> 4 ^ 0x63);
    } while (p != 1);
    sbox[0] = 0x63;
    u8 key[16], state[16];
    memcpy(key, in, 16);
    memcpy(state, in + 16 + n % 16, 16);
    u8 constant = 1;
    for (u32 round = 0; round < 10; round++) {
        u8 next[16];
        for (u32 i = 0; i < 16; i++) state[i] = sbox[state[i] ^ key[i]];
        for (u32 i = 0; i < 16; i++) next[i] = state[(i + i % 4 * 4) % 16];
        if (round < 9)
            for (u32 i = 0; i < 16; i += 4) {
                u8 *c = next + i, first = c[0], all = c[0] ^ c[1] ^ c[2] ^ c[3];
                for (u32 j = 0; j < 4; j++) c[j] ^= all ^ times2(c[j] ^ (j < 3 ? c[j + 1] : first));
            }
        for (u32 i = 0; i < 4; i++) key[i] ^= sbox[key[12 + (i + 1) % 4]];
        key[0] ^= constant, constant = times2(constant);
        for (u32 i = 4; i < 16; i++) key[i] ^= key[i - 4];
        memcpy(state, next, 16);
    }
    for (u32 i = 0; i < 16; i++) out[i] = state[i] ^ key[i];
    return load64(out) ^ arg;
}

KERNEL k_small_ciphers(PARAMS) {
    UNUSED;
    // XTEA, Speck 64/128 and 32/64, Simon's round, RC5's data-dependent rotations
    u32 k[4], a = (u32)arg, b = (u32)(arg >> 32), sum = 0;
    memcpy(k, in, 16);
    for (u32 i = 0; i < 24; i++) {
        a += ((b << 4 ^ b >> 5) + b) ^ (sum + k[sum & 3]);
        sum += 0x9e3779b9;
        b += ((a << 4 ^ a >> 5) + a) ^ (sum + k[sum >> 11 & 3]);
    }
    u32 key = k[0];
    for (u32 i = 0; i < 20; i++) {
        a = (rotr32(a, 8) + b) ^ key, b = rotl32(b, 3) ^ a;
        k[1 + i % 3] = (rotr32(k[1 + i % 3], 8) + key) ^ i, key = rotl32(key, 3) ^ k[1 + i % 3];
    }
    u16 x = (u16)a, y = (u16)b;
    for (u32 i = 0; i < 16; i++) {
        x = (u16)((x >> 7 | x << 9) + y), x ^= (u16)k[i & 3];
        y = (u16)(y << 2 | y >> 14), y ^= x;
        u16 f = (u16)(((x << 1 | x >> 15) & (x << 8 | x >> 8)) ^ (x << 2 | x >> 14));
        y ^= f;
    }
    for (u32 i = 0; i < 10; i++) {
        a = rotl32(a ^ b, b) + k[i & 3];
        b = rotl32(b ^ a, a) + k[(i + 1) & 3];
    }
    return mix((u64)a << 32 | b, (u64)x << 16 | y) + n;
}

KERNEL k_rc4(PARAMS) {
    UNUSED;
    u8 s[256];
    for (u32 i = 0; i < 256; i++) s[i] = (u8)i;
    u8 j = 0;
    for (u32 i = 0; i < 256; i++) {
        j = (u8)(j + s[i] + in[i % 13]);
        u8 t = s[i];
        s[i] = s[j], s[j] = t;
    }
    u8 a = 0, b = 0;
    n = MIN(n, 100);
    for (u32 i = 0; i < n; i++) {
        a++, b = (u8)(b + s[a]);
        u8 t = s[a];
        s[a] = s[b], s[b] = t;
        out[i] = in[i + 100] ^ s[(u8)(s[a] + s[b])];
    }
    return load64(out) + arg;
}

KERNEL k_fast_hashes(PARAMS) {
    UNUSED;
    n = MIN(n, 200);
    u64 lanes[4] = {arg + 0x60ea27eeadc0b5d6ull, arg + 0xc2b2ae3d27d4eb4full, arg, arg - 0x9e3779b185ebca87ull};
    u32 at = 0;
    for (; at + 32 <= n; at += 32)
        for (u32 i = 0; i < 4; i++)
            lanes[i] = rotl64(lanes[i] + load64(in + at + 8 * i) * 0xc2b2ae3d27d4eb4full, 31) * 0x9e3779b185ebca87ull;
    u64 h = rotl64(lanes[0], 1) + rotl64(lanes[1], 7) + rotl64(lanes[2], 12) + rotl64(lanes[3], 18) + n;
    for (; at + 8 <= n; at += 8) h = rotl64(h ^ load64(in + at) * 0xc2b2ae3d27d4eb4full, 27) * 5 + 0x85ebca77;
    if (at + 4 <= n) h = rotl64(h ^ load32(in + at) * 0x9e3779b185ebca87ull, 23) + 7, at += 4;
    for (; at < n; at++) h = rotl64(h ^ in[at] * 0x27d4eb2f165667c5ull, 11) * 0x9e3779b185ebca87ull;
    h ^= h >> 33, h *= 0xc2b2ae3d27d4eb4full, h ^= h >> 29;
    u32 jenkins = 0, djb = 5381, sdbm = 0, a = 1, b = 0;
    u16 internet = 0;
    for (u32 i = 0; i < n; i++) {
        jenkins += in[i], jenkins += jenkins << 10, jenkins ^= jenkins >> 6;
        djb = djb * 33 + in[i];
        sdbm = in[i] + (sdbm << 6) + (sdbm << 16) - sdbm;
        a = (a + in[i]) % 65521, b = (b + a) % 65521;
        u32 word = internet + (i & 1 ? in[i] : in[i] << 8);
        internet = (u16)((word & 0xffff) + (word >> 16));
    }
    return mix(mix(h, (u64)jenkins << 32 | djb), (u64)(b << 16 | a) << 32 | (sdbm ^ internet));
}
