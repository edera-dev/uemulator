// Strings, parsing, number formatting and compression.
#include "compiled.h"

static const char SAMPLE[] =
    "{\"name\": \"uemu\", \"ids\": [1, -22, 3.5e2, 0x1F], \"ok\": true, \"nested\": {\"a\\n\": null}, "
    "\"text\": \"The quick brown fox jumps over 13 lazy dogs; 7*(3+4)-10/2 = 44, isn't it?\"}";

static u32 text_at(u64 arg) { return (u32)(arg % 40); }

KERNEL k_string_scans(PARAMS) {
    UNUSED;
    const char *s = SAMPLE + text_at(arg);
    u32 length = (u32)__builtin_strlen(s), h = length, count = 0;
    const char *p = s;
    while (*p && *p != ' ') p++;
    h = h * 31 + (u32)(p - s);
    for (p = s + length; p > s && p[-1] != ','; p--) {}
    h = h * 31 + (u32)(p - s);
    for (p = s; *p; p++) count += *p == 'e' || *p == 'o';
    for (u32 i = 0; i < length; i++) {
        u8 c = (u8)s[i];
        if (c >= 'a' && c <= 'z') c = (u8)(c - 32);
        else if (c >= 'A' && c <= 'Z') c |= 0x20;
        else if ((u32)c - '0' < 10) c = (u8)('9' - (c - '0'));
        out[i] = c;
    }
    int order = 0;
    for (u32 i = 0; !order && i < length; i++) order = (int)out[i] - (u8)SAMPLE[i];
    u32 differ = 0;
    while (differ < length && in[differ] == (u8)s[differ]) differ++;
    return ((u64)h << 32 | count) + (u64)(i64)order + differ + n;
}

KERNEL k_word_at_a_time(PARAMS) {
    UNUSED;
    // finding a zero byte and a given byte in eight at once
    const u64 ones = 0x0101010101010101ull, tops = 0x8080808080808080ull;
    u64 h = 0;
    for (u32 i = 0; i < MIN(n, 40); i++) {
        u64 x = load64(in + 8 * i), y = x ^ ones * (u8)arg;
        u64 zero = (x - ones) & ~x & tops, match = ~(((y & ~tops) + ~tops) | y | ~tops);
        if (zero) h += (u64)__builtin_ctzll(zero) >> 3;
        if (match) h += (u64)__builtin_clzll(match) << 5;
        // uppercase eight letters
        u64 heptets = x & ~tops, z = heptets + (0x7f - 'z') * ones, a = heptets + (0x80 - 'a') * ones;
        h = mix(h, x - ((~x & (a ^ z) & tops) >> 2));
        // average, and equal bytes
        h ^= (x & y) + ((x ^ y) >> 1 & ~tops);
    }
    return h;
}

KERNEL k_numbers_to_text(PARAMS) {
    UNUSED;
    static const char DIGITS[] = "0123456789abcdefghijklmnopqrstuvwxyz";
    u8 *p = out;
    for (u32 i = 0; i < MIN(n, 14); i++) {
        i64 v = (i64)load64(in + 8 * i) >> (i * 4);
        u32 base = 2 + in[i] % 35;
        u8 text[72];
        u32 used = 0;
        u64 u = v < 0 ? -(u64)v : (u64)v;
        do text[used++] = (u8)DIGITS[u % base]; while (u /= base);
        if (v < 0) text[used++] = '-';
        while (used) *p++ = text[--used];
        *p++ = ' ';
        // two digits at a time, zero padded
        u32 w = (u32)v;
        for (u32 k = 5; k--; w /= 100) p[2 * k] = (u8)('0' + w % 100 / 10), p[2 * k + 1] = (u8)('0' + w % 10);
        p += 10;
        *p++ = '\n';
    }
    u64 h = arg;
    for (u8 *q = out; q < p; q++) h = h * 131 + *q;
    return h;
}

static i64 parse_integer(const char **at) {
    const char *p = *at;
    while (*p == ' ') p++;
    int negative = *p == '-';
    if (*p == '-' || *p == '+') p++;
    u64 v = 0;
    u32 base = 10;
    if (p[0] == '0' && (p[1] | 32) == 'x') base = 16, p += 2;
    for (;; p++) {
        u32 digit = (u8)*p - '0';
        if (digit > 9) digit = ((u8)*p | 32u) - 'a' + 10;
        if (digit >= base) break;
        v = v * base + digit;
    }
    *at = p;
    return (i64)(negative ? -v : v);
}

// The usual precedence climbing, recursive.
static i64 expression(const char **at, int least) {
    while (**at == ' ') ++*at;
    i64 left;
    if (**at == '(') {
        ++*at;
        left = expression(at, 0);
        if (**at == ')') ++*at;
    } else if (**at == '-' || **at == '~') {
        char sign = *(*at)++;
        left = expression(at, 9);
        left = sign == '-' ? (i64)-(u64)left : ~left;
    } else left = parse_integer(at);
    for (;;) {
        while (**at == ' ') ++*at;
        char operator = **at;
        int precedence;
        switch (operator) {
        case '|': precedence = 1; break;
        case '^': precedence = 2; break;
        case '&': precedence = 3; break;
        case '<': case '>': precedence = 4; break;
        case '+': case '-': precedence = 5; break;
        case '*': case '/': case '%': precedence = 6; break;
        default: return left;
        }
        if (precedence <= least) return left;
        ++*at;
        i64 right = expression(at, precedence);
        switch (operator) {
        case '|': left |= right; break;
        case '^': left ^= right; break;
        case '&': left &= right; break;
        case '<': left = (i64)((u64)left << (right & 63)); break;
        case '>': left >>= right & 63; break;
        case '+': left = (i64)((u64)left + (u64)right); break;
        case '-': left = (i64)((u64)left - (u64)right); break;
        case '*': left = (i64)((u64)left * (u64)right); break;
        case '/': left = right > 0 ? left / right : 0; break;
        case '%': left = right > 0 ? left % right : 0; break;
        }
    }
}

KERNEL k_calculator(PARAMS) {
    UNUSED;
    static const char *const LINES[] = {
        "1 + 2 * 3 - -4", "(0xff & 0x3c) | 1 < 12", "~(7 - 100) * (3 + 4) % 1000", "((((5))))/2 ^ 9 > 1",
        "123456789 * 987654321 - 0xdeadbeef", "-(-(-3)) * 2 < 3 | 5",
    };
    u64 h = arg;
    for (u32 i = 0; i < COUNT(LINES); i++) {
        const char *at = LINES[(i + n) % COUNT(LINES)];
        i64 v = expression(&at, 0);
        STORE(out + 8 * i, v);
        h = mix(h, (u64)v);
    }
    return h;
}

// Validates and measures a JSON value; the state is in the call stack.
struct measure {
    u32 objects, arrays, strings, numbers, depth, deepest;
};
static const char *json(const char *p, struct measure *m) {
    while (*p == ' ') p++;
    switch (*p) {
    case '{': case '[': {
        char close = *p == '{' ? '}' : ']';
        if (*p == '{') m->objects++;
        else m->arrays++;
        if (++m->depth > m->deepest) m->deepest = m->depth;
        p++;
        while (*p && *p != close) {
            p = json(p, m);
            while (*p == ' ' || *p == ',' || *p == ':') p++;
        }
        m->depth--;
        return *p ? p + 1 : p;
    }
    case '"':
        m->strings++;
        for (p++; *p && *p != '"'; p++)
            if (*p == '\\' && p[1]) p++;
        return *p ? p + 1 : p;
    case 't': case 'n': return p + 4;
    case 'f': return p + 5;
    case 0: return p;
    default:
        m->numbers++;
        while (*p && *p != ',' && *p != ']' && *p != '}' && *p != ' ') p++;
        return p;
    }
}

KERNEL k_json(PARAMS) {
    UNUSED;
    struct measure m = {0};
    const char *end = json(SAMPLE + (arg & 1 ? 0 : 23), &m);
    memcpy(out, &m, sizeof m);
    return (u64)(end - SAMPLE) * 1000 + m.strings * 10 + m.deepest + n;
}

static int matches(const char *pattern, const char *text) {
    if (!*pattern) return 1;
    if (pattern[1] == '*') {
        do
            if (matches(pattern + 2, text)) return 1;
        while (*text && (*pattern == '.' || *pattern == *text) && text++ != 0);
        return 0;
    }
    if (*pattern == '$' && !pattern[1]) return !*text;
    return *text && (*pattern == '.' || *pattern == *text) && matches(pattern + 1, text + 1);
}

KERNEL k_patterns(PARAMS) {
    UNUSED;
    static const char *const PATTERNS[] = {"qu.*k b", "lazy", "o.*z", "1*3 l", "it?\"}$", "x*y*z", "fo.x"};
    u64 found = 0;
    for (u32 i = 0; i < COUNT(PATTERNS); i++) {
        const char *text = SAMPLE + 85 + n % 16;
        u32 at = 0;
        while (text[at] && !matches(PATTERNS[i], text + at)) at++;
        found = found * 101 + at;
    }
    return found ^ arg;
}

KERNEL k_string_search(PARAMS) {
    UNUSED;
    // Knuth-Morris-Pratt, Horspool and a rolling hash agree on where a needle is
    u32 length = 3 + n % 8, start = 60 + (u32)(arg % 80);
    const u8 *hay = (const u8 *)SAMPLE, *needle = hay + start;
    u32 size = sizeof SAMPLE - 1;
    if (start + length > size) length = size - start;
    u8 fail[16] = {0}, skip[256];
    for (u32 i = 1, k = 0; i < length; i++) {
        while (k && needle[i] != needle[k]) k = fail[k - 1];
        if (needle[i] == needle[k]) k++;
        fail[i] = (u8)k;
    }
    u32 kmp = 0, horspool = 0, rolling = 0;
    for (u32 i = 0, k = 0; i < size; i++) {
        while (k && hay[i] != needle[k]) k = fail[k - 1];
        if (hay[i] == needle[k]) k++;
        if (k == length) {
            kmp = i + 1 - length;
            break;
        }
    }
    memset(skip, (int)length, sizeof skip);
    for (u32 i = 0; i + 1 < length; i++) skip[needle[i]] = (u8)(length - 1 - i);
    while (memcmp(hay + horspool, needle, length)) horspool += skip[hay[horspool + length - 1]];
    u32 want = 0, have = 0, power = 1;
    for (u32 i = 0; i < length; i++) want = want * 257 + needle[i], have = have * 257 + hay[i];
    for (u32 i = 1; i < length; i++) power *= 257;
    while (have != want || memcmp(hay + rolling, needle, length))
        have = (have - hay[rolling] * power) * 257 + hay[rolling + length], rolling++;
    return kmp | (u64)horspool << 16 | (u64)rolling << 32;
}

KERNEL k_unicode(PARAMS) {
    UNUSED;
    // code points to UTF-8, back, and to UTF-16; and the validity of arbitrary bytes
    u8 *p = out;
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 40); i++) {
        u32 c = load32(in + 4 * i) >> (11 + in[i] % 20);
        if (c > 0x10ffff || (c >= 0xd800 && c < 0xe000)) c = 0xfffd;
        if (c < 0x80) *p++ = (u8)c;
        else if (c < 0x800) *p++ = (u8)(0xc0 | c >> 6), *p++ = (u8)(0x80 | (c & 63));
        else if (c < 0x10000)
            *p++ = (u8)(0xe0 | c >> 12), *p++ = (u8)(0x80 | (c >> 6 & 63)), *p++ = (u8)(0x80 | (c & 63));
        else {
            *p++ = (u8)(0xf0 | c >> 18), *p++ = (u8)(0x80 | (c >> 12 & 63));
            *p++ = (u8)(0x80 | (c >> 6 & 63)), *p++ = (u8)(0x80 | (c & 63));
        }
    }
    u16 units[96];
    u32 used = 0;
    for (const u8 *q = out; q < p;) {
        u32 c = *q++, more = c < 0x80 ? 0 : c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
        if (more) c &= 0x3fu >> more;
        while (more--) c = c << 6 | (*q++ & 63);
        if (c >= 0x10000) units[used++] = (u16)(0xd7c0 + (c >> 10)), units[used++] = (u16)(0xdc00 | (c & 0x3ff));
        else units[used++] = (u16)c;
    }
    for (u32 i = 0; i < used; i++) h = mix(h, units[i]);
    u32 state = 0, bad = 0;
    for (u32 i = 0; i < n; i++) {
        u8 b = in[i];
        if (state) {
            if ((b & 0xc0) == 0x80) state--;
            else bad++, state = 0;
        } else if (b >= 0xf5 || (b >= 0x80 && b < 0xc2)) bad++;
        else state = b >= 0xf0 ? 3 : b >= 0xe0 ? 2 : b >= 0xc0;
    }
    return h + bad;
}

KERNEL k_encodings(PARAMS) {
    UNUSED;
    // hex, base32, LEB128, COBS, and their inverses where they have one
    static const char HEX[] = "0123456789ABCDEF", BASE32[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZ234567";
    n = MIN(n, 60);
    u8 *p = out;
    u32 errors = 0;
    for (u32 i = 0; i < n; i++) *p++ = (u8)HEX[in[i] >> 4], *p++ = (u8)HEX[in[i] & 15];
    for (u32 i = 0; i < n; i++) {
        u8 a = out[2 * i], b = out[2 * i + 1];
        a = (u8)((a & 15) + (a >> 6) * 9), b = (u8)((b & 15) + (b >> 6) * 9);
        errors += (u8)(a << 4 | b) != in[i];
    }
    u32 buffer = 0, held = 0;
    for (u32 i = 0; i < n; i++) {
        buffer = buffer << 8 | in[i], held += 8;
        while (held >= 5) held -= 5, *p++ = (u8)BASE32[buffer >> held & 31];
    }
    u8 *leb = p;
    for (u32 i = 0; i + 8 <= n; i += 8) {
        i64 v = (i64)load64(in + i) >> (i & 63);
        for (;;) {
            u8 b = v & 0x7f;
            v >>= 7;
            if ((v == 0 && !(b & 0x40)) || (v == -1 && (b & 0x40))) {
                *p++ = b;
                break;
            }
            *p++ = b | 0x80;
        }
    }
    u64 sum = 0;
    for (const u8 *q = leb; q < p;) {
        u64 v = 0;
        u32 shift = 0;
        u8 b;
        do b = *q++, v |= (u64)(b & 0x7f) << shift, shift += 7; while (b & 0x80);
        if (shift < 64 && (b & 0x40)) v |= -(1ull << shift);
        sum = mix(sum, v);
    }
    u8 *code = p++;
    *code = 1;
    for (u32 i = 0; i < n; i++)
        if (in[i]) *p++ = in[i], ++*code;
        else code = p++, *code = 1;
    return sum + (u64)(p - out) + (u64)errors * 1000 + arg;
}

KERNEL k_lz(PARAMS) {
    UNUSED;
    // LZ77 with a hash table, then the inverse; the input repeats itself
    enum { SIZE = 200 };
    u8 data[SIZE], back[SIZE + 8];
    u16 heads[64];
    for (u32 i = 0; i < SIZE; i++) data[i] = i < 40 ? (u8)SAMPLE[i + n % 40] : data[i - 1 - in[i / 16] % 39];
    memset(heads, 0xff, sizeof heads);
    u8 *p = out;
    for (u32 at = 0; at < SIZE;) {
        u32 best = 0, distance = 0;
        if (at + 4 <= SIZE) {
            u32 slot = load32(data + at) * 2654435761u >> 26, old = heads[slot];
            heads[slot] = (u16)at;
            if (old != 0xffff) {
                while (at + best < SIZE && best < 130 && data[old + best] == data[at + best]) best++;
                distance = at - old;
            }
        }
        if (best >= 4) *p++ = (u8)(0x80 | (best - 4)), *p++ = (u8)distance, at += best;
        else *p++ = data[at++] & 0x7f;
    }
    u32 size = (u32)(p - out), done = 0;
    for (const u8 *q = out; q < p;) {
        if (*q & 0x80) {
            u32 length = (*q++ & 0x7fu) + 4, distance = *q++;
            while (length--) back[done] = back[done - distance], done++;
        } else back[done++] = *q++;
    }
    return size | (u64)(done == SIZE && !memcmp(back, data, SIZE)) << 32 | arg << 40;
}

KERNEL k_huffman(PARAMS) {
    UNUSED;
    // a tree by repeated minimum, canonical codes, a bit stream, and its length
    u32 weight[32] = {0};
    u16 parent[32] = {0};
    u8 depth[32] = {0};
    n = MIN(n, 200);
    for (u32 i = 0; i < 16; i++) weight[i] = 1;
    for (u32 i = 0; i < n; i++) weight[in[i] & in[i + 1] & 15]++;
    u32 live = 0xffff, next = 16;
    while (live & (live - 1)) {
        u32 pair[2];
        for (u32 k = 0; k < 2; k++) {
            u32 least = 32;
            for (u32 i = 0; i < next; i++)
                if (live >> i & 1 && (least == 32 || weight[i] < weight[least])) least = i;
            pair[k] = least;
            live &= ~(1u << least);
        }
        weight[next] = weight[pair[0]] + weight[pair[1]];
        parent[pair[0]] = parent[pair[1]] = (u16)next;
        live |= 1u << next++;
    }
    for (int i = (int)next - 2; i >= 0; i--) depth[i] = (u8)(depth[parent[i]] + 1);
    u32 codes[16], code = 0;
    for (u32 length = 1; length < 16; length++, code <<= 1)
        for (u32 i = 0; i < 16; i++)
            if (depth[i] == length) codes[i] = code++;
    u64 stream = 0;
    u32 bits = 0;
    u8 *p = out;
    for (u32 i = 0; i < n; i++) {
        u32 symbol = in[i] & in[i + 1] & 15;
        stream = stream << depth[symbol] | codes[symbol], bits += depth[symbol];
        while (bits >= 8) bits -= 8, *p++ = (u8)(stream >> bits);
    }
    return (u64)(p - out) << 8 | bits | arg << 32;
}

KERNEL k_burrows_wheeler(PARAMS) {
    UNUSED;
    enum { SIZE = 24 };
    u8 text[SIZE], order[SIZE], last[SIZE];
    for (u32 i = 0; i < SIZE; i++) text[i] = (u8)SAMPLE[(n + i * 5) % 130], order[i] = (u8)i;
    for (u32 i = 1; i < SIZE; i++)
        for (u32 j = i; j; j--) {
            u32 a = order[j - 1], b = order[j], k = 0;
            while (k < SIZE && text[(a + k) % SIZE] == text[(b + k) % SIZE]) k++;
            if (k == SIZE || text[(a + k) % SIZE] < text[(b + k) % SIZE]) break;
            order[j - 1] = (u8)b, order[j] = (u8)a;
        }
    u8 table[128];
    for (u32 i = 0; i < 128; i++) table[i] = (u8)i;
    for (u32 i = 0; i < SIZE; i++) {
        last[i] = text[(order[i] + SIZE - 1) % SIZE];
        u32 at = 0;
        while (table[at] != last[i]) at++;
        out[i] = (u8)at;
        memmove(table + 1, table, at);
        table[0] = last[i];
    }
    return load64(out) ^ arg;
}

KERNEL k_tokenizer(PARAMS) {
    UNUSED;
    // a table-driven lexer: character classes, then a state per class
    enum { OTHER, SPACE, LETTER, DIGIT, QUOTE, DOT, CLASSES };
    static const u8 NEXT[5][CLASSES] = {
        {4, 0, 1, 2, 3, 4}, {4, 0, 1, 1, 3, 4}, {4, 0, 2, 2, 3, 2}, {3, 3, 3, 3, 0, 3}, {4, 0, 1, 2, 3, 4}};
    u32 state = 0, counts[5] = {0};
    u64 h = arg;
    for (const char *p = SAMPLE + n % 32; *p; p++) {
        u8 c = (u8)*p, class;
        switch (c) {
        case ' ': case '\t': case '\n': class = SPACE; break;
        case '0' ... '9': class = DIGIT; break;
        case 'a' ... 'z': case 'A' ... 'Z': case '_': class = LETTER; break;
        case '"': case '\'': class = QUOTE; break;
        case '.': class = DOT; break;
        default: class = OTHER;
        }
        u32 next = NEXT[state][class];
        counts[next] += next != state;
        h = h * 7 + next;
        state = next;
    }
    memcpy(out, counts, sizeof counts);
    return h;
}

KERNEL k_roman(PARAMS) {
    UNUSED;
    static const struct { u16 value; char text[3]; } STEPS[] = {
        {1000, "M"}, {900, "CM"}, {500, "D"}, {400, "CD"}, {100, "C"}, {90, "XC"}, {50, "L"},
        {40, "XL"}, {10, "X"}, {9, "IX"}, {5, "V"}, {4, "IV"}, {1, "I"}};
    u8 *p = out;
    for (u32 i = 0; i < MIN(n, 8); i++) {
        u32 v = load16(in + 2 * i) % 4000;
        for (u32 k = 0; k < COUNT(STEPS); k++)
            for (; v >= STEPS[k].value; v -= STEPS[k].value)
                for (const char *t = STEPS[k].text; *t; t++) *p++ = (u8)*t;
        *p++ = ' ';
    }
    u64 h = arg;
    for (u8 *q = out; q < p; q++) h = h * 33 + *q;
    return h;
}

KERNEL k_edit_distance(PARAMS) {
    UNUSED;
    const char *a = SAMPLE + n % 100, *b = SAMPLE + 30 + (u32)(arg % 90);
    u8 row[25];
    for (u32 j = 0; j < 25; j++) row[j] = (u8)j;
    for (u32 i = 1; i <= 20; i++) {
        u8 diagonal = row[0];
        row[0] = (u8)i;
        for (u32 j = 1; j < 25; j++) {
            u8 cost = (u8)(diagonal + (a[i] != b[j]));
            diagonal = row[j];
            u8 step = (u8)(MIN(row[j], row[j - 1]) + 1);
            row[j] = MIN(cost, step);
        }
    }
    memcpy(out, row, 25);
    return row[24];
}
