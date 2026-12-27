// Control flow, calling conventions, data structures, sorting and searching, atomics.
#include "compiled.h"

KERNEL k_dense_switch(PARAMS) {
    UNUSED;
    // jump tables, bit tests of case sets, and comparisons in a tree
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 100); i++) {
        u32 v = in[i];
        switch (v % 13) {
        case 0: h += v; break;
        case 1: h ^= h << 3; break;
        case 2: h -= v * 7;  // fall through
        case 3: h *= 9; break;
        case 4: h = rotl64(h, v); break;
        case 5: if (h & 1) continue; h >>= 1; break;
        case 6: h += in[v]; break;
        case 7: h ^= ~0ull / (v + 1); break;
        case 8: h = h * h; break;
        case 9: h += h >> 32; break;
        case 10: h = (u32)h; break;
        default: h++;
        }
        switch (v & 31) {
        case 1: case 4: case 9: case 16: case 25: h += 1000; break;
        case 2: case 3: case 5: case 7: case 11: case 13: case 17: h ^= 77; break;
        }
        switch ((u32)h & 0xffff) {
        case 5: h = 1; break;
        case 300: h = 2; break;
        case 70 ... 200: h += 3; break;
        case 9999: h = 4; break;
        case 40000 ... 65000: h -= 5; break;
        }
    }
    return h;
}

KERNEL k_threaded_code(PARAMS) {
    UNUSED;
    // an interpreter with a computed goto after each operation
    static const void *const OPERATIONS[] = {&&push, &&add, &&subtract, &&multiply, &&swap, &&duplicate, &&jump, &&stop};
    u8 code[48];
    for (u32 i = 0; i < sizeof code; i++) code[i] = in[i + n % 32] % 7;
    code[sizeof code - 1] = 7;
    i64 stack[64] = {1, 2, (i64)(arg & 0xffff)};
    u32 at = 0, top = 2, fuel = 200;
#define DISPATCH                                                                                   \
    do {                                                                                           \
        if (!--fuel || top < 2 || top > 60) goto stop;                                             \
        goto *OPERATIONS[code[at++]];                                                              \
    } while (0)
    DISPATCH;
push: stack[++top] = in[at] + 3; DISPATCH;
add: stack[top - 1] = (i64)((u64)stack[top - 1] + (u64)stack[top]), top--; DISPATCH;
subtract: stack[top - 1] = (i64)((u64)stack[top - 1] - (u64)stack[top]), top--; DISPATCH;
multiply: stack[top - 1] = (i64)((u64)stack[top - 1] * (u64)stack[top]), top--; DISPATCH;
swap: {
    i64 t = stack[top];
    stack[top] = stack[top - 1], stack[top - 1] = t;
    DISPATCH;
}
duplicate: stack[top + 1] = stack[top], top++; DISPATCH;
jump: if (stack[top] & 1) at = (at + 5) % (sizeof code - 1); DISPATCH;
stop:
    return (u64)stack[top] ^ (u64)top << 48 ^ (u64)fuel << 56;
}

static NOINLINE u32 is_odd(u32 n);
static NOINLINE u32 is_even(u32 n) { return n ? is_odd(n - 1) : 1; }
static NOINLINE u32 is_odd(u32 n) { return n ? is_even(n - 1) : 0; }
static NOINLINE u32 ackermann(u32 m, u32 n) {
    return !m ? n + 1 : !n ? ackermann(m - 1, 1) : ackermann(m - 1, ackermann(m, n - 1));
}
static NOINLINE void hanoi(u32 n, u8 from, u8 to, u8 via, u8 **log) {
    if (!n) return;
    hanoi(n - 1, from, via, to, log);
    *(*log)++ = (u8)(from << 4 | to);
    hanoi(n - 1, via, to, from, log);
}
static NOINLINE u64 fibonacci(u32 n) { return n < 2 ? n : fibonacci(n - 1) + fibonacci(n - 2); }

KERNEL k_recursions(PARAMS) {
    UNUSED;
    u8 *log = out;
    hanoi(5, 1, 3, 2, &log);
    return is_even(n % 64) | (u64)ackermann(2, (u32)(arg % 5)) << 8 | fibonacci(8 + n % 4) << 20 |
           (u64)(log - out) << 40;
}

static u32 queens(u32 all, u32 columns, u32 left, u32 right) {
    if (columns == all) return 1;
    u32 count = 0;
    for (u32 free = all & ~(columns | left | right); free; free &= free - 1) {
        u32 bit = free & -free;
        count += queens(all, columns | bit, (left | bit) << 1, (right | bit) >> 1);
    }
    return count;
}
KERNEL k_queens(PARAMS) {
    UNUSED;
    return queens((1u << (4 + n % 3)) - 1, 0, 0, 0) + arg;
}

static u64 op_add(u64 a, u64 b) { return a + b; }
static u64 op_xor(u64 a, u64 b) { return a ^ b; }
static u64 op_scale(u64 a, u64 b) { return a * (b | 1); }
static u64 op_shift(u64 a, u64 b) { return a >> (b & 7); }
typedef u64 (*operation)(u64, u64);
KERNEL k_function_pointers(PARAMS) {
    UNUSED;
    static const operation TABLE[4] = {op_add, op_xor, op_scale, op_shift};
    operation local[4];
    for (u32 i = 0; i < 4; i++) local[i] = TABLE[(i + arg) & 3];
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 60); i++) h = local[in[i] & 3](h, TABLE[in[i] >> 6](in[i + 1], i));
    return h;
}

// Arguments past the registers, narrow ones, structures by value and as results.
struct two { u64 a, b; };
struct mixed { u32 a; u16 b; u8 c; };
struct large { u64 v[5]; };
struct bytes { u8 b[3]; };
static NOINLINE struct two make_two(u64 a, u32 b) { return (struct two){a ^ b, a + b}; }
static NOINLINE struct mixed make_mixed(struct two t, u8 c) {
    return (struct mixed){(u32)t.a, (u16)t.b, c};
}
static NOINLINE struct large make_large(struct mixed m, struct bytes b, u64 x) {
    return (struct large){{m.a, m.b + x, (u64)m.c * b.b[0], b.b[1], b.b[2]}};
}
static NOINLINE u64 many(u8 a, i16 b, u32 c, u64 d, i8 e, u16 f, u64 g, i32 h, struct large l, u8 i, struct two t) {
    return a + (u64)b * 3 + c * 5ull + d * 7 + (u64)e * 11 + f * 13ull + g * 17 + (u64)h * 19 + l.v[0] + l.v[3] * 23 +
           i * 29ull + t.a - t.b;
}
KERNEL k_calling_conventions(PARAMS) {
    UNUSED;
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 12); i++) {
        struct two t = make_two(h, in[i]);
        struct mixed m = make_mixed(t, in[i + 1]);
        struct bytes b;
        memcpy(&b, in + i, 3);
        struct large l = make_large(m, b, h);
        h = mix(h, many(in[i], (i16)load16(in + i), load32(in + i), h, (i8)in[i + 2], load16(in + i + 3), t.b,
                        (i32)load32(in + i + 4), l, in[i + 5], t));
    }
    return h;
}

static NOINLINE u64 sum_of(u32 count, ...) {
    __builtin_va_list list;
    __builtin_va_start(list, count);
    u64 sum = 0;
    for (u32 i = 0; i < count; i++) sum = sum * 3 + (i & 1 ? __builtin_va_arg(list, u64) : __builtin_va_arg(list, u32));
    __builtin_va_end(list);
    return sum;
}
KERNEL k_variadic(PARAMS) {
    UNUSED;
    return sum_of(3, 1u, arg, n) + sum_of(9, 1u, 2ull, 3u, arg, 5u, 6ull, n, 8ull, 9u) + sum_of(0);
}

static NOINLINE void fill(u8 *p, u32 n, u8 v) {
    for (u32 i = 0; i < n; i++) p[i] = (u8)(v + i * 3);
}
KERNEL k_dynamic_stack(PARAMS) {
    UNUSED;
    u64 h = arg;
    for (u32 i = 1; i < 5; i++) {
        u32 size = in[i] + i;
        u8 local[size];
        fill(local, size, (u8)n);
        u64 *aligned = __builtin_alloca_with_align(64, 512);
        for (u32 k = 0; k < 8; k++) aligned[k] = load64(in + 8 * k) + local[k % size];
        h = mix(h, aligned[i] + local[size - 1] + ((uptr)aligned & 63));
    }
    return h;
}

KERNEL k_coroutine(PARAMS) {
    UNUSED;
    // a generator that keeps its place in a switch
    struct { u32 state, i, j; } c = {0};
    u64 h = arg;
    for (u32 step = 0; step < MIN(n, 60); step++) {
        u32 value = 0;
        switch (c.state) {
        case 0:
            for (c.i = 1;; c.i++) {
                for (c.j = 0; c.j < c.i; c.j++) {
                    if (in[c.i ^ c.j] & 1) {
                        value = c.i * c.j, c.state = 1;
                        goto yielded;
                    }
        case 1:
                    if (c.j % 3 == 2) {
                        value = c.i + 100, c.state = 2;
                        goto yielded;
                    }
        case 2:;
                }
                value = 7, c.state = 3;
                goto yielded;
        case 3:;
            }
        }
    yielded:
        h = mix(h, value);
    }
    return h;
}

static NOINLINE int by_value(const void *a, const void *b) {
    i32 x = (i32)load32(a), y = (i32)load32(b);
    return (x > y) - (x < y);
}
static NOINLINE int by_low_byte(const void *a, const void *b) { return *(const u8 *)a - *(const u8 *)b; }
static void sift(u8 *base, u32 root, u32 count, u32 size, int (*compare)(const void *, const void *)) {
    for (u32 child; (child = 2 * root + 1) < count; root = child) {
        if (child + 1 < count && compare(base + child * size, base + (child + 1) * size) < 0) child++;
        if (compare(base + root * size, base + child * size) >= 0) return;
        for (u32 i = 0; i < size; i++) {
            u8 t = base[root * size + i];
            base[root * size + i] = base[child * size + i], base[child * size + i] = t;
        }
    }
}
static NOINLINE void generic_sort(void *base, u32 count, u32 size, int (*compare)(const void *, const void *)) {
    for (u32 i = count / 2; i--;) sift(base, i, count, size, compare);
    for (u32 end = count; end-- > 1;) {
        u8 *p = base;
        for (u32 i = 0; i < size; i++) {
            u8 t = p[i];
            p[i] = p[end * size + i], p[end * size + i] = t;
        }
        sift(base, 0, end, size, compare);
    }
}
KERNEL k_sort_heap(PARAMS) {
    UNUSED;
    n = MIN(n, 24);
    memcpy(out, in, n * 4);
    generic_sort(out, n, 4, by_value);
    u64 h = arg;
    for (u32 i = 0; i < n; i++) h = mix(h, load32(out + 4 * i));
    generic_sort(out, n, 4, by_low_byte);
    for (u32 i = 0; i < n; i++) h += out[4 * i] * (u64)i;
    // equal keys may come in any order in a heap sort, but it is the same heap sort everywhere
    return h;
}

#define SORTS(name, T)                                                                             \
    KERNEL name(PARAMS) {                                                                          \
        UNUSED;                                                                                    \
        T a[40], b[40];                                                                            \
        n = MIN(n, 40);                                                                            \
        memcpy(a, in + (u32)(arg % 64) * sizeof(T), n * sizeof(T));                                \
        memcpy(b, a, n * sizeof(T));                                                               \
        for (u32 gap = 13; gap; gap /= 3) /* Shell's */                                            \
            for (u32 i = gap; i < n; i++) {                                                        \
                T v = a[i];                                                                        \
                u32 j = i;                                                                         \
                for (; j >= gap && a[j - gap] > v; j -= gap) a[j] = a[j - gap];                    \
                a[j] = v;                                                                          \
            }                                                                                      \
        for (u32 p = 1; p < n; p *= 2) /* Batcher's network, without branches */                   \
            for (u32 k = p; k; k /= 2)                                                             \
                for (u32 j = k % p; j + k < n; j += 2 * k)                                         \
                    for (u32 i = 0; i < MIN(k, n - j - k); i++)                                    \
                        if ((i + j) / (p * 2) == (i + j + k) / (p * 2)) {                          \
                            T x = b[i + j], y = b[i + j + k];                                      \
                            b[i + j] = x < y ? x : y, b[i + j + k] = x < y ? y : x;                \
                        }                                                                          \
        u32 wrong = 0;                                                                             \
        for (u32 i = 0; i < n; i++) wrong += a[i] != b[i];                                         \
        u32 low = 0, high = n; /* lower bound */                                                   \
        T key = (T)load64(in + 600);                                                               \
        while (low < high) {                                                                       \
            u32 middle = low + (high - low) / 2;                                                   \
            if (a[middle] < key) low = middle + 1;                                                 \
            else high = middle;                                                                    \
        }                                                                                          \
        memcpy(out, a, n * sizeof(T));                                                             \
        return (u64)wrong << 32 | low;                                                             \
    }
SORTS(k_sort_i8, i8)
SORTS(k_sort_u16, u16)
SORTS(k_sort_i32, i32)
SORTS(k_sort_u32, u32)
SORTS(k_sort_i64, i64)
SORTS(k_sort_u64, u64)

struct node { struct node *left, *right; u32 key, priority; };
static struct node *insert(struct node *root, struct node *new) {
    if (!root) return new;
    if (new->key < root->key) {
        root->left = insert(root->left, new);
        if (root->left->priority > root->priority) {
            struct node *l = root->left;
            root->left = l->right, l->right = root;
            return l;
        }
    } else {
        root->right = insert(root->right, new);
        if (root->right->priority > root->priority) {
            struct node *r = root->right;
            root->right = r->left, r->left = root;
            return r;
        }
    }
    return root;
}
static u64 walk(const struct node *root, u32 depth, u64 h) {
    if (!root) return h;
    h = walk(root->left, depth + 1, h);
    h = mix(h, root->key + depth);
    return walk(root->right, depth + 1, h);
}
KERNEL k_treap(PARAMS) {
    UNUSED;
    struct node pool[30], *root = 0;
    for (u32 i = 0; i < MIN(n, 30); i++) {
        pool[i] = (struct node){0, 0, load32(in + 4 * i) >> 8, load32(in + 4 * i + 200)};
        root = insert(root, &pool[i]);
    }
    return walk(root, 0, arg);
}

KERNEL k_graph(PARAMS) {
    UNUSED;
    // all shortest paths, components, a breadth-first search on a grid
    enum { V = 7 };
    u32 distance[V][V];
    u8 group[V];
    for (u32 i = 0; i < V; i++) {
        group[i] = (u8)i;
        for (u32 j = 0; j < V; j++) distance[i][j] = i == j ? 0 : in[i * V + j] > 100 ? 100000u : in[i * V + j];
    }
    for (u32 k = 0; k < V; k++)
        for (u32 i = 0; i < V; i++)
            for (u32 j = 0; j < V; j++)
                distance[i][j] = MIN(distance[i][j], distance[i][k] + distance[k][j]);
    for (u32 i = 0; i < V; i++) {
        u32 a = i, b = in[i + n % 50] % V;
        while (group[a] != a) a = group[a] = group[group[a]];
        while (group[b] != b) b = group[b];
        group[a] = (u8)b;
    }
    u16 queue[64];
    u8 steps[64];
    memset(steps, 0xff, sizeof steps);
    u32 head = 0, tail = 0;
    queue[tail++] = 0, steps[0] = 0;
    while (head < tail) {
        static const i8 MOVES[4] = {1, -1, 8, -8};
        u32 at = queue[head++];
        for (u32 d = 0; d < 4; d++) {
            i32 to = (i32)at + MOVES[d];
            if (to < 0 || to > 63 || (d < 2 && (to ^ (i32)at) & 8)) continue;
            if (steps[to] != 0xff || in[to + 64] < 60) continue;
            steps[to] = (u8)(steps[at] + 1);
            queue[tail++] = (u16)to;
        }
    }
    memcpy(out, distance, sizeof distance);
    memcpy(out + 256, group, V);
    memcpy(out + 300, steps, 64);
    return tail + arg;
}

KERNEL k_knapsack(PARAMS) {
    UNUSED;
    u16 best[64] = {0};
    for (u32 i = 0; i < MIN(n, 10); i++) {
        u32 weight = in[2 * i] % 30 + 1, value = in[2 * i + 1];
        for (u32 w = 63; w >= weight; w--) {
            u16 with = (u16)(best[w - weight] + value);
            if (with > best[w]) best[w] = with;
        }
    }
    u32 tails[32], length = 0;  // longest increasing subsequence
    for (u32 i = 0; i < 32; i++) {
        u32 v = load16(in + 2 * i), at = 0;
        while (at < length && tails[at] < v) at++;
        tails[at] = v;
        if (at == length) length++;
    }
    memcpy(out, best, sizeof best);
    return best[63] | length << 16 | arg << 32;
}

KERNEL k_life(PARAMS) {
    UNUSED;
    u8 grid[2][10][18] = {0};
    for (u32 y = 1; y < 9; y++)
        for (u32 x = 1; x < 17; x++) grid[0][y][x] = in[y * 16 + x] >> 7;
    u32 now = 0;
    for (u32 g = 0; g < 1 + n % 3; g++, now ^= 1)
        for (u32 y = 1; y < 9; y++)
            for (u32 x = 1; x < 17; x++) {
                u32 around = 0;
                for (u32 dy = 0; dy < 3; dy++)
                    for (u32 dx = 0; dx < 3; dx++) around += grid[now][y + dy - 1][x + dx - 1];
                grid[now ^ 1][y][x] = around == 3 || (around == 4 && grid[now][y][x]);
            }
    memcpy(out, grid[now], sizeof grid[now]);
    return load64(grid[now][4] + 2) + arg;
}

// i386 aligns a u64 to 4, and clang then calls a library function.
#define ATOMICS(name, T)                                                                           \
    typedef T cell_of_##name __attribute__((aligned(sizeof(T))));                                  \
    KERNEL name(PARAMS) {                                                                          \
        UNUSED;                                                                                    \
        cell_of_##name *cell = (cell_of_##name *)out;                                              \
        u64 h = 0;                                                                                 \
        T plain = (T)arg;                                                                          \
        for (u32 i = 0; i < MIN(n, 20); i++) {                                                     \
            T v = (T)load64(in + 8 * i);                                                           \
            h = mix(h, (u64)__atomic_fetch_add(cell, v, __ATOMIC_SEQ_CST));                        \
            h = mix(h, (u64)__atomic_fetch_sub(cell + 1, v, __ATOMIC_ACQ_REL));                    \
            h = mix(h, (u64)__atomic_fetch_or(cell + 2, v, __ATOMIC_RELAXED));                     \
            h = mix(h, (u64)__atomic_and_fetch(cell + 3, (T)~v, __ATOMIC_SEQ_CST));                \
            h = mix(h, (u64)__atomic_fetch_xor(cell + 4, v, __ATOMIC_SEQ_CST));                    \
            h = mix(h, (u64)__atomic_exchange_n(cell + 5, v, __ATOMIC_SEQ_CST));                   \
            __atomic_add_fetch(cell, 1, __ATOMIC_RELAXED);                                         \
            __atomic_or_fetch(cell + 1, 3, __ATOMIC_RELAXED);                                      \
            __atomic_sub_fetch(cell + 5, 1, __ATOMIC_RELAXED);                                     \
            __atomic_xor_fetch(cell + 2, (T)0x55, __ATOMIC_RELAXED);                               \
            __atomic_and_fetch(cell + 4, (T)0x7f, __ATOMIC_RELAXED);                               \
            h += (u64)(__atomic_sub_fetch(cell + 3, v, __ATOMIC_SEQ_CST) == 0);                    \
            h += (u64)((__atomic_fetch_or(cell + 3, (T)16, __ATOMIC_SEQ_CST) & 16) != 0) * 2;      \
            h += (u64)((__atomic_fetch_and(cell + 2, (T)~(T)4, __ATOMIC_SEQ_CST) & 4) != 0) * 4;   \
            T expected = i & 1 ? __atomic_load_n(cell, __ATOMIC_ACQUIRE) : (T)5;                   \
            h += (u64)__atomic_compare_exchange_n(cell, &expected, (T)(v * 3), 0, __ATOMIC_SEQ_CST, __ATOMIC_RELAXED); \
            h = mix(h, (u64)expected);                                                             \
            h = mix(h, (u64)__atomic_fetch_nand(cell + 1, v, __ATOMIC_SEQ_CST));                   \
            __atomic_store_n(cell + 6, (T)(v ^ plain), __ATOMIC_SEQ_CST);                          \
            __atomic_thread_fence(__ATOMIC_SEQ_CST);                                               \
        }                                                                                          \
        return h;                                                                                  \
    }
#ifdef __GCC_HAVE_SYNC_COMPARE_AND_SWAP_4
ATOMICS(k_atomic_u8, u8)
ATOMICS(k_atomic_u16, u16)
ATOMICS(k_atomic_u32, u32)
#ifdef __GCC_HAVE_SYNC_COMPARE_AND_SWAP_8
ATOMICS(k_atomic_u64, u64)
#endif
#endif

#ifdef __GCC_HAVE_SYNC_COMPARE_AND_SWAP_16
KERNEL k_atomic_u128(PARAMS) {
    UNUSED;
    u128 *cell = (u128 *)out;
    u64 h = arg;
    for (u32 i = 0; i < MIN(n, 10); i++) {
        u128 v = (u128)load64(in + 16 * i) << 64 | load64(in + 16 * i + 8);
        u128 seen = __sync_val_compare_and_swap(cell, (u128)(i & 1 ? 1 : h), v);
        h = mix(h, (u64)seen ^ (u64)(seen >> 64));
        h += __sync_bool_compare_and_swap(cell, seen, v + 1);
        h = mix(h, (u64)__sync_fetch_and_add(cell, v));
    }
    return h;
}
#endif

struct record { u64 id; u32 kind; u16 length; u8 tag[17]; u8 live; i16 delta[5]; };
KERNEL k_records(PARAMS) {
    UNUSED;
    struct record table[8], spare;
    memset(table, 0, sizeof table);
    for (u32 i = 0; i < 8; i++) {
        struct record *r = &table[i];
        r->id = load64(in + 8 * i), r->kind = in[i] & 3, r->length = load16(in + 3 * i);
        memcpy(r->tag, in + 5 * i, sizeof r->tag);
        r->live = in[i + 9] > 50;
        for (u32 k = 0; k < 5; k++) r->delta[k] = (i16)(load16(in + i + k) - r->length);
    }
    for (u32 i = 0; i < MIN(n, 30); i++) {
        u32 a = in[i] & 7, b = in[i] >> 5;
        spare = table[a];
        table[a] = table[b];
        table[b] = spare;
        if (table[a].live && table[a].kind != 2) table[a].id += table[b].length;
        table[b].delta[i % 5] = (i16)(table[b].delta[i % 5] + table[a].delta[(i + 1) % 5]);
        table[a].live ^= table[b].tag[3] & 1;
        if (!memcmp(table[a].tag, table[b].tag, 6)) table[b].kind++;
    }
    u64 h = arg;
    for (u32 i = 0; i < 8; i++) {
        struct record r = table[i];
        h = mix(h, r.id + r.kind + r.length + r.live + (u64)r.delta[2] + load64(r.tag + 9));
    }
    return h;
}

// What -fsanitize-trap, -ftrapv and __builtin_trap make of a check that never fires.
KERNEL k_guarded(PARAMS) {
    UNUSED;
    i32 table[16], sum = 0;
    for (u32 i = 0; i < 16; i++) table[i] = (i32)in[i] - 128;
    for (u32 i = 0; i < MIN(n, 40); i++) {
        i32 a = table[in[i] & 15], b = (i32)in[i + 20] + 1;
        if (b > 256) __builtin_trap();
        sum += a * b;
        sum -= a / b;
        sum = sum % 1000000 - a;
        table[i & 15] = -a;
        sum += 1 << (b & 15);
    }
    i64 wide = sum;
    for (u32 i = 0; i < MIN(n, 20); i++) wide = wide * 3 - table[i & 15] + (wide >> 40);
    return (u64)wide + arg;
}
