// Runs litmus tests on the host's processors and counts the outcomes; litmus.py drives it. Each
// thread is pinned to a processor of its own and runs litmus_driver.S over an array of independent
// instances of the test; which processor is which thread, the instances' delays and the array's
// place change from batch to batch.
//
// Input on stdin: u32 driver length, the driver's code; then per test until EOF:
//   u32 threads, u32 bytes per instance, u32 initial bytes, u32 instances per batch, u32 batches,
//   the initial memory, u32 code length and code per thread.
// Output per test: u32 outcomes, then per outcome u64 count, 64 bytes of results per thread, and
// the instance's final memory.
#define _GNU_SOURCE
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#define MAX_THREADS 4
#define MAX_INSTANCES 4096
#define RESULT_BYTES 64
#define MEMORY_BYTES (16u << 20)
#define CODE_BYTES (1u << 20)
#define BODY_BYTES 4096
#define PAGE 4096
#define LINE 64
// Batches between two changes of which processor runs which thread.
#define BATCHES_PER_PLACEMENT 32
#define TABLE_SLOTS (1u << 14)

struct job {
    uint64_t body, memory, stride, instances, results, delays, barrier, threads, barrier_mask,
        barrier_target, done, pad[5];
};
_Static_assert(sizeof(struct job) == 128, "litmus_driver.S has the layout");

static struct job jobs[MAX_THREADS][2] __attribute__((aligned(128)));
static uint8_t results[MAX_THREADS][MAX_INSTANCES * RESULT_BYTES] __attribute__((aligned(PAGE)));
static uint8_t delays[MAX_THREADS][MAX_INSTANCES] __attribute__((aligned(PAGE)));
static uint32_t barrier __attribute__((aligned(128)));
static uint32_t done __attribute__((aligned(128)));
static uint32_t threads_wanted __attribute__((aligned(128)));
static pthread_barrier_t batch_start[MAX_THREADS + 1], batch_end[MAX_THREADS + 1];
static pthread_barrier_t test_start, test_end;
static uint32_t batches;
static int cpu_of[MAX_THREADS];
static uint8_t *code;
static int processors[MAX_THREADS];

static uint64_t rng = 1;
static uint64_t next(void) {
    rng += 0x9e3779b97f4a7c15ull;
    uint64_t z = rng;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static void pin(int cpu) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu, &set);
    if (sched_setaffinity(0, sizeof set, &set)) {
        perror("sched_setaffinity");
        exit(1);
    }
}

static void *worker(void *argument) {
    uint32_t me = (uintptr_t)argument;
    // On a busy host the threads otherwise spin at the barriers for one that is not running. Only
    // root may; without it the runs just take longer. A batch is a fraction of a millisecond.
    struct sched_param priority = {.sched_priority = 1};
    sched_setscheduler(0, SCHED_RR, &priority);
    for (;;) {
        pthread_barrier_wait(&test_start);
        uint32_t threads = threads_wanted, count = batches;
        if (!threads) return NULL;
        int cpu = -1;
        for (uint32_t batch = 0; me < threads && batch < count; batch++) {
            pthread_barrier_wait(&batch_start[threads]);
            if (cpu != cpu_of[me]) pin(cpu = cpu_of[me]);
            // The body uses the registers a C function must keep.
            struct job *first = jobs[me];
            __asm__ volatile("push %%rbp\n sub $128, %%rsp\n call *%1\n add $128, %%rsp\n pop %%rbp\n"
                             : "+D"(first)
                             : "a"(code)
                             : "rbx", "rcx", "rdx", "rsi", "r8", "r9", "r10", "r11", "r12", "r13",
                               "r14", "r15", "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4",
                               "xmm5", "xmm6", "xmm7", "mm0", "st");
            pthread_barrier_wait(&batch_end[threads]);
        }
        pthread_barrier_wait(&test_end);
    }
}

struct outcome {
    uint64_t count;
    uint8_t key[MAX_THREADS * RESULT_BYTES + 2 * PAGE + PAGE];
};
static struct outcome *table;
static uint32_t used[TABLE_SLOTS], used_count;

static void count_outcome(const uint8_t *key, size_t length) {
    uint64_t hash = 0xcbf29ce484222325ull;
    for (size_t i = 0; i + 8 <= length; i += 8) {
        uint64_t word;
        memcpy(&word, key + i, 8);
        hash = (hash ^ word) * 0x100000001b3ull;
        hash ^= hash >> 29;
    }
    uint32_t slot = hash % TABLE_SLOTS;
    while (table[slot].count && memcmp(table[slot].key, key, length)) slot = (slot + 1) % TABLE_SLOTS;
    if (!table[slot].count++) {
        if (used_count > TABLE_SLOTS / 2) {
            fprintf(stderr, "too many outcomes\n");
            exit(1);
        }
        used[used_count++] = slot;
        memcpy(table[slot].key, key, length);
    }
}

static int read_exact(void *buffer, size_t length) {
    return fread(buffer, 1, length, stdin) == length;
}

int main(void) {
    cpu_set_t allowed;
    sched_getaffinity(0, sizeof allowed, &allowed);
    int found = 0;
    for (int cpu = 0; cpu < CPU_SETSIZE && found < MAX_THREADS; cpu++)
        if (CPU_ISSET(cpu, &allowed)) processors[found++] = cpu;
    code = mmap(NULL, CODE_BYTES, PROT_READ | PROT_WRITE | PROT_EXEC, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    uint8_t *memory = mmap(NULL, MEMORY_BYTES, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_POPULATE, -1, 0);
    table = mmap(NULL, sizeof *table * TABLE_SLOTS, PROT_READ | PROT_WRITE,
                 MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    uint32_t driver_length;
    if (code == MAP_FAILED || memory == MAP_FAILED || table == MAP_FAILED ||
        !read_exact(&driver_length, 4) || driver_length > BODY_BYTES || !read_exact(code, driver_length))
        return 1;
    pthread_barrier_init(&test_start, NULL, MAX_THREADS + 1);
    pthread_barrier_init(&test_end, NULL, MAX_THREADS + 1);
    for (int n = 1; n <= MAX_THREADS; n++) {
        pthread_barrier_init(&batch_start[n], NULL, n + 1);
        pthread_barrier_init(&batch_end[n], NULL, n + 1);
    }
    for (uintptr_t n = 0; n < MAX_THREADS; n++) {
        pthread_t thread;
        if (pthread_create(&thread, NULL, worker, (void *)n)) return 1;
    }

    static uint8_t initial[3 * PAGE], key[sizeof table->key];
    uint32_t header[5];
    while (read_exact(header, sizeof header)) {
        uint32_t threads = header[0], stride = header[1], bytes = header[2], instances = header[3];
        if (!threads || threads > (uint32_t)found || bytes > sizeof initial || bytes > stride ||
            instances > MAX_INSTANCES || (uint64_t)stride * instances + PAGE > MEMORY_BYTES ||
            !read_exact(initial, bytes)) {
            fprintf(stderr, "a test this host cannot run (%u threads)\n", threads);
            return 2;
        }
        for (uint32_t n = 0; n < threads; n++) {
            uint32_t length;
            if (!read_exact(&length, 4) || length > BODY_BYTES ||
                !read_exact(code + (n + 1) * BODY_BYTES, length))
                return 2;
        }
        __builtin___clear_cache((char *)code, (char *)code + CODE_BYTES);
        size_t key_bytes = threads * RESULT_BYTES + bytes;
        batches = header[4];
        threads_wanted = threads;
        pthread_barrier_wait(&test_start);
        for (uint32_t batch = 0; batch < batches; batch++) {
            // A stride that is not a whole number of pages may start at any line.
            uint8_t *base = memory + (stride % PAGE ? next() % (PAGE / LINE / 2) * 2 * LINE : 0);
            for (uint32_t i = 0; i < instances; i++) memcpy(base + (size_t)i * stride, initial, bytes);
            if (batch % BATCHES_PER_PLACEMENT == 0) {
                for (int n = found - 1; n > 0; n--) {
                    int other = next() % (n + 1), swapped = processors[n];
                    processors[n] = processors[other];
                    processors[other] = swapped;
                }
                memcpy(cpu_of, processors, sizeof cpu_of);
            }
            // From lockstep to far apart; a barrier before each instance or before every 64th.
            static const uint32_t SPREADS[] = {1, 1, 8, 32, 128};
            static const uint32_t MASKS[] = {0, 3, 63};
            uint32_t spread = SPREADS[next() % 5], mask = MASKS[next() % 3];
            barrier = done = 0;
            for (uint32_t n = 0; n < threads; n++) {
                for (uint32_t i = 0; i < instances; i++) delays[n][i] = next() % spread;
                jobs[n][0] = (struct job){
                    .body = (uint64_t)(code + (n + 1) * BODY_BYTES), .memory = (uint64_t)base,
                    .stride = stride, .instances = instances, .results = (uint64_t)results[n],
                    .delays = (uint64_t)delays[n], .barrier = (uint64_t)&barrier, .threads = threads,
                    .barrier_mask = mask, .barrier_target = threads};
                jobs[n][1] = (struct job){.done = (uint64_t)&done, .threads = threads};
            }
            pthread_barrier_wait(&batch_start[threads]);
            pthread_barrier_wait(&batch_end[threads]);
            for (uint32_t i = 0; i < instances; i++) {
                for (uint32_t n = 0; n < threads; n++)
                    memcpy(key + n * RESULT_BYTES, results[n] + i * RESULT_BYTES, RESULT_BYTES);
                memcpy(key + threads * RESULT_BYTES, base + (size_t)i * stride, bytes);
                count_outcome(key, key_bytes);
            }
        }
        pthread_barrier_wait(&test_end);
        fwrite(&used_count, 4, 1, stdout);
        for (uint32_t n = 0; n < used_count; n++) {
            struct outcome *outcome = &table[used[n]];
            fwrite(&outcome->count, 8, 1, stdout);
            fwrite(outcome->key, 1, key_bytes, stdout);
            outcome->count = 0;
        }
        fflush(stdout);
        used_count = 0;
    }
    threads_wanted = 0;
    pthread_barrier_wait(&test_start);
    return 0;
}
