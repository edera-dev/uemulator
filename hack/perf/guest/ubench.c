/*
 * Guest-side microbenchmarks for a Linux guest: syscalls, memcpy/memset and rep movs/stos,
 * O_DIRECT disk I/O, TCP to the host. Static, so it runs on any distro's userspace:
 *
 *   x86_64-linux-musl-gcc -O2 -static -o target/perf-guest/ubench hack/perf/guest/ubench.c
 *
 * `ubench [all|sys|mem|disk|blockdev|net|netmany|netrr|randread] [path or host]`; `net` needs `netsrv.py` on
 * the host, and `blockdev DEVICE` (disk.py runs it) overwrites the disk it is given.
 * Every line is `name value unit`, which `ab.py` collects. Times are the guest's own clock, which
 * follows the host's on the realtime clock (the default).
 */
#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/syscall.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>

static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec * 1e-9; }
static void report(const char *name, double v, const char *unit) { printf("%-24s %12.2f %s\n", name, v, unit); fflush(stdout); }

static void bench_syscall(long n) {
    double t = now();
    for (long i = 0; i < n; i++) syscall(SYS_getppid);
    report("syscall getppid", n / (now() - t), "calls/s");
    int z = open("/dev/zero", O_RDONLY), nul = open("/dev/null", O_WRONLY); char b[1];
    t = now();
    for (long i = 0; i < n / 2; i++) { read(z, b, 1); write(nul, b, 1); }
    report("syscall read+write 1B", n / (now() - t), "calls/s");
    t = now();
    for (long i = 0; i < n / 4; i++) { struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); }
    report("vdso clock_gettime", n / 4 / (now() - t), "calls/s");
}

static void __attribute__((noinline)) rep_movsb(void *d, const void *s, size_t n) { __asm__ volatile("rep movsb" : "+D"(d), "+S"(s), "+c"(n) :: "memory"); }
static void __attribute__((noinline)) rep_stosb(void *d, int c, size_t n) { __asm__ volatile("rep stosb" : "+D"(d), "+c"(n) : "a"(c) : "memory"); }

static void bench_mem(size_t size, int reps, const char *tag) {
    char *a = aligned_alloc(4096, size), *b = aligned_alloc(4096, size);
    memset(a, 1, size); memset(b, 2, size);
    char name[64]; double t;
    t = now(); for (int i = 0; i < reps; i++) { memcpy(b, a, size); __asm__ volatile("" ::: "memory"); }
    snprintf(name, sizeof name, "memcpy %s", tag); report(name, (double)size * reps / (now() - t) / 1e6, "MB/s");
    t = now(); for (int i = 0; i < reps; i++) { memset(b, i, size); __asm__ volatile("" ::: "memory"); }
    snprintf(name, sizeof name, "memset %s", tag); report(name, (double)size * reps / (now() - t) / 1e6, "MB/s");
    t = now(); for (int i = 0; i < reps; i++) rep_movsb(b, a, size);
    snprintf(name, sizeof name, "rep movsb %s", tag); report(name, (double)size * reps / (now() - t) / 1e6, "MB/s");
    t = now(); for (int i = 0; i < reps; i++) rep_stosb(b, i, size);
    snprintf(name, sizeof name, "rep stosb %s", tag); report(name, (double)size * reps / (now() - t) / 1e6, "MB/s");
    free(a); free(b);
}

static void bench_disk(const char *path, size_t total_mb) {
    size_t bs = 1 << 20; char *buf = aligned_alloc(4096, bs); memset(buf, 0x5a, bs);
    int fd = open(path, O_RDWR | O_CREAT | O_TRUNC | O_DIRECT, 0644);
    if (fd < 0) { perror("open"); return; }
    double t = now();
    for (size_t i = 0; i < total_mb; i++) if (write(fd, buf, bs) != (ssize_t)bs) { perror("write"); return; }
    fsync(fd);
    report("disk seq write 1M", total_mb / (now() - t), "MB/s");
    lseek(fd, 0, SEEK_SET); t = now();
    for (size_t i = 0; i < total_mb; i++) if (read(fd, buf, bs) != (ssize_t)bs) { perror("read"); return; }
    report("disk seq read 1M", total_mb / (now() - t), "MB/s");
    long blocks = total_mb * 256, n = 20000; unsigned s = 12345; t = now();
    for (long i = 0; i < n; i++) { s = s * 1103515245 + 12345; if (pread(fd, buf, 4096, (off_t)(s % blocks) * 4096) != 4096) { perror("pread"); return; } }
    report("disk rand read 4K", n / (now() - t), "IOPS");
    t = now();
    for (long i = 0; i < n / 4; i++) { s = s * 1103515245 + 12345; if (pwrite(fd, buf, 4096, (off_t)(s % blocks) * 4096) != 4096) { perror("pwrite"); return; } }
    report("disk rand write 4K", n / 4 / (now() - t), "IOPS");
    close(fd); unlink(path);
}

/* A whole block device without a file system, so the host side is as large a part as it gets. The
 * first pass writes blocks the image has never held, which is where a udisk image allocates. */
static void bench_blockdev(const char *path) {
    size_t bs = 1 << 20, mb = 256; char *buf = aligned_alloc(4096, bs); memset(buf, 0x5a, bs);
    int fd = open(path, O_RDWR | O_DIRECT); if (fd < 0) { perror("open"); return; }
    for (int pass = 0; pass < 2; pass++) {
        double t = now();
        for (size_t i = 0; i < mb; i++) if (pwrite(fd, buf, bs, i << 20) != (ssize_t)bs) { perror("write"); return; }
        report(pass ? "seq overwrite 1M" : "seq first write 1M", mb / (now() - t), "MB/s");
    }
    fsync(fd);
    double t = now();
    for (size_t i = 0; i < 4 * mb; i++) if (pread(fd, buf, bs, (i % mb) << 20) != (ssize_t)bs) { perror("read"); return; }
    report("seq read 1M", 4 * mb / (now() - t), "MB/s");
    long blocks = mb * 256, n = 40000; unsigned s = 12345;
    t = now();
    for (long i = 0; i < n; i++) { s = s * 1103515245 + 12345; if (pread(fd, buf, 4096, (off_t)(s / 65536 * 7 % blocks) * 4096) != 4096) { perror("pread"); return; } }
    report("rand read 4K", n / (now() - t), "IOPS");
    memset(buf, 0x5a, bs); t = now();
    for (long i = 0; i < n; i++) { s = s * 1103515245 + 12345; if (pwrite(fd, buf, 4096, (off_t)(s / 65536 * 7 % blocks) * 4096) != 4096) { perror("pwrite"); return; } }
    report("rand write 4K", n / (now() - t), "IOPS");
    memset(buf, 0, bs); t = now();
    for (size_t i = 0; i < mb; i++) if (pwrite(fd, buf, bs, (off_t)(mb + i) << 20) != (ssize_t)bs) { perror("write"); return; }
    report("seq zero write 1M", mb / (now() - t), "MB/s");
    memset(buf, 0x5a, bs); fsync(fd); t = now();
    for (long i = 0; i < 100; i++) { pwrite(fd, buf, 4096, (off_t)(2 * mb + i) << 20); fsync(fd); }
    report("fsync after a new block", 100 / (now() - t), "per_s");
    t = now();
    for (long i = 0; i < 100; i++) { pwrite(fd, buf, 4096, (off_t)(2 * mb + i) << 20); fsync(fd); }
    report("fsync after an overwrite", 100 / (now() - t), "per_s");
    close(fd);
}

/* How late a 1 ms timer's signal reaches a CPU that computes. */
static double timer_due, late_sum, late_max; static long late_count; static timer_t lateness_timer;
static void on_timer(int signal) {
    (void)signal; double late = now() - timer_due;
    late_sum += late; late_count++; if (late > late_max) late_max = late;
    timer_due += 1e-3 * (1 + timer_getoverrun(lateness_timer));
}
static void start_timer(void) {
    struct sigaction action = { .sa_handler = on_timer, .sa_flags = SA_RESTART }; sigaction(SIGALRM, &action, NULL);
    struct sigevent event = { .sigev_notify = SIGEV_SIGNAL, .sigev_signo = SIGALRM };
    timer_create(CLOCK_MONOTONIC, &event, &lateness_timer);
    struct itimerspec at = { .it_interval = { 0, 1000000 } }; clock_gettime(CLOCK_MONOTONIC, &at.it_value);
    at.it_value.tv_sec++; timer_due = at.it_value.tv_sec + at.it_value.tv_nsec * 1e-9;
    timer_settime(lateness_timer, TIMER_ABSTIME, &at, NULL);
}

/* Two CPUs read random blocks of `bs` bytes while two others compute, each pinned to its own: what
 * the readers cost the others, through whatever the emulator makes its vCPUs share. */
static void bench_shared(const char *path, size_t bs, double seconds) {
    enum { CHILDREN = 4, READERS = 2 };
    size_t span = 256 << 20; char *buf = aligned_alloc(4096, 1 << 20); memset(buf, 0x5a, 1 << 20);
    int fd = open(path, O_RDWR | O_DIRECT); if (fd < 0) { perror("open"); return; }
    for (size_t at = 0; at < span; at += 1 << 20) if (pwrite(fd, buf, 1 << 20, at) != 1 << 20) { perror("write"); return; }
    fsync(fd);
    struct { int reader; long done, timers; double late_sum, late_max; } result;
    int results[2]; if (pipe(results)) return;
    for (int i = 0; i < CHILDREN; i++) {
        if (fork()) continue;
        unsigned long cpus = 1ul << i; syscall(SYS_sched_setaffinity, 0, sizeof cpus, &cpus);
        long done = 0; unsigned s = i + 1; volatile unsigned sink;
        if (i >= READERS) start_timer();
        for (double end = now() + seconds; now() < end; done++) {
            if (i < READERS) { s = s * 1103515245 + 12345; if (pread(fd, buf, bs, (off_t)(s / 65536 * 7 % (span / bs)) * bs) != (ssize_t)bs) { perror("pread"); break; } }
            else { for (int k = 0; k < 1000000; k++) s = s * 1103515245 + 12345; sink = s; }
        }
        (void)sink; signal(SIGALRM, SIG_IGN);
        memset(&result, 0, sizeof result); result.reader = i < READERS; result.done = done;
        result.timers = late_count; result.late_sum = late_sum; result.late_max = late_max;
        write(results[1], &result, sizeof result); _exit(0);
    }
    long total[2] = { 0, 0 };
    for (int i = 0; i < CHILDREN; i++) {
        if (read(results[0], &result, sizeof result) != sizeof result) continue;
        total[result.reader] += result.done; late_sum += result.late_sum; late_count += result.timers;
        if (result.late_max > late_max) late_max = result.late_max;
    }
    while (wait(NULL) > 0) {}
    report("reads beside computing", total[1] / seconds, "IOPS");
    report("computing beside reads", total[0] / seconds, "Mloops/s");
    report("timer lateness mean", late_sum / late_count * 1e9, "ns");
    report("timer lateness max", late_max * 1e6, "us");
    close(fd);
}

static int dial(const char *ip, int port) {
    int s = socket(AF_INET, SOCK_STREAM, 0); struct sockaddr_in a = { .sin_family = AF_INET, .sin_port = htons(port) };
    inet_pton(AF_INET, ip, &a.sin_addr);
    if (connect(s, (void *)&a, sizeof a) < 0) { perror("connect"); return -1; }
    return s;
}
static void bench_net_rr(const char *ip, long n, const char *name) {
    char b[1] = { 0 }; int s = dial(ip, 5203), one = 1; if (s < 0) return;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    double t = now();
    for (long i = 0; i < n; i++) { write(s, b, 1); if (read(s, b, 1) != 1) break; }
    report(name, n / (now() - t), "trans/s"); close(s);
}
static void bench_net(const char *ip, size_t total_mb) {
    size_t bs = 256 << 10; char *buf = malloc(bs); memset(buf, 7, bs);
    int s = dial(ip, 5201); if (s < 0) return; /* host sends total_mb MiB then closes */
    char req[32]; snprintf(req, sizeof req, "%zu\n", total_mb); write(s, req, strlen(req));
    double t = now(); size_t got = 0; ssize_t r;
    while ((r = read(s, buf, bs)) > 0) got += r;
    report("net rx (host->guest)", got / (now() - t) / 1e6, "MB/s"); close(s);
    s = dial(ip, 5202); if (s < 0) return; /* host sinks, replies "ok" at EOF */
    t = now();
    for (size_t sent = 0; sent < total_mb << 20; ) { r = write(s, buf, bs); if (r <= 0) break; sent += r; }
    shutdown(s, SHUT_WR); read(s, buf, 16);
    report("net tx (guest->host)", (double)(total_mb << 20) / (now() - t) / 1e6, "MB/s"); close(s);
    bench_net_rr(ip, 2000, "net tcp rr 1B");
}

/* One child per connection, each moving `mb` MiB to (5202) or from (5201) the host. */
static void bench_net_parallel(const char *ip, int port, int streams, size_t mb, const char *name) {
    double t = now();
    for (int i = 0; i < streams; i++) {
        if (fork()) continue;
        size_t bs = 256 << 10; char *buf = malloc(bs); memset(buf, 7, bs); ssize_t r;
        int s = dial(ip, port); if (s < 0) _exit(1);
        if (port == 5201) {
            int len = snprintf(buf, bs, "%zu\n", mb); write(s, buf, len);
            size_t got = 0; while ((r = read(s, buf, bs)) > 0) got += r;
            if (got != mb << 20) printf("short stream: %zu\n", got);
        } else {
            for (size_t sent = 0; sent < mb << 20; sent += r) if ((r = write(s, buf, bs)) <= 0) _exit(1);
            shutdown(s, SHUT_WR); if (read(s, buf, 2) <= 0) printf("no answer from the sink\n");
        }
        _exit(0);
    }
    while (wait(NULL) > 0) {}
    report(name, (double)(mb << 20) * streams / (now() - t) / 1e6, "MB/s");
}
/* The same exchange alone and beside connections that do nothing: a fixed amount of work. */
static void bench_net_idle(const char *ip) {
    bench_net_rr(ip, 20000, "net tcp rr 1B, alone");
    int idle[100]; for (int i = 0; i < 100; i++) idle[i] = dial(ip, 5203);
    bench_net_rr(ip, 20000, "net tcp rr 1B, 100 idle");
    for (int i = 0; i < 100; i++) close(idle[i]);
}
static void bench_net_many(const char *ip) {
    bench_net_parallel(ip, 5201, 16, 32, "net rx, 16 connections");
    bench_net_parallel(ip, 5202, 16, 32, "net tx, 16 connections");
    long n = 500; char b[1] = { 0 }; double t = now();
    for (long i = 0; i < n; i++) { int s = dial(ip, 5203); if (s < 0) return; write(s, b, 1); read(s, b, 1); close(s); }
    report("net connect+rr+close", n / (now() - t), "conn/s");
}

int main(int argc, char **argv) {
    const char *what = argc > 1 ? argv[1] : "all";
    double w = now();
    if (!strcmp(what, "all") || !strcmp(what, "sys")) bench_syscall(2000000);
    if (!strcmp(what, "all") || !strcmp(what, "mem")) { bench_mem(4096, 200000, "4K"); bench_mem(64 << 10, 20000, "64K"); bench_mem(64 << 20, 10, "64M"); }
    if (!strcmp(what, "all") || !strcmp(what, "disk")) bench_disk(argc > 2 ? argv[2] : "/root/bench.dat", 512);
    if (!strcmp(what, "blockdev") && argc > 2) bench_blockdev(argv[2]);
    if (!strcmp(what, "shared") && argc > 4) bench_shared(argv[2], atol(argv[3]), atof(argv[4]));
    if (!strcmp(what, "randread")) {
        const char *path = argc > 2 ? argv[2] : "/root/bench.dat";
        int fd = open(path, O_RDWR | O_CREAT | O_TRUNC | O_DIRECT, 0644); char *buf = aligned_alloc(4096, 1 << 20); memset(buf, 1, 1 << 20);
        for (int i = 0; i < 256; i++) write(fd, buf, 1 << 20);
        fsync(fd); long n = 200000; unsigned s = 1; double t = now();
        for (long i = 0; i < n; i++) { s = s * 1103515245 + 12345; pread(fd, buf, 4096, (off_t)(s % 65536) * 4096); }
        report("disk rand read 4K (long)", n / (now() - t), "IOPS"); close(fd); unlink(path);
    }
    if (!strcmp(what, "all") || !strcmp(what, "net")) bench_net(argc > 2 ? argv[2] : "10.0.2.2", 256);
    if (!strcmp(what, "all") || !strcmp(what, "net") || !strcmp(what, "netmany")) bench_net_many(argc > 2 ? argv[2] : "10.0.2.2");
    if (!strcmp(what, "all") || !strcmp(what, "net") || !strcmp(what, "netrr")) bench_net_idle(argc > 2 ? argv[2] : "10.0.2.2");
    report("guest elapsed", now() - w, "s");
}
