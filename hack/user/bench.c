/* Rows of bench.py that need no busybox: one kernel of work each, chosen by name. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

/* xorshift64: the same sequence on every host */
static unsigned long state = 88172645463325252UL;

static unsigned long next_random(void) {
    state ^= state << 13;
    state ^= state >> 7;
    state ^= state << 17;
    return state;
}

struct node {
    struct node *left, *right;
    unsigned long key;
    char padding[40];
};

static long tree(void) {
    enum { NODES = 200000, LOOKUPS = 600000 };
    struct node *pool = calloc(NODES, sizeof *pool), *root = 0;
    long sum = 0;
    for (int i = 0; i < NODES; i++) {
        unsigned long key = next_random();
        struct node **at = &root;
        while (*at) at = key < (*at)->key ? &(*at)->left : &(*at)->right;
        *at = &pool[i];
        pool[i].key = key;
    }
    for (int i = 0; i < LOOKUPS; i++) {
        unsigned long key = next_random();
        for (struct node *at = root; at; at = key < at->key ? at->left : at->right) sum += at->key;
    }
    return sum;
}

static long matrix(void) {
    enum { SIZE = 160, ROUNDS = 24 };
    static double a[SIZE][SIZE], b[SIZE][SIZE], product[SIZE][SIZE];
    for (int i = 0; i < SIZE; i++)
        for (int j = 0; j < SIZE; j++) a[i][j] = i + j, b[i][j] = i - j;
    for (int round = 0; round < ROUNDS; round++)
        for (int i = 0; i < SIZE; i++)
            for (int j = 0; j < SIZE; j++) {
                double sum = 0;
                for (int k = 0; k < SIZE; k++) sum += a[i][k] * b[k][j];
                product[i][j] += sum;
            }
    return product[3][4];
}

static long integer(void) {
    enum { WORDS = 4096 };
    static unsigned words[WORDS];
    long sum = 0;
    for (int j = 0; j < 400; j++) {
        for (int i = 0; i < WORDS; i++) words[i] = i * j;
        for (int k = 0; k < 60; k++)
            for (int i = 1; i < WORDS - 1; i++) {
                words[i] = (words[i - 1] ^ (words[i + 1] >> 3)) + words[i] * 7;
                if (words[i] & 1) sum += words[i];
            }
    }
    return sum;
}

__attribute__((noinline)) static long calls(int n) {
    return n < 2 ? n : calls(n - 1) + calls(n - 2);
}

static long getppid_loop(void) {
    long succeeded = 0;
    for (int i = 0; i < 1000000; i++) succeeded += syscall(SYS_getppid) >= 0;
    return succeeded;
}

/* What a shell does all day: a new process that becomes `program` and exits. */
static long spawn(char *program) {
    enum { CHILDREN = 200 };
    long succeeded = 0;
    for (int i = 0; i < CHILDREN; i++) {
        int status = -1;
        pid_t child = fork();
        if (child == 0) {
            char *arguments[] = {program, "true", 0};
            execve(program, arguments, environ);
            _exit(127);
        }
        if (child > 0 && waitpid(child, &status, 0) == child) succeeded += status == 0;
    }
    return succeeded;
}

/* Two processes that take turns, so a context switch each way per round. */
static long ping_pong(void) {
    enum { ROUNDS = 50000 };
    int there[2], back[2];
    char byte = 0;
    long rounds = 0;
    if (pipe(there) || pipe(back)) return -1;
    if (fork() == 0) {
        close(there[1]);
        while (read(there[0], &byte, 1) == 1 && write(back[1], &byte, 1) == 1) {}
        _exit(0);
    }
    for (int i = 0; i < ROUNDS; i++)
        rounds += write(there[1], &byte, 1) == 1 && read(back[0], &byte, 1) == 1;
    close(there[1]);
    wait(0);
    return rounds;
}

int main(int count, char **arguments) {
    const char *row = count > 1 ? arguments[1] : "";
    long result;
    if (!strcmp(row, "tree")) result = tree();
    else if (!strcmp(row, "matrix")) result = matrix();
    else if (!strcmp(row, "integer")) result = integer();
    else if (!strcmp(row, "calls")) result = calls(38);
    else if (!strcmp(row, "getppid")) result = getppid_loop();
    else if (!strcmp(row, "spawn") && count > 2) result = spawn(arguments[2]);
    else if (!strcmp(row, "ping-pong")) result = ping_pong();
    else return 2;
    printf("%ld\n", result);
    return 0;
}
