#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <pthread.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static pthread_once_t once = PTHREAD_ONCE_INIT;
static FILE * (*next_fopen)(const char *, const char *);
static size_t (*next_fwrite)(const void *, size_t, size_t, FILE *);
static int (*next_fclose)(FILE *);
static _Atomic(FILE *) trace_file;
static atomic_int trace_seen;
static uint64_t trace_offset;
static int event_fd = -1;

static void resolve(void) {
    *(void **) &next_fopen = dlsym(RTLD_NEXT, "fopen");
    *(void **) &next_fwrite = dlsym(RTLD_NEXT, "fwrite");
    *(void **) &next_fclose = dlsym(RTLD_NEXT, "fclose");
    if (!next_fopen || !next_fwrite || !next_fclose) _exit(125);
}

FILE * fopen(const char * path, const char * mode) {
    pthread_once(&once, resolve);
    FILE * file = next_fopen(path, mode);
    const char * wanted = getenv("LLAMA_MOE_CACHE_TRACE");
    if (file && wanted && strcmp(path, wanted) == 0) {
        if (atomic_exchange_explicit(&trace_seen, 1, memory_order_acq_rel)) _exit(124); /* refuse ambiguous multi-context traces */
        if (setvbuf(file, NULL, _IONBF, 0) != 0) _exit(123);
        const char * events = getenv("QW_CACHE_EVENTS");
        if (!events || (event_fd = open(events, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600)) < 0) _exit(122);
        atomic_store_explicit(&trace_file, file, memory_order_release);
    }
    return file;
}

size_t fwrite(const void * data, size_t size, size_t count, FILE * file) {
    pthread_once(&once, resolve);
    if (file != atomic_load_explicit(&trace_file, memory_order_acquire)) return next_fwrite(data, size, count, file);
    flockfile(file);
    if (size == sizeof(int32_t) && count == 3) {
        struct timespec time;
        clock_gettime(CLOCK_MONOTONIC, &time);
        const uint64_t event[2] = {(uint64_t) time.tv_sec * 1000000000ULL + time.tv_nsec, trace_offset};
        if (write(event_fd, event, sizeof event) != sizeof event) _exit(121);
    }
    const size_t done = next_fwrite(data, size, count, file);
    trace_offset += done * size;
    if (done != count) _exit(120);
    funlockfile(file);
    return done;
}

int fclose(FILE * file) {
    pthread_once(&once, resolve);
    if (file == atomic_load_explicit(&trace_file, memory_order_acquire)) {
        atomic_store_explicit(&trace_file, NULL, memory_order_release);
        if (event_fd >= 0) { close(event_fd); event_fd = -1; }
    }
    return next_fclose(file);
}

__attribute__((destructor)) static void finish(void) {
    if (event_fd >= 0) close(event_fd);
}
