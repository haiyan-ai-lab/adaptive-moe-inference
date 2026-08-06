#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <liburing.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static uint64_t proc_counter(const char *wanted) {
    FILE *stream = fopen("/proc/self/io", "r");
    char key[64];
    uint64_t value = 0;
    if (!stream) return 0;
    while (fscanf(stream, "%63[^:]: %" SCNu64 "\n", key, &value) == 2) {
        if (strcmp(key, wanted) == 0) {
            fclose(stream);
            return value;
        }
    }
    fclose(stream);
    return 0;
}

static int parse_ids(char *text, int *ids, int maximum) {
    int count = 0;
    char *save = NULL;
    for (char *part = strtok_r(text, ",", &save); part;
         part = strtok_r(NULL, ",", &save)) {
        if (count >= maximum) return -1;
        char *end = NULL;
        long value = strtol(part, &end, 10);
        if (!end || *end || value < 0) return -1;
        ids[count++] = (int)value;
    }
    return count;
}

static uint64_t fnv1a(void **buffers, int count, size_t span) {
    uint64_t hash = 1469598103934665603ull;
    for (int i = 0; i < count; i++) {
        const unsigned char *data = buffers[i];
        for (size_t j = 0; j < span; j++) {
            hash ^= data[j];
            hash *= 1099511628211ull;
        }
    }
    return hash;
}

int main(int argc, char **argv) {
    if (argc != 6 && argc != 7) {
        fprintf(stderr, "usage: %s PACK SPAN EIDS REPS DIRECT(0|1) [CYCLE_FILES]\n", argv[0]);
        return 2;
    }
    const char *path = argv[1];
    size_t span = strtoull(argv[2], NULL, 10);
    char *ids_text = strdup(argv[3]);
    int reps = atoi(argv[4]);
    int direct = atoi(argv[5]);
    int cycle_files = argc == 7 ? atoi(argv[6]) : 0;
    int ids[64];
    int count = parse_ids(ids_text, ids, 64);
    free(ids_text);
    if (count <= 0 || reps <= 0 || (direct != 0 && direct != 1) ||
        (cycle_files != 0 && cycle_files != 1)) return 2;

    int flags = O_RDONLY | (direct ? O_DIRECT : 0);
    int separate = strstr(path, "%d") != NULL;
    if (cycle_files && !separate) {
        fprintf(stderr, "CYCLE_FILES is only valid for separate-file layout\n");
        return 2;
    }
    int file_count = separate ? count : 1;
    int *fds = calloc((size_t)file_count, sizeof(*fds));
    if (!fds) return 1;
    for (int i = 0; i < file_count; i++) fds[i] = -1;
    struct io_uring ring;
    int rc = io_uring_queue_init((unsigned)count, &ring, 0);
    if (rc < 0) { errno = -rc; perror("io_uring_queue_init"); return 1; }
    struct iovec *iov = calloc((size_t)count, sizeof(*iov));
    void **buffers = calloc((size_t)count, sizeof(*buffers));
    if (!iov || !buffers) return 1;
    for (int i = 0; i < count; i++) {
        if (posix_memalign(&buffers[i], 4096, span) != 0) return 1;
        iov[i].iov_base = buffers[i];
        iov[i].iov_len = span;
    }
    rc = io_uring_register_buffers(&ring, iov, (unsigned)count);
    if (rc < 0) { errno = -rc; perror("register_buffers"); return 1; }
    if (!cycle_files) {
        for (int i = 0; i < file_count; i++) {
            char concrete[4096];
            if (separate) snprintf(concrete, sizeof(concrete), path, ids[i]);
            else snprintf(concrete, sizeof(concrete), "%s", path);
            fds[i] = open(concrete, flags);
            if (fds[i] < 0) { perror("open"); return 1; }
        }
        rc = io_uring_register_files(&ring, fds, (unsigned)file_count);
        if (rc < 0) { errno = -rc; perror("register_files"); return 1; }
    }

    for (int rep = 0; rep < reps; rep++) {
        uint64_t rb0 = proc_counter("read_bytes");
        uint64_t rc0 = proc_counter("syscr");
        uint64_t started = now_ns();
        if (cycle_files) {
            for (int i = 0; i < file_count; i++) {
                char concrete[4096];
                snprintf(concrete, sizeof(concrete), path, ids[i]);
                fds[i] = open(concrete, flags);
                if (fds[i] < 0) { perror("open"); return 1; }
            }
            rc = io_uring_register_files(&ring, fds, (unsigned)file_count);
            if (rc < 0) { errno = -rc; perror("register_files"); return 1; }
        }
        if (!direct) {
            for (int i = 0; i < count; i++) {
                int file_index = separate ? i : 0;
                off_t offset = separate ? 0 : (off_t)ids[i] * (off_t)span;
                posix_fadvise(fds[file_index], offset,
                              (off_t)span, POSIX_FADV_DONTNEED);
            }
        }
        if (!cycle_files) started = now_ns();
        for (int i = 0; i < count; i++) {
            struct io_uring_sqe *sqe = io_uring_get_sqe(&ring);
            if (!sqe) { fprintf(stderr, "no sqe\n"); return 1; }
            io_uring_prep_read_fixed(
                sqe, separate ? i : 0, buffers[i], (unsigned)span,
                separate ? 0 : (off_t)ids[i] * (off_t)span, i
            );
            sqe->flags |= IOSQE_FIXED_FILE;
            io_uring_sqe_set_data64(sqe, (uint64_t)i);
        }
        rc = io_uring_submit(&ring);
        if (rc != count) { fprintf(stderr, "submit=%d expected=%d\n", rc, count); return 1; }
        uint64_t first = 0;
        for (int done = 0; done < count; done++) {
            struct io_uring_cqe *cqe = NULL;
            rc = io_uring_wait_cqe(&ring, &cqe);
            if (rc < 0) { errno = -rc; perror("wait_cqe"); return 1; }
            if (cqe->res != (int)span) {
                fprintf(stderr, "read result=%d expected=%zu user=%" PRIu64 "\n",
                        cqe->res, span,
                        (uint64_t)io_uring_cqe_get_data64(cqe));
                return 1;
            }
            if (!first) first = now_ns() - started;
            io_uring_cqe_seen(&ring, cqe);
        }
        if (cycle_files) {
            io_uring_unregister_files(&ring);
            for (int i = 0; i < file_count; i++) {
                close(fds[i]);
                fds[i] = -1;
            }
        }
        uint64_t wall = now_ns() - started;
        uint64_t rb = proc_counter("read_bytes") - rb0;
        uint64_t syscr = proc_counter("syscr") - rc0;
        uint64_t hash = fnv1a(buffers, count, span);
        printf("{\"mode\":\"io_uring-fixed\",\"rep\":%d,"
               "\"direct\":%s,\"cycle_files\":%s,\"layout\":\"%s\",\"count\":%d,\"span\":%zu,"
               "\"first_ready_ns\":%" PRIu64 ",\"wall_ns\":%" PRIu64 ","
               "\"physical_read_bytes_approx\":%" PRIu64 ","
               "\"syscr\":%" PRIu64 ",\"fnv1a\":\"%016" PRIx64 "\"}\n",
               rep + 1, direct ? "true" : "false",
               cycle_files ? "true" : "false",
               separate ? "separate-files" : "packed-file", count, span,
               first, wall, rb, syscr, hash);
        fflush(stdout);
    }

    if (!cycle_files) io_uring_unregister_files(&ring);
    io_uring_unregister_buffers(&ring);
    io_uring_queue_exit(&ring);
    for (int i = 0; i < count; i++) free(buffers[i]);
    free(buffers);
    free(iov);
    for (int i = 0; i < file_count; i++) if (fds[i] >= 0) close(fds[i]);
    free(fds);
    return 0;
}
