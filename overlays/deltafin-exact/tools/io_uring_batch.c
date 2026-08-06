#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <time.h>
#include <unistd.h>

struct k3_ring {
    int fd;
    struct io_uring_params p;
    void *sq_ring;
    size_t sq_ring_sz;
    void *cq_ring;
    size_t cq_ring_sz;
    struct io_uring_sqe *sqes;
    size_t sqes_sz;
    unsigned *sq_head;
    unsigned *sq_tail;
    unsigned *sq_mask;
    unsigned *sq_entries;
    unsigned *sq_flags;
    unsigned *sq_dropped;
    unsigned *sq_array;
    unsigned *cq_head;
    unsigned *cq_tail;
    unsigned *cq_mask;
    unsigned *cq_entries;
    unsigned *cq_overflow;
    struct io_uring_cqe *cqes;
};

struct k3_batch {
    struct k3_ring ring;
    int count;
    size_t span;
    int *fds;
    unsigned char *states;
    int *results;
    uint64_t started_ns;
    uint64_t first_ready_ns;
    uint64_t all_ready_ns;
    int completed;
};

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static void set_error(char *error, size_t cap, const char *stage, int code) {
    if (!error || cap == 0) return;
    snprintf(error, cap, "%s: %s (%d)", stage, strerror(code), code);
}

static int sys_setup(unsigned entries, struct io_uring_params *p) {
    return (int)syscall(__NR_io_uring_setup, entries, p);
}

static int sys_enter(int fd, unsigned submit, unsigned wait, unsigned flags) {
    return (int)syscall(__NR_io_uring_enter, fd, submit, wait, flags, NULL, 0);
}

static int sys_register(int fd, unsigned opcode, const void *arg,
                        unsigned count) {
    return (int)syscall(__NR_io_uring_register, fd, opcode, arg, count);
}

static void ring_close(struct k3_ring *r) {
    if (r->sqes && r->sqes != MAP_FAILED) munmap(r->sqes, r->sqes_sz);
    if (r->cq_ring && r->cq_ring != MAP_FAILED &&
        r->cq_ring != r->sq_ring) munmap(r->cq_ring, r->cq_ring_sz);
    if (r->sq_ring && r->sq_ring != MAP_FAILED)
        munmap(r->sq_ring, r->sq_ring_sz);
    if (r->fd >= 0) close(r->fd);
    memset(r, 0, sizeof(*r));
    r->fd = -1;
}

static int ring_init(struct k3_ring *r, unsigned entries,
                     char *error, size_t cap) {
    memset(r, 0, sizeof(*r));
    r->fd = -1;
    r->fd = sys_setup(entries, &r->p);
    if (r->fd < 0) {
        set_error(error, cap, "io_uring_setup", errno);
        return -1;
    }
    r->sq_ring_sz = r->p.sq_off.array +
                    r->p.sq_entries * sizeof(unsigned);
    r->cq_ring_sz = r->p.cq_off.cqes +
                    r->p.cq_entries * sizeof(struct io_uring_cqe);
    if (r->p.features & IORING_FEAT_SINGLE_MMAP) {
        size_t shared = r->sq_ring_sz > r->cq_ring_sz
                      ? r->sq_ring_sz : r->cq_ring_sz;
        r->sq_ring_sz = r->cq_ring_sz = shared;
    }
    r->sq_ring = mmap(NULL, r->sq_ring_sz, PROT_READ | PROT_WRITE,
                      MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_SQ_RING);
    if (r->sq_ring == MAP_FAILED) {
        set_error(error, cap, "mmap_sq_ring", errno);
        ring_close(r);
        return -1;
    }
    if (r->p.features & IORING_FEAT_SINGLE_MMAP) {
        r->cq_ring = r->sq_ring;
    } else {
        r->cq_ring = mmap(NULL, r->cq_ring_sz, PROT_READ | PROT_WRITE,
                          MAP_SHARED | MAP_POPULATE, r->fd,
                          IORING_OFF_CQ_RING);
        if (r->cq_ring == MAP_FAILED) {
            set_error(error, cap, "mmap_cq_ring", errno);
            ring_close(r);
            return -1;
        }
    }
    r->sqes_sz = r->p.sq_entries * sizeof(struct io_uring_sqe);
    r->sqes = mmap(NULL, r->sqes_sz, PROT_READ | PROT_WRITE,
                   MAP_SHARED | MAP_POPULATE, r->fd, IORING_OFF_SQES);
    if (r->sqes == MAP_FAILED) {
        set_error(error, cap, "mmap_sqes", errno);
        ring_close(r);
        return -1;
    }
    char *sq = r->sq_ring;
    char *cq = r->cq_ring;
    r->sq_head = (unsigned *)(sq + r->p.sq_off.head);
    r->sq_tail = (unsigned *)(sq + r->p.sq_off.tail);
    r->sq_mask = (unsigned *)(sq + r->p.sq_off.ring_mask);
    r->sq_entries = (unsigned *)(sq + r->p.sq_off.ring_entries);
    r->sq_flags = (unsigned *)(sq + r->p.sq_off.flags);
    r->sq_dropped = (unsigned *)(sq + r->p.sq_off.dropped);
    r->sq_array = (unsigned *)(sq + r->p.sq_off.array);
    r->cq_head = (unsigned *)(cq + r->p.cq_off.head);
    r->cq_tail = (unsigned *)(cq + r->p.cq_off.tail);
    r->cq_mask = (unsigned *)(cq + r->p.cq_off.ring_mask);
    r->cq_entries = (unsigned *)(cq + r->p.cq_off.ring_entries);
    r->cq_overflow = (unsigned *)(cq + r->p.cq_off.overflow);
    r->cqes = (struct io_uring_cqe *)(cq + r->p.cq_off.cqes);
    return 0;
}

static int drain_one(struct k3_batch *b, char *error, size_t cap) {
    struct k3_ring *r = &b->ring;
    for (;;) {
        unsigned head = atomic_load_explicit(
            (_Atomic unsigned *)r->cq_head, memory_order_acquire);
        unsigned tail = atomic_load_explicit(
            (_Atomic unsigned *)r->cq_tail, memory_order_acquire);
        if (head != tail) {
            struct io_uring_cqe *cqe = &r->cqes[head & *r->cq_mask];
            unsigned index = (unsigned)cqe->user_data;
            int result = cqe->res;
            atomic_store_explicit(
                (_Atomic unsigned *)r->cq_head, head + 1,
                memory_order_release);
            if (index >= (unsigned)b->count) {
                set_error(error, cap, "invalid_cqe_user_data", EPROTO);
                return -1;
            }
            if (!b->states[index]) {
                b->states[index] = 1;
                b->results[index] = result;
                b->completed++;
                uint64_t elapsed = now_ns() - b->started_ns;
                if (!b->first_ready_ns) b->first_ready_ns = elapsed;
                if (b->completed == b->count) b->all_ready_ns = elapsed;
            }
            if (result != (int)b->span) {
                int code = result < 0 ? -result : EIO;
                set_error(error, cap, "io_uring_read", code);
                return -1;
            }
            return 0;
        }
        int rc = sys_enter(r->fd, 0, 1, IORING_ENTER_GETEVENTS);
        if (rc < 0 && errno != EINTR) {
            set_error(error, cap, "io_uring_enter_wait", errno);
            return -1;
        }
    }
}

void *k3_uring_submit(const char *const *paths, void *const *buffers,
                      int count, size_t span, int direct,
                      char *error, size_t cap) {
    if (!paths || !buffers || count <= 0 || count > 64 || span == 0 ||
        (direct != 0 && direct != 1)) {
        set_error(error, cap, "invalid_argument", EINVAL);
        return NULL;
    }
    struct k3_batch *b = calloc(1, sizeof(*b));
    if (!b) {
        set_error(error, cap, "calloc_batch", ENOMEM);
        return NULL;
    }
    b->ring.fd = -1;
    b->count = count;
    b->span = span;
    b->fds = malloc((size_t)count * sizeof(*b->fds));
    b->states = calloc((size_t)count, 1);
    b->results = calloc((size_t)count, sizeof(*b->results));
    struct iovec *iov = calloc((size_t)count, sizeof(*iov));
    if (!b->fds || !b->states || !b->results || !iov) {
        set_error(error, cap, "calloc_batch_fields", ENOMEM);
        goto fail;
    }
    for (int i = 0; i < count; i++) b->fds[i] = -1;
    if (ring_init(&b->ring, (unsigned)count, error, cap) < 0) goto fail;
    int flags = O_RDONLY | O_CLOEXEC | O_NOFOLLOW | (direct ? O_DIRECT : 0);
    for (int i = 0; i < count; i++) {
        b->fds[i] = open(paths[i], flags);
        if (b->fds[i] < 0) {
            set_error(error, cap, "open_expert", errno);
            goto fail;
        }
        iov[i].iov_base = buffers[i];
        iov[i].iov_len = span;
    }
    if (sys_register(b->ring.fd, IORING_REGISTER_BUFFERS,
                     iov, (unsigned)count) < 0) {
        set_error(error, cap, "register_buffers", errno);
        goto fail;
    }
    if (sys_register(b->ring.fd, IORING_REGISTER_FILES,
                     b->fds, (unsigned)count) < 0) {
        set_error(error, cap, "register_files", errno);
        goto fail;
    }
    unsigned tail = atomic_load_explicit(
        (_Atomic unsigned *)b->ring.sq_tail, memory_order_relaxed);
    for (int i = 0; i < count; i++) {
        unsigned pos = tail + (unsigned)i;
        unsigned index = pos & *b->ring.sq_mask;
        struct io_uring_sqe *sqe = &b->ring.sqes[index];
        memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = IORING_OP_READ_FIXED;
        sqe->flags = IOSQE_FIXED_FILE;
        sqe->fd = i;
        sqe->off = 0;
        sqe->addr = (uint64_t)(uintptr_t)buffers[i];
        sqe->len = (unsigned)span;
        sqe->buf_index = (unsigned short)i;
        sqe->user_data = (uint64_t)i;
        b->ring.sq_array[index] = index;
    }
    atomic_store_explicit((_Atomic unsigned *)b->ring.sq_tail,
                          tail + (unsigned)count, memory_order_release);
    b->started_ns = now_ns();
    int submitted = sys_enter(b->ring.fd, (unsigned)count, 0, 0);
    if (submitted != count) {
        int code = submitted < 0 ? errno : EIO;
        set_error(error, cap, "io_uring_submit", code);
        goto fail;
    }
    free(iov);
    return b;

fail:
    free(iov);
    if (b) {
        ring_close(&b->ring);
        if (b->fds) {
            for (int i = 0; i < count; i++)
                if (b->fds[i] >= 0) close(b->fds[i]);
        }
        free(b->fds);
        free(b->states);
        free(b->results);
        free(b);
    }
    return NULL;
}

int k3_uring_wait_index(void *opaque, int index, char *error, size_t cap) {
    struct k3_batch *b = opaque;
    if (!b || index < 0 || index >= b->count) {
        set_error(error, cap, "invalid_wait_index", EINVAL);
        return -1;
    }
    while (!b->states[index]) {
        if (drain_one(b, error, cap) < 0) return -1;
    }
    if (b->results[index] != (int)b->span) {
        int code = b->results[index] < 0 ? -b->results[index] : EIO;
        set_error(error, cap, "wait_index_result", code);
        return -1;
    }
    return 0;
}

int k3_uring_completed(void *opaque) {
    struct k3_batch *b = opaque;
    return b ? b->completed : -1;
}

uint64_t k3_uring_first_ready_ns(void *opaque) {
    struct k3_batch *b = opaque;
    return b ? b->first_ready_ns : 0;
}

uint64_t k3_uring_all_ready_ns(void *opaque) {
    struct k3_batch *b = opaque;
    return b ? b->all_ready_ns : 0;
}

int k3_uring_close(void *opaque, char *error, size_t cap) {
    struct k3_batch *b = opaque;
    if (!b) return 0;
    int ok = 1;
    while (b->completed < b->count) {
        if (drain_one(b, error, cap) < 0) {
            ok = 0;
            break;
        }
    }
    ring_close(&b->ring);
    for (int i = 0; i < b->count; i++)
        if (b->fds[i] >= 0) close(b->fds[i]);
    free(b->fds);
    free(b->states);
    free(b->results);
    free(b);
    return ok ? 0 : -1;
}

struct k3_persistent {
    struct k3_ring ring;
    int max_count;
    int count;
    size_t span;
    int *fds;
    void **buffers;
    struct iovec *iov;
    unsigned char *states;
    int *results;
    uint64_t started_ns;
    uint64_t first_ready_ns;
    uint64_t all_ready_ns;
    uint64_t submit_setup_ns;
    int completed;
    int active;
};

static int persistent_drain_one(struct k3_persistent *p,
                                char *error, size_t cap) {
    struct k3_ring *r = &p->ring;
    for (;;) {
        unsigned head = atomic_load_explicit(
            (_Atomic unsigned *)r->cq_head, memory_order_acquire);
        unsigned tail = atomic_load_explicit(
            (_Atomic unsigned *)r->cq_tail, memory_order_acquire);
        if (head != tail) {
            struct io_uring_cqe *cqe = &r->cqes[head & *r->cq_mask];
            unsigned index = (unsigned)cqe->user_data;
            int result = cqe->res;
            atomic_store_explicit(
                (_Atomic unsigned *)r->cq_head, head + 1,
                memory_order_release);
            if (index >= (unsigned)p->count) {
                set_error(error, cap, "persistent_invalid_user_data", EPROTO);
                return -1;
            }
            if (!p->states[index]) {
                p->states[index] = 1;
                p->results[index] = result;
                p->completed++;
                uint64_t elapsed = now_ns() - p->started_ns;
                if (!p->first_ready_ns) p->first_ready_ns = elapsed;
                if (p->completed == p->count) p->all_ready_ns = elapsed;
            }
            if (result != (int)p->span) {
                int code = result < 0 ? -result : EIO;
                set_error(error, cap, "persistent_read", code);
                return -1;
            }
            return 0;
        }
        int rc = sys_enter(r->fd, 0, 1, IORING_ENTER_GETEVENTS);
        if (rc < 0 && errno != EINTR) {
            set_error(error, cap, "persistent_wait", errno);
            return -1;
        }
    }
}

void *k3_uring_persistent_create(int max_count, size_t span,
                                 char *error, size_t cap) {
    if (max_count <= 0 || max_count > 64 || span == 0) {
        set_error(error, cap, "persistent_invalid_argument", EINVAL);
        return NULL;
    }
    struct k3_persistent *p = calloc(1, sizeof(*p));
    if (!p) {
        set_error(error, cap, "persistent_calloc", ENOMEM);
        return NULL;
    }
    p->ring.fd = -1;
    p->max_count = max_count;
    p->span = span;
    p->fds = malloc((size_t)max_count * sizeof(*p->fds));
    p->buffers = calloc((size_t)max_count, sizeof(*p->buffers));
    p->iov = calloc((size_t)max_count, sizeof(*p->iov));
    p->states = calloc((size_t)max_count, 1);
    p->results = calloc((size_t)max_count, sizeof(*p->results));
    if (!p->fds || !p->buffers || !p->iov || !p->states || !p->results) {
        set_error(error, cap, "persistent_calloc_fields", ENOMEM);
        goto fail;
    }
    for (int i = 0; i < max_count; i++) {
        p->fds[i] = -1;
        if (posix_memalign(&p->buffers[i], 4096, span) != 0) {
            set_error(error, cap, "persistent_posix_memalign", ENOMEM);
            goto fail;
        }
        p->iov[i].iov_base = p->buffers[i];
        p->iov[i].iov_len = span;
    }
    if (ring_init(&p->ring, (unsigned)max_count, error, cap) < 0) goto fail;
    if (sys_register(p->ring.fd, IORING_REGISTER_BUFFERS,
                     p->iov, (unsigned)max_count) < 0) {
        set_error(error, cap, "persistent_register_buffers", errno);
        goto fail;
    }
    return p;

fail:
    if (p) {
        ring_close(&p->ring);
        if (p->buffers) {
            for (int i = 0; i < max_count; i++) free(p->buffers[i]);
        }
        free(p->fds);
        free(p->buffers);
        free(p->iov);
        free(p->states);
        free(p->results);
        free(p);
    }
    return NULL;
}

void *k3_uring_persistent_buffer(void *opaque, int index) {
    struct k3_persistent *p = opaque;
    if (!p || index < 0 || index >= p->max_count) return NULL;
    return p->buffers[index];
}

int k3_uring_persistent_submit(void *opaque, const char *const *paths,
                               int count, int direct,
                               char *error, size_t cap) {
    struct k3_persistent *p = opaque;
    if (!p || !paths || count <= 0 || count > p->max_count || p->active ||
        (direct != 0 && direct != 1)) {
        set_error(error, cap, "persistent_submit_argument", EINVAL);
        return -1;
    }
    uint64_t setup_started = now_ns();
    int flags = O_RDONLY | O_CLOEXEC | O_NOFOLLOW | (direct ? O_DIRECT : 0);
    for (int i = 0; i < count; i++) {
        p->fds[i] = open(paths[i], flags);
        if (p->fds[i] < 0) {
            set_error(error, cap, "persistent_open_expert", errno);
            goto fail_files;
        }
    }
    if (sys_register(p->ring.fd, IORING_REGISTER_FILES,
                     p->fds, (unsigned)count) < 0) {
        set_error(error, cap, "persistent_register_files", errno);
        goto fail_files;
    }
    memset(p->states, 0, (size_t)p->max_count);
    memset(p->results, 0, (size_t)p->max_count * sizeof(*p->results));
    p->count = count;
    p->completed = 0;
    p->first_ready_ns = 0;
    p->all_ready_ns = 0;
    p->active = 1;
    unsigned tail = atomic_load_explicit(
        (_Atomic unsigned *)p->ring.sq_tail, memory_order_relaxed);
    for (int i = 0; i < count; i++) {
        unsigned pos = tail + (unsigned)i;
        unsigned index = pos & *p->ring.sq_mask;
        struct io_uring_sqe *sqe = &p->ring.sqes[index];
        memset(sqe, 0, sizeof(*sqe));
        sqe->opcode = IORING_OP_READ_FIXED;
        sqe->flags = IOSQE_FIXED_FILE;
        sqe->fd = i;
        sqe->off = 0;
        sqe->addr = (uint64_t)(uintptr_t)p->buffers[i];
        sqe->len = (unsigned)p->span;
        sqe->buf_index = (unsigned short)i;
        sqe->user_data = (uint64_t)i;
        p->ring.sq_array[index] = index;
    }
    atomic_store_explicit((_Atomic unsigned *)p->ring.sq_tail,
                          tail + (unsigned)count, memory_order_release);
    p->submit_setup_ns = now_ns() - setup_started;
    p->started_ns = now_ns();
    int submitted = sys_enter(p->ring.fd, (unsigned)count, 0, 0);
    if (submitted != count) {
        int code = submitted < 0 ? errno : EIO;
        set_error(error, cap, "persistent_enter_submit", code);
        p->active = 0;
        sys_register(p->ring.fd, IORING_UNREGISTER_FILES, NULL, 0);
        goto fail_files;
    }
    return 0;

fail_files:
    for (int i = 0; i < count; i++) {
        if (p->fds[i] >= 0) close(p->fds[i]);
        p->fds[i] = -1;
    }
    return -1;
}

int k3_uring_persistent_wait_index(void *opaque, int index,
                                   char *error, size_t cap) {
    struct k3_persistent *p = opaque;
    if (!p || !p->active || index < 0 || index >= p->count) {
        set_error(error, cap, "persistent_invalid_wait", EINVAL);
        return -1;
    }
    while (!p->states[index]) {
        if (persistent_drain_one(p, error, cap) < 0) return -1;
    }
    return p->results[index] == (int)p->span ? 0 : -1;
}

int k3_uring_persistent_completed(void *opaque) {
    struct k3_persistent *p = opaque;
    return p ? p->completed : -1;
}

uint64_t k3_uring_persistent_first_ready_ns(void *opaque) {
    struct k3_persistent *p = opaque;
    return p ? p->first_ready_ns : 0;
}

uint64_t k3_uring_persistent_all_ready_ns(void *opaque) {
    struct k3_persistent *p = opaque;
    return p ? p->all_ready_ns : 0;
}

uint64_t k3_uring_persistent_submit_setup_ns(void *opaque) {
    struct k3_persistent *p = opaque;
    return p ? p->submit_setup_ns : 0;
}

int k3_uring_persistent_finish(void *opaque, char *error, size_t cap) {
    struct k3_persistent *p = opaque;
    if (!p || !p->active) return 0;
    int ok = 1;
    while (p->completed < p->count) {
        if (persistent_drain_one(p, error, cap) < 0) {
            ok = 0;
            break;
        }
    }
    if (sys_register(p->ring.fd, IORING_UNREGISTER_FILES, NULL, 0) < 0) {
        if (ok) set_error(error, cap, "persistent_unregister_files", errno);
        ok = 0;
    }
    for (int i = 0; i < p->count; i++) {
        if (p->fds[i] >= 0) close(p->fds[i]);
        p->fds[i] = -1;
    }
    p->active = 0;
    return ok ? 0 : -1;
}

void k3_uring_persistent_destroy(void *opaque) {
    struct k3_persistent *p = opaque;
    if (!p) return;
    char ignored[128];
    k3_uring_persistent_finish(p, ignored, sizeof(ignored));
    ring_close(&p->ring);
    for (int i = 0; i < p->max_count; i++) free(p->buffers[i]);
    free(p->fds);
    free(p->buffers);
    free(p->iov);
    free(p->states);
    free(p->results);
    free(p);
}
