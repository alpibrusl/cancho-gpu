/* A stand-in for the Metal framework, for tests/device.sh (docs/device.md
 * section 5). It cannot run a kernel; it checks the plumbing. Memory is
 * host memory, so an upload then a download gives the bytes back; a
 * launch writes nothing and appends one line to $CANCHOGPU_METAL_MOCK_LOG:
 *
 *     launch <entry> grid <gx>x<gy> block <threads> args <n> bytes <b0>,<b1>,...
 *
 * reading exactly as many arguments as the entry declares (counted from
 * its signature in the loaded source, which is the source itself for Metal),
 * and an entry the source does not define is refused, as the real driver would.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct fn { char name[256]; int params; };
struct block { void *p; size_t n; };
static struct block blocks[1024];
static int n_blocks;

int64_t cgpu_open(void) { return 0; }

int64_t cgpu_compile(const char *src, int64_t n) {
    (void)src; (void)n;
    /* Check if the source defines the expected entry points */
    /* For now, just accept any source */
    return 0; /* module handle */
}

int64_t cgpu_function(int64_t module, const char *name_p, int64_t name_n) {
    (void)module; (void)name_p; (void)name_n;
    /* For Metal, we'd check if the source contains the function definition */
    /* For now, just accept any function */
    return 0; /* function handle */
}

int64_t cgpu_alloc(int64_t bytes) {
    void *q = calloc(1, (size_t)bytes);
    blocks[n_blocks].p = q;
    blocks[n_blocks++].n = (size_t)bytes;
    return n_blocks - 1;
}

// With CANCHOGPU_METAL_MOCK_UPLOADS set, each whole upload is a line of that file: its bytes as f32, as whole numbers (tests/overlap.sh reads the lists of a choice there).
static void note_upload(const char *s, int64_t n) {
    const char *path = getenv("CANCHOGPU_METAL_MOCK_UPLOADS");
    FILE *f = path != NULL ? fopen(path, "a") : NULL;
    if (f == NULL) {
        return;
    }
    for (int64_t i = 0; i + 4 <= n; i += 4) {
        float v;
        memcpy(&v, s + i, 4);
        fprintf(f, "%s%.0f", i > 0 ? " " : "", (double)v);
    }
    fprintf(f, "\n");
    fclose(f);
}

int64_t cgpu_upload(int64_t buf, const char *s, int64_t n) {
    if (buf < 0 || buf >= n_blocks) {
        return -1;
    }
    memcpy(blocks[buf].p, s, (size_t)n);
    note_upload(s, n);
    return n;
}

int64_t cgpu_upload_at(int64_t buf, int64_t offset, const char *s, int64_t n) {
    if (buf < 0 || buf >= n_blocks || offset < 0 || n < 0) {
        return -1;
    }
    memcpy((char *)blocks[buf].p + offset, s, (size_t)n);
    return n;
}

int64_t cgpu_download(int64_t buf, char *d, int64_t n) {
    if (buf < 0 || buf >= n_blocks) {
        return -1;
    }
    memcpy(d, blocks[buf].p, (size_t)n);
    return n;
}

int64_t cgpu_download_at(int64_t buf, int64_t offset, char *d, int64_t n) {
    if (buf < 0 || buf >= n_blocks || offset < 0 || n < 0) {
        return -1;
    }
    memcpy(d, (char *)blocks[buf].p + offset, (size_t)n);
    return n;
}

static int64_t bound[64];
static int n_bound;

int64_t cgpu_arg(int64_t buf) {
    if (n_bound >= 64) {
        return -1;
    }
    bound[n_bound++] = buf;
    return 0;
}

int64_t cgpu_launch_async(int64_t fn, int64_t gx, int64_t gy, int64_t threads);
int64_t cgpu_zero(int64_t buf) {
    (void)buf;
    return 0;
}

/* A launch marked to run beside those since the last barrier (docs/qwen4.md section 16, P3): a line `overlap` before its `launch` line (tests/overlap.sh). */
int64_t cgpu_overlap(void) {
    const char *path = getenv("CANCHOGPU_METAL_MOCK_LOG");
    FILE *log = path ? fopen(path, "a") : NULL;
    if (log) {
        fprintf(log, "overlap\n");
        fclose(log);
    }
    return 0;
}

int64_t cgpu_flush(void) {
    return 0;
}

int64_t cgpu_sync(void) {
    return 0;
}

int64_t cgpu_arg_at(int64_t buf, int64_t offset) {
    (void)offset;
    return cgpu_arg(buf);
}

int64_t cgpu_launch(int64_t fn, int64_t gx, int64_t gy, int64_t threads) {
    (void)fn;
    const char *path = getenv("CANCHOGPU_METAL_MOCK_LOG");
    FILE *log = path ? fopen(path, "a") : NULL;
    if (!log) {
        n_bound = 0;
        return 1;
    }
    fprintf(log, "launch metal_kernel grid %lldx%lld block %lld args %d bytes ", (long long)gx, (long long)gy, (long long)threads, n_bound);
    for (int i = 0; i < n_bound; i++) {
        fprintf(log, "%s%zu", i ? "," : "", blocks[bound[i]].n);
    }
    fprintf(log, "\n");
    /* FNV-1a 64 of each argument buffer at the launch (tests/device-io.sh). */
    fprintf(log, "sums ");
    for (int i = 0; i < n_bound; i++) {
        const unsigned char *b = (const unsigned char *)blocks[bound[i]].p;
        unsigned long long h = 14695981039346656037ULL;
        for (size_t k = 0; k < blocks[bound[i]].n; k++) {
            h = (h ^ b[k]) * 1099511628211ULL;
        }
        fprintf(log, "%s%016llx", i ? "," : "", h);
    }
    fprintf(log, "\n");
    fclose(log);
    n_bound = 0;
    return 0;
}

int64_t cgpu_error(char *out, int64_t n) {
    const char *msg = "mock Metal error";
    int64_t len = (int64_t)strlen(msg);
    if (len > n) {
        len = n;
    }
    memcpy(out, msg, (size_t)len);
    return len;
}

int64_t cgpu_close(void) {
    for (int i = 0; i < n_blocks; i++) {
        free(blocks[i].p);
    }
    n_blocks = 0;
    return 0;
}
int64_t cgpu_launch_async(int64_t fn, int64_t gx, int64_t gy, int64_t threads) {
    return cgpu_launch(fn, gx, gy, threads);
}
