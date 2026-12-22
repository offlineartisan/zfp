#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <hdf5.h>
#include <linux/perf_event.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#include "zfp.h"
#include "zfp/bitstream.h"
#include "H5Zzfp_plugin.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* Linux user-space perf_event_open hardware PMU counters */
typedef struct {
    int fd_cycles;
    int fd_insts;
} PerfCtx;

static int open_perf_counter(uint64_t config) {
    struct perf_event_attr pe;
    memset(&pe, 0, sizeof(pe));
    pe.type = PERF_TYPE_HARDWARE;
    pe.size = sizeof(pe);
    pe.config = config;
    pe.disabled = 1;
    pe.exclude_kernel = 1;
    pe.exclude_hv = 1;
    return (int)syscall(SYS_perf_event_open, &pe, 0, -1, -1, 0);
}

static void perf_init(PerfCtx* p) {
    p->fd_cycles = open_perf_counter(PERF_COUNT_HW_CPU_CYCLES);
    p->fd_insts = open_perf_counter(PERF_COUNT_HW_INSTRUCTIONS);
}

static void perf_start(PerfCtx* p) {
    if (p->fd_cycles >= 0) {
        ioctl(p->fd_cycles, PERF_EVENT_IOC_RESET, 0);
        ioctl(p->fd_cycles, PERF_EVENT_IOC_ENABLE, 0);
    }
    if (p->fd_insts >= 0) {
        ioctl(p->fd_insts, PERF_EVENT_IOC_RESET, 0);
        ioctl(p->fd_insts, PERF_EVENT_IOC_ENABLE, 0);
    }
}

static void perf_stop(PerfCtx* p, uint64_t* cycles, uint64_t* insts) {
    *cycles = 0;
    *insts = 0;
    if (p->fd_cycles >= 0) {
        ioctl(p->fd_cycles, PERF_EVENT_IOC_DISABLE, 0);
        if (read(p->fd_cycles, cycles, sizeof(uint64_t)) != sizeof(uint64_t))
            *cycles = 0;
    }
    if (p->fd_insts >= 0) {
        ioctl(p->fd_insts, PERF_EVENT_IOC_DISABLE, 0);
        if (read(p->fd_insts, insts, sizeof(uint64_t)) != sizeof(uint64_t))
            *insts = 0;
    }
}

/* Workload definitions */
typedef enum {
    MODE_RATE = 1,
    MODE_PREC = 2,
    MODE_ACC  = 3,
    MODE_REV  = 5
} ZfpModeKind;

typedef struct {
    const char* id;
    int dims;
    zfp_type type;
    size_t nx, ny, nz;
    hsize_t cx, cy, cz;
    ZfpModeKind mode;
    double rate;
    unsigned int prec;
    double acc;
} Workload;

static const Workload WORKLOADS[] = {
    {"d2_f32_prec16", 2, zfp_type_float,  3600, 1800, 0,  256, 256, 0, MODE_PREC, 0.0, 16, 0.0},
    {"d2_f32_rate8",  2, zfp_type_float,  3600, 1800, 0,  256, 256, 0, MODE_RATE, 8.0, 0,  0.0},
    {"d2_f64_acc1e4", 2, zfp_type_double, 2048, 1024, 0,  256, 256, 0, MODE_ACC,  0.0, 0,  1e-4},
    {"d2_f32_rev",    2, zfp_type_float,  2048, 1024, 0,  256, 256, 0, MODE_REV,  0.0, 0,  0.0},
    {"d1_f32_rate8",  1, zfp_type_float,  4194304, 0, 0, 65536, 0, 0, MODE_RATE, 8.0, 0,  0.0},
    {"d3_f32_prec16", 3, zfp_type_float,  128, 128, 64,   32, 32, 32, MODE_PREC, 0.0, 16, 0.0},
};
static const int N_WORKLOADS = (int)(sizeof(WORKLOADS) / sizeof(WORKLOADS[0]));

typedef struct {
    void* raw;
    size_t raw_bytes;
    void* comp;
    size_t comp_cap;
    size_t comp_bytes;
    void* decomp;
} CachedWorkload;

static CachedWorkload g_cache[sizeof(WORKLOADS) / sizeof(WORKLOADS[0])];

static int find_workload(const char* id) {
    for (int i = 0; i < N_WORKLOADS; i++) {
        if (strcmp(WORKLOADS[i].id, id) == 0)
            return i;
    }
    return -1;
}

static size_t workload_elems(const Workload* w) {
    if (w->dims == 1) return w->nx;
    if (w->dims == 2) return w->nx * w->ny;
    return w->nx * w->ny * w->nz;
}

static size_t workload_elem_size(const Workload* w) {
    return (w->type == zfp_type_double) ? sizeof(double) : sizeof(float);
}

static void configure_zfp_stream(zfp_stream* zstr, const Workload* w) {
    switch (w->mode) {
        case MODE_RATE:
            zfp_stream_set_rate(zstr, w->rate, w->type, (uint)w->dims, zfp_false);
            break;
        case MODE_PREC:
            zfp_stream_set_precision(zstr, w->prec);
            break;
        case MODE_ACC:
            zfp_stream_set_accuracy(zstr, w->acc);
            break;
        case MODE_REV:
            zfp_stream_set_reversible(zstr);
            break;
    }
}

static zfp_field* make_zfp_field(void* ptr, const Workload* w) {
    if (w->dims == 1) return zfp_field_1d(ptr, w->type, w->nx);
    if (w->dims == 2) return zfp_field_2d(ptr, w->type, w->nx, w->ny);
    return zfp_field_3d(ptr, w->type, w->nx, w->ny, w->nz);
}

static void ensure_workload_data(int idx) {
    if (g_cache[idx].raw)
        return;
    const Workload* w = &WORKLOADS[idx];
    size_t n = workload_elems(w);
    size_t esz = workload_elem_size(w);
    size_t raw_bytes = n * esz;
    void* raw = malloc(raw_bytes);
    void* decomp = malloc(raw_bytes);
    if (!raw || !decomp) {
        fprintf(stderr, "OOM allocating workload %s\n", w->id);
        exit(2);
    }

    if (w->dims == 1) {
        float* a = (float*)raw;
        double inv = 1.0 / (double)w->nx;
        for (size_t i = 0; i < w->nx; i++) {
            double t = (double)i * inv;
            double v = 100.0
                + 30.0 * sin(2.0 * M_PI * 7.0 * t)
                + 7.5 * cos(2.0 * M_PI * 53.0 * t)
                + 1.25 * sin(2.0 * M_PI * 419.0 * t);
            a[i] = (float)v;
        }
    } else if (w->dims == 2) {
        double inv_x = 1.0 / (double)w->nx;
        double inv_y = 1.0 / (double)w->ny;
        for (size_t j = 0; j < w->ny; j++) {
            double y = (double)j * inv_y;
            double cy = 25.0 * cos(M_PI * (y - 0.5));
            double sy = 8.0 * sin(M_PI * y);
            for (size_t i = 0; i < w->nx; i++) {
                double x = (double)i * inv_x;
                double v = 285.0 + cy
                    + sy * sin(2.0 * M_PI * x)
                    + 2.5 * cos(6.0 * M_PI * x + 3.0 * M_PI * y)
                    + 0.4 * sin(16.0 * M_PI * x - 12.0 * M_PI * y);
                if (w->type == zfp_type_double)
                    ((double*)raw)[j * w->nx + i] = v;
                else
                    ((float*)raw)[j * w->nx + i] = (float)v;
            }
        }
    } else {
        float* a = (float*)raw;
        double inv_x = 1.0 / (double)w->nx;
        double inv_y = 1.0 / (double)w->ny;
        double inv_z = 1.0 / (double)w->nz;
        for (size_t k = 0; k < w->nz; k++) {
            double z = (double)k * inv_z;
            for (size_t j = 0; j < w->ny; j++) {
                double y = (double)j * inv_y;
                for (size_t i = 0; i < w->nx; i++) {
                    double x = (double)i * inv_x;
                    double v = 280.0
                        + 20.0 * sin(2.0 * M_PI * x) * cos(M_PI * y) * (1.0 + 0.5 * z)
                        + 3.0 * cos(4.0 * M_PI * (x + y + z));
                    a[(k * w->ny + j) * w->nx + i] = (float)v;
                }
            }
        }
    }

    zfp_field* f = make_zfp_field(raw, w);
    zfp_stream* z = zfp_stream_open(NULL);
    configure_zfp_stream(z, w);
    size_t cap = zfp_stream_maximum_size(z, f);
    if (cap < 64) cap = 64;
    void* comp = malloc(cap);
    if (!comp) exit(2);

    bitstream* b = stream_open(comp, cap);
    zfp_stream_set_bit_stream(z, b);
    zfp_stream_rewind(z);
    size_t cbytes = zfp_compress(z, f);
    zfp_field_free(f);
    zfp_stream_close(z);
    stream_close(b);

    g_cache[idx].raw = raw;
    g_cache[idx].raw_bytes = raw_bytes;
    g_cache[idx].comp = comp;
    g_cache[idx].comp_cap = cap;
    g_cache[idx].comp_bytes = cbytes;
    g_cache[idx].decomp = decomp;
}

static void build_h5z_cd_values(const Workload* w, unsigned int cd_values[6], size_t* cd_nelmts) {
    memset(cd_values, 0, sizeof(unsigned int) * 6);
    size_t n = 6;
    switch (w->mode) {
        case MODE_RATE:
            H5Pset_zfp_rate_cdata(w->rate, n, cd_values);
            break;
        case MODE_PREC:
            H5Pset_zfp_precision_cdata(w->prec, n, cd_values);
            break;
        case MODE_ACC:
            H5Pset_zfp_accuracy_cdata(w->acc, n, cd_values);
            break;
        case MODE_REV:
            H5Pset_zfp_reversible_cdata(n, cd_values);
            break;
    }
    *cd_nelmts = n;
}

/* Optional profiling hooks (present only in stock-profile build) */
typedef void (*prof_reset_fn)(void);
typedef uint64_t (*prof_u64_fn)(void);
typedef const char* (*variant_fn)(void);

static void print_info(PerfCtx* perf) {
    variant_fn vfn = (variant_fn)dlsym(RTLD_DEFAULT, "zfp_demo_variant");
    const char* variant = vfn ? vfn() : "stock";
    printf("{\"variant\":\"%s\",\"word_bits\":%zu,\"has_perf\":%s,\"maps\":[",
           variant,
           (size_t)stream_alignment(),
           (perf->fd_cycles >= 0 && perf->fd_insts >= 0) ? "true" : "false");
    FILE* fm = fopen("/proc/self/maps", "r");
    int first = 1;
    char seen[32][512];
    int nseen = 0;
    if (fm) {
        char line[1024];
        while (fgets(line, sizeof(line), fm)) {
            if (!strstr(line, "libzfp") && !strstr(line, "libh5zzfp") && !strstr(line, "libhdf5"))
                continue;
            char* p = strchr(line, '/');
            if (!p) continue;
            size_t len = strlen(p);
            while (len > 0 && (p[len - 1] == '\n' || p[len - 1] == '\r'))
                p[--len] = '\0';
            int dup = 0;
            for (int k = 0; k < nseen; k++) {
                if (strcmp(seen[k], p) == 0) { dup = 1; break; }
            }
            if (dup || nseen >= 32) continue;
            snprintf(seen[nseen++], 512, "%s", p);
            if (!first) putchar(',');
            first = 0;
            printf("\"%s\"", p);
        }
        fclose(fm);
    }
    printf("]}\n");
    fflush(stdout);
}

static void handle_gate_r(PerfCtx* perf, const char* wid, const char* op) {
    int idx = find_workload(wid);
    if (idx < 0) { printf("{\"error\":\"unknown workload\"}\n"); fflush(stdout); return; }
    ensure_workload_data(idx);
    const Workload* w = &WORKLOADS[idx];
    CachedWorkload* c = &g_cache[idx];

    zfp_stream* z = zfp_stream_open(NULL);
    configure_zfp_stream(z, w);

    uint64_t t0, t1, cyc = 0, ins = 0;
    size_t out_bytes = 0;

    if (strcmp(op, "compress") == 0) {
        zfp_field* f = make_zfp_field(c->raw, w);
        bitstream* b = stream_open(c->comp, c->comp_cap);
        zfp_stream_set_bit_stream(z, b);
        zfp_stream_rewind(z);

        perf_start(perf);
        t0 = now_ns();
        out_bytes = zfp_compress(z, f);
        t1 = now_ns();
        perf_stop(perf, &cyc, &ins);

        c->comp_bytes = out_bytes;
        zfp_field_free(f);
        stream_close(b);
    } else {
        zfp_field* f = make_zfp_field(c->decomp, w);
        bitstream* b = stream_open(c->comp, c->comp_bytes);
        zfp_stream_set_bit_stream(z, b);
        zfp_stream_rewind(z);

        perf_start(perf);
        t0 = now_ns();
        out_bytes = zfp_decompress(z, f);
        t1 = now_ns();
        perf_stop(perf, &cyc, &ins);

        zfp_field_free(f);
        stream_close(b);
    }
    zfp_stream_close(z);

    printf("{\"elapsed_ns\":%llu,\"raw_bytes\":%zu,\"comp_bytes\":%zu,\"ret_bytes\":%zu,\"cycles\":%llu,\"instructions\":%llu}\n",
           (unsigned long long)(t1 - t0), c->raw_bytes, c->comp_bytes, out_bytes,
           (unsigned long long)cyc, (unsigned long long)ins);
    fflush(stdout);
}

static void handle_dump_gate_r(const char* wid, const char* comp_path, const char* decomp_path) {
    int idx = find_workload(wid);
    if (idx < 0) { printf("{\"error\":\"unknown workload\"}\n"); fflush(stdout); return; }
    ensure_workload_data(idx);
    const Workload* w = &WORKLOADS[idx];
    CachedWorkload* c = &g_cache[idx];

    zfp_stream* z = zfp_stream_open(NULL);
    configure_zfp_stream(z, w);

    zfp_field* fc = make_zfp_field(c->raw, w);
    bitstream* bc = stream_open(c->comp, c->comp_cap);
    zfp_stream_set_bit_stream(z, bc);
    zfp_stream_rewind(z);
    size_t cbytes = zfp_compress(z, fc);
    c->comp_bytes = cbytes;
    zfp_field_free(fc);
    stream_close(bc);

    memset(c->decomp, 0, c->raw_bytes);
    zfp_field* fd = make_zfp_field(c->decomp, w);
    bitstream* bd = stream_open(c->comp, cbytes);
    zfp_stream_set_bit_stream(z, bd);
    zfp_stream_rewind(z);
    size_t dbytes = zfp_decompress(z, fd);
    zfp_field_free(fd);
    stream_close(bd);
    zfp_stream_close(z);

    FILE* f1 = fopen(comp_path, "wb");
    if (f1) { fwrite(c->comp, 1, cbytes, f1); fclose(f1); }
    FILE* f2 = fopen(decomp_path, "wb");
    if (f2) { fwrite(c->decomp, 1, c->raw_bytes, f2); fclose(f2); }

    printf("{\"comp_bytes\":%zu,\"decomp_ret\":%zu,\"raw_bytes\":%zu}\n", cbytes, dbytes, c->raw_bytes);
    fflush(stdout);
}

static void handle_create_raw_h5(const char* wid, const char* h5_path) {
    int idx = find_workload(wid);
    if (idx < 0) { printf("{\"error\":\"unknown workload\"}\n"); fflush(stdout); return; }
    ensure_workload_data(idx);
    const Workload* w = &WORKLOADS[idx];
    CachedWorkload* c = &g_cache[idx];

    hsize_t dims[3], chunks[3];
    if (w->dims == 1) {
        dims[0] = w->nx; chunks[0] = w->cx;
    } else if (w->dims == 2) {
        dims[0] = w->ny; dims[1] = w->nx;
        chunks[0] = w->cy; chunks[1] = w->cx;
    } else {
        dims[0] = w->nz; dims[1] = w->ny; dims[2] = w->nx;
        chunks[0] = w->cz; chunks[1] = w->cy; chunks[2] = w->cx;
    }

    hid_t dtype = (w->type == zfp_type_double) ? H5T_NATIVE_DOUBLE : H5T_NATIVE_FLOAT;
    hid_t fid = H5Fcreate(h5_path, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
    hid_t sid = H5Screate_simple(w->dims, dims, NULL);
    hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
    H5Pset_chunk(dcpl, w->dims, chunks);
    hid_t did = H5Dcreate2(fid, "field", dtype, sid, H5P_DEFAULT, dcpl, H5P_DEFAULT);
    herr_t st = H5Dwrite(did, dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, c->raw);
    H5Dclose(did);
    H5Pclose(dcpl);
    H5Sclose(sid);
    H5Fclose(fid);

    printf("{\"status\":%d,\"raw_bytes\":%zu}\n", (int)st, c->raw_bytes);
    fflush(stdout);
}

static void handle_gate_m_hdf5(PerfCtx* perf, const char* wid, const char* op, const char* h5_path) {
    int idx = find_workload(wid);
    if (idx < 0) { printf("{\"error\":\"unknown workload\"}\n"); fflush(stdout); return; }
    ensure_workload_data(idx);
    const Workload* w = &WORKLOADS[idx];
    CachedWorkload* c = &g_cache[idx];

    prof_reset_fn prof_reset = (prof_reset_fn)dlsym(RTLD_DEFAULT, "zfp_prof_reset");
    prof_u64_fn prof_c_ns = (prof_u64_fn)dlsym(RTLD_DEFAULT, "zfp_prof_compress_ns");
    prof_u64_fn prof_d_ns = (prof_u64_fn)dlsym(RTLD_DEFAULT, "zfp_prof_decompress_ns");
    prof_u64_fn prof_c_calls = (prof_u64_fn)dlsym(RTLD_DEFAULT, "zfp_prof_compress_calls");
    prof_u64_fn prof_d_calls = (prof_u64_fn)dlsym(RTLD_DEFAULT, "zfp_prof_decompress_calls");
    if (prof_reset) prof_reset();

    hsize_t dims[3], chunks[3];
    if (w->dims == 1) {
        dims[0] = w->nx; chunks[0] = w->cx;
    } else if (w->dims == 2) {
        dims[0] = w->ny; dims[1] = w->nx;
        chunks[0] = w->cy; chunks[1] = w->cx;
    } else {
        dims[0] = w->nz; dims[1] = w->ny; dims[2] = w->nx;
        chunks[0] = w->cz; chunks[1] = w->cy; chunks[2] = w->cx;
    }
    hid_t dtype = (w->type == zfp_type_double) ? H5T_NATIVE_DOUBLE : H5T_NATIVE_FLOAT;

    uint64_t t0, t1, cyc = 0, ins = 0;
    herr_t st = -1;

    if (strcmp(op, "write") == 0) {
        unsigned int cd_values[6];
        size_t cd_nelmts = 0;
        build_h5z_cd_values(w, cd_values, &cd_nelmts);

        perf_start(perf);
        t0 = now_ns();
        hid_t fid = H5Fcreate(h5_path, H5F_ACC_TRUNC, H5P_DEFAULT, H5P_DEFAULT);
        hid_t sid = H5Screate_simple(w->dims, dims, NULL);
        hid_t dcpl = H5Pcreate(H5P_DATASET_CREATE);
        H5Pset_chunk(dcpl, w->dims, chunks);
        H5Pset_filter(dcpl, H5Z_FILTER_ZFP, H5Z_FLAG_MANDATORY, cd_nelmts, cd_values);
        hid_t did = H5Dcreate2(fid, "field", dtype, sid, H5P_DEFAULT, dcpl, H5P_DEFAULT);
        st = H5Dwrite(did, dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, c->raw);
        H5Dclose(did);
        H5Pclose(dcpl);
        H5Sclose(sid);
        H5Fclose(fid);
        t1 = now_ns();
        perf_stop(perf, &cyc, &ins);
    } else {
        perf_start(perf);
        t0 = now_ns();
        hid_t fid = H5Fopen(h5_path, H5F_ACC_RDONLY, H5P_DEFAULT);
        hid_t did = H5Dopen2(fid, "field", H5P_DEFAULT);
        st = H5Dread(did, dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, c->decomp);
        H5Dclose(did);
        H5Fclose(fid);
        t1 = now_ns();
        perf_stop(perf, &cyc, &ins);
    }

    uint64_t p_cns = prof_c_ns ? prof_c_ns() : 0;
    uint64_t p_dns = prof_d_ns ? prof_d_ns() : 0;
    uint64_t p_cc = prof_c_calls ? prof_c_calls() : 0;
    uint64_t p_dc = prof_d_calls ? prof_d_calls() : 0;

    printf("{\"status\":%d,\"elapsed_ns\":%llu,\"raw_bytes\":%zu,\"cycles\":%llu,\"instructions\":%llu,"
           "\"prof_compress_ns\":%llu,\"prof_decompress_ns\":%llu,\"prof_compress_calls\":%llu,\"prof_decompress_calls\":%llu}\n",
           (int)st, (unsigned long long)(t1 - t0), c->raw_bytes,
           (unsigned long long)cyc, (unsigned long long)ins,
           (unsigned long long)p_cns, (unsigned long long)p_dns,
           (unsigned long long)p_cc, (unsigned long long)p_dc);
    fflush(stdout);
}

static void handle_dump_h5_dataset(const char* wid, const char* h5_path, const char* out_bin_path) {
    int idx = find_workload(wid);
    if (idx < 0) { printf("{\"error\":\"unknown workload\"}\n"); fflush(stdout); return; }
    ensure_workload_data(idx);
    const Workload* w = &WORKLOADS[idx];
    CachedWorkload* c = &g_cache[idx];

    hid_t dtype = (w->type == zfp_type_double) ? H5T_NATIVE_DOUBLE : H5T_NATIVE_FLOAT;
    memset(c->decomp, 0, c->raw_bytes);
    hid_t fid = H5Fopen(h5_path, H5F_ACC_RDONLY, H5P_DEFAULT);
    hid_t did = H5Dopen2(fid, "field", H5P_DEFAULT);
    herr_t st = H5Dread(did, dtype, H5S_ALL, H5S_ALL, H5P_DEFAULT, c->decomp);
    H5Dclose(did);
    H5Fclose(fid);

    FILE* f = fopen(out_bin_path, "wb");
    if (f) { fwrite(c->decomp, 1, c->raw_bytes, f); fclose(f); }
    printf("{\"status\":%d,\"raw_bytes\":%zu}\n", (int)st, c->raw_bytes);
    fflush(stdout);
}

int main(void) {
    PerfCtx perf;
    perf_init(&perf);

    char line[2048];
    while (fgets(line, sizeof(line), stdin)) {
        char cmd[64], a1[512], a2[512], a3[512];
        cmd[0] = a1[0] = a2[0] = a3[0] = '\0';
        int n = sscanf(line, "%63s %511s %511s %511s", cmd, a1, a2, a3);
        if (n <= 0) continue;
        if (strcmp(cmd, "quit") == 0) {
            break;
        } else if (strcmp(cmd, "info") == 0) {
            print_info(&perf);
        } else if (strcmp(cmd, "gate_r") == 0 && n >= 3) {
            handle_gate_r(&perf, a1, a2);
        } else if (strcmp(cmd, "dump_gate_r") == 0 && n >= 4) {
            handle_dump_gate_r(a1, a2, a3);
        } else if (strcmp(cmd, "create_raw_h5") == 0 && n >= 3) {
            handle_create_raw_h5(a1, a2);
        } else if (strcmp(cmd, "gate_m_hdf5") == 0 && n >= 4) {
            handle_gate_m_hdf5(&perf, a1, a2, a3);
        } else if (strcmp(cmd, "dump_h5_dataset") == 0 && n >= 4) {
            handle_dump_h5_dataset(a1, a2, a3);
        } else {
            printf("{\"error\":\"bad command\"}\n");
            fflush(stdout);
        }
    }
    return 0;
}
