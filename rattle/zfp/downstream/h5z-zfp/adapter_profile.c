/*
 * Gate-P profiling shim wrapping stock libzfp.so.1 zfp_compress/zfp_decompress
 * to measure exact kernel wall-time share f inside unmodified H5Z-ZFP / h5repack.
 * Used ONLY during Gate P profiling; never loaded during Gate M A/B timing.
 */

#define _GNU_SOURCE
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include "zfp.h"

extern size_t stock_zfp_compress(zfp_stream* zfp, const zfp_field* field);
extern size_t stock_zfp_decompress(zfp_stream* zfp, zfp_field* field);

static _Atomic uint64_t g_compress_ns = 0;
static _Atomic uint64_t g_decompress_ns = 0;
static _Atomic uint64_t g_compress_calls = 0;
static _Atomic uint64_t g_decompress_calls = 0;

static inline uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

const char* zfp_demo_variant(void) {
    return "stock-profile";
}

void zfp_prof_reset(void) {
    g_compress_ns = 0;
    g_decompress_ns = 0;
    g_compress_calls = 0;
    g_decompress_calls = 0;
}

uint64_t zfp_prof_compress_ns(void) { return g_compress_ns; }
uint64_t zfp_prof_decompress_ns(void) { return g_decompress_ns; }
uint64_t zfp_prof_compress_calls(void) { return g_compress_calls; }
uint64_t zfp_prof_decompress_calls(void) { return g_decompress_calls; }

__attribute__((destructor))
static void dump_profile_if_requested(void) {
    const char* path = getenv("ZFP_PROFILE_OUT");
    if (!path || !path[0])
        return;
    FILE* f = fopen(path, "w");
    if (!f)
        return;
    fprintf(f, "{\"compress_ns\":%llu,\"decompress_ns\":%llu,\"compress_calls\":%llu,\"decompress_calls\":%llu}\n",
            (unsigned long long)g_compress_ns,
            (unsigned long long)g_decompress_ns,
            (unsigned long long)g_compress_calls,
            (unsigned long long)g_decompress_calls);
    fclose(f);
}

size_t zfp_compress(zfp_stream* zfp, const zfp_field* field) {
    uint64_t t0 = now_ns();
    size_t r = stock_zfp_compress(zfp, field);
    g_compress_ns += now_ns() - t0;
    g_compress_calls += 1;
    return r;
}

size_t zfp_decompress(zfp_stream* zfp, zfp_field* field) {
    uint64_t t0 = now_ns();
    size_t r = stock_zfp_decompress(zfp, field);
    g_decompress_ns += now_ns() - t0;
    g_decompress_calls += 1;
    return r;
}
