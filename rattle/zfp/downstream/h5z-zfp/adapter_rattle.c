/*
 * Thin C ABI adapter replacing 1D/2D contiguous float/double serial paths in
 * zfp_compress() and zfp_decompress() inside libzfp.so.1 with our formally
 * proved 0-axiom Rattle opt kernels (libzfp_rattle.so).
 *
 * Compatible with both ZFP_BIT_STREAM_WORD_SIZE=8 (required by H5Z-ZFP) and
 * ZFP_BIT_STREAM_WORD_SIZE=64 (default zfp). All other paths (3D/4D, int32/
 * int64, strided arrays, non-64-bit-aligned bitstream offsets, OpenMP/CUDA
 * execution, or CPUs without AVX2) fall back transparently to unmodified
 * stock zfp 1.0.1.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "zfp.h"
#include "zfp/bitstream.h"

extern size_t stock_zfp_compress(zfp_stream* zfp, const zfp_field* field);
extern size_t stock_zfp_decompress(zfp_stream* zfp, zfp_field* field);

extern size_t zfp_rattle_opt_compress_1d_f32(
    const float* input, size_t input_len,
    uint32_t minbits, uint32_t maxbits, uint32_t maxprec, int32_t minexp,
    uint8_t* out, size_t out_len);
extern size_t zfp_rattle_opt_decompress_1d_f32(
    const uint8_t* compressed, size_t compressed_len,
    uint32_t minbits, uint32_t maxbits, uint32_t maxprec, int32_t minexp,
    float* output, size_t output_len);
extern size_t zfp_rattle_opt_compress_2d_f32(
    const float* input, size_t input_len, size_t nx, size_t ny,
    uint32_t minbits, uint32_t maxbits, uint32_t maxprec, int32_t minexp,
    uint8_t* out, size_t out_len);
extern size_t zfp_rattle_opt_decompress_2d_f32(
    const uint8_t* compressed, size_t compressed_len, size_t nx, size_t ny,
    uint32_t minbits, uint32_t maxbits, uint32_t maxprec, int32_t minexp,
    float* output, size_t output_len);

extern size_t zfp_rattle_opt_compress_1d_f64(
    const double* input, size_t input_len,
    uint32_t minbits, uint32_t maxbits, uint32_t maxprec, int32_t minexp,
    uint8_t* out, size_t out_len);
extern size_t zfp_rattle_opt_decompress_1d_f64(
    const uint8_t* compressed, size_t compressed_len,
    uint32_t minbits, uint32_t maxbits, uint32_t maxprec, int32_t minexp,
    double* output, size_t output_len);
extern size_t zfp_rattle_opt_compress_2d_f64(
    const double* input, size_t input_len, size_t nx, size_t ny,
    uint32_t minbits, uint32_t maxbits, uint32_t maxprec, int32_t minexp,
    uint8_t* out, size_t out_len);
extern size_t zfp_rattle_opt_decompress_2d_f64(
    const uint8_t* compressed, size_t compressed_len, size_t nx, size_t ny,
    uint32_t minbits, uint32_t maxbits, uint32_t maxprec, int32_t minexp,
    double* output, size_t output_len);

static int g_has_avx2 = 0;

/* Thread-local padding buffer used only when decompressing a non-8-byte-aligned
 * 8-bit-word stream (so 64-bit peek57 never truncates the final 1..7 bytes). */
static __thread uint8_t* g_pad_buf = NULL;
static __thread size_t g_pad_cap = 0;

__attribute__((constructor))
static void init_cpu_caps(void) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    __builtin_cpu_init();
    g_has_avx2 = __builtin_cpu_supports("avx2") ? 1 : 0;
#else
    g_has_avx2 = 0;
#endif
}

const char* zfp_demo_variant(void) {
    return "rattle-opt";
}

static inline int can_accel_common(const zfp_stream* zfp, const zfp_field* field, uint* out_dims) {
    if (!g_has_avx2 || !zfp || !field || !field->data || !zfp->stream)
        return 0;
    if (zfp->exec.policy != zfp_exec_serial)
        return 0;
    if (zfp_field_stride(field, NULL))
        return 0;
    uint dims = zfp_field_dimensionality(field);
    if (dims != 1u && dims != 2u)
        return 0;
    if (field->type != zfp_type_float && field->type != zfp_type_double)
        return 0;
    bitstream_count align = stream_alignment();
    if ((align != 64u && align != 8u) || stream_stride_delta(zfp->stream) != 0)
        return 0;
    if (zfp->maxbits == 0u || zfp->minbits > zfp->maxbits ||
        zfp->maxprec == 0u || zfp->maxprec > 64u)
        return 0;
    *out_dims = dims;
    return 1;
}

size_t zfp_compress(zfp_stream* zfp, const zfp_field* field) {
    uint dims = 0;
    if (!can_accel_common(zfp, field, &dims))
        return stock_zfp_compress(zfp, field);

    bitstream_offset wtell = stream_wtell(zfp->stream);
    if ((wtell & 63u) != 0u)
        return stock_zfp_compress(zfp, field);

    size_t byte_off = (size_t)(wtell >> 3);
    size_t cap = stream_capacity(zfp->stream);
    size_t max_sz = zfp_stream_maximum_size(zfp, field);
    if (byte_off > cap || cap < max_sz)
        return stock_zfp_compress(zfp, field);

    uint8_t* out_ptr = (uint8_t*)stream_data(zfp->stream) + byte_off;
    size_t out_len = cap - byte_off;
    size_t written = 0;

    if (dims == 1u) {
        if (field->type == zfp_type_float) {
            written = zfp_rattle_opt_compress_1d_f32(
                (const float*)field->data, field->nx,
                zfp->minbits, zfp->maxbits, zfp->maxprec, zfp->minexp,
                out_ptr, out_len);
        } else {
            written = zfp_rattle_opt_compress_1d_f64(
                (const double*)field->data, field->nx,
                zfp->minbits, zfp->maxbits, zfp->maxprec, zfp->minexp,
                out_ptr, out_len);
        }
    } else {
        size_t total = field->nx * field->ny;
        if (field->type == zfp_type_float) {
            written = zfp_rattle_opt_compress_2d_f32(
                (const float*)field->data, total, field->nx, field->ny,
                zfp->minbits, zfp->maxbits, zfp->maxprec, zfp->minexp,
                out_ptr, out_len);
        } else {
            written = zfp_rattle_opt_compress_2d_f64(
                (const double*)field->data, total, field->nx, field->ny,
                zfp->minbits, zfp->maxbits, zfp->maxprec, zfp->minexp,
                out_ptr, out_len);
        }
    }

    /* If out_len wasn't 8-byte aligned and OptWriter filled up to out_len & ~7,
     * fall back to stock to avoid dropping any trailing 1..7 bytes. */
    if (written == 0 || ((out_len & 7u) != 0u && written >= (out_len & ~(size_t)7u)))
        return stock_zfp_compress(zfp, field);

    stream_wseek(zfp->stream, wtell + (bitstream_offset)written * 8u);
    return stream_size(zfp->stream);
}

size_t zfp_decompress(zfp_stream* zfp, zfp_field* field) {
    uint dims = 0;
    if (!can_accel_common(zfp, field, &dims))
        return stock_zfp_decompress(zfp, field);

    bitstream_offset rtell = stream_rtell(zfp->stream);
    if ((rtell & 63u) != 0u)
        return stock_zfp_decompress(zfp, field);

    size_t byte_off = (size_t)(rtell >> 3);
    size_t cap = stream_capacity(zfp->stream);
    if (byte_off >= cap)
        return stock_zfp_decompress(zfp, field);

    const uint8_t* in_ptr = (const uint8_t*)stream_data(zfp->stream) + byte_off;
    size_t in_len = cap - byte_off;
    size_t feed_len = in_len;

    if ((in_len & 7u) != 0u) {
        size_t padded = (in_len + 7u) & ~(size_t)7u;
        if (padded > g_pad_cap) {
            uint8_t* nb = (uint8_t*)realloc(g_pad_buf, padded);
            if (!nb)
                return stock_zfp_decompress(zfp, field);
            g_pad_buf = nb;
            g_pad_cap = padded;
        }
        memcpy(g_pad_buf, in_ptr, in_len);
        memset(g_pad_buf + in_len, 0, padded - in_len);
        in_ptr = g_pad_buf;
        feed_len = padded;
    }

    size_t consumed = 0;
    if (dims == 1u) {
        if (field->type == zfp_type_float) {
            consumed = zfp_rattle_opt_decompress_1d_f32(
                in_ptr, feed_len,
                zfp->minbits, zfp->maxbits, zfp->maxprec, zfp->minexp,
                (float*)field->data, field->nx);
        } else {
            consumed = zfp_rattle_opt_decompress_1d_f64(
                in_ptr, feed_len,
                zfp->minbits, zfp->maxbits, zfp->maxprec, zfp->minexp,
                (double*)field->data, field->nx);
        }
    } else {
        size_t total = field->nx * field->ny;
        if (field->type == zfp_type_float) {
            consumed = zfp_rattle_opt_decompress_2d_f32(
                in_ptr, feed_len, field->nx, field->ny,
                zfp->minbits, zfp->maxbits, zfp->maxprec, zfp->minexp,
                (float*)field->data, total);
        } else {
            consumed = zfp_rattle_opt_decompress_2d_f64(
                in_ptr, feed_len, field->nx, field->ny,
                zfp->minbits, zfp->maxbits, zfp->maxprec, zfp->minexp,
                (double*)field->data, total);
        }
    }

    size_t adv = consumed <= in_len ? consumed : in_len;
    stream_rseek(zfp->stream, rtell + (bitstream_offset)adv * 8u);
    return stream_size(zfp->stream);
}
