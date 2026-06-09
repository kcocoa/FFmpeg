/*
 * Copyright (c) 2011 Roger Pau Monne <roger.pau@entel.upc.edu>
 * Copyright (c) 2011 Stefano Sabatini
 * Copyright (c) 2013 Paul B Mahol
 *
 * This file is part of FFmpeg.
 *
 * FFmpeg is free software; you can redistribute it and/or
 * modify it under the terms of the GNU Lesser General Public
 * License as published by the Free Software Foundation; either
 * version 2.1 of the License, or (at your option) any later version.
 *
 * FFmpeg is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the GNU
 * Lesser General Public License for more details.
 *
 * You should have received a copy of the GNU Lesser General Public
 * License along with FFmpeg; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA
 */

/**
 * @file
 * Calculate the PSNR between two CUDA video streams.
 */

#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "libavutil/avstring.h"
#include "libavutil/common.h"
#include "libavutil/cuda_check.h"
#include "libavutil/file_open.h"
#include "libavutil/hwcontext.h"
#include "libavutil/hwcontext_cuda_internal.h"
#include "libavutil/internal.h"
#include "libavutil/mem.h"
#include "libavutil/opt.h"
#include "libavutil/pixdesc.h"
#include "avfilter.h"
#include "drawutils.h"
#include "filters.h"
#include "framesync.h"
#include "cuda/load_helper.h"

#define BLOCKX 32
#define BLOCKY 8
#define REDUCE_THREADS 256
#define REDUCE_ITEMS_PER_THREAD 4
#define DIV_UP(a, b) (((a) + (b) - 1) / (b))
#define CHECK_CU(x) FF_CUDA_CHECK_DL(ctx, s->hwctx->internal->cuda_dl, x)

extern const unsigned char ff_vf_quality_cuda_ptx_data[];
extern const unsigned int ff_vf_quality_cuda_ptx_len;

typedef struct PSNRCUDAContext {
    const AVClass *class;
    FFFrameSync fs;

    double mse, min_mse, max_mse, mse_comp[4];
    uint64_t nb_frames;
    FILE *stats_file;
    char *stats_file_str;
    int stats_version;
    int stats_header_written;
    int stats_add_max;
    int max[4], average_max;
    int is_rgb;
    uint8_t rgba_map[4];
    char comps[4];
    int nb_components;
    int planewidth[4];
    int planeheight[4];
    double planeweight[4];
    int depth;
    int plane[4];
    int sample_step[4];
    int sample_offset[4];
    int sample_shift[4];

    AVBufferRef *device_ref;
    AVCUDADeviceContext *hwctx;
    CUmodule cu_module;
    CUfunction cu_func_uchar;
    CUfunction cu_func_ushort;
    CUfunction cu_func_reduce_u64;
    CUstream cu_stream;

    CUdeviceptr block_sums_dev[4];
    CUdeviceptr partial_sums_dev[4];
    uint64_t *partial_sums_host[4];
    size_t block_count[4];
    size_t partial_count[4];
    int block_grid_w[4];
    int block_grid_h[4];
} PSNRCUDAContext;

#define OFFSET(x) offsetof(PSNRCUDAContext, x)
#define FLAGS AV_OPT_FLAG_FILTERING_PARAM|AV_OPT_FLAG_VIDEO_PARAM

static const AVOption psnr_cuda_options[] = {
    {"stats_file", "Set file where to store per-frame difference information", OFFSET(stats_file_str), AV_OPT_TYPE_STRING, {.str=NULL}, 0, 0, FLAGS },
    {"f",          "Set file where to store per-frame difference information", OFFSET(stats_file_str), AV_OPT_TYPE_STRING, {.str=NULL}, 0, 0, FLAGS },
    {"stats_version", "Set the format version for the stats file.",            OFFSET(stats_version),  AV_OPT_TYPE_INT,    {.i64=1},    1, 2, FLAGS },
    {"output_max", "Add raw stats (max values) to the output log.",             OFFSET(stats_add_max), AV_OPT_TYPE_BOOL,   {.i64=0},    0, 1, FLAGS},
    { NULL }
};

FRAMESYNC_DEFINE_CLASS(psnr_cuda, PSNRCUDAContext, fs);

static const enum AVPixelFormat supported_sw_formats[] = {
    AV_PIX_FMT_NV12, AV_PIX_FMT_P010, AV_PIX_FMT_P016,
    AV_PIX_FMT_GRAY8, AV_PIX_FMT_GRAY9, AV_PIX_FMT_GRAY10, AV_PIX_FMT_GRAY12, AV_PIX_FMT_GRAY14, AV_PIX_FMT_GRAY16,
#define PF_NOALPHA(suf) AV_PIX_FMT_YUV420##suf,  AV_PIX_FMT_YUV422##suf,  AV_PIX_FMT_YUV444##suf
#define PF_ALPHA(suf)   AV_PIX_FMT_YUVA420##suf, AV_PIX_FMT_YUVA422##suf, AV_PIX_FMT_YUVA444##suf
#define PF(suf)         PF_NOALPHA(suf), PF_ALPHA(suf)
    PF(P), PF(P9), PF(P10), PF_NOALPHA(P12), PF_NOALPHA(P14), PF(P16),
    AV_PIX_FMT_YUV440P, AV_PIX_FMT_YUV411P, AV_PIX_FMT_YUV410P,
    AV_PIX_FMT_YUVJ411P, AV_PIX_FMT_YUVJ420P, AV_PIX_FMT_YUVJ422P,
    AV_PIX_FMT_YUVJ440P, AV_PIX_FMT_YUVJ444P,
    AV_PIX_FMT_GBRP, AV_PIX_FMT_GBRP9, AV_PIX_FMT_GBRP10,
    AV_PIX_FMT_GBRP12, AV_PIX_FMT_GBRP14, AV_PIX_FMT_GBRP16,
    AV_PIX_FMT_GBRAP, AV_PIX_FMT_GBRAP10, AV_PIX_FMT_GBRAP12, AV_PIX_FMT_GBRAP16,
    AV_PIX_FMT_NONE
};

static int format_is_supported(enum AVPixelFormat fmt)
{
    for (int i = 0; supported_sw_formats[i] != AV_PIX_FMT_NONE; i++)
        if (supported_sw_formats[i] == fmt)
            return 1;
    return 0;
}

static inline unsigned pow_2(unsigned base)
{
    return base * base;
}

static inline double get_psnr(double mse, uint64_t nb_frames, int max)
{
    return 10.0 * log10(pow_2(max) / (mse / nb_frames));
}

static void set_meta(AVDictionary **metadata, const char *key, char comp, float d)
{
    char value[128];

    snprintf(value, sizeof(value), "%f", d);
    if (comp) {
        char key2[128];

        snprintf(key2, sizeof(key2), "%s%c", key, comp);
        av_dict_set(metadata, key2, value, 0);
    } else {
        av_dict_set(metadata, key, value, 0);
    }
}

static av_cold void free_cuda_resources(AVFilterContext *ctx)
{
    PSNRCUDAContext *s = ctx->priv;

    for (int i = 0; i < FF_ARRAY_ELEMS(s->partial_sums_host); i++)
        av_freep(&s->partial_sums_host[i]);

    if (s->hwctx) {
        CudaFunctions *cu = s->hwctx->internal->cuda_dl;
        CUcontext dummy;

        CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
        for (int i = 0; i < FF_ARRAY_ELEMS(s->block_sums_dev); i++) {
            if (s->block_sums_dev[i]) {
                CHECK_CU(cu->cuMemFree(s->block_sums_dev[i]));
                s->block_sums_dev[i] = 0;
            }
            if (s->partial_sums_dev[i]) {
                CHECK_CU(cu->cuMemFree(s->partial_sums_dev[i]));
                s->partial_sums_dev[i] = 0;
            }
        }
        if (s->cu_module) {
            CHECK_CU(cu->cuModuleUnload(s->cu_module));
            s->cu_module = NULL;
        }
        CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    }

    s->hwctx = NULL;
    av_buffer_unref(&s->device_ref);
}

static av_cold int load_cuda_functions(AVFilterContext *ctx)
{
    PSNRCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    CUcontext dummy;
    int ret;

    ret = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (ret < 0)
        return ret;

    ret = ff_cuda_load_module(ctx, s->hwctx, &s->cu_module,
                              ff_vf_quality_cuda_ptx_data,
                              ff_vf_quality_cuda_ptx_len);
    if (ret < 0)
        goto fail;

    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_uchar,
                                           s->cu_module, "Psnr_uchar"));
    if (ret < 0) {
        av_log(ctx, AV_LOG_FATAL, "Failed loading Psnr_uchar\n");
        goto fail;
    }

    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_ushort,
                                           s->cu_module, "Psnr_ushort"));
    if (ret < 0) {
        av_log(ctx, AV_LOG_FATAL, "Failed loading Psnr_ushort\n");
        goto fail;
    }

    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_reduce_u64,
                                           s->cu_module, "ReduceU64"));
    if (ret < 0) {
        av_log(ctx, AV_LOG_FATAL, "Failed loading ReduceU64\n");
        goto fail;
    }

fail:
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    return ret;
}

static av_cold int alloc_cuda_buffers(AVFilterContext *ctx)
{
    PSNRCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    CUcontext dummy;
    int ret;

    ret = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (ret < 0)
        return ret;

    for (int c = 0; c < s->nb_components; c++) {
        size_t size = s->block_count[c] * sizeof(uint64_t);

        ret = CHECK_CU(cu->cuMemAlloc(&s->block_sums_dev[c], size));
        if (ret < 0)
            goto fail;

        size = s->partial_count[c] * sizeof(*s->partial_sums_host[c]);
        s->partial_sums_host[c] = av_malloc(size);
        if (!s->partial_sums_host[c]) {
            ret = AVERROR(ENOMEM);
            goto fail;
        }

        ret = CHECK_CU(cu->cuMemAlloc(&s->partial_sums_dev[c], size));
        if (ret < 0)
            goto fail;
    }

fail:
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    return ret;
}

static int launch_plane_psnr(AVFilterContext *ctx, AVFrame *master, AVFrame *ref,
                             int c)
{
    PSNRCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    const int bytes_per_sample = s->depth > 8 ? 2 : 1;
    CUfunction func = s->depth > 8 ? s->cu_func_ushort : s->cu_func_uchar;
    CUdeviceptr main_data = (CUdeviceptr)master->data[s->plane[c]];
    CUdeviceptr ref_data = (CUdeviceptr)ref->data[s->plane[c]];
    CUdeviceptr block_sums = s->block_sums_dev[c];
    CUdeviceptr partial_sums = s->partial_sums_dev[c];
    int width = s->planewidth[c];
    int height = s->planeheight[c];
    int main_stride = master->linesize[s->plane[c]] / bytes_per_sample;
    int ref_stride = ref->linesize[s->plane[c]] / bytes_per_sample;
    int sample_step = s->sample_step[c];
    int sample_offset = s->sample_offset[c];
    int sample_shift = s->sample_shift[c];
    int block_count = s->block_count[c];
    void *args[] = {
        &main_data, &ref_data, &block_sums,
        &width, &height, &main_stride, &ref_stride,
        &sample_step, &sample_offset, &sample_shift,
    };
    void *reduce_args[] = {
        &block_sums, &partial_sums, &block_count,
    };
    int ret;

    ret = CHECK_CU(cu->cuLaunchKernel(func,
                                      s->block_grid_w[c], s->block_grid_h[c], 1,
                                      BLOCKX, BLOCKY, 1,
                                      0, s->cu_stream, args, NULL));
    if (ret < 0)
        return ret;

    ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_reduce_u64,
                                      s->partial_count[c], 1, 1,
                                      REDUCE_THREADS, 1, 1,
                                      0, s->cu_stream, reduce_args, NULL));
    if (ret < 0)
        return ret;

    return CHECK_CU(cu->cuMemcpyDtoHAsync(s->partial_sums_host[c], s->partial_sums_dev[c],
                                          s->partial_count[c] * sizeof(*s->partial_sums_host[c]),
                                          s->cu_stream));
}

static int do_psnr_cuda(FFFrameSync *fs)
{
    AVFilterContext *ctx = fs->parent;
    PSNRCUDAContext *s = ctx->priv;
    AVFrame *master, *ref;
    double comp_mse[4], mse = 0.;
    uint64_t comp_sum[4] = { 0 };
    AVDictionary **metadata;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    CUcontext dummy;
    int ret, queued = 0, sync_attempted = 0;

    ret = ff_framesync_dualinput_get(fs, &master, &ref);
    if (ret < 0)
        return ret;
    if (ctx->is_disabled || !ref)
        return ff_filter_frame(ctx->outputs[0], master);
    metadata = &master->metadata;

    if (master->color_range != ref->color_range) {
        av_log(ctx, AV_LOG_WARNING, "master and reference "
               "frames use different color ranges (%s != %s)\n",
               av_color_range_name(master->color_range),
               av_color_range_name(ref->color_range));
    }

    ret = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (ret < 0)
        return ret;

    for (int c = 0; c < s->nb_components; c++) {
        ret = launch_plane_psnr(ctx, master, ref, c);
        if (ret < 0)
            goto fail;
        queued = 1;
    }

    sync_attempted = 1;
    ret = CHECK_CU(cu->cuStreamSynchronize(s->cu_stream));
    if (ret < 0)
        goto fail;

fail:
    if (ret < 0 && queued && !sync_attempted)
        CHECK_CU(cu->cuStreamSynchronize(s->cu_stream));
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    if (ret < 0)
        return ret;

    for (int c = 0; c < s->nb_components; c++) {
        for (size_t i = 0; i < s->partial_count[c]; i++)
            comp_sum[c] += s->partial_sums_host[c][i];
    }

    for (int c = 0; c < s->nb_components; c++)
        comp_mse[c] = comp_sum[c] / ((double)s->planewidth[c] * s->planeheight[c]);

    for (int c = 0; c < s->nb_components; c++)
        mse += comp_mse[c] * s->planeweight[c];

    s->min_mse = FFMIN(s->min_mse, mse);
    s->max_mse = FFMAX(s->max_mse, mse);
    s->mse += mse;

    for (int j = 0; j < s->nb_components; j++)
        s->mse_comp[j] += comp_mse[j];
    s->nb_frames++;

    for (int j = 0; j < s->nb_components; j++) {
        int c = s->is_rgb ? s->rgba_map[j] : j;

        set_meta(metadata, "lavfi.psnr.mse.", s->comps[j], comp_mse[c]);
        set_meta(metadata, "lavfi.psnr.psnr.", s->comps[j], get_psnr(comp_mse[c], 1, s->max[c]));
    }
    set_meta(metadata, "lavfi.psnr.mse_avg", 0, mse);
    set_meta(metadata, "lavfi.psnr.psnr_avg", 0, get_psnr(mse, 1, s->average_max));

    if (s->stats_file) {
        if (s->stats_version == 2 && !s->stats_header_written) {
            fprintf(s->stats_file, "psnr_log_version:2 fields:n");
            fprintf(s->stats_file, ",mse_avg");
            for (int j = 0; j < s->nb_components; j++)
                fprintf(s->stats_file, ",mse_%c", s->comps[j]);
            fprintf(s->stats_file, ",psnr_avg");
            for (int j = 0; j < s->nb_components; j++)
                fprintf(s->stats_file, ",psnr_%c", s->comps[j]);
            if (s->stats_add_max) {
                fprintf(s->stats_file, ",max_avg");
                for (int j = 0; j < s->nb_components; j++)
                    fprintf(s->stats_file, ",max_%c", s->comps[j]);
            }
            fprintf(s->stats_file, "\n");
            s->stats_header_written = 1;
        }
        fprintf(s->stats_file, "n:%"PRId64" mse_avg:%0.2f ", s->nb_frames, mse);
        for (int j = 0; j < s->nb_components; j++) {
            int c = s->is_rgb ? s->rgba_map[j] : j;
            fprintf(s->stats_file, "mse_%c:%0.2f ", s->comps[j], comp_mse[c]);
        }
        fprintf(s->stats_file, "psnr_avg:%0.2f ", get_psnr(mse, 1, s->average_max));
        for (int j = 0; j < s->nb_components; j++) {
            int c = s->is_rgb ? s->rgba_map[j] : j;
            fprintf(s->stats_file, "psnr_%c:%0.2f ", s->comps[j],
                    get_psnr(comp_mse[c], 1, s->max[c]));
        }
        if (s->stats_version == 2 && s->stats_add_max) {
            fprintf(s->stats_file, "max_avg:%d ", s->average_max);
            for (int j = 0; j < s->nb_components; j++) {
                int c = s->is_rgb ? s->rgba_map[j] : j;
                fprintf(s->stats_file, "max_%c:%d ", s->comps[j], s->max[c]);
            }
        }
        fprintf(s->stats_file, "\n");
    }

    return ff_filter_frame(ctx->outputs[0], master);
}

static av_cold int init(AVFilterContext *ctx)
{
    PSNRCUDAContext *s = ctx->priv;

    s->min_mse = +INFINITY;
    s->max_mse = -INFINITY;

    if (s->stats_file_str) {
        if (s->stats_version < 2 && s->stats_add_max) {
            av_log(ctx, AV_LOG_ERROR,
                   "stats_add_max was specified but stats_version < 2.\n");
            return AVERROR(EINVAL);
        }
        if (!strcmp(s->stats_file_str, "-")) {
            s->stats_file = stdout;
        } else {
            s->stats_file = avpriv_fopen_utf8(s->stats_file_str, "w");
            if (!s->stats_file) {
                int err = AVERROR(errno);

                av_log(ctx, AV_LOG_ERROR, "Could not open stats file %s: %s\n",
                       s->stats_file_str, av_err2str(err));
                return err;
            }
        }
    }

    s->fs.on_event = do_psnr_cuda;
    return 0;
}

static av_cold int config_input_ref(AVFilterLink *inlink)
{
    AVFilterContext *ctx = inlink->dst;

    if (ctx->inputs[0]->w != ctx->inputs[1]->w ||
        ctx->inputs[0]->h != ctx->inputs[1]->h) {
        av_log(ctx, AV_LOG_ERROR, "Width and height of input videos must be same.\n");
        return AVERROR(EINVAL);
    }

    return 0;
}

static av_cold int init_format_info(AVFilterContext *ctx, enum AVPixelFormat sw_format)
{
    const AVPixFmtDescriptor *desc = av_pix_fmt_desc_get(sw_format);
    PSNRCUDAContext *s = ctx->priv;
    double average_max;
    unsigned sum = 0;

    if (!desc)
        return AVERROR(EINVAL);

    s->nb_components = desc->nb_components;
    s->depth = desc->comp[0].depth;

    for (int c = 0; c < s->nb_components; c++) {
        int bytes_per_sample = desc->comp[c].depth > 8 ? 2 : 1;

        if (desc->comp[c].step % bytes_per_sample ||
            desc->comp[c].offset % bytes_per_sample) {
            av_log(ctx, AV_LOG_ERROR, "Unsupported component layout for %s.\n",
                   av_get_pix_fmt_name(sw_format));
            return AVERROR(ENOSYS);
        }

        s->plane[c] = desc->comp[c].plane;
        s->sample_step[c] = desc->comp[c].step / bytes_per_sample;
        s->sample_offset[c] = desc->comp[c].offset / bytes_per_sample;
        s->sample_shift[c] = desc->comp[c].shift;
    }

    s->max[0] = (1 << desc->comp[0].depth) - 1;
    s->max[1] = (1 << desc->comp[1].depth) - 1;
    s->max[2] = (1 << desc->comp[2].depth) - 1;
    s->max[3] = (1 << desc->comp[3].depth) - 1;

    s->is_rgb = ff_fill_rgba_map(s->rgba_map, sw_format) >= 0;
    s->comps[0] = s->is_rgb ? 'r' : 'y';
    s->comps[1] = s->is_rgb ? 'g' : 'u';
    s->comps[2] = s->is_rgb ? 'b' : 'v';
    s->comps[3] = 'a';

    s->planeheight[1] = s->planeheight[2] = AV_CEIL_RSHIFT(ctx->inputs[0]->h, desc->log2_chroma_h);
    s->planeheight[0] = s->planeheight[3] = ctx->inputs[0]->h;
    s->planewidth[1]  = s->planewidth[2]  = AV_CEIL_RSHIFT(ctx->inputs[0]->w, desc->log2_chroma_w);
    s->planewidth[0]  = s->planewidth[3]  = ctx->inputs[0]->w;

    for (int j = 0; j < s->nb_components; j++)
        sum += s->planeheight[j] * s->planewidth[j];

    average_max = 0.;
    for (int j = 0; j < s->nb_components; j++) {
        s->planeweight[j] = (double)s->planeheight[j] * s->planewidth[j] / sum;
        average_max += s->max[j] * s->planeweight[j];
        s->block_grid_w[j] = DIV_UP(s->planewidth[j], BLOCKX);
        s->block_grid_h[j] = DIV_UP(s->planeheight[j], BLOCKY);
        s->block_count[j] = (size_t)s->block_grid_w[j] * s->block_grid_h[j];
        s->partial_count[j] = DIV_UP(s->block_count[j],
                                     REDUCE_THREADS * REDUCE_ITEMS_PER_THREAD);
    }
    s->average_max = lrint(average_max);

    return 0;
}

static int config_output(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    PSNRCUDAContext *s = ctx->priv;
    AVFilterLink *mainlink = ctx->inputs[0];
    AVFilterLink *reflink = ctx->inputs[1];
    FilterLink *mainl = ff_filter_link(mainlink);
    FilterLink *refl = ff_filter_link(reflink);
    FilterLink *ol = ff_filter_link(outlink);
    FilterLink *il = ff_filter_link(mainlink);
    AVHWFramesContext *main_frames_ctx;
    AVHWFramesContext *ref_frames_ctx;
    AVHWDeviceContext *device_ctx;
    int ret;

    if (!mainl->hw_frames_ctx || !refl->hw_frames_ctx) {
        av_log(ctx, AV_LOG_ERROR, "CUDA hardware frames are required on both inputs.\n");
        return AVERROR(EINVAL);
    }

    main_frames_ctx = (AVHWFramesContext *)mainl->hw_frames_ctx->data;
    ref_frames_ctx  = (AVHWFramesContext *)refl->hw_frames_ctx->data;

    if (main_frames_ctx->device_ctx != ref_frames_ctx->device_ctx) {
        av_log(ctx, AV_LOG_ERROR, "Both inputs must use the same CUDA device.\n");
        return AVERROR(EINVAL);
    }

    if (main_frames_ctx->sw_format != ref_frames_ctx->sw_format) {
        av_log(ctx, AV_LOG_ERROR, "Input CUDA frame sw_formats must match (%s != %s).\n",
               av_get_pix_fmt_name(main_frames_ctx->sw_format),
               av_get_pix_fmt_name(ref_frames_ctx->sw_format));
        return AVERROR(EINVAL);
    }

    if (!format_is_supported(main_frames_ctx->sw_format)) {
        av_log(ctx, AV_LOG_ERROR, "Unsupported CUDA frame sw_format: %s\n",
               av_get_pix_fmt_name(main_frames_ctx->sw_format));
        return AVERROR(ENOSYS);
    }

    s->device_ref = av_buffer_ref(main_frames_ctx->device_ref);
    if (!s->device_ref)
        return AVERROR(ENOMEM);
    device_ctx = (AVHWDeviceContext *)s->device_ref->data;
    s->hwctx = device_ctx->hwctx;
    s->cu_stream = s->hwctx->stream;

    ret = init_format_info(ctx, main_frames_ctx->sw_format);
    if (ret < 0)
        return ret;

    ret = load_cuda_functions(ctx);
    if (ret < 0)
        return ret;

    ret = alloc_cuda_buffers(ctx);
    if (ret < 0)
        return ret;

    ret = ff_framesync_init_dualinput(&s->fs, ctx);
    if (ret < 0)
        return ret;

    outlink->w = mainlink->w;
    outlink->h = mainlink->h;
    outlink->time_base = mainlink->time_base;
    outlink->sample_aspect_ratio = mainlink->sample_aspect_ratio;
    ol->frame_rate = il->frame_rate;
    ol->hw_frames_ctx = av_buffer_ref(mainl->hw_frames_ctx);
    if (!ol->hw_frames_ctx)
        return AVERROR(ENOMEM);

    ret = ff_framesync_configure(&s->fs);
    if (ret < 0)
        return ret;

    outlink->time_base = s->fs.time_base;

    if (av_cmp_q(mainlink->time_base, outlink->time_base) ||
        av_cmp_q(reflink->time_base, outlink->time_base))
        av_log(ctx, AV_LOG_WARNING, "not matching timebases found between first input: %d/%d and second input %d/%d, results may be incorrect!\n",
               mainlink->time_base.num, mainlink->time_base.den,
               reflink->time_base.num, reflink->time_base.den);

    return 0;
}

static int activate(AVFilterContext *ctx)
{
    PSNRCUDAContext *s = ctx->priv;

    return ff_framesync_activate(&s->fs);
}

static av_cold void uninit(AVFilterContext *ctx)
{
    PSNRCUDAContext *s = ctx->priv;

    if (s->nb_frames > 0) {
        char buf[256];

        buf[0] = 0;
        for (int j = 0; j < s->nb_components; j++) {
            int c = s->is_rgb ? s->rgba_map[j] : j;

            av_strlcatf(buf, sizeof(buf), " %c:%f", s->comps[j],
                        get_psnr(s->mse_comp[c], s->nb_frames, s->max[c]));
        }
        av_log(ctx, AV_LOG_INFO, "PSNR%s average:%f min:%f max:%f\n",
               buf,
               get_psnr(s->mse, s->nb_frames, s->average_max),
               get_psnr(s->max_mse, 1, s->average_max),
               get_psnr(s->min_mse, 1, s->average_max));
    }

    ff_framesync_uninit(&s->fs);
    free_cuda_resources(ctx);

    if (s->stats_file && s->stats_file != stdout)
        fclose(s->stats_file);
}

static const AVFilterPad psnr_cuda_inputs[] = {
    {
        .name = "main",
        .type = AVMEDIA_TYPE_VIDEO,
    },{
        .name = "reference",
        .type = AVMEDIA_TYPE_VIDEO,
        .config_props = config_input_ref,
    },
};

static const AVFilterPad psnr_cuda_outputs[] = {
    {
        .name = "default",
        .type = AVMEDIA_TYPE_VIDEO,
        .config_props = config_output,
    },
};

const FFFilter ff_vf_psnr_cuda = {
    .p.name        = "psnr_cuda",
    .p.description = NULL_IF_CONFIG_SMALL("Calculate the PSNR between two CUDA video streams."),
    .p.priv_class  = &psnr_cuda_class,
    .p.flags       = AVFILTER_FLAG_SUPPORT_TIMELINE_INTERNAL |
                     AVFILTER_FLAG_METADATA_ONLY,
    .preinit       = psnr_cuda_framesync_preinit,
    .init          = init,
    .uninit        = uninit,
    .activate      = activate,
    .priv_size     = sizeof(PSNRCUDAContext),
    FILTER_INPUTS(psnr_cuda_inputs),
    FILTER_OUTPUTS(psnr_cuda_outputs),
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_CUDA),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
};
