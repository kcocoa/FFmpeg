/*
 * Copyright (c) 2003-2013 Loren Merritt
 * Copyright (c) 2015 Paul B Mahol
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
 * Calculate the SSIM between two CUDA video streams.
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
#define DIV_UP(a, b) (((a) + (b) - 1) / (b))
#define CHECK_CU(x) FF_CUDA_CHECK_DL(ctx, s->hwctx->internal->cuda_dl, x)

extern const unsigned char ff_vf_quality_cuda_ptx_data[];
extern const unsigned int ff_vf_quality_cuda_ptx_len;

typedef struct SSIMBlockSums {
    uint64_t s1;
    uint64_t s2;
    uint64_t ss;
    uint64_t s12;
} SSIMBlockSums;

typedef struct SSIMCUDAContext {
    const AVClass *class;
    FFFrameSync fs;
    FILE *stats_file;
    char *stats_file_str;
    int nb_components;
    int max;
    int64_t ssim_c1;
    int64_t ssim_c2;
    uint64_t nb_frames;
    double ssim[4], ssim_total;
    char comps[4];
    double coefs[4];
    uint8_t rgba_map[4];
    int planewidth[4];
    int planeheight[4];
    int is_rgb;
    int depth;
    int plane[4];
    int sample_step[4];
    int sample_offset[4];
    int sample_shift[4];

    AVBufferRef *device_ref;
    AVCUDADeviceContext *hwctx;
    CUmodule cu_module;
    CUfunction cu_func_block_uchar;
    CUfunction cu_func_block_ushort;
    CUfunction cu_func_window_reduce;
    CUstream cu_stream;

    CUdeviceptr block_sums_dev[4];
    CUdeviceptr partial_scores_dev[4];
    double *partial_scores_host[4];
    size_t block_count[4];
    size_t score_count[4];
    size_t partial_count[4];
    int blocks_w[4];
    int blocks_h[4];
    int windows_w[4];
    int windows_h[4];
    int block_grid_w[4];
    int block_grid_h[4];
    int reduce_grid_w[4];
    int reduce_grid_h[4];
} SSIMCUDAContext;

#define OFFSET(x) offsetof(SSIMCUDAContext, x)
#define FLAGS AV_OPT_FLAG_FILTERING_PARAM|AV_OPT_FLAG_VIDEO_PARAM

static const AVOption ssim_cuda_options[] = {
    {"stats_file", "Set file where to store per-frame difference information", OFFSET(stats_file_str), AV_OPT_TYPE_STRING, {.str=NULL}, 0, 0, FLAGS },
    {"f",          "Set file where to store per-frame difference information", OFFSET(stats_file_str), AV_OPT_TYPE_STRING, {.str=NULL}, 0, 0, FLAGS },
    { NULL }
};

FRAMESYNC_DEFINE_CLASS(ssim_cuda, SSIMCUDAContext, fs);

static const enum AVPixelFormat supported_sw_formats[] = {
    AV_PIX_FMT_NV12, AV_PIX_FMT_P010, AV_PIX_FMT_P016,
    AV_PIX_FMT_GRAY8, AV_PIX_FMT_GRAY9, AV_PIX_FMT_GRAY10,
    AV_PIX_FMT_GRAY12, AV_PIX_FMT_GRAY14, AV_PIX_FMT_GRAY16,
    AV_PIX_FMT_YUV420P, AV_PIX_FMT_YUV422P, AV_PIX_FMT_YUV444P,
    AV_PIX_FMT_YUV440P, AV_PIX_FMT_YUV411P, AV_PIX_FMT_YUV410P,
    AV_PIX_FMT_YUVJ411P, AV_PIX_FMT_YUVJ420P, AV_PIX_FMT_YUVJ422P,
    AV_PIX_FMT_YUVJ440P, AV_PIX_FMT_YUVJ444P,
    AV_PIX_FMT_GBRP,
#define PF(suf) AV_PIX_FMT_YUV420##suf, AV_PIX_FMT_YUV422##suf, AV_PIX_FMT_YUV444##suf, AV_PIX_FMT_GBR##suf
    PF(P9), PF(P10), PF(P12), PF(P14), PF(P16),
    AV_PIX_FMT_NONE
};

static int format_is_supported(enum AVPixelFormat fmt)
{
    for (int i = 0; supported_sw_formats[i] != AV_PIX_FMT_NONE; i++)
        if (supported_sw_formats[i] == fmt)
            return 1;
    return 0;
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

static double ssim_db(double ssim, double weight)
{
    return (fabs(weight - ssim) > 1e-9) ? 10.0 * log10(weight / (weight - ssim)) : INFINITY;
}

static av_cold void free_cuda_resources(AVFilterContext *ctx)
{
    SSIMCUDAContext *s = ctx->priv;

    for (int i = 0; i < FF_ARRAY_ELEMS(s->partial_scores_host); i++)
        av_freep(&s->partial_scores_host[i]);

    if (s->hwctx) {
        CudaFunctions *cu = s->hwctx->internal->cuda_dl;
        CUcontext dummy;

        CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
        for (int i = 0; i < FF_ARRAY_ELEMS(s->block_sums_dev); i++) {
            if (s->block_sums_dev[i]) {
                CHECK_CU(cu->cuMemFree(s->block_sums_dev[i]));
                s->block_sums_dev[i] = 0;
            }
            if (s->partial_scores_dev[i]) {
                CHECK_CU(cu->cuMemFree(s->partial_scores_dev[i]));
                s->partial_scores_dev[i] = 0;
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
    SSIMCUDAContext *s = ctx->priv;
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

    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_block_uchar,
                                           s->cu_module, "SsimBlock_uchar"));
    if (ret < 0) {
        av_log(ctx, AV_LOG_FATAL, "Failed loading SsimBlock_uchar\n");
        goto fail;
    }

    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_block_ushort,
                                           s->cu_module, "SsimBlock_ushort"));
    if (ret < 0) {
        av_log(ctx, AV_LOG_FATAL, "Failed loading SsimBlock_ushort\n");
        goto fail;
    }

    ret = CHECK_CU(cu->cuModuleGetFunction(&s->cu_func_window_reduce,
                                           s->cu_module, "SsimWindowReduce"));
    if (ret < 0) {
        av_log(ctx, AV_LOG_FATAL, "Failed loading SsimWindowReduce\n");
        goto fail;
    }

fail:
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    return ret;
}

static av_cold int alloc_cuda_buffers(AVFilterContext *ctx)
{
    SSIMCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    CUcontext dummy;
    int ret;

    ret = CHECK_CU(cu->cuCtxPushCurrent(s->hwctx->cuda_ctx));
    if (ret < 0)
        return ret;

    for (int c = 0; c < s->nb_components; c++) {
        size_t size;

        size = s->block_count[c] * sizeof(SSIMBlockSums);
        ret = CHECK_CU(cu->cuMemAlloc(&s->block_sums_dev[c], size));
        if (ret < 0)
            goto fail;

        size = s->partial_count[c] * sizeof(*s->partial_scores_host[c]);
        s->partial_scores_host[c] = av_malloc(size);
        if (!s->partial_scores_host[c]) {
            ret = AVERROR(ENOMEM);
            goto fail;
        }

        ret = CHECK_CU(cu->cuMemAlloc(&s->partial_scores_dev[c], size));
        if (ret < 0)
            goto fail;
    }

fail:
    CHECK_CU(cu->cuCtxPopCurrent(&dummy));
    return ret;
}

static int launch_plane_ssim(AVFilterContext *ctx, AVFrame *master, AVFrame *ref,
                             int c)
{
    SSIMCUDAContext *s = ctx->priv;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    const int bytes_per_sample = s->depth > 8 ? 2 : 1;
    CUfunction block_func = s->depth > 8 ? s->cu_func_block_ushort : s->cu_func_block_uchar;
    CUdeviceptr main_data = (CUdeviceptr)master->data[s->plane[c]];
    CUdeviceptr ref_data = (CUdeviceptr)ref->data[s->plane[c]];
    CUdeviceptr block_sums = s->block_sums_dev[c];
    CUdeviceptr partial_scores = s->partial_scores_dev[c];
    int blocks_w = s->blocks_w[c];
    int blocks_h = s->blocks_h[c];
    int main_stride = master->linesize[s->plane[c]] / bytes_per_sample;
    int ref_stride = ref->linesize[s->plane[c]] / bytes_per_sample;
    int sample_step = s->sample_step[c];
    int sample_offset = s->sample_offset[c];
    int sample_shift = s->sample_shift[c];
    long long ssim_c1 = s->ssim_c1;
    long long ssim_c2 = s->ssim_c2;
    void *block_args[] = {
        &main_data, &ref_data, &block_sums,
        &blocks_w, &blocks_h, &main_stride, &ref_stride,
        &sample_step, &sample_offset, &sample_shift,
    };
    void *reduce_args[] = {
        &block_sums, &partial_scores, &blocks_w, &blocks_h,
        &ssim_c1, &ssim_c2,
    };
    int ret;

    ret = CHECK_CU(cu->cuLaunchKernel(block_func,
                                      s->block_grid_w[c], s->block_grid_h[c], 1,
                                      BLOCKX, BLOCKY, 1,
                                      0, s->cu_stream, block_args, NULL));
    if (ret < 0)
        return ret;

    ret = CHECK_CU(cu->cuLaunchKernel(s->cu_func_window_reduce,
                                      s->reduce_grid_w[c], s->reduce_grid_h[c], 1,
                                      BLOCKX, BLOCKY, 1,
                                      0, s->cu_stream, reduce_args, NULL));
    if (ret < 0)
        return ret;

    return CHECK_CU(cu->cuMemcpyDtoHAsync(s->partial_scores_host[c], s->partial_scores_dev[c],
                                          s->partial_count[c] * sizeof(*s->partial_scores_host[c]),
                                          s->cu_stream));
}

static int do_ssim_cuda(FFFrameSync *fs)
{
    AVFilterContext *ctx = fs->parent;
    SSIMCUDAContext *s = ctx->priv;
    AVFrame *master, *ref;
    AVDictionary **metadata;
    double comp_ssim[4] = {0}, ssimv = 0.0;
    CudaFunctions *cu = s->hwctx->internal->cuda_dl;
    CUcontext dummy;
    int ret, queued = 0, sync_attempted = 0;

    ret = ff_framesync_dualinput_get(fs, &master, &ref);
    if (ret < 0)
        return ret;
    if (ctx->is_disabled || !ref)
        return ff_filter_frame(ctx->outputs[0], master);
    metadata = &master->metadata;

    s->nb_frames++;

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
        ret = launch_plane_ssim(ctx, master, ref, c);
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
            comp_ssim[c] += s->partial_scores_host[c][i];
        comp_ssim[c] /= s->score_count[c];
    }

    for (int i = 0; i < s->nb_components; i++) {
        ssimv += s->coefs[i] * comp_ssim[i];
        s->ssim[i] += comp_ssim[i];
    }

    for (int i = 0; i < s->nb_components; i++) {
        int cidx = s->is_rgb ? s->rgba_map[i] : i;

        set_meta(metadata, "lavfi.ssim.", s->comps[i], comp_ssim[cidx]);
    }
    s->ssim_total += ssimv;

    set_meta(metadata, "lavfi.ssim.All", 0, ssimv);
    set_meta(metadata, "lavfi.ssim.dB", 0, ssim_db(ssimv, 1.0));

    if (s->stats_file) {
        fprintf(s->stats_file, "n:%"PRId64" ", s->nb_frames);

        for (int i = 0; i < s->nb_components; i++) {
            int cidx = s->is_rgb ? s->rgba_map[i] : i;
            fprintf(s->stats_file, "%c:%f ", s->comps[i], comp_ssim[cidx]);
        }

        fprintf(s->stats_file, "All:%f (%f)\n", ssimv, ssim_db(ssimv, 1.0));
    }

    return ff_filter_frame(ctx->outputs[0], master);
}

static av_cold int init(AVFilterContext *ctx)
{
    SSIMCUDAContext *s = ctx->priv;

    if (s->stats_file_str) {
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

    s->fs.on_event = do_ssim_cuda;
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
    SSIMCUDAContext *s = ctx->priv;
    int sum = 0;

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

    s->is_rgb = ff_fill_rgba_map(s->rgba_map, sw_format) >= 0;
    s->comps[0] = s->is_rgb ? 'R' : 'Y';
    s->comps[1] = s->is_rgb ? 'G' : 'U';
    s->comps[2] = s->is_rgb ? 'B' : 'V';
    s->comps[3] = 'A';

    s->planeheight[1] = s->planeheight[2] = AV_CEIL_RSHIFT(ctx->inputs[0]->h, desc->log2_chroma_h);
    s->planeheight[0] = s->planeheight[3] = ctx->inputs[0]->h;
    s->planewidth[1]  = s->planewidth[2]  = AV_CEIL_RSHIFT(ctx->inputs[0]->w, desc->log2_chroma_w);
    s->planewidth[0]  = s->planewidth[3]  = ctx->inputs[0]->w;

    for (int i = 0; i < s->nb_components; i++)
        sum += s->planeheight[i] * s->planewidth[i];
    for (int i = 0; i < s->nb_components; i++) {
        s->coefs[i] = (double)s->planeheight[i] * s->planewidth[i] / sum;
        s->blocks_w[i] = s->planewidth[i] >> 2;
        s->blocks_h[i] = s->planeheight[i] >> 2;
        s->windows_w[i] = s->blocks_w[i] - 1;
        s->windows_h[i] = s->blocks_h[i] - 1;

        if (s->windows_w[i] <= 0 || s->windows_h[i] <= 0) {
            av_log(ctx, AV_LOG_ERROR, "Input plane %d is too small for SSIM.\n", i);
            return AVERROR(EINVAL);
        }

        s->block_count[i] = (size_t)s->blocks_w[i] * s->blocks_h[i];
        s->score_count[i] = (size_t)s->windows_w[i] * s->windows_h[i];
        s->block_grid_w[i] = DIV_UP(s->blocks_w[i], BLOCKX);
        s->block_grid_h[i] = DIV_UP(s->blocks_h[i], BLOCKY);
        s->reduce_grid_w[i] = DIV_UP(s->windows_w[i], BLOCKX);
        s->reduce_grid_h[i] = DIV_UP(s->windows_h[i], BLOCKY);
        s->partial_count[i] = (size_t)s->reduce_grid_w[i] * s->reduce_grid_h[i];
    }

    s->max = (1 << desc->comp[0].depth) - 1;
    s->ssim_c1 = (int64_t)(.01 * .01 * s->max * s->max * 64 + .5);
    s->ssim_c2 = (int64_t)(.03 * .03 * s->max * s->max * 64 * 63 + .5);

    return 0;
}

static int config_output(AVFilterLink *outlink)
{
    AVFilterContext *ctx = outlink->src;
    SSIMCUDAContext *s = ctx->priv;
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
    SSIMCUDAContext *s = ctx->priv;

    return ff_framesync_activate(&s->fs);
}

static av_cold void uninit(AVFilterContext *ctx)
{
    SSIMCUDAContext *s = ctx->priv;

    if (s->nb_frames > 0) {
        char buf[256];

        buf[0] = 0;
        for (int i = 0; i < s->nb_components; i++) {
            int c = s->is_rgb ? s->rgba_map[i] : i;

            av_strlcatf(buf, sizeof(buf), " %c:%f (%f)", s->comps[i], s->ssim[c] / s->nb_frames,
                        ssim_db(s->ssim[c], s->nb_frames));
        }
        av_log(ctx, AV_LOG_INFO, "SSIM%s All:%f (%f)\n", buf,
               s->ssim_total / s->nb_frames, ssim_db(s->ssim_total, s->nb_frames));
    }

    ff_framesync_uninit(&s->fs);
    free_cuda_resources(ctx);

    if (s->stats_file && s->stats_file != stdout)
        fclose(s->stats_file);
}

static const AVFilterPad ssim_cuda_inputs[] = {
    {
        .name = "main",
        .type = AVMEDIA_TYPE_VIDEO,
    },{
        .name = "reference",
        .type = AVMEDIA_TYPE_VIDEO,
        .config_props = config_input_ref,
    },
};

static const AVFilterPad ssim_cuda_outputs[] = {
    {
        .name = "default",
        .type = AVMEDIA_TYPE_VIDEO,
        .config_props = config_output,
    },
};

const FFFilter ff_vf_ssim_cuda = {
    .p.name        = "ssim_cuda",
    .p.description = NULL_IF_CONFIG_SMALL("Calculate the SSIM between two CUDA video streams."),
    .p.priv_class  = &ssim_cuda_class,
    .p.flags       = AVFILTER_FLAG_SUPPORT_TIMELINE_INTERNAL |
                     AVFILTER_FLAG_METADATA_ONLY,
    .preinit       = ssim_cuda_framesync_preinit,
    .init          = init,
    .uninit        = uninit,
    .activate      = activate,
    .priv_size     = sizeof(SSIMCUDAContext),
    FILTER_INPUTS(ssim_cuda_inputs),
    FILTER_OUTPUTS(ssim_cuda_outputs),
    FILTER_SINGLE_PIXFMT(AV_PIX_FMT_CUDA),
    .flags_internal = FF_FILTER_FLAG_HWFRAME_AWARE,
};
