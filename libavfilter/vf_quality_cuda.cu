/*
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

#include <stdint.h>

#define BLOCKX 32
#define BLOCKY 8
#define BLOCK_THREADS (BLOCKX * BLOCKY)
#define REDUCE_THREADS 256
#define REDUCE_ITEMS_PER_THREAD 4

typedef unsigned long long u64;

struct SSIMBlockSums {
    u64 s1;
    u64 s2;
    u64 ss;
    u64 s12;
};

template<typename T>
__device__ static inline void psnr_block_sums(const T *main_data, const T *ref_data,
                                              u64 *block_sums,
                                              int width, int height,
                                              int main_stride, int ref_stride,
                                              int sample_step, int sample_offset,
                                              int sample_shift)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    __shared__ u64 shared[BLOCK_THREADS];
    u64 sum = 0;

    if (x < width && y < height) {
        const long long diff = (long long)(main_data[y * main_stride + x * sample_step + sample_offset] >> sample_shift) -
                               (long long)(ref_data[y * ref_stride + x * sample_step + sample_offset] >> sample_shift);
        sum = (u64)(diff * diff);
    }

    shared[tid] = sum;
    __syncthreads();

    for (int offset = BLOCK_THREADS >> 1; offset > 0; offset >>= 1) {
        if (tid < offset)
            shared[tid] += shared[tid + offset];
        __syncthreads();
    }

    if (!tid)
        block_sums[blockIdx.y * gridDim.x + blockIdx.x] = shared[0];
}

template<typename T>
__device__ static inline void ssim_4x4_block_sums(const T *main_data, const T *ref_data,
                                                  SSIMBlockSums *block_sums,
                                                  int blocks_w, int blocks_h,
                                                  int main_stride, int ref_stride,
                                                  int sample_step, int sample_offset,
                                                  int sample_shift)
{
    const int bx = blockIdx.x * blockDim.x + threadIdx.x;
    const int by = blockIdx.y * blockDim.y + threadIdx.y;
    u64 s1 = 0, s2 = 0, ss = 0, s12 = 0;
    SSIMBlockSums sums;

    if (bx >= blocks_w || by >= blocks_h)
        return;

    const int x = bx << 2;
    const int y = by << 2;

#pragma unroll
    for (int yy = 0; yy < 4; yy++) {
        const int main_row = (y + yy) * main_stride;
        const int ref_row  = (y + yy) * ref_stride;
#pragma unroll
        for (int xx = 0; xx < 4; xx++) {
            const u64 a = main_data[main_row + (x + xx) * sample_step + sample_offset] >> sample_shift;
            const u64 b = ref_data[ref_row + (x + xx) * sample_step + sample_offset] >> sample_shift;
            s1  += a;
            s2  += b;
            ss  += a * a + b * b;
            s12 += a * b;
        }
    }

    sums.s1  = s1;
    sums.s2  = s2;
    sums.ss  = ss;
    sums.s12 = s12;
    block_sums[by * blocks_w + bx] = sums;
}

__device__ static inline float ssim_end(const SSIMBlockSums a,
                                        const SSIMBlockSums b,
                                        const SSIMBlockSums c,
                                        const SSIMBlockSums d,
                                        long long ssim_c1,
                                        long long ssim_c2)
{
    const long long fs1  = (long long)(a.s1  + b.s1  + c.s1  + d.s1);
    const long long fs2  = (long long)(a.s2  + b.s2  + c.s2  + d.s2);
    const long long fss  = (long long)(a.ss  + b.ss  + c.ss  + d.ss);
    const long long fs12 = (long long)(a.s12 + b.s12 + c.s12 + d.s12);
    const long long vars = fss * 64 - fs1 * fs1 - fs2 * fs2;
    const long long covar = fs12 * 64 - fs1 * fs2;

    return (float)(2 * fs1 * fs2 + ssim_c1) * (float)(2 * covar + ssim_c2) /
           ((float)(fs1 * fs1 + fs2 * fs2 + ssim_c1) * (float)(vars + ssim_c2));
}

extern "C" {

__global__ void Psnr_uchar(const unsigned char *main_data, const unsigned char *ref_data,
                           u64 *block_sums,
                           int width, int height, int main_stride, int ref_stride,
                           int sample_step, int sample_offset, int sample_shift)
{
    psnr_block_sums<unsigned char>(main_data, ref_data, block_sums,
                                   width, height, main_stride, ref_stride,
                                   sample_step, sample_offset, sample_shift);
}

__global__ void Psnr_ushort(const unsigned short *main_data, const unsigned short *ref_data,
                            u64 *block_sums,
                            int width, int height, int main_stride, int ref_stride,
                            int sample_step, int sample_offset, int sample_shift)
{
    psnr_block_sums<unsigned short>(main_data, ref_data, block_sums,
                                    width, height, main_stride, ref_stride,
                                    sample_step, sample_offset, sample_shift);
}

__global__ void SsimBlock_uchar(const unsigned char *main_data, const unsigned char *ref_data,
                                SSIMBlockSums *block_sums,
                                int blocks_w, int blocks_h,
                                int main_stride, int ref_stride,
                                int sample_step, int sample_offset, int sample_shift)
{
    ssim_4x4_block_sums<unsigned char>(main_data, ref_data, block_sums,
                                       blocks_w, blocks_h, main_stride, ref_stride,
                                       sample_step, sample_offset, sample_shift);
}

__global__ void SsimBlock_ushort(const unsigned short *main_data, const unsigned short *ref_data,
                                 SSIMBlockSums *block_sums,
                                 int blocks_w, int blocks_h,
                                 int main_stride, int ref_stride,
                                 int sample_step, int sample_offset, int sample_shift)
{
    ssim_4x4_block_sums<unsigned short>(main_data, ref_data, block_sums,
                                        blocks_w, blocks_h, main_stride, ref_stride,
                                        sample_step, sample_offset, sample_shift);
}

__global__ void SsimWindowReduce(const SSIMBlockSums *block_sums, double *partial,
                                 int blocks_w, int blocks_h,
                                 long long ssim_c1, long long ssim_c2)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int windows_w = blocks_w - 1;
    const int windows_h = blocks_h - 1;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    __shared__ double shared[BLOCK_THREADS];
    double sum = 0.0;

    if (x < windows_w && y < windows_h) {
        const int block_idx = y * blocks_w + x;

        sum = ssim_end(block_sums[block_idx],
                       block_sums[block_idx + 1],
                       block_sums[block_idx + blocks_w],
                       block_sums[block_idx + blocks_w + 1],
                       ssim_c1, ssim_c2);
    }

    shared[tid] = sum;
    __syncthreads();

    for (int offset = BLOCK_THREADS >> 1; offset > 0; offset >>= 1) {
        if (tid < offset)
            shared[tid] += shared[tid + offset];
        __syncthreads();
    }

    if (!tid)
        partial[blockIdx.y * gridDim.x + blockIdx.x] = shared[0];
}

__global__ void ReduceU64(const u64 *input, u64 *partial, int count)
{
    const int tid = threadIdx.x;
    const int base = blockIdx.x * blockDim.x * REDUCE_ITEMS_PER_THREAD + tid;
    __shared__ u64 shared[REDUCE_THREADS];
    u64 sum = 0;

#pragma unroll
    for (int i = 0; i < REDUCE_ITEMS_PER_THREAD; i++) {
        const int idx = base + i * blockDim.x;
        if (idx < count)
            sum += input[idx];
    }

    shared[tid] = sum;
    __syncthreads();

    for (int offset = REDUCE_THREADS >> 1; offset > 0; offset >>= 1) {
        if (tid < offset)
            shared[tid] += shared[tid + offset];
        __syncthreads();
    }

    if (!tid)
        partial[blockIdx.x] = shared[0];
}

}
