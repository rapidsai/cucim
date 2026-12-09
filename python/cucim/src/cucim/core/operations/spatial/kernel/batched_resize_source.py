# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Reproduces Pillow's 8-bit bicubic resize (libImaging/Resample.c): weights
# computed in double precision and rounded to 22-bit fixed point, a horizontal
# then a vertical pass, each rounding to uint8. Compile with --fmad=false so
# the double-precision weights round exactly as in Pillow.
batched_resize_code = r"""
#define PRECISION_BITS 22

__device__ double bicubic(double x) {
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((-0.5 + 2.0) * x - (-0.5 + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * -0.5;
    return 0.0;
}

__device__ unsigned char clip8(int value) {
    value >>= PRECISION_BITS;
    return value < 0 ? 0 : (value > 255 ? 255 : value);
}

// One thread per crop and output coordinate along one axis. boxes holds
// int32[4] per crop: top, left, height, width; axis 0 resamples the width,
// axis 1 the height. Writes the first source index and the number of taps,
// and ksize fixed-point weights.
extern "C" __global__ void resize_coefficients(
        const int *boxes, int axis, int out_size, int ksize, int *bounds,
        int *coeffs, long long total) {
    long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int m = (int)(idx / out_size), xx = (int)(idx - (long long)m * out_size);
    int in_size = boxes[4 * m + (axis == 0 ? 3 : 2)];
    double scale = (double)in_size / out_size;
    double filterscale = scale < 1.0 ? 1.0 : scale;
    double support = 2.0 * filterscale;
    double center = (xx + 0.5) * scale;
    double ss = 1.0 / filterscale;
    int xmin = (int)(center - support + 0.5);
    if (xmin < 0) xmin = 0;
    int xmax = (int)(center + support + 0.5);
    if (xmax > in_size) xmax = in_size;
    xmax -= xmin;
    double ww = 0.0;
    for (int x = 0; x < xmax; x++)
        ww += bicubic((x + xmin - center + 0.5) * ss);
    int *k = coeffs + idx * ksize;
    for (int x = 0; x < ksize; x++) {
        if (x >= xmax) {
            k[x] = 0;
            continue;
        }
        double w = bicubic((x + xmin - center + 0.5) * ss);
        if (ww != 0.0) w /= ww;
        k[x] = w < 0 ? (int)(-0.5 + w * (1 << PRECISION_BITS))
                     : (int)(0.5 + w * (1 << PRECISION_BITS));
    }
    bounds[2 * idx] = xmin;
    bounds[2 * idx + 1] = xmax;
}

// One thread per crop, crop row and output column. Reads crop m from image
// image_index[m] and writes interleaved uint8 rows of max_height per crop.
extern "C" __global__ void resize_horizontal(
        const unsigned long long *images, const int *image_index,
        const int *boxes, long long pixel_stride, long long channel_stride,
        int width, const int *bounds, const int *coeffs, int ksize,
        unsigned char *out, int max_height, int out_width, long long total) {
    long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long long plane = (long long)max_height * out_width;
    int m = (int)(idx / plane);
    long long rem = idx - m * plane;
    int y = (int)(rem / out_width), xx = (int)(rem - (long long)y * out_width);
    const int *box = boxes + 4 * m;
    if (y >= box[2]) return;
    const unsigned char *in = (const unsigned char *)images[image_index[m]];
    long long b = (long long)m * out_width + xx;
    int xmin = bounds[2 * b], xmax = bounds[2 * b + 1];
    const int *k = coeffs + b * ksize;
    long long start = (long long)(box[0] + y) * width + box[1] + xmin;
    int s0 = 1 << (PRECISION_BITS - 1), s1 = s0, s2 = s0;
    for (int x = 0; x < xmax; x++) {
        const unsigned char *p = in + (start + x) * pixel_stride;
        s0 += (int)p[0] * k[x];
        s1 += (int)p[channel_stride] * k[x];
        s2 += (int)p[2 * channel_stride] * k[x];
    }
    unsigned char *o = out + (m * plane + rem) * 3;
    o[0] = clip8(s0);
    o[1] = clip8(s1);
    o[2] = clip8(s2);
}

// One thread per crop and output pixel: vertical pass, NHWC uint8 output.
extern "C" __global__ void resize_vertical(
        const unsigned char *in, const int *bounds, const int *coeffs,
        int ksize, unsigned char *out, int max_height, int out_height,
        int out_width, long long total) {
    long long idx = blockIdx.x * (long long)blockDim.x + threadIdx.x;
    if (idx >= total) return;
    long long plane = (long long)out_height * out_width;
    int m = (int)(idx / plane);
    long long rem = idx - m * plane;
    int yy = (int)(rem / out_width), xx = (int)(rem - (long long)yy * out_width);
    long long b = (long long)m * out_height + yy;
    int ymin = bounds[2 * b], ymax = bounds[2 * b + 1];
    const int *k = coeffs + b * ksize;
    const unsigned char *column =
        in + ((long long)m * max_height * out_width + xx) * 3;
    long long row_stride = (long long)out_width * 3;
    int s0 = 1 << (PRECISION_BITS - 1), s1 = s0, s2 = s0;
    for (int y = 0; y < ymax; y++) {
        const unsigned char *p = column + (ymin + y) * row_stride;
        s0 += (int)p[0] * k[y];
        s1 += (int)p[1] * k[y];
        s2 += (int)p[2] * k[y];
    }
    unsigned char *o = out + idx * 3;
    o[0] = clip8(s0);
    o[1] = clip8(s1);
    o[2] = clip8(s2);
}
"""
