// Copyright 2026 Legilimen / FlashProve Exact INT8->INT32 CUDA Kernel
// SPDX-License-Identifier: Apache-2.0
//
// Shape-agnostic exact 2-limb (and 4-limb activation x 2-limb weight)
// balanced signed-byte INT8 -> INT32 -> INT64 CUDA GEMM/GEMV library.
//
// Stream/thread/CUDA-graph safety (M1):
//   - ZERO process-global cudaMalloc/cudaFree scratch buffers.
//   - All temporary buffers (x_limbs, c0, c1, w0_pad, w1_pad, lt_ws) are allocated
//     by the caller via PyTorch's stream-ordered caching allocator and passed in.
//   - RAII device guard restores caller's active CUDA device on return.
//
// Alignment safety (M2):
//   - Every pointer passed to cublasLtMatmul is verified >=256-byte aligned (and
//     padded/copied into separate 512B-aligned caller tensors whenever unaligned).
//   - grid.y is capped to <= 65535 with grid-stride loops over M for arbitrary M.

#include <cuda_runtime.h>
#include <cublasLt.h>

#include <algorithm>
#include <cstdint>
#include <mutex>
#include <unordered_map>

namespace {

struct ScopedDeviceGuard {
    int prev_dev = -1;
    bool switched = false;
    explicit ScopedDeviceGuard(int target_dev) {
        if (cudaGetDevice(&prev_dev) == cudaSuccess && prev_dev != target_dev) {
            if (cudaSetDevice(target_dev) == cudaSuccess) {
                switched = true;
            }
        }
    }
    ~ScopedDeviceGuard() {
        if (switched && prev_dev >= 0) {
            cudaSetDevice(prev_dev);
        }
    }
};

// ---------------------------------------------------------------------------
// 1. Limb splitting & padding kernels
// ---------------------------------------------------------------------------

template <typename T>
__global__ void split_2limb_kernel(
    const T* __restrict__ src,
    int8_t* __restrict__ out_lo,
    int8_t* __restrict__ out_hi,
    int64_t total
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < total; i += stride) {
        int64_t v = static_cast<int64_t>(src[i]);
        int64_t b0 = ((v + 128LL) & 255LL) - 128LL;
        int64_t b1 = (v - b0) >> 8;
        out_lo[i] = static_cast<int8_t>(b0);
        out_hi[i] = static_cast<int8_t>(b1);
    }
}

template <typename T>
__global__ void split_2limb_padded_kernel(
    const T* __restrict__ src,
    int8_t* __restrict__ out_lo,
    int8_t* __restrict__ out_hi,
    int64_t rows,
    int64_t cols,
    int64_t cols_pad
) {
    int64_t total = rows * cols_pad;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < total; i += stride) {
        int64_t r = i / cols_pad;
        int64_t c = i - r * cols_pad;
        if (c < cols) {
            int64_t v = static_cast<int64_t>(src[r * cols + c]);
            int64_t b0 = ((v + 128LL) & 255LL) - 128LL;
            int64_t b1 = (v - b0) >> 8;
            out_lo[i] = static_cast<int8_t>(b0);
            out_hi[i] = static_cast<int8_t>(b1);
        } else {
            out_lo[i] = 0;
            out_hi[i] = 0;
        }
    }
}

template <typename T>
__global__ void split_4limb_padded_kernel(
    const T* __restrict__ src,
    int8_t* __restrict__ out0,
    int8_t* __restrict__ out1,
    int8_t* __restrict__ out2,
    int8_t* __restrict__ out3,
    int64_t rows,
    int64_t cols,
    int64_t cols_pad
) {
    int64_t total = rows * cols_pad;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < total; i += stride) {
        int64_t r = i / cols_pad;
        int64_t c = i - r * cols_pad;
        if (c < cols) {
            int64_t v = static_cast<int64_t>(src[r * cols + c]);
            int64_t b0 = ((v + 128LL) & 255LL) - 128LL;
            int64_t q1 = (v - b0) >> 8;
            int64_t b1 = ((q1 + 128LL) & 255LL) - 128LL;
            int64_t q2 = (q1 - b1) >> 8;
            int64_t b2 = ((q2 + 128LL) & 255LL) - 128LL;
            int64_t b3 = (q2 - b2) >> 8;
            out0[i] = static_cast<int8_t>(b0);
            out1[i] = static_cast<int8_t>(b1);
            out2[i] = static_cast<int8_t>(b2);
            out3[i] = static_cast<int8_t>(b3);
        } else {
            out0[i] = 0;
            out1[i] = 0;
            out2[i] = 0;
            out3[i] = 0;
        }
    }
}

__global__ void pad_int8_2d_kernel(
    const int8_t* __restrict__ src,
    int8_t* __restrict__ dst,
    int64_t rows,
    int64_t cols,
    int64_t rows_pad,
    int64_t cols_pad
) {
    int64_t total = rows_pad * cols_pad;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = idx; i < total; i += stride) {
        int64_t r = i / cols_pad;
        int64_t c = i - r * cols_pad;
        dst[i] = (r < rows && c < cols) ? src[r * cols + c] : static_cast<int8_t>(0);
    }
}

// ---------------------------------------------------------------------------
// 2. Decode / small-M coalesced __dp4a GEMV & small-GEMM kernels
// ---------------------------------------------------------------------------

__device__ __forceinline__ int32_t warp_sum_i32(int32_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

__global__ void dp4a_gemv_2x2_vec16_kernel(
    const int8_t* __restrict__ x0,
    const int8_t* __restrict__ x1,
    const int8_t* __restrict__ w0,
    const int8_t* __restrict__ w1,
    const int64_t* __restrict__ bias,
    int64_t* __restrict__ out,
    int64_t N,
    int64_t K
) {
    constexpr int WARPS_PER_BLOCK = 4;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t n = (int64_t)blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (n >= N) return;

    int64_t k_vec = K >> 4;
    const int4* __restrict__ x0_v = reinterpret_cast<const int4*>(x0);
    const int4* __restrict__ x1_v = reinterpret_cast<const int4*>(x1);
    const int4* __restrict__ w0_v = reinterpret_cast<const int4*>(w0 + n * K);
    const int4* __restrict__ w1_v = reinterpret_cast<const int4*>(w1 + n * K);

    int32_t a00 = 0, a01 = 0, a10 = 0, a11 = 0;

    int64_t k = lane;
    for (; k + 32 < k_vec; k += 64) {
        int4 w0a = __ldg(w0_v + k);
        int4 w1a = __ldg(w1_v + k);
        int4 x0a = __ldg(x0_v + k);
        int4 x1a = __ldg(x1_v + k);

        int4 w0b = __ldg(w0_v + k + 32);
        int4 w1b = __ldg(w1_v + k + 32);
        int4 x0b = __ldg(x0_v + k + 32);
        int4 x1b = __ldg(x1_v + k + 32);

        a00 = __dp4a(x0a.x, w0a.x, a00); a00 = __dp4a(x0a.y, w0a.y, a00);
        a00 = __dp4a(x0a.z, w0a.z, a00); a00 = __dp4a(x0a.w, w0a.w, a00);
        a01 = __dp4a(x0a.x, w1a.x, a01); a01 = __dp4a(x0a.y, w1a.y, a01);
        a01 = __dp4a(x0a.z, w1a.z, a01); a01 = __dp4a(x0a.w, w1a.w, a01);
        a10 = __dp4a(x1a.x, w0a.x, a10); a10 = __dp4a(x1a.y, w0a.y, a10);
        a10 = __dp4a(x1a.z, w0a.z, a10); a10 = __dp4a(x1a.w, w0a.w, a10);
        a11 = __dp4a(x1a.x, w1a.x, a11); a11 = __dp4a(x1a.y, w1a.y, a11);
        a11 = __dp4a(x1a.z, w1a.z, a11); a11 = __dp4a(x1a.w, w1a.w, a11);

        a00 = __dp4a(x0b.x, w0b.x, a00); a00 = __dp4a(x0b.y, w0b.y, a00);
        a00 = __dp4a(x0b.z, w0b.z, a00); a00 = __dp4a(x0b.w, w0b.w, a00);
        a01 = __dp4a(x0b.x, w1b.x, a01); a01 = __dp4a(x0b.y, w1b.y, a01);
        a01 = __dp4a(x0b.z, w1b.z, a01); a01 = __dp4a(x0b.w, w1b.w, a01);
        a10 = __dp4a(x1b.x, w0b.x, a10); a10 = __dp4a(x1b.y, w0b.y, a10);
        a10 = __dp4a(x1b.z, w0b.z, a10); a10 = __dp4a(x1b.w, w0b.w, a10);
        a11 = __dp4a(x1b.x, w1b.x, a11); a11 = __dp4a(x1b.y, w1b.y, a11);
        a11 = __dp4a(x1b.z, w1b.z, a11); a11 = __dp4a(x1b.w, w1b.w, a11);
    }
    for (; k < k_vec; k += 32) {
        int4 w0a = __ldg(w0_v + k);
        int4 w1a = __ldg(w1_v + k);
        int4 x0a = __ldg(x0_v + k);
        int4 x1a = __ldg(x1_v + k);

        a00 = __dp4a(x0a.x, w0a.x, a00); a00 = __dp4a(x0a.y, w0a.y, a00);
        a00 = __dp4a(x0a.z, w0a.z, a00); a00 = __dp4a(x0a.w, w0a.w, a00);
        a01 = __dp4a(x0a.x, w1a.x, a01); a01 = __dp4a(x0a.y, w1a.y, a01);
        a01 = __dp4a(x0a.z, w1a.z, a01); a01 = __dp4a(x0a.w, w1a.w, a01);
        a10 = __dp4a(x1a.x, w0a.x, a10); a10 = __dp4a(x1a.y, w0a.y, a10);
        a10 = __dp4a(x1a.z, w0a.z, a10); a10 = __dp4a(x1a.w, w0a.w, a10);
        a11 = __dp4a(x1a.x, w1a.x, a11); a11 = __dp4a(x1a.y, w1a.y, a11);
        a11 = __dp4a(x1a.z, w1a.z, a11); a11 = __dp4a(x1a.w, w1a.w, a11);
    }

    a00 = warp_sum_i32(a00);
    a01 = warp_sum_i32(a01);
    a10 = warp_sum_i32(a10);
    a11 = warp_sum_i32(a11);

    if (lane == 0) {
        int64_t val = static_cast<int64_t>(a00)
                    + (static_cast<int64_t>(a01) + static_cast<int64_t>(a10)) * 256LL
                    + static_cast<int64_t>(a11) * 65536LL;
        if (bias != nullptr) val += bias[n];
        out[n] = val;
    }
}

__global__ void dp4a_gemv_4x2_vec16_kernel(
    const int8_t* __restrict__ x0,
    const int8_t* __restrict__ x1,
    const int8_t* __restrict__ x2,
    const int8_t* __restrict__ x3,
    const int8_t* __restrict__ w0,
    const int8_t* __restrict__ w1,
    const int64_t* __restrict__ bias,
    int64_t* __restrict__ out,
    int64_t N,
    int64_t K
) {
    constexpr int WARPS_PER_BLOCK = 4;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t n = (int64_t)blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (n >= N) return;

    int64_t k_vec = K >> 4;
    const int4* __restrict__ x0_v = reinterpret_cast<const int4*>(x0);
    const int4* __restrict__ x1_v = reinterpret_cast<const int4*>(x1);
    const int4* __restrict__ x2_v = reinterpret_cast<const int4*>(x2);
    const int4* __restrict__ x3_v = reinterpret_cast<const int4*>(x3);
    const int4* __restrict__ w0_v = reinterpret_cast<const int4*>(w0 + n * K);
    const int4* __restrict__ w1_v = reinterpret_cast<const int4*>(w1 + n * K);

    int32_t a00 = 0, a01 = 0, a10 = 0, a11 = 0;
    int32_t a20 = 0, a21 = 0, a30 = 0, a31 = 0;

    for (int64_t k = lane; k < k_vec; k += 32) {
        int4 w0a = __ldg(w0_v + k);
        int4 w1a = __ldg(w1_v + k);
        int4 x0a = __ldg(x0_v + k);
        int4 x1a = __ldg(x1_v + k);
        int4 x2a = __ldg(x2_v + k);
        int4 x3a = __ldg(x3_v + k);

        a00 = __dp4a(x0a.x, w0a.x, a00); a00 = __dp4a(x0a.y, w0a.y, a00);
        a00 = __dp4a(x0a.z, w0a.z, a00); a00 = __dp4a(x0a.w, w0a.w, a00);
        a01 = __dp4a(x0a.x, w1a.x, a01); a01 = __dp4a(x0a.y, w1a.y, a01);
        a01 = __dp4a(x0a.z, w1a.z, a01); a01 = __dp4a(x0a.w, w1a.w, a01);

        a10 = __dp4a(x1a.x, w0a.x, a10); a10 = __dp4a(x1a.y, w0a.y, a10);
        a10 = __dp4a(x1a.z, w0a.z, a10); a10 = __dp4a(x1a.w, w0a.w, a10);
        a11 = __dp4a(x1a.x, w1a.x, a11); a11 = __dp4a(x1a.y, w1a.y, a11);
        a11 = __dp4a(x1a.z, w1a.z, a11); a11 = __dp4a(x1a.w, w1a.w, a11);

        a20 = __dp4a(x2a.x, w0a.x, a20); a20 = __dp4a(x2a.y, w0a.y, a20);
        a20 = __dp4a(x2a.z, w0a.z, a20); a20 = __dp4a(x2a.w, w0a.w, a20);
        a21 = __dp4a(x2a.x, w1a.x, a21); a21 = __dp4a(x2a.y, w1a.y, a21);
        a21 = __dp4a(x2a.z, w1a.z, a21); a21 = __dp4a(x2a.w, w1a.w, a21);

        a30 = __dp4a(x3a.x, w0a.x, a30); a30 = __dp4a(x3a.y, w0a.y, a30);
        a30 = __dp4a(x3a.z, w0a.z, a30); a30 = __dp4a(x3a.w, w0a.w, a30);
        a31 = __dp4a(x3a.x, w1a.x, a31); a31 = __dp4a(x3a.y, w1a.y, a31);
        a31 = __dp4a(x3a.z, w1a.z, a31); a31 = __dp4a(x3a.w, w1a.w, a31);
    }

    a00 = warp_sum_i32(a00); a01 = warp_sum_i32(a01);
    a10 = warp_sum_i32(a10); a11 = warp_sum_i32(a11);
    a20 = warp_sum_i32(a20); a21 = warp_sum_i32(a21);
    a30 = warp_sum_i32(a30); a31 = warp_sum_i32(a31);

    if (lane == 0) {
        int64_t val = static_cast<int64_t>(a00)
                    + (static_cast<int64_t>(a01) + static_cast<int64_t>(a10)) * 256LL
                    + (static_cast<int64_t>(a11) + static_cast<int64_t>(a20)) * 65536LL
                    + (static_cast<int64_t>(a21) + static_cast<int64_t>(a30)) * 16777216LL
                    + static_cast<int64_t>(a31) * 4294967296LL;
        if (bias != nullptr) val += bias[n];
        out[n] = val;
    }
}

template <int BM>
__global__ void dp4a_smallm_2x2_vec16_kernel(
    const int8_t* __restrict__ x0,
    const int8_t* __restrict__ x1,
    const int8_t* __restrict__ w0,
    const int8_t* __restrict__ w1,
    const int64_t* __restrict__ bias,
    int64_t* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t K
) {
    constexpr int WARPS_PER_BLOCK = 4;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t n = (int64_t)blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (n >= N) return;

    int64_t k_vec = K >> 4;
    const int4* __restrict__ w0_v = reinterpret_cast<const int4*>(w0 + n * K);
    const int4* __restrict__ w1_v = reinterpret_cast<const int4*>(w1 + n * K);
    int64_t bval = (bias != nullptr) ? bias[n] : 0LL;

    int64_t m_stride = (int64_t)gridDim.y * BM;
    for (int64_t m0 = (int64_t)blockIdx.y * BM; m0 < M; m0 += m_stride) {
        int32_t a00[BM], a01[BM], a10[BM], a11[BM];
#pragma unroll
        for (int i = 0; i < BM; ++i) {
            a00[i] = 0; a01[i] = 0; a10[i] = 0; a11[i] = 0;
        }
        int valid_m = static_cast<int>(M - m0);
        if (valid_m > BM) valid_m = BM;

        for (int64_t k = lane; k < k_vec; k += 32) {
            int4 w0a = __ldg(w0_v + k);
            int4 w1a = __ldg(w1_v + k);
#pragma unroll
            for (int i = 0; i < BM; ++i) {
                if (i < valid_m) {
                    int64_t off = (m0 + i) * K;
                    int4 x0a = __ldg(reinterpret_cast<const int4*>(x0 + off) + k);
                    int4 x1a = __ldg(reinterpret_cast<const int4*>(x1 + off) + k);

                    a00[i] = __dp4a(x0a.x, w0a.x, a00[i]); a00[i] = __dp4a(x0a.y, w0a.y, a00[i]);
                    a00[i] = __dp4a(x0a.z, w0a.z, a00[i]); a00[i] = __dp4a(x0a.w, w0a.w, a00[i]);
                    a01[i] = __dp4a(x0a.x, w1a.x, a01[i]); a01[i] = __dp4a(x0a.y, w1a.y, a01[i]);
                    a01[i] = __dp4a(x0a.z, w1a.z, a01[i]); a01[i] = __dp4a(x0a.w, w1a.w, a01[i]);
                    a10[i] = __dp4a(x1a.x, w0a.x, a10[i]); a10[i] = __dp4a(x1a.y, w0a.y, a10[i]);
                    a10[i] = __dp4a(x1a.z, w0a.z, a10[i]); a10[i] = __dp4a(x1a.w, w0a.w, a10[i]);
                    a11[i] = __dp4a(x1a.x, w1a.x, a11[i]); a11[i] = __dp4a(x1a.y, w1a.y, a11[i]);
                    a11[i] = __dp4a(x1a.z, w1a.z, a11[i]); a11[i] = __dp4a(x1a.w, w1a.w, a11[i]);
                }
            }
        }

#pragma unroll
        for (int i = 0; i < BM; ++i) {
            if (i < valid_m) {
                int32_t s00 = warp_sum_i32(a00[i]);
                int32_t s01 = warp_sum_i32(a01[i]);
                int32_t s10 = warp_sum_i32(a10[i]);
                int32_t s11 = warp_sum_i32(a11[i]);
                if (lane == 0) {
                    out[(m0 + i) * N + n] = static_cast<int64_t>(s00)
                                          + (static_cast<int64_t>(s01) + static_cast<int64_t>(s10)) * 256LL
                                          + static_cast<int64_t>(s11) * 65536LL
                                          + bval;
                }
            }
        }
    }
}

template <int BM>
__global__ void dp4a_smallm_4x2_vec16_kernel(
    const int8_t* __restrict__ x0,
    const int8_t* __restrict__ x1,
    const int8_t* __restrict__ x2,
    const int8_t* __restrict__ x3,
    const int8_t* __restrict__ w0,
    const int8_t* __restrict__ w1,
    const int64_t* __restrict__ bias,
    int64_t* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t K
) {
    constexpr int WARPS_PER_BLOCK = 4;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t n = (int64_t)blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (n >= N) return;

    int64_t k_vec = K >> 4;
    const int4* __restrict__ w0_v = reinterpret_cast<const int4*>(w0 + n * K);
    const int4* __restrict__ w1_v = reinterpret_cast<const int4*>(w1 + n * K);
    int64_t bval = (bias != nullptr) ? bias[n] : 0LL;

    int64_t m_stride = (int64_t)gridDim.y * BM;
    for (int64_t m0 = (int64_t)blockIdx.y * BM; m0 < M; m0 += m_stride) {
        int32_t a00[BM], a01[BM], a10[BM], a11[BM];
        int32_t a20[BM], a21[BM], a30[BM], a31[BM];
#pragma unroll
        for (int i = 0; i < BM; ++i) {
            a00[i] = 0; a01[i] = 0; a10[i] = 0; a11[i] = 0;
            a20[i] = 0; a21[i] = 0; a30[i] = 0; a31[i] = 0;
        }
        int valid_m = static_cast<int>(M - m0);
        if (valid_m > BM) valid_m = BM;

        for (int64_t k = lane; k < k_vec; k += 32) {
            int4 w0a = __ldg(w0_v + k);
            int4 w1a = __ldg(w1_v + k);
#pragma unroll
            for (int i = 0; i < BM; ++i) {
                if (i < valid_m) {
                    int64_t off = (m0 + i) * K;
                    int4 x0a = __ldg(reinterpret_cast<const int4*>(x0 + off) + k);
                    int4 x1a = __ldg(reinterpret_cast<const int4*>(x1 + off) + k);
                    int4 x2a = __ldg(reinterpret_cast<const int4*>(x2 + off) + k);
                    int4 x3a = __ldg(reinterpret_cast<const int4*>(x3 + off) + k);

                    a00[i] = __dp4a(x0a.x, w0a.x, a00[i]); a00[i] = __dp4a(x0a.y, w0a.y, a00[i]);
                    a00[i] = __dp4a(x0a.z, w0a.z, a00[i]); a00[i] = __dp4a(x0a.w, w0a.w, a00[i]);
                    a01[i] = __dp4a(x0a.x, w1a.x, a01[i]); a01[i] = __dp4a(x0a.y, w1a.y, a01[i]);
                    a01[i] = __dp4a(x0a.z, w1a.z, a01[i]); a01[i] = __dp4a(x0a.w, w1a.w, a01[i]);

                    a10[i] = __dp4a(x1a.x, w0a.x, a10[i]); a10[i] = __dp4a(x1a.y, w0a.y, a10[i]);
                    a10[i] = __dp4a(x1a.z, w0a.z, a10[i]); a10[i] = __dp4a(x1a.w, w0a.w, a10[i]);
                    a11[i] = __dp4a(x1a.x, w1a.x, a11[i]); a11[i] = __dp4a(x1a.y, w1a.y, a11[i]);
                    a11[i] = __dp4a(x1a.z, w1a.z, a11[i]); a11[i] = __dp4a(x1a.w, w1a.w, a11[i]);

                    a20[i] = __dp4a(x2a.x, w0a.x, a20[i]); a20[i] = __dp4a(x2a.y, w0a.y, a20[i]);
                    a20[i] = __dp4a(x2a.z, w0a.z, a20[i]); a20[i] = __dp4a(x2a.w, w0a.w, a20[i]);
                    a21[i] = __dp4a(x2a.x, w1a.x, a21[i]); a21[i] = __dp4a(x2a.y, w1a.y, a21[i]);
                    a21[i] = __dp4a(x2a.z, w1a.z, a21[i]); a21[i] = __dp4a(x2a.w, w1a.w, a21[i]);

                    a30[i] = __dp4a(x3a.x, w0a.x, a30[i]); a30[i] = __dp4a(x3a.y, w0a.y, a30[i]);
                    a30[i] = __dp4a(x3a.z, w0a.z, a30[i]); a30[i] = __dp4a(x3a.w, w0a.w, a30[i]);
                    a31[i] = __dp4a(x3a.x, w1a.x, a31[i]); a31[i] = __dp4a(x3a.y, w1a.y, a31[i]);
                    a31[i] = __dp4a(x3a.z, w1a.z, a31[i]); a31[i] = __dp4a(x3a.w, w1a.w, a31[i]);
                }
            }
        }

#pragma unroll
        for (int i = 0; i < BM; ++i) {
            if (i < valid_m) {
                int32_t s00 = warp_sum_i32(a00[i]); int32_t s01 = warp_sum_i32(a01[i]);
                int32_t s10 = warp_sum_i32(a10[i]); int32_t s11 = warp_sum_i32(a11[i]);
                int32_t s20 = warp_sum_i32(a20[i]); int32_t s21 = warp_sum_i32(a21[i]);
                int32_t s30 = warp_sum_i32(a30[i]); int32_t s31 = warp_sum_i32(a31[i]);
                if (lane == 0) {
                    out[(m0 + i) * N + n] = static_cast<int64_t>(s00)
                                          + (static_cast<int64_t>(s01) + static_cast<int64_t>(s10)) * 256LL
                                          + (static_cast<int64_t>(s11) + static_cast<int64_t>(s20)) * 65536LL
                                          + (static_cast<int64_t>(s21) + static_cast<int64_t>(s30)) * 16777216LL
                                          + static_cast<int64_t>(s31) * 4294967296LL
                                          + bval;
                }
            }
        }
    }
}

template <int X_LIMBS>
__global__ void dp4a_generic_kernel(
    const int8_t* __restrict__ x_limbs,
    const int8_t* __restrict__ w0,
    const int8_t* __restrict__ w1,
    const int64_t* __restrict__ bias,
    int64_t* __restrict__ out,
    int64_t M,
    int64_t N,
    int64_t K
) {
    constexpr int WARPS_PER_BLOCK = 4;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int64_t n = (int64_t)blockIdx.x * WARPS_PER_BLOCK + warp_id;
    if (n >= N) return;

    int64_t mk = M * K;
    const int8_t* w0_row = w0 + n * K;
    const int8_t* w1_row = w1 + n * K;
    int64_t bval = (bias != nullptr) ? bias[n] : 0LL;

    for (int64_t m = blockIdx.y; m < M; m += gridDim.y) {
        const int8_t* x0_row = x_limbs + m * K;
        const int8_t* x1_row = x_limbs + mk + m * K;
        const int8_t* x2_row = (X_LIMBS == 4) ? (x_limbs + 2 * mk + m * K) : nullptr;
        const int8_t* x3_row = (X_LIMBS == 4) ? (x_limbs + 3 * mk + m * K) : nullptr;

        int32_t a00 = 0, a01 = 0, a10 = 0, a11 = 0;
        int32_t a20 = 0, a21 = 0, a30 = 0, a31 = 0;

        bool aligned4 = ((K & 3) == 0)
            && ((reinterpret_cast<uintptr_t>(w0_row) & 3) == 0)
            && ((reinterpret_cast<uintptr_t>(w1_row) & 3) == 0)
            && ((reinterpret_cast<uintptr_t>(x0_row) & 3) == 0)
            && ((reinterpret_cast<uintptr_t>(x1_row) & 3) == 0)
            && (X_LIMBS == 2 || (((reinterpret_cast<uintptr_t>(x2_row) & 3) == 0)
                              && ((reinterpret_cast<uintptr_t>(x3_row) & 3) == 0)));

        if (aligned4) {
            int64_t k4 = K >> 2;
            const int32_t* w0_i = reinterpret_cast<const int32_t*>(w0_row);
            const int32_t* w1_i = reinterpret_cast<const int32_t*>(w1_row);
            const int32_t* x0_i = reinterpret_cast<const int32_t*>(x0_row);
            const int32_t* x1_i = reinterpret_cast<const int32_t*>(x1_row);
            const int32_t* x2_i = (X_LIMBS == 4) ? reinterpret_cast<const int32_t*>(x2_row) : nullptr;
            const int32_t* x3_i = (X_LIMBS == 4) ? reinterpret_cast<const int32_t*>(x3_row) : nullptr;
            for (int64_t k = lane; k < k4; k += 32) {
                int32_t w0v = w0_i[k];
                int32_t w1v = w1_i[k];
                int32_t x0v = x0_i[k];
                int32_t x1v = x1_i[k];
                a00 = __dp4a(x0v, w0v, a00);
                a01 = __dp4a(x0v, w1v, a01);
                a10 = __dp4a(x1v, w0v, a10);
                a11 = __dp4a(x1v, w1v, a11);
                if constexpr (X_LIMBS == 4) {
                    int32_t x2v = x2_i[k];
                    int32_t x3v = x3_i[k];
                    a20 = __dp4a(x2v, w0v, a20);
                    a21 = __dp4a(x2v, w1v, a21);
                    a30 = __dp4a(x3v, w0v, a30);
                    a31 = __dp4a(x3v, w1v, a31);
                }
            }
        } else {
            for (int64_t k = lane; k < K; k += 32) {
                int32_t w0v = static_cast<int32_t>(w0_row[k]);
                int32_t w1v = static_cast<int32_t>(w1_row[k]);
                int32_t x0v = static_cast<int32_t>(x0_row[k]);
                int32_t x1v = static_cast<int32_t>(x1_row[k]);
                a00 += x0v * w0v;
                a01 += x0v * w1v;
                a10 += x1v * w0v;
                a11 += x1v * w1v;
                if constexpr (X_LIMBS == 4) {
                    int32_t x2v = static_cast<int32_t>(x2_row[k]);
                    int32_t x3v = static_cast<int32_t>(x3_row[k]);
                    a20 += x2v * w0v;
                    a21 += x2v * w1v;
                    a30 += x3v * w0v;
                    a31 += x3v * w1v;
                }
            }
        }

        a00 = warp_sum_i32(a00); a01 = warp_sum_i32(a01);
        a10 = warp_sum_i32(a10); a11 = warp_sum_i32(a11);
        if constexpr (X_LIMBS == 4) {
            a20 = warp_sum_i32(a20); a21 = warp_sum_i32(a21);
            a30 = warp_sum_i32(a30); a31 = warp_sum_i32(a31);
        }

        if (lane == 0) {
            int64_t val = static_cast<int64_t>(a00)
                        + (static_cast<int64_t>(a01) + static_cast<int64_t>(a10)) * 256LL
                        + static_cast<int64_t>(a11) * 65536LL;
            if constexpr (X_LIMBS == 4) {
                val += static_cast<int64_t>(a20) * 65536LL
                     + (static_cast<int64_t>(a21) + static_cast<int64_t>(a30)) * 16777216LL
                     + static_cast<int64_t>(a31) * 4294967296LL;
            }
            out[m * N + n] = val + bval;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Fused int64 recombination (+ optional bias) epilogue for cublasLt path
// ---------------------------------------------------------------------------

__global__ void recombine_2x2_kernel(
    const int32_t* __restrict__ c0,
    const int32_t* __restrict__ c1,
    const int64_t* __restrict__ bias,
    int64_t* __restrict__ out,
    int64_t M,
    int64_t N_chunk,
    int64_t N_pad,
    int64_t N_total,
    int64_t n_offset
) {
    int64_t total = M * N_chunk;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t m_stride = M * N_pad;
    for (int64_t i = idx; i < total; i += stride) {
        int64_t m = i / N_chunk;
        int64_t nc = i - m * N_chunk;
        int64_t off0 = m * N_pad + nc;
        int64_t off1 = off0 + m_stride;
        int64_t p00 = static_cast<int64_t>(c0[off0]);
        int64_t p10 = static_cast<int64_t>(c0[off1]);
        int64_t p01 = static_cast<int64_t>(c1[off0]);
        int64_t p11 = static_cast<int64_t>(c1[off1]);
        int64_t val = p00 + (p01 + p10) * 256LL + p11 * 65536LL;
        int64_t n = n_offset + nc;
        if (bias != nullptr) val += bias[n];
        out[m * N_total + n] = val;
    }
}

__global__ void recombine_4x2_kernel(
    const int32_t* __restrict__ c0,
    const int32_t* __restrict__ c1,
    const int64_t* __restrict__ bias,
    int64_t* __restrict__ out,
    int64_t M,
    int64_t N_chunk,
    int64_t N_pad,
    int64_t N_total,
    int64_t n_offset
) {
    int64_t total = M * N_chunk;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t m_stride = M * N_pad;
    for (int64_t i = idx; i < total; i += stride) {
        int64_t m = i / N_chunk;
        int64_t nc = i - m * N_chunk;
        int64_t off0 = m * N_pad + nc;
        int64_t off1 = off0 + m_stride;
        int64_t off2 = off1 + m_stride;
        int64_t off3 = off2 + m_stride;
        int64_t p00 = static_cast<int64_t>(c0[off0]);
        int64_t p10 = static_cast<int64_t>(c0[off1]);
        int64_t p20 = static_cast<int64_t>(c0[off2]);
        int64_t p30 = static_cast<int64_t>(c0[off3]);
        int64_t p01 = static_cast<int64_t>(c1[off0]);
        int64_t p11 = static_cast<int64_t>(c1[off1]);
        int64_t p21 = static_cast<int64_t>(c1[off2]);
        int64_t p31 = static_cast<int64_t>(c1[off3]);
        int64_t val = p00
                    + (p01 + p10) * 256LL
                    + (p11 + p20) * 65536LL
                    + (p21 + p30) * 16777216LL
                    + p31 * 4294967296LL;
        int64_t n = n_offset + nc;
        if (bias != nullptr) val += bias[n];
        out[m * N_total + n] = val;
    }
}

// ---------------------------------------------------------------------------
// 4. Thread-safe, scratch-free cublasLt handle + heuristic cache
// ---------------------------------------------------------------------------

struct AlgoKey {
    int device;
    int64_t M_s;
    int64_t N;
    int64_t K;
    size_t ws_bytes;
    bool operator==(const AlgoKey& o) const {
        return device == o.device && M_s == o.M_s && N == o.N && K == o.K && ws_bytes == o.ws_bytes;
    }
};

struct AlgoKeyHash {
    size_t operator()(const AlgoKey& k) const {
        size_t h = std::hash<int>()(k.device);
        h ^= std::hash<int64_t>()(k.M_s) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>()(k.N) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<int64_t>()(k.K) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<size_t>()(k.ws_bytes) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

class CublasLtCache {
public:
    static CublasLtCache& instance() {
        static CublasLtCache mgr;
        return mgr;
    }

    cublasLtHandle_t get_handle(int device) {
        std::lock_guard<std::mutex> lock(mu_);
        auto it = handles_.find(device);
        if (it != handles_.end()) return it->second;
        cublasLtHandle_t h = nullptr;
        if (cublasLtCreate(&h) != CUBLAS_STATUS_SUCCESS) return nullptr;
        handles_[device] = h;
        return h;
    }

    // All three pointers A_row, B_row, C_row MUST be >=256-byte aligned (enforced below).
    bool gemm_i8_i32(
        int device,
        const int8_t* A_row,
        const int8_t* B_row,
        int32_t* C_row,
        int64_t M_s,
        int64_t N,
        int64_t K,
        void* workspace,
        size_t ws_bytes,
        cudaStream_t stream
    ) {
        if (((reinterpret_cast<uintptr_t>(A_row) & 255) != 0) ||
            ((reinterpret_cast<uintptr_t>(B_row) & 255) != 0) ||
            ((reinterpret_cast<uintptr_t>(C_row) & 255) != 0)) {
            return false;
        }
        if (workspace != nullptr && ((reinterpret_cast<uintptr_t>(workspace) & 255) != 0)) {
            return false;
        }

        cublasLtHandle_t handle = get_handle(device);
        if (!handle) return false;

        cublasLtMatmulDesc_t op_desc = nullptr;
        cublasLtMatrixLayout_t a_desc = nullptr;
        cublasLtMatrixLayout_t b_desc = nullptr;
        cublasLtMatrixLayout_t c_desc = nullptr;
        bool ok = false;

        do {
            if (cublasLtMatmulDescCreate(&op_desc, CUBLAS_COMPUTE_32I, CUDA_R_32I) != CUBLAS_STATUS_SUCCESS)
                break;
            cublasOperation_t transA = CUBLAS_OP_T;
            cublasOperation_t transB = CUBLAS_OP_N;
            if (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &transA, sizeof(transA)) != CUBLAS_STATUS_SUCCESS)
                break;
            if (cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &transB, sizeof(transB)) != CUBLAS_STATUS_SUCCESS)
                break;

            if (cublasLtMatrixLayoutCreate(&a_desc, CUDA_R_8I, K, N, K) != CUBLAS_STATUS_SUCCESS)
                break;
            if (cublasLtMatrixLayoutCreate(&b_desc, CUDA_R_8I, K, M_s, K) != CUBLAS_STATUS_SUCCESS)
                break;
            if (cublasLtMatrixLayoutCreate(&c_desc, CUDA_R_32I, N, M_s, N) != CUBLAS_STATUS_SUCCESS)
                break;

            AlgoKey key{device, M_s, N, K, ws_bytes};
            cublasLtMatmulAlgo_t algo;
            bool have_algo = false;
            {
                std::lock_guard<std::mutex> lock(mu_);
                auto it = algo_cache_.find(key);
                if (it != algo_cache_.end()) {
                    algo = it->second;
                    have_algo = true;
                }
            }

            if (!have_algo) {
                cublasLtMatmulPreference_t pref = nullptr;
                if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) break;
                uint32_t min_align = 256;
                cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
                cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES, &min_align, sizeof(min_align));
                cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES, &min_align, sizeof(min_align));
                cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES, &min_align, sizeof(min_align));
                cublasLtMatmulPreferenceSetAttribute(
                    pref, CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES, &min_align, sizeof(min_align));

                cublasLtMatmulHeuristicResult_t res[4];
                int returned = 0;
                cublasStatus_t st = cublasLtMatmulAlgoGetHeuristic(
                    handle, op_desc, a_desc, b_desc, c_desc, c_desc, pref, 4, res, &returned);
                cublasLtMatmulPreferenceDestroy(pref);
                if (st != CUBLAS_STATUS_SUCCESS || returned == 0) break;
                algo = res[0].algo;
                {
                    std::lock_guard<std::mutex> lock(mu_);
                    algo_cache_[key] = algo;
                }
            }

            int32_t alpha = 1;
            int32_t beta = 0;
            cublasStatus_t run_st = cublasLtMatmul(
                handle, op_desc, &alpha,
                B_row, a_desc,
                A_row, b_desc,
                &beta,
                C_row, c_desc,
                C_row, c_desc,
                &algo,
                workspace, ws_bytes,
                stream
            );
            ok = (run_st == CUBLAS_STATUS_SUCCESS);
        } while (false);

        if (c_desc) cublasLtMatrixLayoutDestroy(c_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (op_desc) cublasLtMatmulDescDestroy(op_desc);
        return ok;
    }

private:
    std::mutex mu_;
    std::unordered_map<int, cublasLtHandle_t> handles_;
    std::unordered_map<AlgoKey, cublasLtMatmulAlgo_t, AlgoKeyHash> algo_cache_;
};

static inline int grid_1d(int64_t total, int threads = 256) {
    int64_t blocks = (total + threads - 1) / threads;
    if (blocks > 65535) blocks = 65535;
    return static_cast<int>(blocks);
}

static inline uint32_t cap_grid_y(int64_t y) {
    return static_cast<uint32_t>(std::min<int64_t>(std::max<int64_t>(1, y), 65535));
}

bool launch_split_x(
    const void* x_ptr,
    int x_dtype_code,
    int8_t* x_limbs,
    int x_limbs_n,
    int64_t M,
    int64_t K,
    int64_t K_pad,
    cudaStream_t stream
) {
    int64_t plane = M * K_pad;
    if (plane == 0) return true;
    int blocks = grid_1d(plane, 256);
    int8_t* p0 = x_limbs;
    int8_t* p1 = p0 + plane;
    if (x_limbs_n == 2) {
        if (K == K_pad) {
            switch (x_dtype_code) {
                case 0: split_2limb_kernel<int8_t><<<blocks, 256, 0, stream>>>((const int8_t*)x_ptr, p0, p1, plane); break;
                case 1: split_2limb_kernel<uint8_t><<<blocks, 256, 0, stream>>>((const uint8_t*)x_ptr, p0, p1, plane); break;
                case 2: split_2limb_kernel<int16_t><<<blocks, 256, 0, stream>>>((const int16_t*)x_ptr, p0, p1, plane); break;
                case 3: split_2limb_kernel<int32_t><<<blocks, 256, 0, stream>>>((const int32_t*)x_ptr, p0, p1, plane); break;
                case 4: split_2limb_kernel<int64_t><<<blocks, 256, 0, stream>>>((const int64_t*)x_ptr, p0, p1, plane); break;
                default: return false;
            }
        } else {
            switch (x_dtype_code) {
                case 0: split_2limb_padded_kernel<int8_t><<<blocks, 256, 0, stream>>>((const int8_t*)x_ptr, p0, p1, M, K, K_pad); break;
                case 1: split_2limb_padded_kernel<uint8_t><<<blocks, 256, 0, stream>>>((const uint8_t*)x_ptr, p0, p1, M, K, K_pad); break;
                case 2: split_2limb_padded_kernel<int16_t><<<blocks, 256, 0, stream>>>((const int16_t*)x_ptr, p0, p1, M, K, K_pad); break;
                case 3: split_2limb_padded_kernel<int32_t><<<blocks, 256, 0, stream>>>((const int32_t*)x_ptr, p0, p1, M, K, K_pad); break;
                case 4: split_2limb_padded_kernel<int64_t><<<blocks, 256, 0, stream>>>((const int64_t*)x_ptr, p0, p1, M, K, K_pad); break;
                default: return false;
            }
        }
    } else if (x_limbs_n == 4) {
        int8_t* p2 = p1 + plane;
        int8_t* p3 = p2 + plane;
        switch (x_dtype_code) {
            case 0: split_4limb_padded_kernel<int8_t><<<blocks, 256, 0, stream>>>((const int8_t*)x_ptr, p0, p1, p2, p3, M, K, K_pad); break;
            case 1: split_4limb_padded_kernel<uint8_t><<<blocks, 256, 0, stream>>>((const uint8_t*)x_ptr, p0, p1, p2, p3, M, K, K_pad); break;
            case 2: split_4limb_padded_kernel<int16_t><<<blocks, 256, 0, stream>>>((const int16_t*)x_ptr, p0, p1, p2, p3, M, K, K_pad); break;
            case 3: split_4limb_padded_kernel<int32_t><<<blocks, 256, 0, stream>>>((const int32_t*)x_ptr, p0, p1, p2, p3, M, K, K_pad); break;
            case 4: split_4limb_padded_kernel<int64_t><<<blocks, 256, 0, stream>>>((const int64_t*)x_ptr, p0, p1, p2, p3, M, K, K_pad); break;
            default: return false;
        }
    } else {
        return false;
    }
    return true;
}

void launch_dp4a_path(
    const int8_t* x0,
    const int8_t* w0,
    const int8_t* w1,
    const int64_t* bias_ptr,
    int64_t* out_p,
    int x_limbs_n,
    int64_t M,
    int64_t N,
    int64_t K,
    cudaStream_t stream
) {
    constexpr int WARPS_PER_BLOCK = 4;
    constexpr int THREADS = WARPS_PER_BLOCK * 32;
    uint32_t grid_x = static_cast<uint32_t>((N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK);

    const int8_t* x1 = x0 + M * K;

    bool vec16_ok = ((K & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(x0) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(x1) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(w0) & 15) == 0)
        && ((reinterpret_cast<uintptr_t>(w1) & 15) == 0);

    if (vec16_ok && x_limbs_n == 2) {
        if (M == 1) {
            dp4a_gemv_2x2_vec16_kernel<<<dim3(grid_x, 1), THREADS, 0, stream>>>(
                x0, x1, w0, w1, bias_ptr, out_p, N, K);
            return;
        } else if (M <= 4) {
            constexpr int BM = 4;
            dp4a_smallm_2x2_vec16_kernel<BM><<<dim3(grid_x, 1), THREADS, 0, stream>>>(
                x0, x1, w0, w1, bias_ptr, out_p, M, N, K);
            return;
        } else {
            constexpr int BM = 8;
            uint32_t grid_y = cap_grid_y((M + BM - 1) / BM);
            dp4a_smallm_2x2_vec16_kernel<BM><<<dim3(grid_x, grid_y), THREADS, 0, stream>>>(
                x0, x1, w0, w1, bias_ptr, out_p, M, N, K);
            return;
        }
    }

    if (vec16_ok && x_limbs_n == 4) {
        const int8_t* x2 = x1 + M * K;
        const int8_t* x3 = x2 + M * K;
        if (((reinterpret_cast<uintptr_t>(x2) & 15) == 0) &&
            ((reinterpret_cast<uintptr_t>(x3) & 15) == 0)) {
            if (M == 1) {
                dp4a_gemv_4x2_vec16_kernel<<<dim3(grid_x, 1), THREADS, 0, stream>>>(
                    x0, x1, x2, x3, w0, w1, bias_ptr, out_p, N, K);
                return;
            } else {
                constexpr int BM = 2;
                uint32_t grid_y = cap_grid_y((M + BM - 1) / BM);
                dp4a_smallm_4x2_vec16_kernel<BM><<<dim3(grid_x, grid_y), THREADS, 0, stream>>>(
                    x0, x1, x2, x3, w0, w1, bias_ptr, out_p, M, N, K);
                return;
            }
        }
    }

    uint32_t grid_y = cap_grid_y(M);
    if (x_limbs_n == 2) {
        dp4a_generic_kernel<2><<<dim3(grid_x, grid_y), THREADS, 0, stream>>>(
            x0, w0, w1, bias_ptr, out_p, M, N, K);
    } else {
        dp4a_generic_kernel<4><<<dim3(grid_x, grid_y), THREADS, 0, stream>>>(
            x0, w0, w1, bias_ptr, out_p, M, N, K);
    }
}

}  // namespace

extern "C" {

// Splits contiguous integral tensor (dtype_code: 0=i8, 1=u8, 2=i16, 3=i32, 4=i64)
// of `total` elements into separate `out_lo` and `out_hi` buffers (each int8[total]).
int fp_split_2limb(
    int device,
    const void* src,
    int dtype_code,
    int8_t* out_lo,
    int8_t* out_hi,
    int64_t total,
    void* stream_ptr
) {
    if (total <= 0) return 0;
    ScopedDeviceGuard guard(device);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    int blocks = grid_1d(total, 256);
    switch (dtype_code) {
        case 0: split_2limb_kernel<int8_t><<<blocks, 256, 0, stream>>>((const int8_t*)src, out_lo, out_hi, total); break;
        case 1: split_2limb_kernel<uint8_t><<<blocks, 256, 0, stream>>>((const uint8_t*)src, out_lo, out_hi, total); break;
        case 2: split_2limb_kernel<int16_t><<<blocks, 256, 0, stream>>>((const int16_t*)src, out_lo, out_hi, total); break;
        case 3: split_2limb_kernel<int32_t><<<blocks, 256, 0, stream>>>((const int32_t*)src, out_lo, out_hi, total); break;
        case 4: split_2limb_kernel<int64_t><<<blocks, 256, 0, stream>>>((const int64_t*)src, out_lo, out_hi, total); break;
        default: return -1;
    }
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -2;
}

// Path 1 (dp4a): caller passes stream-safe `x_limbs_buf` of size `x_limbs_n * M * K` bytes.
int fp_dp4a_matmul_presplit(
    int device,
    const void* x_ptr,
    int x_dtype_code,
    int8_t* x_limbs_buf,
    const int8_t* w_lo,
    const int8_t* w_hi,
    const int64_t* bias_ptr,
    int64_t* out_ptr,
    int64_t M,
    int64_t N,
    int64_t K,
    int x_limbs_n,
    void* stream_ptr
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (K > 65536 || (x_limbs_n != 2 && x_limbs_n != 4)) return -1;
    ScopedDeviceGuard guard(device);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (!launch_split_x(x_ptr, x_dtype_code, x_limbs_buf, x_limbs_n, M, K, K, stream)) return -4;
    launch_dp4a_path(x_limbs_buf, w_lo, w_hi, bias_ptr, out_ptr, x_limbs_n, M, N, K, stream);
    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -6;
}

// Path 2 (cublasLt Tensor Cores) chunked helper:
// All scratch buffers are caller-allocated via PyTorch's stream-ordered caching allocator
// (each guaranteed >=256-byte aligned, stream-safe, thread-safe, CUDA-graph-capture-safe):
//   - x_limbs_buf: int8[x_limbs_n * M * K_pad] (>=256B aligned)
//   - c0_buf, c1_buf: TWO separate int32[x_limbs_n * M * max_nc_pad] buffers (>=256B aligned)
//   - w0_pad_buf, w1_pad_buf: nullable; TWO separate int8[max_nc_pad * K_pad] buffers (>=256B aligned)
//     used whenever K != K_pad, nc != nc_pad, or slice pointer alignment < 256B.
//   - lt_ws: caller-allocated workspace buffer of size `lt_ws_bytes` (>=256B aligned).
// Returns 0 on success, 1 if cublasLt has no algo (caller should fall back to dp4a), <0 on error.
int fp_cublaslt_matmul_presplit(
    int device,
    const void* x_ptr,
    int x_dtype_code,
    int8_t* x_limbs_buf,
    const int8_t* w_lo,
    const int8_t* w_hi,
    int8_t* w0_pad_buf,
    int8_t* w1_pad_buf,
    int32_t* c0_buf,
    int32_t* c1_buf,
    void* lt_ws,
    size_t lt_ws_bytes,
    const int64_t* bias_ptr,
    int64_t* out_ptr,
    int64_t M,
    int64_t N,
    int64_t K,
    int64_t K_pad,
    int64_t n_chunk_size,
    int x_limbs_n,
    void* stream_ptr
) {
    if (M <= 0 || N <= 0 || K <= 0) return 0;
    if (K > 65536 || (x_limbs_n != 2 && x_limbs_n != 4) || (K_pad & 15) != 0 || K_pad < K) return -1;

    ScopedDeviceGuard guard(device);
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(stream_ptr);
    if (!launch_split_x(x_ptr, x_dtype_code, x_limbs_buf, x_limbs_n, M, K, K_pad, stream)) return -4;

    int64_t M_s = static_cast<int64_t>(x_limbs_n) * M;
    auto& mgr = CublasLtCache::instance();

    for (int64_t n_off = 0; n_off < N; n_off += n_chunk_size) {
        int64_t nc = std::min<int64_t>(n_chunk_size, N - n_off);
        int64_t nc_pad = (nc + 3) & ~3LL;

        const int8_t* w0_slice = w_lo + n_off * K;
        const int8_t* w1_slice = w_hi + n_off * K;
        bool direct_ok = (K == K_pad) && (nc == nc_pad)
            && ((reinterpret_cast<uintptr_t>(w0_slice) & 255) == 0)
            && ((reinterpret_cast<uintptr_t>(w1_slice) & 255) == 0);

        const int8_t* w0_ptr = nullptr;
        const int8_t* w1_ptr = nullptr;
        if (direct_ok) {
            w0_ptr = w0_slice;
            w1_ptr = w1_slice;
        } else {
            if (!w0_pad_buf || !w1_pad_buf) return -3;
            int blocks = grid_1d(nc_pad * K_pad, 256);
            pad_int8_2d_kernel<<<blocks, 256, 0, stream>>>(w0_slice, w0_pad_buf, nc, K, nc_pad, K_pad);
            pad_int8_2d_kernel<<<blocks, 256, 0, stream>>>(w1_slice, w1_pad_buf, nc, K, nc_pad, K_pad);
            w0_ptr = w0_pad_buf;
            w1_ptr = w1_pad_buf;
        }

        bool ok0 = mgr.gemm_i8_i32(device, x_limbs_buf, w0_ptr, c0_buf, M_s, nc_pad, K_pad, lt_ws, lt_ws_bytes, stream);
        bool ok1 = ok0 && mgr.gemm_i8_i32(device, x_limbs_buf, w1_ptr, c1_buf, M_s, nc_pad, K_pad, lt_ws, lt_ws_bytes, stream);
        if (!ok1) {
            return 1;  // No cublasLt algo: caller falls back cleanly to exact dp4a path
        }

        int rblocks = grid_1d(M * nc, 256);
        if (x_limbs_n == 2) {
            recombine_2x2_kernel<<<rblocks, 256, 0, stream>>>(
                c0_buf, c1_buf, bias_ptr, out_ptr, M, nc, nc_pad, N, n_off);
        } else {
            recombine_4x2_kernel<<<rblocks, 256, 0, stream>>>(
                c0_buf, c1_buf, bias_ptr, out_ptr, M, nc, nc_pad, N, n_off);
        }
    }

    return (cudaPeekAtLastError() == cudaSuccess) ? 0 : -5;
}

}  // extern "C"
