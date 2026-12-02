// Copyright 2026 Anthropic PBC
// SPDX-License-Identifier: Apache-2.0

// Counts 16-bit lookup keys, for a lookup argument's multiplicities (how often each table row is
// used). A key is a row number in a lookup table of 2^16 rows. An identity is a part of a lookup's
// keys that is counted separately. Include prover/common/common.h (u32, CK, CK_ATTRIBUTE) first.
//
// Public sources: N. Sakharnykh, "GPU Pro Tip: Fast Histograms Using Shared Atomics on Maxwell"
// (NVIDIA Technical Blog, 2015): a shared-memory histogram per thread block, by atomics; a second
// kernel adds these histograms. V. Podlozhnyuk, "Histogram calculation in OpenCL" (NVIDIA, 2009):
// sub-histograms in local memory. AMD, HIP documentation, "Atomic operations: Histogram tutorial"
// (https://rocm.docs.amd.com/projects/HIP/en/latest/tutorial/programming-patterns/atomic_operations_histogram.html):
// "Use fast, low-latency shared memory to aggregate partial results within a block before issuing a
// single atomic update to global memory."; here each block adds its counts that way, in the same
// kernel. See also, for Sakharnykh's post:
// https://developer.nvidia.com/blog/gpu-pro-tip-fast-histograms-using-shared-atomics-maxwell/.
#pragma once
// outAll[(b << 16) + key] += the number of times that key occurs among identity b's keys.
// keys: for each identity in turn, nvb uint4 values of eight keys. bpi: thread blocks per identity.
// ForestTable::counts() (prover/hiding/forest_table.cuh) uses one identity: all the keys that it is
// given go into one histogram.
// 65536 u32 counters exceed a block's shared memory, so a block reads its keys twice, once for each
// half of the key range. Launch the kernel through count_keys16(), which allows it 131072 bytes.
// Not checked: `keys` must be 16-byte aligned (the caller casts it from uint16_t *); a count wraps
// at 2^32. h_idk() (prover/hiding/product_test.cuh) counts keys of lookup tables with fewer rows.
// Public sources for the techniques of this routine (for the histogram see also the file's head).
// The idea is public: a shared-memory histogram per thread block, merged by global atomics: NVIDIA,
// "CUDA Programming Guide", page "Writing SIMT Kernels", "Distributed Shared Memory",
// https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/writing-cuda-kernels.html.
// That the counters in shared memory are updated by atomic operations is public too: Sakharnykh's
// post, cited at the file's head.
// The idea is public: several passes over the input, each of which updates only one range of the
// bins: T. Henriksen, S. Hellfritzsch, P. Sadayappan, C. Oancea, "Compiling Generalized Histograms
// for GPU", SC20, 2020, sections I and III, https://futhark-lang.org/publications/sc20.pdf.
// The idea is public: vectorized memory access, one load for several narrow values: "CUDA Pro Tip:
// Increase Performance with Vectorized Memory Access", a post on NVIDIA's developer blog,
// https://developer.nvidia.com/blog/cuda-pro-tip-increase-performance-with-vectorized-memory-access/;
// NVIDIA, CUTLASS documentation, "Fundamental Types", "AlignedArray",
// https://docs.nvidia.com/cutlass/media/docs/cpp/fundamental_types.html.
// The compiler hint and the loop form are public: #pragma unroll: NVIDIA, "CUDA Programming Guide",
// page "C/C++ Language Extensions", "#pragma unroll",
// https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/cpp-language-extensions.html;
// the block-stride loop: shown in a listing on the page "Writing SIMT Kernels", cited above.
__global__ void k_count_keys16(const uint4 *keys, size_t nvb, int bpi, int kbits, u32 *outAll) {
  extern __shared__ u32 bins[];
  const int b = blockIdx.x / bpi, w = blockIdx.x % bpi;
  const uint4 *kb = keys + (size_t)b * nvb;
  const u32 mask = (1u << kbits) - 1u;
  const u32 passes = 1u << (kbits - 14);
  u32 *out = outAll + ((size_t)b << kbits);
  for (u32 part = 0; part < passes; part++) {
    for (int i = threadIdx.x; i < 16384; i += blockDim.x) bins[i] = 0;
    __syncthreads();
    for (size_t i = w * (size_t)blockDim.x + threadIdx.x; i < nvb; i += (size_t)bpi * blockDim.x) {
      uint4 v = kb[i];
      u32 x[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
      for (int a = 0; a < 8; a++) {
        const u32 k = (x[a >> 1] >> (16 * (a & 1))) & mask;
        if ((k >> 14) == part) atomicAdd(&bins[k & 16383u], 1u);
      }
    }
    __syncthreads();
    for (int c = threadIdx.x; c < 16384; c += blockDim.x) atomicAdd(&out[(part << 14) + c], bins[c]);
    __syncthreads();
  }
}
// Launches k_count_keys16(); exits if the launch is rejected. `out`: the kernel's outAll; zero it
// first. Uses 65536 bytes of dynamic shared memory (fits 99 KiB opt-in devices).
static inline void count_keys_k(const uint4 *keys, size_t nvb, int bpi, int identities, int kbits, u32 *out, cudaStream_t stream) {
  static const bool once = [] {
    CK_ATTRIBUTE(k_count_keys16, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536);
    return true;
  }();
  (void)once;
  k_count_keys16<<<identities * bpi, 1024, 65536, stream>>>(keys, nvb, bpi, kbits, out);
  CK(cudaGetLastError());
}
static inline void count_keys16(const uint4 *keys, size_t nvb, int bpi, int identities, u32 *out, cudaStream_t stream) {
  count_keys_k(keys, nvb, bpi, identities, 16, out, stream);
}
