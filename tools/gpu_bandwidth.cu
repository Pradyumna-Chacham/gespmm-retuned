// STREAM-style GPU memory bandwidth with a footprint sweep (G5, docs/review/GPU.md; GPU twin of tools/stream_bench.c, D-183).
//   nvcc -O3 -std=c++17 -gencode arch=compute_86,code=sm_86 ... tools/gpu_bandwidth.cu -o build-arc/gpu_bandwidth
//   ./build-arc/gpu_bandwidth > gpu_bandwidth.csv
// Kernels: copy c=a, scale b=s*c, add c=a+b, triad a=b+s*c, read-only (sum, kept live), write-only. All use float4
// loads/stores and a grid-stride loop on a grid of SMs x 8 blocks of 256 threads. Bytes follow STREAM: copy/scale count
// 2 arrays, add/triad 3, read-only/write-only 1 (write-allocate traffic is not counted).
// Footprint sweep: bytes per array 1 MiB .. 1 GiB, x2 per step. Small footprints sit in L2 (plateau), and the knee at the
// L2 size shows why warm-L2 timing flatters the SpMM numbers. Each point: 3 warm-ups, best and mean of 20 timed repetitions
// (CUDA events). The triad result is checked after the sweep.
// Output (stdout CSV): gpu,sms,l2_mb,kernel,bytes_per_array,best_gbps,avg_gbps.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#define CK(x)                                                                                    \
  do {                                                                                           \
    cudaError_t e_ = (x);                                                                        \
    if (e_ != cudaSuccess) {                                                                     \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(1);                                                                              \
    }                                                                                            \
  } while (0)

__global__ void k_copy(const float4* __restrict__ a, float4* __restrict__ c, size_t n) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) c[i] = a[i];
}
__global__ void k_scale(float4* __restrict__ b, const float4* __restrict__ c, float s, size_t n) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    float4 v = c[i];
    b[i] = make_float4(s * v.x, s * v.y, s * v.z, s * v.w);
  }
}
__global__ void k_add(const float4* __restrict__ a, const float4* __restrict__ b, float4* __restrict__ c, size_t n) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    float4 x = a[i], y = b[i];
    c[i] = make_float4(x.x + y.x, x.y + y.y, x.z + y.z, x.w + y.w);
  }
}
__global__ void k_triad(float4* __restrict__ a, const float4* __restrict__ b, const float4* __restrict__ c, float s, size_t n) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    float4 x = b[i], y = c[i];
    a[i] = make_float4(x.x + s * y.x, x.y + s * y.y, x.z + s * y.z, x.w + s * y.w);
  }
}
// Read-only: each thread sums what it loads; the sum is stored only if below -1e30 (never for this data), which keeps the
// loads live without adding write traffic.
__global__ void k_read(const float4* __restrict__ a, float* sink, size_t n) {
  float acc = 0.f;
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x) {
    float4 v = a[i];
    acc += v.x + v.y + v.z + v.w;
  }
  if (acc < -1e30f) *sink = acc;
}
__global__ void k_write(float4* __restrict__ c, float s, size_t n) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    c[i] = make_float4(s, s, s, s);
}
__global__ void k_init(float4* p, float v, size_t n) {
  for (size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    p[i] = make_float4(v, v, v, v);
}

int main() {
  int dev = 0;
  CK(cudaGetDevice(&dev));
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, dev));
  const int sms = p.multiProcessorCount;
  const double l2_mb = p.l2CacheSize / 1048576.0;
  const int grid = sms * 8, block = 256;
  const int warm = 3, reps = 20;
  const float s = 3.0f;
  const size_t max_bytes = size_t(1) << 30;

  float4 *a, *b, *c;
  float* sink;
  CK(cudaMalloc(&a, max_bytes));
  CK(cudaMalloc(&b, max_bytes));
  CK(cudaMalloc(&c, max_bytes));
  CK(cudaMalloc(&sink, sizeof(float)));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));

  std::printf("gpu,sms,l2_mb,kernel,bytes_per_array,best_gbps,avg_gbps\n");
  const char* names[6] = {"copy", "scale", "add", "triad", "read", "write"};
  const int arrays[6] = {2, 2, 3, 3, 1, 1};
  bool ok = true;
  for (size_t bytes = size_t(1) << 20; bytes <= max_bytes; bytes <<= 1) {
    const size_t n = bytes / sizeof(float4);
    k_init<<<grid, block>>>(a, 1.0f, n);
    k_init<<<grid, block>>>(b, 2.0f, n);
    k_init<<<grid, block>>>(c, 0.0f, n);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    for (int k = 0; k < 6; ++k) {
      auto launch = [&] {
        switch (k) {
          case 0: k_copy<<<grid, block>>>(a, c, n); break;
          case 1: k_scale<<<grid, block>>>(b, c, s, n); break;
          case 2: k_add<<<grid, block>>>(a, b, c, n); break;
          case 3: k_triad<<<grid, block>>>(a, b, c, s, n); break;
          case 4: k_read<<<grid, block>>>(a, sink, n); break;
          default: k_write<<<grid, block>>>(c, s, n); break;
        }
      };
      double best = 1e30, sum = 0;
      for (int r = 0; r < warm + reps; ++r) {
        CK(cudaEventRecord(e0));
        launch();
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        CK(cudaGetLastError());
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        if (r >= warm) {
          if (ms < best) best = ms;
          sum += ms;
        }
      }
      const double gb = double(arrays[k]) * double(bytes) / 1e9;  // GB moved per launch
      std::printf("%s,%d,%.2f,%s,%zu,%.1f,%.1f\n", p.name, sms, l2_mb, names[k], bytes, gb / (best * 1e-3),
                  gb / (sum / reps * 1e-3));
      std::fflush(stdout);
    }
    // Validation after the sweep (at the largest footprint): the arrays have been rewritten many times, so reset
    // a, b, c to 1, 2, 4 and check one triad: a = b + s*c = 2 + 3*4 = 14.
    if (bytes == max_bytes) {
      k_init<<<grid, block>>>(a, 1.0f, n);
      k_init<<<grid, block>>>(b, 2.0f, n);
      k_init<<<grid, block>>>(c, 4.0f, n);
      k_triad<<<grid, block>>>(a, b, c, s, n);  // a = 2 + 3*4 = 14
      CK(cudaGetLastError());
      CK(cudaDeviceSynchronize());
      std::vector<float4> h(std::min<size_t>(n, 4096));
      CK(cudaMemcpy(h.data(), a, h.size() * sizeof(float4), cudaMemcpyDeviceToHost));
      for (const float4& v : h)
        if (v.x != 14.0f || v.y != 14.0f || v.z != 14.0f || v.w != 14.0f) ok = false;
      // also the tail of the array
      float4 t;
      CK(cudaMemcpy(&t, a + (n - 1), sizeof(float4), cudaMemcpyDeviceToHost));
      if (t.x != 14.0f || t.w != 14.0f) ok = false;
    }
  }
  std::fprintf(stderr, "triad validation: %s\n", ok ? "ok" : "FAILED");
  CK(cudaFree(a));
  CK(cudaFree(b));
  CK(cudaFree(c));
  CK(cudaFree(sink));
  return ok ? 0 : 2;
}
