// E1 toolchain check: prints the device, runs a trivial kernel, verifies the result.
// Also the target for the Nsight Compute counter-permission test.
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cmath>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
  std::exit(1); } } while (0)

__global__ void saxpy(int n, float a, const float* __restrict__ x, float* __restrict__ y) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + y[i];
}

int main() {
  int dev = 0, runtime = 0, driver = 0;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
  CUDA_CHECK(cudaDriverGetVersion(&driver));
  cudaDeviceProp p{};
  CUDA_CHECK(cudaGetDeviceProperties(&p, dev));
  int clock_khz = 0, mem_clock_khz = 0, bus_bits = 0;
  cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev);
  cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev);
  cudaDeviceGetAttribute(&bus_bits, cudaDevAttrGlobalMemoryBusWidth, dev);
  // DDR: 2 transfers per clock. GDDR6X/7 report an effective rate, so treat this as a rough figure.
  double peak_bw = 2.0 * mem_clock_khz * 1e3 * (bus_bits / 8.0) / 1e9;

  std::printf("device=%s cc=%d.%d sms=%d mem=%.1fGiB l2=%.1fMiB smem/block=%zuKiB "
              "sm_clock=%dMHz peak_bw~%.0fGB/s runtime=%d driver=%d\n",
              p.name, p.major, p.minor, p.multiProcessorCount,
              p.totalGlobalMem / double(1 << 30), p.l2CacheSize / double(1 << 20),
              p.sharedMemPerBlock / 1024, clock_khz / 1000, peak_bw, runtime, driver);

  const int n = 1 << 20;
  std::vector<float> hx(n), hy(n);
  for (int i = 0; i < n; ++i) { hx[i] = float(i % 97); hy[i] = 1.0f; }
  float *dx = nullptr, *dy = nullptr;
  CUDA_CHECK(cudaMalloc(&dx, n * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dy, n * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dx, hx.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dy, hy.data(), n * sizeof(float), cudaMemcpyHostToDevice));
  saxpy<<<(n + 255) / 256, 256>>>(n, 2.0f, dx, dy);
  CUDA_CHECK(cudaGetLastError());
  CUDA_CHECK(cudaMemcpy(hy.data(), dy, n * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA_CHECK(cudaFree(dx));
  CUDA_CHECK(cudaFree(dy));

  for (int i = 0; i < n; ++i) {
    float want = 2.0f * float(i % 97) + 1.0f;
    if (std::fabs(hy[i] - want) > 1e-6f) {
      std::printf("FAIL at %d: got %f want %f\n", i, hy[i], want);
      return 1;
    }
  }
  std::printf("hello_gpu OK\n");
  return 0;
}
