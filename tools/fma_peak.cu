// FP32 FMA throughput microbenchmark (XD, D-221 test D: "we did not measure or cite a GPU compute peak").
//   nvcc -O3 -std=c++17 -arch=native tools/fma_peak.cu -o fma_peak     (or -gencode arch=compute_XX,code=sm_XX)
//   ./fma_peak > fma.csv
// Each thread keeps 16 independent accumulators and runs a long unrolled fmaf loop, acc = acc * a + b, with a and b
// kernel arguments (the compiler cannot fold them) and a < 1 (the accumulators stay finite and normal). Grid = SMs x the
// occupancy-limited blocks per SM (full occupancy), 256 threads per block. The accumulators are summed and written only
// if the sum equals a sentinel that the data cannot reach (negative), which keeps the loop alive without any memory
// traffic. The loop length is calibrated to ~75 ms per launch; then 3 warm-up launches and the median of 10 event-timed
// launches. The SM clock during the kernel is measured on device: thread 0 of every block reads clock64() and
// %globaltimer at its start and end; clock_mhz = delta cycles / delta ns * 1000, median over all blocks and launches.
// Output (stdout, header + one row): device,sms,clock_mhz_measured,tflops_measured,tflops_theoretical
//   tflops_theoretical = SMs x FP32 lanes per SM x 2 x measured clock; tflops_measured = 2 x FMAs / median time.
#include <algorithm>
#include <cstdint>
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

constexpr int kThreads = 256;
constexpr int kAcc = 16;     // independent accumulators per thread
constexpr int kUnroll = 4;   // loop iterations unrolled per trip (x kAcc FMAs each)
constexpr float kSentinel = -1.0f;  // unreachable: every accumulator stays positive

// FP32 lanes (CUDA cores) per SM by compute capability (CUDA programming guide, arithmetic instruction throughput table:
// results per clock per SM for 32-bit FMA).
//   6.0 (P100) 64 | 6.1 (GTX 10xx / P4000) 128 | 7.0 (V100) 64 | 7.5 (Turing: RTX 2080 Super) 64 |
//   8.0 (A100) 64 | 8.6 (Ampere GA10x: A4000, RTX 30xx) 128 | 8.9 (Ada) 128 | 9.0 (H100) 128 | 12.0 (Blackwell GB20x) 128
int fp32_lanes_per_sm(int major, int minor) {
  const int cc = major * 10 + minor;
  switch (cc) {
    case 60: case 70: case 75: case 80: return 64;
    case 61: case 86: case 89: case 90: case 120: return 128;
    default: return 0;
  }
}

__device__ __forceinline__ uint64_t globaltimer() {
  uint64_t t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  return t;
}

// clk[2 * block], clk[2 * block + 1] = start / end clock64 of thread 0; tim likewise in ns.
__global__ void fma_kernel(int iters, float a, float b, float* out, long long* clk, unsigned long long* tim) {
  float acc[kAcc];
#pragma unroll
  for (int i = 0; i < kAcc; ++i) acc[i] = 0.5f + 1e-3f * float((threadIdx.x + i) & 15);
  long long c0 = 0;
  unsigned long long t0 = 0;
  if (threadIdx.x == 0) {
    c0 = clock64();
    t0 = globaltimer();
  }
  __syncthreads();
#pragma unroll kUnroll
  for (int it = 0; it < iters; ++it) {
#pragma unroll
    for (int i = 0; i < kAcc; ++i) acc[i] = fmaf(acc[i], a, b);
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    clk[2 * blockIdx.x] = c0;
    clk[2 * blockIdx.x + 1] = clock64();
    tim[2 * blockIdx.x] = t0;
    tim[2 * blockIdx.x + 1] = globaltimer();
  }
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < kAcc; ++i) s += acc[i];
  if (s == kSentinel) out[0] = s;  // never true; keeps the FMAs from being removed
}

static double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main() {
  int dev = 0;
  CK(cudaGetDevice(&dev));
  cudaDeviceProp p;
  CK(cudaGetDeviceProperties(&p, dev));
  const int sms = p.multiProcessorCount;
  const int lanes = fp32_lanes_per_sm(p.major, p.minor);
  if (lanes == 0) {
    std::fprintf(stderr, "fma_peak: unknown FP32 lanes per SM for compute capability %d.%d; add it to the table\n", p.major, p.minor);
    return 2;
  }

  int nb = 0;
  CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fma_kernel, kThreads, 0));
  const int blocks = sms * std::max(nb, 1);
  float* d_out;
  long long* d_clk;
  unsigned long long* d_tim;
  CK(cudaMalloc(&d_out, sizeof(float)));
  CK(cudaMalloc(&d_clk, size_t(blocks) * 2 * sizeof(long long)));
  CK(cudaMalloc(&d_tim, size_t(blocks) * 2 * sizeof(unsigned long long)));
  CK(cudaMemset(d_out, 0, sizeof(float)));

  const float a = 0.9999f, b = 1e-4f;  // fixed point b / (1 - a) = 1: accumulators stay near 1
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0));
  CK(cudaEventCreate(&e1));
  auto launch_ms = [&](int iters) {
    CK(cudaEventRecord(e0));
    fma_kernel<<<blocks, kThreads>>>(iters, a, b, d_out, d_clk, d_tim);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    CK(cudaGetLastError());
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    return double(ms);
  };

  // Calibrate: warm up the clocks, then scale the loop length to ~75 ms (multiple of kUnroll).
  int iters = 1 << 14;
  launch_ms(iters);
  launch_ms(iters);
  double ms = launch_ms(iters);
  iters = int(std::min(double(1 << 30), double(iters) * 75.0 / std::max(ms, 1e-3)));
  iters = std::max(iters / kUnroll, 1) * kUnroll;
  for (int w = 0; w < 3; ++w) launch_ms(iters);

  std::vector<double> times, mhz;
  std::vector<long long> clk(size_t(blocks) * 2);
  std::vector<unsigned long long> tim(size_t(blocks) * 2);
  for (int r = 0; r < 10; ++r) {
    times.push_back(launch_ms(iters));
    CK(cudaMemcpy(clk.data(), d_clk, clk.size() * sizeof(long long), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(tim.data(), d_tim, tim.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
    for (int k = 0; k < blocks; ++k) {
      const double dc = double(clk[2 * k + 1] - clk[2 * k]), dt = double(tim[2 * k + 1] - tim[2 * k]);
      if (dt > 0 && dc > 0) mhz.push_back(dc / dt * 1000.0);  // cycles per ns = GHz
    }
  }
  float sink = 0;
  CK(cudaMemcpy(&sink, d_out, sizeof(float), cudaMemcpyDeviceToHost));
  if (sink != 0.0f) std::fprintf(stderr, "fma_peak: sentinel hit (%g), result invalid\n", sink);

  const double t_ms = median(times);
  const double clock_mhz = mhz.empty() ? 0.0 : median(mhz);
  const double flops = 2.0 * double(blocks) * kThreads * double(iters) * kAcc;
  const double tflops_meas = flops / (t_ms * 1e-3) / 1e12;
  const double tflops_theo = double(sms) * lanes * 2.0 * clock_mhz * 1e6 / 1e12;

  std::fprintf(stderr, "fma_peak: %s sm_%d%d, %d SMs x %d lanes, grid %d x %d, iters %d, median %.2f ms (min %.2f, max %.2f)\n", p.name,
               p.major, p.minor, sms, lanes, blocks, kThreads, iters, t_ms, *std::min_element(times.begin(), times.end()),
               *std::max_element(times.begin(), times.end()));
  std::string name = p.name;
  std::replace(name.begin(), name.end(), ',', ' ');
  std::printf("device,sms,clock_mhz_measured,tflops_measured,tflops_theoretical\n");
  std::printf("%s,%d,%.1f,%.3f,%.3f\n", name.c_str(), sms, clock_mhz, tflops_meas, tflops_theo);
  CK(cudaFree(d_out));
  CK(cudaFree(d_clk));
  CK(cudaFree(d_tim));
  return 0;
}
