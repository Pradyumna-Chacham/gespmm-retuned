// GPU strong scaling by SM count (Could item I-12): CUDA green contexts (driver API, CUDA 12.4+)
// partition the GPU's SMs; a kernel launched on a green context's stream runs only on that
// partition. On the RTX 5060 Ti the partitions come in steps of 8 SMs (8, 16, 24, 32, 36), measured
// with a probe that records %smid. Used by `bench_gpu --sm-counts`.
#pragma once
#include <cstdio>
#include <vector>

#include <cuda.h>
#include <cuda_runtime.h>

namespace gespmm {

struct SmPartition {
  int sms = 0;              // SMs actually granted (the request is rounded up to the granularity)
  cudaStream_t stream = nullptr;
  CUgreenCtx ctx = nullptr;
};

class GreenPartitions {
 public:
  GreenPartitions() = default;
  GreenPartitions(const GreenPartitions&) = delete;
  GreenPartitions& operator=(const GreenPartitions&) = delete;
  ~GreenPartitions() {
    for (auto& p : parts_) {
      if (p.stream) cuStreamDestroy(reinterpret_cast<CUstream>(p.stream));
      if (p.ctx) cuGreenCtxDestroy(p.ctx);
    }
  }

  // One partition per requested SM count; requests that round to an already granted size are
  // dropped. Returns false (and stays empty) where green contexts are unsupported.
  bool init(int device, const std::vector<int>& counts) {
    if (cuInit(0) != CUDA_SUCCESS) return false;
    CUdevice dev;
    CUdevResource all;
    if (cuDeviceGet(&dev, device) != CUDA_SUCCESS ||
        cuDeviceGetDevResource(dev, &all, CU_DEV_RESOURCE_TYPE_SM) != CUDA_SUCCESS)
      return false;
    for (int want : counts) {
      CUdevResource part[1], rest;
      unsigned n = 1;
      if (cuDevSmResourceSplitByCount(part, &n, &all, &rest, 0, unsigned(want)) != CUDA_SUCCESS || n == 0) continue;
      const int got = int(part[0].sm.smCount);
      bool dup = false;
      for (const auto& p : parts_) dup |= p.sms == got;
      if (dup) continue;
      CUdevResourceDesc desc;
      SmPartition sp;
      sp.sms = got;
      CUstream st = nullptr;
      if (cuDevResourceGenerateDesc(&desc, part, 1) != CUDA_SUCCESS ||
          cuGreenCtxCreate(&sp.ctx, desc, dev, CU_GREEN_CTX_DEFAULT_STREAM) != CUDA_SUCCESS ||
          cuGreenCtxStreamCreate(&st, sp.ctx, CU_STREAM_NON_BLOCKING, 0) != CUDA_SUCCESS) {
        if (sp.ctx) cuGreenCtxDestroy(sp.ctx);
        continue;
      }
      sp.stream = reinterpret_cast<cudaStream_t>(st);
      parts_.push_back(sp);
    }
    return !parts_.empty();
  }
  const std::vector<SmPartition>& parts() const { return parts_; }

 private:
  std::vector<SmPartition> parts_;
};

}  // namespace gespmm
