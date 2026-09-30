// PyTorch binding for our GE-SpMM kernel (gpu/gespmm.cuh) and the learned selector
// (include/selector_generated.hpp). Built just-in-time by torch_ext/gespmm_op.py.
//
//   spmm(rowptr int32[M+1], colind int32[nnz], val float32[nnz], B float32[K, N], cf, rpb, vec) -> C [M, N]
//   spmm_max_backward(rowptr, colind, val, B, C, dC) -> dB [K, N]   (gradient of max aggregation)
//   select(mean_deg, cov, frac_lt32, M, N) -> [cf, rpb, vec, sub]
// All tensors must be CUDA, contiguous, row-major. The kernel runs on PyTorch's current stream.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include "gespmm.cuh"
#include "selector_generated.hpp"

namespace {

void check(const torch::Tensor& t, const char* name, torch::ScalarType type) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.scalar_type() == type, name, " has the wrong dtype");
}

torch::Tensor spmm(torch::Tensor rowptr, torch::Tensor colind, torch::Tensor val, torch::Tensor B, int64_t cf,
                   int64_t rpb, int64_t vec, int64_t sub, bool max) {
  check(rowptr, "rowptr", torch::kInt32);
  check(colind, "colind", torch::kInt32);
  check(val, "val", torch::kFloat32);
  check(B, "B", torch::kFloat32);
  TORCH_CHECK(B.dim() == 2, "B must be 2-D [K, N]");
  TORCH_CHECK(colind.numel() == val.numel(), "colind and val differ in length");
  const c10::cuda::CUDAGuard guard(B.device());
  const int M = int(rowptr.numel()) - 1, N = int(B.size(1));
  auto C = torch::empty({M, N}, B.options());
  gespmm::KernelConfig cfg{true, int(cf), int(rpb), int(vec), true, false};
  cfg.sub = int(sub);  // lanes per row (sub-warp mapping at small N)
  cfg.max = max;       // max aggregation instead of sum (backward: spmm_max_backward)
  TORCH_CHECK(gespmm::config_valid(cfg, N), "invalid config cf=", cf, " rpb=", rpb, " vec=", vec, " sub=", sub, " for N=", N);
  const cudaError_t e = gespmm::launch_gespmm(cfg, M, N, rowptr.data_ptr<int>(), colind.data_ptr<int>(),
                                              val.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
                                              nullptr, at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(e == cudaSuccess, "gespmm launch failed: ", cudaGetErrorString(e));
  return C;
}

// dB for C = max-aggregate(A, B): the gradient goes to the edge that produced each maximum.
torch::Tensor spmm_max_backward(torch::Tensor rowptr, torch::Tensor colind, torch::Tensor val, torch::Tensor B,
                                torch::Tensor C, torch::Tensor dC) {
  check(rowptr, "rowptr", torch::kInt32);
  check(colind, "colind", torch::kInt32);
  check(val, "val", torch::kFloat32);
  check(B, "B", torch::kFloat32);
  check(C, "C", torch::kFloat32);
  check(dC, "dC", torch::kFloat32);
  const int M = int(rowptr.numel()) - 1, N = int(B.size(1));
  TORCH_CHECK(C.size(0) == M && C.size(1) == N && dC.sizes() == C.sizes(), "C / dC must be [M, N]");
  const c10::cuda::CUDAGuard guard(B.device());
  auto dB = torch::zeros_like(B);
  const cudaError_t e = gespmm::launch_max_backward(M, N, rowptr.data_ptr<int>(), colind.data_ptr<int>(),
                                                    val.data_ptr<float>(), B.data_ptr<float>(), C.data_ptr<float>(),
                                                    dC.data_ptr<float>(), dB.data_ptr<float>(),
                                                    at::cuda::getCurrentCUDAStream());
  TORCH_CHECK(e == cudaSuccess, "max backward launch failed: ", cudaGetErrorString(e));
  return dB;
}

std::vector<int64_t> select_py(double mean_deg, double cov, double frac_lt32, int64_t M, int64_t N) {
  gespmm::Features f;
  f.mean_deg = mean_deg;
  f.cov = cov;
  f.frac_lt32 = frac_lt32;
  f.M = int(M);
  const gespmm::SelectedConfig s = gespmm::select_config(f, int(N));
  return {s.cf, s.rpb, s.vec, s.sub};
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("spmm", &spmm, "C = A (CSR) @ B with our GE-SpMM kernel (max = true: C[i,j] = max_k a_ik B[k,j])");
  m.def("spmm_max_backward", &spmm_max_backward, "dB for max aggregation (gradient to each maximum's edge)");
  m.def("select", &select_py, "learned selector: (cf, rpb, vec, sub) for these features and N");
}
