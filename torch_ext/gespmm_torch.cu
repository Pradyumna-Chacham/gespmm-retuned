// PyTorch binding for our GE-SpMM kernel (gpu/gespmm.cuh) and the learned selector
// (include/selector_generated.hpp). Built just-in-time by torch_ext/gespmm_op.py.
//
//   spmm(rowptr int32[M+1], colind int32[nnz], val float32[nnz], B float32|float16|bfloat16[K, N], cf, rpb, vec, sub, max)
//       -> C [M, N] in B's dtype (lowp: fp32 accumulation, A's values fp32, sum only, SUB 32 and CF <= 4)
//   spmm_max_backward(rowptr, colind, val, B, C, dC) -> dB [K, N]   (gradient of max aggregation)
//   merge_plan(rowptr int32[M+1], nnz, items, max_n, lowp=false) -> MergePlan   (merge-path partition of one matrix; the
//       object owns its device buffers and frees them when Python drops it)
//   spmm_merge(rowptr, colind, val, B, plan, cf, rpb, vec, sub) -> C [M, N]   (merge-path SpMM, sum only,
//       deterministic; N <= plan.max_n; a float16 / bfloat16 B needs a plan built with lowp=true)
//   select(mean_deg, cov, frac_lt32, M, N, row_only=False) -> [cf, rpb, vec, sub, items]  (items > 0: merge path)
//   select_topk(mean_deg, cov, frac_lt32, M, N, k) -> [[cf, rpb, vec, sub, items], ...]   (the selector's top-k distinct
//       configs, best first, k clamped to 1..portfolio size; entry 0 == select(..., row_only=False);
//       include/selector_topk.hpp)
//   rule(mean_deg, cov, M, K, N) -> [decomp, items, row cf, rpb, vec, sub, merge cf, rpb, vec, sub]   (rulebook,
//       include/rulebook_generated.hpp; decomp 2 = merge path)
//   explain_rule(mean_deg, cov, M, K, N) -> str   (which rules fired, with the numbers)
// All tensors must be CUDA, contiguous, row-major. The kernel runs on PyTorch's current stream.
// One plan's launches must not overlap (shared carry buffer and counters), so don't use one Graph's merge
// plan on two streams at once.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDACachingAllocator.h>
#include <c10/cuda/CUDAGuard.h>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include "gespmm.cuh"
#include "merge_spmm.cuh"
#include <memory>
#include "rulebook_generated.hpp"
#include "selector_generated.hpp"
#include "selector_topk.hpp"

namespace {

void check(const torch::Tensor& t, const char* name, torch::ScalarType type) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.scalar_type() == type, name, " has the wrong dtype");
}

// B's dtype -> lowp flags; float32 -> neither.
bool is_lowp(const torch::Tensor& B) {
  const auto t = B.scalar_type();
  TORCH_CHECK(t == torch::kFloat32 || t == torch::kFloat16 || t == torch::kBFloat16,
              "B must be float32, float16 or bfloat16");
  return t != torch::kFloat32;
}

void set_precision(gespmm::KernelConfig& cfg, const torch::Tensor& B) {
  cfg.half = B.scalar_type() == torch::kFloat16;
  cfg.bf16 = B.scalar_type() == torch::kBFloat16;
}

torch::Tensor spmm(torch::Tensor rowptr, torch::Tensor colind, torch::Tensor val, torch::Tensor B, int64_t cf,
                   int64_t rpb, int64_t vec, int64_t sub, bool max) {
  check(rowptr, "rowptr", torch::kInt32);
  check(colind, "colind", torch::kInt32);
  check(val, "val", torch::kFloat32);
  TORCH_CHECK(B.is_cuda() && B.is_contiguous(), "B must be a contiguous CUDA tensor");
  const bool lowp = is_lowp(B);
  TORCH_CHECK(!(lowp && max), "max aggregation supports float32 only (B is ", B.scalar_type(), ")");
  TORCH_CHECK(B.dim() == 2, "B must be 2-D [K, N]");
  TORCH_CHECK(colind.numel() == val.numel(), "colind and val differ in length");
  const c10::cuda::CUDAGuard guard(B.device());
  const int M = int(rowptr.numel()) - 1, N = int(B.size(1));
  auto C = torch::empty({M, N}, B.options());
  gespmm::KernelConfig cfg{true, int(cf), int(rpb), int(vec), true, false};
  cfg.sub = int(sub);  // lanes per row (sub-warp mapping at small N)
  cfg.max = max;       // max aggregation instead of sum (backward: spmm_max_backward)
  set_precision(cfg, B);
  TORCH_CHECK(gespmm::config_valid(cfg, N), "invalid config cf=", cf, " rpb=", rpb, " vec=", vec, " sub=", sub, " for N=", N,
              " (", B.scalar_type(), ")");
  const auto stream = at::cuda::getCurrentCUDAStream();
  cudaError_t e;
  if (B.scalar_type() == torch::kFloat16) {
    e = gespmm::launch_gespmm_lp<__half>(cfg, M, N, rowptr.data_ptr<int>(), colind.data_ptr<int>(), val.data_ptr<float>(),
                                         reinterpret_cast<const __half*>(B.data_ptr<at::Half>()),
                                         reinterpret_cast<__half*>(C.data_ptr<at::Half>()), nullptr, stream);
  } else if (B.scalar_type() == torch::kBFloat16) {
    e = gespmm::launch_gespmm_lp<__nv_bfloat16>(cfg, M, N, rowptr.data_ptr<int>(), colind.data_ptr<int>(),
                                                val.data_ptr<float>(),
                                                reinterpret_cast<const __nv_bfloat16*>(B.data_ptr<at::BFloat16>()),
                                                reinterpret_cast<__nv_bfloat16*>(C.data_ptr<at::BFloat16>()), nullptr, stream);
  } else {
    e = gespmm::launch_gespmm(cfg, M, N, rowptr.data_ptr<int>(), colind.data_ptr<int>(), val.data_ptr<float>(),
                              B.data_ptr<float>(), C.data_ptr<float>(), nullptr, stream);
  }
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

std::unique_ptr<gespmm::MergePlan> merge_plan(torch::Tensor rowptr, int64_t nnz, int64_t items, int64_t max_n,
                                                 bool lowp) {
  check(rowptr, "rowptr", torch::kInt32);
  TORCH_CHECK(rowptr.dim() == 1 && rowptr.numel() >= 1, "rowptr must be 1-D with M + 1 entries");
  TORCH_CHECK(nnz >= 0, "nnz must be >= 0");
  TORCH_CHECK(items >= 1, "items must be >= 1");
  TORCH_CHECK(max_n >= 1, "max_n must be >= 1");
  const c10::cuda::CUDAGuard guard(rowptr.device());
  const int M = int(rowptr.numel()) - 1;
  auto plan = std::make_unique<gespmm::MergePlan>();
  const auto stream = at::cuda::getCurrentCUDAStream();
  // The plan allocates with cudaMalloc, outside PyTorch's caching allocator, so memory the cache holds
  // can make it fail: on a failed allocation, empty the cache and try once more.
  if (plan->build(M, int(nnz), rowptr.data_ptr<int>(), int(items), int(max_n), stream, gespmm::kMergeCarryBudget, lowp) < 0.0f) {
    (void)cudaGetLastError();
    c10::cuda::CUDACachingAllocator::emptyCache();
    if (plan->build(M, int(nnz), rowptr.data_ptr<int>(), int(items), int(max_n), stream, gespmm::kMergeCarryBudget, lowp) < 0.0f) {
      const cudaError_t e = cudaGetLastError();
      TORCH_CHECK_WITH(OutOfMemoryError, false, "merge plan: cannot allocate M ", M, " + nnz ", nnz, " at items ", items,
                       ", max_n ", max_n, ", lowp ", lowp, " even after emptying the cache: ", cudaGetErrorString(e));
    }
  }
  const cudaError_t e = cudaGetLastError();
  TORCH_CHECK(e == cudaSuccess, "merge plan build failed: ", cudaGetErrorString(e));
  return plan;
}

torch::Tensor spmm_merge(torch::Tensor rowptr, torch::Tensor colind, torch::Tensor val, torch::Tensor B,
                         gespmm::MergePlan& plan, int64_t cf, int64_t rpb, int64_t vec, int64_t sub) {
  check(rowptr, "rowptr", torch::kInt32);
  check(colind, "colind", torch::kInt32);
  check(val, "val", torch::kFloat32);
  TORCH_CHECK(B.is_cuda() && B.is_contiguous(), "B must be a contiguous CUDA tensor");
  const bool lowp = is_lowp(B);
  TORCH_CHECK(plan.lowp() == lowp, "merge plan was built with lowp=", plan.lowp(), " but B is ", B.scalar_type());
  TORCH_CHECK(B.dim() == 2, "B must be 2-D [K, N]");
  TORCH_CHECK(colind.numel() == val.numel(), "colind and val differ in length");
  const c10::cuda::CUDAGuard guard(B.device());
  const int M = int(rowptr.numel()) - 1, N = int(B.size(1));
  TORCH_CHECK(plan.rows() == M, "merge plan was built for ", plan.rows(), " rows, the matrix has ", M);
  TORCH_CHECK(N <= plan.max_n(), "N=", N, " exceeds the merge plan's max_n=", plan.max_n());
  gespmm::KernelConfig cfg{true, int(cf), int(rpb), int(vec), true, false};
  cfg.sub = int(sub);
  cfg.merge = plan.items();  // effective items (after the carry budget)
  set_precision(cfg, B);
  TORCH_CHECK(gespmm::config_valid(cfg, N), "invalid merge config cf=", cf, " rpb=", rpb, " vec=", vec, " sub=", sub,
              " for N=", N, " (", B.scalar_type(), ")");
  auto C = torch::empty({M, N}, B.options());  // merge writes every row (empty rows as zeros)
  const auto stream = at::cuda::getCurrentCUDAStream();
  cudaError_t e = cudaSuccess;
  if (B.scalar_type() == torch::kFloat16) {
    e = plan.launch_lp<__half>(cfg, N, rowptr.data_ptr<int>(), colind.data_ptr<int>(), val.data_ptr<float>(),
                               reinterpret_cast<const __half*>(B.data_ptr<at::Half>()),
                               reinterpret_cast<__half*>(C.data_ptr<at::Half>()), stream);
  } else if (B.scalar_type() == torch::kBFloat16) {
    e = plan.launch_lp<__nv_bfloat16>(cfg, N, rowptr.data_ptr<int>(), colind.data_ptr<int>(), val.data_ptr<float>(),
                                      reinterpret_cast<const __nv_bfloat16*>(B.data_ptr<at::BFloat16>()),
                                      reinterpret_cast<__nv_bfloat16*>(C.data_ptr<at::BFloat16>()), stream);
  } else {
    plan.launch(cfg, N, rowptr.data_ptr<int>(), colind.data_ptr<int>(), val.data_ptr<float>(), B.data_ptr<float>(),
                C.data_ptr<float>(), stream);
    e = cudaGetLastError();
  }
  TORCH_CHECK(e == cudaSuccess, "merge spmm launch failed: ", cudaGetErrorString(e));
  return C;
}

std::vector<int64_t> select_py(double mean_deg, double cov, double frac_lt32, int64_t M, int64_t N, bool row_only) {
  gespmm::Features f;
  f.mean_deg = mean_deg;
  f.cov = cov;
  f.frac_lt32 = frac_lt32;
  f.M = int(M);
  const gespmm::SelectedConfig s = gespmm::select_config(f, int(N), row_only);
  return {s.cf, s.rpb, s.vec, s.sub, s.items};
}

std::vector<std::vector<int64_t>> select_topk_py(double mean_deg, double cov, double frac_lt32, int64_t M, int64_t N,
                                                  int64_t k) {
  gespmm::Features f;
  f.mean_deg = mean_deg;
  f.cov = cov;
  f.frac_lt32 = frac_lt32;
  f.M = int(M);
  gespmm::SelectedConfig buf[gespmm::knn::kP + 1];
  const int n = gespmm::select_topk(f, int(N), int(std::max<int64_t>(1, std::min<int64_t>(k, gespmm::knn::kP))), buf);
  std::vector<std::vector<int64_t>> out;
  for (int i = 0; i < n; ++i) out.push_back({buf[i].cf, buf[i].rpb, buf[i].vec, buf[i].sub, buf[i].items});
  return out;
}

gespmm::Features rule_features(double mean_deg, double cov, int64_t M, int64_t K) {
  gespmm::Features f;
  f.mean_deg = mean_deg;
  f.cov = cov;
  f.M = int(M);
  f.K = int(K);
  return f;
}

std::vector<int64_t> rule_py(double mean_deg, double cov, int64_t M, int64_t K, int64_t N) {
  const gespmm::rules::RuleChoice r = gespmm::rules::select_rule(rule_features(mean_deg, cov, M, K), int(N));
  return {r.decomp, r.items, r.row.cf, r.row.rpb, r.row.vec, r.row.sub, r.merge.cf, r.merge.rpb, r.merge.vec, r.merge.sub};
}

std::string explain_rule_py(double mean_deg, double cov, int64_t M, int64_t K, int64_t N) {
  char buf[512];
  return gespmm::rules::explain_rule(rule_features(mean_deg, cov, M, K), int(N), buf, sizeof buf);
}

// O5 / D-197: is (cf, rpb, vec, sub, items) a kernel that exists at width N in this precision (0 fp32, 1 f16, 2 bf16)?
// items > 0 = merge path. The same check spmm / spmm_merge make before launching.
bool valid_py(int64_t cf, int64_t rpb, int64_t vec, int64_t sub, int64_t items, int64_t N, int64_t prec) {
  gespmm::KernelConfig cfg{true, int(cf), int(rpb), int(vec), true, false};
  cfg.sub = int(sub);
  cfg.merge = int(items);
  cfg.half = prec == 1;
  cfg.bf16 = prec == 2;
  return gespmm::config_valid(cfg, int(N));
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("spmm", &spmm, "C = A (CSR) @ B with our GE-SpMM kernel (max = true: C[i,j] = max_k a_ik B[k,j])");
  py::class_<gespmm::MergePlan, std::unique_ptr<gespmm::MergePlan>>(m, "MergePlan")
      .def_property_readonly("segments", &gespmm::MergePlan::segments)
      .def_property_readonly("items", &gespmm::MergePlan::items)
      .def_property_readonly("requested_items", &gespmm::MergePlan::requested_items)
      .def_property_readonly("max_n", &gespmm::MergePlan::max_n)
      .def_property_readonly("rows", &gespmm::MergePlan::rows)
      .def_property_readonly("lowp", &gespmm::MergePlan::lowp);
  m.def("merge_plan", &merge_plan, "merge-path partition of a CSR matrix (rows + nonzeros per segment = items)",
        py::arg("rowptr"), py::arg("nnz"), py::arg("items"), py::arg("max_n"), py::arg("lowp") = false);
  m.def("spmm_merge", &spmm_merge, "C = A (CSR) @ B by merge path with a prebuilt plan (sum, deterministic)");
  m.def("spmm_max_backward", &spmm_max_backward, "dB for max aggregation (gradient to each maximum's edge)");
  m.def("select", &select_py, "learned selector: [cf, rpb, vec, sub, items] for these features and N (items > 0: merge path; row_only restricts to row split)",
        py::arg("mean_deg"), py::arg("cov"), py::arg("frac_lt32"), py::arg("M"), py::arg("N"),
        py::arg("row_only") = false);
  m.def("select_topk", &select_topk_py, "selector's top-k distinct configs [[cf, rpb, vec, sub, items], ...], best first (entry 0 == select)",
        py::arg("mean_deg"), py::arg("cov"), py::arg("frac_lt32"), py::arg("M"), py::arg("N"), py::arg("k"));
  m.def("valid", &valid_py, "does this (cf, rpb, vec, sub, items) kernel exist at width N (prec 0 fp32, 1 f16, 2 bf16)?");
  m.def("rule", &rule_py, "rulebook selector: [decomp, items, row cf, rpb, vec, sub, merge cf, rpb, vec, sub]");
  m.def("explain_rule", &explain_rule_py, "rulebook selector: the rules that fired, with their numbers");
}
