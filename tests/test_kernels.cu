// GPU correctness sweep: every kernel configuration x edge-case matrices x awkward N values,
// each validated against the double-precision reference. Needs a GPU (ctest label "gpu").
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "check.hpp"
#include "csr.hpp"
#include "generator.hpp"
#include "gespmm.cuh"
#include "legacy_kernels.cuh"
#include "reference.hpp"
#include "rng.hpp"

using namespace gespmm;

#define CUDA_REQUIRE(x)                                                                            \
  do {                                                                                             \
    cudaError_t e_ = (x);                                                                          \
    if (e_ != cudaSuccess) {                                                                       \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(2);                                                                                \
    }                                                                                              \
  } while (0)

struct Case {
  std::string name;
  Csr A;
};

static Csr from_lengths(const std::vector<int>& len, int K, uint64_t seed) {
  Coo c;
  c.M = int(len.size());
  c.K = K;
  SplitMix64 rng(seed);
  for (int i = 0; i < c.M; ++i) {
    // distinct columns: a random offset walk keeps them unique without a set
    std::vector<int> cols(static_cast<size_t>(K));
    for (int k = 0; k < K; ++k) cols[k] = k;
    for (int t = 0; t < len[i]; ++t) std::swap(cols[t], cols[t + rng.below(uint64_t(K - t))]);
    for (int t = 0; t < len[i]; ++t) {
      c.row.push_back(i);
      c.col.push_back(cols[t]);
    }
  }
  Csr A = coo_to_csr(c);
  assign_random_values(A, seed + 1);
  return A;
}

static std::vector<Case> make_cases() {
  std::vector<Case> cs;
  cs.push_back({"edge_rows", from_lengths({0, 1, 31, 32, 33, 64, 65, 5000, 0}, 6000, 11)});
  cs.push_back({"single", from_lengths({1}, 1, 12)});
  cs.push_back({"empty", from_lengths({0, 0, 0, 0, 0}, 5, 13)});
  {
    GenParams p;
    p.M = 100; p.K = 7000; p.deg = 20; p.dist = Dist::Er;
    cs.push_back({"rect_100x7000", generate(p)});
  }
  {
    GenParams p;
    p.M = p.K = 4096; p.deg = 16; p.dist = Dist::Lognormal; p.cov = 3.0;
    cs.push_back({"skewed", generate(p)});
  }
  {
    GenParams p;
    p.M = 70000; p.K = 5000; p.deg = 2; p.dist = Dist::Regular;
    cs.push_back({"tall_short_rows", generate(p)});
  }
  return cs;
}

static std::vector<KernelConfig> all_configs() {
  std::vector<KernelConfig> v;
  for (int cf : {1, 2, 4, 8}) v.push_back({false, cf, 8, 1, true, false});
  v.push_back({false, 1, 1, 1, true, false});
  for (int cf : {1, 2, 4, 8})
    for (int rpb : {1, 2, 4, 8, 16})
      for (int vec : {1, 2, 4})
        for (bool ldg : {true, false})
          for (bool sw : {false, true}) v.push_back({true, cf, rpb, vec, ldg, sw});
  return v;
}

int main() {
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
    std::fprintf(stderr, "no CUDA device; skipping GPU kernel tests\n");
    return 77;  // ctest SKIP_RETURN_CODE
  }
  const std::vector<int> Ns = {1, 4, 7, 16, 32, 33, 64, 100, 128, 129, 512};
  const auto configs = all_configs();
  int64_t launches = 0, rejected = 0;

  for (const Case& cs : make_cases()) {
    const Csr& A = cs.A;
    check_csr(A);
    int *d_rowptr, *d_colind;
    float* d_val;
    CUDA_REQUIRE(cudaMalloc(&d_rowptr, (size_t(A.M) + 1) * sizeof(int)));
    CUDA_REQUIRE(cudaMalloc(&d_colind, std::max<size_t>(1, size_t(A.nnz)) * sizeof(int)));
    CUDA_REQUIRE(cudaMalloc(&d_val, std::max<size_t>(1, size_t(A.nnz)) * sizeof(float)));
    CUDA_REQUIRE(cudaMemcpy(d_rowptr, A.rowptr.data(), (size_t(A.M) + 1) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_REQUIRE(cudaMemcpy(d_colind, A.colind.data(), size_t(A.nnz) * sizeof(int), cudaMemcpyHostToDevice));
    CUDA_REQUIRE(cudaMemcpy(d_val, A.val.data(), size_t(A.nnz) * sizeof(float), cudaMemcpyHostToDevice));

    int max_len = 0;
    for (int i = 0; i < A.M; ++i) max_len = std::max(max_len, A.row_len(i));
    RowPerm perm;
    perm.build(d_rowptr, A.M, max_len);
    CUDA_REQUIRE(cudaGetLastError());
    {  // the permutation must be a permutation, sorted by row length descending
      std::vector<int> h(size_t(A.M));
      if (A.M) CUDA_REQUIRE(cudaMemcpy(h.data(), perm.perm(), sizeof(int) * A.M, cudaMemcpyDeviceToHost));
      std::vector<int> sorted = h;
      std::sort(sorted.begin(), sorted.end());
      bool is_perm = true, desc = true;
      for (int i = 0; i < A.M; ++i) is_perm &= sorted[i] == i;
      for (int i = 1; i < A.M; ++i) desc &= A.row_len(h[i - 1]) >= A.row_len(h[i]);
      CHECK(is_perm);
      CHECK(desc);
    }

    for (int N : Ns) {
      const std::vector<float> B = make_dense(size_t(A.K), size_t(N));
      float *d_B, *d_C;
      CUDA_REQUIRE(cudaMalloc(&d_B, B.size() * sizeof(float)));
      CUDA_REQUIRE(cudaMalloc(&d_C, size_t(A.M) * N * sizeof(float) + 16));
      CUDA_REQUIRE(cudaMemcpy(d_B, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice));
      std::vector<float> C(size_t(A.M) * N);

      auto check_output = [&](const std::string& label) {
        CUDA_REQUIRE(cudaDeviceSynchronize());
        CUDA_REQUIRE(cudaMemcpy(C.data(), d_C, C.size() * sizeof(float), cudaMemcpyDeviceToHost));
        Validation v = validate_spmm(A, B.data(), C.data(), N);
        CHECK(v.ok);
        if (!v.ok)
          std::fprintf(stderr, "  %s N=%d %s: %lld bad, %s\n", cs.name.c_str(), N, label.c_str(), (long long)v.n_bad,
                       v.first_bad.c_str());
        ++launches;
      };

      for (const KernelConfig& cfg : configs) {
        if (!config_valid(cfg, N)) {
          // Invalid combinations (VEC not dividing N) must be refused, not run.
          CHECK(launch_gespmm(cfg, A.M, N, d_rowptr, d_colind, d_val, d_B, d_C, perm.perm()) == cudaErrorInvalidValue);
          cudaGetLastError();
          ++rejected;
          continue;
        }
        CUDA_REQUIRE(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));
        cudaError_t e = launch_gespmm(cfg, A.M, N, d_rowptr, d_colind, d_val, d_B, d_C, perm.perm());
        CHECK(e == cudaSuccess);
        check_output(cfg.name());
      }
      if (legacy::legacy_fits(A.M, A.K, N)) {
        for (int m = 0; m < 5; ++m) {
          CUDA_REQUIRE(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));
          legacy::spmmWrapper(m, legacy::kPaperTileRow, A.M, N, d_rowptr, d_colind, d_val, d_B, d_C);
          CUDA_REQUIRE(cudaGetLastError());
          check_output("legacy" + std::to_string(m));
        }
      }
      cudaFree(d_B);
      cudaFree(d_C);
    }
    std::printf("%-16s M=%-6d K=%-5d nnz=%-7lld done\n", cs.name.c_str(), A.M, A.K, (long long)A.nnz);
    cudaFree(d_rowptr);
    cudaFree(d_colind);
    cudaFree(d_val);
  }
  std::printf("%lld validated launches, %lld invalid configs correctly refused\n", (long long)launches,
              (long long)rejected);
  return test_exit();
}
