// GPU correctness sweep: every kernel configuration x edge-case matrices x awkward N values,
// each validated against the double-precision reference. Needs a GPU (ctest label "gpu").
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "check.hpp"
#include "csr.hpp"
#include "generator.hpp"
#include "gespmm.cuh"
#include "merge_spmm.cuh"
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
  // long-row split (I-20): rows at and around the 512-nonzero chunk size, next to short and empty rows
  cs.push_back({"split_edges", from_lengths({511, 512, 513, 3, 0, 1024, 1025, 2000, 1, 0}, 3000, 14)});
  // row binning (A1): lengths at and around every bin edge (0 | 1-8 | 9-16 | 17-512 | > 512), cycled so each bin gets several rows
  {
    const std::vector<int> edge = {0, 1, 8, 9, 16, 17, 511, 512, 513, 1025, 3, 0, 2, 33};
    std::vector<int> len;
    for (int i = 0; i < 3 * int(edge.size()); ++i) len.push_back(edge[size_t(i) % edge.size()]);
    cs.push_back({"bin_edges", from_lengths(len, 2000, 15)});
  }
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
  for (int cf : {1, 2})  // 64-wide tiles (I-17): the instantiated set, with and without swizzle
    for (int rpb : {4, 8})
      for (int vec : {1, 2, 4})
        for (bool sw : {false, true}) {
          KernelConfig c{true, cf, rpb, vec, true, sw};
          c.tile = 64;
          v.push_back(c);
        }
  for (int sub : {16, 8})  // sub-warp mapping (I-13): the instantiated set, with and without swizzle
    for (int cf : {1, 2})
      for (int rpb : {1, 2, 4, 8, 16})
        for (int vec : {1, 2})
          for (bool sw : {false, true}) {
            KernelConfig c{true, cf, rpb, vec, true, sw};
            c.sub = sub;
            v.push_back(c);
          }
  for (int cf : {1, 2, 4})  // O2 software-pipelined row split: every instantiated config, with and without swizzle
    for (int rpb : {1, 2, 4, 8})
      for (int vec : {1, 2, 4})
        for (int pipe : {1, 2, 3})
          for (bool sw : {false, true}) {
            KernelConfig c{true, cf, rpb, vec, true, sw};
            c.pipe = pipe;
            v.push_back(c);
          }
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
  {  // O2: config_valid refuses every pipe config outside the instantiated set (no N or GPU needed)
    KernelConfig b{true, 2, 4, 1, true, false};
    b.pipe = 1;
    CHECK(config_valid(b, 128));
    b.merge = 32;
    CHECK(config_valid(b, 128));
    auto bad = [&](const char* what, auto mutate) {
      KernelConfig c{true, 2, 4, 1, true, false};
      c.pipe = 1;
      mutate(c);
      CHECK(!config_valid(c, 128));
      if (config_valid(c, 128)) std::fprintf(stderr, "  config_valid accepted a pipe config with %s\n", what);
    };
    bad("sub 16", [](KernelConfig& c) { c.sub = 16; });
    bad("tile 64", [](KernelConfig& c) { c.tile = 64; });
    bad("half", [](KernelConfig& c) { c.half = true; });
    bad("max", [](KernelConfig& c) { c.max = true; });
    bad("split", [](KernelConfig& c) { c.split = true; });
    bad("bins", [](KernelConfig& c) { c.bins = true; });
    bad("matomic", [](KernelConfig& c) { c.merge = 32; c.matomic = true; });
    bad("mfix", [](KernelConfig& c) { c.merge = 32; c.mfix = true; });
    bad("merge + swizzle", [](KernelConfig& c) { c.merge = 32; c.swizzle = true; });
    bad("ldg off", [](KernelConfig& c) { c.ldg = false; });
    bad("CF 8", [](KernelConfig& c) { c.cf = 8; });
    bad("RPB 16", [](KernelConfig& c) { c.rpb = 16; });
    bad("pipe 4", [](KernelConfig& c) { c.pipe = 4; });
    bad("pipe -1", [](KernelConfig& c) { c.pipe = -1; });
    bad("naive", [](KernelConfig& c) { c.crc = false; c.rpb = 8; });
    {
      KernelConfig c{true, 2, 4, 2, true, false};
      c.pipe = 3;
      CHECK(!config_valid(c, 33));  // VEC 2 does not divide N
    }
  }
  int64_t launches = 0, rejected = 0;
  bool traced_done = false;  // the traced merge kernel is checked once (first matrix with segments, smallest N)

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
    SplitPlan splan;
    splan.build(A.M, A.rowptr.data(), A.colind.data(), A.val.data(), Ns.back());
    BinPlan bplan;
    bplan.build(A.M, A.rowptr.data(), A.colind.data(), A.val.data(), Ns.back());
    // merge path (D-159): segment sizes from one warp's worth of nonzeros to many rows per segment
    const std::vector<int> merge_items = {32, 100, 256};
    std::vector<MergePlan> mplans(merge_items.size());
    for (size_t k = 0; k < merge_items.size(); ++k)
      mplans[k].build(A.M, int(A.nnz), d_rowptr, merge_items[k], Ns.back());
    // carry memory cap: a budget of 7 segments forces the items to be raised
    const size_t cap_budget = 7 * merge_bytes_per_segment(Ns.back());
    MergePlan cap_plan;
    cap_plan.build(A.M, int(A.nnz), d_rowptr, 32, Ns.back(), 0, cap_budget);
    CHECK(cap_plan.items() == merge_items_for_budget((long long)A.M + A.nnz, 32, Ns.back(), cap_budget));
    CUDA_REQUIRE(cudaDeviceSynchronize());
    CHECK(splan.n_short() + splan.n_long() == A.M);
    CHECK(bplan.n_bin(1) + bplan.n_bin(2) + bplan.n_bin(3) + bplan.n_long() == A.M);
    CHECK(bplan.n_all_short() == bplan.n_bin(1) + bplan.n_bin(2) + bplan.n_bin(3));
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
      // fp16 (I-18): B rounded to half; the reference for fp16 runs uses the rounded values
      std::vector<__half> Bh(B.size());
      std::vector<float> Br(B.size());
      for (size_t k = 0; k < B.size(); ++k) {
        Bh[k] = __float2half_rn(B[k]);
        Br[k] = __half2float(Bh[k]);
      }
      __half *d_Bh, *d_Ch;
      CUDA_REQUIRE(cudaMalloc(&d_Bh, std::max<size_t>(1, Bh.size()) * sizeof(__half)));
      CUDA_REQUIRE(cudaMalloc(&d_Ch, size_t(A.M) * N * sizeof(__half) + 16));
      CUDA_REQUIRE(cudaMemcpy(d_Bh, Bh.data(), Bh.size() * sizeof(__half), cudaMemcpyHostToDevice));
      std::vector<__half> Ch(size_t(A.M) * N);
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

      // O2: the output now in d_C must equal `ref` bit for bit (a pipe kernel against its pipe-0 twin)
      auto bitwise_equal = [&](const std::vector<float>& ref, const std::string& label, const char* what) {
        CUDA_REQUIRE(cudaDeviceSynchronize());
        CUDA_REQUIRE(cudaMemcpy(C.data(), d_C, C.size() * sizeof(float), cudaMemcpyDeviceToHost));
        const bool same = C.empty() || std::memcmp(ref.data(), C.data(), C.size() * sizeof(float)) == 0;
        CHECK(same);
        if (!same) std::fprintf(stderr, "  %s N=%d %s: %s\n", cs.name.c_str(), N, label.c_str(), what);
        return same;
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
        if (cfg.pipe != 0) {  // O2: bit-identical to the pipe-0 twin (same FMA order per row)
          const std::vector<float> piped = C;
          KernelConfig tw = cfg;
          tw.pipe = 0;
          CHECK(config_valid(tw, N));
          CUDA_REQUIRE(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));
          CHECK(launch_gespmm(tw, A.M, N, d_rowptr, d_colind, d_val, d_B, d_C, perm.perm()) == cudaSuccess);
          bitwise_equal(piped, cfg.name(), "differs bitwise from its pipe-0 twin");
        }
        if (cfg.crc && cfg.tile == 32 && cfg.pipe == 0) {  // the same config with long rows split across warps
          KernelConfig sc = cfg;
          sc.split = true;
          CHECK(launch_gespmm(sc, A.M, N, d_rowptr, d_colind, d_val, d_B, d_C, perm.perm()) == cudaErrorInvalidValue);
          cudaGetLastError();
          CUDA_REQUIRE(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));
          splan.launch(sc, N, d_rowptr, d_colind, d_val, d_B, d_C);
          CUDA_REQUIRE(cudaGetLastError());
          check_output(sc.name());
        }
        if (cfg.crc && cfg.tile == 32 && cfg.sub == 32 && cfg.pipe == 0) {  // row binning (A1): sub-warps for short rows at N <= 32
          KernelConfig bc = cfg;
          bc.bins = true;
          CHECK(launch_gespmm(bc, A.M, N, d_rowptr, d_colind, d_val, d_B, d_C, perm.perm()) == cudaErrorInvalidValue);
          cudaGetLastError();
          if (!config_valid(bc, N)) {
            ++rejected;
          } else {
            CUDA_REQUIRE(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));
            bplan.launch(bc, N, d_rowptr, d_colind, d_val, d_B, d_C);
            CUDA_REQUIRE(cudaGetLastError());
            check_output(bc.name());
            const std::vector<float> first = C;
            CUDA_REQUIRE(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));
            bplan.launch(bc, N, d_rowptr, d_colind, d_val, d_B, d_C);
            CUDA_REQUIRE(cudaGetLastError());
            CUDA_REQUIRE(cudaDeviceSynchronize());
            CUDA_REQUIRE(cudaMemcpy(C.data(), d_C, C.size() * sizeof(float), cudaMemcpyDeviceToHost));
            const bool same = C.empty() || std::memcmp(first.data(), C.data(), C.size() * sizeof(float)) == 0;
            CHECK(same);
            if (!same) std::fprintf(stderr, "  %s N=%d %s: second launch differs bitwise\n", cs.name.c_str(), N, bc.name().c_str());
          }
        }
        KernelConfig mc = cfg;  // max aggregation (I-16), where instantiated
        mc.max = true;
        if (cfg.crc && cfg.tile == 32 && config_valid(mc, N)) {
          CUDA_REQUIRE(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));
          CHECK(launch_gespmm(mc, A.M, N, d_rowptr, d_colind, d_val, d_B, d_C, perm.perm()) == cudaSuccess);
          CUDA_REQUIRE(cudaDeviceSynchronize());
          CUDA_REQUIRE(cudaMemcpy(C.data(), d_C, C.size() * sizeof(float), cudaMemcpyDeviceToHost));
          Validation mv = validate_spmm_max(A, B.data(), C.data(), N, select_check_rows(A, N));
          CHECK(mv.ok);
          if (!mv.ok) std::fprintf(stderr, "  %s N=%d %s: %lld bad\n", cs.name.c_str(), N, mc.name().c_str(), (long long)mv.n_bad);
          ++launches;
        }
        KernelConfig hc = cfg;  // the same config with fp16 B and C, where instantiated
        hc.half = true;
        if (cfg.crc && config_valid(hc, N)) {
          CUDA_REQUIRE(cudaMemset(d_Ch, 0xFF, size_t(A.M) * N * sizeof(__half)));
          CHECK(launch_gespmm_h(hc, A.M, N, d_rowptr, d_colind, d_val, d_Bh, d_Ch, perm.perm()) == cudaSuccess);
          CUDA_REQUIRE(cudaDeviceSynchronize());
          CUDA_REQUIRE(cudaMemcpy(Ch.data(), d_Ch, Ch.size() * sizeof(__half), cudaMemcpyDeviceToHost));
          for (size_t k = 0; k < Ch.size(); ++k) C[k] = __half2float(Ch[k]);
          Validation hv = validate_spmm(A, Br.data(), C.data(), N, select_check_rows(A, N), 1.5e-3);
          CHECK(hv.ok);
          if (!hv.ok)
            std::fprintf(stderr, "  %s N=%d %s: %lld bad, %s\n", cs.name.c_str(), N, hc.name().c_str(),
                         (long long)hv.n_bad, hv.first_bad.c_str());
          ++launches;
        }
      }
      {  // max-aggregation backward (I-16): gradient to the edge holding each maximum, vs a host reference
        KernelConfig mc{true, 1, 4, 1, true, false};
        mc.max = true;
        const std::vector<float> dC = make_dense(size_t(A.M), size_t(N), 777);
        float *d_dC, *d_dB;
        CUDA_REQUIRE(cudaMalloc(&d_dC, std::max<size_t>(1, dC.size()) * sizeof(float)));
        CUDA_REQUIRE(cudaMalloc(&d_dB, std::max<size_t>(1, B.size()) * sizeof(float)));
        CUDA_REQUIRE(cudaMemcpy(d_dC, dC.data(), dC.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_REQUIRE(cudaMemset(d_dB, 0, B.size() * sizeof(float)));
        CHECK(launch_gespmm(mc, A.M, N, d_rowptr, d_colind, d_val, d_B, d_C) == cudaSuccess);
        CHECK(launch_max_backward(A.M, N, d_rowptr, d_colind, d_val, d_B, d_C, d_dC, d_dB) == cudaSuccess);
        CUDA_REQUIRE(cudaDeviceSynchronize());
        std::vector<float> dB(B.size()), dB_ref(B.size(), 0.0f);
        CUDA_REQUIRE(cudaMemcpy(C.data(), d_C, C.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_REQUIRE(cudaMemcpy(dB.data(), d_dB, dB.size() * sizeof(float), cudaMemcpyDeviceToHost));
        long long unmatched = 0;  // a non-empty row whose maximum matches no edge's product exactly
        for (int i = 0; i < A.M; ++i)
          for (int j = 0; j < N && A.row_len(i) > 0; ++j) {
            const float target = C[size_t(i) * N + j];
            int hit = -1;
            for (int p = A.rowptr[i]; p < A.rowptr[i + 1] && hit < 0; ++p)
              if (A.val[p] * B[size_t(A.colind[p]) * N + j] == target) hit = p;
            if (hit < 0) {
              ++unmatched;
              continue;
            }
            dB_ref[size_t(A.colind[hit]) * N + j] += A.val[hit] * dC[size_t(i) * N + j];
          }
        long long bad = 0;  // atomics add in a different order than the host: allow rounding
        for (size_t k = 0; k < dB.size(); ++k)
          bad += std::fabs(dB[k] - dB_ref[k]) > 1e-5f * std::fabs(dB_ref[k]) + 1e-6f;
        CHECK(unmatched == 0 && bad == 0);
        if (unmatched || bad)
          std::fprintf(stderr, "  %s N=%d max backward: %lld unmatched maxima, %lld bad gradients\n", cs.name.c_str(), N,
                       unmatched, bad);
        ++launches;
        cudaFree(d_dC);
        cudaFree(d_dB);
      }
      for (size_t k = 0; k < mplans.size(); ++k)  // merge path: every instantiated config x segment size
        for (int sub : {32, 16, 8})
        for (int cf : {1, 2, 4, 8})
          for (int rpb : {1, 2, 4, 8, 16})
            for (int vec : {1, 2, 4}) {
              KernelConfig mc{true, cf, rpb, vec, true, false};
              mc.sub = sub;
              mc.merge = merge_items[k];
              if (!config_valid(mc, N)) continue;
              CHECK(kernels::pick_merge(mc.cf, mc.rpb, mc.vec, mc.sub) != nullptr);
              CHECK(launch_gespmm(mc, A.M, N, d_rowptr, d_colind, d_val, d_B, d_C) == cudaErrorInvalidValue);
              cudaGetLastError();
              std::vector<float> first_run;  // launched twice: counters self-reset and results are deterministic
              for (int rep = 0; rep < 2; ++rep) {
                CUDA_REQUIRE(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));
                mplans[k].launch(mc, N, d_rowptr, d_colind, d_val, d_B, d_C);
                CUDA_REQUIRE(cudaGetLastError());
                check_output(mc.name());  // leaves the output in C
                if (rep == 0) first_run = C;
              }
              const bool same = C.empty() || std::memcmp(first_run.data(), C.data(), C.size() * sizeof(float)) == 0;
              CHECK(same);
              if (!same)
                std::fprintf(stderr, "  %s N=%d %s: second launch differs bitwise\n", cs.name.c_str(), N, mc.name().c_str());
              KernelConfig fc = mc;  // two-kernel twin: bit-identical to the fused output just checked (C)
              fc.mfix = true;
              if (config_valid(fc, N)) {
                CHECK(kernels::pick_merge_fix(fc.cf, fc.rpb, fc.vec, fc.sub) != nullptr);
                const std::vector<float> fused = C;
                CUDA_REQUIRE(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));
                mplans[k].launch(fc, N, d_rowptr, d_colind, d_val, d_B, d_C);
                CUDA_REQUIRE(cudaGetLastError());
                check_output(fc.name());
                const bool fsame = C.empty() || std::memcmp(fused.data(), C.data(), C.size() * sizeof(float)) == 0;
                CHECK(fsame);
                if (!fsame)
                  std::fprintf(stderr, "  %s N=%d %s: differs bitwise from the fused kernel\n", cs.name.c_str(), N,
                               fc.name().c_str());
              }
              KernelConfig ac = mc;  // atomic twin: no bitwise check (summation order varies)
              ac.matomic = true;
              if (config_valid(ac, N)) {
                CHECK(kernels::pick_merge_atomic(ac.cf, ac.rpb, ac.vec, ac.sub) != nullptr);
                for (int rep = 0; rep < 2; ++rep) {
                  CUDA_REQUIRE(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));
                  mplans[k].launch(ac, N, d_rowptr, d_colind, d_val, d_B, d_C);
                  CUDA_REQUIRE(cudaGetLastError());
                  check_output(ac.name());
                }
              }
              for (int pipe : {1, 2, 3}) {  // O2: pipe twins, bit-identical to the pipe-0 fused output (first_run)
                KernelConfig pc = mc;
                pc.pipe = pipe;
                if (!config_valid(pc, N)) continue;
                CHECK(kernels::pick_merge_pipe(pc.cf, pc.rpb, pc.vec, pc.pipe) != nullptr);
                CHECK(launch_gespmm(pc, A.M, N, d_rowptr, d_colind, d_val, d_B, d_C) == cudaErrorInvalidValue);
                cudaGetLastError();
                CUDA_REQUIRE(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));
                mplans[k].launch(pc, N, d_rowptr, d_colind, d_val, d_B, d_C);
                CUDA_REQUIRE(cudaGetLastError());
                check_output(pc.name());
                bitwise_equal(first_run, pc.name(), "differs bitwise from its pipe-0 twin");
              }
            }
      if (!traced_done && N == Ns[0] && mplans[0].segments() > 0) {  // traced fused kernel: same output, sane records
        traced_done = true;
        KernelConfig tc{true, 1, 2, 1, true, false};
        tc.merge = merge_items[0];
        CHECK(config_valid(tc, N));
        CHECK(kernels::pick_merge_traced(tc.cf, tc.rpb, tc.vec, tc.sub) != nullptr);
        CUDA_REQUIRE(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));
        mplans[0].launch(tc, N, d_rowptr, d_colind, d_val, d_B, d_C);
        CUDA_REQUIRE(cudaGetLastError());
        check_output(tc.name());
        const std::vector<float> untraced = C;
        const int S = mplans[0].segments();
        kernels::TraceRec* d_tr = nullptr;
        CUDA_REQUIRE(cudaMalloc(&d_tr, sizeof(kernels::TraceRec) * size_t(S)));
        CUDA_REQUIRE(cudaMemset(d_tr, 0, sizeof(kernels::TraceRec) * size_t(S)));
        CUDA_REQUIRE(cudaMemcpyToSymbol(kernels::g_trace, &d_tr, sizeof d_tr));
        CUDA_REQUIRE(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));
        mplans[0].launch(tc, N, d_rowptr, d_colind, d_val, d_B, d_C, 0, true);
        CUDA_REQUIRE(cudaGetLastError());
        check_output(tc.name() + "_traced");
        kernels::TraceRec* none = nullptr;
        CUDA_REQUIRE(cudaMemcpyToSymbol(kernels::g_trace, &none, sizeof none));
        const bool tsame = C.empty() || std::memcmp(untraced.data(), C.data(), C.size() * sizeof(float)) == 0;
        CHECK(tsame);
        if (!tsame) std::fprintf(stderr, "  %s N=%d traced output differs bitwise from untraced\n", cs.name.c_str(), N);
        std::vector<kernels::TraceRec> rec(static_cast<size_t>(S));
        CUDA_REQUIRE(cudaMemcpy(rec.data(), d_tr, sizeof(kernels::TraceRec) * size_t(S), cudaMemcpyDeviceToHost));
        cudaFree(d_tr);
        long long bad_rec = 0;
        for (const kernels::TraceRec& t : rec) bad_rec += !(t.t0 > 0 && t.t1 >= t.t0);
        CHECK(bad_rec == 0);
        if (bad_rec)
          std::fprintf(stderr, "  %s: %lld of %d trace records have t1 < t0 or t0 == 0\n", cs.name.c_str(), bad_rec, S);
      }
      for (int sub : {32, 8}) {  // capped plan: items raised by the budget
        if (sub == 8 && N > 32) continue;
        KernelConfig mc{true, 1, 4, 1, true, false};
        mc.sub = sub;
        mc.merge = cap_plan.items();
        if (!config_valid(mc, N)) continue;
        std::vector<float> first_run;
        for (int rep = 0; rep < 2; ++rep) {
          CUDA_REQUIRE(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));
          cap_plan.launch(mc, N, d_rowptr, d_colind, d_val, d_B, d_C);
          CUDA_REQUIRE(cudaGetLastError());
          check_output(mc.name() + "_cap");
          if (rep == 0) first_run = C;
        }
        const bool same = C.empty() || std::memcmp(first_run.data(), C.data(), C.size() * sizeof(float)) == 0;
        CHECK(same);
        if (!same)
          std::fprintf(stderr, "  %s N=%d %s capped: second launch differs bitwise\n", cs.name.c_str(), N, mc.name().c_str());
        KernelConfig fc = mc;  // two-kernel twin: bit-identical to the fused output just checked (C)
        fc.mfix = true;
        if (config_valid(fc, N)) {
          const std::vector<float> fused = C;
          CUDA_REQUIRE(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));
          cap_plan.launch(fc, N, d_rowptr, d_colind, d_val, d_B, d_C);
          CUDA_REQUIRE(cudaGetLastError());
          check_output(fc.name() + "_cap");
          const bool fsame = C.empty() || std::memcmp(fused.data(), C.data(), C.size() * sizeof(float)) == 0;
          CHECK(fsame);
          if (!fsame)
            std::fprintf(stderr, "  %s N=%d %s capped: differs bitwise from the fused kernel\n", cs.name.c_str(), N,
                         fc.name().c_str());
        }
        KernelConfig ac = mc;  // atomic twin: no bitwise check (summation order varies)
        ac.matomic = true;
        if (config_valid(ac, N)) {
          CHECK(kernels::pick_merge_atomic(ac.cf, ac.rpb, ac.vec, ac.sub) != nullptr);
          for (int rep = 0; rep < 2; ++rep) {
            CUDA_REQUIRE(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));
            cap_plan.launch(ac, N, d_rowptr, d_colind, d_val, d_B, d_C);
            CUDA_REQUIRE(cudaGetLastError());
            check_output(ac.name() + "_cap");
          }
        }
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
      cudaFree(d_Bh);
      cudaFree(d_Ch);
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
