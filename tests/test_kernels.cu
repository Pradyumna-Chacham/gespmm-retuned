// GPU correctness sweep: every kernel configuration x edge-case matrices x awkward N values,
// each validated against the double-precision reference. Needs a GPU (ctest label "gpu").
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <type_traits>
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
  // E8 audit additions (seeded; every kernel family runs every case: row split / CRC, split, binning, merge path,
  // fp16 / bf16, max). One row far longer than all others, in a matrix with K != M and many short and empty rows.
  {
    SplitMix64 r(201);
    std::vector<int> len(1500);
    for (int& l : len) l = int(r.below(4));  // 0..3
    len[700] = 19000;
    cs.push_back({"dominant_row", from_lengths(len, 20000, 202)});
  }
  cs.push_back({"one_row_wide", from_lengths({700}, 900, 203)});  // M = 1, K > M
  cs.push_back({"nnz0_rect", from_lengths(std::vector<int>(37, 0), 300, 204)});  // nnz = 0 with K != M
  cs.push_back({"nnz0_wide_row", from_lengths({0}, 4096, 205)});                 // M = 1, nnz = 0
  // seeded random CSRs: random shape (K != M mostly), ~25% empty rows, a few long rows, the rest short
  for (uint64_t seed : {301, 302, 303, 304}) {
    SplitMix64 r(seed);
    const int M = 50 + int(r.below(300));
    const int K = 10 + int(r.below(3000));
    std::vector<int> len(static_cast<size_t>(M));
    for (int& l : len) {
      const uint64_t u = r.below(100);
      const int cap = u < 3 ? std::min(K, 1500) : std::min(K, 80);
      l = u < 25 ? 0 : 1 + int(r.below(uint64_t(cap)));
    }
    cs.push_back({"rand_seed" + std::to_string(seed), from_lengths(len, K, seed + 1000)});
  }
  {  // duplicate column indices: a COO with repeated (row, col) pairs; coo_to_csr must merge them (values summed),
     // and the kernels then see a strictly increasing CSR. (check_csr rejects duplicates, so the kernels never get them raw.)
    Coo c;
    c.M = 64;
    c.K = 40;
    SplitMix64 r(401);
    for (int i = 0; i < c.M; ++i) {
      const int n = int(r.below(30));  // 0..29 entries drawn from 40 columns, so repeats are common
      for (int t = 0; t < n; ++t) {
        c.row.push_back(i);
        c.col.push_back(int(r.below(uint64_t(c.K))));
        c.val.push_back(r.uniform_pm1());
      }
    }
    const size_t entries = c.row.size();
    Csr A = coo_to_csr(c);
    CHECK(size_t(A.nnz) < entries);  // some duplicates were merged
    cs.push_back({"dup_coo", std::move(A)});
  }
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

// O5: host-side rounding to the 2-byte feature types (fp16 and bf16), and back.
template <typename T> static T f2t(float f);
template <> __half f2t<__half>(float f) { return __float2half_rn(f); }
template <> __nv_bfloat16 f2t<__nv_bfloat16>(float f) { return __float2bfloat16_rn(f); }
template <typename T> static float t2f(T t);
template <> float t2f<__half>(__half t) { return __half2float(t); }
template <> float t2f<__nv_bfloat16>(__nv_bfloat16 t) { return __bfloat162float(t); }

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
    bad("bf16", [](KernelConfig& c) { c.bf16 = true; });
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
  {  // O5: config_valid for the 2-byte types (no N or GPU needed)
    for (int which = 0; which < 2; ++which) {
      auto lp = [&](KernelConfig c) {
        c.half = which == 0;
        c.bf16 = which == 1;
        return c;
      };
      const KernelConfig crc_ok = lp(KernelConfig{true, 2, 4, 2, true, false});
      CHECK(config_valid(crc_ok, 128));
      KernelConfig sw = crc_ok;
      sw.swizzle = true;
      CHECK(config_valid(sw, 128));
      KernelConfig mg = crc_ok;
      mg.merge = 32;
      CHECK(config_valid(mg, 128));
      mg.sub = 16;  // SUB 16 / 8 with CF / VEC <= 2 is in the fp32 set, so in the lowp set
      CHECK(config_valid(mg, 32));
      auto bad = [&](const char* what, KernelConfig c, int N = 128) {
        CHECK(!config_valid(c, N));
        if (config_valid(c, N)) std::fprintf(stderr, "  config_valid accepted a %s config with %s\n", which ? "bf16" : "f16", what);
      };
      KernelConfig both = crc_ok;
      both.half = both.bf16 = true;
      bad("half and bf16", both);
      both.merge = 32;
      bad("half and bf16 (merge)", both);
      KernelConfig m = crc_ok;
      m.merge = 32;
      auto mut = [&](KernelConfig c, auto f) { f(c); return c; };
      bad("matomic", mut(m, [](KernelConfig& c) { c.matomic = true; }));
      bad("mfix", mut(m, [](KernelConfig& c) { c.mfix = true; }));
      bad("merge + pipe", mut(m, [](KernelConfig& c) { c.pipe = 1; }));
      bad("merge + swizzle", mut(m, [](KernelConfig& c) { c.swizzle = true; }));
      bad("merge CF 8 VEC 4", mut(m, [](KernelConfig& c) { c.cf = 8; c.vec = 4; }));
      bad("merge SUB 16 CF 4", mut(m, [](KernelConfig& c) { c.sub = 16; c.cf = 4; }));
      bad("merge RPB 3", mut(m, [](KernelConfig& c) { c.rpb = 3; }));
      bad("merge ldg off", mut(m, [](KernelConfig& c) { c.ldg = false; }));
      bad("pipe", mut(crc_ok, [](KernelConfig& c) { c.pipe = 1; }));
      bad("split", mut(crc_ok, [](KernelConfig& c) { c.split = true; }));
      bad("bins", mut(crc_ok, [](KernelConfig& c) { c.bins = true; }));
      bad("tile 64", mut(crc_ok, [](KernelConfig& c) { c.tile = 64; }));
      bad("max", mut(crc_ok, [](KernelConfig& c) { c.max = true; }));
      bad("naive", mut(crc_ok, [](KernelConfig& c) { c.crc = false; c.vec = 1; c.rpb = 8; }));
      bad("sub 16", mut(crc_ok, [](KernelConfig& c) { c.sub = 16; c.vec = 1; }));
      bad("CF 8", mut(crc_ok, [](KernelConfig& c) { c.cf = 8; }));
      bad("ldg off", mut(crc_ok, [](KernelConfig& c) { c.ldg = false; }));
      bad("VEC not dividing N", crc_ok, 33);
    }
    // the fp32 launcher refuses lowp configs, and the lowp launcher refuses a mismatched flag
    KernelConfig hc{true, 2, 4, 2, true, false}, bc = hc;
    hc.half = true;
    bc.bf16 = true;
    CHECK(launch_gespmm(hc, 1, 128, nullptr, nullptr, nullptr, nullptr, nullptr) == cudaErrorInvalidValue);
    CHECK(launch_gespmm(bc, 1, 128, nullptr, nullptr, nullptr, nullptr, nullptr) == cudaErrorInvalidValue);
    CHECK(launch_gespmm_lp<__half>(bc, 1, 128, nullptr, nullptr, nullptr, nullptr, nullptr) == cudaErrorInvalidValue);
    CHECK(launch_gespmm_lp<__nv_bfloat16>(hc, 1, 128, nullptr, nullptr, nullptr, nullptr, nullptr) == cudaErrorInvalidValue);
    cudaGetLastError();
    // a lowp plan's carry budget counts both fp32 buffers; an fp32 plan's is unchanged
    CHECK(merge_bytes_per_segment(128, true) == merge_bytes_per_segment(128) + 4 * 128);
    CHECK(merge_items_for_budget(100000, 32, 128, size_t(1) << 40, true) == 32);
    CHECK(merge_items_for_budget(100000, 32, 128, 7 * merge_bytes_per_segment(128), false) !=
          merge_items_for_budget(100000, 32, 128, 7 * merge_bytes_per_segment(128), true));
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
    // O5: lowp plans (one per 2-byte type), the same segment sizes; hcarry doubles the carry buffer
    std::vector<MergePlan> lp_plans_h(merge_items.size()), lp_plans_b(merge_items.size());
    for (size_t k = 0; k < merge_items.size(); ++k) {
      lp_plans_h[k].build(A.M, int(A.nnz), d_rowptr, merge_items[k], Ns.back(), 0, kMergeCarryBudget, true);
      lp_plans_b[k].build(A.M, int(A.nnz), d_rowptr, merge_items[k], Ns.back(), 0, kMergeCarryBudget, true);
      CHECK(lp_plans_h[k].lowp() && lp_plans_b[k].lowp() && !mplans[k].lowp());
    }
    MergePlan lp_cap;
    lp_cap.build(A.M, int(A.nnz), d_rowptr, 32, Ns.back(), 0, 7 * merge_bytes_per_segment(Ns.back(), true), true);
    MergePlan cap_plan_lp_fp32;  // the fp32 plan with the lowp cap plan's (raised) items, for the bitwise comparison
    cap_plan_lp_fp32.build(A.M, int(A.nnz), d_rowptr, lp_cap.items(), Ns.back());
    CHECK(lp_cap.items() == merge_items_for_budget((long long)A.M + A.nnz, 32, Ns.back(), 7 * merge_bytes_per_segment(Ns.back(), true), true));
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
      // O5: 2-byte features, bitwise. T output must equal round_T(fp32 output on the same T-rounded B): the fp32
      // kernels run on float(B_T), the T kernels on B_T, and every fp32 operation is the same, so only the final
      // rounding differs. Row split: every valid lowp crc config; merge: every config in the lowp set x segment size.
      auto lowp_checks = [&](auto tag) {
        using T = decltype(tag);
        constexpr bool kH = std::is_same_v<T, __half>;
        std::vector<MergePlan>& lplans = kH ? lp_plans_h : lp_plans_b;
        const std::string tname = kH ? "f16" : "bf16";
        std::vector<T> Bt(B.size()), Ct(size_t(A.M) * N);
        std::vector<float> Bf(B.size()), Cf(size_t(A.M) * N);
        for (size_t k = 0; k < B.size(); ++k) {
          Bt[k] = f2t<T>(B[k]);
          Bf[k] = t2f<T>(Bt[k]);
        }
        T *d_Bt, *d_Ct;
        float *d_Bf, *d_Cf;
        CUDA_REQUIRE(cudaMalloc(&d_Bt, std::max<size_t>(1, Bt.size()) * sizeof(T)));
        CUDA_REQUIRE(cudaMalloc(&d_Ct, size_t(A.M) * N * sizeof(T) + 16));
        CUDA_REQUIRE(cudaMalloc(&d_Bf, std::max<size_t>(1, Bf.size()) * sizeof(float)));
        CUDA_REQUIRE(cudaMalloc(&d_Cf, size_t(A.M) * N * sizeof(float) + 16));
        CUDA_REQUIRE(cudaMemcpy(d_Bt, Bt.data(), Bt.size() * sizeof(T), cudaMemcpyHostToDevice));
        CUDA_REQUIRE(cudaMemcpy(d_Bf, Bf.data(), Bf.size() * sizeof(float), cudaMemcpyHostToDevice));
        auto with_t = [&](KernelConfig c) {
          c.half = kH;
          c.bf16 = !kH;
          return c;
        };
        auto compare = [&](const std::string& label) {  // d_Cf (fp32 run) against d_Ct (2-byte run), bit for bit
          CUDA_REQUIRE(cudaDeviceSynchronize());
          CUDA_REQUIRE(cudaMemcpy(Cf.data(), d_Cf, Cf.size() * sizeof(float), cudaMemcpyDeviceToHost));
          CUDA_REQUIRE(cudaMemcpy(Ct.data(), d_Ct, Ct.size() * sizeof(T), cudaMemcpyDeviceToHost));
          long long bad = 0;
          size_t first = 0;
          for (size_t k = 0; k < Cf.size(); ++k) {
            const T r = f2t<T>(Cf[k]);
            if (std::memcmp(&r, &Ct[k], sizeof(T)) != 0 && bad++ == 0) first = k;
          }
          CHECK(bad == 0);
          if (bad)
            std::fprintf(stderr, "  %s N=%d %s: %lld of %zu elements differ from round(fp32), first at %zu\n", cs.name.c_str(), N,
                         label.c_str(), bad, Cf.size(), first);
          ++launches;
        };
        for (const KernelConfig& cfg : configs) {  // row split
          if (!cfg.crc) continue;
          const KernelConfig lc = with_t(cfg);
          if (!config_valid(lc, N)) continue;
          CHECK(config_valid(cfg, N));
          CUDA_REQUIRE(cudaMemset(d_Cf, 0xFF, size_t(A.M) * N * sizeof(float)));
          CUDA_REQUIRE(cudaMemset(d_Ct, 0xFF, size_t(A.M) * N * sizeof(T)));
          CHECK(launch_gespmm(cfg, A.M, N, d_rowptr, d_colind, d_val, d_Bf, d_Cf, perm.perm()) == cudaSuccess);
          CHECK(launch_gespmm_lp<T>(lc, A.M, N, d_rowptr, d_colind, d_val, d_Bt, d_Ct, perm.perm()) == cudaSuccess);
          compare(lc.name());
        }
        for (size_t k = 0; k < mplans.size(); ++k) {  // merge path
          CHECK(lplans[k].items() == mplans[k].items() && lplans[k].segments() == mplans[k].segments());
          for (int sub : {32, 16, 8})
            for (int cf : {1, 2, 4, 8})
              for (int rpb : {1, 2, 4, 8, 16})
                for (int vec : {1, 2, 4}) {
                  KernelConfig mc{true, cf, rpb, vec, true, false};
                  mc.sub = sub;
                  mc.merge = merge_items[k];
                  const KernelConfig lc = with_t(mc);
                  CHECK(config_valid(lc, N) == config_valid(mc, N));  // the lowp set is the fp32 MODE 0 set
                  if (!config_valid(lc, N)) continue;
                  CHECK(kernels::pick_merge_lp<T>(lc.cf, lc.rpb, lc.vec, lc.sub) != nullptr);
                  CUDA_REQUIRE(cudaMemset(d_Cf, 0xFF, size_t(A.M) * N * sizeof(float)));
                  mplans[k].launch(mc, N, d_rowptr, d_colind, d_val, d_Bf, d_Cf);
                  CUDA_REQUIRE(cudaGetLastError());
                  for (int rep = 0; rep < 2; ++rep) {  // twice: counters self-reset, hcarry is rewritten
                    CUDA_REQUIRE(cudaMemset(d_Ct, 0xFF, size_t(A.M) * N * sizeof(T)));
                    CHECK(lplans[k].launch_lp<T>(lc, N, d_rowptr, d_colind, d_val, d_Bt, d_Ct) == cudaSuccess);
                    compare(lc.name());
                  }
                }
          {  // refusals: an fp32 plan, a mismatched flag, matomic / mfix / pipe (nothing may be launched)
            KernelConfig lc = with_t(KernelConfig{true, 1, 4, 1, true, false});
            lc.merge = merge_items[k];
            CUDA_REQUIRE(cudaMemset(d_Ct, 0x5A, size_t(A.M) * N * sizeof(T)));
            CHECK(mplans[k].launch_lp<T>(lc, N, d_rowptr, d_colind, d_val, d_Bt, d_Ct) == cudaErrorInvalidValue);
            KernelConfig other = lc;
            other.half = !kH;
            other.bf16 = kH;
            CHECK(lplans[k].launch_lp<T>(other, N, d_rowptr, d_colind, d_val, d_Bt, d_Ct) == cudaErrorInvalidValue);
            KernelConfig f32c = lc;
            f32c.half = f32c.bf16 = false;
            CHECK(lplans[k].launch_lp<T>(f32c, N, d_rowptr, d_colind, d_val, d_Bt, d_Ct) == cudaErrorInvalidValue);
            for (int which = 0; which < 3; ++which) {
              KernelConfig x = lc;
              x.cf = 2;
              x.rpb = 4;
              if (which == 0) x.matomic = true;
              else if (which == 1) x.mfix = true;
              else x.pipe = 1;
              CHECK(lplans[k].launch_lp<T>(x, N, d_rowptr, d_colind, d_val, d_Bt, d_Ct) == cudaErrorInvalidValue);
            }
            KernelConfig absent = lc;  // no kernel: CF 8 with VEC 4
            absent.cf = 8;
            absent.vec = 4;
            CHECK(lplans[k].launch_lp<T>(absent, N, d_rowptr, d_colind, d_val, d_Bt, d_Ct) == cudaErrorInvalidValue);
            CUDA_REQUIRE(cudaGetLastError());
            CUDA_REQUIRE(cudaDeviceSynchronize());
            std::vector<T> chk(Ct.size());
            CUDA_REQUIRE(cudaMemcpy(chk.data(), d_Ct, chk.size() * sizeof(T), cudaMemcpyDeviceToHost));
            bool untouched = true;
            for (const T& t : chk) {
              unsigned char bytes[sizeof(T)];
              std::memcpy(bytes, &t, sizeof(T));
              for (unsigned char b : bytes) untouched &= b == 0x5A;
            }
            CHECK(untouched);
          }
        }
        {  // capped lowp plan: items raised by the doubled budget, still bitwise
          KernelConfig mc{true, 1, 4, 1, true, false};
          mc.merge = lp_cap.items();
          const KernelConfig lc = with_t(mc);
          if (config_valid(lc, N)) {
            CUDA_REQUIRE(cudaMemset(d_Cf, 0xFF, size_t(A.M) * N * sizeof(float)));
            CUDA_REQUIRE(cudaMemset(d_Ct, 0xFF, size_t(A.M) * N * sizeof(T)));
            cap_plan_lp_fp32.launch(mc, N, d_rowptr, d_colind, d_val, d_Bf, d_Cf);
            CHECK(lp_cap.launch_lp<T>(lc, N, d_rowptr, d_colind, d_val, d_Bt, d_Ct) == cudaSuccess);
            compare(lc.name() + "_cap");
          }
        }
        cudaFree(d_Bt);
        cudaFree(d_Ct);
        cudaFree(d_Bf);
        cudaFree(d_Cf);
      };
      lowp_checks(__half{});
      lowp_checks(__nv_bfloat16{});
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
