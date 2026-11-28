// Every CPU variant (3 SIMD flavours x serial / omp schedules / blocked / merge path, and MKL when compiled in)
// on edge-case matrices, validated against the reference. Also label parsing.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include <omp.h>

#include "check.hpp"
#include "csr.hpp"
#include "generator.hpp"
#include "reference.hpp"
#include "rng.hpp"
#include "spmm_cpu.hpp"

using namespace gespmm;
using namespace gespmm::cpu;

static Csr small_edge_matrix() {
  // Rows of length 0, 1, 31, 32, 33 and 300 over 400 columns, plus empty rows at both ends.
  Coo c;
  c.M = 8;
  c.K = 400;
  const int len[8] = {0, 1, 31, 32, 33, 300, 5, 0};
  SplitMix64 rng(3);
  for (int i = 0; i < c.M; ++i)
    for (int t = 0; t < len[i]; ++t) {
      c.row.push_back(i);
      c.col.push_back(int((t * 7 + rng.below(3)) % c.K));  // duplicates possible: merged by coo_to_csr
    }
  Csr A = coo_to_csr(c);
  assign_random_values(A);
  return A;
}

static Csr giant_row_matrix() {
  // 600 rows: mostly empty or tiny, one 4,000-nonzero row in the middle and one 900-nonzero row near
  // the end, so merge-path segment boundaries land inside long rows, between empty rows, and at both ends.
  Coo c;
  c.M = 600;
  c.K = 5000;
  SplitMix64 rng(7);
  for (int i = 0; i < c.M; ++i) {
    const int len = i == 300 ? 4000 : i == 580 ? 900 : (i % 3 == 0 ? 0 : int(rng.below(4)));
    for (int t = 0; t < len; ++t) {
      c.row.push_back(i);
      c.col.push_back(int(rng.below(uint64_t(c.K))));
    }
  }
  Csr A = coo_to_csr(c);
  assign_random_values(A);
  return A;
}

// Seeded random CSR (E8): ~30% empty rows, short rows of 1-6 nonzeros, and one row with `heavy` nonzeros, M != K.
static Csr random_csr(uint64_t seed, int M, int K, int heavy) {
  Coo c;
  c.M = M;
  c.K = K;
  SplitMix64 rng(seed);
  const int heavy_row = int(rng.below(uint64_t(M)));
  for (int i = 0; i < M; ++i) {
    const int len = i == heavy_row ? heavy : (rng.below(10) < 3 ? 0 : 1 + int(rng.below(6)));
    for (int t = 0; t < len; ++t) {
      c.row.push_back(i);
      c.col.push_back(int(rng.below(uint64_t(K))));
    }
  }
  Csr A = coo_to_csr(c);
  assign_random_values(A);
  return A;
}

// A CSR that breaks the "strictly increasing columns" invariant on purpose: repeated and unsorted column indices inside
// rows (the kernels must just sum them). Not built by coo_to_csr, which merges duplicates.
static Csr duplicate_columns_csr() {
  Csr A;
  A.M = 40;
  A.K = 64;
  A.rowptr.push_back(0);
  SplitMix64 rng(11);
  for (int i = 0; i < A.M; ++i) {
    const int len = i % 5 == 0 ? 0 : int(rng.below(21));
    const int base = int(rng.below(uint64_t(A.K)));
    for (int t = 0; t < len; ++t) {
      A.colind.push_back(t % 3 == 0 ? base : int(rng.below(uint64_t(A.K))));  // base repeats
      A.val.push_back(0.25f + float(rng.below(8)) / 8.0f);
    }
    A.rowptr.push_back(int(A.colind.size()));
  }
  A.nnz = int64_t(A.colind.size());
  return A;
}

static Csr zero_matrix() {  // nnz = 0, M != K
  Csr A;
  A.M = 50;
  A.K = 30;
  A.nnz = 0;
  A.rowptr.assign(size_t(A.M) + 1, 0);
  return A;
}

static void test_parse() {
  CHECK(parse_cpu_config("serial").algo == Algo::Serial);
  CpuConfig c = parse_cpu_config("blk64:dynamic:16@256");
  CHECK(c.algo == Algo::Blocked && c.nb == 64 && c.sched == "dynamic" && c.chunk == 16 && c.simd == 256);
  CHECK(parse_cpu_config("omp:guided:0").label() == "omp:guided:0");
  CHECK(parse_cpu_config("omp:static:64@0").label() == "omp:static:64@0");
  CHECK_THROWS(parse_cpu_config("omp:fifo:0"));
  CHECK_THROWS(parse_cpu_config("omp:static"));
  CHECK_THROWS(parse_cpu_config("blk0:static:0"));
  CHECK_THROWS(parse_cpu_config("omp:static:0@128"));
  CHECK(parse_cpu_config("merge").algo == Algo::Merge);
  CHECK(parse_cpu_config("merge@256").label() == "merge@256");
  for (const char* l : {"omp:dynamic:64+pf8", "omp:static:0+pf16@256", "blk32:dynamic:64+pf4@0", "merge+pf8",
                        "merge:4", "merge:16+pf8@256", "merge:4@0"})
    CHECK(parse_cpu_config(l).label() == l);
  c = parse_cpu_config("merge:16+pf8");
  CHECK(c.algo == Algo::Merge && c.k == 16 && c.pf == 8);
  CHECK(parse_cpu_config("merge").k == 1 && parse_cpu_config("omp:static:0").pf == 0);
  CHECK(parse_cpu_config("merge:1").label() == "merge");
  CHECK_THROWS(parse_cpu_config("serial+pf8"));
  CHECK_THROWS(parse_cpu_config("mkl+pf8"));
  for (const char* l : {"mkl", "mkl+col", "mkl+mem0", "mkl+mem1", "mkl+ord", "mkl+h0", "mkl+h10000", "mkl+col+ord",
                        "mkl+col+mem1+ord+h5", "aocl"})
    CHECK(parse_cpu_config(l).label() == l);
  CHECK(parse_cpu_config("mkl+ord+col").label() == "mkl+col+ord");
  CHECK(parse_cpu_config("mkl+h100").label() == "mkl" && parse_cpu_config("mkl+h0").label() == "mkl+h0");
  c = parse_cpu_config("mkl+h7+mem0+col");
  CHECK(c.algo == Algo::Mkl && c.mkl_col == 1 && c.mkl_mem == 0 && c.mkl_hint == 7 && c.mkl_ord == 0);
  CHECK(parse_cpu_config("mkl").mkl_mem == -1 && parse_cpu_config("mkl").mkl_hint == 100);
  for (const char* l : {"mkl+col+col", "mkl+mem2", "mkl+mem0+mem1", "mkl+h", "mkl+h-1", "mkl+pk2", "mkl+", "omp:static:0+col",
                        "merge+ord", "serial+h5", "aocl+pf8", "aocl+col", "blk32:static:0+ord"})
    CHECK_THROWS(parse_cpu_config(l));
  CHECK_THROWS(parse_cpu_config("omp:static:0+pf0"));
  CHECK_THROWS(parse_cpu_config("merge:0"));
  for (const char* l : {"omp:static:0+pk0", "merge+pk0", "merge+pf8+pk2", "omp:dynamic:64+pk1@256", "merge:4+pk2", "omp:static:0+pf8+pk2@0"})
    CHECK(parse_cpu_config(l).label() == l);
  c = parse_cpu_config("merge+pk2+pf8");  // either order parses; the label writes +pf first
  CHECK(c.pf == 8 && c.pk == 2 && c.label() == "merge+pf8+pk2");
  CHECK(parse_cpu_config("omp:static:0").pk == 4 && parse_cpu_config("merge:4").pk == 4);
  CHECK(parse_cpu_config("omp:static:0+pk4").label() == "omp:static:0" && parse_cpu_config("merge+pk4").label() == "merge");
  CHECK(parse_cpu_config("omp:static:0+pk0").pk == 0);
  CHECK(parse_cpu_config("serial").pk == 0 && parse_cpu_config("mkl").pk == 0 && parse_cpu_config("blk32:static:0").pk == 0);
  CHECK(parse_cpu_config("serial").label() == "serial" && parse_cpu_config("blk32:static:0").label() == "blk32:static:0");
  // O1 / O3 / O4 / O6 suffixes
  for (const char* l : {"omp:dynamic:64+nt", "omp:dynamic:64+nt0", "omp:dynamic:64+ntauto64", "merge+nt", "merge:4+ntauto8",
                        "omp:dynamic:64+pf8t1", "omp:dynamic:64+pf16t0", "merge+pf32t1", "omp:static:0+pf8t0+pk2+nt@256",
                        "omp:dynamic:64+kp4096", "omp:dynamic:64+kpauto", "omp:dynamic:64+kpauto16", "omp:static:0+pf8+kp100+bf16",
                        "omp:dynamic:64+bf16", "merge+bf16", "merge:4+pf8+pk2+bf16@0", "merge+nt0+bf16", "blk32:static:0+pf8t1"})
    CHECK(parse_cpu_config(l).label() == l);
  CHECK(parse_cpu_config("omp:dynamic:64+pf8t2").label() == "omp:dynamic:64+pf8");  // t2 is the original +pf8
  CHECK(parse_cpu_config("omp:dynamic:64+pf8").pf_t == 2 && parse_cpu_config("omp:dynamic:64+pf8t1").pf_t == 1 &&
        parse_cpu_config("omp:dynamic:64+pf8t0").pf_t == 0);
  CHECK(parse_cpu_config("omp:dynamic:64+ntauto32").label() == "omp:dynamic:64");  // +ntauto is the default (D-206)
  CHECK(parse_cpu_config("omp:dynamic:64+ntauto").label() == "omp:dynamic:64" && parse_cpu_config("merge").nt == 2);
  CHECK(parse_cpu_config("serial").nt == 0 && parse_cpu_config("mkl").nt == 0 && parse_cpu_config("aocl").nt == 0 &&
        parse_cpu_config("blk32:static:0").nt == 0 && parse_cpu_config("omp:dynamic:64+kpauto").nt == 0);
  CHECK(parse_cpu_config("omp:dynamic:64+kpauto32").label() == "omp:dynamic:64+kpauto");
  c = parse_cpu_config("omp:dynamic:64+bf16+kp512");  // suffixes parse in any order
  CHECK(c.bf16 && c.kp == 512 && c.nt == 0 && c.label() == "omp:dynamic:64+kp512+bf16");
  c = parse_cpu_config("merge+bf16+nt+pf8t1");
  CHECK(c.label() == "merge+pf8t1+nt+bf16" && c.nt == 1 && c.bf16 && c.pf == 8 && c.pf_t == 1);
  c = parse_cpu_config("omp:dynamic:64+ntauto7");
  CHECK(c.nt == 2 && c.nt_mib == 7);
  c = parse_cpu_config("omp:dynamic:64+kpauto16");
  CHECK(c.kp == 0 && c.kp_auto && c.kp_l3_mib == 16);
  CHECK(!parse_cpu_config("omp:static:0").bf16 && parse_cpu_config("omp:static:0").nt == 2 &&
        parse_cpu_config("omp:static:0").kp == 0 && !parse_cpu_config("omp:static:0").kp_auto);
  // panel width: explicit, and auto = half of the L3 / (4 N)
  CHECK(kp_panel_cols(parse_cpu_config("omp:static:0+kp100"), 512) == 100);
  CHECK(kp_panel_cols(parse_cpu_config("omp:static:0+kpauto"), 512) == 8192 && kp_panel_cols(parse_cpu_config("omp:static:0+kpauto"), 16) == 262144);
  CHECK(kp_panel_cols(parse_cpu_config("omp:static:0+kpauto16"), 512) == 4096 && kp_panel_cols(parse_cpu_config("omp:static:0"), 64) == 0);
  for (const char* l : {"serial+nt", "serial+bf16", "serial+kp8", "blk32:static:0+nt", "blk32:static:0+kp8", "blk32:static:0+bf16",
                        "mkl+nt", "mkl+bf16", "mkl+kp8", "aocl+nt", "aocl+bf16", "merge+kp8", "merge+kpauto", "omp:static:0+nt+kp8",
                        "omp:static:0+ntauto+kpauto", "omp:static:0+nt+nt", "omp:static:0+nt+ntauto", "omp:static:0+kp8+kpauto",
                        "omp:static:0+kp", "omp:static:0+kp0", "omp:static:0+kpauto0", "omp:static:0+kpautox", "omp:static:0+ntautox",
                        "omp:static:0+bf16+bf16", "omp:static:0+bf", "omp:static:0+pf8t3", "omp:static:0+pf8t", "omp:static:0+pf8x",
                        "omp:static:0+pf8+pf4t1", "omp:static:0+nt8", "omp:static:0+bf16x", "omp:static:0+"})
    CHECK_THROWS(parse_cpu_config(l));
  for (const char* l : {"omp:static:0+pk3", "omp:static:0+pk8", "merge+pk", "serial+pk2", "serial+pk0", "mkl+pk2",
                        "blk32:static:0+pk2", "blk32:static:0+pk0"})
    CHECK_THROWS(parse_cpu_config(l));
}

static void test_all_variants() {
  std::vector<std::pair<std::string, Csr>> mats;
  mats.push_back({"edge", small_edge_matrix()});
  GenParams p;
  p.M = 3000; p.K = 2500; p.deg = 12; p.dist = Dist::Lognormal; p.cov = 2.0;
  mats.push_back({"skewed", generate(p)});
  mats.push_back({"giant", giant_row_matrix()});
  // E8: nnz = 0, duplicate / unsorted column indices, and seeded random CSRs (K != M, empty rows, one dominant row)
  mats.push_back({"zero", zero_matrix()});
  mats.push_back({"dup", duplicate_columns_csr()});
  mats.push_back({"rand1", random_csr(101, 257, 311, 250)});
  mats.push_back({"rand2", random_csr(202, 1000, 90, 80)});

  std::vector<std::string> labels = {"serial"};
  for (const char* s : {"static:0", "static:64", "dynamic:16", "guided:0"}) labels.push_back(std::string("omp:") + s);
  for (const char* s : {"blk16:static:0", "blk32:dynamic:64", "blk7:guided:0"}) labels.push_back(s);
  labels.push_back("merge");
  for (const char* l : {"omp:dynamic:64+pf8", "blk32:static:0+pf8", "merge+pf8", "merge:4", "merge:16", "merge:4+pf8"})
    labels.push_back(l);
  for (const char* b : {"omp:static:0", "omp:dynamic:64", "merge"})  // B2b packing
    for (const char* k : {"+pk0", "+pk1", "+pk2", "+pk4"}) labels.push_back(std::string(b) + k);
  for (const char* l : {"omp:static:0+pf8+pk4", "merge+pf8+pk2", "merge:4+pk4"}) labels.push_back(l);
  // O1 / O3 / O4 / O6 on top of the omp and merge families (+kp: omp only; panels of 1, 7, 64, 1000 columns, and auto with a
  // 1 MiB L3 so the 5000-column matrix gets several panels)
  for (const char* b : {"omp:static:0", "omp:dynamic:64", "merge", "merge:4"}) {
    for (const char* x : {"+nt", "+ntauto", "+ntauto0", "+pf8t1", "+pf4t0", "+pf8t2", "+bf16", "+nt+bf16", "+pf8t0+pk2+nt", "+pk0+bf16"})
      labels.push_back(std::string(b) + x);
  }
  for (const char* b : {"omp:static:0", "omp:dynamic:64"})
    for (const char* x : {"+kp1", "+kp7", "+kp64", "+kp1000", "+kpauto", "+kpauto1", "+kp64+bf16", "+kpauto1+bf16", "+kp64+pf8t1",
                          "+kp64+pk2", "+kp64+pk0", "+kp1+pk1"})
      labels.push_back(std::string(b) + x);
  if (mkl_available())
    for (const char* l : {"mkl", "mkl+col", "mkl+mem0", "mkl+mem1", "mkl+ord", "mkl+h0", "mkl+h10000", "mkl+col+ord"})
      labels.push_back(l);
  if (aocl_available()) labels.push_back("aocl");

  std::vector<double> busy(size_t(omp_get_num_procs()) + 8, 0.0);
  int runs = 0;
  for (auto& [name, A] : mats) {
    for (int N : {1, 7, 16, 32, 33, 64, 100, 120}) {  // 100, 120: every tile width (64, 32, 16, 8) plus remainders
      const std::vector<float> B = make_dense(size_t(A.K), size_t(N));
      const std::vector<float> Brnd = bf16_rounded(B.data(), B.size());  // what +bf16 kernels see
      const CheckRows cr = select_check_rows(A, N);
      std::vector<float> Cstore(size_t(A.M) * N + 32);
      float* const Calign = Cstore.data() + ((64 - (reinterpret_cast<uintptr_t>(Cstore.data()) & 63)) & 63) / sizeof(float);
      for (const auto& l : labels)
        for (int simd : {512, 256, 0}) {
          CpuConfig c = parse_cpu_config(l);
          if ((c.algo == Algo::Mkl || c.algo == Algo::Aocl) && simd != 512) continue;
          // Vendor libraries outside their input contract (found on ARC, CPUBUILD 351871): with nnz = 0, MKL without
          // the mm hint (mkl+h0) leaves C unwritten and AOCL's create/optimize rejects the matrix; AOCL also rejects
          // repeated / unsorted column indices (`dup`). Our kernels are still checked on both matrices; the harness's
          // real inputs never have either property (coo_to_csr sorts and merges, every matrix has nnz > 0).
          if ((c.algo == Algo::Mkl || c.algo == Algo::Aocl) && name == "zero") continue;
          if (c.algo == Algo::Aocl && name == "dup") continue;
          c.simd = simd;
          for (int threads : {1, 4, 7}) {  // 7: merge-path segment boundaries at odd positions
           // +nt: offset 0 = 64-byte aligned C (streaming stores when N % 16 == 0), offset 1 = misaligned (falls back)
           for (int off = 0; off < (c.nt ? 2 : 1); ++off) {
            float* const C = Calign + off;
            omp_set_num_threads(threads);
            double opre = 0;
            CHECK(opt_prepare(A, B.data(), N, c, &opre));
            if (c.algo == Algo::Mkl) {
              double pre = 0;
              CHECK(mkl_prepare(A, N, &pre, c, B.data()));
            }
            if (c.algo == Algo::Aocl) {
              double pre = 0;
              CHECK(aocl_prepare(A, N, &pre));
            }
            // NaN catches unwritten outputs; aocl gets zeros: AOCL-Sparse 6.0 reads C (beta * C) even at beta = 0 (D-203)
            std::fill_n(C, size_t(A.M) * N, c.algo == Algo::Aocl ? 0.0f : std::numeric_limits<float>::quiet_NaN());
            run_config(c, A, B.data(), C, N, busy.data());
            if (c.algo == Algo::Mkl) {
              mkl_fetch(C, A.M, N);
              mkl_release();
            }
            if (c.algo == Algo::Aocl) aocl_release();
            opt_release();
            // +bf16: reference with the bf16-rounded B, tolerance widened by 1.5e-3 * sum|a*b| (as bench_cpu)
            Validation v = c.bf16 ? validate_spmm(A, Brnd.data(), C, N, cr, 1.5e-3) : validate_spmm(A, B.data(), C, N, cr);
            CHECK(v.ok);
            if (!v.ok)
              std::fprintf(stderr, "  %s N=%d %s T=%d: %s\n", name.c_str(), N, c.label().c_str(), threads,
                           v.first_bad.c_str());
            ++runs;
           }
          }
        }
    }
  }
  std::printf("%d validated CPU runs (MKL %s, AOCL %s)\n", runs, mkl_available() ? "included" : "not compiled in",
              aocl_available() ? "included" : "not compiled in");
}

// O4: panel construction. The panels partition A's nonzeros by column range, keep in-row order, and add up to A.
static void test_panels() {
  const Csr A = giant_row_matrix();  // 600 x 5000
  const int N = 32;
  const std::vector<float> B = make_dense(size_t(A.K), size_t(N));
  for (const char* l : {"omp:dynamic:64+kp1000", "omp:dynamic:64+kp1", "omp:dynamic:64+kp4999", "omp:dynamic:64+kp5000",
                        "omp:dynamic:64+kp99999", "omp:dynamic:64+kpauto", "omp:dynamic:64+kpauto1"}) {
    const CpuConfig c = parse_cpu_config(l);
    double pre = -1;
    CHECK(opt_prepare(A, B.data(), N, c, &pre));
    CHECK(pre >= 0);
    const int P = kp_panel_cols(c, N);
    const size_t expect = P < A.K ? size_t((A.K + P - 1) / P) : 0;
    CHECK(opt_panel_count() == expect);
    std::vector<float> C(size_t(A.M) * N, std::numeric_limits<float>::quiet_NaN());
    std::vector<double> busy(size_t(omp_get_num_procs()) + 8, 0.0);
    omp_set_num_threads(4);
    run_config(c, A, B.data(), C.data(), N, busy.data());
    CHECK(validate_spmm(A, B.data(), C.data(), N).ok);
    opt_release();
    CHECK(opt_panel_count() == 0);
  }
  // run_config refuses a panelled / bf16 config that was not prepared for this (A, N)
  const CpuConfig c = parse_cpu_config("omp:dynamic:64+kp1000+bf16");
  std::vector<float> C(size_t(A.M) * N);
  std::vector<double> busy(size_t(omp_get_num_procs()) + 8, 0.0);
  opt_release();
  CHECK_THROWS(run_config(c, A, B.data(), C.data(), N, busy.data()));
  // nt: aligned C against the base kernel, bitwise (streaming stores change where the data goes, not the values)
  const std::vector<float> Bn = make_dense(size_t(A.K), 64);
  std::vector<float> s0(size_t(A.M) * 64 + 32), s1(size_t(A.M) * 64 + 32);
  auto al = [](std::vector<float>& v) { return v.data() + ((64 - (reinterpret_cast<uintptr_t>(v.data()) & 63)) & 63) / sizeof(float); };
  omp_set_num_threads(4);
  run_config(parse_cpu_config("omp:static:0"), A, Bn.data(), al(s0), 64, busy.data());
  run_config(parse_cpu_config("omp:static:0+nt"), A, Bn.data(), al(s1), 64, busy.data());
  CHECK(std::memcmp(al(s0), al(s1), size_t(A.M) * 64 * sizeof(float)) == 0);
}

int main() {
  test_parse();
  test_panels();
  test_all_variants();
  return test_exit();
}
