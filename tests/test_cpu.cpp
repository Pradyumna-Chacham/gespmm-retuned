// Every CPU variant (3 SIMD flavours x serial / omp schedules / blocked / merge path, and MKL when compiled in)
// on edge-case matrices, validated against the reference. Also label parsing.
#include <cstdio>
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

  std::vector<std::string> labels = {"serial"};
  for (const char* s : {"static:0", "static:64", "dynamic:16", "guided:0"}) labels.push_back(std::string("omp:") + s);
  for (const char* s : {"blk16:static:0", "blk32:dynamic:64", "blk7:guided:0"}) labels.push_back(s);
  labels.push_back("merge");
  for (const char* l : {"omp:dynamic:64+pf8", "blk32:static:0+pf8", "merge+pf8", "merge:4", "merge:16", "merge:4+pf8"})
    labels.push_back(l);
  for (const char* b : {"omp:static:0", "omp:dynamic:64", "merge"})  // B2b packing
    for (const char* k : {"+pk0", "+pk1", "+pk2", "+pk4"}) labels.push_back(std::string(b) + k);
  for (const char* l : {"omp:static:0+pf8+pk4", "merge+pf8+pk2", "merge:4+pk4"}) labels.push_back(l);
  if (mkl_available())
    for (const char* l : {"mkl", "mkl+col", "mkl+mem0", "mkl+mem1", "mkl+ord", "mkl+h0", "mkl+h10000", "mkl+col+ord"})
      labels.push_back(l);
  if (aocl_available()) labels.push_back("aocl");

  std::vector<double> busy(size_t(omp_get_num_procs()) + 8, 0.0);
  int runs = 0;
  for (auto& [name, A] : mats) {
    for (int N : {1, 7, 16, 32, 33, 64, 100, 120}) {  // 100, 120: every tile width (64, 32, 16, 8) plus remainders
      const std::vector<float> B = make_dense(size_t(A.K), size_t(N));
      std::vector<float> C(size_t(A.M) * N);
      for (const auto& l : labels)
        for (int simd : {512, 256, 0}) {
          CpuConfig c = parse_cpu_config(l);
          if ((c.algo == Algo::Mkl || c.algo == Algo::Aocl) && simd != 512) continue;
          c.simd = simd;
          for (int threads : {1, 4, 7}) {  // 7: merge-path segment boundaries at odd positions
            omp_set_num_threads(threads);
            if (c.algo == Algo::Mkl) {
              double pre = 0;
              CHECK(mkl_prepare(A, N, &pre, c, B.data()));
            }
            if (c.algo == Algo::Aocl) {
              double pre = 0;
              CHECK(aocl_prepare(A, N, &pre));
            }
            // NaN catches unwritten outputs; aocl gets zeros: AOCL-Sparse 6.0 reads C (beta * C) even at beta = 0 (D-203)
            std::fill(C.begin(), C.end(), c.algo == Algo::Aocl ? 0.0f : std::numeric_limits<float>::quiet_NaN());
            run_config(c, A, B.data(), C.data(), N, busy.data());
            if (c.algo == Algo::Mkl) {
              mkl_fetch(C.data(), A.M, N);
              mkl_release();
            }
            if (c.algo == Algo::Aocl) aocl_release();
            Validation v = validate_spmm(A, B.data(), C.data(), N);
            CHECK(v.ok);
            if (!v.ok)
              std::fprintf(stderr, "  %s N=%d %s T=%d: %s\n", name.c_str(), N, c.label().c_str(), threads,
                           v.first_bad.c_str());
            ++runs;
          }
        }
    }
  }
  std::printf("%d validated CPU runs (MKL %s, AOCL %s)\n", runs, mkl_available() ? "included" : "not compiled in",
              aocl_available() ? "included" : "not compiled in");
}

int main() {
  test_parse();
  test_all_variants();
  return test_exit();
}
