// The generator must hit density exactly and skew within tolerance, independently,
// and be deterministic regardless of thread count.
#include <cmath>
#include <cstdio>
#include <omp.h>

#include "check.hpp"
#include "csr.hpp"
#include "features.hpp"
#include "generator.hpp"

using namespace gespmm;

static GenParams params(Dist dist, int M, double deg, double cov = 0) {
  GenParams p;
  p.M = p.K = M;
  p.deg = deg;
  p.dist = dist;
  p.cov = cov;
  return p;
}

static void test_regular() {
  Csr A = generate(params(Dist::Regular, 1 << 12, 16));
  check_csr(A);  // sorted, distinct, in range
  CHECK(A.nnz == int64_t(16) << 12);
  for (int i = 0; i < A.M; ++i) CHECK(A.row_len(i) == 16);
  Features f = compute_features(A);
  CHECK(f.cov == 0.0);
}

static void test_lognormal_hits_density_and_skew() {
  // Grid corners and middle at a reduced size; the real grid uses M = 2^18.
  const int M = 1 << 16;
  for (double d : {4.0, 16.0, 128.0}) {
    for (double c : {0.5, 1.0, 2.0, 4.0}) {
      Csr A = generate(params(Dist::Lognormal, M, d, c));
      check_csr(A);
      Features f = compute_features(A);
      bool nnz_ok = A.nnz == int64_t(std::llround(d * M));
      bool cov_ok = std::fabs(f.cov - c) <= 0.05 * c;
      CHECK(nnz_ok);
      CHECK(cov_ok);
      if (!nnz_ok || !cov_ok)
        std::fprintf(stderr, "  lognormal d=%g cov=%g -> nnz=%lld mean=%.4f cov=%.4f\n", d, c,
                     (long long)A.nnz, f.mean_deg, f.cov);
    }
  }
}

static void test_er() {
  const int M = 1 << 16;
  Csr A = generate(params(Dist::Er, M, 10));
  check_csr(A);
  Features f = compute_features(A);
  CHECK(A.nnz == int64_t(10) * M);
  CHECK(std::fabs(f.cov - 1 / std::sqrt(10.0)) < 0.1 / std::sqrt(10.0));  // Poisson: CoV = 1/sqrt(d)
}

static void test_rmat() {
  GenParams p = params(Dist::Rmat, 1 << 14, 16);
  Csr A = generate(p);
  check_csr(A);
  Features f = compute_features(A);
  CHECK(A.nnz <= int64_t(16) << 14);    // duplicates merged
  CHECK(A.nnz > int64_t(12) << 14);     // but most edges survive
  CHECK(f.cov > 1.0);                   // power-law: heavily skewed
  CHECK(f.max_deg > 20 * f.mean_deg);
  CHECK_THROWS(generate(params(Dist::Rmat, 1000, 4)));  // needs a power of two
}

static void test_deterministic_and_thread_independent() {
  GenParams p = params(Dist::Lognormal, 1 << 14, 32, 2.0);
  omp_set_num_threads(1);
  Csr a = generate(p);
  omp_set_num_threads(4);
  Csr b = generate(p);
  CHECK(a.rowptr == b.rowptr && a.colind == b.colind && a.val == b.val);
  p.seed = 2;
  Csr c = generate(p);
  CHECK(c.colind != a.colind);

  GenParams r = params(Dist::Rmat, 1 << 12, 8);
  omp_set_num_threads(1);
  Csr r1 = generate(r);
  omp_set_num_threads(4);
  Csr r2 = generate(r);
  CHECK(r1.rowptr == r2.rowptr && r1.colind == r2.colind);
}

static void test_rectangular_and_errors() {
  GenParams p = params(Dist::Lognormal, 5000, 8, 1.0);
  p.K = 300;  // M != K, and some rows near K
  Csr A = generate(p);
  check_csr(A);
  CHECK(A.K == 300 && A.nnz == 40000);
  CHECK_THROWS(generate(params(Dist::Lognormal, 1000, 4, 0.0)));  // CoV 0 must use regular
  CHECK_THROWS(parse_dist("zipf"));
}

int main() {
  test_regular();
  test_lognormal_hits_density_and_skew();
  test_er();
  test_rmat();
  test_deterministic_and_thread_independent();
  test_rectangular_and_errors();
  return test_exit();
}
