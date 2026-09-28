// Relabeling (locality study X14): every order is a bijection, P A P^T keeps the SpMM result up to
// the same permutation of rows, and RCM recovers a narrow band from a shuffled banded matrix.
#include <cmath>
#include <vector>

#include "check.hpp"
#include "csr.hpp"
#include "relabel.hpp"
#include "rng.hpp"

using namespace gespmm;

static Csr random_graph(int n, int maxlen, uint64_t seed) {
  SplitMix64 rng(seed);
  Coo c;
  c.M = c.K = n;
  for (int i = 0; i < n; ++i) {
    const int len = (i % 97 == 0) ? n / 3 : int(rng.below(uint64_t(maxlen) + 1));  // a few hubs
    for (int t = 0; t < len; ++t) {
      c.row.push_back(i);
      c.col.push_back(int(rng.below(uint64_t(n))));
    }
  }
  Csr A = coo_to_csr(c);
  assign_random_values(A, seed + 1);
  return A;
}

static bool is_bijection(const std::vector<int>& p) {
  std::vector<char> hit(p.size(), 0);
  for (int v : p) {
    if (v < 0 || size_t(v) >= p.size() || hit[size_t(v)]) return false;
    hit[size_t(v)] = 1;
  }
  return true;
}

static void test_spmm_preserved() {
  const Csr A = random_graph(400, 12, 3);
  const int N = 5;
  const auto B = make_dense(size_t(A.K), size_t(N));
  auto spmm = [&](const Csr& M, const std::vector<float>& X) {
    std::vector<double> C(size_t(M.M) * N, 0.0);
    for (int i = 0; i < M.M; ++i)
      for (int p = M.rowptr[i]; p < M.rowptr[i + 1]; ++p)
        for (int j = 0; j < N; ++j) C[size_t(i) * N + j] += double(M.val[p]) * X[size_t(M.colind[p]) * N + j];
    return C;
  };
  const auto C = spmm(A, B);
  for (const auto& perm : {order_random(A.M), order_degree(A), order_rcm(A)}) {
    CHECK(is_bijection(perm));
    const Csr P = permute_symmetric(A, perm);
    check_csr(P);
    CHECK(P.nnz == A.nnz);
    std::vector<float> PB(B.size());  // rows of B move with the vertex ids
    for (int i = 0; i < A.K; ++i)
      for (int j = 0; j < N; ++j) PB[size_t(perm[size_t(i)]) * N + j] = B[size_t(i) * N + j];
    const auto PC = spmm(P, PB);
    double worst = 0;
    for (int i = 0; i < A.M; ++i)
      for (int j = 0; j < N; ++j)
        worst = std::max(worst, std::abs(PC[size_t(perm[size_t(i)]) * N + j] - C[size_t(i) * N + j]));
    CHECK(worst < 1e-9);
  }
}

static void test_degree_order() {
  const Csr A = random_graph(300, 20, 5);
  const Csr D = permute_symmetric(A, order_degree(A));
  for (int i = 0; i + 1 < D.M; ++i) CHECK(D.row_len(i) >= D.row_len(i + 1));
}

static void test_rcm_recovers_band() {
  // Tridiagonal matrix, then shuffled: mean |i-j| jumps to ~n/3; RCM must bring it back near 1.
  const int n = 2000;
  Coo c;
  c.M = c.K = n;
  for (int i = 0; i < n; ++i)
    for (int j = std::max(0, i - 1); j <= std::min(n - 1, i + 1); ++j) {
      c.row.push_back(i);
      c.col.push_back(j);
    }
  Csr T = coo_to_csr(c);
  assign_random_values(T);
  const Csr S = permute_symmetric(T, order_random(n, 11));
  CHECK(mean_distance(S) > 100);
  const Csr R = permute_symmetric(S, order_rcm(S));
  CHECK(mean_distance(R) < 1.5);
}

int main() {
  test_spmm_preserved();
  test_degree_order();
  test_rcm_recovers_band();
  return test_exit();
}
