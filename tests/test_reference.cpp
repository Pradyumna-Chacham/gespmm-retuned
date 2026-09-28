// The validator must accept a correct float SpMM and reject every kind of wrong answer.
#include <cmath>
#include <vector>

#include "check.hpp"
#include "csr.hpp"
#include "reference.hpp"
#include "rng.hpp"

using namespace gespmm;

// Random CSR with row lengths drawn from [0, maxlen], including empty rows and one long row.
static Csr random_csr(int M, int K, int maxlen, uint64_t seed) {
  SplitMix64 rng(seed);
  Coo c;
  c.M = M;
  c.K = K;
  for (int i = 0; i < M; ++i) {
    int len = (i == M / 2) ? K : int(rng.below(uint64_t(maxlen) + 1));
    for (int t = 0; t < len; ++t) {
      c.row.push_back(i);
      c.col.push_back(int(rng.below(uint64_t(K))));
    }
  }
  Csr A = coo_to_csr(c);
  assign_random_values(A, seed + 1);
  return A;
}

// Straightforward float SpMM, i.e. what a correct kernel produces.
static std::vector<float> spmm_float(const Csr& A, const std::vector<float>& B, int N) {
  std::vector<float> C(size_t(A.M) * N, 0.0f);
  for (int i = 0; i < A.M; ++i)
    for (int p = A.rowptr[i]; p < A.rowptr[i + 1]; ++p)
      for (int j = 0; j < N; ++j) C[size_t(i) * N + j] += A.val[p] * B[size_t(A.colind[p]) * N + j];
  return C;
}

static void test_accepts_correct_and_rejects_wrong() {
  for (int N : {1, 7, 32, 33, 128}) {
    Csr A = random_csr(300, 500, 70, 100 + N);
    auto B = make_dense(size_t(A.K), size_t(N));
    auto C = spmm_float(A, B, N);

    Validation ok = validate_spmm(A, B.data(), C.data(), N);
    CHECK(ok.ok);
    CHECK(ok.n_checked == int64_t(A.M) * N);
    CHECK(ok.max_rel_err < 1e-5);

    // One element off by a lot.
    auto C1 = C;
    C1[size_t(A.M / 2) * N + N - 1] += 0.5f;
    Validation v1 = validate_spmm(A, B.data(), C1.data(), N);
    CHECK(!v1.ok && v1.n_bad == 1 && !v1.first_bad.empty());

    // NaN must fail.
    auto C2 = C;
    C2[0] = std::nanf("");
    CHECK(!validate_spmm(A, B.data(), C2.data(), N).ok);

    // Classic indexing bug: columns shifted by one (reads B with the wrong stride).
    if (N > 1) {
      std::vector<float> C3(C.size(), 0.0f);
      for (int i = 0; i < A.M; ++i)
        for (int p = A.rowptr[i]; p < A.rowptr[i + 1]; ++p)
          for (int j = 0; j < N; ++j)
            C3[size_t(i) * N + j] += A.val[p] * B[size_t(A.colind[p]) * N + (j + 1) % N];
      CHECK(!validate_spmm(A, B.data(), C3.data(), N).ok);
    }

    // Output left as zeros (kernel never wrote): must fail.
    std::vector<float> C4(C.size(), 0.0f);
    CHECK(!validate_spmm(A, B.data(), C4.data(), N).ok);
  }
}

static void test_empty_rows_expect_zero() {
  Csr A;
  A.M = 3;
  A.K = 2;
  A.rowptr = {0, 0, 0, 0};
  A.nnz = 0;
  auto B = make_dense(2, 4);
  std::vector<float> C(12, 0.0f);
  CHECK(validate_spmm(A, B.data(), C.data(), 4).ok);
  C[5] = 1e-3f;
  CHECK(!validate_spmm(A, B.data(), C.data(), 4).ok);
}

static void test_sampling_for_large_problems() {
  // nnz * N above the full-check limit -> sampled rows, always including the longest row.
  Csr A = random_csr(20000, 1000, 30, 5);
  const int N = 1 << 17;  // only used for the size decision
  CheckRows cr = select_check_rows(A, N);
  CHECK(!cr.full);
  CHECK(cr.rows.size() <= size_t(kSampleRows + kLongestRows + kShortestRows + kEmptyRows));
  CHECK(std::is_sorted(cr.rows.begin(), cr.rows.end()));
  bool has_longest = false;
  for (int r : cr.rows) has_longest |= (r == A.M / 2);
  CHECK(has_longest);
  // Deterministic selection.
  CHECK(select_check_rows(A, N).rows == cr.rows);
  // Small problems are checked in full.
  CHECK(select_check_rows(A, 4).full);
}

static void test_dense_generation_is_deterministic() {
  auto a = make_dense(10, 3), b = make_dense(10, 3), c = make_dense(10, 3, 99);
  CHECK(a == b);
  CHECK(a != c);
  for (float x : a) CHECK(x >= -1.0f && x < 1.0f);
}

// The cached reference must reach exactly the same verdicts as the direct validator.
static void test_cache_matches_direct() {
  for (int N : {1, 7, 33, 128}) {
    Csr A = random_csr(400, 300, 50, 900 + N);
    auto B = make_dense(size_t(A.K), size_t(N));
    auto C = spmm_float(A, B, N);
    const CheckRows cr = select_check_rows(A, N);
    ReferenceCache cache(A, B.data(), N, cr);
    CHECK(cache.ok());
    Validation d = validate_spmm(A, B.data(), C.data(), N, cr), c = cache.validate(C.data());
    CHECK(d.ok && c.ok && c.n_checked == d.n_checked);
    auto C1 = C;
    C1[size_t(A.M / 2) * N] += 0.25f;
    d = validate_spmm(A, B.data(), C1.data(), N, cr);
    c = cache.validate(C1.data());
    CHECK(!d.ok && !c.ok && c.n_bad == d.n_bad && !c.first_bad.empty());
    auto C2 = C;
    C2[size_t(N) * 3] = std::nanf("");
    CHECK(!cache.validate(C2.data()).ok);
  }
  // Over the size cap the cache declines, so callers fall back.
  Csr A = random_csr(100, 100, 10, 5);
  auto B = make_dense(100, 64);
  const CheckRows cr = select_check_rows(A, 64);
  CHECK(!ReferenceCache(A, B.data(), 64, cr, 1024).ok());
}

int main() {
  test_cache_matches_direct();
  test_accepts_correct_and_rejects_wrong();
  test_empty_rows_expect_zero();
  test_sampling_for_large_problems();
  test_dense_generation_is_deterministic();
  return test_exit();
}
