// CPU reference SpMM and the correctness gate every kernel must pass before it is timed.
//
// C = A * B with A sparse M x K (CSR), B dense K x N row-major, C dense M x N row-major.
// The reference accumulates in double and also tracks refabs = sum |a_ik| * |b_kj|, the
// natural scale of the rounding error. An element passes if
//     |c - ref| <= 1e-5 * max(1, sqrt(len_i)) * refabs + 1e-6
// Small problems are checked in full; large ones on 4096 random rows + the 64 longest, the 64
// shortest non-empty and up to 16 empty rows.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <string>
#include <vector>

#include "csr.hpp"
#include "rng.hpp"

namespace gespmm {

constexpr double kFullCheckLimit = 2e9;  // nnz * N at or below this -> validate every row
constexpr int kSampleRows = 4096;
constexpr int kLongestRows = 64;
constexpr int kShortestRows = 64;  // shortest non-empty rows, always checked when sampling
constexpr int kEmptyRows = 16;     // a few empty rows (their output must be exactly zero)

inline double spmm_tolerance(int row_len, double refabs) {
  return 1e-5 * std::max(1.0, std::sqrt(double(row_len))) * refabs + 1e-6;
}

struct CheckRows {
  bool full = false;
  std::vector<int> rows;  // sorted, unique
};

inline CheckRows select_check_rows(const Csr& A, int N, uint64_t seed = kCheckSeed) {
  CheckRows cr;
  if (double(A.nnz) * N <= kFullCheckLimit || A.M <= kSampleRows + kLongestRows) {
    cr.full = true;
    cr.rows.resize(size_t(A.M));
    std::iota(cr.rows.begin(), cr.rows.end(), 0);
    return cr;
  }
  SplitMix64 rng(seed);
  for (int s = 0; s < kSampleRows; ++s) cr.rows.push_back(int(rng.below(uint64_t(A.M))));
  std::vector<int> idx(size_t(A.M));
  std::iota(idx.begin(), idx.end(), 0);
  std::partial_sort(idx.begin(), idx.begin() + kLongestRows, idx.end(),
                    [&](int a, int b) { return A.row_len(a) > A.row_len(b); });
  cr.rows.insert(cr.rows.end(), idx.begin(), idx.begin() + kLongestRows);
  // Rare shapes a random sample tends to miss: the shortest non-empty rows and a few empty rows.
  std::vector<int> nonempty, empty;
  for (int i = 0; i < A.M; ++i) (A.row_len(i) ? nonempty : empty).push_back(i);
  const size_t ns = std::min<size_t>(kShortestRows, nonempty.size());
  std::partial_sort(nonempty.begin(), nonempty.begin() + ns, nonempty.end(),
                    [&](int a, int b) { return A.row_len(a) < A.row_len(b); });
  cr.rows.insert(cr.rows.end(), nonempty.begin(), nonempty.begin() + ns);
  cr.rows.insert(cr.rows.end(), empty.begin(), empty.begin() + std::min<size_t>(kEmptyRows, empty.size()));
  std::sort(cr.rows.begin(), cr.rows.end());
  cr.rows.erase(std::unique(cr.rows.begin(), cr.rows.end()), cr.rows.end());
  return cr;
}

struct Validation {
  bool ok = true;
  double max_rel_err = 0;  // max |c - ref| / max(refabs, 1e-30): what goes in the CSV's max_err
  int64_t n_checked = 0;
  int64_t n_bad = 0;
  std::string first_bad;   // "row i col j: got x ref y" for the first failing element
};

// C must be the full M x N output (row-major, leading dimension N).
inline Validation validate_spmm(const Csr& A, const float* B, const float* C, int N, const CheckRows& cr) {
  Validation v;
  const int nrows = int(cr.rows.size());
  int64_t bad = 0;
  double worst = 0;
  int first_bad_row = -1;
#pragma omp parallel reduction(+ : bad) reduction(max : worst)
  {
    std::vector<double> ref(static_cast<size_t>(N)), refabs(static_cast<size_t>(N));
#pragma omp for schedule(dynamic, 16)
    for (int r = 0; r < nrows; ++r) {
      const int i = cr.rows[r];
      std::fill(ref.begin(), ref.end(), 0.0);
      std::fill(refabs.begin(), refabs.end(), 0.0);
      for (int p = A.rowptr[i]; p < A.rowptr[i + 1]; ++p) {
        const double a = A.val[p];
        const float* b = B + size_t(A.colind[p]) * N;
        for (int j = 0; j < N; ++j) {
          ref[j] += a * b[j];
          refabs[j] += std::fabs(a * b[j]);
        }
      }
      const float* c = C + size_t(i) * N;
      for (int j = 0; j < N; ++j) {
        const double err = std::fabs(double(c[j]) - ref[j]);
        if (!(err <= spmm_tolerance(A.row_len(i), refabs[j]))) {  // also catches NaN
          ++bad;
#pragma omp critical(gespmm_first_bad)
          if (first_bad_row < 0 || i < first_bad_row) first_bad_row = i;
        }
        const double rel = err / std::max(refabs[j], 1e-30);
        worst = std::isnan(err) ? INFINITY : std::max(worst, rel);
      }
    }
  }
  v.n_checked = int64_t(nrows) * N;
  v.n_bad = bad;
  v.max_rel_err = worst;
  v.ok = bad == 0;
  if (first_bad_row >= 0) {
    // Recompute the first failing element of that row serially for the message.
    const int i = first_bad_row;
    for (int j = 0; j < N; ++j) {
      double ref = 0, refabs = 0;
      for (int p = A.rowptr[i]; p < A.rowptr[i + 1]; ++p) {
        double t = double(A.val[p]) * B[size_t(A.colind[p]) * N + j];
        ref += t;
        refabs += std::fabs(t);
      }
      double err = std::fabs(double(C[size_t(i) * N + j]) - ref);
      if (!(err <= spmm_tolerance(A.row_len(i), refabs))) {
        v.first_bad = "row " + std::to_string(i) + " col " + std::to_string(j) + ": got " +
                      std::to_string(C[size_t(i) * N + j]) + " ref " + std::to_string(ref);
        break;
      }
    }
  }
  return v;
}

inline Validation validate_spmm(const Csr& A, const float* B, const float* C, int N) {
  return validate_spmm(A, B, C, N, select_check_rows(A, N));
}

}  // namespace gespmm
