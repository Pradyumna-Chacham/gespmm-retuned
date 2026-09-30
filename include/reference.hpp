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
// rel_extra widens the tolerance by rel_extra * sum|a*b| (fp16 runs: output and value rounding, I-18).
inline Validation validate_spmm(const Csr& A, const float* B, const float* C, int N, const CheckRows& cr,
                                double rel_extra = 0) {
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
        if (!(err <= spmm_tolerance(A.row_len(i), refabs[j]) + rel_extra * refabs[j])) {  // also catches NaN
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
      if (!(err <= spmm_tolerance(A.row_len(i), refabs) + rel_extra * refabs)) {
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

// Max aggregation (I-16): C[i,j] = max_k a_ik * B[k,j], 0 for an empty row. There is no summation, so
// the only rounding is the fp32 product itself: |c - ref| <= 1e-6 |ref| + 1e-7.
inline Validation validate_spmm_max(const Csr& A, const float* B, const float* C, int N, const CheckRows& cr) {
  Validation v;
  const int nrows = int(cr.rows.size());
  int64_t bad = 0;
  double worst = 0;
  int first_bad_row = -1;
#pragma omp parallel reduction(+ : bad) reduction(max : worst)
  {
    std::vector<double> ref(static_cast<size_t>(N));
#pragma omp for schedule(dynamic, 16)
    for (int r = 0; r < nrows; ++r) {
      const int i = cr.rows[r];
      std::fill(ref.begin(), ref.end(), A.row_len(i) ? -INFINITY : 0.0);
      for (int p = A.rowptr[i]; p < A.rowptr[i + 1]; ++p) {
        const double a = A.val[p];
        const float* b = B + size_t(A.colind[p]) * N;
        for (int j = 0; j < N; ++j) ref[j] = std::max(ref[j], a * b[j]);
      }
      const float* c = C + size_t(i) * N;
      for (int j = 0; j < N; ++j) {
        const double err = std::fabs(double(c[j]) - ref[j]);
        if (!(err <= 1e-6 * std::fabs(ref[j]) + 1e-7)) {
          ++bad;
#pragma omp critical(gespmm_max_first_bad)
          if (first_bad_row < 0 || i < first_bad_row) first_bad_row = i;
        }
        const double rel = err / std::max(std::fabs(ref[j]), 1e-30);
        worst = std::isnan(err) ? INFINITY : std::max(worst, rel);
      }
    }
  }
  v.n_checked = int64_t(nrows) * N;
  v.n_bad = bad;
  v.max_rel_err = worst;
  v.ok = bad == 0;
  if (first_bad_row >= 0) v.first_bad = "row " + std::to_string(first_bad_row) + " (max aggregation)";
  return v;
}

// The reference for one (matrix, N), computed once and reused for every variant (autotune checks
// 150+ variants per N). Stored as float: its rounding (~6e-8 relative) is far below the tolerance.
// Too large (> max_bytes) -> ok() is false and callers fall back to validate_spmm.
class ReferenceCache {
 public:
  ReferenceCache(const Csr& A, const float* B, int N, const CheckRows& cr, size_t max_bytes = size_t(8) << 30)
      : A_(A), N_(N), cr_(cr) {
    const size_t cells = cr.rows.size() * size_t(N);
    if (cells * 2 * sizeof(float) > max_bytes) return;
    ref_.resize(cells);
    abs_.resize(cells);
    const int nrows = int(cr.rows.size());
#pragma omp parallel
    {
      std::vector<double> r(static_cast<size_t>(N)), ra(static_cast<size_t>(N));
#pragma omp for schedule(dynamic, 16)
      for (int k = 0; k < nrows; ++k) {
        const int i = cr.rows[k];
        std::fill(r.begin(), r.end(), 0.0);
        std::fill(ra.begin(), ra.end(), 0.0);
        for (int p = A.rowptr[i]; p < A.rowptr[i + 1]; ++p) {
          const double a = A.val[p];
          const float* b = B + size_t(A.colind[p]) * N;
          for (int j = 0; j < N; ++j) {
            r[j] += a * b[j];
            ra[j] += std::fabs(a * b[j]);
          }
        }
        for (int j = 0; j < N; ++j) {
          ref_[size_t(k) * N + j] = float(r[j]);
          abs_[size_t(k) * N + j] = float(ra[j]);
        }
      }
    }
    ok_ = true;
  }
  bool ok() const { return ok_; }

  Validation validate(const float* C, double rel_extra = 0) const {
    Validation v;
    const int nrows = int(cr_.rows.size());
    int64_t bad = 0;
    double worst = 0;
    int first_bad_k = -1, first_bad_j = -1;
#pragma omp parallel for schedule(dynamic, 64) reduction(+ : bad) reduction(max : worst)
    for (int k = 0; k < nrows; ++k) {
      const int i = cr_.rows[k];
      const float* c = C + size_t(i) * N_;
      for (int j = 0; j < N_; ++j) {
        const double ref = ref_[size_t(k) * N_ + j], ra = abs_[size_t(k) * N_ + j];
        const double err = std::fabs(double(c[j]) - ref);
        if (!(err <= spmm_tolerance(A_.row_len(i), ra) + 1e-7 * std::fabs(ref) + rel_extra * ra)) {  // + float storage
          ++bad;
#pragma omp critical(gespmm_cache_first_bad)
          if (first_bad_k < 0 || k < first_bad_k || (k == first_bad_k && j < first_bad_j)) {
            first_bad_k = k;
            first_bad_j = j;
          }
        }
        worst = std::isnan(err) ? INFINITY : std::max(worst, err / std::max(ra, 1e-30));
      }
    }
    v.n_checked = int64_t(nrows) * N_;
    v.n_bad = bad;
    v.max_rel_err = worst;
    v.ok = bad == 0;
    if (first_bad_k >= 0) {
      const size_t idx = size_t(first_bad_k) * N_ + first_bad_j;
      v.first_bad = "row " + std::to_string(cr_.rows[first_bad_k]) + " col " + std::to_string(first_bad_j) + ": got " +
                    std::to_string(C[size_t(cr_.rows[first_bad_k]) * N_ + first_bad_j]) + " ref " +
                    std::to_string(ref_[idx]);
    }
    return v;
  }

 private:
  const Csr& A_;
  int N_;
  const CheckRows& cr_;
  std::vector<float> ref_, abs_;
  bool ok_ = false;
};

}  // namespace gespmm
