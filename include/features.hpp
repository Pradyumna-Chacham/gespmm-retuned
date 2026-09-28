// Structural features of a sparse matrix: the x-axes of the sparsity study and the inputs
// of the learned kernel selector.
//
// v1 (also stamped into every benchmark row): M, K, nnz, mean_deg, cov, max_deg, frac_lt32, empty_frac
// v2 (datasets.csv only, appended): row-length min / median / p90 / p99, gini, frac_lt8,
//     tiles and tile_fill (CRC tile use), col_cov (skew of column degrees = uneven reuse of B rows),
//     band (mean |i - j| / K, a locality measure), reuse32 (share of nonzeros whose column already
//     appeared in the same 32-row window, i.e. B rows a block could reuse).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "csr.hpp"

namespace gespmm {

struct Features {
  int M = 0, K = 0;
  int64_t nnz = 0;
  double mean_deg = 0;   // nnz / M
  double cov = 0;        // population std of row lengths / mean (0 for regular matrices)
  int max_deg = 0;
  double frac_lt32 = 0;  // fraction of rows with fewer than 32 nonzeros (a CRC tile is never full)
  double empty_frac = 0; // fraction of rows with no nonzeros
  // v2
  int min_deg = 0, p50_deg = 0, p90_deg = 0, p99_deg = 0;
  double gini = 0;       // 0 = all rows equal, -> 1 = all nonzeros in one row
  double frac_lt8 = 0;
  int64_t tiles = 0;     // sum over rows of ceil(len / 32)
  double tile_fill = 0;  // nnz / (32 * tiles): share of CRC tile slots holding a nonzero
  double col_cov = 0;    // CoV of column degrees
  double band = 0;       // mean |i - j| / K over nonzeros
  double reuse32 = 0;    // share of nonzeros whose column already occurs in its 32-row window
};

// v1 only: O(M), used by the benchmarks on every run.
inline Features compute_features(const Csr& A) {
  Features f;
  f.M = A.M;
  f.K = A.K;
  f.nnz = A.nnz;
  if (A.M == 0) return f;
  f.mean_deg = double(A.nnz) / A.M;
  double ss = 0;
  int64_t lt32 = 0, empty = 0;
  for (int i = 0; i < A.M; ++i) {
    int d = A.row_len(i);
    double dev = d - f.mean_deg;
    ss += dev * dev;
    f.max_deg = std::max(f.max_deg, d);
    lt32 += d < 32;
    empty += d == 0;
  }
  f.cov = f.mean_deg > 0 ? std::sqrt(ss / A.M) / f.mean_deg : 0.0;
  f.frac_lt32 = double(lt32) / A.M;
  f.empty_frac = double(empty) / A.M;
  return f;
}

// v1 + v2: O(M log M + nnz + K), used by tools/features for datasets.csv.
inline Features compute_features_full(const Csr& A) {
  Features f = compute_features(A);
  if (A.M == 0) return f;
  std::vector<int> len(size_t(A.M));
  int64_t lt8 = 0;
  for (int i = 0; i < A.M; ++i) {
    len[size_t(i)] = A.row_len(i);
    lt8 += len[size_t(i)] < 8;
    f.tiles += (len[size_t(i)] + 31) / 32;
  }
  f.frac_lt8 = double(lt8) / A.M;
  f.tile_fill = f.tiles ? double(A.nnz) / (32.0 * double(f.tiles)) : 0.0;
  std::sort(len.begin(), len.end());
  auto pct = [&](double q) { return len[std::min(size_t(A.M) - 1, size_t(q * (A.M - 1) + 0.5))]; };
  f.min_deg = len.front();
  f.p50_deg = pct(0.50);
  f.p90_deg = pct(0.90);
  f.p99_deg = pct(0.99);
  if (A.nnz > 0) {  // Gini with 1-based ranks over ascending lengths
    double wsum = 0;
    for (size_t r = 0; r < len.size(); ++r) wsum += double(r + 1) * len[r];
    f.gini = 2.0 * wsum / (double(A.M) * double(A.nnz)) - double(A.M + 1) / A.M;
  }
  if (A.K > 0 && A.nnz > 0) {
    std::vector<int64_t> cdeg(size_t(A.K), 0);
    double band = 0;
    std::vector<int> seen(size_t(A.K), -1);  // last 32-row window each column appeared in
    int64_t reused = 0;
    for (int i = 0; i < A.M; ++i) {
      const int w = i / 32;
      for (int p = A.rowptr[i]; p < A.rowptr[i + 1]; ++p) {
        const int c = A.colind[p];
        ++cdeg[size_t(c)];
        band += std::abs(double(i) - double(c));
        if (seen[size_t(c)] == w) ++reused;
        else seen[size_t(c)] = w;
      }
    }
    const double cmean = double(A.nnz) / A.K;
    double css = 0;
    for (int64_t d : cdeg) css += (double(d) - cmean) * (double(d) - cmean);
    f.col_cov = std::sqrt(css / A.K) / cmean;
    f.band = band / double(A.nnz) / A.K;
    f.reuse32 = double(reused) / double(A.nnz);
  }
  return f;
}

// CSV columns shared with results files (matrix,M,K,nnz,mean_deg,cov,max_deg,frac_lt32,...).
inline const char* features_csv_header() {
  return "matrix,M,K,nnz,mean_deg,cov,max_deg,frac_lt32,empty_frac,"
         "min_deg,p50_deg,p90_deg,p99_deg,gini,frac_lt8,tiles,tile_fill,col_cov,band,reuse32";
}

inline std::string features_csv_row(const std::string& name, const Features& f) {
  char buf[768];
  std::snprintf(buf, sizeof buf,
                "%s,%d,%d,%lld,%.6g,%.6g,%d,%.6g,%.6g,%d,%d,%d,%d,%.6g,%.6g,%lld,%.6g,%.6g,%.6g,%.6g", name.c_str(),
                f.M, f.K, (long long)f.nnz, f.mean_deg, f.cov, f.max_deg, f.frac_lt32, f.empty_frac, f.min_deg,
                f.p50_deg, f.p90_deg, f.p99_deg, f.gini, f.frac_lt8, (long long)f.tiles, f.tile_fill, f.col_cov,
                f.band, f.reuse32);
  return buf;
}

// "path/to/web-Google.csrbin" -> "web-Google"
inline std::string matrix_name(const std::string& path) {
  size_t s = path.find_last_of('/');
  std::string base = s == std::string::npos ? path : path.substr(s + 1);
  size_t d = base.rfind('.');
  return d == std::string::npos ? base : base.substr(0, d);
}

}  // namespace gespmm
