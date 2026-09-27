// Structural features of a sparse matrix: the x-axes of the sparsity study and the inputs
// of the learned kernel selector.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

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
};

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

// CSV columns shared with results files (matrix,M,K,nnz,mean_deg,cov,max_deg,frac_lt32,...).
inline const char* features_csv_header() { return "matrix,M,K,nnz,mean_deg,cov,max_deg,frac_lt32,empty_frac"; }

inline std::string features_csv_row(const std::string& name, const Features& f) {
  char buf[512];
  std::snprintf(buf, sizeof buf, "%s,%d,%d,%lld,%.6g,%.6g,%d,%.6g,%.6g", name.c_str(), f.M, f.K,
                (long long)f.nnz, f.mean_deg, f.cov, f.max_deg, f.frac_lt32, f.empty_frac);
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
