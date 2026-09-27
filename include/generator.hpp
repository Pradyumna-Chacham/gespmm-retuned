// Synthetic sparse matrices with mean degree (density) and degree skew as independent knobs.
//
//   regular    every row has exactly d nonzeros (CoV 0)
//   er         Erdos-Renyi: Poisson(d) row lengths (CoV ~ 1/sqrt(d))
//   lognormal  controlled skew: row lengths follow a lognormal with the requested CoV
//   rmat       Graph500 R-MAT (a,b,c) = (0.57,0.19,0.19), realistic power-law; skew not controlled
//
// For regular / er / lognormal, nnz is exactly M * d. Columns within a row are distinct,
// uniform over [0, K), sorted. Values are uniform [-1, 1) (kValueSeed), like every matrix.
// Output depends only on the parameters and seed, not on the number of OpenMP threads.
//
// Lognormal lengths use evenly spaced quantiles (the (i+0.5)/M percentiles, shuffled across
// rows) and a sigma calibrated by bisection so the lengths have exactly the requested CoV.
// Random sampling would make the measured CoV noisy at high skew, where a few extreme rows
// dominate the variance.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "csr.hpp"
#include "rng.hpp"

namespace gespmm {

enum class Dist { Regular, Er, Lognormal, Rmat };

struct GenParams {
  int M = 1 << 18;
  int K = 1 << 18;
  double deg = 16;   // mean nonzeros per row
  Dist dist = Dist::Lognormal;
  double cov = 1.0;  // lognormal only
  uint64_t seed = 1;
};

inline Dist parse_dist(const std::string& s) {
  if (s == "regular") return Dist::Regular;
  if (s == "er") return Dist::Er;
  if (s == "lognormal") return Dist::Lognormal;
  if (s == "rmat") return Dist::Rmat;
  throw std::runtime_error("unknown --dist " + s + " (regular|er|lognormal|rmat)");
}

namespace gen_detail {

// Inverse standard normal CDF (Acklam's rational approximation, |rel err| < 1.2e-9).
inline double inv_norm_cdf(double p) {
  static const double a[] = {-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
                             1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00};
  static const double b[] = {-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
                             6.680131188771972e+01, -1.328068155288572e+01};
  static const double c[] = {-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
                             -2.549671348583349e+00, 4.374664141464968e+00, 2.938163982698783e+00};
  static const double d[] = {7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
                             3.754408661907416e+00};
  const double lo = 0.02425, hi = 1 - lo;
  if (p < lo) {
    double q = std::sqrt(-2 * std::log(p));
    return (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
           ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  if (p > hi) {
    double q = std::sqrt(-2 * std::log(1 - p));
    return -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
           ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1);
  }
  double q = p - 0.5, r = q * q;
  return (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
         (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1);
}

inline double cov_of(const std::vector<double>& x) {
  double s = 0, ss = 0;
  for (double v : x) s += v;
  double mean = s / double(x.size());
  for (double v : x) ss += (v - mean) * (v - mean);
  return std::sqrt(ss / double(x.size())) / mean;
}

// Real-valued lognormal row lengths with mean d and CoV exactly `cov` (before rounding).
inline std::vector<double> lognormal_lengths(int M, double d, double cov) {
  std::vector<double> z(static_cast<size_t>(M)), x(static_cast<size_t>(M));
  for (int i = 0; i < M; ++i) z[i] = inv_norm_cdf((i + 0.5) / M);
  auto build = [&](double sigma) {
    for (int i = 0; i < M; ++i) x[i] = std::exp(sigma * z[i]);
    return cov_of(x);
  };
  double lo = 0, hi = 1;
  while (build(hi) < cov) {
    hi *= 2;
    if (hi > 64) throw std::runtime_error("CoV " + std::to_string(cov) + " unreachable with M=" + std::to_string(M));
  }
  for (int it = 0; it < 60; ++it) {
    double mid = 0.5 * (lo + hi);
    (build(mid) < cov ? lo : hi) = mid;
  }
  build(hi);
  double s = 0;
  for (double v : x) s += v;
  for (double& v : x) v *= d * M / s;
  return x;
}

inline int poisson(SplitMix64& rng, double lambda) {  // Knuth; fine for lambda <= ~700
  const double L = std::exp(-lambda);
  int k = 0;
  double p = 1;
  do { ++k; p *= rng.uniform01(); } while (p > L);
  return k - 1;
}

// Nudge random rows by +-1 until the lengths sum to exactly `target`.
inline void fix_total(std::vector<int>& len, int64_t target, int K, SplitMix64& rng) {
  int64_t sum = 0;
  for (int v : len) sum += v;
  const uint64_t M = len.size();
  while (sum < target) {
    int& v = len[rng.below(M)];
    if (v < K) { ++v; ++sum; }
  }
  while (sum > target) {
    int& v = len[rng.below(M)];
    if (v > 0) { --v; --sum; }
  }
}

// Fill CSR columns: row i gets len[i] distinct uniform columns from [0, K), sorted.
// Floyd's algorithm with a per-thread bitmap; per-row RNG streams make it thread-count independent.
inline Csr fill_columns(int M, int K, const std::vector<int>& len, uint64_t seed) {
  Csr A;
  A.M = M;
  A.K = K;
  A.rowptr.resize(size_t(M) + 1);
  int64_t total = 0;
  A.rowptr[0] = 0;
  for (int i = 0; i < M; ++i) {
    if (len[i] < 0 || len[i] > K) throw std::runtime_error("row length out of range");
    total += len[i];
    if (total > std::numeric_limits<int>::max()) throw std::runtime_error("nnz exceeds int32 CSR range");
    A.rowptr[i + 1] = int(total);
  }
  A.nnz = total;
  A.colind.resize(size_t(total));
  A.val.resize(size_t(total));
#pragma omp parallel
  {
    std::vector<uint64_t> bits(size_t(K) / 64 + 1, 0);
#pragma omp for schedule(dynamic, 256)
    for (int i = 0; i < M; ++i) {
      SplitMix64 rng(mix_seed(seed, uint64_t(i)));
      int* out = A.colind.data() + A.rowptr[i];
      const int n = len[i];
      int w = 0;
      for (int j = K - n; j < K; ++j) {
        int t = int(rng.below(uint64_t(j) + 1));
        int pick = (bits[size_t(t) >> 6] >> (t & 63)) & 1 ? j : t;
        bits[size_t(pick) >> 6] |= 1ull << (pick & 63);
        out[w++] = pick;
      }
      for (int k = 0; k < n; ++k) bits[size_t(out[k]) >> 6] &= ~(1ull << (out[k] & 63));
      std::sort(out, out + n);
    }
  }
  return A;
}

inline Csr rmat(const GenParams& p) {
  if (p.M != p.K || p.M <= 0 || (p.M & (p.M - 1)) != 0) throw std::runtime_error("rmat needs M == K == power of two");
  int scale = 0;
  while ((1 << scale) < p.M) ++scale;
  const int64_t E = int64_t(std::llround(p.deg * p.M));
  const double a = 0.57, b = 0.19, c = 0.19;
  Coo coo;
  coo.M = p.M;
  coo.K = p.K;
  coo.row.resize(size_t(E));
  coo.col.resize(size_t(E));
  const int64_t chunk = 1 << 16;
#pragma omp parallel for schedule(dynamic, 1)
  for (int64_t c0 = 0; c0 < E; c0 += chunk) {
    SplitMix64 rng(mix_seed(p.seed, uint64_t(c0 / chunk)));
    for (int64_t e = c0; e < std::min(E, c0 + chunk); ++e) {
      int r = 0, s = 0;
      for (int lvl = 0; lvl < scale; ++lvl) {
        double u = rng.uniform01();
        int rb = u >= a + b, cb = (u >= a && u < a + b) || u >= a + b + c;
        r = (r << 1) | rb;
        s = (s << 1) | cb;
      }
      coo.row[size_t(e)] = r;
      coo.col[size_t(e)] = s;
    }
  }
  // Graph500 relabels vertices so high-degree vertices are not clustered at low ids.
  std::vector<int> perm(size_t(p.M));
  for (int i = 0; i < p.M; ++i) perm[i] = i;
  SplitMix64 prng(mix_seed(p.seed, 0xFFFFFFFFull));
  for (int i = p.M - 1; i > 0; --i) std::swap(perm[i], perm[prng.below(uint64_t(i) + 1)]);
  for (int64_t e = 0; e < E; ++e) {
    coo.row[size_t(e)] = perm[coo.row[size_t(e)]];
    coo.col[size_t(e)] = perm[coo.col[size_t(e)]];
  }
  return coo_to_csr(coo);  // merges duplicate edges
}

}  // namespace gen_detail

inline Csr generate(const GenParams& p) {
  if (p.M <= 0 || p.K <= 0 || p.deg <= 0 || p.deg > p.K) throw std::runtime_error("bad generator parameters");
  Csr A;
  if (p.dist == Dist::Rmat) {
    A = gen_detail::rmat(p);
  } else {
    const int64_t target = int64_t(std::llround(p.deg * p.M));
    std::vector<int> len(size_t(p.M));
    SplitMix64 rng(mix_seed(p.seed, 0xABCDEFull));
    if (p.dist == Dist::Regular) {
      std::fill(len.begin(), len.end(), int(p.deg));
    } else if (p.dist == Dist::Er) {
      for (int& v : len) v = std::min(gen_detail::poisson(rng, p.deg), p.K);
    } else {
      if (p.cov <= 0) throw std::runtime_error("lognormal needs --cov > 0 (use --dist regular for CoV 0)");
      std::vector<double> x = gen_detail::lognormal_lengths(p.M, p.deg, p.cov);
      for (int i = p.M - 1; i > 0; --i) std::swap(x[i], x[rng.below(uint64_t(i) + 1)]);  // spread over rows
      for (int i = 0; i < p.M; ++i) {
        double v = std::min(x[i], double(p.K));
        double fl = std::floor(v);
        len[i] = int(fl) + (rng.uniform01() < v - fl);  // unbiased rounding keeps the mean
      }
    }
    gen_detail::fix_total(len, target, p.K, rng);
    A = gen_detail::fill_columns(p.M, p.K, len, p.seed);
  }
  assign_random_values(A);
  return A;
}

}  // namespace gespmm
