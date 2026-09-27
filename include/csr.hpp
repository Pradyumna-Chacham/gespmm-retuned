// CSR container, .csrbin I/O, and Matrix Market -> CSR conversion.
//
// .csrbin layout (little-endian):
//   char[4] "CSR1" | int64 M, K, nnz | int32 rowptr[M+1] | int32 colind[nnz] | float val[nnz]
// Invariants (checked on load): rowptr[0]=0, non-decreasing, rowptr[M]=nnz,
// 0 <= colind < K, columns strictly increasing within a row (sorted, no duplicates).
#pragma once
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "rng.hpp"

namespace gespmm {

struct Csr {
  int M = 0, K = 0;
  int64_t nnz = 0;
  std::vector<int> rowptr;  // M+1
  std::vector<int> colind;  // nnz
  std::vector<float> val;   // nnz

  int row_len(int i) const { return rowptr[i + 1] - rowptr[i]; }
};

// Throws std::runtime_error describing the first violated invariant.
inline void check_csr(const Csr& A) {
  auto fail = [](const std::string& m) { throw std::runtime_error("invalid CSR: " + m); };
  if (A.M < 0 || A.K < 0) fail("negative dimension");
  if (A.rowptr.size() != size_t(A.M) + 1) fail("rowptr size != M+1");
  if (A.colind.size() != size_t(A.nnz) || A.val.size() != size_t(A.nnz)) fail("array size != nnz");
  if (A.rowptr[0] != 0) fail("rowptr[0] != 0");
  if (A.rowptr[A.M] != A.nnz) fail("rowptr[M] != nnz");
  for (int i = 0; i < A.M; ++i) {
    int lo = A.rowptr[i], hi = A.rowptr[i + 1];
    if (hi < lo) fail("rowptr decreases at row " + std::to_string(i));
    for (int p = lo; p < hi; ++p) {
      int c = A.colind[p];
      if (c < 0 || c >= A.K) fail("column out of range at row " + std::to_string(i));
      if (p > lo && c <= A.colind[p - 1]) fail("columns not strictly increasing at row " + std::to_string(i));
    }
  }
}

// ------------------------------------------------------------------ .csrbin

inline void save_csrbin(const Csr& A, const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot write " + path);
  int64_t hdr[3] = {A.M, A.K, A.nnz};
  bool ok = std::fwrite("CSR1", 1, 4, f) == 4 && std::fwrite(hdr, sizeof hdr, 1, f) == 1 &&
            std::fwrite(A.rowptr.data(), sizeof(int), A.rowptr.size(), f) == A.rowptr.size() &&
            std::fwrite(A.colind.data(), sizeof(int), A.colind.size(), f) == A.colind.size() &&
            std::fwrite(A.val.data(), sizeof(float), A.val.size(), f) == A.val.size();
  ok = (std::fclose(f) == 0) && ok;
  if (!ok) throw std::runtime_error("short write to " + path);
}

inline Csr load_csrbin(const std::string& path, bool validate = true) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  char magic[4];
  int64_t hdr[3];
  if (std::fread(magic, 1, 4, f) != 4 || std::memcmp(magic, "CSR1", 4) != 0 ||
      std::fread(hdr, sizeof hdr, 1, f) != 1) {
    std::fclose(f);
    throw std::runtime_error(path + ": not a .csrbin file");
  }
  if (hdr[0] < 0 || hdr[1] < 0 || hdr[2] < 0 || hdr[0] > std::numeric_limits<int>::max() ||
      hdr[1] > std::numeric_limits<int>::max() || hdr[2] > std::numeric_limits<int>::max()) {
    std::fclose(f);
    throw std::runtime_error(path + ": header out of int32 range");
  }
  Csr A;
  A.M = int(hdr[0]);
  A.K = int(hdr[1]);
  A.nnz = hdr[2];
  A.rowptr.resize(size_t(A.M) + 1);
  A.colind.resize(size_t(A.nnz));
  A.val.resize(size_t(A.nnz));
  bool ok = std::fread(A.rowptr.data(), sizeof(int), A.rowptr.size(), f) == A.rowptr.size() &&
            std::fread(A.colind.data(), sizeof(int), A.colind.size(), f) == A.colind.size() &&
            std::fread(A.val.data(), sizeof(float), A.val.size(), f) == A.val.size();
  char extra;
  ok = ok && std::fread(&extra, 1, 1, f) == 0;  // no trailing bytes
  std::fclose(f);
  if (!ok) throw std::runtime_error(path + ": truncated or oversized file");
  if (validate) check_csr(A);
  return A;
}

// ------------------------------------------------------------------ COO -> CSR

struct Coo {
  int M = 0, K = 0;
  std::vector<int> row, col;
  std::vector<float> val;  // may be empty (pattern)
};

// Counting sort by row, sort columns within each row, merge duplicates (values summed).
inline Csr coo_to_csr(const Coo& c) {
  const size_t n = c.row.size();
  const bool has_val = !c.val.empty();
  std::vector<int64_t> start(size_t(c.M) + 1, 0);
  for (size_t e = 0; e < n; ++e) start[size_t(c.row[e]) + 1]++;
  for (int i = 0; i < c.M; ++i) start[i + 1] += start[i];

  std::vector<std::pair<int, float>> ent(n);
  {
    std::vector<int64_t> pos(start.begin(), start.end() - 1);
    for (size_t e = 0; e < n; ++e) ent[size_t(pos[c.row[e]]++)] = {c.col[e], has_val ? c.val[e] : 0.0f};
  }

  // Sort + dedupe each row in place; remember each row's deduplicated length.
  std::vector<int64_t> len(size_t(c.M), 0);
#pragma omp parallel for schedule(dynamic, 1024)
  for (int i = 0; i < c.M; ++i) {
    auto b = ent.begin() + start[i], e = ent.begin() + start[i + 1];
    std::sort(b, e, [](const auto& x, const auto& y) { return x.first < y.first; });
    int64_t w = 0;
    for (auto it = b; it != e; ++it) {
      if (w > 0 && b[w - 1].first == it->first) b[w - 1].second += it->second;
      else b[w++] = *it;
    }
    len[i] = w;
  }

  int64_t total = 0;
  for (int i = 0; i < c.M; ++i) total += len[i];
  if (total > std::numeric_limits<int>::max())
    throw std::runtime_error("nnz " + std::to_string(total) + " exceeds int32 CSR range");

  Csr A;
  A.M = c.M;
  A.K = c.K;
  A.nnz = total;
  A.rowptr.resize(size_t(c.M) + 1);
  A.colind.resize(size_t(total));
  A.val.resize(size_t(total));
  A.rowptr[0] = 0;
  for (int i = 0; i < c.M; ++i) A.rowptr[i + 1] = A.rowptr[i] + int(len[i]);
#pragma omp parallel for schedule(dynamic, 1024)
  for (int i = 0; i < c.M; ++i) {
    for (int64_t k = 0; k < len[i]; ++k) {
      A.colind[size_t(A.rowptr[i] + k)] = ent[size_t(start[i] + k)].first;
      A.val[size_t(A.rowptr[i] + k)] = ent[size_t(start[i] + k)].second;
    }
  }
  return A;
}

// Overwrite values with uniform [-1, 1) in CSR order. Performance does not depend on the
// values, but random values make validation catch indexing bugs (the paper used all ones).
inline void assign_random_values(Csr& A, uint64_t seed = kValueSeed) {
  SplitMix64 rng(seed);
  for (auto& v : A.val) v = rng.uniform_pm1();
}

// ------------------------------------------------------------------ Matrix Market

namespace detail {
inline bool mm_has(const std::string& s, const char* w) { return s.find(w) != std::string::npos; }
inline const char* skip_ws(const char* p, const char* end) {
  while (p < end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
  return p;
}
inline const char* next_line(const char* p, const char* end) {
  while (p < end && *p != '\n') ++p;
  return p < end ? p + 1 : end;
}
}  // namespace detail

// Reads a coordinate Matrix Market file (real / integer / pattern; general / symmetric /
// skew-symmetric / hermitian). Symmetric storage is expanded to both triangles.
// Complex and array (dense) formats are rejected.
inline Coo read_mtx(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot open " + path);
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::string buf(size_t(sz), '\0');
  size_t got = std::fread(&buf[0], 1, buf.size(), f);
  std::fclose(f);
  if (got != buf.size()) throw std::runtime_error(path + ": read failed");

  const char* p = buf.data();
  const char* end = p + buf.size();
  const char* nl = detail::next_line(p, end);
  std::string banner(p, nl);
  for (auto& ch : banner) ch = char(std::tolower(ch));
  if (!detail::mm_has(banner, "%%matrixmarket") || !detail::mm_has(banner, "matrix"))
    throw std::runtime_error(path + ": missing %%MatrixMarket banner");
  if (!detail::mm_has(banner, "coordinate")) throw std::runtime_error(path + ": only coordinate format supported");
  if (detail::mm_has(banner, "complex")) throw std::runtime_error(path + ": complex matrices not supported");
  const bool pattern = detail::mm_has(banner, "pattern");
  const bool skew = detail::mm_has(banner, "skew-symmetric");
  const bool sym = skew || detail::mm_has(banner, "symmetric") || detail::mm_has(banner, "hermitian");
  p = nl;

  while (p < end && (*p == '%' || *p == '\n' || *p == '\r')) p = detail::next_line(p, end);  // comments
  char* q;
  long long M = std::strtoll(p, &q, 10);
  long long K = std::strtoll(q, &q, 10);
  long long nz = std::strtoll(q, &q, 10);
  if (M < 0 || K < 0 || nz < 0 || M > std::numeric_limits<int>::max() || K > std::numeric_limits<int>::max())
    throw std::runtime_error(path + ": bad size line");
  p = detail::next_line(q, end);

  Coo c;
  c.M = int(M);
  c.K = int(K);
  size_t cap = size_t(nz) * (sym ? 2 : 1);
  c.row.reserve(cap);
  c.col.reserve(cap);
  if (!pattern) c.val.reserve(cap);
  long long seen = 0;
  while (p < end && seen < nz) {
    p = detail::skip_ws(p, end);
    if (p >= end) break;
    if (*p == '\n' || *p == '%') { p = detail::next_line(p, end); continue; }
    long long i = std::strtoll(p, &q, 10);
    long long j = std::strtoll(q, &q, 10);
    double v = pattern ? 1.0 : std::strtod(q, &q);
    if (i < 1 || i > M || j < 1 || j > K)
      throw std::runtime_error(path + ": entry " + std::to_string(seen + 1) + " out of range");
    c.row.push_back(int(i - 1));
    c.col.push_back(int(j - 1));
    if (!pattern) c.val.push_back(float(v));
    if (sym && i != j) {
      c.row.push_back(int(j - 1));
      c.col.push_back(int(i - 1));
      if (!pattern) c.val.push_back(float(skew ? -v : v));
    }
    ++seen;
    p = detail::next_line(q, end);
  }
  if (seen != nz)
    throw std::runtime_error(path + ": expected " + std::to_string(nz) + " entries, found " + std::to_string(seen));
  return c;
}

}  // namespace gespmm
