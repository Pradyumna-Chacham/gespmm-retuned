// Vertex relabeling for the locality study (Should item I-9, experiment X14, decision D-129).
//
// A graph's vertex numbering decides which rows of B neighbouring rows of A read, and so how much of
// B the L2 cache can reuse. The same graph under a different numbering is P A P^T: same degrees,
// same nnz, same work, different locality. Orders:
//   random   a seeded shuffle (destroys whatever locality the original numbering had)
//   degree   longest rows first (hubs together; a common GNN preprocessing step)
//   rcm      reverse Cuthill-McKee on the symmetrized pattern (minimizes bandwidth: neighbours get
//            nearby ids)
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <queue>
#include <stdexcept>
#include <string>
#include <vector>

#include "csr.hpp"
#include "rng.hpp"

namespace gespmm {

// new_of_old[i] = new id of vertex i. Square matrices only.
inline std::vector<int> order_random(int n, uint64_t seed = 99) {
  std::vector<int> perm(static_cast<size_t>(n));
  std::iota(perm.begin(), perm.end(), 0);
  SplitMix64 rng(seed);
  for (int i = n - 1; i > 0; --i) std::swap(perm[size_t(i)], perm[size_t(rng.below(uint64_t(i) + 1))]);
  return perm;  // a random bijection is its own kind of new_of_old
}

inline std::vector<int> order_degree(const Csr& A) {
  std::vector<int> by(static_cast<size_t>(A.M));
  std::iota(by.begin(), by.end(), 0);
  std::stable_sort(by.begin(), by.end(), [&](int a, int b) { return A.row_len(a) > A.row_len(b); });
  std::vector<int> new_of_old(static_cast<size_t>(A.M));
  for (int k = 0; k < A.M; ++k) new_of_old[size_t(by[size_t(k)])] = k;
  return new_of_old;
}

// Symmetrized adjacency (A + A^T, no self loops), as CSR-like arrays.
inline void symmetric_pattern(const Csr& A, std::vector<int64_t>& ptr, std::vector<int>& adj) {
  const int n = A.M;
  std::vector<int64_t> deg(static_cast<size_t>(n) + 1, 0);
  for (int i = 0; i < n; ++i)
    for (int p = A.rowptr[i]; p < A.rowptr[i + 1]; ++p) {
      const int j = A.colind[p];
      if (j == i) continue;
      ++deg[size_t(i) + 1];
      ++deg[size_t(j) + 1];
    }
  ptr.assign(deg.begin(), deg.end());
  for (int i = 0; i < n; ++i) ptr[size_t(i) + 1] += ptr[size_t(i)];
  adj.assign(size_t(ptr[size_t(n)]), 0);
  std::vector<int64_t> at(ptr.begin(), ptr.end() - 1);
  for (int i = 0; i < n; ++i)
    for (int p = A.rowptr[i]; p < A.rowptr[i + 1]; ++p) {
      const int j = A.colind[p];
      if (j == i) continue;
      adj[size_t(at[size_t(i)]++)] = j;
      adj[size_t(at[size_t(j)]++)] = i;
    }
  for (int i = 0; i < n; ++i) {  // sort each list; duplicates ((i,j) and (j,i) both in A) are harmless,
                                  // the BFS skips vertices it has seen
    auto b = adj.begin() + ptr[size_t(i)], e = adj.begin() + ptr[size_t(i) + 1];
    std::sort(b, e);
  }
}

inline std::vector<int> order_rcm(const Csr& A) {
  const int n = A.M;
  std::vector<int64_t> ptr;
  std::vector<int> adj;
  symmetric_pattern(A, ptr, adj);
  auto degree = [&](int v) { return int(ptr[size_t(v) + 1] - ptr[size_t(v)]); };
  std::vector<char> seen(static_cast<size_t>(n), 0);
  std::vector<int> order;
  order.reserve(size_t(n));
  std::vector<int> level(static_cast<size_t>(n), -1);

  // BFS from s over unvisited vertices; returns the last vertex of minimum degree in the deepest level.
  auto farthest = [&](int s, std::vector<int>& touched) {
    std::queue<int> q;
    q.push(s);
    level[size_t(s)] = 0;
    touched.push_back(s);
    int best = s;
    while (!q.empty()) {
      const int v = q.front();
      q.pop();
      if (level[size_t(v)] > level[size_t(best)] ||
          (level[size_t(v)] == level[size_t(best)] && degree(v) < degree(best)))
        best = v;
      for (int64_t p = ptr[size_t(v)]; p < ptr[size_t(v) + 1]; ++p) {
        const int w = adj[size_t(p)];
        if (!seen[size_t(w)] && level[size_t(w)] < 0) {
          level[size_t(w)] = level[size_t(v)] + 1;
          touched.push_back(w);
          q.push(w);
        }
      }
    }
    for (int v : touched) level[size_t(v)] = -1;
    touched.clear();
    return best;
  };

  std::vector<int> by_degree(static_cast<size_t>(n));
  std::iota(by_degree.begin(), by_degree.end(), 0);
  std::stable_sort(by_degree.begin(), by_degree.end(), [&](int a, int b) { return degree(a) < degree(b); });
  std::vector<int> touched, nb;
  for (int root : by_degree) {  // one component at a time, from its lowest-degree vertex
    if (seen[size_t(root)]) continue;
    const int start = farthest(root, touched);  // one George-Liu step: a pseudo-peripheral start
    size_t head = order.size();
    order.push_back(start);
    seen[size_t(start)] = 1;
    while (head < order.size()) {
      const int v = order[head++];
      nb.clear();
      for (int64_t p = ptr[size_t(v)]; p < ptr[size_t(v) + 1]; ++p) {
        const int w = adj[size_t(p)];
        if (!seen[size_t(w)]) {
          seen[size_t(w)] = 1;
          nb.push_back(w);
        }
      }
      std::stable_sort(nb.begin(), nb.end(), [&](int a, int b) { return degree(a) < degree(b); });
      order.insert(order.end(), nb.begin(), nb.end());
    }
  }
  std::vector<int> new_of_old(static_cast<size_t>(n));
  for (int k = 0; k < n; ++k) new_of_old[size_t(order[size_t(n - 1 - k)])] = k;  // reversed
  return new_of_old;
}

// P A P^T: row i becomes row new_of_old[i], column j becomes new_of_old[j]; values travel along.
inline Csr permute_symmetric(const Csr& A, const std::vector<int>& new_of_old) {
  if (A.M != A.K) throw std::runtime_error("permute_symmetric: matrix is not square");
  const int n = A.M;
  std::vector<int> old_of_new(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) old_of_new[size_t(new_of_old[size_t(i)])] = i;
  Csr B;
  B.M = B.K = n;
  B.nnz = A.nnz;
  B.rowptr.assign(size_t(n) + 1, 0);
  for (int r = 0; r < n; ++r) B.rowptr[size_t(r) + 1] = B.rowptr[size_t(r)] + A.row_len(old_of_new[size_t(r)]);
  B.colind.resize(size_t(A.nnz));
  B.val.resize(size_t(A.nnz));
  std::vector<std::pair<int, float>> row;
  for (int r = 0; r < n; ++r) {
    const int o = old_of_new[size_t(r)];
    row.clear();
    for (int p = A.rowptr[o]; p < A.rowptr[o + 1]; ++p) row.emplace_back(new_of_old[size_t(A.colind[p])], A.val[p]);
    std::sort(row.begin(), row.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    int at = B.rowptr[size_t(r)];
    for (const auto& [c, v] : row) {
      B.colind[size_t(at)] = c;
      B.val[size_t(at++)] = v;
    }
  }
  return B;
}

// Mean |i - j| over nonzeros: how far a row's neighbours are, in ids (the quantity RCM reduces).
inline double mean_distance(const Csr& A) {
  double s = 0;
  for (int i = 0; i < A.M; ++i)
    for (int p = A.rowptr[i]; p < A.rowptr[i + 1]; ++p) s += std::abs(double(A.colind[p]) - i);
  return A.nnz ? s / double(A.nnz) : 0.0;
}

}  // namespace gespmm
