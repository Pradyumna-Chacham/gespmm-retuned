// Label parsing, dispatch, and the MKL baseline for the CPU variants.
#include "spmm_cpu.hpp"

#include <cctype>
#include <cstdio>
#include <stdexcept>

#include <omp.h>

#include <vector>

#ifdef GESPMM_HAVE_MKL
#include <mkl.h>
#endif
#ifdef GESPMM_HAVE_AOCL
#include <aoclsparse.h>
#endif

namespace gespmm {
namespace cpu {

std::string CpuConfig::label() const {
  std::string s;
  switch (algo) {
    case Algo::Serial: s = "serial"; break;
    case Algo::OmpRows: s = "omp:" + sched + ":" + std::to_string(chunk); break;
    case Algo::Blocked: s = "blk" + std::to_string(nb) + ":" + sched + ":" + std::to_string(chunk); break;
    case Algo::Merge: s = k > 1 ? "merge:" + std::to_string(k) : "merge"; break;
    case Algo::Mkl:
      s = "mkl";
      if (mkl_col) s += "+col";
      if (mkl_mem == 0 || mkl_mem == 1) s += "+mem" + std::to_string(mkl_mem);
      if (mkl_ord) s += "+ord";
      if (mkl_hint != 100) s += "+h" + std::to_string(mkl_hint);
      return s;
    case Algo::Aocl: return "aocl";
  }
  if (pf > 0) s += "+pf" + std::to_string(pf);
  if (algo == Algo::OmpRows || algo == Algo::Merge) {
    if (pk == 0) s += "+pk0";
    else if (pk != 4) s += "+pk" + std::to_string(pk);
  }
  return simd == 512 ? s : s + "@" + std::to_string(simd);
}

CpuConfig parse_cpu_config(const std::string& in) {
  CpuConfig c;
  std::string s = in;
  const size_t at = s.find('@');
  if (at != std::string::npos) {
    c.simd = std::stoi(s.substr(at + 1));
    s = s.substr(0, at);
    if (c.simd != 512 && c.simd != 256 && c.simd != 0) throw std::runtime_error("simd must be 512, 256 or 0: " + in);
  }
  bool pk_given = false;
  // Suffixes +pf<D> and +pk<R>, in either order; each is a run of digits after its tag.
  for (const char* tag : {"+pf", "+pk"}) {
    const size_t plus = s.find(tag);
    if (plus == std::string::npos) continue;
    size_t end = plus + 3;
    while (end < s.size() && std::isdigit(static_cast<unsigned char>(s[end]))) ++end;
    if (end == plus + 3) throw std::runtime_error(std::string(tag) + " needs a number: " + in);
    const int v = std::stoi(s.substr(plus + 3, end - plus - 3));
    s.erase(plus, end - plus);
    if (tag[2] == 'f') {
      c.pf = v;
      if (c.pf <= 0) throw std::runtime_error("prefetch distance must be positive: " + in);
    } else {
      c.pk = v;
      pk_given = true;
      if (c.pk != 0 && c.pk != 1 && c.pk != 2 && c.pk != 4) throw std::runtime_error("+pk must be 0, 1, 2 or 4: " + in);
    }
  }
  if (s.find("+p") != std::string::npos) throw std::runtime_error("bad suffix in '" + in + "'");
  if (s == "mkl" || s.rfind("mkl+", 0) == 0) {
    if (c.pf || pk_given) throw std::runtime_error("+pf / +pk are not allowed on mkl: " + in);
    c.algo = Algo::Mkl;
    c.pk = 0;
    bool col = false, mem = false, ord = false, hint = false;
    size_t p = 3;
    while (p < s.size()) {  // s[p] == '+'
      size_t q = s.find('+', p + 1);
      const std::string t = s.substr(p + 1, q == std::string::npos ? std::string::npos : q - p - 1);
      p = q == std::string::npos ? s.size() : q;
      auto once = [&](bool& seen) {
        if (seen) throw std::runtime_error("repeated mkl suffix '" + t + "': " + in);
        seen = true;
      };
      if (t == "col") {
        once(col);
        c.mkl_col = 1;
      } else if (t == "mem0" || t == "mem1") {
        once(mem);
        c.mkl_mem = t[3] - '0';
      } else if (t == "ord") {
        once(ord);
        c.mkl_ord = 1;
      } else if (t.size() >= 2 && t.size() <= 10 && t[0] == 'h' &&
                 t.find_first_not_of("0123456789", 1) == std::string::npos) {
        once(hint);
        c.mkl_hint = std::stoi(t.substr(1));
      } else {
        throw std::runtime_error("bad mkl suffix '" + t + "' in '" + in + "'");
      }
    }
    return c;
  }
  if (s.find('+') != std::string::npos) throw std::runtime_error("bad suffix in '" + in + "'");
  if (s == "aocl") {
    if (c.pf || pk_given) throw std::runtime_error("+pf / +pk are not allowed on aocl: " + in);
    c.algo = Algo::Aocl;
    c.pk = 0;
    return c;
  }
  if (s == "serial") {
    if (c.pf || pk_given) throw std::runtime_error("+pf / +pk are not allowed on serial: " + in);
    c.algo = Algo::Serial;
    c.pk = 0;
    return c;
  }
  if (s == "merge" || s.rfind("merge:", 0) == 0) {
    c.algo = Algo::Merge;
    if (s.size() > 5) {
      c.k = std::stoi(s.substr(6));
      if (c.k <= 0) throw std::runtime_error("merge segments per thread must be positive: " + in);
    }
    return c;
  }
  // omp:<sched>:<chunk> or blk<NB>:<sched>:<chunk>
  const size_t a = s.find(':'), b = s.find(':', a == std::string::npos ? a : a + 1);
  if (a == std::string::npos || b == std::string::npos) throw std::runtime_error("bad cpu variant '" + in + "'");
  const std::string head = s.substr(0, a);
  c.sched = s.substr(a + 1, b - a - 1);
  c.chunk = std::stoi(s.substr(b + 1));
  if (c.sched != "static" && c.sched != "dynamic" && c.sched != "guided")
    throw std::runtime_error("schedule must be static, dynamic or guided: " + in);
  if (head == "omp") {
    c.algo = Algo::OmpRows;
  } else if (head.rfind("blk", 0) == 0) {
    c.algo = Algo::Blocked;
    if (pk_given) throw std::runtime_error("+pk is not allowed on blk: " + in);
    c.pk = 0;
    c.nb = std::stoi(head.substr(3));
    if (c.nb <= 0) throw std::runtime_error("block width must be positive: " + in);
  } else {
    throw std::runtime_error("bad cpu variant '" + in + "'");
  }
  return c;
}

static void set_schedule(const CpuConfig& c) {
  omp_sched_t kind = c.sched == "dynamic" ? omp_sched_dynamic : c.sched == "guided" ? omp_sched_guided : omp_sched_static;
  omp_set_schedule(kind, c.chunk);  // chunk 0 = implementation default
}

#ifdef GESPMM_HAVE_MKL
static sparse_matrix_t g_mkl = nullptr;
static matrix_descr g_descr;
static bool g_mkl_col = false;
static std::vector<float> g_Bcol, g_Ccol;  // +col: B (K x N) and C (M x N), column-major
static int g_mkl_M = 0;
#endif
#ifdef GESPMM_HAVE_AOCL
static aoclsparse_matrix g_aocl = nullptr;
static aoclsparse_mat_descr g_adescr = nullptr;
#endif

void run_config(const CpuConfig& c, const Csr& A, const float* B, float* C, int N, double* busy) {
  if (c.algo == Algo::Mkl) {
#ifdef GESPMM_HAVE_MKL
    if (g_mkl_col)
      mkl_sparse_s_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.0f, g_mkl, g_descr, SPARSE_LAYOUT_COLUMN_MAJOR, g_Bcol.data(), N,
                      A.K, 0.0f, g_Ccol.data(), A.M);
    else
      mkl_sparse_s_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.0f, g_mkl, g_descr, SPARSE_LAYOUT_ROW_MAJOR, B, N, N, 0.0f, C, N);
    return;
#else
    throw std::runtime_error("MKL not compiled in");
#endif
  }
  if (c.algo == Algo::Aocl) {
#ifdef GESPMM_HAVE_AOCL
    aoclsparse_scsrmm(aoclsparse_operation_none, 1.0f, g_aocl, g_adescr, aoclsparse_order_row, B, N, N, 0.0f, C, N);
    return;
#else
    throw std::runtime_error("AOCL-Sparse not compiled in");
#endif
  }
  set_schedule(c);
#define GESPMM_DISPATCH(NS)                                  \
  switch (c.algo) {                                          \
    case Algo::Serial: NS::serial(A, B, C, N, 0); return;       \
    case Algo::OmpRows: NS::omp_rows(A, B, C, N, busy, c.pf, c.pk); return; \
    case Algo::Blocked: NS::blocked(A, B, C, N, c.nb, busy, c.pf); return; \
    case Algo::Merge: NS::omp_merge(A, B, C, N, busy, c.pf, c.k, c.pk); return; \
    default: return;                                         \
  }
  if (c.simd == 512) GESPMM_DISPATCH(avx512)
  if (c.simd == 256) GESPMM_DISPATCH(avx2)
  GESPMM_DISPATCH(scalar)
#undef GESPMM_DISPATCH
}

bool mkl_available() {
#ifdef GESPMM_HAVE_MKL
  return true;
#else
  return false;
#endif
}

bool mkl_prepare(const Csr& A, int N, double* preprocess_ms) {
  CpuConfig c;
  c.algo = Algo::Mkl;
  return mkl_prepare(A, N, preprocess_ms, c, nullptr);
}

bool mkl_prepare(const Csr& A, int N, double* preprocess_ms, const CpuConfig& c, const float* B) {
#ifdef GESPMM_HAVE_MKL
  mkl_release();
  mkl_set_num_threads(omp_get_max_threads());
  // MKL's CSR API takes non-const pointers but does not modify the arrays.
  int* rp = const_cast<int*>(A.rowptr.data());
  sparse_status_t s = mkl_sparse_s_create_csr(&g_mkl, SPARSE_INDEX_BASE_ZERO, A.M, A.K, rp, rp + 1,
                                              const_cast<int*>(A.colind.data()), const_cast<float*>(A.val.data()));
  if (s != SPARSE_STATUS_SUCCESS) return false;
  g_descr.type = SPARSE_MATRIX_TYPE_GENERAL;
  g_descr.mode = SPARSE_FILL_MODE_FULL;
  g_descr.diag = SPARSE_DIAG_NON_UNIT;
  const sparse_layout_t layout = c.mkl_col ? SPARSE_LAYOUT_COLUMN_MAJOR : SPARSE_LAYOUT_ROW_MAJOR;
  const double t0 = omp_get_wtime();
  if (c.mkl_ord) mkl_sparse_order(g_mkl);
  if (c.mkl_hint > 0) mkl_sparse_set_mm_hint(g_mkl, SPARSE_OPERATION_NON_TRANSPOSE, g_descr, layout, N, c.mkl_hint);
  if (c.mkl_mem >= 0) mkl_sparse_set_memory_hint(g_mkl, c.mkl_mem ? SPARSE_MEMORY_AGGRESSIVE : SPARSE_MEMORY_NONE);
  s = mkl_sparse_optimize(g_mkl);
  *preprocess_ms = (omp_get_wtime() - t0) * 1e3;
  g_mkl_col = c.mkl_col != 0;
  g_mkl_M = A.M;
  if (g_mkl_col) {  // layout copies stay outside preprocess_ms
    if (!B) return false;
    g_Bcol.resize(size_t(A.K) * N);
    for (int r = 0; r < A.K; ++r)
      for (int j = 0; j < N; ++j) g_Bcol[size_t(j) * A.K + r] = B[size_t(r) * N + j];
    g_Ccol.assign(size_t(A.M) * N, 0.0f);
  }
  return s == SPARSE_STATUS_SUCCESS;
#else
  (void)A; (void)N; (void)preprocess_ms; (void)c; (void)B;
  return false;
#endif
}

void mkl_fetch(float* C, int M, int N) {
#ifdef GESPMM_HAVE_MKL
  if (!g_mkl_col) return;
  for (int j = 0; j < N; ++j)
    for (int r = 0; r < M; ++r) C[size_t(r) * N + j] = g_Ccol[size_t(j) * M + r];
#else
  (void)C; (void)M; (void)N;
#endif
}

void mkl_release() {
#ifdef GESPMM_HAVE_MKL
  if (g_mkl) mkl_sparse_destroy(g_mkl);
  g_mkl = nullptr;
  g_mkl_col = false;
  std::vector<float>().swap(g_Bcol);
  std::vector<float>().swap(g_Ccol);
#endif
}

bool aocl_available() {
#ifdef GESPMM_HAVE_AOCL
  return true;
#else
  return false;
#endif
}

const char* aocl_version() {
#if defined(GESPMM_HAVE_AOCL) && defined(GESPMM_AOCL_VERSION)
  return GESPMM_AOCL_VERSION;
#else
  return "none";
#endif
}

bool aocl_prepare(const Csr& A, int N, double* preprocess_ms) {
#ifdef GESPMM_HAVE_AOCL
  aocl_release();
  // AOCL-Sparse reads the OpenMP thread count of the calling thread (omp_get_max_threads); the caller has set it.
  aoclsparse_int* rp = const_cast<aoclsparse_int*>(A.rowptr.data());
  aoclsparse_status s = aoclsparse_create_scsr(&g_aocl, aoclsparse_index_base_zero, A.M, A.K, aoclsparse_int(A.nnz), rp,
                                               const_cast<aoclsparse_int*>(A.colind.data()), const_cast<float*>(A.val.data()));
  if (s != aoclsparse_status_success) return false;
  if (aoclsparse_create_mat_descr(&g_adescr) != aoclsparse_status_success) return false;  // general, zero-based
  const double t0 = omp_get_wtime();
  aoclsparse_set_mm_hint(g_aocl, aoclsparse_operation_none, g_adescr, 100);
  s = aoclsparse_optimize(g_aocl);
  *preprocess_ms = (omp_get_wtime() - t0) * 1e3;
  (void)N;
  return s == aoclsparse_status_success;
#else
  (void)A; (void)N; (void)preprocess_ms;
  return false;
#endif
}

void aocl_release() {
#ifdef GESPMM_HAVE_AOCL
  if (g_aocl) aoclsparse_destroy(&g_aocl);
  g_aocl = nullptr;
  if (g_adescr) aoclsparse_destroy_mat_descr(g_adescr);
  g_adescr = nullptr;
#endif
}

}  // namespace cpu
}  // namespace gespmm
