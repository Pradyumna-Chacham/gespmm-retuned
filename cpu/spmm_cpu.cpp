// Label parsing, dispatch, and the MKL baseline for the CPU variants.
#include "spmm_cpu.hpp"

#include <cctype>
#include <cstdio>
#include <stdexcept>

#include <omp.h>

#ifdef GESPMM_HAVE_MKL
#include <mkl.h>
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
    case Algo::Mkl: return "mkl";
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
  if (s == "mkl" || s == "serial") {
    if (c.pf || pk_given) throw std::runtime_error("+pf / +pk are not allowed on " + s + ": " + in);
    c.algo = s == "mkl" ? Algo::Mkl : Algo::Serial;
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
#endif

void run_config(const CpuConfig& c, const Csr& A, const float* B, float* C, int N, double* busy) {
  if (c.algo == Algo::Mkl) {
#ifdef GESPMM_HAVE_MKL
    mkl_sparse_s_mm(SPARSE_OPERATION_NON_TRANSPOSE, 1.0f, g_mkl, g_descr, SPARSE_LAYOUT_ROW_MAJOR, B, N, N, 0.0f, C, N);
    return;
#else
    throw std::runtime_error("MKL not compiled in");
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
  const double t0 = omp_get_wtime();
  mkl_sparse_set_mm_hint(g_mkl, SPARSE_OPERATION_NON_TRANSPOSE, g_descr, SPARSE_LAYOUT_ROW_MAJOR, N, 100);
  s = mkl_sparse_optimize(g_mkl);
  *preprocess_ms = (omp_get_wtime() - t0) * 1e3;
  return s == SPARSE_STATUS_SUCCESS;
#else
  (void)A; (void)N; (void)preprocess_ms;
  return false;
#endif
}

void mkl_release() {
#ifdef GESPMM_HAVE_MKL
  if (g_mkl) mkl_sparse_destroy(g_mkl);
  g_mkl = nullptr;
#endif
}

}  // namespace cpu
}  // namespace gespmm
