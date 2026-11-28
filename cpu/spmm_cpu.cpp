// Label parsing, dispatch, and the MKL baseline for the CPU variants.
#include "spmm_cpu.hpp"

#include <algorithm>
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
  if (pf > 0) s += "+pf" + std::to_string(pf) + (pf_t != 2 ? "t" + std::to_string(pf_t) : "");
  if (algo == Algo::OmpRows || algo == Algo::Merge) {
    if (pk == 0) s += "+pk0";
    else if (pk != 4) s += "+pk" + std::to_string(pk);
    if (nt == 1) s += "+nt";
    else if (nt == 2) { if (nt_mib != 32) s += "+ntauto" + std::to_string(nt_mib); }  // +ntauto is the default (D-206)
    else if (!(kp > 0 || kp_auto)) s += "+nt0";  // +kp implies no NT stores, so it doesn't need +nt0
    if (kp > 0) s += "+kp" + std::to_string(kp);
    else if (kp_auto) s += "+kpauto" + (kp_l3_mib != 32 ? std::to_string(kp_l3_mib) : std::string());
    if (bf16) s += "+bf16";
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
  // Split "head+tok+tok...": the head names the algorithm, the tokens are its suffixes.
  const size_t plus = s.find('+');
  std::vector<std::string> toks;
  for (size_t p = plus; p != std::string::npos && p < s.size();) {
    const size_t q = s.find('+', p + 1);
    toks.push_back(s.substr(p + 1, q == std::string::npos ? std::string::npos : q - p - 1));
    p = q;
  }
  s = s.substr(0, plus);
  bool pk_given = false;
  if (s == "mkl") {
    c.algo = Algo::Mkl;
    c.pk = 0;
    c.nt = 0;
    bool col = false, mem = false, ord = false, hint = false;
    for (const std::string& t : toks) {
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
  // Non-mkl suffixes: pf<D>[t0|t1|t2], pk<R>, nt, ntauto[<MiB>], kp<P>, kpauto[<MiB>], bf16; each at most once.
  auto digits = [&](const std::string& t, size_t from, long long& v) {  // t[from..] all digits, at least one
    if (from >= t.size() || t.size() - from > 9 || t.find_first_not_of("0123456789", from) != std::string::npos) return false;
    v = std::stoll(t.substr(from));
    return true;
  };
  bool pf_g = false, nt_g = false, kp_g = false, bf_g = false;
  auto once = [&](bool& seen, const std::string& t) {
    if (seen) throw std::runtime_error("repeated suffix '" + t + "': " + in);
    seen = true;
  };
  for (const std::string& t : toks) {
    long long v = 0;
    if (t.rfind("pf", 0) == 0) {
      once(pf_g, t);
      size_t e = 2;
      while (e < t.size() && std::isdigit(static_cast<unsigned char>(t[e]))) ++e;
      if (e == 2) throw std::runtime_error("+pf needs a number: " + in);
      if (e < t.size()) {
        if (t.size() != e + 2 || t[e] != 't' || t[e + 1] < '0' || t[e + 1] > '2')
          throw std::runtime_error("bad prefetch target (t0, t1 or t2) in '" + in + "'");
        c.pf_t = t[e + 1] - '0';
      }
      if (!digits(t.substr(0, e), 2, v) || v <= 0) throw std::runtime_error("prefetch distance must be positive: " + in);
      c.pf = int(v);
    } else if (t.rfind("pk", 0) == 0) {
      once(pk_given, t);
      if (!digits(t, 2, v)) throw std::runtime_error("+pk needs a number: " + in);
      c.pk = int(v);
      if (c.pk != 0 && c.pk != 1 && c.pk != 2 && c.pk != 4) throw std::runtime_error("+pk must be 0, 1, 2 or 4: " + in);
    } else if (t == "nt0") {
      once(nt_g, t);
      c.nt = 0;
    } else if (t == "nt") {
      once(nt_g, t);
      c.nt = 1;
    } else if (t.rfind("ntauto", 0) == 0) {
      once(nt_g, t);
      c.nt = 2;
      if (t.size() > 6 && !digits(t, 6, v)) throw std::runtime_error("bad +ntauto threshold (MiB): " + in);
      if (t.size() > 6) c.nt_mib = int(v);
    } else if (t.rfind("kpauto", 0) == 0) {
      once(kp_g, t);
      c.kp_auto = true;
      if (t.size() > 6 && (!digits(t, 6, v) || v <= 0)) throw std::runtime_error("bad +kpauto L3 size (MiB): " + in);
      if (t.size() > 6) c.kp_l3_mib = int(v);
    } else if (t.rfind("kp", 0) == 0) {
      once(kp_g, t);
      if (!digits(t, 2, v) || v <= 0) throw std::runtime_error("+kp needs a positive panel width: " + in);
      c.kp = int(v);
    } else if (t == "bf16") {
      once(bf_g, t);
      c.bf16 = true;
    } else {
      throw std::runtime_error("bad suffix '" + t + "' in '" + in + "'");
    }
  }
  const bool opt = (nt_g && c.nt) || c.kp || c.kp_auto || c.bf16;  // the default +ntauto is not an explicit option
  if (c.kp || c.kp_auto) {
    if (nt_g && c.nt) throw std::runtime_error("+nt / +ntauto cannot combine with +kp / +kpauto: " + in);
    c.nt = 0;  // panels accumulate into C, so the default +ntauto is off under +kp
  }
  if (s == "aocl") {
    if (!toks.empty()) throw std::runtime_error("suffixes are not allowed on aocl: " + in);
    c.algo = Algo::Aocl;
    c.pk = 0;
    c.nt = 0;
    return c;
  }
  if (s == "serial") {
    if (!toks.empty()) throw std::runtime_error("suffixes are not allowed on serial: " + in);
    c.algo = Algo::Serial;
    c.pk = 0;
    c.nt = 0;
    return c;
  }
  if (s == "merge" || s.rfind("merge:", 0) == 0) {
    if (c.kp || c.kp_auto) throw std::runtime_error("+kp / +kpauto only on omp:*: " + in);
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
    if (opt) throw std::runtime_error("+nt / +kp / +bf16 are not allowed on blk: " + in);
    c.pk = 0;
    c.nt = 0;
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

// O4 / O6 state, built by opt_prepare.
static std::vector<Csr> g_panels;      // column panels of A (original column indices); empty = one panel (base path)
static std::vector<uint16_t> g_Bbf;    // +bf16: B as bf16
static std::string g_opt_key;          // identifies the (config, A, N) the state was built for

static std::string opt_key(const CpuConfig& c, const Csr& A, int N) {
  return c.label() + "|" + std::to_string(N) + "|" + std::to_string(A.M) + "|" + std::to_string(A.K) + "|" + std::to_string(A.nnz) +
         "|" + std::to_string(reinterpret_cast<uintptr_t>(A.rowptr.data()));
}

// One multiply of the k-th matrix `A` (the whole matrix or one panel) with the flavour of c.simd.
static void run_flavour(const CpuConfig& c, const Csr& A, const float* B, const uint16_t* Bh, float* C, int N, double* busy,
                        const Tune& tn) {
#define GESPMM_DISPATCH(NS)                                                                                  \
  switch (c.algo) {                                                                                          \
    case Algo::Serial: NS::serial(A, B, C, N, tn); return;                                                   \
    case Algo::OmpRows: if (Bh) NS::omp_rows(A, Bh, C, N, busy, tn); else NS::omp_rows(A, B, C, N, busy, tn); return; \
    case Algo::Blocked: NS::blocked(A, B, C, N, c.nb, busy, tn); return;                                     \
    case Algo::Merge: if (Bh) NS::omp_merge(A, Bh, C, N, busy, c.k, tn); else NS::omp_merge(A, B, C, N, busy, c.k, tn); return; \
    default: return;                                                                                         \
  }
  if (c.simd == 512) GESPMM_DISPATCH(avx512)
  if (c.simd == 256) GESPMM_DISPATCH(avx2)
  GESPMM_DISPATCH(scalar)
#undef GESPMM_DISPATCH
}

int kp_panel_cols(const CpuConfig& c, int N) {
  if (c.kp > 0) return c.kp;
  if (!c.kp_auto) return 0;
  const double half_l3 = 0.5 * double(c.kp_l3_mib) * 1048576.0;
  return std::max(1, int(std::min(half_l3 / (4.0 * std::max(N, 1)), 2e9)));
}

size_t opt_panel_count() { return g_panels.size(); }

void opt_release() {
  std::vector<Csr>().swap(g_panels);
  std::vector<uint16_t>().swap(g_Bbf);
  g_opt_key.clear();
}

bool opt_prepare(const Csr& A, const float* B, int N, const CpuConfig& c, double* preprocess_ms) {
  opt_release();
  *preprocess_ms = 0;
  if (!c.kp && !c.kp_auto && !c.bf16) return true;
  const double t0 = omp_get_wtime();
  if (c.bf16) {
    const size_t n = size_t(A.K) * size_t(N);
    g_Bbf.resize(n);
#pragma omp parallel for schedule(static)
    for (long long i = 0; i < (long long)n; ++i) g_Bbf[size_t(i)] = f32_to_bf16(B[size_t(i)]);
  }
  const int P = kp_panel_cols(c, N);
  if (P > 0 && P < A.K) {
    const size_t np = (size_t(A.K) + size_t(P) - 1) / size_t(P);
    if (np * (size_t(A.M) + 1) > (size_t(1) << 29)) {  // > 2 GiB of panel row pointers
      opt_release();
      return false;
    }
    g_panels.resize(np);
    for (Csr& q : g_panels) {
      q.M = A.M;
      q.K = A.K;
      q.rowptr.assign(size_t(A.M) + 1, 0);
    }
    // Count nonzeros per (panel, row). Rows are independent, so the loops over rows run in parallel.
#pragma omp parallel for schedule(static)
    for (int i = 0; i < A.M; ++i)
      for (int p = A.rowptr[i]; p < A.rowptr[i + 1]; ++p) ++g_panels[size_t(A.colind[p] / P)].rowptr[size_t(i) + 1];
#pragma omp parallel for schedule(static)
    for (long long q = 0; q < (long long)np; ++q) {
      Csr& pn = g_panels[size_t(q)];
      for (int i = 0; i < A.M; ++i) pn.rowptr[size_t(i) + 1] += pn.rowptr[size_t(i)];
      pn.nnz = pn.rowptr[size_t(A.M)];
      pn.colind.resize(size_t(pn.nnz));
      pn.val.resize(size_t(pn.nnz));
    }
    // Fill in place: rowptr[i] is advanced as row i's entries land (original in-row order kept), which leaves it at the end
    // of row i = the start of row i + 1; shifting back restores the row pointers.
#pragma omp parallel for schedule(static)
    for (int i = 0; i < A.M; ++i)
      for (int p = A.rowptr[i]; p < A.rowptr[i + 1]; ++p) {
        Csr& pn = g_panels[size_t(A.colind[p] / P)];
        const int d = pn.rowptr[size_t(i)]++;
        pn.colind[size_t(d)] = A.colind[p];
        pn.val[size_t(d)] = A.val[p];
      }
#pragma omp parallel for schedule(static)
    for (long long q = 0; q < (long long)np; ++q) {
      auto& rp = g_panels[size_t(q)].rowptr;
      for (int i = A.M; i > 0; --i) rp[size_t(i)] = rp[size_t(i) - 1];
      rp[0] = 0;
    }
  }
  g_opt_key = opt_key(c, A, N);
  *preprocess_ms = (omp_get_wtime() - t0) * 1e3;
  return true;
}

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
  Tune tn;
  tn.pf = c.pf;
  tn.pf_t = c.pf_t;
  tn.pk = c.pk;
  tn.nt = c.nt == 1 || (c.nt == 2 && double(A.M) * N * 4.0 > double(c.nt_mib) * 1048576.0);  // +ntauto: size gate
  const bool panelled = c.kp > 0 || c.kp_auto;
  if ((panelled || c.bf16) && g_opt_key != opt_key(c, A, N))
    throw std::runtime_error("opt_prepare was not called for " + c.label() + " at this (A, N)");
  const uint16_t* Bh = c.bf16 ? g_Bbf.data() : nullptr;
  if (!panelled || g_panels.empty()) {  // base path (also: one panel = the whole matrix)
    run_flavour(c, A, B, Bh, C, N, busy, tn);
    return;
  }
  // O4: all rows over panel 0 (writes C), then panel 1 (adds into C), ...; each panel is its own parallel region.
  static std::vector<double> bp;
  const size_t nbusy = size_t(omp_get_max_threads());
  if (bp.size() < nbusy) bp.resize(nbusy);
  for (size_t t = 0; t < nbusy; ++t) busy[t] = 0.0;
  for (size_t p = 0; p < g_panels.size(); ++p) {
    tn.accum = p > 0;
    tn.nt = false;
    run_flavour(c, g_panels[p], B, Bh, C, N, bp.data(), tn);
    for (size_t t = 0; t < nbusy; ++t) busy[t] += bp[t];
  }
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
