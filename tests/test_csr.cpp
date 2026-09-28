// .csrbin round trip, Matrix Market parsing, COO->CSR, features.
#include <cmath>
#include <cstdio>
#include <string>

#include "check.hpp"
#include "csr.hpp"
#include "features.hpp"

using namespace gespmm;

static std::string tmp_path(const char* name) {
  const char* d = std::getenv("TMPDIR");
  return std::string(d ? d : "/tmp") + "/gespmm_test_" + name;
}

static std::string write_file(const char* name, const char* text) {
  std::string p = tmp_path(name);
  FILE* f = std::fopen(p.c_str(), "w");
  std::fputs(text, f);
  std::fclose(f);
  return p;
}

static void test_mtx_general_with_duplicates_and_empty_rows() {
  // 4x5, row 2 empty, (0,3) given twice -> summed, entries out of order within a row.
  auto p = write_file("general.mtx",
                      "%%MatrixMarket matrix coordinate real general\n"
                      "% a comment\n"
                      "4 5 6\n"
                      "1 4 1.5\n"
                      "1 2 2.0\n"
                      "2 5 -1.0\n"
                      "1 4 0.5\n"
                      "4 1 3.0\n"
                      "4 5 4.0\n");
  Csr A = coo_to_csr(read_mtx(p));
  check_csr(A);
  CHECK(A.M == 4 && A.K == 5 && A.nnz == 5);
  CHECK(A.rowptr[0] == 0 && A.rowptr[1] == 2 && A.rowptr[2] == 3 && A.rowptr[3] == 3 && A.rowptr[4] == 5);
  CHECK(A.colind[0] == 1 && A.colind[1] == 3);
  CHECK(A.val[0] == 2.0f && A.val[1] == 2.0f);  // 1.5 + 0.5 merged
  CHECK(A.colind[2] == 4 && A.val[2] == -1.0f);
  CHECK(A.colind[3] == 0 && A.colind[4] == 4);
}

static void test_mtx_symmetric_pattern() {
  // Lower triangle of a 3x3 symmetric pattern with a diagonal entry.
  auto p = write_file("sym.mtx",
                      "%%MatrixMarket matrix coordinate pattern symmetric\n"
                      "3 3 3\n"
                      "2 1\n"
                      "3 1\n"
                      "2 2\n");
  Coo c = read_mtx(p);
  CHECK(c.val.empty());
  Csr A = coo_to_csr(c);
  check_csr(A);
  CHECK(A.nnz == 5);  // (1,0),(0,1),(2,0),(0,2),(1,1)
  CHECK(A.row_len(0) == 2 && A.row_len(1) == 2 && A.row_len(2) == 1);
  CHECK(A.colind[A.rowptr[1]] == 0 && A.colind[A.rowptr[1] + 1] == 1);
}

static void test_mtx_skew_and_errors() {
  auto p = write_file("skew.mtx",
                      "%%MatrixMarket matrix coordinate real skew-symmetric\n"
                      "2 2 1\n"
                      "2 1 3.0\n");
  Csr A = coo_to_csr(read_mtx(p));
  CHECK(A.nnz == 2 && A.val[0] == -3.0f && A.val[1] == 3.0f);  // (0,1)=-3, (1,0)=3

  CHECK_THROWS(read_mtx(write_file("cplx.mtx", "%%MatrixMarket matrix coordinate complex general\n1 1 1\n1 1 1 0\n")));
  CHECK_THROWS(read_mtx(write_file("oob.mtx", "%%MatrixMarket matrix coordinate real general\n2 2 1\n3 1 1\n")));
  CHECK_THROWS(read_mtx(write_file("short.mtx", "%%MatrixMarket matrix coordinate real general\n2 2 2\n1 1 1\n")));
  CHECK_THROWS(read_mtx(write_file("dense.mtx", "%%MatrixMarket matrix array real general\n1 1\n1\n")));
}

static void test_csrbin_roundtrip_and_corruption() {
  auto p = write_file("rt.mtx",
                      "%%MatrixMarket matrix coordinate pattern general\n"
                      "3 4 4\n1 1\n1 4\n3 2\n3 3\n");
  Csr A = coo_to_csr(read_mtx(p));
  assign_random_values(A);
  std::string bin = tmp_path("rt.csrbin");
  save_csrbin(A, bin);
  Csr B = load_csrbin(bin);
  CHECK(B.M == A.M && B.K == A.K && B.nnz == A.nnz);
  CHECK(B.rowptr == A.rowptr && B.colind == A.colind && B.val == A.val);
  for (float v : B.val) CHECK(v >= -1.0f && v < 1.0f);

  // Deterministic values: same seed -> same bits.
  Csr C = A;
  assign_random_values(C);
  CHECK(C.val == A.val);

  // Truncated file must be rejected.
  FILE* f = std::fopen(bin.c_str(), "r+b");
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fclose(f);
  std::string trunc = tmp_path("trunc.csrbin");
  {
    FILE* in = std::fopen(bin.c_str(), "rb");
    FILE* out = std::fopen(trunc.c_str(), "wb");
    std::vector<char> buf(size_t(sz - 4));
    std::fread(buf.data(), 1, buf.size(), in);
    std::fwrite(buf.data(), 1, buf.size(), out);
    std::fclose(in);
    std::fclose(out);
  }
  CHECK_THROWS(load_csrbin(trunc));

  // Broken invariant (unsorted columns) must be rejected by check_csr.
  Csr D = A;
  std::swap(D.colind[0], D.colind[1]);
  CHECK_THROWS(check_csr(D));
}

static void test_features() {
  // Row lengths 0, 2, 4, 2 -> mean 2, pop std sqrt(2), cov sqrt(2)/2.
  Csr A;
  A.M = 4;
  A.K = 8;
  A.rowptr = {0, 0, 2, 6, 8};
  A.nnz = 8;
  A.colind = {0, 1, 0, 1, 2, 3, 4, 5};
  A.val.assign(8, 1.0f);
  Features f = compute_features(A);
  CHECK(f.mean_deg == 2.0);
  CHECK(std::fabs(f.cov - std::sqrt(2.0) / 2) < 1e-12);
  CHECK(f.max_deg == 4);
  CHECK(f.frac_lt32 == 1.0);
  CHECK(f.empty_frac == 0.25);
  CHECK(matrix_name("/a/b/web-Google.csrbin") == "web-Google");
  CHECK(features_csv_row("x", f).rfind("x,4,8,8,2,", 0) == 0);

  // v2, hand-computed. Sorted lengths [0,2,2,4]; tiles 0+1+1+1; columns 0,1 | 0,1,2,3 | 4,5 in one
  // 32-row window, so the second row's 0 and 1 are reuses.
  Features g = compute_features_full(A);
  CHECK(g.min_deg == 0 && g.p50_deg == 2 && g.p90_deg == 4 && g.p99_deg == 4);
  CHECK(std::fabs(g.gini - 0.375) < 1e-12);
  CHECK(g.frac_lt8 == 1.0);
  CHECK(g.tiles == 3 && std::fabs(g.tile_fill - 8.0 / 96.0) < 1e-12);
  CHECK(std::fabs(g.col_cov - std::sqrt(0.5)) < 1e-12);  // column degrees 2,2,1,1,1,1,0,0
  CHECK(std::fabs(g.reuse32 - 0.25) < 1e-12);
  CHECK(std::fabs(g.band - 8.0 / 8.0 / 8.0) < 1e-12);    // sum |i-j| = 8 over 8 nonzeros, K = 8
}

int main() {
  test_mtx_general_with_duplicates_and_empty_rows();
  test_mtx_symmetric_pattern();
  test_mtx_skew_and_errors();
  test_csrbin_roundtrip_and_corruption();
  test_features();
  return test_exit();
}
