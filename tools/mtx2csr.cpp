// Matrix Market -> .csrbin.
//   mtx2csr in.mtx out.csrbin [--keep-values] [--seed S]
// By default every value is replaced by uniform [-1, 1) (seed 42), as for all our matrices:
// SNAP files are pattern-only or carry weights/timestamps that are meaningless for SpMM.
// Prints one features CSV row (no header) on success.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>

#include "csr.hpp"
#include "features.hpp"

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s in.mtx out.csrbin [--keep-values] [--seed S]\n", argv[0]);
    return 2;
  }
  bool keep = false;
  uint64_t seed = gespmm::kValueSeed;
  for (int a = 3; a < argc; ++a) {
    if (!std::strcmp(argv[a], "--keep-values")) keep = true;
    else if (!std::strcmp(argv[a], "--seed") && a + 1 < argc) seed = std::strtoull(argv[++a], nullptr, 10);
    else { std::fprintf(stderr, "unknown option %s\n", argv[a]); return 2; }
  }
  try {
    gespmm::Coo coo = gespmm::read_mtx(argv[1]);
    bool pattern = coo.val.empty();
    gespmm::Csr A = gespmm::coo_to_csr(coo);
    coo = {};  // free before writing
    if (!keep || pattern) gespmm::assign_random_values(A, seed);
    gespmm::check_csr(A);
    gespmm::save_csrbin(A, argv[2]);
    std::printf("%s\n", gespmm::features_csv_row(gespmm::matrix_name(argv[2]), gespmm::compute_features_full(A)).c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mtx2csr: %s\n", e.what());
    return 1;
  }
  return 0;
}
