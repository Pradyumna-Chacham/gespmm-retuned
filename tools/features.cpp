// Print the features CSV (with header) for one or more .csrbin files.
//   features a.csrbin b.csrbin ... > datasets.csv
#include <cstdio>
#include <exception>

#include "csr.hpp"
#include "features.hpp"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s file.csrbin [...]\n", argv[0]);
    return 2;
  }
  std::printf("%s\n", gespmm::features_csv_header());
  int rc = 0;
  for (int a = 1; a < argc; ++a) {
    try {
      gespmm::Csr A = gespmm::load_csrbin(argv[a]);
      std::printf("%s\n", gespmm::features_csv_row(gespmm::matrix_name(argv[a]), gespmm::compute_features_full(A)).c_str());
    } catch (const std::exception& e) {
      std::fprintf(stderr, "features: %s\n", e.what());
      rc = 1;
    }
  }
  return rc;
}
