// Write the three relabelings of a square matrix for the locality study (X14):
//   relabel in.csrbin OUT_DIR  ->  OUT_DIR/<name>@random.csrbin, @degree, @rcm
// and print the mean |i - j| (distance between a row and its columns) of each.
#include <cstdio>
#include <exception>
#include <string>

#include "csr.hpp"
#include "features.hpp"
#include "relabel.hpp"

int main(int argc, char** argv) {
  if (argc != 3) {
    std::fprintf(stderr, "usage: %s in.csrbin OUT_DIR\n", argv[0]);
    return 2;
  }
  try {
    using namespace gespmm;
    const Csr A = load_csrbin(argv[1]);
    const std::string name = matrix_name(argv[1]), dir = argv[2];
    std::printf("%s original mean_distance %.1f\n", name.c_str(), mean_distance(A));
    const std::pair<const char*, std::vector<int>> orders[] = {
        {"random", order_random(A.M)}, {"degree", order_degree(A)}, {"rcm", order_rcm(A)}};
    for (const auto& [tag, perm] : orders) {
      const Csr B = permute_symmetric(A, perm);
      check_csr(B);
      save_csrbin(B, dir + "/" + name + "@" + tag + ".csrbin");
      std::printf("%s@%s mean_distance %.1f\n", name.c_str(), tag, mean_distance(B));
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "relabel: %s\n", e.what());
    return 1;
  }
  return 0;
}
