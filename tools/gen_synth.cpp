// Generate one synthetic matrix as .csrbin and print its features row.
//   gen_synth --rows M [--cols K] --deg d --dist {regular,er,lognormal,rmat} [--cov c] [--seed s] --out f.csrbin
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>

#include "csr.hpp"
#include "features.hpp"
#include "generator.hpp"

int main(int argc, char** argv) {
  gespmm::GenParams p;
  std::string out;
  bool cols_given = false;
  try {
    for (int a = 1; a < argc; ++a) {
      auto val = [&]() -> const char* {
        if (a + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[a]);
        return argv[++a];
      };
      if (!std::strcmp(argv[a], "--rows")) p.M = std::atoi(val());
      else if (!std::strcmp(argv[a], "--cols")) { p.K = std::atoi(val()); cols_given = true; }
      else if (!std::strcmp(argv[a], "--deg")) p.deg = std::atof(val());
      else if (!std::strcmp(argv[a], "--dist")) p.dist = gespmm::parse_dist(val());
      else if (!std::strcmp(argv[a], "--cov")) p.cov = std::atof(val());
      else if (!std::strcmp(argv[a], "--seed")) p.seed = std::strtoull(val(), nullptr, 10);
      else if (!std::strcmp(argv[a], "--out")) out = val();
      else throw std::runtime_error(std::string("unknown option ") + argv[a]);
    }
    if (out.empty()) throw std::runtime_error("--out is required");
    if (!cols_given) p.K = p.M;
    gespmm::Csr A = gespmm::generate(p);
    gespmm::check_csr(A);
    gespmm::save_csrbin(A, out);
    std::printf("%s\n", gespmm::features_csv_row(gespmm::matrix_name(out), gespmm::compute_features_full(A)).c_str());
  } catch (const std::exception& e) {
    std::fprintf(stderr, "gen_synth: %s\n"
                 "usage: gen_synth --rows M [--cols K] --deg d --dist {regular,er,lognormal,rmat} "
                 "[--cov c] [--seed s] --out f.csrbin\n", e.what());
    return 1;
  }
  return 0;
}
