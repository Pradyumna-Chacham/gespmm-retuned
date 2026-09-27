// Placeholder test so ctest/CI has something real to run until the E2 tests land.
// Checks that OpenMP is wired up and a row-parallel loop gives the serial answer.
#include <cstdio>
#include <vector>
#include <omp.h>

int main() {
  const int n = 1 << 16;
  std::vector<double> v(n);
  for (int i = 0; i < n; ++i) v[i] = 0.5 * i;
  double serial = 0.0;
  for (int i = 0; i < n; ++i) serial += v[i];
  double par = 0.0;
#pragma omp parallel for reduction(+ : par)
  for (int i = 0; i < n; ++i) par += v[i];
  std::printf("threads=%d serial=%.1f parallel=%.1f\n", omp_get_max_threads(), serial, par);
  return serial == par ? 0 : 1;
}
