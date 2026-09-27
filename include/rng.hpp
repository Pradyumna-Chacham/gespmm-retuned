// Portable deterministic RNG shared by every tool and both tracks.
// std::uniform_real_distribution is not bit-identical across standard libraries,
// so values are derived from splitmix64 directly: same seed -> same bits on macOS and Linux.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace gespmm {

constexpr uint64_t kValueSeed = 42;    // sparse values of every matrix
constexpr uint64_t kDenseSeed = 1234;  // dense B
constexpr uint64_t kCheckSeed = 7;     // choice of rows to validate on big problems

struct SplitMix64 {
  uint64_t s;
  explicit SplitMix64(uint64_t seed) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  // Uniform in [-1, 1) with 24 random bits, exactly representable as float.
  float uniform_pm1() { return float(int64_t(next() >> 40)) * (1.0f / 8388608.0f) - 1.0f; }
  // Uniform integer in [0, n).
  uint64_t below(uint64_t n) { return next() % n; }
  // Uniform double in [0, 1) with 53 random bits.
  double uniform01() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
};

// Independent stream per (seed, index), e.g. one per matrix row, so parallel generation gives
// the same result for any thread count.
inline uint64_t mix_seed(uint64_t seed, uint64_t index) {
  SplitMix64 m(seed ^ (index * 0xD1B54A32D192ED03ull));
  return m.next();
}

// Dense row-major rows x N matrix, uniform in [-1, 1). Element (i, j) depends only on
// (seed, i*N + j) generation order, so every backend sees the same B.
inline std::vector<float> make_dense(size_t rows, size_t N, uint64_t seed = kDenseSeed) {
  std::vector<float> m(rows * N);
  SplitMix64 rng(seed);
  for (auto& x : m) x = rng.uniform_pm1();
  return m;
}

}  // namespace gespmm
