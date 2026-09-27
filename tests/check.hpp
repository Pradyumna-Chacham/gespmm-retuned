// Minimal test helpers (no external test framework needed on ARC or in CI).
#pragma once
#include <cstdio>
#include <cstdlib>

inline int g_failures = 0;

#define CHECK(cond)                                                          \
  do {                                                                       \
    if (!(cond)) {                                                           \
      std::fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
      ++g_failures;                                                          \
    }                                                                        \
  } while (0)

#define CHECK_THROWS(stmt)                                                   \
  do {                                                                       \
    bool threw_ = false;                                                     \
    try { stmt; } catch (...) { threw_ = true; }                             \
    if (!threw_) {                                                           \
      std::fprintf(stderr, "%s:%d: expected exception: %s\n", __FILE__, __LINE__, #stmt); \
      ++g_failures;                                                          \
    }                                                                        \
  } while (0)

inline int test_exit() {
  if (g_failures) std::fprintf(stderr, "%d check(s) failed\n", g_failures);
  else std::printf("all checks passed\n");
  return g_failures ? 1 : 0;
}
