// STREAM-style memory bandwidth + FMA peak for the CPU roofline (EPYC 9115 host of the GPU nodes).
//   gcc -O3 -march=znver4 -fopenmp tools/stream_bench.c -o build-arc/stream_bench
//   OMP_NUM_THREADS=16 ./build-arc/stream_bench [n_doubles_per_array] [trials]
// Kernels and byte counting follow McCalpin's STREAM (copy/scale 16 B per element, add/triad 24 B;
// write-allocate traffic is not counted). Arrays default to 2^27 doubles (1 GiB each, 3 GiB total),
// far above the 64 MB L3. First-touch initialisation is parallel with the same static schedule as the
// kernels, so pages land on the NUMA node of the thread that uses them. Best of `trials` (first dropped).
// Then an AVX-512 FMA throughput test (fp32 and fp64, 16 independent chains per thread) gives the
// compute ceiling. Output: one CSV line per kernel: threads,kernel,n,best_GBps,avg_GBps or GFLOPs.
#include <immintrin.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

static double best[4], avg[4];

static void stream(long n, int trials) {
  double *a = aligned_alloc(64, n * sizeof(double)), *b = aligned_alloc(64, n * sizeof(double)),
         *c = aligned_alloc(64, n * sizeof(double));
  if (!a || !b || !c) { fprintf(stderr, "alloc failed\n"); exit(1); }
#pragma omp parallel for schedule(static)
  for (long i = 0; i < n; i++) { a[i] = 1.0; b[i] = 2.0; c[i] = 0.0; }
  const double s = 3.0, bytes[4] = {16.0 * n, 16.0 * n, 24.0 * n, 24.0 * n};
  double tmin[4] = {1e30, 1e30, 1e30, 1e30}, tsum[4] = {0};
  for (int t = 0; t < trials; t++) {
    double t0 = omp_get_wtime();
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) c[i] = a[i];
    double t1 = omp_get_wtime();
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) b[i] = s * c[i];
    double t2 = omp_get_wtime();
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) c[i] = a[i] + b[i];
    double t3 = omp_get_wtime();
#pragma omp parallel for schedule(static)
    for (long i = 0; i < n; i++) a[i] = b[i] + s * c[i];
    double t4 = omp_get_wtime();
    double d[4] = {t1 - t0, t2 - t1, t3 - t2, t4 - t3};
    if (t == 0) continue;  // warm-up
    for (int k = 0; k < 4; k++) { if (d[k] < tmin[k]) tmin[k] = d[k]; tsum[k] += d[k]; }
  }
  // validate (same recurrence as STREAM's checkSTREAMresults)
  double ea = 1.0, eb = 2.0, ec = 0.0;
  for (int t = 0; t < trials; t++) { ec = ea; eb = s * ec; ec = ea + eb; ea = eb + s * ec; }
  double err = 0;
  for (long i = 0; i < n; i += 4099) err += __builtin_fabs(a[i] - ea) / ea + __builtin_fabs(b[i] - eb) / eb + __builtin_fabs(c[i] - ec) / ec;
  if (err > 1e-8) { fprintf(stderr, "STREAM validation FAILED (err %g)\n", err); exit(2); }
  for (int k = 0; k < 4; k++) { best[k] = bytes[k] / tmin[k] * 1e-9; avg[k] = bytes[k] / (tsum[k] / (trials - 1)) * 1e-9; }
  free(a); free(b); free(c);
}

#define CHAINS 16
static double fma_peak(int fp64, long iters) {
  double t0 = 0, t1 = 0, sink = 0;
#pragma omp parallel reduction(+ : sink)
  {
    float fx[16] __attribute__((aligned(64)));
    for (int i = 0; i < 16; i++) fx[i] = 1.0f + omp_get_thread_num() * 1e-7f + i * 1e-8f;
#pragma omp barrier
#pragma omp master
    t0 = omp_get_wtime();
    if (fp64) {
      __m512d acc[CHAINS], m = _mm512_set1_pd(0.999999), ad = _mm512_set1_pd(1e-9);
      for (int j = 0; j < CHAINS; j++) acc[j] = _mm512_set1_pd(fx[j % 16]);
      for (long it = 0; it < iters; it++)
        for (int j = 0; j < CHAINS; j++) acc[j] = _mm512_fmadd_pd(acc[j], m, ad);
      for (int j = 0; j < CHAINS; j++) sink += _mm512_reduce_add_pd(acc[j]);
    } else {
      __m512 acc[CHAINS], m = _mm512_set1_ps(0.99999f), ad = _mm512_set1_ps(1e-6f);
      for (int j = 0; j < CHAINS; j++) acc[j] = _mm512_set1_ps(fx[j % 16]);
      for (long it = 0; it < iters; it++)
        for (int j = 0; j < CHAINS; j++) acc[j] = _mm512_fmadd_ps(acc[j], m, ad);
      for (int j = 0; j < CHAINS; j++) sink += _mm512_reduce_add_ps(acc[j]);
    }
#pragma omp barrier
#pragma omp master
    t1 = omp_get_wtime();
  }
  if (sink == 12345.678) puts("");  // keep the result live
  double lanes = fp64 ? 8 : 16;
  return 2.0 * lanes * CHAINS * iters * omp_get_max_threads() / (t1 - t0) * 1e-9;
}

int main(int argc, char **argv) {
  long n = argc > 1 ? atol(argv[1]) : (1L << 27);
  int trials = argc > 2 ? atoi(argv[2]) : 20;
  int th = omp_get_max_threads();
  stream(n, trials);
  const char *nm[4] = {"copy", "scale", "add", "triad"};
  for (int k = 0; k < 4; k++) printf("%d,%s,%ld,%.2f,%.2f\n", th, nm[k], n, best[k], avg[k]);
  double g32 = 0, g64 = 0;
  for (int r = 0; r < 3; r++) {  // best of 3
    double x = fma_peak(0, 100000000L / 4); if (x > g32) g32 = x;
    double y = fma_peak(1, 100000000L / 4); if (y > g64) g64 = y;
  }
  printf("%d,fma_fp32,0,%.1f,%.1f\n%d,fma_fp64,0,%.1f,%.1f\n", th, g32, g32, th, g64, g64);
  return 0;
}
