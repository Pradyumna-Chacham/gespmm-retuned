// Shared by bench_gpu and bench_cpu: result rows in the project CSV schema, timing statistics,
// run provenance.
//
// Schema v2 = v1's 31 columns (unchanged order) + 31 appended columns. Never reorder; the
// analysis scripts and both tracks depend on it. Fields that don't apply are left empty.
// status: ok | oom | unsupported | skipped_overflow | failed | wrong. Rows with correct != 1 are
// never plotted.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

#include "features.hpp"

#if __has_include("git_version.h")
#include "git_version.h"  // generated at build time by cmake/GitVersion.cmake
#endif
#ifndef GESPMM_GIT_COMMIT
#define GESPMM_GIT_COMMIT "unknown"
#endif

namespace gespmm {

inline const char* git_commit() { return GESPMM_GIT_COMMIT; }

inline const std::vector<std::string>& csv_columns() {
  static const std::vector<std::string> cols = {
      // ---- v1 (31)
      "ts", "host", "device", "backend", "kernel", "cf", "rpb", "vec", "ldg", "swizzle", "sched", "chunk", "nb",
      "threads", "simd", "matrix", "M", "K", "nnz", "mean_deg", "cov", "max_deg", "frac_lt32", "N", "time_ms_med",
      "time_ms_min", "gflops", "correct", "max_err", "preprocess_ms", "status",
      // ---- v2 (31)
      "run_id", "exp_id", "git_commit", "timing_mode", "trials", "iters", "time_ms_mean", "time_ms_std",
      "time_ms_max", "time_ms_cv", "t_first_ms", "grid_x", "grid_y", "block_x", "block_y", "regs_per_thread",
      "smem_static_b", "blocks_per_sm", "occ_theoretical", "waves", "sm_clock_mhz_avg", "mem_clock_mhz",
      "temp_c_max", "power_w_avg", "energy_mj_per_launch", "throttle_reasons", "gbps_ideal", "frac_peak_bw",
      "gflops_per_w", "variant", "imbalance",
      // ---- appended after v2 (SEL2 / D-189): per-trial SM clock (NVML, read after each warm trial), empty otherwise
      "sm_clock_mhz_min", "sm_clock_mhz_max", "trial_ms", "trial_mhz"};
  return cols;
}

inline std::string csv_header() {
  std::string h;
  for (const auto& c : csv_columns()) h += (h.empty() ? "" : ",") + c;
  return h;
}

constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

struct ResultRow {
  std::string backend, kernel, variant;
  int cf = -1, rpb = -1, vec = -1, ldg = -1, swizzle = -1;  // GPU knobs
  std::string sched;                                        // CPU knobs
  int chunk = -1, nb = -1, threads = -1, simd = -1;
  int N = 0;
  double time_ms_med = kNaN, time_ms_min = kNaN, gflops = kNaN;
  int correct = -1;  // 1 pass, 0 fail, -1 not run
  double max_err = kNaN, preprocess_ms = kNaN;
  std::string status = "ok";
  // v2
  std::string timing_mode;  // warm | cold | graph (GPU); wall (CPU)
  int trials = -1, iters = -1;
  double time_ms_mean = kNaN, time_ms_std = kNaN, time_ms_max = kNaN, time_ms_cv = kNaN, t_first_ms = kNaN;
  int grid_x = -1, grid_y = -1, block_x = -1, block_y = -1;
  int regs_per_thread = -1, smem_static_b = -1, blocks_per_sm = -1;
  double occ_theoretical = kNaN, waves = kNaN;
  double sm_clock_mhz_avg = kNaN, mem_clock_mhz = kNaN, temp_c_max = kNaN, power_w_avg = kNaN,
         energy_mj_per_launch = kNaN;
  long long throttle_reasons = -1;
  double gbps_ideal = kNaN, frac_peak_bw = kNaN, gflops_per_w = kNaN;
  double imbalance = kNaN;  // CPU: max/mean per-thread work time; GPU: from ncu (sm__cycles_active max/avg)
  // warm GPU rows only: SM clock after each trial (min / max over trials) and the per-trial values, joined with ';'
  double sm_clock_mhz_min = kNaN, sm_clock_mhz_max = kNaN;
  std::string trial_ms, trial_mhz;
};

inline std::string now_iso() {
  char buf[32];
  std::time_t t = std::time(nullptr);
  std::strftime(buf, sizeof buf, "%Y-%m-%dT%H:%M:%S", std::localtime(&t));
  return buf;
}

inline std::string hostname() {
  char buf[256] = {0};
  gethostname(buf, sizeof buf - 1);
  return buf;
}

// Run id: $GESPMM_RUN_ID if set (the orchestrator sets one per campaign), else time + host + pid.
inline std::string make_run_id() {
  if (const char* e = std::getenv("GESPMM_RUN_ID")) return e;
  char buf[96];
  std::time_t t = std::time(nullptr);
  std::strftime(buf, sizeof buf, "%Y%m%d-%H%M%S", std::localtime(&t));
  return std::string(buf) + "-" + hostname() + "-" + std::to_string(getpid());
}

inline double gflops(int64_t nnz, int N, double ms) { return 2.0 * double(nnz) * N / (ms * 1e6); }

// Minimum bytes an SpMM must move: A (colind + val + rowptr), B read once, C written once.
inline double ideal_bytes(const Features& f, int N) {
  return double(f.nnz) * 8.0 + (double(f.M) + 1) * 4.0 + double(f.K) * N * 4.0 + double(f.M) * N * 4.0;
}

struct Stats {
  double median = kNaN, min = kNaN, mean = kNaN, std = kNaN, max = kNaN, cv = kNaN;
};

inline Stats stats_of(std::vector<double> v) {
  Stats s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  s.median = n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  s.min = v.front();
  s.max = v.back();
  double sum = 0;
  for (double x : v) sum += x;
  s.mean = sum / double(n);
  double ss = 0;
  for (double x : v) ss += (x - s.mean) * (x - s.mean);
  s.std = n > 1 ? std::sqrt(ss / double(n - 1)) : 0.0;
  s.cv = s.mean > 0 ? s.std / s.mean : kNaN;
  return s;
}

inline void apply_stats(ResultRow& r, const Stats& s) {
  r.time_ms_med = s.median;
  r.time_ms_min = s.min;
  r.time_ms_mean = s.mean;
  r.time_ms_std = s.std;
  r.time_ms_max = s.max;
  r.time_ms_cv = s.cv;
}

// Truncates (or appends to) the output; the header is written only when the file is empty.
class CsvWriter {
 public:
  CsvWriter(const std::string& path, std::string device, std::string matrix, Features f, std::string run_id,
            std::string exp_id, bool truncate)
      : device_(csv_safe(std::move(device))), matrix_(std::move(matrix)), f_(f), host_(hostname()),
        run_id_(std::move(run_id)), exp_id_(std::move(exp_id)) {
    fp_ = std::fopen(path.c_str(), truncate ? "w" : "a");
    if (!fp_) throw std::runtime_error("cannot open " + path);
    std::fseek(fp_, 0, SEEK_END);
    if (std::ftell(fp_) == 0) std::fprintf(fp_, "%s\n", csv_header().c_str());
  }
  ~CsvWriter() {
    if (fp_) std::fclose(fp_);
  }
  CsvWriter(const CsvWriter&) = delete;
  CsvWriter& operator=(const CsvWriter&) = delete;

  void write(const ResultRow& r) {
    const std::vector<std::string> cells = {
        now_iso(), host_, device_, r.backend, r.kernel, i(r.cf), i(r.rpb), i(r.vec), i(r.ldg), i(r.swizzle),
        r.sched, i(r.chunk), i(r.nb), i(r.threads), i(r.simd), matrix_, std::to_string(f_.M), std::to_string(f_.K),
        std::to_string(f_.nnz), d(f_.mean_deg), d(f_.cov), std::to_string(f_.max_deg), d(f_.frac_lt32),
        std::to_string(r.N), d(r.time_ms_med), d(r.time_ms_min), d(r.gflops), i(r.correct), d(r.max_err),
        d(r.preprocess_ms), r.status,
        run_id_, exp_id_, git_commit(), r.timing_mode, i(r.trials), i(r.iters), d(r.time_ms_mean), d(r.time_ms_std),
        d(r.time_ms_max), d(r.time_ms_cv), d(r.t_first_ms), i(r.grid_x), i(r.grid_y), i(r.block_x), i(r.block_y),
        i(r.regs_per_thread), i(r.smem_static_b), i(r.blocks_per_sm), d(r.occ_theoretical), d(r.waves),
        d(r.sm_clock_mhz_avg), d(r.mem_clock_mhz), d(r.temp_c_max), d(r.power_w_avg), d(r.energy_mj_per_launch),
        r.throttle_reasons < 0 ? "" : std::to_string(r.throttle_reasons), d(r.gbps_ideal), d(r.frac_peak_bw),
        d(r.gflops_per_w), r.variant, d(r.imbalance), d(r.sm_clock_mhz_min), d(r.sm_clock_mhz_max), r.trial_ms,
        r.trial_mhz};
    std::string line;
    for (size_t k = 0; k < cells.size(); ++k) line += (k ? "," : "") + cells[k];
    std::fprintf(fp_, "%s\n", line.c_str());
    std::fflush(fp_);  // a crashed job keeps every row written so far
    ++rows_;
  }
  int rows() const { return rows_; }

 private:
  static std::string i(long long v) { return v < 0 ? "" : std::to_string(v); }
  static std::string d(double v) {
    if (std::isnan(v)) return "";
    char b[32];
    std::snprintf(b, sizeof b, "%.6g", v);
    return b;
  }
  static std::string csv_safe(std::string s) {
    for (auto& ch : s)
      if (ch == ',') ch = ' ';
    return s;
  }
  std::string device_, matrix_;
  Features f_;
  std::string host_, run_id_, exp_id_;
  FILE* fp_ = nullptr;
  int rows_ = 0;
};

// Resume support: <out>.done marks a finished task; re-submitted tasks skip it.
inline std::string done_path(const std::string& out) { return out + ".done"; }
inline bool is_done(const std::string& out) { return access(done_path(out).c_str(), F_OK) == 0; }
inline void mark_done(const std::string& out, int rows, int wrong) {
  FILE* f = std::fopen(done_path(out).c_str(), "w");
  if (!f) return;
  std::fprintf(f, "%s rows=%d wrong=%d commit=%s\n", now_iso().c_str(), rows, wrong, git_commit());
  std::fclose(f);
}

}  // namespace gespmm
