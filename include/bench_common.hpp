// Shared by bench_gpu and bench_cpu: result rows in the project CSV schema, timing statistics.
//
// Schema (never reorder; analysis scripts and both tracks depend on it):
//   ts,host,device,backend,kernel,cf,rpb,vec,ldg,swizzle,sched,chunk,nb,threads,simd,
//   matrix,M,K,nnz,mean_deg,cov,max_deg,frac_lt32,N,time_ms_med,time_ms_min,gflops,
//   correct,max_err,preprocess_ms,status
// Fields that don't apply to a backend are left empty. status: ok | oom | unsupported |
// skipped_overflow | failed. Rows with correct != 1 must never be plotted.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <ctime>
#include <string>
#include <vector>
#include <unistd.h>

#include "features.hpp"

namespace gespmm {

struct ResultRow {
  std::string backend, kernel;
  int cf = -1, rpb = -1, vec = -1, ldg = -1, swizzle = -1;  // GPU knobs
  std::string sched;                                        // CPU knobs
  int chunk = -1, nb = -1, threads = -1, simd = -1;
  int N = 0;
  double time_ms_med = NAN, time_ms_min = NAN, gflops = NAN;
  int correct = -1;  // 1 pass, 0 fail, -1 not run
  double max_err = NAN, preprocess_ms = NAN;
  std::string status = "ok";
};

inline const char* csv_header() {
  return "ts,host,device,backend,kernel,cf,rpb,vec,ldg,swizzle,sched,chunk,nb,threads,simd,"
         "matrix,M,K,nnz,mean_deg,cov,max_deg,frac_lt32,N,time_ms_med,time_ms_min,gflops,"
         "correct,max_err,preprocess_ms,status";
}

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

inline double gflops(int64_t nnz, int N, double ms) { return 2.0 * double(nnz) * N / (ms * 1e6); }

struct Stats {
  double median = NAN, min = NAN;
};

inline Stats stats_of(std::vector<double> v) {
  Stats s;
  if (v.empty()) return s;
  std::sort(v.begin(), v.end());
  size_t n = v.size();
  s.median = n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
  s.min = v.front();
  return s;
}

// Appends rows; writes the header only when the file is new or empty.
class CsvWriter {
 public:
  CsvWriter(const std::string& path, std::string device, std::string matrix, Features f)
      : device_(std::move(device)), matrix_(std::move(matrix)), f_(f), host_(hostname()) {
    f_ptr_ = std::fopen(path.c_str(), "a");
    if (!f_ptr_) throw std::runtime_error("cannot open " + path);
    std::fseek(f_ptr_, 0, SEEK_END);
    if (std::ftell(f_ptr_) == 0) std::fprintf(f_ptr_, "%s\n", csv_header());
  }
  ~CsvWriter() {
    if (f_ptr_) std::fclose(f_ptr_);
  }
  CsvWriter(const CsvWriter&) = delete;
  CsvWriter& operator=(const CsvWriter&) = delete;

  void write(const ResultRow& r) {
    std::fprintf(f_ptr_, "%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%d,%d,%lld,%.6g,%.6g,%d,%.6g,%d,%s,%s,%s,%s,%s,%s,%s\n",
                 now_iso().c_str(), host_.c_str(), csv_safe(device_).c_str(), r.backend.c_str(), r.kernel.c_str(),
                 i(r.cf).c_str(), i(r.rpb).c_str(), i(r.vec).c_str(), i(r.ldg).c_str(), i(r.swizzle).c_str(),
                 r.sched.c_str(), i(r.chunk).c_str(), i(r.nb).c_str(), i(r.threads).c_str(), i(r.simd).c_str(),
                 matrix_.c_str(), f_.M, f_.K, (long long)f_.nnz, f_.mean_deg, f_.cov, f_.max_deg, f_.frac_lt32, r.N,
                 d(r.time_ms_med).c_str(), d(r.time_ms_min).c_str(), d(r.gflops).c_str(), i(r.correct).c_str(),
                 d(r.max_err).c_str(), d(r.preprocess_ms).c_str(), r.status.c_str());
    std::fflush(f_ptr_);  // a crashed job keeps every row written so far
  }

 private:
  static std::string i(int v) { return v < 0 ? "" : std::to_string(v); }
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
  std::string host_;
  FILE* f_ptr_ = nullptr;
};

}  // namespace gespmm
