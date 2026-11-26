// NVML telemetry around timed trials (Must item I-2): SM/memory clock, temperature, power,
// energy and clock-event (throttle) reasons. Consumer GPUs boost between ~180 and ~3090 MHz and
// clocks can't be locked without root, so every timing row records what the GPU was doing.
// If NVML is unavailable every field stays NaN / -1 and the benchmark carries on.
#pragma once
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <thread>
#include <vector>

#include <cuda_runtime.h>
#include <nvml.h>

namespace gespmm {

struct TelemetryResult {
  double sm_clock_mhz_avg = std::numeric_limits<double>::quiet_NaN();
  double mem_clock_mhz = std::numeric_limits<double>::quiet_NaN();
  double temp_c_max = std::numeric_limits<double>::quiet_NaN();
  double power_w_avg = std::numeric_limits<double>::quiet_NaN();
  double energy_mj = std::numeric_limits<double>::quiet_NaN();  // over the whole window; the counter
                                                               // is coarse, so only windows >= ~1 s are meaningful
  long long reasons = -1;                                      // OR of clock-event reason bits seen
  int samples = 0;
  bool instant_power = false;
};

class Telemetry {
 public:
  Telemetry() = default;
  Telemetry(const Telemetry&) = delete;
  Telemetry& operator=(const Telemetry&) = delete;
  ~Telemetry() {
    if (running_) stop();
    if (inited_) nvmlShutdown();
  }

  // Finds the NVML device with the same UUID as the CUDA device.
  bool init(const cudaDeviceProp& p) {
    if (nvmlInit_v2() != NVML_SUCCESS) return false;
    inited_ = true;
    const unsigned char* u = reinterpret_cast<const unsigned char*>(p.uuid.bytes);
    char id[64];
    std::snprintf(id, sizeof id, "GPU-%02x%02x%02x%02x-%02x%02x-%02x%02x-%02x%02x-%02x%02x%02x%02x%02x%02x", u[0], u[1],
                  u[2], u[3], u[4], u[5], u[6], u[7], u[8], u[9], u[10], u[11], u[12], u[13], u[14], u[15]);
    ok_ = nvmlDeviceGetHandleByUUID(id, &dev_) == NVML_SUCCESS;
    return ok_;
  }
  bool ok() const { return ok_; }

  // The SM clock right now (MHz), NaN without NVML. Read between trials (SEL2 / D-189: per-trial clocks).
  double sm_clock_now() const {
    unsigned int clk = 0;
    if (ok_ && nvmlDeviceGetClockInfo(dev_, NVML_CLOCK_SM, &clk) == NVML_SUCCESS) return double(clk);
    return std::numeric_limits<double>::quiet_NaN();
  }

  void start() {
    if (!ok_) return;
    clk_ = pow_ = 0;
    temp_max_ = 0;
    n_ = 0;
    reasons_ = 0;
    e0_ok_ = nvmlDeviceGetTotalEnergyConsumption(dev_, &e0_) == NVML_SUCCESS;
    running_ = true;
    th_ = std::thread([this] {
      while (running_) {
        sample();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
    });
  }

  TelemetryResult stop() {
    TelemetryResult r;
    if (!ok_ || !running_) return r;
    running_ = false;
    th_.join();
    sample();
    unsigned long long e1 = 0;
    if (e0_ok_ && nvmlDeviceGetTotalEnergyConsumption(dev_, &e1) == NVML_SUCCESS && e1 > e0_) r.energy_mj = double(e1 - e0_);
    unsigned int mclk = 0;
    if (nvmlDeviceGetClockInfo(dev_, NVML_CLOCK_MEM, &mclk) == NVML_SUCCESS) r.mem_clock_mhz = mclk;
    if (n_ > 0) {
      r.sm_clock_mhz_avg = clk_ / n_;
      r.power_w_avg = pow_ / n_;
      r.temp_c_max = temp_max_;
      r.reasons = (long long)reasons_;
    }
    r.samples = n_;
    r.instant_power = instant_;
    return r;
  }

 private:
  void sample() {
    unsigned int clk = 0, mw = 0, t = 0;
    unsigned long long reasons = 0;
    const bool a = nvmlDeviceGetClockInfo(dev_, NVML_CLOCK_SM, &clk) == NVML_SUCCESS;
    // Instantaneous power where the driver has it; nvmlDeviceGetPowerUsage is a ~1 s average on
    // recent GPUs and lags a 250 ms timing window.
    bool b = false;
    if (instant_) {
      nvmlFieldValue_t fv{};
      fv.fieldId = NVML_FI_DEV_POWER_INSTANT;
      b = nvmlDeviceGetFieldValues(dev_, 1, &fv) == NVML_SUCCESS && fv.nvmlReturn == NVML_SUCCESS;
      if (b) mw = fv.value.uiVal;
      else instant_ = false;
    }
    if (!b) b = nvmlDeviceGetPowerUsage(dev_, &mw) == NVML_SUCCESS;
    const bool c = nvmlDeviceGetTemperature(dev_, NVML_TEMPERATURE_GPU, &t) == NVML_SUCCESS;
    if (nvmlDeviceGetCurrentClocksEventReasons(dev_, &reasons) == NVML_SUCCESS) reasons_ |= reasons;
    if (a && b && c) {
      clk_ += clk;
      pow_ += mw / 1000.0;
      temp_max_ = std::max(temp_max_, double(t));
      ++n_;
    }
  }

  nvmlDevice_t dev_{};
  bool inited_ = false, ok_ = false, e0_ok_ = false, instant_ = true;
  std::atomic<bool> running_{false};
  std::thread th_;
  unsigned long long e0_ = 0, reasons_ = 0;
  double clk_ = 0, pow_ = 0, temp_max_ = 0;
  int n_ = 0;
};

}  // namespace gespmm
