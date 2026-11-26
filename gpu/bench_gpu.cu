// GPU benchmark driver: validate, then time, SpMM variants on one matrix.
//
//   bench_gpu --matrix f.csrbin --out results.csv [options]
//
// Options
//   --N 16,32,...          feature widths (default 128,256,512)
//   --variants LIST        comma-separated, see below (default legacy,paper,cusparse)
//   --autotune             add every valid crc config (CF x RPB x VEC, LDG on) + naive CF1-8
//   --swizzle-top K        re-run the K fastest crc configs of each N with row swizzle (default 3 with --autotune)
//   --tile64-top K         re-run the K fastest crc configs of each N with 64-nonzero tiles, `_t64`, where
//                          instantiated (CF 1-2, RPB 4/8; default 3 with --autotune)
//   --split-top K          re-run the K fastest crc configs of each N with long-row split, `_sp1`, when the
//                          matrix has rows longer than 512 nonzeros (default 3 with --autotune)
//   --bin-top K            re-run the K fastest crc configs of each N (full warps, sub 32) with row binning, `_bin1`
//                          (BinPlan in gespmm.cuh: rows binned by length 0-8 / 9-16 / 17-512 / chunked; at N <= 32
//                          the short bins run on 8 / 16-lane sub-warps, at N > 32 it equals split + swizzle;
//                          default 0, opt-in even with --autotune: D-169 dropped it from the selector)
//   --merge-top K          K > 0 runs follow-up 1d, the fixed merge shortlist (D-164: CF {1,2} x RPB {2,4} x VEC {1,2,4}
//                          x SUB {32,16,8}, no idle columns, SUB 16/8 only at N <= 32); K no longer counts
//                          configs (default 3 with --autotune, else 0)
//   --merge-items LIST     merge segment sizes; overrides both defaults (1d: 32,128 per D-168; 1e: 64,256,1024)
//   --merge-carry-mb MB    cap on one merge plan's device memory (default 512); items per segment is raised to fit and
//                          logged. GPU merge rows put the effective items per segment in the CSV `chunk` column
//   --merge-grid           with --autotune-style runs: follow-up 1e, every valid merge config (SUB x CF x VEC x RPB,
//                          no idle columns) at every merge items size (default off; merge-only extra runs)
//   --merge-atomic         follow-up 1d also runs the atomic twin (`_mpa<items>`, kernel "merge_atomic") of every shortlist
//                          config: atomicAdd instead of the carry fix-up, non-deterministic, zeroing of the carried rows
//                          timed in the call. A comparison only: the cost of determinism (default off)
//   --merge-fixup          follow-up 1d also runs the two-kernel twin (`_mpf<items>`, kernel "merge_fix") of every shortlist
//                          config: the same carry buffer, added by a second kernel (merge_fixup_runs) instead of the last
//                          arriving warp; deterministic and bit-identical to the fused kernel. Always on at N >= 128
//                          (D-167); the flag adds the twins at N < 128 too (default off)
//   --trace DIR            (see below) also writes merge-path traces, `<matrix>__<label>_sw0_N<N>.trace` with the full
//                          `_mp<items>` label, for the fused kernels merge_spmm TRACE covers (SUB 32, CF 1/2, RPB 2/4,
//                          VEC 1/2/4): one record per segment, header count S and pad 1
//   --ldg-ablation         re-run the fastest crc config of each N with the other LDG setting
//   --exp ID               experiment id recorded in every row (default adhoc)
//   --skip-existing        exit at once if <out>.done exists (resume after a failed array)
//   --profile              no timing: after validation, one launch per variant inside
//                          cudaProfilerStart/Stop and an NVTX range "variant@N" (for ncu
//                          --profile-from-start off --print-nvtx-rename kernel)
//   --timing LIST          warm (always) plus any of: cold (L2 flushed before every launch,
//                          launches timed one by one), graph (launches captured in a CUDA graph:
//                          kernel time without CPU launch overhead). One row per mode.
//   --trace DIR            no timing: each crc variant is launched once instrumented (per-warp
//                          %globaltimer start/end and SM id for column block 0), rows unsorted and
//                          swizzled, into DIR/<matrix>__<variant>_sw{0,1}_N<N>.trace (ana/trace.py)
//   --precision f16|bf16   every variant in half precision: B and C fp16 (or bf16; accumulation fp32); ours are
//                          labelled _f16 / _bf16, cuSPARSE runs its 2-byte SpMM as cusparse_f16_* / cusparse_bf16_*;
//                          the authors' kernels (fp32 only) are dropped. Validated against the rounded B.
//                          Merge path runs in this mode too (O5): MODE 0 fused kernels, B and C in 2 bytes; the owner's
//                          part of a carried row goes to an fp32 hcarry buffer (MergePlan built lowp) so C is rounded
//                          once. Atomic / fix-up / pipe merge variants, split, bins, tile 64 and max stay fp32 only.
//   --op max               max aggregation (C[i,j] = max_k a_ik B[k,j], 0 for empty rows) with our kernels
//                          only (cuSPARSE and the authors' kernels have no max); labels get _max
//   --sm-counts LIST       also time every variant (not the authors' kernels, which launch on stream 0)
//                          restricted to that many SMs via CUDA green contexts; rows timing_mode
//                          sm<K> with K the SMs granted (8-SM steps on the 5060 Ti)
//   --energy-ms T          after timing, one extra window of >= T ms of back-to-back launches for
//                          energy per launch (NVML's energy counter is too coarse for the ~250 ms
//                          timing window; without it energy = instantaneous power x time)
//   --device D --device-name SUBSTR --warmup 10 --trials 5 --target-ms 50
//                          (--device-name alone picks the first GPU whose name contains SUBSTR)
//
// Variants
//   legacy | legacyK                       the authors' kernels (K = 0..4), paper launch config
//   paper                                  ours at the paper's settings: naive_cf1_rpb8 and
//                                          crc_cf{1,2,4,8}_rpb8_v1_ldg0_sw0
//   naive_cfX_rpbY                         our Algorithm 1
//   crc_cfX_rpbY[_vV][_ldgL][_swS][_spP][_binB]  our Algorithms 2+3 (defaults v1, ldg1, sw0, sp0, bin0; sp1 = long
//                                          rows split across warps, SplitPlan in gespmm.cuh; bin1 = row binning,
//                                          BinPlan in gespmm.cuh, sub 32 and LDG on only)
//   crc_cfX_rpbY_vV_ldg1_sw0_mpI           merge path (D-159): I rows + nonzeros per warp segment, deterministic
//                                          carry fix-up (MergePlan in merge_spmm.cuh; SUB 32: CF 1/2/4/8, VEC 1/2/4, not CF 8 + VEC 4;
//                                          SUB 16/8: CF 1/2, VEC 1/2; RPB 1/2/4/8/16)
//   crc_cfX_rpbY_vV_ldg1_sw0_mpaI          the atomic twin of _mpI (CF 1/2, RPB 2/4, VEC 1/2/4 at SUB 32, VEC 1/2 at SUB 16/8)
//   crc_cfX_rpbY_vV_ldg1_swS[_mpI]_ppP    (O2) software-pipelined twin, P = 1 (prefetch next tile / chunk), 2 (batched B
//                                          loads), 3 (both); fp32 sum, SUB 32, tile 32, CF 1/2/4, RPB 1/2/4/8, VEC 1/2/4;
//                                          merge: fused only, no swizzle. Bit-identical to the _pp0 (unlabelled) kernel
//   auto_pp1 | auto_pp2 | auto_pp3         (O2) auto's choice with the pipe knob P; skipped (one stderr line, no row) at an
//                                          N where the choice has no pipe kernel (e.g. sub-warp at N <= 32); not with
//                                          --op max / --precision f16|bf16. --autotune does not add pipe configs
//   auto_vx2 | auto_v1                     (O5, D-197) --precision f16|bf16 only. Under f16 / bf16, `auto` itself takes the
//                                          selector's choice with VEC doubled (capped at 4, kept when that kernel doesn't
//                                          exist), so a lane loads as many bytes as in fp32; auto_vx2 is the same choice
//                                          under its O5 label; auto_v1 keeps fp32's VEC (the ablation). Labelled
//                                          <label>_f16 / <label>_bf16; both skipped with a note in fp32
//   cusparse | cusparse_default | cusparse_csr_alg{1,2,3}
//   cusparse_col | cusparse_col_default | cusparse_col_csr_alg{1,2,3}   (G10) the same on column-major B and C, fp32 only:
//                                          preprocess_ms = the B transpose (+ ALG3 preprocessing), the timed launch is the bare
//                                          SpMM; C is transposed back to row-major only for validation. `cusparse` is unchanged.
//   dgsparse | dgsparse_{default,seq_row,par_row,seq_nnz,par_nnz,rc_row,rc_nnz}   (G11) dgSPARSE's row-major GE-SpMM kernels
//                                          (libgespmm.a, needs a build with GESPMM_DGSPARSE_DIR); fp32 sum only, no preprocessing
//                                          (preprocess_ms empty); launched on the default stream, so skipped under --sm-counts
//   sputnik                                (G11) Sputnik's CudaSpmm (needs a build with GESPMM_SPUTNIK_DIR); preprocess_ms = its row
//                                          swizzle (host sort of the rows by length + upload, once per matrix); fp32 sum only
//   selector                               the learned selector's choice for this matrix and N, row-split members only
//                                          (include/selector_generated.hpp, select_config(.., row_only = true)); row variant = "selector"
//   rulebook                               the rulebook's choice (include/rulebook_generated.hpp, D-172): merge path
//                                          (`_mp32`) when R1 fires, else its row split; row variant = "rulebook"
//                                          (--max: row split only, "rulebook_max"; --precision f16|bf16: merge kept,
//                                          "rulebook_f16" / "rulebook_bf16")
//   auto                                   the deployed default (SEL2): one kNN over a portfolio that may hold merge-path
//                                          configs (include/selector_generated.hpp, trained on Z2); a merge pick runs as
//                                          `_mpI`, else a row split; row variant = "auto"
//                                          (--max: row-split members only, "auto_max"; --precision f16|bf16: merge kept,
//                                          "auto_f16" / "auto_bf16")
//
// Protocol per (variant, N): C poisoned with NaN, 1 launch (t_first_ms), validation against the
// double-precision reference (a failing variant gets correct=0, status=wrong and is not timed),
// `warmup` launches, then `trials` timed trials of clamp(target_ms / t_single, 3, 100)
// back-to-back launches (warm L2, like the paper), with NVML telemetry (clocks, power, energy,
// throttle reasons) and the kernel's resource usage (registers, occupancy, waves) in the row.
// Built with --default-stream per-thread so every launch, including the authors' verbatim
// "stream 0" launches, can be captured into a CUDA graph. Output: CSV schema v2 (bench_common.hpp),
// device/toolkit metadata in <out>.meta.jsonl, and <out>.done when the matrix is finished.
#include <algorithm>
#include <chrono>
#include <filesystem>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>
#include <cusparse.h>
#include <nvtx3/nvToolsExt.h>

#include "bench_common.hpp"
#include "csr.hpp"
#include "cusparse_spmm.cuh"
#include "external_spmm.cuh"
#include "features.hpp"
#include "gespmm.cuh"
#include "merge_spmm.cuh"
#include "legacy_kernels.cuh"
#include "reference.hpp"
#include "rng.hpp"
#include "rulebook_generated.hpp"
#include "selector_generated.hpp"
#include "green.hpp"
#include "telemetry.hpp"

using namespace gespmm;

#define CUDA_OK(x)                                                                                  \
  do {                                                                                              \
    cudaError_t e_ = (x);                                                                           \
    if (e_ != cudaSuccess) {                                                                        \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(3);                                                                                 \
    }                                                                                               \
  } while (0)

namespace {

struct Options {
  std::string matrix, out, variants = "legacy,paper,cusparse", device_name, exp = "adhoc";
  std::vector<int> Ns = {128, 256, 512};
  int device = 0, warmup = 10, trials = 5, swizzle_top = -1, split_top = -1, bin_top = -1, tile64_top = -1, merge_top = -1;
  int merge_carry_mb = 512;  // --merge-carry-mb
  bool merge_atomic = false;  // --merge-atomic: follow-up 1d also runs each config's atomic twin
  bool merge_fixup = false;  // --merge-fixup: follow-up 1d also runs each config's two-kernel (_mpf) twin
  bool merge_grid = false;  // --merge-grid: follow-up 1e, the full merge CF/VEC/RPB grid
  std::vector<int> merge_items;  // --merge-items: overrides the per-follow-up defaults (1d {32,128}, 1e {64,256,1024}) when non-empty
  double target_ms = 50;
  bool autotune = false, ldg_ablation = false, skip_existing = false, profile = false;
  bool cold = false, graph = false, device_set = false;
  double energy_ms = 0;
  std::string trace;  // --trace DIR: per-warp timelines instead of timing
  bool f16 = false;   // --precision f16: B, C (and cuSPARSE's A values) in half precision (I-18)
  bool bf16 = false;  // --precision bf16: the same in bfloat16 (O5); exclusive with f16
  bool lowp() const { return f16 || bf16; }
  std::vector<int> sm_counts;  // --sm-counts: also time on green-context SM partitions (I-12)
  bool op_max = false;         // --op max: max aggregation instead of sum (I-16)
};

enum class Kind { Legacy, Ours, Cusparse, Selector, Rulebook, Auto, External };

struct Variant {
  Kind kind;
  int legacy_method = 0;  // Legacy
  KernelConfig cfg;       // Ours
  int alg = 0;            // Cusparse: index into kCusparseAlgs
  std::string label;
  double pre_ms = kNaN;   // selector / rulebook: host time to compute the features and walk the tree / rules
  bool half = false;      // Cusparse: fp16 data (--precision f16); ours carry it in cfg.half
  bool col = false;       // Cusparse: column-major B and C (G10, fp32 only)
  int ext = 0;            // External: 0 = dgSPARSE (alg indexes kDgsparseAlgs), 1 = Sputnik
  bool bf16 = false;      // Cusparse: bf16 data (--precision bf16); ours carry it in cfg.bf16
};

Variant ours(const KernelConfig& c) { return {Kind::Ours, 0, c, 0, c.name()}; }

std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  size_t p = 0;
  while (p <= s.size()) {
    size_t q = s.find(',', p);
    std::string t = s.substr(p, q == std::string::npos ? std::string::npos : q - p);
    if (!t.empty()) out.push_back(t);
    if (q == std::string::npos) break;
    p = q + 1;
  }
  return out;
}

// crc_cf2_rpb8, crc_cf2_rpb8_v4, crc_cf2_rpb8_v4_ldg0_sw1, crc_cf1_rpb4_v1_ldg1_sw0_sp1, ...
bool parse_crc(const std::string& t, KernelConfig& c) {
  if (t.rfind("crc_cf", 0) != 0) return false;
  c = KernelConfig{};
  c.crc = true;
  int n = 0;
  if (std::sscanf(t.c_str(), "crc_cf%d_rpb%d%n", &c.cf, &c.rpb, &n) != 2) return false;
  std::string rest = t.substr(size_t(n));
  while (!rest.empty()) {
    int v = 0, m = 0;
    if (std::sscanf(rest.c_str(), "_v%d%n", &v, &m) == 1) c.vec = v;
    else if (std::sscanf(rest.c_str(), "_ldg%d%n", &v, &m) == 1) c.ldg = v != 0;
    else if (std::sscanf(rest.c_str(), "_sw%d%n", &v, &m) == 1) c.swizzle = v != 0;
    else if (std::sscanf(rest.c_str(), "_sp%d%n", &v, &m) == 1) c.split = v != 0;
    else if (std::sscanf(rest.c_str(), "_bin%d%n", &v, &m) == 1) c.bins = v != 0;
    else if (std::sscanf(rest.c_str(), "_sub%d%n", &v, &m) == 1) c.sub = v;
    else if (std::sscanf(rest.c_str(), "_t%d%n", &v, &m) == 1) c.tile = v;
    else if (std::sscanf(rest.c_str(), "_mpf%d%n", &v, &m) == 1) { c.merge = v; c.mfix = true; }
    else if (std::sscanf(rest.c_str(), "_mpa%d%n", &v, &m) == 1) { c.merge = v; c.matomic = true; }
    else if (std::sscanf(rest.c_str(), "_mp%d%n", &v, &m) == 1) c.merge = v;
    else if (std::sscanf(rest.c_str(), "_pp%d%n", &v, &m) == 1) c.pipe = v;
    else return false;
    rest = rest.substr(size_t(m));
  }
  return true;
}

std::vector<Variant> parse_variants(const std::string& spec) {
  std::vector<Variant> out;
  for (const std::string& t : split(spec)) {
    KernelConfig c;
    int a = 0, b = 0;
    if (t == "legacy") {
      for (int m = 0; m < 5; ++m) out.push_back({Kind::Legacy, m, {}, 0, "legacy" + std::to_string(m)});
    } else if (t.size() == 7 && t.rfind("legacy", 0) == 0 && t[6] >= '0' && t[6] <= '4') {
      out.push_back({Kind::Legacy, t[6] - '0', {}, 0, t});
    } else if (t == "paper") {
      out.push_back(ours({false, 1, 8, 1, false, false}));
      for (int cf : {1, 2, 4, 8}) out.push_back(ours({true, cf, 8, 1, false, false}));
    } else if (std::sscanf(t.c_str(), "naive_cf%d_rpb%d", &a, &b) == 2) {
      out.push_back(ours({false, a, b, 1, false, false}));
    } else if (parse_crc(t, c)) {
      out.push_back(ours(c));
    } else if (t == "selector") {
      out.push_back({Kind::Selector, 0, {}, 0, "selector"});
    } else if (t == "rulebook") {
      out.push_back({Kind::Rulebook, 0, {}, 0, "rulebook"});
    } else if (t == "auto") {
      out.push_back({Kind::Auto, 0, {}, 0, "auto"});
    } else if (t == "auto_vx2" || t == "auto_v1") {  // O5: lowp auto with VEC doubled / kept (resolved in the lowp rewrite)
      out.push_back({Kind::Auto, 0, {}, 0, t});
    } else if (t == "auto_pp1" || t == "auto_pp2" || t == "auto_pp3") {  // O2: auto's choice with the pipe knob set
      Variant pv{Kind::Auto, 0, {}, 0, t};
      pv.cfg.pipe = t.back() - '0';
      out.push_back(pv);
    } else if (t == "sputnik") {
#if GESPMM_HAVE_SPUTNIK
      Variant sv{Kind::External, 0, {}, 0, "sputnik"};
      sv.ext = 1;
      out.push_back(sv);
#else
      throw std::runtime_error("variant 'sputnik' needs a build with GESPMM_SPUTNIK_DIR");
#endif
    } else if (t.rfind("dgsparse", 0) == 0) {
#if GESPMM_HAVE_DGSPARSE
      bool found = false;
      for (int k = 0; k < kNumDgsparseAlgs; ++k)
        if (t == "dgsparse" || t == kDgsparseAlgs[k].name) {
          Variant dv{Kind::External, 0, {}, k, kDgsparseAlgs[k].name};
          dv.ext = 0;
          out.push_back(dv);
          found = true;
        }
      if (!found) throw std::runtime_error("unknown variant '" + t + "'");
#else
      throw std::runtime_error("variant '" + t + "' needs a build with GESPMM_DGSPARSE_DIR");
#endif
    } else if (t == "cusparse") {
      for (int k = 0; k < 4; ++k) out.push_back({Kind::Cusparse, 0, {}, k, kCusparseAlgs[k].name});
    } else if (t == "cusparse_col") {
      for (int k = 0; k < 4; ++k) {
        Variant cv{Kind::Cusparse, 0, {}, k, "cusparse_col" + std::string(kCusparseAlgs[k].name).substr(8)};
        cv.col = true;
        out.push_back(cv);
      }
    } else if (t.rfind("cusparse_col_", 0) == 0) {
      bool found = false;
      for (int k = 0; k < 4; ++k) {
        const std::string n = "cusparse_col" + std::string(kCusparseAlgs[k].name).substr(8);
        if (t == n) {
          Variant cv{Kind::Cusparse, 0, {}, k, n};
          cv.col = true;
          out.push_back(cv);
          found = true;
        }
      }
      if (!found) throw std::runtime_error("unknown variant '" + t + "'");
    } else {
      bool found = false;
      for (int k = 0; k < 4; ++k)
        if (t == kCusparseAlgs[k].name) {
          out.push_back({Kind::Cusparse, 0, {}, k, t});
          found = true;
        }
      if (!found) throw std::runtime_error("unknown variant '" + t + "'");
    }
  }
  return out;
}

// Every crc config worth running at this N (LDG on, no swizzle) + naive CF 1-8 at RPB 8, + sub-warp
// configs (16 / 8 lanes per row) when N <= 32.
// A block column spans 32*CF*VEC outputs; configs wider than N only idle lanes, except the
// narrowest one, which must exist for small N.
// Merge configs run only when no lane column idles (D-164, shared by follow-ups 1d and 1e): a SUB 32 config must fit
// within N (or be the narrowest CF 1 / VEC 1 one); SUB 16/8 configs exist only at N <= 32 and must fit within N.
static inline bool merge_cols_ok(int sub, int cf, int vec, int N) {
  const bool narrow = sub * cf * vec <= N;
  return sub == 32 ? (narrow || (cf == 1 && vec == 1)) : (N <= 32 && narrow);
}

std::vector<Variant> autotune_grid(int N) {
  std::vector<Variant> v;
  for (int cf : {1, 2, 4, 8}) {
    KernelConfig n{false, cf, 8, 1, false, false};
    if (32 * cf <= std::max(N, 32)) v.push_back(ours(n));
  }
  for (int cf : {1, 2, 4, 8})
    for (int vec : {1, 2, 4}) {
      if (N % vec != 0) continue;
      if (32 * cf * vec > N && !(cf == 1 && vec == 1)) continue;
      for (int rpb : {1, 2, 4, 8, 16}) v.push_back(ours({true, cf, rpb, vec, true, false}));
    }
  // Sub-warp mapping (I-13) for small N: 16 or 8 lanes per row, 2 or 4 rows per warp.
  for (int sub : {16, 8})
    for (int cf : {1, 2})
      for (int vec : {1, 2}) {
        if (N > 32 || N % vec != 0 || sub * cf * vec > N) continue;  // small N only; no idle columns
        for (int rpb : {1, 2, 4, 8, 16}) {
          KernelConfig c{true, cf, rpb, vec, true, false};
          c.sub = sub;
          v.push_back(ours(c));
        }
      }
  return v;
}

Options parse_args(int argc, char** argv) {
  Options o;
  for (int a = 1; a < argc; ++a) {
    auto val = [&]() -> std::string {
      if (a + 1 >= argc) throw std::runtime_error(std::string("missing value for ") + argv[a]);
      return argv[++a];
    };
    std::string k = argv[a];
    if (k == "--matrix") o.matrix = val();
    else if (k == "--out") o.out = val();
    else if (k == "--N") {
      o.Ns.clear();
      for (const auto& s : split(val())) o.Ns.push_back(std::atoi(s.c_str()));
    } else if (k == "--variants") o.variants = val();
    else if (k == "--autotune") o.autotune = true;
    else if (k == "--swizzle-top") o.swizzle_top = std::atoi(val().c_str());
    else if (k == "--split-top") o.split_top = std::atoi(val().c_str());
    else if (k == "--bin-top") o.bin_top = std::atoi(val().c_str());
    else if (k == "--tile64-top") o.tile64_top = std::atoi(val().c_str());
    else if (k == "--merge-top") o.merge_top = std::atoi(val().c_str());
    else if (k == "--merge-carry-mb") o.merge_carry_mb = std::atoi(val().c_str());
    else if (k == "--merge-grid") o.merge_grid = true;
    else if (k == "--merge-atomic") o.merge_atomic = true;
    else if (k == "--merge-fixup") o.merge_fixup = true;
    else if (k == "--merge-items") {
      o.merge_items.clear();
      for (const auto& s : split(val())) o.merge_items.push_back(std::atoi(s.c_str()));
    }
    else if (k == "--ldg-ablation") o.ldg_ablation = true;
    else if (k == "--exp") o.exp = val();
    else if (k == "--skip-existing") o.skip_existing = true;
    else if (k == "--profile") o.profile = true;
    else if (k == "--trace") o.trace = val();
    else if (k == "--op") {
      const std::string op = val();
      if (op != "sum" && op != "max") throw std::runtime_error("--op must be sum or max");
      o.op_max = op == "max";
    } else if (k == "--sm-counts")
      for (const auto& t : split(val())) o.sm_counts.push_back(std::atoi(t.c_str()));
    else if (k == "--precision") {
      const std::string pr = val();
      if (pr != "f32" && pr != "f16" && pr != "bf16") throw std::runtime_error("--precision must be f32, f16 or bf16");
      o.f16 = pr == "f16";
      o.bf16 = pr == "bf16";
    }
    else if (k == "--energy-ms") o.energy_ms = std::stod(val());
    else if (k == "--timing") {
      for (const auto& m : split(val())) {
        if (m == "cold") o.cold = true;
        else if (m == "graph") o.graph = true;
        else if (m != "warm") throw std::runtime_error("unknown timing mode " + m);
      }
    }
    else if (k == "--device") {
      o.device = std::atoi(val().c_str());
      o.device_set = true;
    }
    else if (k == "--device-name") o.device_name = val();
    else if (k == "--warmup") o.warmup = std::atoi(val().c_str());
    else if (k == "--trials") o.trials = std::atoi(val().c_str());
    else if (k == "--target-ms") o.target_ms = std::atof(val().c_str());
    else throw std::runtime_error("unknown option " + k);
  }
  if (o.matrix.empty() || o.out.empty()) throw std::runtime_error("--matrix and --out are required");
  if (o.swizzle_top < 0) o.swizzle_top = o.autotune ? 3 : 0;
  if (o.split_top < 0) o.split_top = o.autotune ? 3 : 0;
  if (o.bin_top < 0) o.bin_top = 0;  // D-169: opt-in, not part of --autotune
  if (o.tile64_top < 0) o.tile64_top = o.autotune ? 3 : 0;
  if (o.merge_top < 0) o.merge_top = o.autotune ? 3 : 0;
  if (o.lowp() && o.op_max) throw std::runtime_error("--precision f16 / bf16 and --op max can't be combined (no 2-byte max kernels)");
  return o;
}

struct Timing {
  Stats st;
  int iters = 0;
  std::vector<double> trial_ms;   // per-launch ms of each trial
  std::vector<double> trial_mhz;  // SM clock (NVML) read right after each trial's sync; NaN without NVML
};

// "a;b;c" with printf format `fmt`; non-finite values are written as empty cells ("a;;c"); all-empty -> "".
inline std::string join_trials(const std::vector<double>& v, const char* fmt) {
  std::string out;
  bool any = false;
  for (size_t k = 0; k < v.size(); ++k) {
    if (k) out += ';';
    if (std::isfinite(v[k])) {
      char b[32];
      std::snprintf(b, sizeof b, fmt, v[k]);
      out += b;
      any = true;
    }
  }
  return any ? out : std::string();
}

template <typename F>
Timing time_launches(F&& launch, const Options& o, Telemetry* tel = nullptr, TelemetryResult* tr_out = nullptr) {
  cudaEvent_t e0, e1;
  CUDA_OK(cudaEventCreate(&e0));
  CUDA_OK(cudaEventCreate(&e1));
  for (int w = 0; w < o.warmup; ++w) launch();
  CUDA_OK(cudaEventRecord(e0));
  launch();
  CUDA_OK(cudaEventRecord(e1));
  CUDA_OK(cudaEventSynchronize(e1));
  float single = 0;
  CUDA_OK(cudaEventElapsedTime(&single, e0, e1));
  Timing t;
  t.iters = std::clamp(int(std::ceil(o.target_ms / std::max(single, 1e-3f))), 3, 100);
  std::vector<double> per_launch;
  if (tel) tel->start();
  for (int tr = 0; tr < o.trials; ++tr) {
    CUDA_OK(cudaEventRecord(e0));
    for (int i = 0; i < t.iters; ++i) launch();
    CUDA_OK(cudaEventRecord(e1));
    CUDA_OK(cudaEventSynchronize(e1));
    CUDA_OK(cudaGetLastError());
    float ms = 0;
    CUDA_OK(cudaEventElapsedTime(&ms, e0, e1));
    per_launch.push_back(double(ms) / t.iters);
    if (tel) t.trial_mhz.push_back(tel->sm_clock_now());  // right after the sync, outside the timed span
  }
  if (tel && tr_out) *tr_out = tel->stop();
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  t.st = stats_of(per_launch);
  t.trial_ms = per_launch;
  return t;
}

constexpr int kColdReps = 20;
// fp16 runs: C is rounded to half (2^-11 of |c| <= sum|a*b|) and cuSPARSE also rounds A's values (another
// 2^-11 of sum|a*b|), so the tolerance grows by 1.5e-3 * sum|a*b| (> 2^-10).
constexpr double kHalfRelTol = 1.5e-3;
// bf16 runs: the same argument with bf16's unit roundoff 2^-8 (8 significand bits): C rounding and cuSPARSE's A
// rounding are each <= 2^-8 of sum|a*b|, so 3 * 2^-8 = 1.17e-2 keeps fp16's margin (O5 job 346263: cuSPARSE bf16
// failed the earlier 6e-3, which assumed 2^-9).
constexpr double kBf16RelTol = 1.2e-2;

// Evicts L2 by reading a buffer twice its size. Read-only, so it leaves clean lines behind and the
// timed kernel pays no write-back of flush data; the conditional store keeps the loads alive.
__global__ void flush_l2(const int* buf, size_t n, int* sink) {
  int acc = 0;
  for (size_t i = blockIdx.x * size_t(blockDim.x) + threadIdx.x; i < n; i += size_t(gridDim.x) * blockDim.x)
    acc ^= __ldcg(buf + i);
  if (acc == 0x7fffffff) *sink = acc;
}

// Cold-cache timing (Must item I-1): flush L2, then time one launch with its own event pair; `reps`
// of those per trial. Event timestamps on this GPU come in 2.048 us steps (5-15% of a small
// kernel), so a trial reports the MEAN of its reps: the launch start has a random phase against the
// tick (the flush before it ends with jitter far above 2 us), so the rounding averages out. Timing
// a batch of (flush, launch) pairs instead was tried and rejected: it also charges the write-back
// of C, which the next flush evicts, to the kernel (+12 us for Cora at N = 512). Here that
// write-back happens before the launch's start event. The flush is read-only, so it leaves no dirty lines.
template <typename F>
Stats time_cold(F&& launch, int reps, int trials, int* flush, size_t flush_n, double* flush_ms) {
  std::vector<cudaEvent_t> ev(size_t(3) * reps);
  for (auto& e : ev) CUDA_OK(cudaEventCreate(&e));
  std::vector<double> ts, fs;
  for (int t = 0; t < trials; ++t) {
    for (int k = 0; k < reps; ++k) {
      CUDA_OK(cudaEventRecord(ev[3 * k]));
      flush_l2<<<1024, 256>>>(flush, flush_n, flush + flush_n);
      CUDA_OK(cudaEventRecord(ev[3 * k + 1]));
      launch();
      CUDA_OK(cudaEventRecord(ev[3 * k + 2]));
    }
    CUDA_OK(cudaEventSynchronize(ev[3 * reps - 1]));
    double sum = 0, fsum = 0;
    for (int k = 0; k < reps; ++k) {
      float f = 0, ms = 0;
      CUDA_OK(cudaEventElapsedTime(&f, ev[3 * k], ev[3 * k + 1]));
      CUDA_OK(cudaEventElapsedTime(&ms, ev[3 * k + 1], ev[3 * k + 2]));
      fsum += f;
      sum += ms;
    }
    ts.push_back(sum / reps);
    fs.push_back(fsum / reps);
  }
  for (auto& e : ev) cudaEventDestroy(e);
  *flush_ms = stats_of(fs).median;
  return stats_of(ts);
}

// CUDA-graph timing (Must item I-4): `iters` launches captured once, the graph replayed `trials`
// times. Removes CPU launch overhead, so tiny kernels show their real GPU time. *ok = false if the
// launches can't be captured.
template <typename F>
Stats time_graph(F&& launch, int iters, int trials, bool* ok) {
  *ok = false;
  cudaStream_t s = cudaStreamPerThread;
  cudaGraph_t g = nullptr;
  cudaGraphExec_t ge = nullptr;
  if (cudaStreamBeginCapture(s, cudaStreamCaptureModeRelaxed) != cudaSuccess) {
    cudaGetLastError();
    return {};
  }
  for (int i = 0; i < iters; ++i) launch();
  if (cudaStreamEndCapture(s, &g) != cudaSuccess || cudaGraphInstantiate(&ge, g, 0) != cudaSuccess) {
    cudaGetLastError();
    if (g) cudaGraphDestroy(g);
    return {};
  }
  CUDA_OK(cudaGraphLaunch(ge, s));
  CUDA_OK(cudaStreamSynchronize(s));
  cudaEvent_t e0, e1;
  CUDA_OK(cudaEventCreate(&e0));
  CUDA_OK(cudaEventCreate(&e1));
  std::vector<double> per_launch;
  for (int t = 0; t < trials; ++t) {
    CUDA_OK(cudaEventRecord(e0, s));
    CUDA_OK(cudaGraphLaunch(ge, s));
    CUDA_OK(cudaEventRecord(e1, s));
    CUDA_OK(cudaEventSynchronize(e1));
    float ms = 0;
    CUDA_OK(cudaEventElapsedTime(&ms, e0, e1));
    per_launch.push_back(double(ms) / iters);
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  cudaGraphExecDestroy(ge);
  cudaGraphDestroy(g);
  *ok = true;
  return stats_of(per_launch);
}

// Back-to-back launches on a given stream (a green-context partition's): per-launch time per trial.
template <typename F>
Stats time_on_stream(F&& launch, cudaStream_t s, int iters, int trials) {
  cudaEvent_t e0, e1;
  CUDA_OK(cudaEventCreate(&e0));
  CUDA_OK(cudaEventCreate(&e1));
  std::vector<double> per;
  for (int t = 0; t < trials; ++t) {
    CUDA_OK(cudaEventRecord(e0, s));
    for (int i = 0; i < iters; ++i) launch();
    CUDA_OK(cudaEventRecord(e1, s));
    CUDA_OK(cudaEventSynchronize(e1));
    float ms = 0;
    CUDA_OK(cudaEventElapsedTime(&ms, e0, e1));
    per.push_back(double(ms) / iters);
  }
  cudaEventDestroy(e0);
  cudaEventDestroy(e1);
  return stats_of(per);
}

const void* legacy_fn(int m) {
  switch (m) {
    case 0: return reinterpret_cast<const void*>(legacy::spmm_test0<float>);
    case 1: return reinterpret_cast<const void*>(legacy::spmm_test1<float>);
    case 2: return reinterpret_cast<const void*>(legacy::spmm_test2<float>);
    case 3: return reinterpret_cast<const void*>(legacy::spmm_test3<float>);
    default: return reinterpret_cast<const void*>(legacy::spmm_test4<float>);
  }
}

void write_meta(const Options& o, const cudaDeviceProp& p, const std::string& matrix, const std::string& run_id,
                cusparseHandle_t h, bool truncate, bool nvml) {
  int driver = 0, runtime = 0, csp = 0, clock_khz = 0, mem_khz = 0, bus = 0;
  cudaDriverGetVersion(&driver);
  cudaRuntimeGetVersion(&runtime);
  cusparseGetVersion(h, &csp);
  cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, o.device);
  cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, o.device);
  cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, o.device);
  char uuid[40] = {0};
  for (int k = 0; k < 16; ++k) std::snprintf(uuid + 2 * k, 3, "%02x", (unsigned char)p.uuid.bytes[k]);
  FILE* f = std::fopen((o.out + ".meta.jsonl").c_str(), truncate ? "w" : "a");
  if (!f) return;
  std::fprintf(f,
               "{\"ts\":\"%s\",\"run_id\":\"%s\",\"exp_id\":\"%s\",\"git_commit\":\"%s\",\"host\":\"%s\","
               "\"slurm_job\":\"%s\",\"slurm_task\":\"%s\",\"matrix\":\"%s\",\"device\":\"%s\",\"uuid\":\"%s\","
               "\"cc\":\"%d.%d\",\"sms\":%d,\"l2_mib\":%.1f,\"mem_gib\":%.1f,\"max_sm_clock_mhz\":%d,"
               "\"mem_clock_mhz\":%d,\"bus_bits\":%d,\"driver\":%d,\"runtime\":%d,\"cusparse\":%d,"
               "\"warmup\":%d,\"trials\":%d,\"target_ms\":%g,\"variants\":\"%s\",\"autotune\":%d,"
               "\"selector_model\":\"%s\",\"selector_trained_on\":\"%s\",\"timing\":\"warm%s%s\",\"cold_reps\":%d,"
               "\"energy_ms\":%g,\"nvml\":%d,\"precision\":\"%s\",\"op\":\"%s\"}\n",
               now_iso().c_str(), run_id.c_str(), o.exp.c_str(), git_commit(), hostname().c_str(),
               std::getenv("SLURM_ARRAY_JOB_ID") ? std::getenv("SLURM_ARRAY_JOB_ID") : "",
               std::getenv("SLURM_ARRAY_TASK_ID") ? std::getenv("SLURM_ARRAY_TASK_ID") : "", matrix.c_str(), p.name,
               uuid, p.major, p.minor, p.multiProcessorCount, p.l2CacheSize / 1048576.0,
               p.totalGlobalMem / 1073741824.0, clock_khz / 1000, mem_khz / 1000, bus, driver, runtime, csp, o.warmup,
               o.trials, o.target_ms, o.variants.c_str(), int(o.autotune), kSelectorModel, kSelectorTrainedOn,
               o.cold ? ",cold" : "", o.graph ? ",graph" : "", kColdReps, o.energy_ms, int(nvml), o.f16 ? "f16" : o.bf16 ? "bf16" : "f32", o.op_max ? "max" : "sum");
  std::fclose(f);
}

// Copy the rows the validator will look at back to the host (all of them, or the sample).
// The host buffer is left uninitialised elsewhere so large sampled problems don't touch M*N floats.
// 2-byte output (fp16, or bf16 when `bf`: dC then holds __nv_bfloat16) -> float host rows (the validator works in float).
void fetch_checked_rows_h(const __half* dC, float* hC, int M, int N, const CheckRows& cr, bool bf = false) {
  std::vector<__half> row(static_cast<size_t>(N) * (cr.full ? size_t(M) : 1));
  auto to_f = [bf](__half h) {
    if (!bf) return __half2float(h);
    __nv_bfloat16 b;
    std::memcpy(&b, &h, sizeof b);
    return __bfloat162float(b);
  };
  if (cr.full) {
    CUDA_OK(cudaMemcpy(row.data(), dC, row.size() * sizeof(__half), cudaMemcpyDeviceToHost));
    for (size_t k = 0; k < row.size(); ++k) hC[k] = to_f(row[k]);
    return;
  }
  for (int i : cr.rows) {
    CUDA_OK(cudaMemcpy(row.data(), dC + size_t(i) * N, size_t(N) * sizeof(__half), cudaMemcpyDeviceToHost));
    for (int j = 0; j < N; ++j) hC[size_t(i) * N + j] = to_f(row[size_t(j)]);
  }
}

void fetch_checked_rows(const float* dC, float* hC, int M, int N, const CheckRows& cr) {
  if (cr.full) {
    CUDA_OK(cudaMemcpy(hC, dC, size_t(M) * N * sizeof(float), cudaMemcpyDeviceToHost));
    return;
  }
  for (int i : cr.rows)
    CUDA_OK(cudaMemcpy(hC + size_t(i) * N, dC + size_t(i) * N, size_t(N) * sizeof(float), cudaMemcpyDeviceToHost));
}

// Everything that stays fixed while one matrix is benchmarked.
struct Bench {
  Options o;
  cudaDeviceProp prop{};
  Csr A;
  Features feat;
  std::string name;
  cusparseHandle_t handle = nullptr;
  int *d_rowptr = nullptr, *d_colind = nullptr;
  float* d_val = nullptr;
  __half* d_valh = nullptr;                   // 2-byte copy of A's values, for cuSPARSE's fp16 / bf16 SpMM (bf16: same bytes, reinterpreted)
  __half *d_Bh = nullptr, *d_Ch = nullptr;    // per N, --precision f16 / bf16 (bf16: __nv_bfloat16 data behind the same pointers)
  RowPerm perm;
  float perm_ms = 0;
  SplitPlan splan;  // long-row split (I-20), built once per matrix
  float split_ms = 0;
  BinPlan bplan;  // row binning (A1), built once per matrix
  float bin_ms = 0;
  // merge path (D-159): one plan per segment size, built on first use; its partition time is the
  // preprocessing cost reported for every merge row of that size
  std::map<int, std::unique_ptr<MergePlan>> mplans;
  std::map<int, float> merge_ms;
  int max_n = 0;
  MergePlan* merge_plan(int items) {
    auto& p = mplans[items];
    if (!p) {
      p.reset(new MergePlan);
      merge_ms[items] = p->build(A.M, int(A.nnz), d_rowptr, items, max_n, 0, size_t(o.merge_carry_mb) << 20, o.lowp());
      if (p->items() != items)
        std::fprintf(stderr, "merge plan: %d -> %d items per segment, %d segments, %.3f ms\n", items, p->items(),
                     p->segments(), merge_ms[items]);
      else
        std::fprintf(stderr, "merge plan: %d items per segment, %d segments, %.3f ms\n", items, p->segments(),
                     merge_ms[items]);
    }
    return p.get();
  }
#if GESPMM_HAVE_SPUTNIK
  // Sputnik's row-index buffer (G11): built once per matrix on first use, its time is every sputnik row's preprocess_ms
  SputnikSpmm sputnik;
  bool sputnik_ready = false, sputnik_ok = false;
  double sputnik_ms = kNaN;
  bool sputnik_setup() {
    if (!sputnik_ready) {
      sputnik_ready = true;
      sputnik_ok = sputnik.setup(A.M, A.rowptr.data(), &sputnik_ms);
      std::fprintf(stderr, "sputnik row swizzle: %d rows, %.3f ms\n", A.M, sputnik_ms);
    }
    return sputnik_ok;
  }
#endif
  CsvWriter* csv = nullptr;
  int wrong = 0;
  Telemetry tel;
  int* d_flush = nullptr;
  size_t flush_n = 0;
  double peak_gbs = 0;
  const ReferenceCache* cache = nullptr;
  double feat_ms = 0;  // host time of compute_features (the selector's input)
  // Stream the launch lambdas use: the per-thread default stream, or a green-context partition's.
  cudaStream_t cur_stream = cudaStreamPerThread;
  GreenPartitions green;

  // Registers, shared memory, resident blocks per SM, theoretical occupancy, waves (Must item I-3).
  void fill_resources(ResultRow& r, const void* fn, size_t dyn_smem) const {
    cudaFuncAttributes at{};
    if (!fn || cudaFuncGetAttributes(&at, fn) != cudaSuccess) {
      cudaGetLastError();
      return;
    }
    const int threads = r.block_x * r.block_y;
    r.regs_per_thread = at.numRegs;
    r.smem_static_b = int(at.sharedSizeBytes + dyn_smem);
    int nb = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&nb, fn, threads, dyn_smem) == cudaSuccess) {
      r.blocks_per_sm = nb;
      r.occ_theoretical = double(nb) * threads / prop.maxThreadsPerMultiProcessor;
      if (nb > 0) r.waves = double(r.grid_x) * r.grid_y / (double(nb) * prop.multiProcessorCount);
    } else {
      cudaGetLastError();
    }
  }

  // One instrumented launch; writes "TRC1", M, N, SM count, then M TraceRec (32 bytes each).
  void write_trace(const Variant& v, int N, const float* d_B, float* d_C, int sw) {
    const KernelConfig& c = v.cfg;
    kernels::CrcFn fn = kernels::pick_crc_traced(c.cf, c.rpb, c.vec);
    if (!fn || !config_valid(c, N)) return;
    const int* p = sw ? perm.perm() : nullptr;
    kernels::TraceRec* d_tr = nullptr;
    CUDA_OK(cudaMalloc(&d_tr, sizeof(kernels::TraceRec) * size_t(A.M)));
    CUDA_OK(cudaMemset(d_tr, 0, sizeof(kernels::TraceRec) * size_t(A.M)));
    const dim3 g = grid_of(c, A.M, N), bl = block_of(c);
    fn<<<g, bl>>>(A.M, N, d_rowptr, d_colind, d_val, d_B, d_C, p);  // warm-up, untraced (g_trace null)
    CUDA_OK(cudaMemcpyToSymbol(kernels::g_trace, &d_tr, sizeof d_tr));
    fn<<<g, bl>>>(A.M, N, d_rowptr, d_colind, d_val, d_B, d_C, p);
    CUDA_OK(cudaDeviceSynchronize());
    kernels::TraceRec* none = nullptr;
    CUDA_OK(cudaMemcpyToSymbol(kernels::g_trace, &none, sizeof none));
    std::vector<kernels::TraceRec> h(size_t(A.M));
    CUDA_OK(cudaMemcpy(h.data(), d_tr, sizeof(kernels::TraceRec) * size_t(A.M), cudaMemcpyDeviceToHost));
    cudaFree(d_tr);
    std::string label = v.label;
    const size_t at = label.rfind("_sw");
    if (at != std::string::npos) label = label.substr(0, at);
    const std::string path = o.trace + "/" + name + "__" + label + "_sw" + std::to_string(sw) + "_N" + std::to_string(N) + ".trace";
    std::error_code ec;
    std::filesystem::create_directories(o.trace, ec);
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
      std::fprintf(stderr, "bench_gpu: cannot write %s\n", path.c_str());
      return;
    }
    const int hdr[4] = {A.M, N, prop.multiProcessorCount, 0};
    std::fwrite("TRC1", 1, 4, f);
    std::fwrite(hdr, sizeof hdr, 1, f);
    std::fwrite(h.data(), sizeof(kernels::TraceRec), h.size(), f);
    std::fclose(f);
    std::fprintf(stderr, "N=%-4d %-28s traced (swizzle %d) -> %s\n", N, label.c_str(), sw, path.c_str());
  }

  // Merge-path twin of write_trace: one record per segment (column block 0), header count S, pad 1.
  void write_merge_trace(const Variant& v, int N, const float* d_B, float* d_C) {
    const KernelConfig& c = v.cfg;
    if (!config_valid(c, N) || !kernels::pick_merge_traced(c.cf, c.rpb, c.vec, c.sub)) return;
    MergePlan* mp = merge_plan(c.merge);
    const int S = mp->segments();
    if (S <= 0) return;
    kernels::TraceRec* d_tr = nullptr;
    CUDA_OK(cudaMalloc(&d_tr, sizeof(kernels::TraceRec) * size_t(S)));
    CUDA_OK(cudaMemset(d_tr, 0, sizeof(kernels::TraceRec) * size_t(S)));
    mp->launch(c, N, d_rowptr, d_colind, d_val, d_B, d_C, 0, true);  // warm-up, g_trace null
    CUDA_OK(cudaMemcpyToSymbol(kernels::g_trace, &d_tr, sizeof d_tr));
    mp->launch(c, N, d_rowptr, d_colind, d_val, d_B, d_C, 0, true);
    CUDA_OK(cudaDeviceSynchronize());
    kernels::TraceRec* none = nullptr;
    CUDA_OK(cudaMemcpyToSymbol(kernels::g_trace, &none, sizeof none));
    std::vector<kernels::TraceRec> h(static_cast<size_t>(S));
    CUDA_OK(cudaMemcpy(h.data(), d_tr, sizeof(kernels::TraceRec) * size_t(S), cudaMemcpyDeviceToHost));
    cudaFree(d_tr);
    const std::string path = o.trace + "/" + name + "__" + v.label + "_sw0_N" + std::to_string(N) + ".trace";
    std::error_code ec;
    std::filesystem::create_directories(o.trace, ec);
    FILE* f = std::fopen(path.c_str(), "wb");
    if (!f) {
      std::fprintf(stderr, "bench_gpu: cannot write %s\n", path.c_str());
      return;
    }
    const int hdr[4] = {S, N, prop.multiProcessorCount, 1};
    std::fwrite("TRC1", 1, 4, f);
    std::fwrite(hdr, sizeof hdr, 1, f);
    std::fwrite(h.data(), sizeof(kernels::TraceRec), h.size(), f);
    std::fclose(f);
    std::fprintf(stderr, "N=%-4d %-28s traced (merge, %d segments) -> %s\n", N, v.label.c_str(), S, path.c_str());
  }

  void finish(ResultRow& r, int N) const {
    r.gflops = gflops(A.nnz, N, r.time_ms_med);
    r.gbps_ideal = ideal_bytes(feat, N) / (r.time_ms_med * 1e6);
    if (peak_gbs > 0) r.frac_peak_bw = r.gbps_ideal / peak_gbs;
  }

  // A row for another timing mode of the same validated variant: keeps identity and resources.
  static ResultRow timing_copy(const ResultRow& r, const char* mode) {
    ResultRow c = r;
    c.timing_mode = mode;
    c.time_ms_med = c.time_ms_min = c.time_ms_mean = c.time_ms_std = c.time_ms_max = c.time_ms_cv = kNaN;
    c.sm_clock_mhz_avg = c.mem_clock_mhz = c.temp_c_max = c.power_w_avg = c.energy_mj_per_launch = kNaN;
    c.gflops = c.gbps_ideal = c.frac_peak_bw = c.gflops_per_w = kNaN;
    c.throttle_reasons = -1;
    c.sm_clock_mhz_min = c.sm_clock_mhz_max = kNaN;
    c.trial_ms.clear();
    c.trial_mhz.clear();
    return c;
  }

  ResultRow base_row(const Variant& v, int N) const {
    ResultRow r;
    r.backend = "gpu";
    r.N = N;
    r.variant = v.label;
    r.kernel = v.label;
    r.timing_mode = "warm";
    if (v.kind == Kind::External) {
      r.kernel = v.ext == 0 ? "dgsparse" : "sputnik";
    } else if (v.kind == Kind::Legacy) {
      r.kernel = legacy::kMethodCRC[v.legacy_method] ? "legacy_crc" : "legacy_naive";
      r.cf = legacy::kMethodCF[v.legacy_method];
      r.rpb = legacy::kPaperTileRow;
      r.vec = 1; r.ldg = 0; r.swizzle = 0;
    } else if (v.kind == Kind::Ours) {
      r.kernel = v.cfg.merge ? (v.cfg.matomic ? "merge_atomic" : v.cfg.mfix ? "merge_fix" : "merge") : v.cfg.crc ? "crc" : "naive";
      r.cf = v.cfg.cf; r.rpb = v.cfg.rpb; r.vec = v.cfg.vec;
      r.ldg = v.cfg.ldg; r.swizzle = v.cfg.swizzle;
    }
    return r;
  }

  // Validate + time one variant at one N; writes its row and returns it.
  ResultRow run(const Variant& v, int N, float* d_B, float* d_C, const std::vector<float>& B, const CheckRows& cr,
                float* hC) {
    ResultRow r = base_row(v, N);
    std::function<void()> launch;
    std::unique_ptr<CusparseSpmm> csp;

    if (v.kind == Kind::Legacy) {
      if (!legacy::legacy_fits(A.M, A.K, N)) {
        r.status = "skipped_overflow";
        csv->write(r);
        std::fprintf(stderr, "N=%-4d %-28s skipped (32-bit offsets overflow)\n", N, v.label.c_str());
        return r;
      }
      const int m = v.legacy_method;
      launch = [=] { legacy::spmmWrapper(m, legacy::kPaperTileRow, A.M, N, d_rowptr, d_colind, d_val, d_B, d_C); };
      r.grid_x = (A.M + legacy::kPaperTileRow - 1) / legacy::kPaperTileRow;
      r.grid_y = (N + 32 * r.cf - 1) / (32 * r.cf);
      r.block_x = (m == 0 && N <= 32) ? N : 32;
      r.block_y = legacy::kPaperTileRow;
      fill_resources(r, legacy_fn(m), m == 0 ? 0 : size_t(32) * legacy::kPaperTileRow * (sizeof(int) + sizeof(float)));
    } else if (v.kind == Kind::Ours) {
      const KernelConfig cfg = v.cfg;
      if (!config_valid(cfg, N)) {
        r.status = "unsupported";
        csv->write(r);
        return r;
      }
      const int* p = cfg.swizzle ? perm.perm() : nullptr;
      if (cfg.swizzle) r.preprocess_ms = perm_ms;
      if (v.label.rfind("selector", 0) == 0 || v.label.rfind("rulebook", 0) == 0 || v.label.rfind("auto", 0) == 0) r.preprocess_ms = v.pre_ms;  // the selector's own cost (I-14)
      if (cfg.half || cfg.bf16) {  // 2-byte B and C; merge (O5) or row split; fp32 sums, one rounding of C
        MergePlan* mp = nullptr;
        if (cfg.merge) {
          mp = merge_plan(cfg.merge);
          r.preprocess_ms = merge_ms[cfg.merge] + (v.label.rfind("rulebook", 0) == 0 || v.label.rfind("auto", 0) == 0 ? v.pre_ms : 0.0);
          r.chunk = mp->items();
        }
        const int M = A.M;
        const int *rp = d_rowptr, *ci = d_colind;
        const float* vl = d_val;
        __half *hB = d_Bh, *hC2 = d_Ch;
        std::function<cudaError_t()> lp;
        if (cfg.bf16) {
          const __nv_bfloat16* bB = reinterpret_cast<const __nv_bfloat16*>(hB);
          __nv_bfloat16* bC = reinterpret_cast<__nv_bfloat16*>(hC2);
          if (mp) lp = [=] { return mp->launch_lp<__nv_bfloat16>(cfg, N, rp, ci, vl, bB, bC, cur_stream); };
          else lp = [=] { return launch_gespmm_lp<__nv_bfloat16>(cfg, M, N, rp, ci, vl, bB, bC, p, cur_stream); };
        } else {
          if (mp) lp = [=] { return mp->launch_lp<__half>(cfg, N, rp, ci, vl, hB, hC2, cur_stream); };
          else lp = [=] { return launch_gespmm_lp<__half>(cfg, M, N, rp, ci, vl, hB, hC2, p, cur_stream); };
        }
        launch = [lp] { lp(); };
        cudaError_t pe = lp();  // probe: a refused launch is "unsupported", not an abort (the gate launches again)
        if (pe == cudaSuccess) pe = cudaGetLastError();
        if (pe != cudaSuccess) {
          cudaGetLastError();
          r.status = "unsupported";
          csv->write(r);
          std::fprintf(stderr, "N=%-4d %-28s unsupported (%s)\n", N, v.label.c_str(), cudaGetErrorString(pe));
          return r;
        }
      } else if (cfg.merge) {  // partition (once per size, preprocessing), SpMM, carry fix-up
        MergePlan* mp = merge_plan(cfg.merge);
        r.preprocess_ms = merge_ms[cfg.merge] + (v.label.rfind("rulebook", 0) == 0 || v.label.rfind("auto", 0) == 0 ? v.pre_ms : 0.0);  // + the rulebook's / auto's own cost
        r.chunk = mp->items();
        launch = [=] { mp->launch(cfg, N, d_rowptr, d_colind, d_val, d_B, d_C, cur_stream); };
      } else if (cfg.split) {  // three kernels: short rows, chunks, reduction (its own row order: no RowPerm)
        r.preprocess_ms = split_ms;
        const SplitPlan* sp = &splan;
        launch = [=] { sp->launch(cfg, N, d_rowptr, d_colind, d_val, d_B, d_C, cur_stream); };
      } else if (cfg.bins) {  // chunks, bins (sub-warps at N <= 32), reduction (its own row order: no RowPerm)
        r.preprocess_ms = bin_ms;
        const BinPlan* bp = &bplan;
        launch = [=] { bp->launch(cfg, N, d_rowptr, d_colind, d_val, d_B, d_C, cur_stream); };
      } else {
        launch = [=] { launch_gespmm(cfg, A.M, N, d_rowptr, d_colind, d_val, d_B, d_C, p, cur_stream); };
      }
      if (cfg.merge) {  // grid over segments, not rows
        const int segs = merge_plan(cfg.merge)->segments(), cols = cfg.sub * cfg.cf * cfg.vec;
        const int per_block = cfg.rpb * (32 / cfg.sub);
        r.grid_x = (segs + per_block - 1) / per_block; r.grid_y = (N + cols - 1) / cols; r.block_x = 32; r.block_y = cfg.rpb;
        fill_resources(r, merge_kernel_ptr(cfg), 0);
      } else {
        // bins: grid of the B3 launch (N <= 32) or the all-short launch (N > 32)
        const int rows = !cfg.bins ? A.M : N > 32 ? bplan.n_all_short() : bplan.n_bin(3);
        const dim3 g = grid_of(cfg, rows, N), b = block_of(cfg);
        r.grid_x = int(g.x); r.grid_y = int(g.y); r.block_x = int(b.x); r.block_y = int(b.y);
        fill_resources(r, kernel_ptr(cfg), 0);
      }
    } else if (v.kind == Kind::External) {
      r.kernel = v.ext == 0 ? "dgsparse" : "sputnik";
      r.variant = v.label;
      if (o.lowp() || o.op_max) {  // main() already drops these; kept as a guard
        r.status = "unsupported";
        csv->write(r);
        std::fprintf(stderr, "N=%-4d %-28s unsupported (fp32 sum only)\n", N, v.label.c_str());
        return r;
      }
      if (v.ext == 0) {
#if GESPMM_HAVE_DGSPARSE
        // no stream argument: libgespmm.a is built with --default-stream per-thread, so this is cudaStreamPerThread
        SpMatCsrDescr_t desc{A.M, A.K, int(A.nnz), d_rowptr, d_colind, d_val};
        const gespmmAlg_t alg = kDgsparseAlgs[v.alg].alg;
        // The NNZBALANCE kernels accumulate into C with atomicAdd, so they need C zeroed first (the library leaves
        // that to the caller). The memset is part of their call and is timed with it; row-balanced ones write C.
        const bool zero_c = alg == GESPMM_ALG_SEQREDUCE_NNZBALANCE || alg == GESPMM_ALG_PARREDUCE_NNZBALANCE ||
                            alg == GESPMM_ALG_ROWCACHING_NNZBALANCE;
        const size_t c_bytes = sizeof(float) * size_t(A.M) * size_t(N);
        launch = [=] {
          if (zero_c) cudaMemsetAsync(d_C, 0, c_bytes, cudaStreamPerThread);
          gespmmCsrSpMM(desc, d_B, N, d_C, true, alg);
        };
#else
        r.status = "unsupported";
        csv->write(r);
        return r;
#endif
      } else {
#if GESPMM_HAVE_SPUTNIK
        if (!sputnik_setup()) {
          r.status = "oom";
          csv->write(r);
          std::fprintf(stderr, "N=%-4d %-28s oom (row index buffer)\n", N, v.label.c_str());
          return r;
        }
        r.preprocess_ms = sputnik_ms;
        const SputnikSpmm* sp = &sputnik;
        const int M = A.M, K = A.K, nz = int(A.nnz);
        const int *rp = d_rowptr, *ci = d_colind;
        const float* val = d_val;
        launch = [=] { sp->launch(M, K, N, nz, rp, ci, val, d_B, d_C, cur_stream); };
        // a rejected problem is reported by CudaSpmm's return value: probe once (the gate re-poisons C and launches again)
        cudaError_t pe = sp->launch(M, K, N, nz, rp, ci, val, d_B, d_C, cur_stream);
        if (pe == cudaSuccess) pe = cudaGetLastError();
        if (pe != cudaSuccess) {
          cudaGetLastError();
          r.status = "unsupported";
          csv->write(r);
          std::fprintf(stderr, "N=%-4d %-28s unsupported (%s)\n", N, v.label.c_str(), cudaGetErrorString(pe));
          return r;
        }
#else
        r.status = "unsupported";
        csv->write(r);
        return r;
#endif
      }
    } else {
      csp.reset(new CusparseSpmm(handle));
      float pre_ms = 0;
      cusparseStatus_t s =
          v.half || v.bf16 ? csp->setup(kCusparseAlgs[v.alg].alg, A.M, A.K, N, int(A.nnz), d_rowptr, d_colind, d_valh, d_Bh, d_Ch,
                              &pre_ms, v.bf16 ? CUDA_R_16BF : CUDA_R_16F)
                 : csp->setup(kCusparseAlgs[v.alg].alg, A.M, A.K, N, int(A.nnz), d_rowptr, d_colind, d_val, d_B, d_C,
                              &pre_ms, CUDA_R_32F, v.col);
      if (s != CUSPARSE_STATUS_SUCCESS) {
        r.status = s == CUSPARSE_STATUS_ALLOC_FAILED ? "oom" : "unsupported";
        csv->write(r);
        std::fprintf(stderr, "N=%-4d %-28s %s (%s)\n", N, v.label.c_str(), r.status.c_str(), cusparseGetErrorString(s));
        return r;
      }
      if (v.bf16) {  // an algorithm that only refuses at run time is "unsupported" too
        s = csp->run();
        if (s == CUSPARSE_STATUS_SUCCESS) s = cudaDeviceSynchronize() == cudaSuccess ? CUSPARSE_STATUS_SUCCESS : CUSPARSE_STATUS_EXECUTION_FAILED;
        if (s != CUSPARSE_STATUS_SUCCESS) {
          cudaGetLastError();
          r.status = "unsupported";
          csv->write(r);
          std::fprintf(stderr, "N=%-4d %-28s unsupported (%s)\n", N, v.label.c_str(), cusparseGetErrorString(s));
          return r;
        }
      }
      r.preprocess_ms = pre_ms;
      CusparseSpmm* raw = csp.get();
      launch = [raw, this] {
        cusparseSetStream(handle, cur_stream);
        raw->run();
      };
    }

    // Correctness gate: poison C, one launch (timed as t_first), compare with the reference.
    const bool bfv = (v.kind == Kind::Ours && v.cfg.bf16) || (v.kind == Kind::Cusparse && v.bf16);
    const bool hv = bfv || (v.kind == Kind::Ours && v.cfg.half) || (v.kind == Kind::Cusparse && v.half);
    if (hv) CUDA_OK(cudaMemset(d_Ch, 0xFF, size_t(A.M) * N * sizeof(__half)));  // 0xFFFF = NaN
    else CUDA_OK(cudaMemset(d_C, 0xFF, size_t(A.M) * N * sizeof(float)));       // 0xFFFFFFFF = NaN
    cudaEvent_t e0, e1;
    CUDA_OK(cudaEventCreate(&e0));
    CUDA_OK(cudaEventCreate(&e1));
    CUDA_OK(cudaEventRecord(e0));
    launch();
    CUDA_OK(cudaEventRecord(e1));
    cudaError_t err = cudaEventSynchronize(e1);
    if (err == cudaSuccess) err = cudaGetLastError();
    if (err != cudaSuccess) {
      r.status = "failed";
      r.correct = 0;
      csv->write(r);
      std::fprintf(stderr, "N=%-4d %-28s launch failed: %s (aborting, device state is lost)\n", N, v.label.c_str(),
                   cudaGetErrorString(err));
      std::exit(3);
    }
    float first = 0;
    cudaEventElapsedTime(&first, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    r.t_first_ms = first;

    if (csp) {  // column-major cuSPARSE (G10): transpose Cc into row-major d_C for validation, outside every timed region
      csp->to_row_major(cur_stream);
      CUDA_OK(cudaStreamSynchronize(cur_stream));
    }
    if (hv) fetch_checked_rows_h(d_Ch, hC, A.M, N, cr, bfv);
    else fetch_checked_rows(d_C, hC, A.M, N, cr);
    const double rel = bfv ? kBf16RelTol : hv ? kHalfRelTol : 0.0;  // 2-byte output (and cuSPARSE's 2-byte A) rounding
    const bool mx = v.kind == Kind::Ours && v.cfg.max;
    const Validation val = mx ? validate_spmm_max(A, B.data(), hC, N, cr)
                           : cache && cache->ok() ? cache->validate(hC, rel)
                                                  : validate_spmm(A, B.data(), hC, N, cr, rel);
    r.correct = val.ok ? 1 : 0;
    r.max_err = val.max_rel_err;
    if (!val.ok) {
      r.status = "wrong";
      ++wrong;
      csv->write(r);
      std::fprintf(stderr, "N=%-4d %-28s WRONG: %lld/%lld bad, first: %s\n", N, v.label.c_str(),
                   (long long)val.n_bad, (long long)val.n_checked, val.first_bad.c_str());
      return r;
    }

    if (!o.trace.empty()) {  // per-warp timelines (I-10); no timing rows
      if (v.kind == Kind::Ours && v.cfg.crc && !v.cfg.split && !v.cfg.bins && !v.cfg.merge && v.cfg.sub == 32 && v.cfg.pipe == 0) {
        for (int sw = 0; sw < 2; ++sw) write_trace(v, N, d_B, d_C, sw);
        r.timing_mode = "trace";
        csv->write(r);
      } else if (v.kind == Kind::Ours && v.cfg.merge && !v.cfg.matomic && !v.cfg.mfix && !v.cfg.swizzle && v.cfg.pipe == 0 &&
                 kernels::pick_merge_traced(v.cfg.cf, v.cfg.rpb, v.cfg.vec, v.cfg.sub)) {
        write_merge_trace(v, N, d_B, d_C);  // merge path, fused, SUB 32 (sw0 only)
        r.timing_mode = "trace";
        csv->write(r);
      }
      return r;
    }
    if (o.profile) {  // one launch for the profiler, named after the variant
      const std::string range = v.label + "@" + std::to_string(N);
      nvtxRangePushA(range.c_str());
      CUDA_OK(cudaProfilerStart());
      launch();
      CUDA_OK(cudaDeviceSynchronize());
      CUDA_OK(cudaProfilerStop());
      nvtxRangePop();
      r.timing_mode = "profile";
      csv->write(r);
      std::fprintf(stderr, "N=%-4d %-28s profiled\n", N, v.label.c_str());
      return r;
    }

    TelemetryResult tr;
    const Timing t = time_launches(launch, o, &tel, &tr);
    apply_stats(r, t.st);
    r.trials = o.trials;
    r.iters = t.iters;
    finish(r, N);
    r.sm_clock_mhz_avg = tr.sm_clock_mhz_avg;
    r.mem_clock_mhz = tr.mem_clock_mhz;
    r.temp_c_max = tr.temp_c_max;
    r.power_w_avg = tr.power_w_avg;
    r.throttle_reasons = tr.reasons;
    for (double mhz : t.trial_mhz) {  // per-trial SM clocks (empty / NaN without NVML)
      if (!std::isfinite(mhz)) continue;
      r.sm_clock_mhz_min = std::isfinite(r.sm_clock_mhz_min) ? std::min(r.sm_clock_mhz_min, mhz) : mhz;
      r.sm_clock_mhz_max = std::isfinite(r.sm_clock_mhz_max) ? std::max(r.sm_clock_mhz_max, mhz) : mhz;
    }
    r.trial_ms = join_trials(t.trial_ms, "%.6g");
    r.trial_mhz = join_trials(t.trial_mhz, "%.0f");
    if (o.energy_ms > 0 && tel.ok()) {  // a window long enough for the coarse energy counter
      const int n = int(std::clamp(std::ceil(o.energy_ms / std::max(t.st.median, 1e-4)), 1.0, 2e6));
      tel.start();
      for (int k = 0; k < n; ++k) launch();
      CUDA_OK(cudaDeviceSynchronize());
      const TelemetryResult te = tel.stop();
      r.power_w_avg = te.power_w_avg;
      r.temp_c_max = std::fmax(r.temp_c_max, te.temp_c_max);
      if (te.reasons >= 0) r.throttle_reasons = std::max<long long>(r.throttle_reasons, 0) | te.reasons;
      if (std::isfinite(te.energy_mj)) r.energy_mj_per_launch = te.energy_mj / n;
    }
    if (!std::isfinite(r.energy_mj_per_launch) && std::isfinite(r.power_w_avg))
      r.energy_mj_per_launch = r.power_w_avg * t.st.median;  // W * ms = mJ
    if (r.energy_mj_per_launch > 0)  // GFLOP per joule = GFLOPS per watt
      r.gflops_per_w = 2.0 * double(A.nnz) * N / 1e9 / (r.energy_mj_per_launch * 1e-3);
    csv->write(r);
    std::fprintf(stderr, "N=%-4d %-28s %9.4f ms %8.1f GFLOPS cv %4.1f%% %5.0f MHz %5.1f W\n", N, v.label.c_str(),
                 t.st.median, r.gflops, 100 * t.st.cv, r.sm_clock_mhz_avg, r.power_w_avg);

    if (o.cold) {  // same variant, L2 flushed before each launch
      ResultRow c = timing_copy(r, "cold");
      double flush_ms = 0;
      apply_stats(c, time_cold(launch, kColdReps, o.trials, d_flush, flush_n, &flush_ms));
      c.trials = o.trials;
      c.iters = kColdReps;
      c.preprocess_ms = flush_ms;  // cold rows: time of one flush, for judging the subtraction's noise
      finish(c, N);
      csv->write(c);
      std::fprintf(stderr, "N=%-4d %-28s %9.4f ms %8.1f GFLOPS (cold L2)\n", N, v.label.c_str(), c.time_ms_med, c.gflops);
    }
    if (o.graph) {  // same variant, launches replayed from a CUDA graph
      ResultRow g = timing_copy(r, "graph");
      bool ok = false;
      const Stats st = time_graph(launch, t.iters, o.trials, &ok);
      if (ok) {
        apply_stats(g, st);
        g.trials = o.trials;
        g.iters = t.iters;
        finish(g, N);
      } else {
        g.status = "unsupported";
      }
      csv->write(g);
      std::fprintf(stderr, "N=%-4d %-28s %9.4f ms (graph%s)\n", N, v.label.c_str(), g.time_ms_med, ok ? "" : ": capture failed");
    }
    if (v.kind == Kind::External && v.ext == 0 && !green.parts().empty())  // dgSPARSE has no stream argument
      std::fprintf(stderr, "note: %s launches on the default stream, skipped under --sm-counts\n", v.label.c_str());
    if (v.kind != Kind::Legacy && !(v.kind == Kind::External && v.ext == 0))  // SM-count scaling: the same launches confined to k SMs
      for (const SmPartition& part : green.parts()) {
        ResultRow k = timing_copy(r, ("sm" + std::to_string(part.sms)).c_str());
        cur_stream = part.stream;
        for (int w = 0; w < 3; ++w) launch();
        apply_stats(k, time_on_stream(launch, part.stream, t.iters, o.trials));
        cur_stream = cudaStreamPerThread;
        CUDA_OK(cudaStreamSynchronize(part.stream));
        k.trials = o.trials;
        k.iters = t.iters;
        finish(k, N);
        csv->write(k);
        std::fprintf(stderr, "N=%-4d %-28s %9.4f ms (%d SMs)\n", N, v.label.c_str(), k.time_ms_med, part.sms);
      }
    return r;
  }
};

}  // namespace

int main(int argc, char** argv) {
  Bench b;
  std::vector<Variant> base;
  try {
    b.o = parse_args(argc, argv);
    base = parse_variants(b.o.variants);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench_gpu: %s\n", e.what());
    return 2;
  }
  Options& o = b.o;
  if (o.skip_existing && is_done(o.out)) {
    std::fprintf(stderr, "bench_gpu: %s already done, skipping\n", o.out.c_str());
    return 0;
  }

  if (!o.device_name.empty() && !o.device_set) {  // nodes like c22 mix GPU models: find the one by name
    int n = 0;
    CUDA_OK(cudaGetDeviceCount(&n));
    for (int d = 0; d < n; ++d) {
      cudaDeviceProp p{};
      if (cudaGetDeviceProperties(&p, d) == cudaSuccess && std::string(p.name).find(o.device_name) != std::string::npos) {
        o.device = d;
        break;
      }
    }
  }
  CUDA_OK(cudaSetDevice(o.device));
  CUDA_OK(cudaGetDeviceProperties(&b.prop, o.device));
  if (!o.device_name.empty() && std::string(b.prop.name).find(o.device_name) == std::string::npos) {
    std::fprintf(stderr, "bench_gpu: device %d is '%s', expected '%s'\n", o.device, b.prop.name,
                 o.device_name.c_str());
    return 2;
  }
  try {
    b.A = load_csrbin(o.matrix);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "bench_gpu: %s\n", e.what());
    return 2;
  }
  const Csr& A = b.A;
  b.name = matrix_name(o.matrix);
  const auto tf0 = std::chrono::steady_clock::now();
  b.feat = compute_features(A);
  b.feat_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
  std::fprintf(stderr, "== %s on %s: M=%d K=%d nnz=%lld mean_deg=%.2f cov=%.2f (commit %s)\n", b.name.c_str(),
               b.prop.name, A.M, A.K, (long long)A.nnz, b.feat.mean_deg, b.feat.cov, git_commit());

  if (cusparseCreate(&b.handle) != CUSPARSE_STATUS_SUCCESS) {
    std::fprintf(stderr, "bench_gpu: cusparseCreate failed\n");
    return 3;
  }
  cusparseSetStream(b.handle, cudaStreamPerThread);  // same stream as every other launch (graph capture)
  if (!b.tel.init(b.prop)) std::fprintf(stderr, "bench_gpu: NVML unavailable, telemetry columns stay empty\n");
  if (!o.sm_counts.empty()) {
    if (b.green.init(o.device, o.sm_counts)) {
      std::fprintf(stderr, "green contexts:");
      for (const auto& p : b.green.parts()) std::fprintf(stderr, " %d", p.sms);
      std::fprintf(stderr, " SMs\n");
    } else {
      std::fprintf(stderr, "bench_gpu: green contexts unavailable, --sm-counts ignored\n");
    }
  }
  {
    int mem_khz = 0, bus = 0;
    cudaDeviceGetAttribute(&mem_khz, cudaDevAttrMemoryClockRate, o.device);
    cudaDeviceGetAttribute(&bus, cudaDevAttrGlobalMemoryBusWidth, o.device);
    b.peak_gbs = 2.0 * mem_khz * 1e3 * (bus / 8.0) / 1e9;  // DDR: two transfers per clock
  }
  if (o.cold) {
    b.flush_n = size_t(2) * std::max(b.prop.l2CacheSize, 1 << 20) / sizeof(int);
    CUDA_OK(cudaMalloc(&b.d_flush, (b.flush_n + 1) * sizeof(int)));  // + the sink word
    CUDA_OK(cudaMemset(b.d_flush, 0, (b.flush_n + 1) * sizeof(int)));
  }
  const std::string run_id = make_run_id();
  std::remove(done_path(o.out).c_str());  // this output is being (re)built
  write_meta(o, b.prop, b.name, run_id, b.handle, /*truncate=*/true, b.tel.ok());
  CsvWriter csv(o.out, b.prop.name, b.name, b.feat, run_id, o.exp, /*truncate=*/true);
  b.csv = &csv;

  CUDA_OK(cudaMalloc(&b.d_rowptr, (size_t(A.M) + 1) * sizeof(int)));
  CUDA_OK(cudaMalloc(&b.d_colind, std::max<size_t>(1, size_t(A.nnz)) * sizeof(int)));
  CUDA_OK(cudaMalloc(&b.d_val, std::max<size_t>(1, size_t(A.nnz)) * sizeof(float)));
  CUDA_OK(cudaMemcpy(b.d_rowptr, A.rowptr.data(), (size_t(A.M) + 1) * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(b.d_colind, A.colind.data(), size_t(A.nnz) * sizeof(int), cudaMemcpyHostToDevice));
  CUDA_OK(cudaMemcpy(b.d_val, A.val.data(), size_t(A.nnz) * sizeof(float), cudaMemcpyHostToDevice));
  b.perm_ms = b.perm.build(b.d_rowptr, A.M, b.feat.max_deg);  // swizzle preprocessing, once per matrix
  b.split_ms = b.splan.build(A.M, A.rowptr.data(), A.colind.data(), A.val.data(),
                             *std::max_element(o.Ns.begin(), o.Ns.end()));  // long-row split plan (I-20)
  b.bin_ms = b.bplan.build(A.M, A.rowptr.data(), A.colind.data(), A.val.data(),
                           *std::max_element(o.Ns.begin(), o.Ns.end()));  // row-binning plan (A1)
  b.max_n = *std::max_element(o.Ns.begin(), o.Ns.end());  // sizes the merge plans' carry buffers
  if (b.splan.n_long())
    std::fprintf(stderr, "split plan: %d long rows (> %d nnz) in %d chunks, %.2f ms\n", b.splan.n_long(), kSplitChunk,
                 b.splan.n_chunks(), b.split_ms);
  std::fprintf(stderr, "bin plan: B1 %d, B2 %d, B3 %d rows, %d long rows (> %d nnz) in %d chunks, %.2f ms\n",
               b.bplan.n_bin(1), b.bplan.n_bin(2), b.bplan.n_bin(3), b.bplan.n_long(), kSplitChunk, b.bplan.n_chunks(),
               b.bin_ms);
  if (o.lowp()) {  // 2-byte copy of A's values for cuSPARSE (ours keeps A in fp32)
    std::vector<__half> vh(std::max<size_t>(1, size_t(A.nnz)));
    for (size_t k = 0; k < size_t(A.nnz); ++k) {
      if (o.bf16) {
        const __nv_bfloat16 bv = __float2bfloat16_rn(A.val[k]);
        std::memcpy(&vh[k], &bv, sizeof bv);
      } else vh[k] = __float2half_rn(A.val[k]);
    }
    CUDA_OK(cudaMalloc(&b.d_valh, vh.size() * sizeof(__half)));
    CUDA_OK(cudaMemcpy(b.d_valh, vh.data(), vh.size() * sizeof(__half), cudaMemcpyHostToDevice));
  }
  CUDA_OK(cudaGetLastError());

  for (int N : o.Ns) {
    // Variant list for this N, de-duplicated by label, in a stable order.
    std::vector<Variant> vs;
    std::set<std::string> seen;
    auto add = [&](const Variant& v) {
      if (seen.insert(v.label).second) vs.push_back(v);
    };
    for (const auto& v : base) {
      if (v.kind == Kind::Rulebook) {
        const auto tr0 = std::chrono::steady_clock::now();
        const rules::RuleChoice rc = rules::select_rule(b.feat, N);
        const double rule_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tr0).count();
        // merge path has no max kernels: --op max runs use the row part (2-byte runs keep the merge path, O5)
        const bool merge = rc.decomp == 2 && !o.op_max;
        const rules::SelectedRule& rr = merge ? rc.merge : rc.row;
        KernelConfig rcfg{true, rr.cf, rr.rpb, rr.vec, true, false};
        rcfg.sub = rr.sub;
        if (merge) rcfg.merge = rc.items;  // the plan is built on demand (merge_plan)
        add(Variant{Kind::Ours, 0, rcfg, 0, "rulebook", b.feat_ms + rule_ms});
        continue;
      }
      if (v.kind == Kind::Auto) {  // one kNN over a portfolio that may hold merge-path members (SEL2)
        if ((v.label == "auto_vx2" || v.label == "auto_v1") && !o.lowp()) {
          std::fprintf(stderr, "note: %s is for --precision f16 / bf16 only, skipped\n", v.label.c_str());
          continue;
        }
        const auto ta0 = std::chrono::steady_clock::now();
        // merge path has no max kernels: --op max runs are row-split only
        auto make_cfg = [&](const SelectedConfig& c) {
          KernelConfig k{true, c.cf, c.rpb, c.vec, true, false};
          k.sub = c.sub;
          if (c.items > 0) k.merge = c.items;  // the plan is built on demand (merge_plan)
          k.pipe = v.cfg.pipe;  // O2: auto_ppP
          return k;
        };
        KernelConfig acfg = make_cfg(select_config(b.feat, N, o.op_max));
        if (!config_valid(acfg, N)) acfg = make_cfg(select_config(b.feat, N, true));  // no kernel for the pick: row split
        const double auto_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ta0).count();
        if (acfg.pipe != 0 && !config_valid(acfg, N)) {
          std::fprintf(stderr, "auto_pp%d: %s has no pipe kernel at N=%d, skipped\n", acfg.pipe, acfg.name().c_str(), N);
          continue;
        }
        add(Variant{Kind::Ours, 0, acfg, 0, v.label, b.feat_ms + auto_ms});
        continue;
      }
      if (v.kind != Kind::Selector) {
        add(v);
        continue;
      }
      const auto ts0 = std::chrono::steady_clock::now();
      const SelectedConfig sc = select_config(b.feat, N, true);  // resolved per N from cheap features; row split only
      const double sel_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
      KernelConfig scfg{true, sc.cf, sc.rpb, sc.vec, true, false};
      scfg.sub = sc.sub;
      Variant sv{Kind::Ours, 0, scfg, 0, "selector", b.feat_ms + sel_ms};
      add(sv);
    }
    if (o.autotune)
      for (const auto& v : autotune_grid(N)) add(v);
    if (o.op_max) {  // max aggregation: only our crc kernel has it (instantiated set: fp32, full warps, CF <= 4)
      std::vector<Variant> mv;
      std::set<std::string> mseen;
      for (Variant v : vs) {
        if (v.kind == Kind::External) {  // no max aggregation in dgSPARSE / Sputnik (G11)
          ResultRow xr = b.base_row(v, N);
          xr.status = "unsupported";
          csv.write(xr);
          std::fprintf(stderr, "note: %s has no max aggregation, skipped under --op max\n", v.label.c_str());
          continue;
        }
        if (v.kind != Kind::Ours || !v.cfg.crc || v.cfg.pipe != 0) continue;  // no pipe kernels under max
        v.cfg.max = true;
        v.cfg.sub = 32;
        v.cfg.split = false;
        v.cfg.ldg = true;
        v.cfg.cf = std::min(v.cfg.cf, 4);
        v.label = v.label == "selector" ? "selector_max" : v.label == "rulebook" ? "rulebook_max" : v.label == "auto" ? "auto_max" : v.cfg.name();
        if (mseen.insert(v.label).second) mv.push_back(v);
      }
      vs.swap(mv);
      seen.swap(mseen);
    }
    if (o.lowp()) {  // the same list in half precision (crc: full warps, CF <= 4, LDG on; merge: MODE 0, pipe 0, as picked)
      const char* prec = o.bf16 ? "bf16" : "f16";
      std::vector<Variant> hv;
      std::set<std::string> hseen;
      for (Variant v : vs) {
        if (v.kind == Kind::Legacy) continue;  // the authors' kernels are fp32 only
        if (v.kind == Kind::External) {  // dgSPARSE / Sputnik are fp32 only (G11)
          ResultRow xr = b.base_row(v, N);
          xr.status = "unsupported";
          csv.write(xr);
          std::fprintf(stderr, "note: %s is fp32 only, skipped under --precision %s\n", v.label.c_str(), prec);
          continue;
        }
        if (v.kind == Kind::Ours) {
          if (!v.cfg.crc || v.cfg.pipe != 0) continue;  // no pipe kernels in 2-byte precision
          if (v.cfg.merge) {  // only the fused MODE 0 kernels exist
            if (v.cfg.matomic || v.cfg.mfix) {
              std::fprintf(stderr, "note: %s is fp32 only, skipped under --precision %s\n", v.label.c_str(), prec);
              continue;
            }
            v.cfg.ldg = true;
          } else {
            v.cfg.sub = 32;
            v.cfg.split = false;
            v.cfg.ldg = true;
            v.cfg.cf = std::min(v.cfg.cf, 4);
          }
          v.cfg.half = o.f16;
          v.cfg.bf16 = o.bf16;
          if (v.label == "auto" || v.label == "auto_vx2") {  // O5 / D-197: double VEC (a lane then moves as many bytes as
                                                             // in fp32), if that kernel exists; auto_v1 keeps it
            KernelConfig w = v.cfg;
            w.vec = std::min(2 * w.vec, 4);
            if (config_valid(w, N)) v.cfg = w;
          }
          const std::string sel = std::string("_") + prec;
          v.label = v.label == "selector" ? "selector" + sel : v.label == "rulebook" ? "rulebook" + sel : v.label == "auto" ? "auto" + sel
                  : v.label == "auto_vx2" ? "auto_vx2" + sel : v.label == "auto_v1" ? "auto_v1" + sel : v.cfg.name();
        } else if (v.kind == Kind::Cusparse) {
          if (v.col) {
            std::fprintf(stderr, "note: %s is fp32 only, skipped under --precision %s\n", v.label.c_str(), prec);
            continue;
          }
          v.half = o.f16;
          v.bf16 = o.bf16;
          v.label = std::string("cusparse_") + prec + v.label.substr(std::string("cusparse").size());
        }
        if (hseen.insert(v.label).second) hv.push_back(v);
      }
      vs.swap(hv);
      seen.swap(hseen);
    }

    float *d_B = nullptr, *d_C = nullptr;
    if (cudaMalloc(&d_B, size_t(A.K) * N * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&d_C, size_t(A.M) * N * sizeof(float)) != cudaSuccess) {
      cudaGetLastError();
      if (d_B) cudaFree(d_B);
      std::fprintf(stderr, "N=%d: out of device memory, skipping\n", N);
      for (const auto& v : vs) {
        ResultRow r = b.base_row(v, N);
        r.status = "oom";
        csv.write(r);
      }
      continue;
    }
    std::vector<float> B = make_dense(size_t(A.K), size_t(N));
    if (o.lowp()) {  // every variant sees the rounded B (fp16 or bf16), and so does the reference
      std::vector<__half> Bh(B.size());
      for (size_t k = 0; k < B.size(); ++k) {
        if (o.bf16) {
          const __nv_bfloat16 bv = __float2bfloat16_rn(B[k]);
          std::memcpy(&Bh[k], &bv, sizeof bv);
          B[k] = __bfloat162float(bv);
        } else {
          Bh[k] = __float2half_rn(B[k]);
          B[k] = __half2float(Bh[k]);
        }
      }
      CUDA_OK(cudaMalloc(&b.d_Bh, Bh.size() * sizeof(__half)));
      CUDA_OK(cudaMalloc(&b.d_Ch, size_t(A.M) * N * sizeof(__half)));
      CUDA_OK(cudaMemcpy(b.d_Bh, Bh.data(), Bh.size() * sizeof(__half), cudaMemcpyHostToDevice));
    }
    CUDA_OK(cudaMemcpy(d_B, B.data(), B.size() * sizeof(float), cudaMemcpyHostToDevice));
    const CheckRows cr = select_check_rows(A, N);
    std::unique_ptr<float[]> hC(new float[size_t(A.M) * N]);
    const ReferenceCache cache(A, B.data(), N, cr);  // computed once, reused by every variant (I-5)
    b.cache = &cache;

    std::vector<std::pair<double, KernelConfig>> crc_times;  // for the follow-up passes
    for (const auto& v : vs) {
      ResultRow r = b.run(v, N, d_B, d_C, B, cr, hC.get());
      if (!o.profile && v.kind == Kind::Ours && v.cfg.crc && !v.cfg.swizzle && !v.cfg.split && !v.cfg.bins && r.correct == 1 && r.status == "ok")
        crc_times.push_back({r.time_ms_med, v.cfg});
    }
    std::sort(crc_times.begin(), crc_times.end(), [](const auto& a, const auto& b2) { return a.first < b2.first; });

    // Follow-up 1: the fastest configs again with row swizzle.
    for (int k = 0; k < o.swizzle_top && k < int(crc_times.size()); ++k) {
      KernelConfig c = crc_times[size_t(k)].second;
      c.swizzle = true;
      if (seen.insert(c.name()).second) b.run(ours(c), N, d_B, d_C, B, cr, hC.get());
    }
    // Follow-up 1b: the fastest configs with long rows split across warps (only if there are any).
    for (int k = 0; !o.lowp() && !o.op_max && b.splan.n_long() && k < o.split_top && k < int(crc_times.size()); ++k) {
      KernelConfig c = crc_times[size_t(k)].second;
      c.split = true;
      if (seen.insert(c.name()).second) b.run(ours(c), N, d_B, d_C, B, cr, hC.get());
    }
    // Follow-up 1c: the fastest configs with 64-wide tiles (where instantiated: CF 1-2, RPB 4 or 8).
    for (int k = 0, tried = 0; !o.lowp() && !o.op_max && tried < o.tile64_top && k < int(crc_times.size()); ++k) {
      KernelConfig c = crc_times[size_t(k)].second;
      c.tile = 64;
      if (c.sub != 32 || !config_valid(c, N)) continue;
      ++tried;
      if (seen.insert(c.name()).second) b.run(ours(c), N, d_B, d_C, B, cr, hC.get());
    }
    // Follow-up 1f: the fastest full-warp configs with row binning (A1): sub-warps for short rows at N <= 32.
    for (int k = 0, tried = 0; !o.lowp() && !o.op_max && tried < o.bin_top && k < int(crc_times.size()); ++k) {
      KernelConfig c = crc_times[size_t(k)].second;
      c.bins = true;
      if (c.sub != 32 || !config_valid(c, N)) continue;
      ++tried;
      if (seen.insert(c.name()).second) b.run(ours(c), N, d_B, d_C, B, cr, hC.get());
    }
    // Follow-up 1d: merge path (D-159, D-164). A fixed shortlist, independent of the row-split ranking:
    // SUB {32,16,8} x CF {1,2} x VEC {1,2,4} x RPB {2,4} x items (default {32,128}, D-168), no idle columns.
    // --merge-top K > 0 is only the on/off switch. At N >= 128 each config also runs its two-kernel twin (_mpf, D-167):
    // same bits as the fused kernel, faster where the serial last-arriver sum bounds the kernel (as-735, grid_d16).
    if (!o.lowp() && !o.op_max && o.merge_top > 0) {
      const std::vector<int> items1d = o.merge_items.empty() ? std::vector<int>{32, 128} : o.merge_items;
      for (int sub : {32, 16, 8})
        for (int cf : {1, 2})
          for (int vec : {1, 2, 4})
            for (int rpb : {2, 4})
              for (int items : items1d) {
                if (!merge_cols_ok(sub, cf, vec, N)) continue;
                KernelConfig c{true, cf, rpb, vec, true, false};
                c.sub = sub;
                c.merge = items;
                if (config_valid(c, N) && seen.insert(c.name()).second) b.run(ours(c), N, d_B, d_C, B, cr, hC.get());
                if (o.merge_atomic) {
                  c.matomic = true;
                  if (config_valid(c, N) && seen.insert(c.name()).second) b.run(ours(c), N, d_B, d_C, B, cr, hC.get());
                  c.matomic = false;
                }
                if (o.merge_fixup || N >= 128) {
                  c.mfix = true;
                  if (config_valid(c, N) && seen.insert(c.name()).second) b.run(ours(c), N, d_B, d_C, B, cr, hC.get());
                  c.mfix = false;
                }
              }
    }
    // Follow-up 1e: the full merge grid (--merge-grid), every valid config with no idle columns.
    if (o.merge_grid && !o.lowp() && !o.op_max) {
      const std::vector<int> items1e = o.merge_items.empty() ? std::vector<int>{64, 256, 1024} : o.merge_items;
      for (int sub : {32, 16, 8})
        for (int cf : {1, 2, 4, 8})
          for (int vec : {1, 2, 4}) {
            if (!merge_cols_ok(sub, cf, vec, N)) continue;
            for (int rpb : {1, 2, 4, 8, 16})
              for (int items : items1e) {
                KernelConfig c{true, cf, rpb, vec, true, false};
                c.sub = sub;
                c.merge = items;
                if (config_valid(c, N) && seen.insert(c.name()).second) b.run(ours(c), N, d_B, d_C, B, cr, hC.get());
              }
          }
    }
    // Follow-up 2: the fastest config with the other LDG setting.
    if (o.ldg_ablation && !o.lowp() && !o.op_max && !crc_times.empty()) {
      KernelConfig c = crc_times.front().second;
      c.ldg = !c.ldg;
      if (seen.insert(c.name()).second) b.run(ours(c), N, d_B, d_C, B, cr, hC.get());
    }
    cudaFree(d_B);
    cudaFree(d_C);
    if (b.d_Bh) cudaFree(b.d_Bh);
    if (b.d_Ch) cudaFree(b.d_Ch);
    b.d_Bh = b.d_Ch = nullptr;
  }

  if (b.d_flush) cudaFree(b.d_flush);
  if (b.d_valh) cudaFree(b.d_valh);
  cudaFree(b.d_rowptr);
  cudaFree(b.d_colind);
  cudaFree(b.d_val);
  cusparseDestroy(b.handle);
  mark_done(o.out, csv.rows(), b.wrong);
  std::fprintf(stderr, "== done: %d rows, %d wrong\n", csv.rows(), b.wrong);
  return 0;
}
