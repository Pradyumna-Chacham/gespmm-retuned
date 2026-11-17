// Why is our CRC kernel faster than the authors' at the same configuration (CF, RPB = 8, plain loads)?
// D-181: X6's counters show identical memory traffic, occupancy and instruction counts, but twice the
// long-scoreboard stall per issued instruction in the authors' kernel. The SASS shows their inner loop is
// not unrolled (one B load in flight per warp), while ours is unrolled by 8.
//
// This tool isolates the source-level cause by editing ONE thing at a time in a copy of the authors'
// kernel (legacy_kernels.cuh stays verbatim) and timing every variant on the same inputs:
//   L<cf>          the authors' spmm_test1 / spmm_test2, verbatim (legacy_kernels.cuh)
//   L<cf>_trip     same, but the inner loop bound `kk<32 && jj+kk<hb` becomes `kk < min(32, hb-jj)`
//   L<cf>_restrict same, but the pointer parameters are `const T* __restrict__` (loop unchanged)
//   L2_trip_full   + the fast path is taken whenever the 64-column block is inside N (ours: `full`), not only
//                  for blocks other than the last
//   L2_trip_full_unswitch  + the guarded loop tests `nout` once per tile instead of once per nonzero
//   O<cf>          our crc<CF, 8, 1, LDG=false> (gespmm.cuh), the "paper configuration" of our kernel
// Output CSV: matrix,N,variant,ms_median,max_abs_diff_vs_O   (diff vs our kernel at the same CF)
//
//   nvcc -O3 -std=c++17 -arch=sm_120 -Iinclude -Igpu tools/legacy_ablation.cu -o build-arc/legacy_ablation
//   ./build-arc/legacy_ablation --manifest ~/gespmm-data/manifest.txt --matrices web-Google,cora --N 16,128,512
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <sstream>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#include "csr.hpp"
#include "gespmm.cuh"
#include "legacy_kernels.cuh"

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); std::exit(1); } } while (0)

namespace abl {

// TRIP: loop bound rewritten as a single trip count. The *_r kernels: const __restrict__ pointers.
// Otherwise the body is the authors' code (spmm_test1 / spmm_test2), character for character.
#define ABL_BODY1 \
  extern __shared__ int sh[]; \
  int* colInd_sh = sh; \
  float* val_sh = (float*)&sh[(blockDim.y << 5)]; \
  int shmem_offset = (threadIdx.y << 5); \
  int thread_idx = shmem_offset + threadIdx.x; \
  int rid = blockDim.y * blockIdx.x + threadIdx.y; \
  if (rid < A_nrows) { \
    int cid = (blockIdx.y << 5) + threadIdx.x; \
    int lb = A_csrRowPtr[rid]; \
    int hb = A_csrRowPtr[(rid + 1)]; \
    int ptr = lb + threadIdx.x; \
    int offset; \
    float acc = 0; \
    if (blockIdx.y != gridDim.y - 1) { \
      for (int jj = lb; jj < hb; jj += 32) { \
        if (ptr < hb) { \
          val_sh[thread_idx] = A_csrVal[ptr]; \
          colInd_sh[thread_idx] = B_ncols * A_csrColInd[ptr]; \
        } \
        __syncwarp(); \
        ptr += 32; \
        const int cnt = TRIP ? min(32, hb - jj) : 32; \
        for (int kk = 0; TRIP ? kk < cnt : (kk < 32 && jj + kk < hb); kk++) { \
          offset = colInd_sh[(shmem_offset + kk)] + cid; \
          acc += val_sh[(shmem_offset + kk)] * B_dnVal[offset]; \
        } \
        __syncwarp(); \
      } \
      C_dnVal[(rid * B_ncols + cid)] = acc; \
    } else { \
      for (int jj = lb; jj < hb; jj += 32) { \
        if (ptr < hb) { \
          val_sh[thread_idx] = A_csrVal[ptr]; \
          colInd_sh[thread_idx] = B_ncols * A_csrColInd[ptr]; \
        } \
        __syncwarp(); \
        ptr += 32; \
        const int cnt = TRIP ? min(32, hb - jj) : 32; \
        for (int kk = 0; TRIP ? kk < cnt : (kk < 32 && jj + kk < hb); kk++) { \
          offset = colInd_sh[(shmem_offset + kk)] + cid; \
          if (cid < B_ncols) { \
            acc += val_sh[(shmem_offset + kk)] * B_dnVal[offset]; \
          } \
        } \
        __syncwarp(); \
      } \
      if (cid < B_ncols) { \
        C_dnVal[(rid * B_ncols + cid)] = acc; \
      } \
    } \
  }

#define ABL_BODY2 \
  extern __shared__ int sh[]; \
  int* colInd_sh = sh; \
  float* val_sh = (float*)&sh[(blockDim.y << 5)]; \
  int shmem_offset = (threadIdx.y << 5); \
  int thread_idx = shmem_offset + threadIdx.x; \
  int rid = blockDim.y * blockIdx.x + threadIdx.y; \
  if (rid < A_nrows) { \
    int cid = (blockIdx.y << 6) + threadIdx.x; \
    int lb = A_csrRowPtr[rid]; \
    int hb = A_csrRowPtr[(rid + 1)]; \
    int ptr = lb + threadIdx.x; \
    int offset; \
    float acc1 = 0, acc2 = 0, val; \
    if (FULL ? (int(blockIdx.y) + 1) * 64 <= B_ncols : blockIdx.y != gridDim.y - 1) { \
      for (int jj = lb; jj < hb; jj += 32) { \
        if (ptr < hb) { \
          val_sh[thread_idx] = A_csrVal[ptr]; \
          colInd_sh[thread_idx] = B_ncols * A_csrColInd[ptr]; \
        } \
        __syncwarp(); \
        ptr += 32; \
        const int cnt = TRIP ? min(32, hb - jj) : 32; \
        for (int kk = 0; TRIP ? kk < cnt : (kk < 32 && jj + kk < hb); kk++) { \
          offset = colInd_sh[(shmem_offset + kk)] + cid; \
          val = val_sh[(shmem_offset + kk)]; \
          acc1 += val * B_dnVal[offset]; \
          acc2 += val * B_dnVal[offset + 32]; \
        } \
        __syncwarp(); \
      } \
      offset = rid * B_ncols + cid; \
      C_dnVal[offset] = acc1; \
      C_dnVal[offset + 32] = acc2; \
    } else { \
      int nout = (B_ncols - cid + 31) / 32; \
      for (int jj = lb; jj < hb; jj += 32) { \
        if (ptr < hb) { \
          val_sh[thread_idx] = A_csrVal[ptr]; \
          colInd_sh[thread_idx] = B_ncols * A_csrColInd[ptr]; \
        } \
        __syncwarp(); \
        ptr += 32; \
        const int cnt = TRIP ? min(32, hb - jj) : 32; \
        if (UNSW && nout > 1) { \
          for (int kk = 0; kk < cnt; kk++) { \
            val = val_sh[(shmem_offset + kk)]; \
            offset = colInd_sh[(shmem_offset + kk)] + cid; \
            acc1 += val * B_dnVal[offset]; \
            acc2 += val * B_dnVal[offset + 32]; \
          } \
        } else if (UNSW && nout > 0) { \
          for (int kk = 0; kk < cnt; kk++) { \
            offset = colInd_sh[(shmem_offset + kk)] + cid; \
            acc1 += val_sh[(shmem_offset + kk)] * B_dnVal[offset]; \
          } \
        } else if (!UNSW) { \
        for (int kk = 0; TRIP ? kk < cnt : (kk < 32 && jj + kk < hb); kk++) { \
          val = val_sh[(shmem_offset + kk)]; \
          offset = colInd_sh[(shmem_offset + kk)] + cid; \
          if (nout > 0) { \
            acc1 += val * B_dnVal[offset]; \
          } \
          if (nout > 1) { \
            acc2 += val * B_dnVal[offset + 32]; \
          } \
        } \
        } \
        __syncwarp(); \
      } \
      offset = rid * B_ncols + cid; \
      if (nout > 0) { \
        C_dnVal[offset] = acc1; \
      } \
      if (nout > 1) { \
        C_dnVal[(offset + 32)] = acc2; \
      } \
    } \
  }

template <bool TRIP> __global__ void test1(int A_nrows, int B_ncols, int* A_csrRowPtr, int* A_csrColInd, float* A_csrVal, float* B_dnVal, float* C_dnVal) { ABL_BODY1 }
template <bool TRIP> __global__ void test1_r(int A_nrows, int B_ncols, const int* __restrict__ A_csrRowPtr, const int* __restrict__ A_csrColInd,
                       const float* __restrict__ A_csrVal, const float* __restrict__ B_dnVal, float* __restrict__ C_dnVal) { ABL_BODY1 }
template <bool TRIP, bool FULL = false, bool UNSW = false> __global__ void test2(int A_nrows, int B_ncols, int* A_csrRowPtr, int* A_csrColInd, float* A_csrVal, float* B_dnVal, float* C_dnVal) { ABL_BODY2 }
template <bool TRIP, bool FULL = false, bool UNSW = false> __global__ void test2_r(int A_nrows, int B_ncols, const int* __restrict__ A_csrRowPtr, const int* __restrict__ A_csrColInd,
                       const float* __restrict__ A_csrVal, const float* __restrict__ B_dnVal, float* __restrict__ C_dnVal) { ABL_BODY2 }

}  // namespace abl

static std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> out;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, ',');) if (!t.empty()) out.push_back(t);
  return out;
}

int main(int argc, char** argv) {
  std::string manifest, mats = "web-Google", ns = "16,128,512";
  int reps = 20;
  for (int i = 1; i + 1 < argc; i += 2) {
    std::string a = argv[i];
    if (a == "--manifest") manifest = argv[i + 1];
    else if (a == "--matrices") mats = argv[i + 1];
    else if (a == "--N") ns = argv[i + 1];
    else if (a == "--reps") reps = std::atoi(argv[i + 1]);
  }
  std::vector<std::string> paths;
  {
    std::ifstream f(manifest);
    for (std::string l; std::getline(f, l);) paths.push_back(l);
  }
  std::printf("matrix,N,variant,ms_median,max_abs_diff_vs_O\n");
  constexpr int RPB = legacy::kPaperTileRow;  // 8
  for (const auto& name : split(mats)) {
    std::string path;
    for (const auto& p : paths)
      if (p.size() > name.size() + 7 && p.compare(p.size() - name.size() - 7, std::string::npos, name + ".csrbin") == 0 &&
          p[p.size() - name.size() - 8] == '/') path = p;
    if (path.empty()) { std::fprintf(stderr, "skip %s: not in manifest\n", name.c_str()); continue; }
    gespmm::Csr A = gespmm::load_csrbin(path);
    if (A.val.size() != size_t(A.nnz)) gespmm::assign_random_values(A);
    const int M = A.M;
    int *d_rp, *d_ci; float* d_v;
    CK(cudaMalloc(&d_rp, sizeof(int) * (A.M + 1)));
    CK(cudaMalloc(&d_ci, sizeof(int) * A.nnz));
    CK(cudaMalloc(&d_v, sizeof(float) * A.nnz));
    CK(cudaMemcpy(d_rp, A.rowptr.data(), sizeof(int) * (A.M + 1), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ci, A.colind.data(), sizeof(int) * A.nnz, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_v, A.val.data(), sizeof(float) * A.nnz, cudaMemcpyHostToDevice));
    for (const auto& nstr : split(ns)) {
      const int N = std::stoi(nstr);
      if (!legacy::legacy_fits(A.M, A.K, N)) { std::fprintf(stderr, "skip %s N=%d: legacy overflow\n", name.c_str(), N); continue; }
      std::vector<float> hB(size_t(A.K) * N);
      uint64_t s = 12345;
      for (auto& x : hB) { s = s * 6364136223846793005ull + 1442695040888963407ull; x = float((s >> 40) & 0xffff) / 65536.0f - 0.5f; }
      float *d_B, *d_C;
      const size_t cbytes = sizeof(float) * size_t(A.M) * N;
      CK(cudaMalloc(&d_B, sizeof(float) * hB.size()));
      CK(cudaMalloc(&d_C, cbytes));
      CK(cudaMemcpy(d_B, hB.data(), sizeof(float) * hB.size(), cudaMemcpyHostToDevice));
      const size_t shm = 32 * RPB * (sizeof(int) + sizeof(float));
      const dim3 blk(32, RPB);
      const unsigned gx = (A.M + RPB - 1) / RPB;
      using L = void (*)(int, int, int*, int*, float*, float*, float*);
      struct V { std::string name; int cf; std::function<void()> run; };
      std::vector<V> vs;
#define LEG(cf, K) [=] { K<<<dim3(gx, (N + 32 * (cf) - 1) / (32 * (cf))), blk, shm>>>(M, N, d_rp, d_ci, d_v, d_B, d_C); }
      vs.push_back({"O1", 1, [=] { gespmm::kernels::crc<1, RPB, 1, false><<<dim3(gx, (N + 31) / 32), blk>>>(M, N, d_rp, d_ci, d_v, d_B, d_C, nullptr); }});
      vs.push_back({"L1", 1, LEG(1, legacy::spmm_test1<float>)});
      vs.push_back({"L1_trip", 1, LEG(1, abl::test1<true>)});
      vs.push_back({"L1_restrict", 1, LEG(1, abl::test1_r<false>)});
      vs.push_back({"L1_trip_restrict", 1, LEG(1, abl::test1_r<true>)});
      vs.push_back({"O2", 2, [=] { gespmm::kernels::crc<2, RPB, 1, false><<<dim3(gx, (N + 63) / 64), blk>>>(M, N, d_rp, d_ci, d_v, d_B, d_C, nullptr); }});
      vs.push_back({"L2", 2, LEG(2, legacy::spmm_test2<float>)});
      vs.push_back({"L2_trip", 2, LEG(2, abl::test2<true>)});
      vs.push_back({"L2_restrict", 2, LEG(2, abl::test2_r<false>)});
      vs.push_back({"L2_trip_restrict", 2, LEG(2, abl::test2_r<true>)});
#define T2F abl::test2<true, true, false>
#define T2FU abl::test2<true, true, true>
      vs.push_back({"L2_trip_full", 2, LEG(2, T2F)});
      vs.push_back({"L2_trip_full_unswitch", 2, LEG(2, T2FU)});
      std::vector<float> ref, out(size_t(A.M) * N);
      cudaEvent_t e0, e1;
      CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
      for (auto& v : vs) {
        CK(cudaMemset(d_C, 0, cbytes));
        v.run();
        CK(cudaGetLastError());
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(out.data(), d_C, cbytes, cudaMemcpyDeviceToHost));
        if (v.name[0] == 'O') ref = out;
        double diff = 0;
        for (size_t i = 0; i < out.size(); ++i) diff = std::max(diff, double(std::fabs(out[i] - ref[i])));
        for (int w = 0; w < 3; ++w) v.run();
        std::vector<float> ts;
        for (int r = 0; r < reps; ++r) {
          CK(cudaEventRecord(e0)); v.run(); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
          float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); ts.push_back(ms);
        }
        std::nth_element(ts.begin(), ts.begin() + ts.size() / 2, ts.end());
        std::printf("%s,%d,%s,%.5f,%.3g\n", name.c_str(), N, v.name.c_str(), ts[ts.size() / 2], diff);
        std::fflush(stdout);
      }
      CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
      CK(cudaFree(d_B)); CK(cudaFree(d_C));
    }
    CK(cudaFree(d_rp)); CK(cudaFree(d_ci)); CK(cudaFree(d_v));
  }
  return 0;
}
