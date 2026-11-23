// Vendor baseline: cuSPARSE generic SpMM (cusparseSpMM), row-major B and C, fp32 (or fp16 data with
// fp32 compute for the half-precision comparison, I-18: A's values, B and C all in CUDA_R_16F, or CUDA_R_16BF for bf16, O5).
// The paper's csrmm2 was removed in CUDA 12. Row-major output also removes the transpose the
// paper had to discount. Each algorithm is set up separately; ALG3's preprocessing is timed apart
// from the multiply. Algorithms that reject the problem report CUSPARSE_STATUS_NOT_SUPPORTED.
// Column-major mode (G10, col_major = true): B and C are column-major, which is what a framework that
// stores features column-major hands to cuSPARSE. setup() transposes the bench's row-major B into an
// own Bc and times that as preprocess_ms; run() is the bare cusparseSpMM into an own Cc; to_row_major()
// transposes Cc back into the bench's row-major C for validation (never call it inside a timed region).
#pragma once
#include <string>
#include <cuda_runtime.h>
#include <cusparse.h>

namespace gespmm {

struct CusparseAlg {
  cusparseSpMMAlg_t alg;
  const char* name;
};

inline const CusparseAlg kCusparseAlgs[] = {
    {CUSPARSE_SPMM_ALG_DEFAULT, "cusparse_default"},
    {CUSPARSE_SPMM_CSR_ALG1, "cusparse_csr_alg1"},
    {CUSPARSE_SPMM_CSR_ALG2, "cusparse_csr_alg2"},
    {CUSPARSE_SPMM_CSR_ALG3, "cusparse_csr_alg3"},
};

// Row-major (R x Cn, ld Cn) -> column-major (ld R): dst[c * R + r] = src[r * Cn + c]. Grid-stride, 64-bit indices.
__global__ void transpose_rm_to_cm(const float* __restrict__ src, float* __restrict__ dst, int R, int Cn) {
  const long long total = (long long)R * Cn;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (long long)gridDim.x * blockDim.x) {
    const long long r = i / Cn, c = i % Cn;
    dst[c * R + r] = src[i];
  }
}

// Column-major (R x Cn, ld R) -> row-major (ld Cn): dst[r * Cn + c] = src[c * R + r].
__global__ void transpose_cm_to_rm(const float* __restrict__ src, float* __restrict__ dst, int R, int Cn) {
  const long long total = (long long)R * Cn;
  for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < total;
       i += (long long)gridDim.x * blockDim.x) {
    const long long r = i / Cn, c = i % Cn;
    dst[i] = src[c * R + r];
  }
}

class CusparseSpmm {
 public:
  explicit CusparseSpmm(cusparseHandle_t h) : h_(h) {}
  CusparseSpmm(const CusparseSpmm&) = delete;
  CusparseSpmm& operator=(const CusparseSpmm&) = delete;
  ~CusparseSpmm() { release(); }

  // Returns CUSPARSE_STATUS_SUCCESS when ready to run(). preprocess_ms is set for ALG3 (else 0).
  // A failed workspace allocation returns CUSPARSE_STATUS_ALLOC_FAILED.
  // col_major (fp32 only): B and C are the row-major buffers given; own column-major copies are used instead,
  // and preprocess_ms includes the B transpose.
  cusparseStatus_t setup(cusparseSpMMAlg_t alg, int M, int K, int N, int nnz, int* rowptr, int* colind,
                         void* val, void* B, void* C, float* preprocess_ms, cudaDataType data = CUDA_R_32F,
                         bool col_major = false) {
    release();
    alg_ = alg;
    *preprocess_ms = 0;
    cusparseStatus_t s;
    if (col_major) {
      if (data != CUDA_R_32F) return CUSPARSE_STATUS_NOT_SUPPORTED;
      col_ = true;
      M_ = M;
      N_ = N;
      Crm_ = static_cast<float*>(C);
      if (cudaMalloc(&Bc_, size_t(K) * N * sizeof(float)) != cudaSuccess ||
          cudaMalloc(&Cc_, size_t(M) * N * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        return CUSPARSE_STATUS_ALLOC_FAILED;
      }
      cudaEvent_t t0, t1;
      cudaEventCreate(&t0);
      cudaEventCreate(&t1);
      cudaEventRecord(t0);
      transpose_rm_to_cm<<<kTransposeBlocks, 256>>>(static_cast<const float*>(B), Bc_, K, N);
      cudaEventRecord(t1);
      cudaError_t e = cudaEventSynchronize(t1);
      cudaEventElapsedTime(preprocess_ms, t0, t1);
      cudaEventDestroy(t0);
      cudaEventDestroy(t1);
      if (e != cudaSuccess || cudaGetLastError() != cudaSuccess) return CUSPARSE_STATUS_EXECUTION_FAILED;
      B = Bc_;
      C = Cc_;
    }
    const int64_t ldb = col_major ? K : N, ldc = col_major ? M : N;
    const cusparseOrder_t ord = col_major ? CUSPARSE_ORDER_COL : CUSPARSE_ORDER_ROW;
    if ((s = cusparseCreateCsr(&A_, M, K, nnz, rowptr, colind, val, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                               CUSPARSE_INDEX_BASE_ZERO, data)) != CUSPARSE_STATUS_SUCCESS) return s;
    if ((s = cusparseCreateDnMat(&B_, K, N, ldb, B, data, ord)) != CUSPARSE_STATUS_SUCCESS) return s;
    if ((s = cusparseCreateDnMat(&C_, M, N, ldc, C, data, ord)) != CUSPARSE_STATUS_SUCCESS) return s;
    size_t bytes = 0;
    if ((s = cusparseSpMM_bufferSize(h_, kOp, kOp, &alpha_, A_, B_, &beta_, C_, CUDA_R_32F, alg_, &bytes)) !=
        CUSPARSE_STATUS_SUCCESS) return s;
    if (bytes > 0 && cudaMalloc(&buf_, bytes) != cudaSuccess) {
      cudaGetLastError();
      buf_ = nullptr;
      return CUSPARSE_STATUS_ALLOC_FAILED;
    }
    if (alg_ == CUSPARSE_SPMM_CSR_ALG3) {
      cudaEvent_t e0, e1;
      cudaEventCreate(&e0);
      cudaEventCreate(&e1);
      cudaEventRecord(e0);
      s = cusparseSpMM_preprocess(h_, kOp, kOp, &alpha_, A_, B_, &beta_, C_, CUDA_R_32F, alg_, buf_);
      cudaEventRecord(e1);
      cudaEventSynchronize(e1);
      float alg3_ms = 0;
      cudaEventElapsedTime(&alg3_ms, e0, e1);
      *preprocess_ms += alg3_ms;
      cudaEventDestroy(e0);
      cudaEventDestroy(e1);
      if (s != CUSPARSE_STATUS_SUCCESS) return s;
    }
    return CUSPARSE_STATUS_SUCCESS;
  }

  // Column-major setups: Cc -> the row-major C given to setup(). No-op otherwise. Not for timed regions.
  void to_row_major(cudaStream_t stream = 0) {
    if (!col_) return;
    transpose_cm_to_rm<<<kTransposeBlocks, 256, 0, stream>>>(Cc_, Crm_, M_, N_);
  }

  cusparseStatus_t run() {
    return cusparseSpMM(h_, kOp, kOp, &alpha_, A_, B_, &beta_, C_, CUDA_R_32F, alg_, buf_);
  }

 private:
  static constexpr cusparseOperation_t kOp = CUSPARSE_OPERATION_NON_TRANSPOSE;
  static constexpr int kTransposeBlocks = 4096;
  void release() {
    if (Bc_) cudaFree(Bc_);
    if (Cc_) cudaFree(Cc_);
    Bc_ = Cc_ = nullptr;
    Crm_ = nullptr;
    col_ = false;
    if (A_) cusparseDestroySpMat(A_);
    if (B_) cusparseDestroyDnMat(B_);
    if (C_) cusparseDestroyDnMat(C_);
    if (buf_) cudaFree(buf_);
    A_ = nullptr;
    B_ = C_ = nullptr;
    buf_ = nullptr;
  }
  cusparseHandle_t h_;
  cusparseSpMMAlg_t alg_ = CUSPARSE_SPMM_ALG_DEFAULT;
  cusparseSpMatDescr_t A_ = nullptr;
  cusparseDnMatDescr_t B_ = nullptr, C_ = nullptr;
  void* buf_ = nullptr;
  bool col_ = false;
  int M_ = 0, N_ = 0;
  float *Bc_ = nullptr, *Cc_ = nullptr, *Crm_ = nullptr;  // column-major mode: own B / C, and the row-major C target
  float alpha_ = 1.0f, beta_ = 0.0f;
};

}  // namespace gespmm
