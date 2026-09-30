// Vendor baseline: cuSPARSE generic SpMM (cusparseSpMM), row-major B and C, fp32 (or fp16 data with
// fp32 compute for the half-precision comparison, I-18: A's values, B and C all in CUDA_R_16F).
// The paper's csrmm2 was removed in CUDA 12. Row-major output also removes the transpose the
// paper had to discount. Each algorithm is set up separately; ALG3's preprocessing is timed apart
// from the multiply. Algorithms that reject the problem report CUSPARSE_STATUS_NOT_SUPPORTED.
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

class CusparseSpmm {
 public:
  explicit CusparseSpmm(cusparseHandle_t h) : h_(h) {}
  CusparseSpmm(const CusparseSpmm&) = delete;
  CusparseSpmm& operator=(const CusparseSpmm&) = delete;
  ~CusparseSpmm() { release(); }

  // Returns CUSPARSE_STATUS_SUCCESS when ready to run(). preprocess_ms is set for ALG3 (else 0).
  // A failed workspace allocation returns CUSPARSE_STATUS_ALLOC_FAILED.
  cusparseStatus_t setup(cusparseSpMMAlg_t alg, int M, int K, int N, int nnz, int* rowptr, int* colind,
                         void* val, void* B, void* C, float* preprocess_ms, cudaDataType data = CUDA_R_32F) {
    release();
    alg_ = alg;
    *preprocess_ms = 0;
    cusparseStatus_t s;
    if ((s = cusparseCreateCsr(&A_, M, K, nnz, rowptr, colind, val, CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                               CUSPARSE_INDEX_BASE_ZERO, data)) != CUSPARSE_STATUS_SUCCESS) return s;
    if ((s = cusparseCreateDnMat(&B_, K, N, N, B, data, CUSPARSE_ORDER_ROW)) != CUSPARSE_STATUS_SUCCESS) return s;
    if ((s = cusparseCreateDnMat(&C_, M, N, N, C, data, CUSPARSE_ORDER_ROW)) != CUSPARSE_STATUS_SUCCESS) return s;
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
      cudaEventElapsedTime(preprocess_ms, e0, e1);
      cudaEventDestroy(e0);
      cudaEventDestroy(e1);
      if (s != CUSPARSE_STATUS_SUCCESS) return s;
    }
    return CUSPARSE_STATUS_SUCCESS;
  }

  cusparseStatus_t run() {
    return cusparseSpMM(h_, kOp, kOp, &alpha_, A_, B_, &beta_, C_, CUDA_R_32F, alg_, buf_);
  }

 private:
  static constexpr cusparseOperation_t kOp = CUSPARSE_OPERATION_NON_TRANSPOSE;
  void release() {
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
  float alpha_ = 1.0f, beta_ = 0.0f;
};

}  // namespace gespmm
