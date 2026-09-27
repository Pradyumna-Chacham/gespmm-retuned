// ============================================================================================
// NOT OUR CODE. Original GE-SpMM kernels, reproduced verbatim as the paper baseline.
//
// Source:  https://github.com/hgyhungry/ge-spmm  (spmm_test.cu, commit f62f51169eb2)
// Authors: Guyue Huang, Guohao Dai, Yu Wang, Huazhong Yang (SC'20)
// License: MIT, Copyright (c) 2020 Guyue Huang (full text in the repository LICENSE)
//
//   spmm_test0  Algorithm 1: naive (one warp per row, one lane per column)
//   spmm_test1  Algorithm 2: Coalesced Row Caching (CRC)
//   spmm_test2  Algorithm 3: CRC + Coarse-grained Warp Merging, CF = 2
//   spmm_test3  CRC + CWM, CF = 4
//   spmm_test4  CRC + CWM, CF = 8
//   spmmWrapper launch configuration used by the paper (tile_row = rows per block, 8 in the paper)
//
// Everything between the BEGIN/END markers is byte-for-byte the upstream code, only wrapped in
// a namespace. Known limits of the original, handled OUTSIDE the verbatim block:
//   - offsets are 32-bit (colInd * N and row * N): wrong results once max(M, K) * N > 2^31,
//     so legacy_fits() refuses those sizes and the benchmark records status=skipped_overflow;
//   - no error checking; the caller checks cudaGetLastError().
// Our own implementation of Algorithms 1-3 lives in gespmm.cuh.
// ============================================================================================
#pragma once
#include <climits>
#include <cstdint>
#include <cuda_runtime.h>

namespace legacy {

// ---------------------------------------------------------------- BEGIN verbatim upstream code
template<typename T>
__global__ void spmm_test0(
    int A_nrows, int B_ncols,
    int* A_csrRowPtr, int* A_csrColInd, T* A_csrVal,
    T* B_dnVal, T* C_dnVal
)
{
    int rid = blockDim.y*blockIdx.x+threadIdx.y;
    if (rid<A_nrows) {
    int cid = (blockIdx.y<<5)+threadIdx.x;
    int lb = A_csrRowPtr[rid];
    int hb = A_csrRowPtr[(rid+1)];
    int offset = 0;
    T acc=0;
    if (blockIdx.y!=gridDim.y-1){
        for (int ptr = lb; ptr<hb; ptr++) {
            offset = A_csrColInd[ptr]*B_ncols+cid;
            acc += A_csrVal[ptr]*B_dnVal[offset];
        }
        C_dnVal[(rid*B_ncols+cid)] = acc;
    }
    else {
        for (int ptr = lb; ptr<hb; ptr++) {
            if (cid<B_ncols) {
            offset = A_csrColInd[ptr]*B_ncols+cid;}
            acc += A_csrVal[ptr]*B_dnVal[offset];
        }
        if (cid<B_ncols) {
        C_dnVal[(rid*B_ncols+cid)] = acc;}
    }
    }
}

template<typename T>
__global__ void spmm_test1(
    int A_nrows, int B_ncols,
    int* A_csrRowPtr, int* A_csrColInd, T* A_csrVal,
    T* B_dnVal, T* C_dnVal
)
{
    extern __shared__ int sh[];
    int *colInd_sh = sh;
    T *val_sh = (T *)&sh[(blockDim.y<<5)];
    int shmem_offset = (threadIdx.y<<5);
    int thread_idx = shmem_offset+threadIdx.x;

    int rid = blockDim.y*blockIdx.x+threadIdx.y;
    
    if (rid<A_nrows) {
        int cid = (blockIdx.y<<5)+threadIdx.x;
        int lb = A_csrRowPtr[rid];
        int hb = A_csrRowPtr[(rid+1)];
        int ptr = lb+threadIdx.x;
        int offset;
        T acc=0;

        if (blockIdx.y != gridDim.y-1) {
            for (int jj=lb; jj<hb; jj+=32) {
                if (ptr<hb) {
                    val_sh[thread_idx] = A_csrVal[ptr];
                    colInd_sh[thread_idx] = B_ncols*A_csrColInd[ptr];
                }
                __syncwarp();
                ptr += 32;

                for (int kk=0; kk<32&&jj+kk<hb; kk++) {
                    offset = colInd_sh[(shmem_offset+kk)] + cid;
                    acc += val_sh[(shmem_offset+kk)]*B_dnVal[offset];
                }
                __syncwarp();
            }
            C_dnVal[(rid*B_ncols+cid)] = acc;
        }
        else {
            for (int jj=lb; jj<hb; jj+=32) {
                if (ptr<hb) {
                    val_sh[thread_idx] = A_csrVal[ptr];
                    colInd_sh[thread_idx] = B_ncols*A_csrColInd[ptr];
                }
                __syncwarp();
                ptr += 32;

                for (int kk=0; kk<32&&jj+kk<hb; kk++) {
                    offset = colInd_sh[(shmem_offset+kk)] + cid;
                    if (cid<B_ncols) {
                    acc += val_sh[(shmem_offset+kk)]*B_dnVal[offset];
                    }
                }
                __syncwarp();
            }
            if (cid<B_ncols) {
            C_dnVal[(rid*B_ncols+cid)] = acc;
            }
        }
    }
}

template<typename T>
__global__ void spmm_test2(
    int A_nrows, int B_ncols,
    int* A_csrRowPtr, int* A_csrColInd, T* A_csrVal,
    T* B_dnVal, T* C_dnVal
)
{
    extern __shared__ int sh[];
    int *colInd_sh = sh;
    T *val_sh = (T *)&sh[(blockDim.y<<5)];
    int shmem_offset = (threadIdx.y<<5);
    int thread_idx = shmem_offset+threadIdx.x;

    int rid = blockDim.y*blockIdx.x+threadIdx.y;
    
    if (rid<A_nrows) {
        int cid = (blockIdx.y<<6)+threadIdx.x;
        int lb = A_csrRowPtr[rid];
        int hb = A_csrRowPtr[(rid+1)];
        int ptr = lb+threadIdx.x;
        int offset;
        T acc1=0, acc2=0, val;

        if (blockIdx.y != gridDim.y-1) {
            for (int jj=lb; jj<hb; jj+=32) {
                if (ptr<hb) {
                    val_sh[thread_idx] = A_csrVal[ptr];
                    colInd_sh[thread_idx] = B_ncols*A_csrColInd[ptr];
                }
                __syncwarp();
                ptr += 32;

                for (int kk=0; kk<32&&jj+kk<hb; kk++) {
                    offset = colInd_sh[(shmem_offset+kk)] + cid;
                    val = val_sh[(shmem_offset+kk)];
                    acc1 += val*B_dnVal[offset];
                    acc2 += val*B_dnVal[offset+32];
                }
                __syncwarp();
            }
            offset = rid*B_ncols+cid;
            C_dnVal[offset] = acc1;
            C_dnVal[offset+32] = acc2;
        }
        else {
            int nout = (B_ncols-cid+31)/32;
            for (int jj=lb; jj<hb; jj+=32) {
                if (ptr<hb) {
                    val_sh[thread_idx] = A_csrVal[ptr];
                    colInd_sh[thread_idx] = B_ncols*A_csrColInd[ptr];
                }
                __syncwarp();
                ptr += 32;

                for (int kk=0; kk<32&&jj+kk<hb; kk++) {
                    val = val_sh[(shmem_offset+kk)];
                    offset = colInd_sh[(shmem_offset+kk)] + cid;
                    if (nout>0) {
                    acc1 += val*B_dnVal[offset];
                    }
                    if (nout>1) {
                    acc2 += val*B_dnVal[offset+32];  
                    }
                }
                __syncwarp();
            }
            offset = rid*B_ncols+cid;
            if (nout>0) {
            C_dnVal[offset] = acc1;
            }
            if (nout>1) {
            C_dnVal[(offset+32)] = acc2;
            }
        }
    }
}

template<typename T>
__global__ void spmm_test3(
    int A_nrows, int B_ncols,
    int* A_csrRowPtr, int* A_csrColInd, T* A_csrVal,
    T* B_dnVal, T* C_dnVal
)
{
    extern __shared__ int sh[];
    int *colInd_sh = sh;
    T *val_sh = (T *)&sh[(blockDim.y<<5)];
    int shmem_offset = (threadIdx.y<<5);
    int thread_idx = shmem_offset+threadIdx.x;

    int rid = blockDim.y*blockIdx.x+threadIdx.y;
    
    if (rid<A_nrows) {
        int cid = (blockIdx.y<<7)+threadIdx.x;
        int lb = A_csrRowPtr[rid];
        int hb = A_csrRowPtr[(rid+1)];
        int ptr = lb+threadIdx.x;
        int offset;
        T acc1=0, acc2=0, acc3=0, acc4=0, val;

        if (blockIdx.y != gridDim.y-1) {
            for (int jj=lb; jj<hb; jj+=32) {
                if (ptr<hb) {
                    val_sh[thread_idx] = A_csrVal[ptr];
                    colInd_sh[thread_idx] = B_ncols*A_csrColInd[ptr];
                }
                __syncwarp();
                ptr += 32;

                for (int kk=0; kk<32&&jj+kk<hb; kk++) {
                    offset = colInd_sh[(shmem_offset+kk)] + cid;
                    val = val_sh[(shmem_offset+kk)];
                    acc1 += val*B_dnVal[offset];
                    acc2 += val*B_dnVal[offset+32];
                    acc3 += val*B_dnVal[offset+64];
                    acc4 += val*B_dnVal[offset+96];
                }
                __syncwarp();
            }
            offset = rid*B_ncols+cid;
            C_dnVal[offset] = acc1;
            C_dnVal[offset+32] = acc2;
            C_dnVal[offset+64] = acc3;
            C_dnVal[offset+96] = acc4;
        }
        else {
            int nout = (B_ncols-cid+31)/32;
            for (int jj=lb; jj<hb; jj+=32) {
                if (ptr<hb) {
                    val_sh[thread_idx] = A_csrVal[ptr];
                    colInd_sh[thread_idx] = B_ncols*A_csrColInd[ptr];
                }
                __syncwarp();
                ptr += 32;

                for (int kk=0; kk<32&&jj+kk<hb; kk++) {
                    val = val_sh[(shmem_offset+kk)];
                    offset = colInd_sh[(shmem_offset+kk)] + cid;
                    if (nout>0) {
                    acc1 += val*B_dnVal[offset];
                    }
                    if (nout>1) {
                    acc2 += val*B_dnVal[offset+32];  
                    }
                    if (nout>2) {
                    acc3 += val*B_dnVal[offset+64];
                    }
                    if (nout>3) {
                    acc4 += val*B_dnVal[offset+96];  
                    }
                }
                __syncwarp();
            }
            offset = rid*B_ncols+cid;
            if (nout>0) {
            C_dnVal[offset] = acc1;
            }
            if (nout>1) {
            C_dnVal[(offset+32)] = acc2;
            }
            if (nout>2) {
            C_dnVal[(offset+64)] = acc3;
            }
            if (nout>3) {
            C_dnVal[(offset+96)] = acc4;
            }
        }
    }
}

template<typename T>
__global__ void spmm_test4(
    int A_nrows, int B_ncols,
    int* A_csrRowPtr, int* A_csrColInd, T* A_csrVal,
    T* B_dnVal, T* C_dnVal
)
{
    extern __shared__ int sh[];
    int *colInd_sh = sh;
    T *val_sh = (T *)&sh[(blockDim.y<<5)];
    int shmem_offset = (threadIdx.y<<5);
    int thread_idx = shmem_offset+threadIdx.x;

    int rid = blockDim.y*blockIdx.x+threadIdx.y;
    
    if (rid<A_nrows) {
        int cid = (blockIdx.y<<8)+threadIdx.x;
        int lb = A_csrRowPtr[rid];
        int hb = A_csrRowPtr[(rid+1)];
        int ptr = lb+threadIdx.x;
        int offset;
        T acc1=0, acc2=0, acc3=0, acc4=0, acc5=0,acc6=0,acc7=0,acc8=0,val;

        if (blockIdx.y != gridDim.y-1) {
            for (int jj=lb; jj<hb; jj+=32) {
                if (ptr<hb) {
                    val_sh[thread_idx] = A_csrVal[ptr];
                    colInd_sh[thread_idx] = B_ncols*A_csrColInd[ptr];
                }
                __syncwarp();
                ptr += 32;

                for (int kk=0; kk<32&&jj+kk<hb; kk++) {
                    offset = colInd_sh[(shmem_offset+kk)] + cid;
                    val = val_sh[(shmem_offset+kk)];
                    acc1 += val*B_dnVal[offset];
                    acc2 += val*B_dnVal[offset+32];
                    acc3 += val*B_dnVal[offset+64];
                    acc4 += val*B_dnVal[offset+96];
                    acc5 += val*B_dnVal[offset+128];
                    acc6 += val*B_dnVal[offset+160];
                    acc7 += val*B_dnVal[offset+192];
                    acc8 += val*B_dnVal[offset+224];
                }
                __syncwarp();
            }
            offset = rid*B_ncols+cid;
            C_dnVal[offset] = acc1;
            C_dnVal[offset+32] = acc2;
            C_dnVal[offset+64] = acc3;
            C_dnVal[offset+96] = acc4;
            C_dnVal[offset+128] = acc5;
            C_dnVal[offset+160] = acc6;
            C_dnVal[offset+192] = acc7;
            C_dnVal[offset+224] = acc8;
        }
        else {
            int nout = (B_ncols-cid+31)/32;
            for (int jj=lb; jj<hb; jj+=32) {
                if (ptr<hb) {
                    val_sh[thread_idx] = A_csrVal[ptr];
                    colInd_sh[thread_idx] = B_ncols*A_csrColInd[ptr];
                }
                __syncwarp();
                ptr += 32;

                for (int kk=0; kk<32&&jj+kk<hb; kk++) {
                    val = val_sh[(shmem_offset+kk)];
                    offset = colInd_sh[(shmem_offset+kk)] + cid;
                    if (nout>0) {
                    acc1 += val*B_dnVal[offset];
                    }
                    if (nout>1) {
                    acc2 += val*B_dnVal[offset+32];  
                    }
                    if (nout>2) {
                    acc3 += val*B_dnVal[offset+64];
                    }
                    if (nout>3) {
                    acc4 += val*B_dnVal[offset+96];  
                    }
                    if (nout>4) {
                        acc5 += val*B_dnVal[offset+128];  
                    }
                    if (nout>5) {
                        acc6 += val*B_dnVal[offset+160];  
                    }
                    if (nout>6) {
                        acc7 += val*B_dnVal[offset+192];  
                    }
                    if (nout>7) {
                        acc8 += val*B_dnVal[offset+224];  
                    }
                }
                __syncwarp();
            }
            offset = rid*B_ncols+cid;
            if (nout>0) {
            C_dnVal[offset] = acc1;
            }
            if (nout>1) {
            C_dnVal[(offset+32)] = acc2;
            }
            if (nout>2) {
            C_dnVal[(offset+64)] = acc3;
            }
            if (nout>3) {
            C_dnVal[(offset+96)] = acc4;
            }
            if (nout>4) {
                C_dnVal[(offset+128)] = acc5;
            }
            if (nout>5) {
                C_dnVal[(offset+160)] = acc6;
            }
            if (nout>6) {
                C_dnVal[(offset+192)] = acc7;
            }
            if (nout>7) {
                C_dnVal[(offset+224)] = acc8;
            }
        }
    }
}

void spmmWrapper(int method, int tile_row, int A_nrows, int B_ncols, int *A_rowPtr, int *A_colInd, float *A_val, float *B, float *C) {
    switch(method) {
        case 0:
        if (B_ncols>32) {
            spmm_test0<float><<<dim3((A_nrows+tile_row-1)/tile_row, (B_ncols+31)/32, 1), dim3(32, tile_row, 1),0,0>>>(
                A_nrows, B_ncols, A_rowPtr, A_colInd, A_val, B, C
            );
        }
        else {
            spmm_test0<float><<<dim3((A_nrows+tile_row-1)/tile_row, 1, 1), dim3(B_ncols, tile_row, 1),0,0>>>(
                A_nrows, B_ncols, A_rowPtr, A_colInd, A_val, B, C
            );
        }
        break;
        case 1:
        spmm_test1<float><<<dim3((A_nrows+tile_row-1)/tile_row, (B_ncols+31)/32, 1), dim3(32, tile_row, 1), 32*tile_row*(sizeof(int)+sizeof(float)),0>>> (
            A_nrows, B_ncols, A_rowPtr, A_colInd, A_val, B, C
        );
        break;
        case 2:
        spmm_test2<float><<<dim3((A_nrows+tile_row-1)/tile_row, (B_ncols+63)/64, 1), dim3(32, tile_row, 1), 32*tile_row*(sizeof(int)+sizeof(float)),0>>> (
            A_nrows, B_ncols, A_rowPtr, A_colInd, A_val, B, C
        );
        break;
        case 3:
        spmm_test3<float><<<dim3((A_nrows+tile_row-1)/tile_row, (B_ncols+127)/128, 1), dim3(32, tile_row, 1), 32*tile_row*(sizeof(int)+sizeof(float)),0>>> (
            A_nrows, B_ncols, A_rowPtr, A_colInd, A_val, B, C
        );
        break;
        case 4:
        spmm_test4<float><<<dim3((A_nrows+tile_row-1)/tile_row, (B_ncols+255)/256, 1), dim3(32, tile_row, 1), 32*tile_row*(sizeof(int)+sizeof(float)),0>>> (
            A_nrows, B_ncols, A_rowPtr, A_colInd, A_val, B, C
        );
        break;

    }
}
// ---------------------------------------------------------------- END verbatim upstream code

// Paper configuration: method 0..4 -> spmm_test0..4, tile_row = 8.
constexpr int kPaperTileRow = 8;
constexpr int kMethodCF[5] = {1, 1, 2, 4, 8};
constexpr bool kMethodCRC[5] = {false, true, true, true, true};

// The original kernels index with 32-bit ints; refuse sizes where that overflows.
inline bool legacy_fits(int M, int K, int N) {
  int64_t rows = M > K ? M : K;
  return rows * int64_t(N) <= int64_t(INT_MAX);
}

}  // namespace legacy
