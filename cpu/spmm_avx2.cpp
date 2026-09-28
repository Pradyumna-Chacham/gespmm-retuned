// Vectorisation flavour "avx2" of the CPU kernels; flags are set per file in CMakeLists.txt.
#define GESPMM_CPU_NS avx2
#include "spmm_kernels.inc"
