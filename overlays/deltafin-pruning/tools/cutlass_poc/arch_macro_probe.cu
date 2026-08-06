// Preprocessor-only CUDA architecture evidence. No kernel, no GPU execution.
#if !defined(__CUDA_ARCH__)
#define DELTAFIN_CUDA_ARCH_VALUE -1
#else
#define DELTAFIN_CUDA_ARCH_VALUE __CUDA_ARCH__
#endif

#if !defined(__CUDA_ARCH_SPECIFIC__)
#define DELTAFIN_CUDA_ARCH_SPECIFIC_VALUE -1
#else
#define DELTAFIN_CUDA_ARCH_SPECIFIC_VALUE __CUDA_ARCH_SPECIFIC__
#endif

#if !defined(__CUDA_ARCH_FAMILY_SPECIFIC__)
#define DELTAFIN_CUDA_ARCH_FAMILY_VALUE -1
#else
#define DELTAFIN_CUDA_ARCH_FAMILY_VALUE __CUDA_ARCH_FAMILY_SPECIFIC__
#endif

int deltafin_cuda_arch_value = DELTAFIN_CUDA_ARCH_VALUE;
int deltafin_cuda_arch_specific_value = DELTAFIN_CUDA_ARCH_SPECIFIC_VALUE;
int deltafin_cuda_arch_family_value = DELTAFIN_CUDA_ARCH_FAMILY_VALUE;
