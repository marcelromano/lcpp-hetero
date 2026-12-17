#include "verify-reduce.cuh"
#ifdef GGML_EXP_COLA
#include "cola-q8.cuh"
#endif
#include "mmvq.cuh"
#include "mmvq-ilrows.h"
#include "quantize.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "mmvq-ring.cuh"
#endif

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>

// only enabled on DGX Spark, where it is a gain on every type below. On the higher-bandwidth parts the kernel
// has little exposed latency left to hide and the extra requests cost more than they save.
// For perf data, see https://github.com/ggml-org/llama.cpp/pull/26705#issuecomment-5569335031
#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
// returns true only for those quants that benefit from prefetch and false otherwise
static constexpr __host__ __device__ bool mmvq_should_prefetch(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
            return true;
        default:
            return false;
    }
}
#endif

typedef float (*vec_dot_q_cuda_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_q_cuda_t get_vec_dot_q_cuda(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return vec_dot_q1_0_q8_1;
        case GGML_TYPE_Q2_0:    return vec_dot_q2_0_q8_1;
        case GGML_TYPE_Q4_0:    return vec_dot_q4_0_q8_1;
        case GGML_TYPE_Q4_1:    return vec_dot_q4_1_q8_1;
        case GGML_TYPE_Q5_0:    return vec_dot_q5_0_q8_1;
        case GGML_TYPE_Q5_1:    return vec_dot_q5_1_q8_1;
        case GGML_TYPE_Q8_0:    return vec_dot_q8_0_q8_1;
        case GGML_TYPE_MXFP4:   return vec_dot_mxfp4_q8_1;
        case GGML_TYPE_NVFP4:   return vec_dot_nvfp4_q8_1;
        case GGML_TYPE_Q2_K:    return vec_dot_q2_K_q8_1;
        case GGML_TYPE_Q3_K:    return vec_dot_q3_K_q8_1;
        case GGML_TYPE_Q4_K:    return vec_dot_q4_K_q8_1;
        case GGML_TYPE_Q5_K:    return vec_dot_q5_K_q8_1;
        case GGML_TYPE_Q6_K:    return vec_dot_q6_K_q8_1;
        case GGML_TYPE_IQ2_XXS: return vec_dot_iq2_xxs_q8_1;
        case GGML_TYPE_IQ2_XS:  return vec_dot_iq2_xs_q8_1;
        case GGML_TYPE_IQ2_S:   return vec_dot_iq2_s_q8_1;
        case GGML_TYPE_IQ3_XXS: return vec_dot_iq3_xxs_q8_1;
        case GGML_TYPE_IQ1_S:   return vec_dot_iq1_s_q8_1;
        case GGML_TYPE_IQ1_M:   return vec_dot_iq1_m_q8_1;
        case GGML_TYPE_IQ4_NL:  return vec_dot_iq4_nl_q8_1;
        case GGML_TYPE_IQ4_XS:  return vec_dot_iq4_xs_q8_1;
        case GGML_TYPE_IQ3_S:   return vec_dot_iq3_s_q8_1;
        default:                return nullptr;
    }
}

static constexpr __host__ __device__ int get_vdr_mmvq(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return VDR_Q1_0_Q8_1_MMVQ;
        case GGML_TYPE_Q2_0:    return VDR_Q2_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_0:    return VDR_Q4_0_Q8_1_MMVQ;
        case GGML_TYPE_Q4_1:    return VDR_Q4_1_Q8_1_MMVQ;
        case GGML_TYPE_Q5_0:    return VDR_Q5_0_Q8_1_MMVQ;
        case GGML_TYPE_Q5_1:    return VDR_Q5_1_Q8_1_MMVQ;
        case GGML_TYPE_Q8_0:    return VDR_Q8_0_Q8_1_MMVQ;
        case GGML_TYPE_MXFP4:   return VDR_MXFP4_Q8_1_MMVQ;
        case GGML_TYPE_NVFP4:   return VDR_NVFP4_Q8_1_MMVQ;
        case GGML_TYPE_Q2_K:    return VDR_Q2_K_Q8_1_MMVQ;
        case GGML_TYPE_Q3_K:    return VDR_Q3_K_Q8_1_MMVQ;
        case GGML_TYPE_Q4_K:    return VDR_Q4_K_Q8_1_MMVQ;
        case GGML_TYPE_Q5_K:    return VDR_Q5_K_Q8_1_MMVQ;
        case GGML_TYPE_Q6_K:    return VDR_Q6_K_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XXS: return VDR_IQ2_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_XS:  return VDR_IQ2_XS_Q8_1_MMVQ;
        case GGML_TYPE_IQ2_S:   return VDR_IQ2_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_XXS: return VDR_IQ3_XXS_Q8_1_MMVQ;
        case GGML_TYPE_IQ3_S:   return VDR_IQ3_S_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_NL:  return VDR_IQ4_NL_Q8_1_MMVQ;
        case GGML_TYPE_IQ4_XS:  return VDR_IQ4_XS_Q8_1_MMVQ;
        default:                return 1;
    }
}

enum mmvq_parameter_table_id {
    MMVQ_PARAMETERS_GENERIC = 0,
    MMVQ_PARAMETERS_PASCAL_DP4A,
    MMVQ_PARAMETERS_TURING,
    MMVQ_PARAMETERS_GCN,
    MMVQ_PARAMETERS_RDNA1,
    MMVQ_PARAMETERS_RDNA2,
    MMVQ_PARAMETERS_RDNA3_0,
    MMVQ_PARAMETERS_RDNA4,
    MMVQ_PARAMETERS_GB10,
    MMVQ_PARAMETERS_ORIN,
    MMVQ_PARAMETERS_VEGA20
};

static constexpr __device__ mmvq_parameter_table_id get_device_table_id() {
#if defined(RDNA4)
    return MMVQ_PARAMETERS_RDNA4;
#elif defined(RDNA3_0)
    return MMVQ_PARAMETERS_RDNA3_0;
#elif defined(RDNA1)
    return MMVQ_PARAMETERS_RDNA1;
#elif defined(RDNA2) || defined(RDNA3_5) || defined(RDNA4_M)
    return MMVQ_PARAMETERS_RDNA2;
#elif defined(__gfx906__) && defined(GGML_USE_HIP)
    return MMVQ_PARAMETERS_VEGA20;
#elif defined(GCN) || defined(CDNA)
    return MMVQ_PARAMETERS_GCN;
#elif __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA && __CUDA_ARCH__ < GGML_CUDA_CC_AMPERE
    return MMVQ_PARAMETERS_TURING;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_GB10
    return MMVQ_PARAMETERS_GB10;
#elif __CUDA_ARCH__ == GGML_CUDA_CC_ORIN
    return MMVQ_PARAMETERS_ORIN;
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_DP4A && __CUDA_ARCH__ < GGML_CUDA_CC_VOLTA
    return MMVQ_PARAMETERS_PASCAL_DP4A;
#else
    return MMVQ_PARAMETERS_GENERIC;
#endif
}

static __host__ mmvq_parameter_table_id get_device_table_id(int cc) {
    if (GGML_CUDA_CC_IS_RDNA4(cc)) {
        return MMVQ_PARAMETERS_RDNA4;
    }
    if (GGML_CUDA_CC_IS_RDNA3_0(cc)) {
        return MMVQ_PARAMETERS_RDNA3_0;
    }
    if (GGML_CUDA_CC_IS_RDNA1(cc)) {
        return MMVQ_PARAMETERS_RDNA1;
    }
    if (GGML_CUDA_CC_IS_RDNA2(cc) || GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
        return MMVQ_PARAMETERS_RDNA2;
    }
    if (cc == GGML_CUDA_CC_VEGA20) {
        return MMVQ_PARAMETERS_VEGA20;
    }
    if (GGML_CUDA_CC_IS_GCN(cc) || GGML_CUDA_CC_IS_CDNA(cc)) {
        return MMVQ_PARAMETERS_GCN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_VOLTA && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE) {
        return MMVQ_PARAMETERS_TURING;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return MMVQ_PARAMETERS_GB10;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN) {
        return MMVQ_PARAMETERS_ORIN;
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_DP4A && ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_VOLTA) {
        return MMVQ_PARAMETERS_PASCAL_DP4A;
    }
    return MMVQ_PARAMETERS_GENERIC;
}

// Per-architecture maximum batch size for which MMVQ should be used for MUL_MAT_ID.
// Returns a value <= MMVQ_MAX_BATCH_SIZE. Default is MMVQ_MAX_BATCH_SIZE.
// Check https://github.com/ggml-org/llama.cpp/pull/20905#issuecomment-4145835627 for details

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_pascal_older(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 4;
        case GGML_TYPE_NVFP4:   return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 6;
        case GGML_TYPE_Q4_1:    return 6;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_0:    return 6;
        case GGML_TYPE_Q5_1:    return 6;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_turing_plus(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 7;
        case GGML_TYPE_IQ3_S:   return 6;
        case GGML_TYPE_IQ3_XXS: return 7;
        case GGML_TYPE_MXFP4:   return 7;
        case GGML_TYPE_NVFP4:   return 8;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_gcn(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 5;
        case GGML_TYPE_IQ1_M:   return 5;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 4;
        case GGML_TYPE_Q2_K:    return 4;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 5;
        case GGML_TYPE_Q4_1:    return 5;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        case GGML_TYPE_Q8_0:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_cdna(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 5;
        case GGML_TYPE_IQ2_XS:  return 5;
        case GGML_TYPE_IQ2_XXS: return 5;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna1_rdna2(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_Q2_K:    return 7;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_K:    return 5;
        case GGML_TYPE_Q5_K:    return 6;
        case GGML_TYPE_Q6_K:    return 5;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna3(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 6;
        case GGML_TYPE_IQ1_M:   return 6;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 6;
        case GGML_TYPE_IQ4_XS:  return 6;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_K:    return 4;
        case GGML_TYPE_Q6_K:    return 4;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

static constexpr __host__ __device__ int get_mmvq_mmid_max_batch_rdna4(ggml_type type) {
    switch (type) {
        case GGML_TYPE_IQ1_S:   return 7;
        case GGML_TYPE_IQ1_M:   return 7;
        case GGML_TYPE_IQ2_S:   return 4;
        case GGML_TYPE_IQ2_XS:  return 4;
        case GGML_TYPE_IQ2_XXS: return 4;
        case GGML_TYPE_IQ3_S:   return 4;
        case GGML_TYPE_IQ3_XXS: return 4;
        case GGML_TYPE_IQ4_NL:  return 7;
        case GGML_TYPE_IQ4_XS:  return 5;
        case GGML_TYPE_MXFP4:   return 5;
        case GGML_TYPE_NVFP4:   return 5;
        case GGML_TYPE_Q3_K:    return 4;
        case GGML_TYPE_Q4_0:    return 7;
        case GGML_TYPE_Q4_1:    return 7;
        case GGML_TYPE_Q4_K:    return 4;
        case GGML_TYPE_Q5_0:    return 7;
        case GGML_TYPE_Q5_1:    return 7;
        case GGML_TYPE_Q5_K:    return 5;
        case GGML_TYPE_Q6_K:    return 5;
        case GGML_TYPE_Q8_0:    return 7;
        default:                return MMVQ_MAX_BATCH_SIZE;
    }
}

// Host function: returns the max batch size for the current arch+type at runtime.
int get_mmvq_mmid_max_batch(ggml_type type, int cc) {
    // NVIDIA: P100, Volta, Ada Lovelace, and Blackwell always use MMVQ for MUL_MAT_ID.
    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        cc = ggml_cuda_highest_compiled_arch(cc);
        if (cc == GGML_CUDA_CC_PASCAL || cc == GGML_CUDA_CC_VOLTA || cc >= GGML_CUDA_CC_ADA_LOVELACE) {
            return MMVQ_MAX_BATCH_SIZE;
        }
        if (cc >= GGML_CUDA_CC_TURING) {
            return get_mmvq_mmid_max_batch_turing_plus(type);
        }
        return get_mmvq_mmid_max_batch_pascal_older(type);
    }

    // AMD
    if (GGML_CUDA_CC_IS_AMD(cc)) {
        if (GGML_CUDA_CC_IS_RDNA4(cc)) {
            return get_mmvq_mmid_max_batch_rdna4(type);
        }
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            return get_mmvq_mmid_max_batch_rdna3(type);
        }
        if (GGML_CUDA_CC_IS_RDNA1(cc) || GGML_CUDA_CC_IS_RDNA2(cc)) {
            return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
        }
        if (GGML_CUDA_CC_IS_CDNA(cc)) {
            return get_mmvq_mmid_max_batch_cdna(type);
        }
        if (GGML_CUDA_CC_IS_GCN(cc)) {
            return get_mmvq_mmid_max_batch_gcn(type);
        }
    }
    return MMVQ_MAX_BATCH_SIZE;
}

bool ggml_cuda_should_use_mmvq(enum ggml_type type, int cc, int64_t ne11) {
    if (!ggml_is_quantized(type)) {
        return false;
    }
    // k-quants cost more to decode and mvq redoes that per column, so MMQ wins sooner.
    // Only list quant-types MMQ supports, others would fall back to cuBLAS.
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ADA_LOVELACE) {
        switch (type) { // tuned on RTX 4090
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_BLACKWELL) {
        switch (type) { // tuned on RTX 5090
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_GB10) {
        switch (type) { // tuned on DGX Spark GB10
            case GGML_TYPE_Q2_K:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_ORIN) {
        switch (type) { // tuned for Jetson Orin
            case GGML_TYPE_Q2_K:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
            case GGML_TYPE_Q6_K:
                return ne11 <= 1;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_NVIDIA(cc) && cc == GGML_CUDA_CC_VOLTA) {
        switch (type) {
            case GGML_TYPE_Q2_K:
                return ne11 <= 4;
            case GGML_TYPE_Q3_K:
                return ne11 <= 6;
            case GGML_TYPE_Q4_K:
                return ne11 <= 5;
            case GGML_TYPE_Q5_K:
                return ne11 <= 6;
            case GGML_TYPE_Q6_K:
                return ne11 <= 7;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_RDNA3_5(cc)) {
        switch (type) { // tuned on Radeon 8060S (gfx1151)
            case GGML_TYPE_Q8_0:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    if (GGML_CUDA_CC_IS_CDNA(cc)) {
        if (GGML_CUDA_CC_IS_CDNA1(cc)) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q5_1:
                    return ne11 <= 7;
                case GGML_TYPE_Q8_0:
                    return ne11 <= 6;
                case GGML_TYPE_Q2_K:
                    return ne11 <= 4;
                case GGML_TYPE_Q3_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q4_K:
                    return ne11 <= 2;
                case GGML_TYPE_Q5_K:
                    return ne11 <= 3;
                case GGML_TYPE_Q6_K:
                    return ne11 <= 4;
                case GGML_TYPE_IQ1_S:
                    return ne11 <= 5;
                case GGML_TYPE_IQ2_XXS:
                case GGML_TYPE_IQ3_S:
                case GGML_TYPE_IQ4_XS:
                    return ne11 <= 6;
                default:
                    return ne11 <= MMVQ_MAX_BATCH_SIZE;
            }
        }
        switch (type) { // tuned for CDNA2
            case GGML_TYPE_Q2_K:
                return ne11 <= 5;
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_Q5_K:
                return ne11 <= 3;
            case GGML_TYPE_Q6_K:
                return ne11 <= 5;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    // VEGA20 devices are the only devices with dense MMQ -> ggml_cuda_should_use_mmq()
    if (cc == GGML_CUDA_CC_VEGA20) {
        switch (type) { // tuned on MI50 (gfx906)
            case GGML_TYPE_Q4_K:
                return ne11 <= 7;
            case GGML_TYPE_NVFP4:
                return ne11 <= 6;
            default:
                return ne11 <= MMVQ_MAX_BATCH_SIZE;
        }
    }
    return ne11 <= MMVQ_MAX_BATCH_SIZE;
}

// Device constexpr: returns the max batch size for the current arch+type at compile time.
template <ggml_type type>
static constexpr __device__ int get_mmvq_mmid_max_batch_for_device() {
#if defined(RDNA4)
    return get_mmvq_mmid_max_batch_rdna4(type);
#elif defined(RDNA3) || defined(RDNA4_M)
    return get_mmvq_mmid_max_batch_rdna3(type);
#elif defined(RDNA2) || defined(RDNA1)
    return get_mmvq_mmid_max_batch_rdna1_rdna2(type);
#elif defined(CDNA)
    return get_mmvq_mmid_max_batch_cdna(type);
#elif defined(GCN)
    return get_mmvq_mmid_max_batch_gcn(type);
#elif !defined(GGML_USE_MUSA) && (__CUDA_ARCH__ == GGML_CUDA_CC_PASCAL || __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA || __CUDA_ARCH__ >= GGML_CUDA_CC_ADA_LOVELACE)
    return MMVQ_MAX_BATCH_SIZE;
#elif !defined(GGML_USE_MUSA) && __CUDA_ARCH__ >= GGML_CUDA_CC_TURING
    return get_mmvq_mmid_max_batch_turing_plus(type);
#else
    return get_mmvq_mmid_max_batch_pascal_older(type);
#endif
}

static constexpr __host__ __device__ int calc_nwarps(ggml_type type, int ncols_dst, mmvq_parameter_table_id table_id, bool small_k = false, bool halve_iters = false) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A) {
        // Pascal cc 6.1/6.2 decode is bandwidth-bound on small SMs: 2 warps beat 4 for single-token.
        if (table_id == MMVQ_PARAMETERS_PASCAL_DP4A && ncols_dst == 1) {
            return 2;
        }
        switch (ncols_dst) {
            case 1:
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    } else if (table_id == MMVQ_PARAMETERS_VEGA20) {
        return 1;
    } else if (table_id == MMVQ_PARAMETERS_GCN) {
        switch (ncols_dst) {
            case 1:
                return 2;
            case 2:
            case 3:
                return type == GGML_TYPE_Q3_K ? 1 : 2;
            case 4:
                return type == GGML_TYPE_Q6_K? 1 : 2;
            case 5:
            case 6:
            case 7:
            case 8:
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_RDNA4) {
        // nwarps=8 benefits types with simple vec_dot on RDNA4 (ncols_dst=1).
        // Types with complex vec_dot (Q3_K, IQ2_*, IQ3_*) regress due to register
        // pressure and lookup table contention at higher thread counts.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                case GGML_TYPE_IQ4_XS:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA3_0) {
        // RDNA3 (W7900): stricter whitelist than RDNA4.
        // Q2_K / Q5_K / IQ4_XS regress in full quant sweeps.
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                    return 8;
                case GGML_TYPE_Q6_K:
                    return 2;
                case GGML_TYPE_IQ4_NL:
                    return 8;
                default:
                    return 1;
            }
        }
        return 1;
    }
    if (table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                return 1;
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_TURING) {
        if (ncols_dst == 1) {
            switch (type) {
                case GGML_TYPE_Q2_K:
                case GGML_TYPE_Q3_K:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                    return 2;
                default:
                    return 4;
            }
        }
        switch (ncols_dst) {
            case 2:
            case 3:
            case 4:
                return 4;
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_GB10) {
        const int generic = calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
        // Only worth the wider block when it actually retires the K loop in half the trips (Observation)
        if (ncols_dst == 1 && !small_k && halve_iters) {
            switch (type) {
                case GGML_TYPE_Q4_0:
                case GGML_TYPE_Q4_1:
                case GGML_TYPE_Q5_0:
                case GGML_TYPE_Q5_1:
                case GGML_TYPE_Q8_0:
                case GGML_TYPE_Q4_K:
                case GGML_TYPE_Q5_K:
                case GGML_TYPE_Q6_K:
                case GGML_TYPE_IQ4_NL:
                    return 2 * generic;
                default:
                    break;
            }
        }
        return generic;
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        return calc_nwarps(type, ncols_dst, MMVQ_PARAMETERS_GENERIC);
    }
    return 1;
}

// Low bit types load few weight bytes per thread, a second row per block shares the q8_1 loads and adds memory parallelism.
static constexpr __host__ __device__ bool mmvq_two_rows_ncols1(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
            return true;
        default:
            return false;
    }
}

static constexpr __host__ __device__ int calc_rows_per_block(ggml_type type, int ncols_dst, int table_id, bool small_k = false, int nwarps = 1) {
    if (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_GCN || table_id == MMVQ_PARAMETERS_VEGA20 || table_id == MMVQ_PARAMETERS_TURING || table_id == MMVQ_PARAMETERS_GB10 || table_id == MMVQ_PARAMETERS_RDNA1) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                if (table_id == MMVQ_PARAMETERS_GB10) {
                    return type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ3_S ? 2 : 1;
                }
                return (table_id == MMVQ_PARAMETERS_GENERIC || table_id == MMVQ_PARAMETERS_PASCAL_DP4A || table_id == MMVQ_PARAMETERS_RDNA1) && mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    if (table_id == MMVQ_PARAMETERS_ORIN) {
        switch (ncols_dst) {
            case 1:
                if (small_k) {
                    return nwarps;
                }
                // One row per warp (more rows per block, more loads in flight) for these types, measured on Jetson Orin Nano.
                // Other types are faster in isolated mat-vec too, but gained at most 2 % end to end.
                switch (type) {
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_IQ4_NL:
                        return nwarps;
                    default:
                        break;
                }
                return mmvq_two_rows_ncols1(type) ? 2 : 1;
            case 2:
            case 3:
            case 4:
            case 5:
            case 6:
            case 7:
            case 8:
                return 2;
            default:
                return 1;
        }
    }
    return 1;
}

template <ggml_type type, int ncols_dst, bool has_fusion, bool small_k = false, bool halve_iters = false, int ilrows = 0>
__launch_bounds__(calc_nwarps(type, ncols_dst, get_device_table_id(), small_k, halve_iters)*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr mmvq_parameter_table_id table_id = get_device_table_id();
    constexpr int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    constexpr int rows_per_cuda_block = ilrows ? ilrows : calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

#if defined(GGML_USE_HIP) && defined(GGML_EXP_IQ_LDS2)
    {
        const int t0 = threadIdx.y*blockDim.x + threadIdx.x, nt = blockDim.x*blockDim.y;
        if constexpr (type == GGML_TYPE_IQ2_XXS) { for (int i = t0; i < 256;  i += nt) iq2xxs_grid_lds[i] = iq2xxs_grid[i]; __syncthreads(); }
        if constexpr (type == GGML_TYPE_IQ2_XS)  { for (int i = t0; i < 512;  i += nt) iq2xs_grid_lds[i]  = iq2xs_grid[i];  __syncthreads(); }
        if constexpr (type == GGML_TYPE_IQ3_S)   { for (int i = t0; i < 512;  i += nt) iq3s_grid_lds[i]   = iq3s_grid[i];   __syncthreads(); }
    }
#endif
#if defined(GGML_USE_HIP) && defined(GGML_EXP_IQ_LDS)
    if constexpr (type == GGML_TYPE_IQ3_XXS) {
        for (int i = threadIdx.y*blockDim.x + threadIdx.x; i < 256; i += blockDim.x*blockDim.y) {
            iq3xxs_grid_lds[i] = iq3xxs_grid[i];
        }
        __syncthreads();
    }
#endif
#if defined(GGML_USE_HIP) && defined(GGML_EXP_MMVQ_GCN2_IQ2S_LDS)
    if constexpr (type == GGML_TYPE_IQ2_S) {
        for (int i = threadIdx.y*blockDim.x + threadIdx.x; i < 1024; i += blockDim.x*blockDim.y) {
            iq2s_grid_lds[i] = iq2s_grid[i];
        }
        __syncthreads();
    }
#endif

    const     int tid = warp_size*threadIdx.y + threadIdx.x;
    const     int row0 = rows_per_cuda_block*blockIdx.x;
    const     int blocks_per_row_x = ncols_x / qk;
    constexpr int blocks_per_iter = vdr * nwarps*warp_size / qi;

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    channel_x  = shared_expert ? 0 : ncols_dst == 1 && ids ? ids[channel_dst] : fastdiv(channel_dst, channel_ratio);
    channel_y  = ncols_dst == 1 && ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    sample_dst = blockIdx.z;

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op active_glu;
    float glu_limit = 0.0f;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }


    [[maybe_unused]] float x_biases[ncols_dst]    = { 0.0f };
    [[maybe_unused]] float gate_biases[ncols_dst] = { 0.0f };
    [[maybe_unused]] float x_scales = 1.0f;
    [[maybe_unused]] float gate_scales = 1.0f;
    if constexpr (has_fusion) {
        // 1. Hide latency by prefetching bias, gates and scales here
        // 2. load only on threads that won't die after partial sum calculation
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (threadIdx.x < rows_per_cuda_block && threadIdx.y == 0 &&
            (rows_per_cuda_block == 1 || uint32_t(row0 + threadIdx.x) < stride_col_dst)) {
            if (use_bias) {
                x_bias = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    x_biases[j] = x_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if (use_gate_bias) {
                gate_bias = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst + row0;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
                    gate_biases[j] = gate_bias[j * stride_col_dst + threadIdx.x];
                }
            }
            if constexpr (type == GGML_TYPE_NVFP4) {
                if (use_scale) {
                    x_scales = x_scale[ids ? channel_x : 0];
                }
                if (use_gate_scale) {
                    gate_scales = gate_scale[ids ? channel_x : 0];
                }
            }
        }
    }

    // partial sum for each thread
    float tmp[ncols_dst][rows_per_cuda_block] = {{0.0f}};
    float tmp_gate[ncols_dst][rows_per_cuda_block] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x + row0*stride_row_x;

    for (int kbx = tid / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

        // x block quant index when casting the quants to int
        const int kqs = vdr * (tid % (qi/vdr));

#if __CUDA_ARCH__ == GGML_CUDA_CC_GB10
        // start the next iterations' weight loads early
        if constexpr (mmvq_should_prefetch(type)) {
            // loop iterations, not blocks; q3_K and q6_K keep the distance in blocks they had with vdr 1
            constexpr int pf_dist = type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q6_K ? 1 : 2;
            const int kbx_pf = kbx + pf_dist*blocks_per_iter;
            if (kbx_pf < blocks_per_row_x) {
#pragma unroll
                for (int i = 0; i < rows_per_cuda_block; ++i) {
                    const size_t off = (size_t)(kbx_offset + i*stride_row_x + kbx_pf) * ggml_cuda_type_traits<type>::bs;
                    ggml_cuda_prefetch_l2((const char *) vx + off);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            ggml_cuda_prefetch_l2((const char *) vgate + off);
                        }
                    }
                }
            }
        }
#endif

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp[j][i] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + i*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    __shared__ float tmp_shared[nwarps-1 > 0 ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];
    [[maybe_unused]] __shared__ float tmp_shared_gate[(has_fusion && (nwarps-1 > 0)) ? nwarps-1 : 1][ncols_dst][rows_per_cuda_block][warp_size];

    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int i = 0; i < rows_per_cuda_block; ++i) {
                tmp_shared[threadIdx.y-1][j][i][threadIdx.x] = tmp[j][i];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_shared_gate[threadIdx.y-1][j][i][threadIdx.x] = tmp_gate[j][i];
                    }
                }
            }
        }
    }
    __syncthreads();
    if (threadIdx.y > 0) {
        return;
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst + row0;

    // sum up partial sums and write back result
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int i = 0; i < rows_per_cuda_block; ++i) {
#pragma unroll
            for (int l = 0; l < nwarps-1; ++l) {
                tmp[j][i] += tmp_shared[l][j][i][threadIdx.x];
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][i] += tmp_shared_gate[l][j][i][threadIdx.x];
                    }
                }
            }

            // Preserve both the writer lane and the reduction variant of the original two-row tile.
            const int writer = ilrows ? (row0 + i) % 2 : i;
            tmp[j][i] = writer == 0 ? warp_reduce_sum_sealed<warp_size, true>(tmp[j][i]) : warp_reduce_sum_sealed<warp_size>(tmp[j][i]);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[j][i] = i == 0 ? warp_reduce_sum_sealed<warp_size, true>(tmp_gate[j][i]) : warp_reduce_sum_sealed<warp_size>(tmp_gate[j][i]);
                }
            }

            if (threadIdx.x == writer && (rows_per_cuda_block == 1 || uint32_t(row0 + i) < stride_col_dst)) {
                float result = tmp[j][i];
                if constexpr (has_fusion) {
                    if constexpr (type == GGML_TYPE_NVFP4) {
                        result *= x_scales;
                    }
                    result += x_biases[j];
                    if (use_gate) {
                        float gate_value = tmp_gate[j][i];
                        if constexpr (type == GGML_TYPE_NVFP4) {
                            gate_value *= gate_scales;
                        }
                        gate_value += gate_biases[j];
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            case GGML_GLU_OP_SWIGLU_CLAMP:
                                result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                dst[j*stride_col_dst + i] = result;
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, use_scale, use_gate_scale, active_glu, glu_limit, gate_bias, x_bias, x_scale, gate_scale, tmp_gate);
    }
    if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(use_scale, use_gate_scale, x_scale, gate_scale, x_scales, gate_scales);
    }
}

// Dedicated MoE multi-token kernel.
// Grid: (ceil(nrows_x / c_rows_per_block), nchannels_dst)
// Block: (warp_size, ncols_dst) - each warp handles one token independently.
// No shared memory reduction needed since each warp works alone.
template <ggml_type type, int c_rows_per_block, bool has_fusion = false>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = get_vec_dot_q_cuda(type);

#if defined(GGML_USE_HIP) && defined(GGML_EXP_IQ_LDS2)
    {
        const int t0 = threadIdx.y*blockDim.x + threadIdx.x, nt = blockDim.x*blockDim.y;
        if constexpr (type == GGML_TYPE_IQ2_XXS) { for (int i = t0; i < 256;  i += nt) iq2xxs_grid_lds[i] = iq2xxs_grid[i]; __syncthreads(); }
        if constexpr (type == GGML_TYPE_IQ2_XS)  { for (int i = t0; i < 512;  i += nt) iq2xs_grid_lds[i]  = iq2xs_grid[i];  __syncthreads(); }
        if constexpr (type == GGML_TYPE_IQ3_S)   { for (int i = t0; i < 512;  i += nt) iq3s_grid_lds[i]   = iq3s_grid[i];   __syncthreads(); }
    }
#endif
#if defined(GGML_USE_HIP) && defined(GGML_EXP_IQ_LDS)
    if constexpr (type == GGML_TYPE_IQ3_XXS) {
        for (int i = threadIdx.y*blockDim.x + threadIdx.x; i < 256; i += blockDim.x*blockDim.y) {
            iq3xxs_grid_lds[i] = iq3xxs_grid[i];
        }
        __syncthreads();
    }
#endif
#if defined(GGML_USE_HIP) && defined(GGML_EXP_MMVQ_GCN2_IQ2S_LDS)
    if constexpr (type == GGML_TYPE_IQ2_S) {
        for (int i = threadIdx.y*blockDim.x + threadIdx.x; i < 1024; i += blockDim.x*blockDim.y) {
            iq2s_grid_lds[i] = iq2s_grid[i];
        }
        __syncthreads();
    }
#endif

    const bool shared_expert = has_fusion && fusion.shared_up && blockIdx.y == gridDim.y - 1;
    if (shared_expert) {
        vx = fusion.shared_up;
        dst = fusion.shared_dst;
        stride_col_dst = fusion.shared_stride_col_dst;
    }

    // fuse gate, bias, scales, and glu_op into the up projection
    bool use_gate = false;
    const void  * vgate      = nullptr;
    const float * x_bias     = nullptr;
    const float * gate_bias  = nullptr;
    const float * x_scale    = nullptr;
    const float * gate_scale = nullptr;
    ggml_glu_op   active_glu = GGML_GLU_OP_SWIGLU;
    float         glu_limit  = 0.0f;

    if constexpr (has_fusion) {
        use_gate   = fusion.gate != nullptr;
        vgate      = shared_expert ? fusion.shared_gate : fusion.gate;
        x_bias     = (const float *) fusion.x_bias;
        gate_bias  = (const float *) fusion.gate_bias;
        active_glu = fusion.glu_op;
        glu_limit  = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            x_scale    = (const float *) fusion.x_scale;
            gate_scale = (const float *) fusion.gate_scale;
        }
    }

    const uint32_t token_idx   = threadIdx.y;
    const int      row0        = c_rows_per_block*blockIdx.x;
    const int      blocks_per_row_x = ncols_x / qk;
    constexpr int  blocks_per_iter  = vdr * warp_size / qi;

    const uint32_t channel_dst = shared_expert ? 0 : blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const uint32_t channel_x = shared_expert ? 0 : ids[channel_dst + token_idx * ids_stride];
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset  = channel_x*stride_channel_x + row0*stride_row_x;

    // partial sum for each thread
    float tmp[c_rows_per_block] = {0.0f};
    float tmp_gate[c_rows_per_block] = {0.0f};

    for (int kbx = threadIdx.x / (qi/vdr); kbx < blocks_per_row_x; kbx += blocks_per_iter) {
        const int kby = kbx * (qk/QK8_1);
        const int kqs = vdr * (threadIdx.x % (qi/vdr));

#pragma unroll
        for (int i = 0; i < c_rows_per_block; ++i) {
            tmp[i] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
            if constexpr (has_fusion) {
                if (use_gate) {
                    tmp_gate[i] += vec_dot_q_cuda(vgate, &y[kby], kbx_offset + i*stride_row_x + kbx, kqs);
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    // Warp-level reduction only - no shared memory needed
#pragma unroll
    for (int i = 0; i < c_rows_per_block; ++i) {
        tmp[i] = i == 0 ? warp_reduce_sum_sealed<warp_size, true>(tmp[i]) : warp_reduce_sum_sealed<warp_size>(tmp[i]);
        if constexpr (has_fusion) {
            if (use_gate) {
                tmp_gate[i] = i == 0 ? warp_reduce_sum_sealed<warp_size, true>(tmp_gate[i]) : warp_reduce_sum_sealed<warp_size>(tmp_gate[i]);
            }
        }
    }

    // Write results
    if (threadIdx.x < c_rows_per_block && (c_rows_per_block == 1 || uint32_t(row0 + threadIdx.x) < nrows_x)) {
        float result = tmp[threadIdx.x];
        if constexpr (has_fusion) {
            const uint32_t bias_idx = channel_x*stride_channel_dst + row0 + threadIdx.x;

            if constexpr (type == GGML_TYPE_NVFP4) {
                if (x_scale) {
                    result *= x_scale[channel_x];
                }
            }
            if (x_bias) {
                result += x_bias[bias_idx];
            }
            if (use_gate) {
                float gate_value = tmp_gate[threadIdx.x];
                if constexpr (type == GGML_TYPE_NVFP4) {
                    if (gate_scale) {
                        gate_value *= gate_scale[channel_x];
                    }
                }
                if (gate_bias) {
                    gate_value += gate_bias[bias_idx];
                }
                switch (active_glu) {
                    case GGML_GLU_OP_SWIGLU:
                        result *= ggml_cuda_op_silu_single(gate_value);
                        break;
                    case GGML_GLU_OP_GEGLU:
                        result *= ggml_cuda_op_gelu_single(gate_value);
                        break;
                    case GGML_GLU_OP_SWIGLU_OAI:
                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                        break;
                    case GGML_GLU_OP_SWIGLU_CLAMP:
                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                        break;
                    default:
                        result = result * gate_value;
                        break;
                }
            }
        }
        dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + row0 + threadIdx.x] = result;
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, tmp_gate, vgate, x_bias, gate_bias, active_glu, glu_limit, x_scale, gate_scale);
    } else if constexpr (type != GGML_TYPE_NVFP4) {
        GGML_UNUSED_VARS(x_scale, gate_scale);
    }
}

#if defined(GGML_USE_HIP) && defined(GGML_EXP_MMVQ_GCN2)
// ---------------------------------------------------------------------------------------------
// GGML_EXP_MMVQ_GCN2: mmvq for wave64 GCN (gfx906) decode, ncols_dst <= 4 and MUL_MAT_ID MoE.
//
// * 1 wave per block (no idle second wave, no LDS/__syncthreads cross-wave reduction).
// * "Lane packing": when one row needs fewer than 64 lanes (lanes_per_row = K/qk * qi/vdr, e.g. IQ4_XS K=512 ->
//   16 lanes) the wave processes G = 64/lanes_per_row rows at the same time, one row per lane group.
// * Reduction inside a lane group with DPP row ops (quad_perm, row_half_mirror, row_mirror), ds_swizzle xor16 and
//   v_readlane instead of 6 dependent ds_bpermute (__shfl_xor). This changes the float summation order.
// * rpl serial rows per lane (shares the q8_1 loads) when a row already fills the wave.
// Without GGML_EXP_MMVQ_GCN2 nothing in this block is compiled.
// ---------------------------------------------------------------------------------------------
#ifndef GGML_EXP_MMVQ_GCN2_RPL_FULL
#define GGML_EXP_MMVQ_GCN2_RPL_FULL 2   // rows per lane when lanes_per_row == 64 (measured best for nw1: rpb 2)
#endif
#ifndef GGML_EXP_MMVQ_GCN2_RPL_PACKED
#define GGML_EXP_MMVQ_GCN2_RPL_PACKED 1 // rows per lane per group when several rows share one wave
#endif
static_assert(GGML_EXP_MMVQ_GCN2_RPL_FULL   == 1 || GGML_EXP_MMVQ_GCN2_RPL_FULL   == 2, "RPL_FULL must be 1 or 2");
static_assert(GGML_EXP_MMVQ_GCN2_RPL_PACKED == 1 || GGML_EXP_MMVQ_GCN2_RPL_PACKED == 2, "RPL_PACKED must be 1 or 2");

static constexpr __host__ __device__ bool mmvq_gcn2_supported_type(ggml_type type) {
#ifdef GGML_EXP_MMVQ_GCN2_Q6K
    // t2787: Q6_K no kernel gcn2 generico (ncols_dst == 1 por default). Q6_K tem qi=QI6_K=32 e
    // vdr=VDR_Q6_K_Q8_1_MMVQ=2 -> lanes_per_blk=16 (>= 8, potencia de dois), a mesma geometria de
    // lane packing do Q5_K que ja roda aqui; o vec_dot e' o mesmo get_vec_dot_q_cuda(Q6_K) do kernel
    // generico, entao o unico delta e' a reducao por DPP e o rows-per-lane. Kill switch de runtime:
    // GGML_MMVQ_GCN2_Q6K=0 (volta ao kernel generico com o MESMO binario).
    if (type == GGML_TYPE_Q6_K) { return true; }
#endif
#ifdef GGML_EXP_MMVQ_GCN2_NO_IQ3
    return type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q5_K;
#else
    return type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_Q5_K;
#endif
}

// log2 of the number of lanes that cooperate on one row (power of two in [8, 64])
static __host__ __device__ __forceinline__ int mmvq_gcn2_lpr_log2(const int lanes_per_blk, const int blocks_per_row) {
    const int l = lanes_per_blk * blocks_per_row;
    if (l >= 64 || (l & (l - 1)) != 0) {
        return 6;
    }
    int s = 0;
    while ((1 << s) < l) {
        ++s;
    }
    return s;
}

template <int ctrl>
static __device__ __forceinline__ float mmvq_gcn2_dpp_add(const float x) {
    return x + __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(x), ctrl, 0xF, 0xF, false));
}

// t2832: o multi-coluna (ncols_dst > 1, o verify do MTP) dos i-quant tem de devolver os MESMOS bits do
// kernel upstream. Os dois kernels repartem o laco de K entre as lanes do MESMO jeito (conferido nas formas
// do modelo: k = 512/2048/4096, lanes_per_blk = 8, 16 ou 32), entao a unica diferenca que sobrava era a
// ORDEM da reducao do grupo: este kernel somava os offsets xor do mais estreito para o mais largo
// (1,2,4,8,16,32) e o upstream soma do mais largo para o mais estreito (`warp_reduce_sum_sealed`:
// width/2 .. 1). Soma de float nao e' associativa, entao so' essa troca de ordem e' o ~1e-7 da t2820 — e
// um argmax guloso em margem apertada vira a cadeia no 2o token (t2813).
// `upstream_order = true` reproduz a arvore do upstream bit a bit; `false` mantem a ordem original, que o
// `ncols_dst == 1` (o plain) continua usando de proposito (e' o arredondamento da cadeia de producao).
// lane ^ 32 nao sai com `ds_swizzle` (a mascara AND dele tem 5 bits), entao esse passo e' um ds_bpermute;
// a ordem invertida e' o espelho da sequencia original (os mesmos 6 offsets, do maior para o menor).
template <bool upstream_order = false>
static __device__ __forceinline__ float mmvq_gcn2_group_sum(float x, const int lpr_log2) {
    if constexpr (upstream_order) {
        if (lpr_log2 >= 6) {
            x += ggml_cuda_shfl_xor(x, 32, 64);
        }
        if (lpr_log2 >= 5) {
            x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F)); // lane ^ 16
        }
        if (lpr_log2 >= 4) {
            x = mmvq_gcn2_dpp_add<0x140>(x); // row_mirror: lane ^ 8
        }
        x = mmvq_gcn2_dpp_add<0x141>(x);     // row_half_mirror: lane ^ 4
        x = mmvq_gcn2_dpp_add<0x4E>(x);      // quad_perm [2,3,0,1]: lane ^ 2
        x = mmvq_gcn2_dpp_add<0xB1>(x);      // quad_perm [1,0,3,2]: lane ^ 1
        return x;
    }
    x = mmvq_gcn2_dpp_add<0xB1>(x);  // quad_perm [1,0,3,2]
    x = mmvq_gcn2_dpp_add<0x4E>(x);  // quad_perm [2,3,0,1]
    x = mmvq_gcn2_dpp_add<0x141>(x); // row_half_mirror
    if (lpr_log2 >= 4) {
        x = mmvq_gcn2_dpp_add<0x140>(x); // row_mirror
    }
    if (lpr_log2 >= 5) {
        x += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F)); // lane ^ 16
    }
    if (lpr_log2 >= 6) {
        x = __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 0)) +
            __int_as_float(__builtin_amdgcn_readlane(__float_as_int(x), 32));
    }
    return x;
}

// t2832: os i-quant cujo multi-coluna tem de ser bit-identico ao upstream — o MESMO conjunto da trava da
// t2813. Os K-quants (Q4_K/Q5_K/Q6_K) ficam FORA: eles nunca foram o alvo da trava e o 35B de producao
// roda o multi deles na ordem original (t2794/t2822); mudar isso trocaria a cadeia sem ganho medido.
static constexpr __host__ __device__ bool mmvq_gcn2_upstream_multi_type(ggml_type type) {
    return type == GGML_TYPE_IQ2_S  || type == GGML_TYPE_IQ2_XS  || type == GGML_TYPE_IQ2_XXS ||
           type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S  || type == GGML_TYPE_IQ4_XS;
}

static constexpr __device__ vec_dot_q_cuda_t mmvq_gcn2_get_vec_dot(ggml_type type, bool lut = false) {
#if !defined(GGML_EXP_MMVQ_GCN2_NOWIDE)
    if (type == GGML_TYPE_IQ4_XS) {
        return vec_dot_iq4_xs_q8_1_gcn2;
    }
#endif // !defined(GGML_EXP_MMVQ_GCN2_NOWIDE)
#if defined(GGML_EXP_MMVQ_GCN2_IQ3V2) && !defined(GGML_EXP_MMVQ_GCN2_V2_NOVEC)
    if (type == GGML_TYPE_IQ3_XXS) { return vec_dot_iq3_xxs_q8_1_v2; }
    if (type == GGML_TYPE_IQ3_S)   { return vec_dot_iq3_s_q8_1_v2;   }
#if defined(GGML_EXP_MMVQ_DEC_IQ2LUT)
    if (type == GGML_TYPE_IQ2_XXS) { return lut ? vec_dot_iq2_xxs_q8_1_v2<true> : vec_dot_iq2_xxs_q8_1_v2<false>; }
    if (type == GGML_TYPE_IQ2_XS)  { return lut ? vec_dot_iq2_xs_q8_1_v2<true>  : vec_dot_iq2_xs_q8_1_v2<false>;  }
    if (type == GGML_TYPE_IQ2_S)   { return lut ? vec_dot_iq2_s_q8_1_v2<true>   : vec_dot_iq2_s_q8_1_v2<false>;   }
#else
    GGML_UNUSED(lut);
    if (type == GGML_TYPE_IQ2_XXS) { return vec_dot_iq2_xxs_q8_1_v2<>; }
    if (type == GGML_TYPE_IQ2_XS)  { return vec_dot_iq2_xs_q8_1_v2<>;  }
    if (type == GGML_TYPE_IQ2_S)   { return vec_dot_iq2_s_q8_1_v2<>;   }
#endif
#endif
#if defined(GGML_EXP_MMVQ_DEC_Q2K)
    if (type == GGML_TYPE_Q2_K)    { return vec_dot_q2_K_q8_1_v2;    }
#endif
    return get_vec_dot_q_cuda(type);
}

#if defined(GGML_EXP_MMVQ_GCN2_IQ3V2)
// ---------------------------------------------------------------------------------------------
// GGML_EXP_MMVQ_GCN2_IQ3V2 (exp15): extend the gcn2 path to the sub-4-bit i-quants (+ Q2_K). Switches:
//   compile: -DGGML_EXP_MMVQ_GCN2_IQ3V2            master (needs GGML_EXP_MMVQ_GCN2, GGML_EXP_IQ_LDS, GGML_EXP_IQ_LDS2)
//            -DGGML_EXP_MMVQ_GCN2_V2_NOVEC         gcn2 kernels keep the original vec_dot of the i-quants (isolates the vec_dot)
//            -DGGML_EXP_MMVQ_GCN2_V2_NOWIDE_W / _NOWIDE_Y  sub-dword weight loads / dword y loads in the v2 vec_dots
//            -DGGML_EXP_MMVQ_GCN2_IQ2S_LDS         IQ2_S grid (8 KiB) in LDS (opt-in: 10 KiB per block limits occupancy)
//            -DGGML_EXP_MMVQ_GCN2_V2_RPL=1|2       rows per lane in the dedicated full-wave kernel (default 2)
//            -DGGML_EXP_MMVQ_GCN2_V2_BPC=N         persistent blocks: grid = N * #CU (0 = one tile per block, default)
//            -DGGML_EXP_MMVQ_GCN2_V2_WPE=N         amdgpu_waves_per_eu(N) on the dedicated kernel (0 = unset, default)
//   runtime: GGML_MMVQ_GCN2_V2=<mask>  bit0 IQ3_XXS, bit1 IQ3_S, bit2 IQ2_S, bit3 IQ2_XS, bit4 IQ2_XXS, bit5 Q2_K (default 0x3F)
//            GGML_MMVQ_GCN2_V2_BPC=N   overrides the compile-time BPC
//            GGML_MMVQ_GCN2=0          (existing) disables the whole gcn2 path
// For a clean A/B of IQ3_XXS keep -DGGML_EXP_MMVQ_GCN2_NO_IQ3: a type whose mask bit is 0 then takes the geometry path.
// ---------------------------------------------------------------------------------------------
#ifndef GGML_EXP_MMVQ_GCN2_V2_RPL
#define GGML_EXP_MMVQ_GCN2_V2_RPL 2
#endif
#ifndef GGML_EXP_MMVQ_GCN2_V2_BPC
#define GGML_EXP_MMVQ_GCN2_V2_BPC 0
#endif
#ifndef GGML_EXP_MMVQ_GCN2_V2_WPE
#define GGML_EXP_MMVQ_GCN2_V2_WPE 0
#endif
static_assert(GGML_EXP_MMVQ_GCN2_V2_RPL == 1 || GGML_EXP_MMVQ_GCN2_V2_RPL == 2, "V2_RPL must be 1 or 2");
#if GGML_EXP_MMVQ_GCN2_V2_WPE > 0
#define MMVQ_GCN2V2_ATTR __attribute__((amdgpu_waves_per_eu(GGML_EXP_MMVQ_GCN2_V2_WPE)))
#else
#define MMVQ_GCN2V2_ATTR
#endif

// ---------------------------------------------------------------------------------------------
// t21 (alvo 2, decode n=1): knobs GGML_EXP_MMVQ_DEC_* for the dedicated kernel (all off unless defined):
//   _ADDR   row base pointers hoisted out of the kbx loop (no v_mad_i64_i32 / 64-bit re-add per row per iteration)
//   _MUL24  scale products on v_mul_i32_i24 (vecdotq.cuh, MMVQ_V2_MUL)
//   _Q2K    Q2_K vec_dot v2 (vecdotq.cuh, vec_dot_q2_K_q8_1_v2)
//   _SGN2   conflict-free nibble sign tables (vecdotq.cuh, MMVQ_V2_SGN7/8)
//   _NW=n   n waves per block (LDS types only): tables filled once per block, 1/n of the fill per wave; with
//           GGML_EXP_MMVQ_GCN2_IQ2S_LDS the IQ2_S grid costs 10 KiB per n waves instead of per wave
// ---------------------------------------------------------------------------------------------
#ifndef GGML_EXP_MMVQ_DEC_WPE
#define GGML_EXP_MMVQ_DEC_WPE 1   // 2nd __launch_bounds__ argument = min waves per EU on HIP (amdgpu-waves-per-eu): caps VGPRs at 256/WPE
#endif
#ifndef GGML_EXP_MMVQ_DEC_NW
#define GGML_EXP_MMVQ_DEC_NW 1
#endif
static_assert(GGML_EXP_MMVQ_DEC_NW >= 1 && GGML_EXP_MMVQ_DEC_NW <= 8, "DEC_NW must be 1..8");

template <ggml_type type>
static constexpr __host__ __device__ int mmvq_dec_blk_bytes() {
    return type == GGML_TYPE_Q4_K    ? (int) sizeof(block_q4_K)    :
           type == GGML_TYPE_Q2_K    ? (int) sizeof(block_q2_K)    :
           type == GGML_TYPE_IQ2_XXS ? (int) sizeof(block_iq2_xxs) :
           type == GGML_TYPE_IQ2_XS  ? (int) sizeof(block_iq2_xs)  :
           type == GGML_TYPE_IQ2_S   ? (int) sizeof(block_iq2_s)   :
           type == GGML_TYPE_IQ3_XXS ? (int) sizeof(block_iq3_xxs) :
           type == GGML_TYPE_IQ3_S   ? (int) sizeof(block_iq3_s)   : 0;
}

// i-quants whose grid/sign tables live in LDS and are filled by the prologue
static constexpr __host__ __device__ bool mmvq_gcn2v2_lds_type(ggml_type type) {
    return type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ2_XXS ||
           type == GGML_TYPE_IQ2_XS  || type == GGML_TYPE_IQ2_S;
}

// types added to the gcn2 path by this experiment (IQ3_XXS is included even when NO_IQ3 excludes it from the base set)
static constexpr __host__ __device__ bool mmvq_gcn2v2_type(ggml_type type) {
    // Q2_K's legacy vecdot is incompatible with the new q8_1 correction layout:
    // t2001 F1n failed at n=1/3/4. Keep upstream Q2_K until re-derived.
    return mmvq_gcn2v2_lds_type(type) || type == GGML_TYPE_Q4_K || type == GGML_TYPE_IQ4_XS;
}

#ifndef GGML_EXP_MMVQ_T2050_YLDS_NMIN
#define GGML_EXP_MMVQ_T2050_YLDS_NMIN 4
#endif
#ifndef GGML_EXP_MMVQ_T2050_RPL
#define GGML_EXP_MMVQ_T2050_RPL 2
#endif
#ifndef GGML_EXP_MMVQ_T2050_NW
#define GGML_EXP_MMVQ_T2050_NW 4
#endif

static constexpr __host__ __device__ bool mmvq_t2050_y_lds_type(ggml_type type) {
    return type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS ||
           type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_Q4_K;
}

static constexpr __host__ __device__ bool mmvq_t2050_use_y_lds(ggml_type type, int ncols_dst) {
    return ncols_dst >= GGML_EXP_MMVQ_T2050_YLDS_NMIN && mmvq_t2050_y_lds_type(type);
}

// perm-LUT sign/magnitude path (GGML_EXP_MMVQ_DEC_IQ2LUT): IQ2_* and ncols_dst == 1 only
static constexpr __host__ __device__ bool mmvq_dec_lut(ggml_type type, int ncols_dst) {
#if defined(GGML_EXP_MMVQ_DEC_IQ2LUT)
    return ncols_dst == 1 && (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S);
#else
    GGML_UNUSED(type); GGML_UNUSED(ncols_dst);
    return false;
#endif
}

// waves per block of the dedicated kernel
template <ggml_type type, int ncols_dst = 1>
static constexpr __host__ __device__ int mmvq_dec_nwv() {
    return mmvq_t2050_use_y_lds(type, ncols_dst) ? GGML_EXP_MMVQ_T2050_NW
         : (mmvq_gcn2v2_lds_type(type) ? GGML_EXP_MMVQ_DEC_NW : 1);
}

static constexpr __host__ __device__ int mmvq_gcn2v2_bit(ggml_type type) {
    return type == GGML_TYPE_IQ3_XXS ? 1 : type == GGML_TYPE_IQ3_S ? 2 : type == GGML_TYPE_IQ2_S ? 4 :
           type == GGML_TYPE_IQ2_XS  ? 8 : type == GGML_TYPE_IQ2_XXS ? 16 : type == GGML_TYPE_Q2_K ? 32 :
           type == GGML_TYPE_Q4_K ? 64 : type == GGML_TYPE_IQ4_XS ? 128 : 0;
}

// Fill sign table (+ grid when with_grid) of `type` in LDS. t0 = this thread's index, nt = number of threads that cooperate.
// The caller synchronizes (wave fence for 1-wave blocks, __syncthreads otherwise).
template <ggml_type type, bool with_grid, bool lut = false>
static __device__ __forceinline__ void mmvq_gcn2v2_fill_lds(const int t0, const int nt) {
#if defined(GGML_EXP_MMVQ_DEC_SGN2)
    if constexpr (type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS ||
                  type == GGML_TYPE_IQ3_S   || type == GGML_TYPE_IQ2_S) {
        for (int i = t0; i < 32; i += nt) {
            mmvq_v2_nib_lds[i] = mmvq_v2_nib_mask(i >> 1);
        }
    }
#else
    if constexpr (type == GGML_TYPE_IQ3_XXS || (!lut && (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS))) {
#pragma unroll
        for (int i = t0; i < 128; i += nt) {
            const uint32_t p = __popc(i) & 1;
            mmvq_v2_sgn7_lds[i] = mmvq_v2_sign_masks(i ^ (p << 7));
        }
    } else if constexpr (type == GGML_TYPE_IQ3_S || (!lut && type == GGML_TYPE_IQ2_S)) {
#pragma unroll
        for (int i = t0; i < 256; i += nt) {
            mmvq_v2_sgn8_lds[i] = mmvq_v2_sign_masks(i);
        }
    }
#endif // defined(GGML_EXP_MMVQ_DEC_SGN2)
#if defined(GGML_EXP_MMVQ_DEC_IQ2LUT)
    if constexpr (!lut) {
    } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
        for (int i = t0; i < 256; i += nt)  { const uint2 g = ((const uint2 *) iq2xxs_grid)[i]; mmvq_v2_iq2xxs_sym[i] = make_uint2(mmvq_v2_sym4(g.x), mmvq_v2_sym4(g.y)); }
    } else if constexpr (type == GGML_TYPE_IQ2_XS) {
        for (int i = t0; i < 512; i += nt)  { const uint2 g = ((const uint2 *) iq2xs_grid)[i];  mmvq_v2_iq2xs_sym[i]  = make_uint2(mmvq_v2_sym4(g.x), mmvq_v2_sym4(g.y)); }
    } else if constexpr (type == GGML_TYPE_IQ2_S) {
        for (int i = t0; i < 1024; i += nt) { const uint2 g = ((const uint2 *) iq2s_grid)[i];   mmvq_v2_iq2s_sym[i]   = make_uint2(mmvq_v2_sym4(g.x), mmvq_v2_sym4(g.y)); }
    }
#endif
#if defined(GGML_EXP_MMVQ_DEC_IQ2LUT)
    if constexpr (lut && with_grid && (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S)) {
        return; // the symbol table replaces the grid in LDS
    }
#endif
    if constexpr (with_grid) {
        if constexpr (type == GGML_TYPE_IQ3_XXS) {
#pragma unroll
            for (int i = t0; i < 256; i += nt) { iq3xxs_grid_lds[i] = iq3xxs_grid[i]; }
        } else if constexpr (type == GGML_TYPE_IQ3_S) {
#pragma unroll
            for (int i = t0; i < 512; i += nt) { iq3s_grid_lds[i] = iq3s_grid[i]; }
        } else if constexpr (type == GGML_TYPE_IQ2_XXS) {
#pragma unroll
            for (int i = t0; i < 256; i += nt) { iq2xxs_grid_lds[i] = iq2xxs_grid[i]; }
        } else if constexpr (type == GGML_TYPE_IQ2_XS) {
#pragma unroll
            for (int i = t0; i < 512; i += nt) { iq2xs_grid_lds[i] = iq2xs_grid[i]; }
        }
#if defined(GGML_EXP_MMVQ_GCN2_IQ2S_LDS)
        else if constexpr (type == GGML_TYPE_IQ2_S) {
#pragma unroll
            for (int i = t0; i < 1024; i += nt) { iq2s_grid_lds[i] = iq2s_grid[i]; }
        }
#endif
    }
}

static __device__ __forceinline__ void mmvq_gcn2v2_wave_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}
#endif // defined(GGML_EXP_MMVQ_GCN2_IQ3V2)

template <ggml_type type, int ncols_dst, bool has_fusion, int rpl>
__launch_bounds__(ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_gcn2(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int lanes_per_blk = qi / vdr;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(lanes_per_blk >= 8 && (lanes_per_blk & (lanes_per_blk - 1)) == 0, "lanes_per_blk must be a power of two >= 8");
    static_assert(type != GGML_TYPE_NVFP4, "scale fusion not supported");

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = mmvq_gcn2_get_vec_dot(type);

#if defined(GGML_EXP_IQ_LDS)
    // IQ3_XXS grid -> LDS. One wave per block, so no __syncthreads: issue the global loads first so that they overlap the
    // ids load below, store to LDS later, wave-scope fence (LDS ops of one wave execute in order).
    uint32_t grid_regs[4] = {0, 0, 0, 0};
    if constexpr (type == GGML_TYPE_IQ3_XXS) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            grid_regs[k] = iq3xxs_grid[threadIdx.x + warp_size*k];
        }
    }
#endif // defined(GGML_EXP_IQ_LDS)

    const int lane             = threadIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    const int lpr_log2         = mmvq_gcn2_lpr_log2(lanes_per_blk, blocks_per_row_x);
    const int lpr              = 1 << lpr_log2;
    const int G                = warp_size >> lpr_log2;   // rows processed concurrently by the wave
    const int grp              = lane >> lpr_log2;
    const int lil              = lane & (lpr - 1);        // lane inside its row group
    const int row_base         = blockIdx.x * (G * rpl) + grp;

    const uint32_t channel_dst = blockIdx.y;

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    channel_x  = ncols_dst == 1 && ids ? ids[channel_dst]                     : fastdiv(channel_dst, channel_ratio);
    channel_y  = ncols_dst == 1 && ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    sample_dst = blockIdx.z;

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

#if defined(GGML_EXP_IQ_LDS)
    if constexpr (type == GGML_TYPE_IQ3_XXS) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            iq3xxs_grid_lds[threadIdx.x + warp_size*k] = grid_regs[k];
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    }
#endif // defined(GGML_EXP_IQ_LDS)
#if defined(GGML_EXP_MMVQ_GCN2_IQ3V2)
    if constexpr (mmvq_gcn2v2_lds_type(type)) {
        // IQ3_XXS grid was filled above; everything else (sign tables, other grids) here, 1 wave: wave fence only
        mmvq_gcn2v2_fill_lds<type, type != GGML_TYPE_IQ3_XXS>(threadIdx.x, warp_size);
        mmvq_gcn2v2_wave_sync();
    }
#endif // defined(GGML_EXP_MMVQ_GCN2_IQ3V2)

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    ggml_glu_op active_glu;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
    }

    int  rows[rpl];
    int  rowc[rpl];
    bool rvalid[rpl];
#pragma unroll
    for (int r = 0; r < rpl; ++r) {
        rows[r]   = row_base + r*G;
        rvalid[r] = uint32_t(rows[r]) < nrows_x;
        rowc[r]   = rvalid[r] ? rows[r] : int(nrows_x) - 1; // tail rows recompute the last row, result is discarded
    }

    [[maybe_unused]] float x_biases[ncols_dst][rpl]    = {{0.0f}};
    [[maybe_unused]] float gate_biases[ncols_dst][rpl] = {{0.0f}};
    if constexpr (has_fusion) {
        // prefetch bias / gate bias in the lane that writes the row result
        const uint32_t channel_bias = ids ? channel_x : channel_dst;
        if (lil == 0) {
            if (use_bias) {
                const float * xb = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int r = 0; r < rpl; ++r) {
                        if (rvalid[r]) {
                            x_biases[j][r] = xb[j * stride_col_dst + rows[r]];
                        }
                    }
                }
            }
            if (use_gate_bias) {
                const float * gb = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst;
#pragma unroll
                for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                    for (int r = 0; r < rpl; ++r) {
                        if (rvalid[r]) {
                            gate_biases[j][r] = gb[j * stride_col_dst + rows[r]];
                        }
                    }
                }
            }
        }
    }

    float tmp[ncols_dst][rpl] = {{0.0f}};
    float tmp_gate[ncols_dst][rpl] = {{0.0f}};

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x;

    // t2832: ordem da reducao do grupo (ver mmvq_gcn2_group_sum)
    constexpr bool up_ord = ncols_dst > 1 && mmvq_gcn2_upstream_multi_type(type);

    const int kbx_lane = lil / lanes_per_blk;
    const int kqs      = vdr * (lil % lanes_per_blk);
    const int bpi      = lpr / lanes_per_blk; // blocks per iteration of the lane group

    for (int kbx = kbx_lane; kbx < blocks_per_row_x; kbx += bpi) {
        const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int r = 0; r < rpl; ++r) {
                tmp[j][r] += vec_dot_q_cuda(
                    vx, &y[j*stride_col_y + kby], kbx_offset + rowc[r]*stride_row_x + kbx, kqs);
                if constexpr (has_fusion) {
                    if (use_gate) {
                        tmp_gate[j][r] += vec_dot_q_cuda(
                            vgate, &y[j*stride_col_y + kby], kbx_offset + rowc[r]*stride_row_x + kbx, kqs);
                    }
                }
            }
        }
    }

    dst += sample_dst*stride_sample_dst + channel_dst*stride_channel_dst;

#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
        for (int r = 0; r < rpl; ++r) {
            float result = up_ord ? mmvq_gcn2_group_sum<true>(tmp[j][r], lpr_log2)
                                   : mmvq_gcn2_group_sum<false>(tmp[j][r], lpr_log2);
            [[maybe_unused]] float gate_value = 0.0f;
            if constexpr (has_fusion) {
                if (use_gate) {
                    gate_value = up_ord ? mmvq_gcn2_group_sum<true>(tmp_gate[j][r], lpr_log2)
                                        : mmvq_gcn2_group_sum<false>(tmp_gate[j][r], lpr_log2);
                }
            }

            if (lil == 0 && rvalid[r]) {
                if constexpr (has_fusion) {
                    result += x_biases[j][r];
                    if (use_gate) {
                        gate_value += gate_biases[j][r];
                        switch (active_glu) {
                            case GGML_GLU_OP_SWIGLU:
                                result *= ggml_cuda_op_silu_single(gate_value);
                                break;
                            case GGML_GLU_OP_GEGLU:
                                result *= ggml_cuda_op_gelu_single(gate_value);
                                break;
                            case GGML_GLU_OP_SWIGLU_OAI:
                                result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                break;
                            default:
                                result = result * gate_value;
                                break;
                        }
                    }
                }
                dst[j*stride_col_dst + rows[r]] = result;
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, active_glu, gate_bias, x_bias, tmp_gate, ids_stride);
    }
}

// MoE multi-token variant (ncols_dst > 1 with ids): one wave per token, same lane packing as above.
// Grid: (ceil(nrows_x / (G*rpl)), nchannels_dst), block (warp_size, ncols_dst).
template <ggml_type type, int rpl>
__launch_bounds__(get_mmvq_mmid_max_batch_for_device<type>()*ggml_cuda_get_physical_warp_size(), 1)
static __global__ void mul_mat_vec_q_moe_gcn2(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr,
        float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int lanes_per_blk = qi / vdr;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(lanes_per_blk >= 8 && (lanes_per_blk & (lanes_per_blk - 1)) == 0, "lanes_per_blk must be a power of two >= 8");

    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = mmvq_gcn2_get_vec_dot(type);

#if defined(GGML_EXP_IQ_LDS)
    if constexpr (type == GGML_TYPE_IQ3_XXS) {
        // several waves per block here: block-wide barrier
        for (int i = threadIdx.y*blockDim.x + threadIdx.x; i < 256; i += blockDim.x*blockDim.y) {
            iq3xxs_grid_lds[i] = iq3xxs_grid[i];
        }
        __syncthreads();
    }
#endif // defined(GGML_EXP_IQ_LDS)
#if defined(GGML_EXP_MMVQ_GCN2_IQ3V2)
    if constexpr (mmvq_gcn2v2_lds_type(type)) {
        mmvq_gcn2v2_fill_lds<type, type != GGML_TYPE_IQ3_XXS>(threadIdx.y*blockDim.x + threadIdx.x, blockDim.x*blockDim.y);
        __syncthreads();
    }
#endif // defined(GGML_EXP_MMVQ_GCN2_IQ3V2)

    const uint32_t token_idx = threadIdx.y;
    const int blocks_per_row_x = ncols_x / qk;
    const int lpr_log2 = mmvq_gcn2_lpr_log2(lanes_per_blk, blocks_per_row_x);
    const int lpr      = 1 << lpr_log2;
    const int G        = warp_size >> lpr_log2;
    const int grp      = threadIdx.x >> lpr_log2;
    const int lil      = threadIdx.x & (lpr - 1);
    const int row_base = blockIdx.x * (G * rpl) + grp;

    const uint32_t channel_dst = blockIdx.y;

    if (token_idx >= ncols_dst) {
        return;
    }

    ggml_cuda_pdl_sync();
    const uint32_t channel_x = ids[channel_dst + token_idx * ids_stride];
    const uint32_t channel_y = fastmodulo(channel_dst, nchannels_y);

    const block_q8_1 * y = ((const block_q8_1 *) vy) + channel_y*stride_channel_y + token_idx*stride_col_y;
    const int kbx_offset = channel_x*stride_channel_x;

    int rows[rpl];
    int rowc[rpl];
    bool rvalid[rpl];
#pragma unroll
    for (int r = 0; r < rpl; ++r) {
        rows[r]   = row_base + r*G;
        rvalid[r] = uint32_t(rows[r]) < nrows_x;
        rowc[r]   = rvalid[r] ? rows[r] : int(nrows_x) - 1;
    }

    float tmp[rpl] = {0.0f};

    // t2832: ordem da reducao do grupo (ver mmvq_gcn2_group_sum); neste kernel ncols_dst
    // vem do launch (blockDim.y), nao de template: desvio runtime, uniforme na wave
    const bool up_ord = ncols_dst > 1 && mmvq_gcn2_upstream_multi_type(type);

    const int kbx_lane = lil / lanes_per_blk;
    const int kqs      = vdr * (lil % lanes_per_blk);
    const int bpi      = lpr / lanes_per_blk;

    for (int kbx = kbx_lane; kbx < blocks_per_row_x; kbx += bpi) {
        const int kby = kbx * (qk/QK8_1);
#pragma unroll
        for (int r = 0; r < rpl; ++r) {
            tmp[r] += vec_dot_q_cuda(vx, &y[kby], kbx_offset + rowc[r]*stride_row_x + kbx, kqs);
        }
    }

    ggml_cuda_pdl_lc();

#pragma unroll
    for (int r = 0; r < rpl; ++r) {
        const float sum = up_ord ? mmvq_gcn2_group_sum<true>(tmp[r], lpr_log2)
                                 : mmvq_gcn2_group_sum<false>(tmp[r], lpr_log2);
        if (lil == 0 && rvalid[r]) {
            dst[channel_dst*stride_channel_dst + token_idx*stride_col_dst + rows[r]] = sum;
        }
    }
}
#endif // defined(GGML_USE_HIP) && defined(GGML_EXP_MMVQ_GCN2)

#if defined(GGML_USE_HIP) && defined(GGML_EXP_MMVQ_GCN2) && defined(GGML_EXP_MMVQ_GCN2_IQ3V2)
// ---------------------------------------------------------------------------------------------
// exp15 dedicated dense kernel for rows that fill the wave (lanes_per_row == 64, i.e. K >= 64/lanes_per_blk superblocks:
// every 27B matrix, 35B K >= 2048), ncols_dst <= 4, dense or MUL_MAT_ID with 1 token. Differences to mul_mat_vec_q_gcn2:
//  * lane geometry is constexpr (kbx0 = lane / lanes_per_blk, stride bpi = 64 / lanes_per_blk): no runtime lpr/G/grp/lil;
//  * persistent tile loop (grid = ntiles, or BPC * #CU): grid/sign-table prologue is amortized over many row tiles;
//  * optional amdgpu_waves_per_eu (GGML_EXP_MMVQ_GCN2_V2_WPE) to bound the VGPR count (rpl=2 + gate fusion = 4 live vec_dots);
//  * IQ grids and sign tables are filled by a wave-only prologue issued right after the ids loads.
// ---------------------------------------------------------------------------------------------
// The vector has only the alignment required by the existing int loads.
typedef int mmvq_q4_load2 __attribute__((ext_vector_type(2), aligned(4)));
template<int ncols>
static __device__ __forceinline__ void mmvq_q4_load128(
        const block_q4_K * b, const block_q8_1 * y, int iqs, int stride, float * out) {
    const int sub = (iqs/2) % 4;
    const int off = QR4_K * ((iqs/2) / (QI8_1/2));
    mmvq_q4_load2 a0 = {}, a1 = {}, c0 = {}, c1 = {};
    if (sub == 0) {
        const char * q = (const char *) b->qs + 16*off;
        a0 = *(const mmvq_q4_load2 *) q;
        a1 = *(const mmvq_q4_load2 *) (q + 8);
        c0 = *(const mmvq_q4_load2 *) (q + 16);
        c1 = *(const mmvq_q4_load2 *) (q + 24);
    }
    int v[2] = {};
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        int x = __shfl(k < 2 ? a0[k%2] : a1[k%2], 0, 4);
        int z = __shfl(k < 2 ? c0[k%2] : c1[k%2], 0, 4);
        if (sub == k) { v[0] = x; v[1] = z; }
    }
    const uint16_t * scales = (const uint16_t *) b->scales;
    uint16_t aux[2];
    const int j = off/2;
    if (j < 2) {
        aux[0] = scales[j] & 0x3f3f;
        aux[1] = scales[j+2] & 0x3f3f;
    } else {
        aux[0] = (scales[j+2] & 0x0f0f) | ((scales[j-2] & 0xc0c0) >> 2);
        aux[1] = ((scales[j+2] >> 4) & 0x0f0f) | ((scales[j] & 0xc0c0) >> 2);
    }
    const uint8_t * sc = (const uint8_t *) aux;
    const half2 dm = b->dm;
#pragma unroll
    for (int col = 0; col < ncols; ++col) {
        int u[2*QR4_K];
        float d8[QR4_K];
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const block_q8_1 * b8 = y + col*stride + off + i;
            d8[i] = __low2float(b8->ds);
            const int * q8 = (const int *) b8->qs + sub;
            u[2*i] = q8[0]; u[2*i+1] = q8[4];
        }
        out[col] = vec_dot_q4_K_q8_1_impl_vmmq(v, u, sc, sc+2, dm, d8);
    }
}

template <ggml_type type, int ncols_dst, bool has_fusion, int rpl, int nwv = mmvq_dec_nwv<type, ncols_dst>()>
__launch_bounds__(ggml_cuda_get_physical_warp_size()*nwv, GGML_EXP_MMVQ_DEC_WPE) MMVQ_GCN2V2_ATTR
static __global__ void mul_mat_vec_q_gcn2v2(
        const void * vx_ptr, const void * vy_ptr, const int32_t * ids_ptr, const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const uint32_t ids_stride) {
    const void    * GGML_CUDA_RESTRICT vx  = vx_ptr;
    const void    * GGML_CUDA_RESTRICT vy  = vy_ptr;
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    float         * GGML_CUDA_RESTRICT dst = dst_ptr;

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int lanes_per_blk = qi / vdr;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(lanes_per_blk >= 8 && (lanes_per_blk & (lanes_per_blk - 1)) == 0, "lanes_per_blk must be a power of two >= 8");
    constexpr int bpi = warp_size / lanes_per_blk; // superblocks per iteration of the wave

    // t21: the perm-LUT sign path halves the LDS lookups but costs VALU; it only pays for n=1 (n>=2 shares the lookups among
    // the columns and is VALU-bound), so n>=2 keeps the table path
    constexpr bool dec_lut = mmvq_dec_lut(type, ncols_dst);
    constexpr vec_dot_q_cuda_t vec_dot_q_cuda = mmvq_gcn2_get_vec_dot(type, dec_lut);

    const int lane             = threadIdx.x;
    const int blocks_per_row_x = ncols_x / qk;
    const int ntiles           = (nrows_x + rpl - 1) / rpl;

    const uint32_t channel_dst = blockIdx.y;

    uint32_t channel_x;
    uint32_t channel_y;
    uint32_t sample_dst;

    ggml_cuda_pdl_sync();
    channel_x  = ncols_dst == 1 && ids ? ids[channel_dst]                     : fastdiv(channel_dst, channel_ratio);
    channel_y  = ncols_dst == 1 && ids ? fastmodulo(channel_dst, nchannels_y) : channel_dst;
    sample_dst = blockIdx.z;

    const uint32_t sample_x    = fastdiv(sample_dst, sample_ratio);
    const uint32_t sample_y    = sample_dst;

    if constexpr (mmvq_gcn2v2_lds_type(type)) {
        if constexpr (nwv > 1) {
            mmvq_gcn2v2_fill_lds<type, true, dec_lut>(threadIdx.y*warp_size + lane, warp_size*nwv);
            __syncthreads();
        } else {
            mmvq_gcn2v2_fill_lds<type, true, dec_lut>(lane, warp_size);
            mmvq_gcn2v2_wave_sync();
        }
    }

    bool use_gate = false;
    bool use_bias = false;
    bool use_gate_bias = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    ggml_glu_op active_glu;

    if constexpr (has_fusion) {
        use_gate      = fusion.gate      != nullptr;
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        vgate         = fusion.gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
    }

    const block_q8_1 * y = ((const block_q8_1 *) vy) + sample_y*stride_sample_y + channel_y*stride_channel_y;
    const int kbx_offset = sample_x*stride_sample_x + channel_x*stride_channel_x;
    // t2832: ordem da reducao do grupo (ver mmvq_gcn2_group_sum)
    constexpr bool up_ord = ncols_dst > 1 && mmvq_gcn2_upstream_multi_type(type);

    const int kbx_lane   = lane / lanes_per_blk;
    const int kqs        = vdr * (lane % lanes_per_blk);
    const uint32_t channel_bias = ids ? channel_x : channel_dst;

    float * dst_c = dst + sample_dst*stride_sample_dst + channel_dst*stride_channel_dst;

    constexpr bool use_y_lds = mmvq_t2050_use_y_lds(type, ncols_dst);
    constexpr int  n_y_col   = bpi * (qk / QK8_1);
    extern __shared__ int4 smem_y[];
    int4  * y_qs0 = nullptr;
    int4  * y_qs1 = nullptr;
    float * y_d8  = nullptr;
    if constexpr (use_y_lds) {
        y_qs0 = smem_y;
        y_qs1 = y_qs0 + ncols_dst * n_y_col;
        y_d8  = (float *) (y_qs1 + ncols_dst * n_y_col);
    }

    const int wave_y = nwv > 1 ? __builtin_amdgcn_readfirstlane((int) threadIdx.y) : 0; // wave-uniform: keeps rows in SGPRs
    const int tile_start = use_y_lds ? blockIdx.x*nwv : (blockIdx.x*nwv + wave_y);
    for (int tile_it = tile_start; tile_it < ntiles; tile_it += gridDim.x*nwv) {
        const int tile = use_y_lds ? (tile_it + wave_y) : tile_it;
        int  rows[rpl];
        int  rowc[rpl];
        bool rvalid[rpl];
#pragma unroll
        for (int r = 0; r < rpl; ++r) {
            rows[r]   = tile*rpl + r;
            rvalid[r] = uint32_t(rows[r]) < nrows_x;
            rowc[r]   = rvalid[r] ? rows[r] : int(nrows_x) - 1; // tail row recomputes the last row, result discarded
        }
#if defined(GGML_EXP_MMVQ_DEC_ADDR)
        // t21: row base pointers once per tile; the loop then only adds kbx (the original recomputed
        // kbx_offset + rowc*stride_row_x + kbx -> v_mad_i64_i32 + 64-bit adds per row per iteration)
        // and the pointers advance by bpi blocks per iteration (vec_dot gets kbx = 0 -> constant offsets from one base)
        const char * rowp[rpl];
        [[maybe_unused]] const char * rowp_g[rpl];
#pragma unroll
        for (int r = 0; r < rpl; ++r) {
            const size_t off = ((size_t) (uint32_t) (kbx_offset + rowc[r]*stride_row_x) + (size_t) kbx_lane) * mmvq_dec_blk_bytes<type>();
            rowp[r] = (const char *) vx + off;
            if constexpr (has_fusion) {
                rowp_g[r] = (const char *) vgate + off;
            }
        }
        const int kbx0 = 0;
#endif

        [[maybe_unused]] float x_biases[ncols_dst][rpl]    = {{0.0f}};
        [[maybe_unused]] float gate_biases[ncols_dst][rpl] = {{0.0f}};
        if constexpr (has_fusion) {
            if (lane == 0) {
                if (use_bias) {
                    const float * xb = x_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                        for (int r = 0; r < rpl; ++r) {
                            if (rvalid[r]) {
                                x_biases[j][r] = xb[j * stride_col_dst + rows[r]];
                            }
                        }
                    }
                }
                if (use_gate_bias) {
                    const float * gb = gate_bias + sample_dst * stride_sample_dst + channel_bias * stride_channel_dst;
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                        for (int r = 0; r < rpl; ++r) {
                            if (rvalid[r]) {
                                gate_biases[j][r] = gb[j * stride_col_dst + rows[r]];
                            }
                        }
                    }
                }
            }
        }

        float tmp[ncols_dst][rpl] = {{0.0f}};
        float tmp_gate[ncols_dst][rpl] = {{0.0f}};

        if constexpr (use_y_lds) {
            const int tid = wave_y * warp_size + lane;
            const int nt  = nwv * warp_size;
            for (int kbx_base = 0; kbx_base < blocks_per_row_x; kbx_base += bpi) {
                const int n_y_blk = min(n_y_col, (blocks_per_row_x - kbx_base) * (qk / QK8_1));
                for (int idx = tid; idx < ncols_dst * n_y_col; idx += nt) {
                    const int col = n_y_col == 64 ? (idx >> 6) : (idx >> 5);
                    const int blk = idx & (n_y_col - 1);
                    if (blk < n_y_blk) {
                        const block_q8_1 * b8 = y + col * stride_col_y + kbx_base * (qk / QK8_1) + blk;
                        const mmvq_v2_v4i ya = *(const mmvq_v2_v4i *) (b8->qs);
                        const mmvq_v2_v4i yb = *(const mmvq_v2_v4i *) (b8->qs + 16);
                        y_qs0[idx] = make_int4(ya.x, ya.y, ya.z, ya.w);
                        y_qs1[idx] = make_int4(yb.x, yb.y, yb.z, yb.w);
                        y_d8[idx]  = __low2float(b8->ds);
                    }
                }
                __syncthreads();
                const int kbx = kbx_base + kbx_lane;
                if (kbx < blocks_per_row_x) {
                    int bx[rpl];
#pragma unroll
                    for (int r = 0; r < rpl; ++r) {
                        bx[r] = kbx_offset + rowc[r]*stride_row_x + kbx;
                    }
                    mmvq_t2050_y_lds_rows<type, ncols_dst, rpl>(vx, bx, kqs, lane, kbx_lane, y_qs0, y_qs1, y_d8, n_y_col, tmp);
                }
                __syncthreads();
            }
        } else {
#if defined(GGML_EXP_MMVQ_DEC_UNROLL) && GGML_EXP_MMVQ_DEC_UNROLL == 2
#pragma unroll 2
#elif defined(GGML_EXP_MMVQ_DEC_UNROLL) && GGML_EXP_MMVQ_DEC_UNROLL == 3
#pragma unroll 3
#endif
        for (int kbx = kbx_lane; kbx < blocks_per_row_x; kbx += bpi) {
            const int kby = kbx * (qk/QK8_1); // y block index that aligns with kbx

            // Every quartet has the same kbx and enters this loop together,
            // including the last partial group of superblocks.
            if constexpr (type == GGML_TYPE_Q4_K && ncols_dst >= 2) {
#pragma unroll
                for (int r = 0; r < rpl; ++r) {
                    float out[ncols_dst];
                    const int bx = kbx_offset + rowc[r]*stride_row_x + kbx;
                    mmvq_q4_load128<ncols_dst>((const block_q4_K *) vx + bx, &y[kby], kqs, stride_col_y, out);
#pragma unroll
                    for (int j = 0; j < ncols_dst; ++j) tmp[j][r] += out[j];
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            mmvq_q4_load128<ncols_dst>((const block_q4_K *) vgate + bx, &y[kby], kqs, stride_col_y, out);
#pragma unroll
                            for (int j = 0; j < ncols_dst; ++j) tmp_gate[j][r] += out[j];
                        }
                    }
                }
            } else
#if defined(GGML_EXP_MMVQ_T2048)
#ifndef GGML_EXP_MMVQ_T2048_NMAX
#define GGML_EXP_MMVQ_T2048_NMAX 3 // t2048 S1: n=4 regressed 7-17% (VGPR), n=3 gained 1-4%
#endif
            if constexpr (ncols_dst >= 2 && ncols_dst <= GGML_EXP_MMVQ_T2048_NMAX && !has_fusion && (type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS)) {
                int bx[rpl];
#pragma unroll
                for (int r = 0; r < rpl; ++r) {
                    bx[r] = kbx_offset + rowc[r]*stride_row_x + kbx;
                }
                mmvq_t2048_iq3_nc<type, ncols_dst, rpl>(vx, bx, &y[kby], kqs, stride_col_y, tmp);
            } else
#endif // defined(GGML_EXP_MMVQ_T2048)
#if defined(GGML_EXP_MMVQ_REUSE3)
            if constexpr (ncols_dst == 3 && !has_fusion && (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ3_XXS)) {
#pragma unroll
                for (int r=0;r<rpl;++r) {
                    float out[3];
                    if constexpr (type == GGML_TYPE_IQ3_XXS) vec_dot_iq3_xxs_q8_1_v2_3(vx, &y[kby], kbx_offset + rowc[r]*stride_row_x + kbx, kqs, stride_col_y, out);
                    else if constexpr (type == GGML_TYPE_IQ3_S) vec_dot_iq3_s_q8_1_v2_3(vx, &y[kby], kbx_offset + rowc[r]*stride_row_x + kbx, kqs, stride_col_y, out);
                    else if constexpr (type == GGML_TYPE_IQ2_XXS) vec_dot_iq2_xxs_q8_1_v2_3(vx, &y[kby], kbx_offset + rowc[r]*stride_row_x + kbx, kqs, stride_col_y, out);
                    else if constexpr (type == GGML_TYPE_IQ2_XS) vec_dot_iq2_xs_q8_1_v2_3(vx, &y[kby], kbx_offset + rowc[r]*stride_row_x + kbx, kqs, stride_col_y, out);
                    else if constexpr (type == GGML_TYPE_IQ2_S) vec_dot_iq2_s_q8_1_v2_3(vx, &y[kby], kbx_offset + rowc[r]*stride_row_x + kbx, kqs, stride_col_y, out);
                    else if constexpr (type == GGML_TYPE_Q2_K) vec_dot_q2_K_q8_1_3(vx, &y[kby], kbx_offset + rowc[r]*stride_row_x + kbx, kqs, stride_col_y, out);
#pragma unroll
                    for(int j=0;j<3;++j) tmp[j][r] += out[j];
                }
            } else
#endif
            {
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
                for (int r = 0; r < rpl; ++r) {
#if defined(GGML_EXP_MMVQ_DEC_ADDR)
                    tmp[j][r] += vec_dot_q_cuda(rowp[r], &y[j*stride_col_y + kby], kbx0, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][r] += vec_dot_q_cuda(rowp_g[r], &y[j*stride_col_y + kby], kbx0, kqs);
                        }
                    }
#else
                    tmp[j][r] += vec_dot_q_cuda(
                        vx, &y[j*stride_col_y + kby], kbx_offset + rowc[r]*stride_row_x + kbx, kqs);
                    if constexpr (has_fusion) {
                        if (use_gate) {
                            tmp_gate[j][r] += vec_dot_q_cuda(
                                vgate, &y[j*stride_col_y + kby], kbx_offset + rowc[r]*stride_row_x + kbx, kqs);
                        }
                    }
#endif
                }
            }
            }
#if defined(GGML_EXP_MMVQ_DEC_ADDR)
#pragma unroll
            for (int r = 0; r < rpl; ++r) {
                rowp[r] += bpi * mmvq_dec_blk_bytes<type>();
                if constexpr (has_fusion) {
                    rowp_g[r] += bpi * mmvq_dec_blk_bytes<type>();
                }
            }
#endif
        }
        }

#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
#pragma unroll
            for (int r = 0; r < rpl; ++r) {
                float result = up_ord ? mmvq_gcn2_group_sum<true>(tmp[j][r], 6)
                                      : mmvq_gcn2_group_sum<false>(tmp[j][r], 6);
                [[maybe_unused]] float gate_value = 0.0f;
                if constexpr (has_fusion) {
                    if (use_gate) {
                        gate_value = up_ord ? mmvq_gcn2_group_sum<true>(tmp_gate[j][r], 6)
                                        : mmvq_gcn2_group_sum<false>(tmp_gate[j][r], 6);
                    }
                }

                if (lane == 0 && rvalid[r]) {
                    if constexpr (has_fusion) {
                        result += x_biases[j][r];
                        if (use_gate) {
                            gate_value += gate_biases[j][r];
                            switch (active_glu) {
                                case GGML_GLU_OP_SWIGLU:
                                    result *= ggml_cuda_op_silu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_GEGLU:
                                    result *= ggml_cuda_op_gelu_single(gate_value);
                                    break;
                                case GGML_GLU_OP_SWIGLU_OAI:
                                    result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                    break;
                                default:
                                    result = result * gate_value;
                                    break;
                            }
                        }
                    }
                    dst_c[j*stride_col_dst + rows[r]] = result;
                }
            }
        }
    }

    if constexpr (!has_fusion) {
        GGML_UNUSED_VARS(use_gate, use_bias, use_gate_bias, active_glu, gate_bias, x_bias, ids_stride, channel_bias);
    }
}

template <ggml_type type, int c_ncols_dst, int rpl, int nwv>
static void mul_mat_vec_q_gcn2v2_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    constexpr bool use_y_lds = mmvq_t2050_use_y_lds(type, c_ncols_dst);
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int n_y_col = (64 / (qi / vdr)) * (qk / QK8_1);
    const size_t nbytes_shared = use_y_lds ? (size_t) c_ncols_dst * n_y_col * (2 * sizeof(int4) + sizeof(float)) : 0;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    if constexpr (c_ncols_dst == 1) {
        if (has_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_q_gcn2v2<type, c_ncols_dst, true, rpl, nwv>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    ggml_cuda_kernel_launch(mul_mat_vec_q_gcn2v2<type, c_ncols_dst, false, rpl, nwv>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

static int mmvq_gcn2v2_mask() {
    static const int mask = []() {
        const char * env = getenv("GGML_MMVQ_GCN2_V2");
        return env == nullptr ? 0xFF : (int) std::strtol(env, nullptr, 0);
    }();
    return mask;
}

static int mmvq_gcn2v2_bpc() {
    static const int bpc = []() {
        const char * env = getenv("GGML_MMVQ_GCN2_V2_BPC");
        return env == nullptr ? (int) GGML_EXP_MMVQ_GCN2_V2_BPC : std::atoi(env);
    }();
    return bpc;
}
#endif // defined(GGML_USE_HIP) && defined(GGML_EXP_MMVQ_GCN2) && defined(GGML_EXP_MMVQ_GCN2_IQ3V2)

template<ggml_type type>
static std::pair<dim3, dim3> calc_launch_params(
        const int ncols_dst, const int nrows_x, const int nchannels_dst, const int nsamples_or_ntokens,
        const int warp_size, const mmvq_parameter_table_id table_id, const bool small_k = false, const bool halve_iters = false) {
    const int nwarps = calc_nwarps(type, ncols_dst, table_id, small_k, halve_iters);
    const int rpb = calc_rows_per_block(type, ncols_dst, table_id, small_k, nwarps);
    const int64_t nblocks = (nrows_x + rpb - 1) / rpb;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_or_ntokens);
    const dim3 block_dims(warp_size, nwarps, 1);
    return {block_nums, block_dims};
}

template<ggml_type type, int c_ncols_dst, bool small_k = false, bool halve_iters = false>
static void mul_mat_vec_q_switch_fusion(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const int nbytes_shared,
        const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    if constexpr (c_ncols_dst == 1) {
        if (has_fusion) {
            const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
            ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, true, small_k, halve_iters>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q<type, c_ncols_dst, false, small_k, halve_iters>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

template <ggml_type type>
static void mul_mat_vec_q_moe_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x,
        const uint32_t stride_row_x, const uint32_t stride_col_y, const uint32_t stride_col_dst,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_stride,
        const int warp_size, const int nchannels_dst, cudaStream_t stream) {

    constexpr int rows_per_block = 2; // 2 gives best perf based on tuning
    const int64_t nblocks_rows = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks_rows, nchannels_dst + (fusion.shared_up != nullptr));
    const dim3 block_dims(warp_size, ncols_dst);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;

    if (has_fusion) {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, true>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    } else {
        ggml_cuda_kernel_launch(mul_mat_vec_q_moe<type, rows_per_block, false>, launch_params,
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride);
    }
}

#if defined(GGML_USE_HIP) && defined(GGML_EXP_MMVQ_GCN2)
// runtime kill switch for A/B runs with the same binary: GGML_MMVQ_GCN2=0
// >>> mmvq-travas (gerado por scripts/build-registry/mmvq-travas.py — NÃO EDITAR À MÃO)
// As travas do gcn2 como DADO (scripts/build-registry/mmvq-travas.json): cada uma restringe
// (tipo, ncols_dst, ids) e é liberada por env no MESMO binário (A/A e rollback). `padrao`
// diz o que vale com a env AUSENTE: "bloqueia" (padrão seguro histórico) ou "libera"
// (a trava é só KILL SWITCH: env=0 bloqueia — t2832, kernel bit-exato com o upstream).

// iquant_multi: t2813: i-quant no gcn2 SO' com ncols_dst == 1 (o plain); com 2..8 colunas (verify do MTP) o texto do RCO degenerava (512 tokens de 'de la mejor manera', grade False) e a trava devolvia paridade bit a bit. t2832: o multi-coluna dos i-quant passou a devolver os MESMOS bits do kernel upstream (mmvq_gcn2_group_sum<true>, ordem de reducao do warp_reduce_sum_sealed) e a trava deixa de ser necessaria -> padrao=libera; o que sobra e' o KILL SWITCH (env=0 volta a mandar o multi-coluna dos i-quant para o kernel upstream, A/A e rollback no MESMO binario).
// tipos=[iq2_s,iq2_xs,iq2_xxs,iq3_xxs,iq3_s,iq4_xs] ncols_dst={"min": 2} ids=any env=GGML_MMVQ_GCN2_MULTI (env=0 bloqueia; ausente libera)
static bool mmvq_travas_iquant_multi_ok(const ggml_type type, const int ncols_dst, const bool has_ids, const int ncols_x, const int nrows_x) {
    static const bool trava = []() {
        const char * e = getenv("GGML_MMVQ_GCN2_MULTI");
        return e != nullptr && std::atoi(e) == 0;   // = 0 LIGA a trava
    }();
    if (!trava) {
        return true;   // env ausente/!= 0: caminho do fork liberado (bit-exato com o upstream)
    }
    const bool tipo   = (type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_XS);
    const bool cols   = ncols_dst >= 2;
    const bool idok   = true;
    const bool forma  = true;
    return !(tipo && cols && idok && forma);
}

// q6k_multi: t2794: Q6_K denso no gcn2 so' com ncols_dst == 1; a forma 2048x32 fica de fora em qualquer caso (era a que mudava a cadeia gulosa do 35B).
// tipos=[q6_k] ncols_dst={"min": 2} ids=never env=GGML_MMVQ_GCN2_Q6K_MULTI (env=1 libera; ausente bloqueia)
static bool mmvq_travas_q6k_multi_ok(const ggml_type type, const int ncols_dst, const bool has_ids, const int ncols_x, const int nrows_x) {
    static const bool libera = []() {
        const char * e = getenv("GGML_MMVQ_GCN2_Q6K_MULTI");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (libera) {
        return true;   // trava desligada: caminho antigo liberado (A/A, rollback)
    }
    const bool tipo   = type == GGML_TYPE_Q6_K;
    const bool cols   = ncols_dst >= 2;
    const bool idok   = !has_ids;
    const bool forma  = !(ncols_x == 2048 && nrows_x == 32);
    return !(tipo && cols && idok && forma);
}

static bool mmvq_travas_ok(const ggml_type type, const int ncols_dst, const bool has_ids,
                           const int ncols_x, const int nrows_x) {
    return mmvq_travas_iquant_multi_ok(type, ncols_dst, has_ids, ncols_x, nrows_x) &&
           mmvq_travas_q6k_multi_ok(type, ncols_dst, has_ids, ncols_x, nrows_x);
}
// <<< mmvq-travas

static bool mmvq_gcn2_enabled() {
    static const bool enabled = []() {
        const char * env = getenv("GGML_MMVQ_GCN2");
        return env == nullptr || std::atoi(env) != 0;
    }();
    return enabled;
}


// t2813: `ncols_dst > 1` e' o verify do MTP (o alvo roda n_max+1 colunas de uma vez). Nesse caminho o
// gcn2 do fork divergiu em TRES rodadas (t2733 IQ3_S, t2776 IQ3_XXS/IQ4_XS/Q5_K, t2794 Q6_K) e o
// `exp15`/gcn2v2 reintroduziu IQ3_XXS/IQ2_*/IQ4_XS sem trava. Medido na t2813: o quant GSQ-RCO
// IQ3_XXS do Qwen4 com MTP degenera (512 tokens de "de la mejor manera...", grade False) e volta ao
// texto correto com `GGML_MMVQ_GCN2=0`. Regra minima que conserta sem tocar no plain: i-quant no gcn2
// SO' com ncols_dst == 1. K-quant (Q5_K/Q6_K) seguem como estavam.
//
// t2832: a trava deixa de ser necessaria — o multi-coluna dos i-quant agora devolve os MESMOS bits do
// kernel upstream (`mmvq_gcn2_group_sum<true>`, ordem de reducao do `warp_reduce_sum_sealed`), entao o
// caminho do fork e' indistinguivel do kernel para o qual a trava mandava, com o ganho de vazao de volta.
// O kill switch continua, com o sentido invertido: `GGML_MMVQ_GCN2_MULTI=0` volta a mandar o
// multi-coluna dos i-quant para o kernel upstream (A/A e rollback no MESMO binario).
static bool mmvq_gcn2_multi_iq() {
    static const bool on = []() {
        const char * e = getenv("GGML_MMVQ_GCN2_MULTI");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

#ifdef GGML_EXP_MMVQ_GCN2_Q6K
// t2787: Q6_K no caminho gcn2. Kill switch por tipo (`GGML_MMVQ_GCN2_Q6K=0` volta ao kernel generico
// com o MESMO binario) e a mesma cautela do IQ3_S (t2731/t2733): `ncols_dst > 1` (verify do MTP) so'
// com `GGML_MMVQ_GCN2_Q6K_MULTI=1`, porque e' nesse caminho que o gcn2 ja' divergiu noutros tipos.
// t2794: lista de EXCLUSAO por FORMA (`ncols_x x nrows_x`, separados por virgula) — o teste dirigido
// do item 2 do brief. No 35B a cadeia gulosa muda com o Q6_K no gcn2 e a pergunta e' *qual* forma
// diverge; com esta lista cada forma e' ligada/desligada isoladamente no MESMO binario, sem rebuild:
//   GGML_MMVQ_GCN2_Q6K_EXCL="2048x8192,4096x2048"   (desliga so' essas duas formas)
struct mmvq_q6k_excl {
    int n;
    int pair[16][2];
};

static const mmvq_q6k_excl & mmvq_gcn2_q6k_excl() {
    static const mmvq_q6k_excl e = [] {
        mmvq_q6k_excl x{};
        const char * s = getenv("GGML_MMVQ_GCN2_Q6K_EXCL");
        if (s != nullptr) {
            const char * p = s;
            while (*p != '\0' && x.n < 16) {
                int c = 0, r = 0;
                if (std::sscanf(p, "%dx%d", &c, &r) != 2) {
                    break;
                }
                x.pair[x.n][0] = c;
                x.pair[x.n][1] = r;
                ++x.n;
                const char * q = std::strchr(p, ',');
                if (q == nullptr) {
                    break;
                }
                p = q + 1;
            }
        }
        return x;
    }();
    return e;
}

static bool mmvq_gcn2_q6k_shape_excluded(const int ncols_x, const int nrows_x) {
    // t2794: a forma que muda a cadeia do 35B esta' BAKED (medida no item 2 desta rodada):
    //   `q6_K ncols_x=2048 nrows_x=32` -> com ela no gcn2 o dec512 do 35B mede `98dd17c0…`;
    //   excluindo-a (e SO' ela) o sha volta a `62c257d6…`, o da produção, com o tipo ligado em
    //   todas as outras formas. O Qwen4 nao tem nenhum tensor Q6_K com essa forma (as dele sao
    //   2048x512, 2048x8192, 256x8192, 4096x2048, 512x2048), entao o ganho dele nao perde nada.
    if (ncols_x == 2048 && nrows_x == 32) {
        return true;
    }
    const mmvq_q6k_excl & e = mmvq_gcn2_q6k_excl();
    for (int i = 0; i < e.n; ++i) {
        if (e.pair[i][0] == ncols_x && e.pair[i][1] == nrows_x) {
            return true;
        }
    }
    return false;
}

static bool mmvq_gcn2_q6k_ok(const int ncols_dst, const int ncols_x, const int nrows_x) {
    // t2794: DEFAULT-ON. A t2787 tinha deixado opt-in porque no 35B o mesmo bit mudava a cadeia
    // gulosa; esta rodada isolou a causa por FORMA (`q6_K 2048x32`, ver `..._shape_excluded`) e com
    // essa forma fora o 35B volta ao sha de producao com o tipo ligado nas outras (t2794-w4:
    // b94x1/b94x12 = `62c257d6…`, b94x2 = `98dd17c0…`). `GGML_MMVQ_GCN2_Q6K=0` continua sendo o
    // kill switch de runtime (A/A com o MESMO binario).
    static const bool enabled = []() {
        const char * e = getenv("GGML_MMVQ_GCN2_Q6K");
        return e == nullptr || std::atoi(e) != 0;
    }();
    static const bool multi = []() {
        const char * e = getenv("GGML_MMVQ_GCN2_Q6K_MULTI");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return enabled && (ncols_dst == 1 || multi) && !mmvq_gcn2_q6k_shape_excluded(ncols_x, nrows_x);
}
#endif // GGML_EXP_MMVQ_GCN2_Q6K

// t2787: host-side trace of which type/shape really took the gcn2 path, one line per unique key (cap 64).
// Only with GGML_MMVQ_GCN2_DEBUG=1; it is the evidence that a newly enabled type is engaged per shape.
static void mmvq_gcn2_note(const ggml_type type, const int ncols_x, const int nrows_x, const int ncols_dst) {
    static const bool dbg = getenv("GGML_MMVQ_GCN2_DEBUG") != nullptr;
    if (!dbg) {
        return;
    }
    static int seen_type[64];
    static int seen_cols[64];
    static int seen_rows[64];
    static int seen_dst[64];
    static int n_seen = 0;
    for (int q = 0; q < n_seen; ++q) {
        if (seen_type[q] == (int) type && seen_cols[q] == ncols_x && seen_rows[q] == nrows_x && seen_dst[q] == ncols_dst) {
            return;
        }
    }
    if (n_seen >= 64) {
        return;
    }
    seen_type[n_seen] = (int) type;
    seen_cols[n_seen] = ncols_x;
    seen_rows[n_seen] = nrows_x;
    seen_dst[n_seen]  = ncols_dst;
    ++n_seen;
    fprintf(stderr, "gcn2: %s ncols_x=%d nrows_x=%d ncols_dst=%d\n", ggml_type_name(type), ncols_x, nrows_x, ncols_dst);
}

template <ggml_type type, int c_ncols_dst, int rpl>
static void mul_mat_vec_q_gcn2_launch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const uint32_t ncols_x, const uint32_t nrows_x, const uint3 nchannels_y, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_col_dst, const uint3 channel_ratio, const uint32_t stride_channel_x,
        const uint32_t stride_channel_y, const uint32_t stride_channel_dst, const uint3 sample_ratio,
        const uint32_t stride_sample_x, const uint32_t stride_sample_y, const uint32_t stride_sample_dst,
        const dim3 & block_nums, const dim3 & block_dims, const uint32_t ids_stride, cudaStream_t stream) {

    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
    if constexpr (c_ncols_dst == 1) {
        if (has_fusion) {
            ggml_cuda_kernel_launch(mul_mat_vec_q_gcn2<type, c_ncols_dst, true, rpl>, launch_params,
                 vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            return;
        }
    }

    GGML_ASSERT(!has_fusion && "fusion only supported for ncols_dst=1");

    ggml_cuda_kernel_launch(mul_mat_vec_q_gcn2<type, c_ncols_dst, false, rpl>, launch_params,
        vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y, stride_row_x, stride_col_y, stride_col_dst,
        channel_ratio, stride_channel_x, stride_channel_y, stride_channel_dst,
        sample_ratio, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
}

// Handles ncols_dst <= 4 (dense or MUL_MAT_ID with 1 token) and MUL_MAT_ID with ncols_dst > 1 (MoE kernel).
template <ggml_type type>
static void mul_mat_vec_q_gcn2_switch(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const uint3 nchannels_y_fd, const uint3 channel_ratio_fd, const uint3 sample_ratio_fd,
        const int warp_size, const int ids_stride, cudaStream_t stream) {

    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr int lanes_per_blk = qi / vdr;

    const int lpr_log2 = mmvq_gcn2_lpr_log2(lanes_per_blk, ncols_x / qk);
    const int G        = warp_size >> lpr_log2;
    const int rpl      = G == 1 ? GGML_EXP_MMVQ_GCN2_RPL_FULL : GGML_EXP_MMVQ_GCN2_RPL_PACKED;
    const int64_t nblocks = (nrows_x + G*rpl - 1) / (G*rpl);

#if defined(GGML_EXP_MMVQ_GCN2_IQ3V2)
    if constexpr (mmvq_gcn2v2_type(type)) {
        if (lpr_log2 == 6 && !(ids != nullptr && ncols_dst > 1) &&
            (type != GGML_TYPE_IQ4_XS || mmvq_t2050_use_y_lds(type, ncols_dst))) {
            // full-wave rows: dedicated kernel (constexpr geometry, persistent tiles)
            const int bpc = mmvq_gcn2v2_bpc();

#define MMVQ_GCN2V2_CASE(NC) \
            case NC: { \
                constexpr int rpl2 = mmvq_t2050_use_y_lds(type, NC) ? GGML_EXP_MMVQ_T2050_RPL : GGML_EXP_MMVQ_GCN2_V2_RPL; \
                constexpr int nwv2 = mmvq_dec_nwv<type, NC>(); \
                const int64_t ntiles = (nrows_x + rpl2 - 1) / rpl2; \
                int64_t nb = (ntiles + nwv2 - 1) / nwv2; \
                if (bpc > 0) { \
                    nb = std::min<int64_t>(nb, (int64_t) bpc * ggml_cuda_info().devices[ggml_cuda_get_device()].nsm); \
                } \
                const dim3 grid2(nb, nchannels_dst, nsamples_dst); \
                const dim3 block2(warp_size, nwv2, 1); \
                mul_mat_vec_q_gcn2v2_launch<type, NC, rpl2, nwv2>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, \
                    stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, \
                    stride_sample_x, stride_sample_y, stride_sample_dst, grid2, block2, ids_stride, stream); \
            } break;

            switch (ncols_dst) {
                MMVQ_GCN2V2_CASE(1)
                MMVQ_GCN2V2_CASE(2)
                MMVQ_GCN2V2_CASE(3)
                MMVQ_GCN2V2_CASE(4)
                MMVQ_GCN2V2_CASE(5)
                MMVQ_GCN2V2_CASE(6)
                MMVQ_GCN2V2_CASE(7)
                MMVQ_GCN2V2_CASE(8)
                default:
                    GGML_ABORT("fatal error");
                    break;
            }
#undef MMVQ_GCN2V2_CASE
            GGML_UNUSED(nchannels_y);
            return;
        }
    }
#endif // defined(GGML_EXP_MMVQ_GCN2_IQ3V2)

    if (ids != nullptr && ncols_dst > 1) {
        const dim3 block_nums(nblocks, nchannels_dst);
        const dim3 block_dims(warp_size, ncols_dst);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
        if (rpl == 2) {
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe_gcn2<type, 2>, launch_params,
                vx, vy, ids, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride);
        } else {
            ggml_cuda_kernel_launch(mul_mat_vec_q_moe_gcn2<type, 1>, launch_params,
                vx, vy, ids, dst, ncols_x, nchannels_y_fd, nrows_x,
                stride_row_x, stride_col_y, stride_col_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                ncols_dst, ids_stride);
        }
        return;
    }

    const dim3 block_nums(nblocks, nchannels_dst, nsamples_dst);
    const dim3 block_dims(warp_size, 1, 1);

#define MMVQ_GCN2_CASE(NC) \
    case NC: \
        if (rpl == 2) { \
            mul_mat_vec_q_gcn2_launch<type, NC, 2>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, \
                stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, \
                stride_sample_x, stride_sample_y, stride_sample_dst, block_nums, block_dims, ids_stride, stream); \
        } else { \
            mul_mat_vec_q_gcn2_launch<type, NC, 1>(vx, vy, ids, fusion, dst, ncols_x, nrows_x, nchannels_y_fd, stride_row_x, stride_col_y, \
                stride_col_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd, \
                stride_sample_x, stride_sample_y, stride_sample_dst, block_nums, block_dims, ids_stride, stream); \
        } \
        break;

    switch (ncols_dst) {
        MMVQ_GCN2_CASE(1)
        MMVQ_GCN2_CASE(2)
        MMVQ_GCN2_CASE(3)
        MMVQ_GCN2_CASE(4)
        default:
            GGML_ABORT("fatal error");
            break;
    }
#undef MMVQ_GCN2_CASE

    GGML_UNUSED(nchannels_y);
}
#endif // defined(GGML_USE_HIP) && defined(GGML_EXP_MMVQ_GCN2)

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static bool ggml_cuda_mmvq_ring_enabled(int cc) {
    static const bool enabled = [] {
        const char * env = std::getenv("GGML_CUDA_MMVQ_CONTIG_RING");
        return !env || std::strcmp(env, "0") != 0;
    }();
    return enabled && GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) >= GGML_CUDA_CC_AMPERE;
}

template <bool padded_tail, ggml_type type, int c_ncols_dst, int rows_per_block, int nwarps, bool use_smem_grid, int nstages = 2, int preload = 0, bool flat_load = false>
static void mul_mat_vec_q_contig_ring_launch_cfg(
        const void * vx, const void * vy, float * dst,
        const int ncols_x, const int nrows_x,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_dst, const uint3 channel_ratio_fd, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_dst, const uint3 sample_ratio_fd, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        cudaStream_t stream) {
    constexpr int min_blk = 1;
    constexpr int smem = mmvq_contig_ring_smem_bytes<type, c_ncols_dst, rows_per_block, nwarps, nstages, use_smem_grid>();
    const int nblocks = (nrows_x + rows_per_block - 1) / rows_per_block;
    const dim3 block_nums(nblocks, nchannels_dst, nsamples_dst);
    const dim3 block_dims(32, nwarps, 1);
    const ggml_cuda_kernel_launch_params launch_params(block_nums, block_dims, smem, stream);
    ggml_cuda_kernel_launch(
        mul_mat_vec_q_contig_ring<type, c_ncols_dst, rows_per_block, nwarps, nstages, use_smem_grid, min_blk, preload, flat_load, padded_tail>, launch_params,
        vx, vy, dst,
        (uint32_t)ncols_x, (uint32_t)nrows_x,
        (uint32_t)stride_row_x, (uint32_t)stride_col_y, (uint32_t)stride_col_dst,
        channel_ratio_fd, (uint32_t)stride_channel_x, (uint32_t)stride_channel_y, (uint32_t)stride_channel_dst,
        sample_ratio_fd, (uint32_t)stride_sample_x, (uint32_t)stride_sample_y, (uint32_t)stride_sample_dst);
}

template <ggml_type type, int c_ncols_dst>
static void mul_mat_vec_q_contig_ring_launch(
        const void * vx, const void * vy, float * dst,
        const int ncols_x, const int nrows_x,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_dst, const uint3 channel_ratio_fd, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_dst, const uint3 sample_ratio_fd, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        bool padded_tail, cudaStream_t stream) {
    const auto launch = [&](auto padded) {
        constexpr bool use_smem_grid = (type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS);
        if constexpr (type == GGML_TYPE_Q4_K && c_ncols_dst == 1) {
            // Q4_K reads its rows naturally aligned; it has no second variant.
            mul_mat_vec_q_contig_ring_launch_cfg<false, type, c_ncols_dst, 8, 2, false, 2, 256, true>(
                vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                nchannels_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
            return;
        } else if constexpr (type == GGML_TYPE_IQ3_S) {
            if (c_ncols_dst > 1 && nrows_x == 6144) {
                mul_mat_vec_q_contig_ring_launch_cfg<decltype(padded)::value, type, c_ncols_dst, 4, 1, use_smem_grid>(
                    vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    nchannels_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
                return;
            }
        } else if constexpr (type == GGML_TYPE_IQ4_XS) {
            if (nrows_x <= 5120 && ncols_x <= 6144) {
                mul_mat_vec_q_contig_ring_launch_cfg<decltype(padded)::value, type, c_ncols_dst, 4, 1, use_smem_grid>(
                    vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
                    nchannels_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                    nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
                return;
            }
        }
        mul_mat_vec_q_contig_ring_launch_cfg<decltype(padded)::value, type, c_ncols_dst, 8, 1, use_smem_grid>(
            vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst,
            nchannels_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
            nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, stream);
    };
    if constexpr (type != GGML_TYPE_Q4_K) {
        if (padded_tail) {
            launch(std::true_type{});
            return;
        }
    }
    launch(std::false_type{});
}

template <ggml_type type>
static bool mul_mat_vec_q_contig_ring_try(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_dst, const uint3 channel_ratio_fd, const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_dst, const uint3 sample_ratio_fd, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int cc, bool padded_tail, cudaStream_t stream) {
    if constexpr (!ggml_cuda_mmvq_ring_quant(type)) {
        return false;
    } else {
        if (ids != nullptr) {
            return false;
        }
        if (fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
            fusion.x_scale != nullptr || fusion.gate_scale != nullptr || fusion.shared_up != nullptr ||
            fusion.shared_gate != nullptr || fusion.shared_dst != nullptr) {
            return false;
        }
        if (!ggml_cuda_mmvq_ring_enabled(cc)) {
            return false;
        }
        if (((uintptr_t)vx & 15) != 0 || ncols_x < QK_K || (ncols_x % QK_K) != 0 || nrows_x <= 0) {
            return false;
        }
        switch (ncols_dst) {
            case 1: mul_mat_vec_q_contig_ring_launch<type, 1>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, nchannels_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, padded_tail, stream); return true;
            case 2: mul_mat_vec_q_contig_ring_launch<type, 2>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, nchannels_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, padded_tail, stream); return true;
            case 3: mul_mat_vec_q_contig_ring_launch<type, 3>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, nchannels_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, padded_tail, stream); return true;
            case 4: mul_mat_vec_q_contig_ring_launch<type, 4>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, nchannels_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, padded_tail, stream); return true;
            case 5: mul_mat_vec_q_contig_ring_launch<type, 5>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, nchannels_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, padded_tail, stream); return true;
            case 6: mul_mat_vec_q_contig_ring_launch<type, 6>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, nchannels_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, padded_tail, stream); return true;
            case 7: mul_mat_vec_q_contig_ring_launch<type, 7>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, nchannels_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, padded_tail, stream); return true;
            case 8: mul_mat_vec_q_contig_ring_launch<type, 8>(vx, vy, dst, ncols_x, nrows_x, stride_row_x, stride_col_y, stride_col_dst, nchannels_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst, padded_tail, stream); return true;
            default: return false;
        }
    }
}

#endif

template <ggml_type type>
static void mul_mat_vec_q_switch_ncols_dst(
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, bool padded_tail = false) {

    GGML_ASSERT(ncols_x % ggml_blck_size(type) == 0);
    GGML_ASSERT(ncols_dst <= MMVQ_MAX_BATCH_SIZE);

    const uint3 nchannels_y_fd   = ids ? init_fastdiv_values(nchannels_y) : make_uint3(0, 0, 0);
    const uint3 channel_ratio_fd = ids ? make_uint3(0, 0, 0)              : init_fastdiv_values(nchannels_dst / nchannels_x);
    const uint3 sample_ratio_fd  = init_fastdiv_values(nsamples_dst  / nsamples_x);

    const int device = ggml_cuda_get_device();
    const int                     cc        = ggml_cuda_info().devices[device].cc;
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const mmvq_parameter_table_id table_id  = get_device_table_id(cc);

    const bool has_ids = ids != nullptr;

    // How the K loop divides up at the baseline block width, both decisions below use these.
    constexpr int qk                    = ggml_cuda_type_traits<type>::qk;
    constexpr int qi                    = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr                   = get_vdr_mmvq(type);
    const int     blocks_per_row_x      = ncols_x / qk;
    const int     blocks_per_iter_1warp = vdr * warp_size / qi;

    const auto should_use_small_k = [&](int c_ncols_dst) {
        // When K is small, increase rows_per_block to match nwarps so each warp has more work to do
        // Trigger when the full thread block covers all K blocks in a single loop iteration and few threads remain idle.
        const int  nwarps = calc_nwarps(type, c_ncols_dst, table_id);
        bool       use    = nwarps > 1 && blocks_per_row_x < nwarps * blocks_per_iter_1warp;

        constexpr std::array<ggml_type, 2> iq_slow_turing = {
            GGML_TYPE_IQ3_XXS,
            GGML_TYPE_IQ3_S,
        };
        constexpr std::array<ggml_type, 8> iq_slow_other = {
            GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M,   GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS,
            GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S,   GGML_TYPE_IQ4_XS,
        };
        constexpr std::array<ggml_type, 3> slow_pascal = {
            GGML_TYPE_IQ3_S,
            GGML_TYPE_Q2_K,
            GGML_TYPE_Q3_K,
        };

        const bool is_nvidia_turing_plus  = GGML_CUDA_CC_IS_NVIDIA(cc) && cc >= GGML_CUDA_CC_TURING;
        const bool is_nvidia_pascal_older = GGML_CUDA_CC_IS_NVIDIA(cc) && cc < GGML_CUDA_CC_VOLTA;

        if (is_nvidia_turing_plus) {
            if (ncols_dst == 1 &&
                    std::find(iq_slow_turing.begin(), iq_slow_turing.end(), type) != iq_slow_turing.end()) {
                use = false;
            }
        } else if ((ncols_dst == 1 && std::find(iq_slow_other.begin(), iq_slow_other.end(), type) != iq_slow_other.end()) ||
                (is_nvidia_pascal_older && std::find(slow_pascal.begin(), slow_pascal.end(), type) != slow_pascal.end()) ||
                GGML_CUDA_CC_IS_RDNA(cc)) {
            use = false;
        }

        return use;
    };

    // Whether doubling nwarps pays off on the ncols_dst == 1 path, where K sets the K loop trip count.
    const auto should_halve_iters = [&] {
        if (table_id != MMVQ_PARAMETERS_GB10) {
            return false;
        }

        // Expert rows are gathered per token, so a wider block adds reduction work without reuse.
        if (has_ids) {
            return false;
        }

        const int blocks_per_iter = calc_nwarps(type, 1, table_id) * blocks_per_iter_1warp;
        const int iters           = (blocks_per_row_x + blocks_per_iter - 1) /  blocks_per_iter;
        const int iters_wide      = (blocks_per_row_x + blocks_per_iter * 2 - 1) / (blocks_per_iter * 2);

        // An odd trip count leaves half the wider block idle for its last iteration, that tail is
        // only affordable once the loop is long enough to dilute it to an eighth of the work (observation).
        const int idle = iters_wide * 2 - iters;

        return idle * 8 <= iters_wide * 2;
    };
#if defined(GGML_USE_HIP) && defined(GGML_EXP_MMVQ_GCN2) && defined(GGML_EXP_MMVQ_GCN2_IQ3V2)
    // The fork kernel predates upstream shared-expert fusion and SWIGLU_CLAMP.
    // Keep those extended epilogues on the native kernel rather than silently dropping them.
    const bool gcn2_fusion_ok = !fusion.shared_up && !fusion.x_scale && !fusion.gate_scale &&
        fusion.glu_op != GGML_GLU_OP_SWIGLU_CLAMP;
    // exp15: sub-4-bit i-quants and Q2_K on the gcn2 path, switchable per type at runtime (GGML_MMVQ_GCN2_V2 mask)
    if constexpr (mmvq_gcn2v2_type(type)) {
        const bool t2050_yl = mmvq_t2050_use_y_lds(type, ncols_dst) && !has_ids &&
            blocks_per_row_x >= (warp_size / (qi / vdr));
        const bool q4k_ok = (type != GGML_TYPE_Q4_K) ||
            ((ncols_dst == 1
#if defined(GGML_EXP_MMVQ_T2050_Q4K_N3_GCN2)
              || ncols_dst == 3
#endif
              || t2050_yl) && !has_ids);
        const bool iq4xs_ok = (type != GGML_TYPE_IQ4_XS) || t2050_yl;
        // t2731/t2733 (portado na t2777 para a linhagem de producao r9): IQ3_S nao reproduz o
        // guloso com ncols_dst > 1. No par (qwen4exp UD-IQ3_S, verify do MTP n-max 2) o tokens_sha
        // do spec divergia do plain e desligar SO o bit do IQ3_S em GGML_MMVQ_GCN2_V2 (0xFD)
        // devolvia a paridade bit a bit; desligar so IQ3_XXS (0xFE) ou so Q4_K (0xBF) NAO devolvia.
        // O IQ3_S do Qwen4 so aparece em tensores de expert (ffn_*_exps), ou seja, sempre
        // ncols_dst > 1 no verify — o GGUF do 35B nao tem IQ3_S, entao o 35B nao passa por aqui.
        // Fica restrito a ncols_dst == 1 (o plain); GGML_MMVQ_GCN2_IQ3S_MULTI=1 reabre para A/B.
        static const bool iq3s_multi = [] {
            const char * e = getenv("GGML_MMVQ_GCN2_IQ3S_MULTI");
            return e != nullptr && std::atoi(e) != 0;
        }();
        const bool iq3s_ok = (type != GGML_TYPE_IQ3_S) || ncols_dst == 1 || iq3s_multi;
        const bool iq_multi_ok = ncols_dst == 1 || mmvq_gcn2_multi_iq();
        if (gcn2_fusion_ok && GGML_CUDA_CC_IS_GCN(cc) && warp_size == 64 &&
            ((ncols_dst <= 4 || has_ids) || t2050_yl) &&
            mmvq_gcn2_enabled() && q4k_ok && iq4xs_ok && iq3s_ok &&
            iq_multi_ok &&
            mmvq_travas_ok(type, ncols_dst, has_ids, ncols_x, nrows_x) &&
            (mmvq_gcn2v2_mask() & mmvq_gcn2v2_bit(type))) {
            mul_mat_vec_q_gcn2_switch<type>(
                vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst,
                stride_row_x, stride_col_y, stride_col_dst,
                nchannels_y, nchannels_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                nchannels_y_fd, channel_ratio_fd, sample_ratio_fd,
                warp_size, ids_stride, stream);
            return;
        }
    }
#endif // exp15
#if defined(GGML_USE_HIP) && defined(GGML_EXP_MMVQ_GCN2)
    if constexpr (mmvq_gcn2_supported_type(type)) {
        // t2776 (MI50/gfx906): com MUL_MAT_ID (MoE) e MAIS DE UMA coluna — o verify do MTP roda
        // ncols_dst = 3 — o kernel `gcn2` devolve lixo no qwen4exp (P01/P02/C01 com rep8 0,82-0,97,
        // 512 tokens sem EOS, na MI50 sozinha; na RX gfx1100 e no par com `GGML_MMVQ_GCN2=0` sai
        // correto). E' a mesma classe do IQ3_S da t2733, agora no caminho GENERICO (IQ3_XXS/IQ4_XS/
        // Q5_K de expert). Fica restrito a ncols_dst == 1, onde o plain ja' era bit-identico;
        // `GGML_MMVQ_GCN2_MOE_MULTI=1` reabre o caminho para A/B e para quem derivar o kernel.
        static const bool moe_multi = [] {
            const char * e = getenv("GGML_MMVQ_GCN2_MOE_MULTI");
            return e != nullptr && std::atoi(e) != 0;
        }();
        const bool moe_multi_ok = !has_ids || ncols_dst == 1 || moe_multi;
#ifdef GGML_EXP_MMVQ_GCN2_Q6K
        const bool q6k_ok = (type != GGML_TYPE_Q6_K) || (!has_ids && mmvq_gcn2_q6k_ok(ncols_dst, ncols_x, nrows_x));
#else
        const bool q6k_ok = true;
#endif
        if (!fusion.shared_up && !fusion.x_scale && !fusion.gate_scale && fusion.glu_op != GGML_GLU_OP_SWIGLU_CLAMP &&
            GGML_CUDA_CC_IS_GCN(cc) && warp_size == 64 && (ncols_dst <= 4 || has_ids) && moe_multi_ok && q6k_ok &&
            (type != GGML_TYPE_IQ4_XS || ncols_dst == 1 || mmvq_gcn2_multi_iq()) &&
            mmvq_gcn2_enabled()) {
            mmvq_gcn2_note(type, ncols_x, nrows_x, ncols_dst);
            mul_mat_vec_q_gcn2_switch<type>(
                vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst,
                stride_row_x, stride_col_y, stride_col_dst,
                nchannels_y, nchannels_dst,
                stride_channel_x, stride_channel_y, stride_channel_dst,
                nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst,
                nchannels_y_fd, channel_ratio_fd, sample_ratio_fd,
                warp_size, ids_stride, stream);
            return;
        }
    }
#endif // defined(GGML_USE_HIP) && defined(GGML_EXP_MMVQ_GCN2)


    if (has_ids && ncols_dst > 1) {
        // Multi-token MUL_MAT_ID path - dedicated MoE kernel
        mul_mat_vec_q_moe_launch<type>(
            vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, nrows_x,
            stride_row_x, stride_col_y, stride_col_dst,
            stride_channel_x, stride_channel_y, stride_channel_dst,
            ncols_dst, ids_stride, warp_size, nchannels_dst, stream);
        return;
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (mul_mat_vec_q_contig_ring_try<type>(
            vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst,
            stride_row_x, stride_col_y, stride_col_dst,
            nchannels_dst, channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
            nsamples_dst, sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
            cc, padded_tail, stream)) {
        return;
    }
    if constexpr (type == GGML_TYPE_IQ3_S) {
        // Quantized IQ3_S uses q8_1 MMVQ, not floating-point MMVF or MMQ.
        const bool eligible = cc == 860 && ggml_cuda_highest_compiled_arch(cc) == 860 && warp_size == 32 &&
            table_id == MMVQ_PARAMETERS_GENERIC && !has_ids && stride_col_dst == nrows_x &&
            !fusion.gate && !fusion.x_bias && !fusion.gate_bias && !fusion.x_scale && !fusion.gate_scale &&
            !fusion.shared_up && !fusion.shared_gate && !fusion.shared_dst;
        const int rows = mmvq_ilrows_select(mmvq_ilrows_runtime_mode(), type, ncols_dst, nrows_x, eligible);
        if (rows) {
            const auto launch = [&](auto cols_tag, auto rows_tag) {
                constexpr int cols = decltype(cols_tag)::value;
                constexpr int tile = decltype(rows_tag)::value;
                const dim3 grid(nrows_x / tile, nchannels_dst, nsamples_dst);
                const dim3 block(warp_size, calc_nwarps(type, cols, table_id));
                const auto params = ggml_cuda_kernel_launch_params(grid, block, 0, stream);
                ggml_cuda_kernel_launch(mul_mat_vec_q<type, cols, false, false, false, tile>, params,
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride);
            };
            const auto launch_cols = [&](auto cols) {
                if (rows == 1) {
                    launch(cols, std::integral_constant<int, 1>{});
                } else {
                    launch(cols, std::integral_constant<int, 4>{});
                }
            };
            switch (ncols_dst) {
                case 2: launch_cols(std::integral_constant<int, 2>{}); return;
                case 3: launch_cols(std::integral_constant<int, 3>{}); return;
                case 4: launch_cols(std::integral_constant<int, 4>{}); return;
                case 5: launch_cols(std::integral_constant<int, 5>{}); return;
                case 6: launch_cols(std::integral_constant<int, 6>{}); return;
                case 7: launch_cols(std::integral_constant<int, 7>{}); return;
                case 8: launch_cols(std::integral_constant<int, 8>{}); return;
            }
        }
    }
#endif

    switch (ncols_dst) {
        case 1: {
            // static, else MSVC lambda capture breaks the constexpr uses below
            static constexpr int c_ncols_dst = 1;

            // Tag types keep the flags compile-time, so __launch_bounds__ matches what is launched.
            const auto launch = [&](auto small_k_tag, auto halve_iters_tag) {
                constexpr bool c_small_k = decltype(small_k_tag)::value;
                // Types the table does not promote would compile a second, identical kernel.
                constexpr bool c_promoted =
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, true) !=
                    calc_nwarps(type, c_ncols_dst, MMVQ_PARAMETERS_GB10, false, false);

                constexpr bool c_halve_iters = decltype(halve_iters_tag)::value && c_promoted;

                const std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst + (fusion.shared_up != nullptr),
                                                                              nsamples_dst, warp_size, table_id, c_small_k, c_halve_iters);
                mul_mat_vec_q_switch_fusion<type, c_ncols_dst, c_small_k, c_halve_iters>(
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                    channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst, sample_ratio_fd,
                    stride_sample_x, stride_sample_y, stride_sample_dst, dims.first, dims.second, 0, ids_stride,
                    stream);
            };

            if (should_use_small_k(c_ncols_dst)) {
                launch(std::true_type{},  std::false_type{});
            } else if (should_halve_iters()) {
                launch(std::false_type{}, std::true_type{});
            } else {
                launch(std::false_type{}, std::false_type{});
            }
        } break;
        case 2: {
            constexpr int c_ncols_dst = 2;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 3: {
            constexpr int c_ncols_dst = 3;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 4: {
            constexpr int c_ncols_dst = 4;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 5: {
            constexpr int c_ncols_dst = 5;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 6: {
            constexpr int c_ncols_dst = 6;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 7: {
            constexpr int c_ncols_dst = 7;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        case 8: {
            constexpr int c_ncols_dst = 8;
            std::pair<dim3, dim3> dims = calc_launch_params<type>(c_ncols_dst, nrows_x, nchannels_dst, nsamples_dst, warp_size, table_id);
            mul_mat_vec_q_switch_fusion<type, c_ncols_dst>(vx, vy, ids, fusion, dst, ncols_x, nchannels_y_fd, stride_row_x, stride_col_y, stride_col_dst,
                 channel_ratio_fd, stride_channel_x, stride_channel_y, stride_channel_dst,
                 sample_ratio_fd, stride_sample_x, stride_sample_y, stride_sample_dst,
                 dims.first, dims.second, 0, ids_stride, stream);
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}
static void mul_mat_vec_q_switch_type(
        const void * vx, const ggml_type type_x, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device fusion, float * dst,
        const int ncols_x, const int nrows_x, const int ncols_dst,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int nchannels_x, const int nchannels_y, const int nchannels_dst,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int nsamples_x, const int nsamples_dst, const int stride_sample_x, const int stride_sample_y, const int stride_sample_dst,
        const int ids_stride, cudaStream_t stream, [[maybe_unused]] bool padded_tail) {
    switch (type_x) {
        case GGML_TYPE_Q1_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q1_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_1>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q8_0>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_MXFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_MXFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_NVFP4:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_NVFP4>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_Q2_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q2_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q3_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q4_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q5_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_Q6_K>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ2_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_XXS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_IQ1_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_IQ1_M:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ1_M>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_NL>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ4_XS>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_vec_q_switch_ncols_dst<GGML_TYPE_IQ3_S>
                (vx, vy, ids, fusion, dst, ncols_x, nrows_x, ncols_dst, stride_row_x, stride_col_y, stride_col_dst,
                 nchannels_x, nchannels_y, nchannels_dst, stride_channel_x, stride_channel_y, stride_channel_dst,
                 nsamples_x, nsamples_dst, stride_sample_x, stride_sample_y, stride_sample_dst, ids_stride, stream, padded_tail);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_mul_mat_vec_q_impl(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion, ggml_cuda_pool_alloc<char> * shared_q8) {
    GGML_ASSERT(!shared_q8 || (!ids && !fusion));
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    GGML_ASSERT(!ids || ne12 <= MMVQ_MAX_BATCH_SIZE);

    const int32_t *  ids_d = ids ? (const int32_t *)  ids->data : nullptr;
    float         *  dst_d =       (float         *)  dst->data;

    ggml_cuda_mm_fusion_args_device fusion_local{};

    if (fusion) {
        const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
        GGML_ASSERT( !ids || dst->ne[2] <= get_mmvq_mmid_max_batch(src0->type, cc));
        GGML_ASSERT(  ids || dst->ne[1] == 1);
        // Scale fusion is only allowed for NVFP4 currently as the cost of checking this at run-time in the prologue is
        // non-negligible for some models such as gpt-oss-20b
        GGML_ASSERT((fusion->x_scale == nullptr && fusion->gate_scale == nullptr) || src0->type == GGML_TYPE_NVFP4);

        if (fusion->shared_up) {
            GGML_ASSERT(ids && fusion->gate && fusion->shared_gate && fusion->shared_dst);
            GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias && !fusion->x_scale && !fusion->gate_scale);
            GGML_ASSERT(ne11 == 1 && ne03 == 1 && ne13 == 1);
            GGML_ASSERT(fusion->shared_up->type == src0->type && fusion->shared_gate->type == src0->type);
            GGML_ASSERT(ggml_are_same_shape(fusion->shared_up, fusion->shared_gate));
            GGML_ASSERT(ggml_is_contiguous(fusion->shared_up) && ggml_is_contiguous(fusion->shared_gate));
            GGML_ASSERT(fusion->shared_up->ne[0] == ne00 && fusion->shared_up->ne[1] == ne01);
            GGML_ASSERT(fusion->shared_up->nb[1] == nb01 && ggml_is_matrix(fusion->shared_up));
            GGML_ASSERT(fusion->shared_dst->type == GGML_TYPE_F32 && ggml_is_contiguous(fusion->shared_dst));
            GGML_ASSERT(fusion->shared_dst->ne[0] == ne0 && fusion->shared_dst->ne[1] == ne2);
            fusion_local.shared_up   = fusion->shared_up->data;
            fusion_local.shared_gate = fusion->shared_gate->data;
            fusion_local.shared_dst  = (float *) fusion->shared_dst->data;
            fusion_local.shared_stride_col_dst = fusion->shared_dst->nb[1] / ts_dst;
        }

        if (fusion->x_bias) {
            GGML_ASSERT(fusion->x_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->x_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->x_bias->ne[1] == src0->ne[2]);
            fusion_local.x_bias = fusion->x_bias->data;
        }
        if (fusion->gate) {
            GGML_ASSERT(fusion->gate->type == src0->type && ggml_are_same_stride(fusion->gate, src0));
            fusion_local.gate = fusion->gate->data;
        }
        if (fusion->gate_bias) {
            GGML_ASSERT(fusion->gate_bias->type == GGML_TYPE_F32);
            GGML_ASSERT(fusion->gate_bias->ne[0] == dst->ne[0]);
            GGML_ASSERT(!ids || fusion->gate_bias->ne[1] == src0->ne[2]);
            fusion_local.gate_bias = fusion->gate_bias->data;
        }
        if (fusion->x_scale) {
            GGML_ASSERT(fusion->x_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->x_scale));
            GGML_ASSERT(ggml_nelements(fusion->x_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.x_scale = fusion->x_scale->data;
        }
        if (fusion->gate_scale) {
            GGML_ASSERT(fusion->gate_scale->type == GGML_TYPE_F32);
            GGML_ASSERT(ggml_is_contiguous(fusion->gate_scale));
            GGML_ASSERT(ggml_nelements(fusion->gate_scale) == (ids ? src0->ne[2] : 1));
            fusion_local.gate_scale = fusion->gate_scale->data;
        }
        fusion_local.glu_op = fusion->glu_op;
        fusion_local.glu_limit = fusion->glu_limit;
    }

    // If src0 is a temporary compute buffer, clear any potential padding.
    if (ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        const size_t size_data  = ggml_nbytes(src0);
        const size_t size_alloc = ggml_backend_buffer_get_alloc_size(src0->buffer, src0);
        if (size_alloc > size_data) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            CUDA_CHECK(cudaMemsetAsync((char *) src0->data + size_data, 0, size_alloc - size_data, stream));
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);
#ifdef GGML_EXP_COLA
    // t2692: the glued norm/activation kernel already wrote src1's q8_1 blocks (cola-q8.cu) in the
    // layout this call would produce, so the separate quantize kernel is elided.
    const char * cola_q8 = (!ids && shared_q8 == nullptr) ? ggml_cuda_cola_pending_q8(ctx, src1) : nullptr;
#endif
    ggml_cuda_pool_alloc<char> local_q8(ctx.pool());
    auto & src1_q8_1 = shared_q8 ? *shared_q8 : local_q8;
#ifdef GGML_EXP_COLA
    if (cola_q8 == nullptr)
#endif
    if (src1_q8_1.get() == nullptr) {
        src1_q8_1.alloc(ne13*ne12 * ne11*ne10_padded * sizeof(block_q8_1)/QK8_1);
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;
        quantize_row_q8_1_cuda(src1->data, src1->type, src1_q8_1.get(), ne10, s11, s12, s13, ne10_padded, ne11, ne12, ne13, stream);
    }
#ifdef GGML_EXP_COLA
    const char * src1_q8_1_d = cola_q8 != nullptr ? cola_q8 : src1_q8_1.get();
#else
    const char * src1_q8_1_d = src1_q8_1.get();
#endif

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s11 = ne10_padded / QK8_1;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const int64_t s12 = ne11*s11;
    const int64_t s13 = ne12*s12;

    // For MUL_MAT_ID the memory layout is different than for MUL_MAT:
    const int64_t ncols_dst          = ids ? ne2  : ne1;
    const int64_t nchannels_y        = ids ? ne11 : ne12;
    const int64_t nchannels_dst      = ids ? ne1  : ne2;
    const int64_t stride_col_dst     = ids ? s2   : s1;
    const int64_t stride_col_y       = ids ? s12  : s11;
    const int64_t stride_channel_dst = ids ? s1   : s2;
    const int64_t stride_channel_y   = ids ? s11  : s12;

    const int64_t ids_stride = ids ? ids->nb[1] / ggml_type_size(ids->type) : 0;

    bool padded_tail = false;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static const bool padded_enabled = [] {
        const char * env = std::getenv("GGML_CUDA_MMVQ_RING_PADDED");
        return !env || std::strcmp(env, "0") != 0;
    }();
    padded_tail = padded_enabled && !ids && ncols_dst <= MMVQ_MAX_BATCH_SIZE &&
        ggml_cuda_mmvq_ring_has_padding(src0);
#endif

    mul_mat_vec_q_switch_type(
        src0->data, src0->type, src1_q8_1_d, ids_d, fusion_local, dst_d, ne00,
        ne01,              ncols_dst,     s01, stride_col_y,     stride_col_dst,
        ne02, nchannels_y, nchannels_dst, s02, stride_channel_y, stride_channel_dst,
        ne03,              ne3,           s03, s13,              s3,               ids_stride, stream, padded_tail);
}

void ggml_cuda_mul_mat_vec_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1,
        const ggml_tensor * ids, ggml_tensor * dst, const ggml_cuda_mm_fusion_args_host * fusion) {
    ggml_cuda_mul_mat_vec_q_impl(ctx, src0, src1, ids, dst, fusion, nullptr);
}

void ggml_cuda_mul_mat_vec_q_share_pair(ggml_backend_cuda_context & ctx, ggml_tensor * a, ggml_tensor * b) {
    ggml_cuda_pool_alloc<char> shared(ctx.pool());
    ggml_cuda_mul_mat_vec_q_impl(ctx, a->src[0], a->src[1], nullptr, a, nullptr, &shared);
    ggml_cuda_mul_mat_vec_q_impl(ctx, b->src[0], b->src[1], nullptr, b, nullptr, &shared);
}

void ggml_cuda_op_mul_mat_vec_q(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    const int64_t ne00 = src0->ne[0];
    const int64_t row_diff = row_high - row_low;

    const int64_t ne10 = src1->ne[0];
    GGML_ASSERT(ne10 % QK8_1 == 0);

    const int64_t ne0 = dst->ne[0];

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // nrows_dst == nrows of the matrix that the kernel writes into
    const int64_t nrows_dst = id == ctx.device ? ne0 : row_diff;

    const int stride_row_x = ne00 / ggml_blck_size(src0->type);
    const int stride_col_y = src1_padded_row_size / QK8_1;

    ggml_cuda_mm_fusion_args_device fusion_local{};
    mul_mat_vec_q_switch_type(
        src0_dd_i, src0->type, src1_ddq_i, nullptr, fusion_local, dst_dd_i, ne00, row_diff, src1_ncols, stride_row_x, stride_col_y, nrows_dst,
        1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, stream, false);

    GGML_UNUSED_VARS(src1, dst, src1_ddf_i, src1_ncols, src1_padded_row_size);
}
