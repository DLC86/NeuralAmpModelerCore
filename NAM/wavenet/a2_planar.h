#pragma once
// Shared planar A2 time-lane kernels; the previous engine remains available.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <vector>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#define A2P_X86 1
#elif (defined(__aarch64__) && defined(__ARM_NEON)) || defined(_M_ARM64)
#include <arm_neon.h>
#define A2P_NEON 1
#endif
namespace nam::wavenet::a2_planar {
template<int C> struct Ring {
  static constexpr int pad=7;
  std::vector<float> data;
  int size=0,mask=0,stride=0,position=0,mirror=0;
  void prepare(int lookback,int maxFrames) {
    mirror=maxFrames+pad; size=1;
    while(size<lookback+mirror) size*=2;
    mask=size-1; stride=size+mirror; position=lookback;
    data.assign(static_cast<size_t>(C)*stride,0.f);
  }
  float* write() noexcept {return data.data()+position;}
  int offset(int back) const noexcept {return (position-back)&mask;}
  void sync(int n) noexcept {
    const int first=std::min(n,size-position);
    for(int c=0;c<C;++c) {
      float* p=data.data()+static_cast<size_t>(c)*stride;
      if(first<n) std::memcpy(p,p+size,static_cast<size_t>(n-first)*sizeof(float));
      std::memcpy(p+size,p,static_cast<size_t>(mirror)*sizeof(float));
    }
  }
  void advance(int n) noexcept {position=(position+n)&mask;}
  void fill(const std::array<float,C>& values) noexcept {
    for(int c=0;c<C;++c) std::fill_n(data.data()+static_cast<size_t>(c)*stride,stride,values[c]);
  }
};
struct LayerView {
  const float* history; int stride; const int* offsets; int taps;
  const float *condition,*alpha;
  const float *weights,*bias,*mixin,*residual,*residualBias;
  const float *weightsDelta,*biasDelta,*mixinDelta,*residualDelta,*residualBiasDelta;
  bool convRamps,residualRamps,first,last;
  float *head,*next; int headStride,nextStride;
};
template<int C> struct HeadView {
  const float* history; int stride; const int* offsets;
  const std::array<float,C>* weights;
  const std::array<float,C>* weightsDelta;
  float bias,biasDelta,scale,scaleDelta;
  const float* alpha; float* output;
};
#if defined(_MSC_VER) && !defined(__clang__)
#define A2P_TARGET(x)
#define A2P_ALWAYS_INLINE __forceinline
#define A2P_NOINLINE __declspec(noinline)
#else
#define A2P_TARGET(x) __attribute__((target(x)))
#define A2P_ALWAYS_INLINE inline __attribute__((always_inline))
#define A2P_NOINLINE __attribute__((noinline))
#endif
#define A2P_NAME(x) scalar_##x
#define A2P_INLINE static A2P_ALWAYS_INLINE 
#define A2P_ENTRY static A2P_NOINLINE 
#define A2P_VEC float
#define A2P_WIDTH 1
#define A2P_LOAD(p) (*(p))
#define A2P_STORE(p,v) (*(p)=(v))
#define A2P_SPLAT(x) (x)
#define A2P_ADD(a,b) ((a)+(b))
#define A2P_MUL(a,b) ((a)*(b))
#define A2P_MAX(a,b) ((a)>(b)?(a):(b))
#define A2P_MADD(c,a,b) ((c)+(a)*(b))
#define A2P_LITE_TILE 2
#define A2P_FULL_TILE 1
#include "a2_planar_kernel.h"
#if defined(A2P_X86)
#define A2P_NAME(x) sse2_##x
#define A2P_INLINE static A2P_ALWAYS_INLINE 
#define A2P_ENTRY static A2P_NOINLINE 
#define A2P_VEC __m128
#define A2P_WIDTH 4
#define A2P_LOAD(p) _mm_loadu_ps(p)
#define A2P_STORE(p,v) _mm_storeu_ps(p,v)
#define A2P_SPLAT(x) _mm_set1_ps(x)
#define A2P_ADD(a,b) _mm_add_ps(a,b)
#define A2P_MUL(a,b) _mm_mul_ps(a,b)
#define A2P_MAX(a,b) _mm_max_ps(a,b)
#define A2P_MADD(c,a,b) _mm_add_ps(c,_mm_mul_ps(a,b))
#define A2P_LITE_TILE 2
#define A2P_FULL_TILE 1
#include "a2_planar_kernel.h"
#endif
#if defined(A2P_X86)
#define A2P_NAME(x) avx_##x
#define A2P_INLINE static A2P_ALWAYS_INLINE A2P_TARGET("avx")
#define A2P_ENTRY static A2P_NOINLINE A2P_TARGET("avx")
#define A2P_VEC __m256
#define A2P_WIDTH 8
#define A2P_LOAD(p) _mm256_loadu_ps(p)
#define A2P_STORE(p,v) _mm256_storeu_ps(p,v)
#define A2P_SPLAT(x) _mm256_set1_ps(x)
#define A2P_ADD(a,b) _mm256_add_ps(a,b)
#define A2P_MUL(a,b) _mm256_mul_ps(a,b)
#define A2P_MAX(a,b) _mm256_max_ps(a,b)
#define A2P_MADD(c,a,b) _mm256_add_ps(c,_mm256_mul_ps(a,b))
#define A2P_LITE_TILE 2
#define A2P_FULL_TILE 1
#include "a2_planar_kernel.h"
#endif
#if defined(A2P_X86)
#define A2P_NAME(x) avx2_##x
#define A2P_INLINE static A2P_ALWAYS_INLINE A2P_TARGET("avx2,fma")
#define A2P_ENTRY static A2P_NOINLINE A2P_TARGET("avx2,fma")
#define A2P_VEC __m256
#define A2P_WIDTH 8
#define A2P_LOAD(p) _mm256_loadu_ps(p)
#define A2P_STORE(p,v) _mm256_storeu_ps(p,v)
#define A2P_SPLAT(x) _mm256_set1_ps(x)
#define A2P_ADD(a,b) _mm256_add_ps(a,b)
#define A2P_MUL(a,b) _mm256_mul_ps(a,b)
#define A2P_MAX(a,b) _mm256_max_ps(a,b)
#define A2P_MADD(c,a,b) _mm256_fmadd_ps(a,b,c)
#define A2P_LITE_TILE 2
#define A2P_FULL_TILE 1
#include "a2_planar_kernel.h"
#endif
#if defined(A2P_NEON)
#define A2P_NAME(x) neon_##x
#define A2P_INLINE static A2P_ALWAYS_INLINE 
#define A2P_ENTRY static A2P_NOINLINE 
#define A2P_VEC float32x4_t
#define A2P_WIDTH 4
#define A2P_LOAD(p) vld1q_f32(p)
#define A2P_STORE(p,v) vst1q_f32(p,v)
#define A2P_SPLAT(x) vdupq_n_f32(x)
#define A2P_ADD(a,b) vaddq_f32(a,b)
#define A2P_MUL(a,b) vmulq_f32(a,b)
#define A2P_MAX(a,b) vmaxq_f32(a,b)
#define A2P_MADD(c,a,b) vfmaq_f32(c,a,b)
#define A2P_LITE_TILE 4
#define A2P_FULL_TILE 2
#include "a2_planar_kernel.h"
#endif

enum class ISA { Scalar,SSE2,AVX,AVX2,NEON };
inline ISA BestISA() noexcept {
#if defined(A2P_X86)
#if defined(_MSC_VER) && !defined(__clang__)
  int r[4]={}; __cpuid(r,0); const int leaves=r[0];
  __cpuidex(r,1,0); const unsigned ecx=static_cast<unsigned>(r[2]);
  if ((ecx & ((1u<<27)|(1u<<28)))==((1u<<27)|(1u<<28)) && (_xgetbv(0)&6)==6) {
    if(leaves>=7 && (ecx&(1u<<12))) {__cpuidex(r,7,0);if(static_cast<unsigned>(r[1])&(1u<<5))return ISA::AVX2;}
    return ISA::AVX;
  }
#else
  __builtin_cpu_init();
  if(__builtin_cpu_supports("avx2")&&__builtin_cpu_supports("fma"))return ISA::AVX2;
  if(__builtin_cpu_supports("avx"))return ISA::AVX;
#endif
  return ISA::SSE2;
#elif defined(A2P_NEON)
  return ISA::NEON;
#else
  return ISA::Scalar;
#endif
}
template<int C> struct Backend {
  void (*layer)(const LayerView&,int,bool) noexcept;
  void (*head)(const HeadView<C>&,int) noexcept;
  ISA isa;
};
template<int C> inline Backend<C> GetBackend(ISA isa) noexcept {
#if defined(A2P_X86)
  if(isa==ISA::AVX2)return {avx2_layer<C>,avx2_head<C>,isa};
  if(isa==ISA::AVX)return {avx_layer<C>,avx_head<C>,isa};
  if(isa==ISA::SSE2)return {sse2_layer<C>,sse2_head<C>,isa};
#elif defined(A2P_NEON)
  if(isa==ISA::NEON)return {neon_layer<C>,neon_head<C>,isa};
#else
  (void)isa;
#endif
  return {scalar_layer<C>,scalar_head<C>,ISA::Scalar};
}
inline bool Enabled() noexcept {
  const char* off=std::getenv("NAM_DISABLE_A2_PLANAR");
  const char* turbo=std::getenv("NAM_DISABLE_A2_TURBO");
  return !(off&&std::strcmp(off,"1")==0)&&!(turbo&&std::strcmp(turbo,"1")==0);
}
inline ISA SelectedISA() noexcept {
  const ISA best=BestISA();
  const char* force=std::getenv("NAM_A2_PLANAR_ISA");
  if(force) {
    if(std::strcmp(force,"scalar")==0)return ISA::Scalar;
#if defined(A2P_X86)
    if(std::strcmp(force,"sse2")==0)return ISA::SSE2;
    if(std::strcmp(force,"avx")==0&&(best==ISA::AVX||best==ISA::AVX2))return ISA::AVX;
#endif
  }
  return best;
}
#undef A2P_TARGET
#undef A2P_ALWAYS_INLINE
#undef A2P_NOINLINE
#undef A2P_X86
#undef A2P_NEON
}
