#pragma once

// A2 layer kernels: tile across frames for Full, across time for Lite.
// Inspired by Mihir Shrivastava's nam-runtime-x86-turbo (MIT):
// https://github.com/MihirShrivastav/nam-runtime-x86-turbo
// This implementation uses the existing NAM Core ring and packed weights;
// no additional persistent buffers, weight caches or audio-thread allocations.
#include <algorithm>
#include <cstdlib>
#include <cstring>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#define NAM_A2_TURBO_TARGET __declspec(noinline)
#else
#define NAM_A2_TURBO_TARGET __attribute__((target("avx2,fma"), noinline))
#endif
#define NAM_A2_TURBO_X86 1
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#define NAM_A2_TURBO_NEON 1
#endif

namespace nam::wavenet::a2_simd {
struct LayerView {
  const float* const* history; // one contiguous window per tap, input channels interleaved
  const float* weights;       // [tap][input][output]
  const float* bias;
  const float* mixin;
  const float* residual;
  const float* residualBias;
  const float* condition;
  float* state;
  float* head;
  int taps;
  int frames;
};

inline bool DetectAVX2() noexcept {
#if defined(NAM_A2_TURBO_X86)
#if defined(_MSC_VER)
  int r[4]{};
  __cpuid(r, 0);
  if (r[0] < 7) return false;
  __cpuidex(r, 1, 0);
  const unsigned ecx = static_cast<unsigned>(r[2]);
  if ((ecx & ((1u<<12)|(1u<<27)|(1u<<28))) != ((1u<<12)|(1u<<27)|(1u<<28))) return false;
  if ((_xgetbv(0) & 6) != 6) return false;
  __cpuidex(r, 7, 0);
  return (static_cast<unsigned>(r[1]) & (1u<<5)) != 0;
#else
  __builtin_cpu_init();
  return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
#else
  return false;
#endif
}

// Evaluate at module initialization, not on the audio thread.
// Escape hatch for parity/benchmarking and conservative deployments.
inline const bool enabled = [] {
  const char* off = std::getenv("NAM_DISABLE_A2_TURBO");
  return !(off && std::strcmp(off, "1") == 0);
}();
inline const bool avx2 = enabled && DetectAVX2();

#if defined(NAM_A2_TURBO_X86)
template<int T>
NAM_A2_TURBO_TARGET inline void FullTile(const LayerView& v, int f) noexcept {
  __m256 accum[T];
  const __m256 bias = _mm256_loadu_ps(v.bias), mix = _mm256_loadu_ps(v.mixin);
  for (int u=0; u<T; ++u)
    accum[u] = _mm256_fmadd_ps(mix, _mm256_set1_ps(v.condition[f+u]), bias);
  for (int k=0; k<v.taps; ++k) {
    const float* w = v.weights + k*64;
    const float* h = v.history[k] + f*8;
    __m256 part[T];
    const __m256 w0 = _mm256_loadu_ps(w);
    for (int u=0; u<T; ++u) part[u] = _mm256_mul_ps(w0, _mm256_set1_ps(h[u*8]));
    for (int c=1; c<8; ++c) {
      const __m256 wc = _mm256_loadu_ps(w+c*8);
      for (int u=0; u<T; ++u) part[u] = _mm256_fmadd_ps(wc,_mm256_set1_ps(h[u*8+c]),part[u]);
    }
    for (int u=0; u<T; ++u) accum[u] = _mm256_add_ps(accum[u],part[u]);
  }
  const __m256 zero = _mm256_setzero_ps(), slope = _mm256_set1_ps(.01f);
  for (int u=0; u<T; ++u) {
    const __m256 z = accum[u];
    const __m256 a = _mm256_blendv_ps(z,_mm256_mul_ps(z,slope),_mm256_cmp_ps(z,zero,_CMP_LT_OQ));
    float* h = v.head+(f+u)*8;
    _mm256_storeu_ps(h,_mm256_add_ps(_mm256_loadu_ps(h),a));
    alignas(32) float activation[8];
    _mm256_store_ps(activation,a);
    __m256 res = _mm256_loadu_ps(v.residualBias);
    for (int c=0; c<8; ++c)
      res = _mm256_fmadd_ps(_mm256_loadu_ps(v.residual+c*8),_mm256_set1_ps(activation[c]),res);
    float* s = v.state+(f+u)*8;
    _mm256_storeu_ps(s,_mm256_add_ps(_mm256_loadu_ps(s),res));
  }
}
NAM_A2_TURBO_TARGET inline void FullAVX(const LayerView& v) noexcept {
  int f=0;
  for (; f+6<=v.frames; f+=6) FullTile<6>(v,f);
  for (; f<v.frames; ++f) FullTile<1>(v,f);
}

NAM_A2_TURBO_TARGET inline void LiteAVX(const LayerView& v) noexcept {
  const __m256i index = _mm256_setr_epi32(0,3,6,9,12,15,18,21);
  const __m256 zero = _mm256_setzero_ps(), slope = _mm256_set1_ps(.01f);
  for (int f=0; f<v.frames; f+=8) {
    const int n=std::min(8,v.frames-f);
    alignas(32) float tail[8]{};
    const float* cond=v.condition+f;
    if (n<8) { std::memcpy(tail,cond,n*sizeof(float)); cond=tail; }
    const __m256 x=_mm256_loadu_ps(cond);
    __m256 a[3];
    for (int o=0;o<3;++o)
      a[o]=_mm256_fmadd_ps(_mm256_set1_ps(v.mixin[o]),x,_mm256_set1_ps(v.bias[o]));
    for (int k=0;k<v.taps;++k) {
      const float* h=v.history[k]+f*3;
      const float* w=v.weights+k*9;
      for (int c=0;c<3;++c) {
        __m256 q;
        if (n==8) q=_mm256_i32gather_ps(h+c,index,4);
        else {
          alignas(32) float p[8]{};
          for (int u=0;u<n;++u) p[u]=h[u*3+c];
          q=_mm256_load_ps(p);
        }
        for (int o=0;o<3;++o)
          a[o]=_mm256_fmadd_ps(_mm256_set1_ps(w[c*3+o]),q,a[o]);
      }
    }
    alignas(32) float act[3][8], res[3][8];
    for (int o=0;o<3;++o) {
      a[o]=_mm256_blendv_ps(a[o],_mm256_mul_ps(a[o],slope),_mm256_cmp_ps(a[o],zero,_CMP_LT_OQ));
      _mm256_store_ps(act[o],a[o]);
    }
    for (int o=0;o<3;++o) {
      __m256 r=_mm256_set1_ps(v.residualBias[o]);
      for (int c=0;c<3;++c)
        r=_mm256_fmadd_ps(_mm256_set1_ps(v.residual[c*3+o]),a[c],r);
      _mm256_store_ps(res[o],r);
    }
    for (int u=0;u<n;++u) for (int o=0;o<3;++o) {
      const int i=(f+u)*3+o;
      v.head[i]+=act[o][u];
      v.state[i]+=res[o][u];
    }
  }
}
#endif

#if defined(NAM_A2_TURBO_NEON)
template<int T>
inline void FullNeonTile(const LayerView& v,int f) noexcept {
  float32x4_t a[T][2];
  for (int u=0;u<T;++u) for (int p=0;p<2;++p)
    a[u][p]=vfmaq_n_f32(vld1q_f32(v.bias+4*p),vld1q_f32(v.mixin+4*p),v.condition[f+u]);
  for (int k=0;k<v.taps;++k) {
    const float* w=v.weights+k*64;
    const float* h=v.history[k]+f*8;
    float32x4_t part[T][2];
    for(int u=0;u<T;++u) for(int p=0;p<2;++p)
      part[u][p]=vmulq_n_f32(vld1q_f32(w+p*4),h[u*8]);
    for(int c=1;c<8;++c) for(int p=0;p<2;++p) {
      const auto wc=vld1q_f32(w+c*8+p*4);
      for(int u=0;u<T;++u) part[u][p]=vfmaq_n_f32(part[u][p],wc,h[u*8+c]);
    }
    for(int u=0;u<T;++u) for(int p=0;p<2;++p) a[u][p]=vaddq_f32(a[u][p],part[u][p]);
  }
  for(int u=0;u<T;++u) {
    float activation[8];
    for(int p=0;p<2;++p) {
      const auto z=a[u][p];
      const auto act=vbslq_f32(vcltq_f32(z,vdupq_n_f32(0)),vmulq_n_f32(z,.01f),z);
      vst1q_f32(activation+p*4,act);
      float* h=v.head+(f+u)*8+p*4;
      vst1q_f32(h,vaddq_f32(vld1q_f32(h),act));
    }
    for(int p=0;p<2;++p) {
      auto r=vld1q_f32(v.residualBias+p*4);
      for(int c=0;c<8;++c) r=vfmaq_n_f32(r,vld1q_f32(v.residual+c*8+p*4),activation[c]);
      float* s=v.state+(f+u)*8+p*4;
      vst1q_f32(s,vaddq_f32(vld1q_f32(s),r));
    }
  }
}
inline void FullNeon(const LayerView& v) noexcept {
  int f=0;
  for(;f+4<=v.frames;f+=4) FullNeonTile<4>(v,f);
  for(;f<v.frames;++f) FullNeonTile<1>(v,f);
}
inline void LiteNeon(const LayerView& v) noexcept {
  for(int f=0;f<v.frames;f+=4) {
    const int n=std::min(4,v.frames-f);
    float pad[4]{};
    const float* cond=v.condition+f;
    if(n<4) {std::memcpy(pad,cond,n*sizeof(float));cond=pad;}
    const auto x=vld1q_f32(cond);
    float32x4_t a[3];
    for(int o=0;o<3;++o) a[o]=vfmaq_n_f32(vdupq_n_f32(v.bias[o]),x,v.mixin[o]);
    for(int k=0;k<v.taps;++k) {
      const float* h=v.history[k]+f*3;
      float tail[12]{};
      if(n<4) {std::memcpy(tail,h,n*3*sizeof(float));h=tail;}
      const auto q=vld3q_f32(h);
      const float* w=v.weights+k*9;
      for(int c=0;c<3;++c) for(int o=0;o<3;++o) a[o]=vfmaq_n_f32(a[o],q.val[c],w[c*3+o]);
    }
    float32x4x3_t act{},res{};
    for(int o=0;o<3;++o)
      act.val[o]=vbslq_f32(vcltq_f32(a[o],vdupq_n_f32(0)),vmulq_n_f32(a[o],.01f),a[o]);
    for(int o=0;o<3;++o) {
      auto r=vdupq_n_f32(v.residualBias[o]);
      for(int c=0;c<3;++c) r=vfmaq_n_f32(r,act.val[c],v.residual[c*3+o]);
      res.val[o]=r;
    }
    if(n==4) {
      auto h=vld3q_f32(v.head+f*3),s=vld3q_f32(v.state+f*3);
      for(int o=0;o<3;++o) {h.val[o]=vaddq_f32(h.val[o],act.val[o]);s.val[o]=vaddq_f32(s.val[o],res.val[o]);}
      vst3q_f32(v.head+f*3,h);vst3q_f32(v.state+f*3,s);
    } else {
      float h[12],s[12];vst3q_f32(h,act);vst3q_f32(s,res);
      for(int i=0;i<n*3;++i) {v.head[f*3+i]+=h[i];v.state[f*3+i]+=s[i];}
    }
  }
}
#endif

template<int Channels>
inline bool Process(const LayerView& v) noexcept {
#if defined(NAM_A2_TURBO_X86)
  if (avx2) {
    if constexpr(Channels==8) {FullAVX(v);return true;}
    if constexpr(Channels==3) {LiteAVX(v);return true;}
  }
#elif defined(NAM_A2_TURBO_NEON)
  if (enabled) {
    if constexpr(Channels==8) {FullNeon(v);return true;}
    if constexpr(Channels==3) {LiteNeon(v);return true;}
  }
#endif
  return false;
}
} // namespace nam::wavenet::a2_simd

#undef NAM_A2_TURBO_TARGET
#undef NAM_A2_TURBO_X86
#undef NAM_A2_TURBO_NEON
