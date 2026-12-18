#pragma once

// Keep the Core's multichannel partition scheduler, prewarm, and sample-rate
// conversion; allow the FFT implementation itself to be compared with PFFFT,
// adapted from AudioDsp's RealFFT (see THIRD_PARTY/AudioDsp-LICENSE.txt).
#include <unsupported/Eigen/FFT>
#include <algorithm>
#include <complex>
#include <memory>
#include <stdexcept>
#ifdef NAM_ENABLE_PFFFT
#include "../Dependencies/pffft/pffft.h"
#endif

namespace nam
{
class LinearFFTBackend
{
public:
  using Complex = std::complex<float>;
  void Prepare(int size, bool pffft)
  {
#ifdef NAM_ENABLE_PFFFT
    if (pffft)
    {
      _setup.reset(pffft_new_setup(size, PFFFT_REAL));
      if (!_setup) throw std::runtime_error("PFFFT does not support requested FFT size");
      _time.reset(static_cast<float*>(pffft_aligned_malloc(size * sizeof(float))));
      _spectrum.reset(static_cast<float*>(pffft_aligned_malloc(size * sizeof(float))));
      _work.reset(static_cast<float*>(pffft_aligned_malloc(size * sizeof(float))));
      if (!_time || !_spectrum || !_work) throw std::bad_alloc();
      return;
    }
#else
    if (pffft) throw std::runtime_error("Core was built without NAM_ENABLE_PFFFT");
#endif
    _eigen.SetFlag(Eigen::FFT<float>::HalfSpectrum);
  }

  void fwd(Complex* output, const float* input, int size)
  {
#ifdef NAM_ENABLE_PFFFT
    if (_setup)
    {
      // std::vector storage is not guaranteed to meet PFFFT's alignment.
      std::copy_n(input, size, _time.get());
      pffft_transform_ordered(_setup.get(), _time.get(), _spectrum.get(), _work.get(), PFFFT_FORWARD);
      const float* bins = _spectrum.get();
      output[0] = {bins[0], 0.f};
      output[size / 2] = {bins[1], 0.f};
      for (int i = 1; i < size / 2; ++i) output[i] = {bins[2*i], bins[2*i+1]};
      return;
    }
#endif
    _eigen.fwd(output, input, size);
  }

  void inv(float* output, const Complex* input, int size)
  {
#ifdef NAM_ENABLE_PFFFT
    if (_setup)
    {
      float* bins = _spectrum.get();
      bins[0] = input[0].real();
      bins[1] = input[size / 2].real();
      for (int i = 1; i < size / 2; ++i)
      {
        bins[2*i] = input[i].real();
        bins[2*i+1] = input[i].imag();
      }
      pffft_transform_ordered(_setup.get(), bins, _time.get(), _work.get(), PFFFT_BACKWARD);
      const float scale = 1.f / size; // Eigen normalizes inverse; PFFFT does not.
      for (int i = 0; i < size; ++i) output[i] = _time.get()[i] * scale;
      return;
    }
#endif
    _eigen.inv(output, input, size);
  }

private:
  Eigen::FFT<float> _eigen;
#ifdef NAM_ENABLE_PFFFT
  struct SetupDeleter { void operator()(PFFFT_Setup* p) const { pffft_destroy_setup(p); } };
  struct Free { void operator()(float* p) const { pffft_aligned_free(p); } };
  std::unique_ptr<PFFFT_Setup, SetupDeleter> _setup;
  std::unique_ptr<float, Free> _time, _spectrum, _work;
#endif
};
} // namespace nam
