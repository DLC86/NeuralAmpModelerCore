#pragma once

// Adapted from Mike Oliphant's NeuralAudio MatMul.h (MIT), based on NAM Core
// PR #277. See THIRD_PARTY/NeuralAudio-LICENSE.txt. The caller supplies one
// contiguous window per tap, so both existing ring layouts remain usable.
#include <Eigen/Core>
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

namespace nam::tiled
{
inline bool Enabled() noexcept
{
  const char* mode = std::getenv("NAM_CONV_BACKEND");
  return mode && std::strcmp(mode, "tiled") == 0;
}

constexpr int Width(int rows)
{
  int width = 1;
  while (width < rows) width *= 2;
  return width;
}

#if defined(EIGEN_VECTORIZE_AVX)
inline constexpr int TileFrames = 8;
#else
inline constexpr int TileFrames = 4;
#endif

template<int Rows, int Frames>
inline void Tile(const float* const* windows, const float* weights, const float* bias,
                 float* output, int cin, int cout, int taps, int frame)
{
  constexpr int width = Width(Rows);
  using Best = typename Eigen::internal::find_best_packet<float, width>::type;
  using Packet = std::conditional_t<(Eigen::internal::unpacket_traits<Best>::size <= width), Best, float>;
  constexpr int packetSize = Eigen::internal::unpacket_traits<Packet>::size;
  constexpr int packets = width / packetSize;
  Packet acc[Frames][packets];
  for (int f = 0; f < Frames; ++f)
    for (int p = 0; p < packets; ++p)
      acc[f][p] = Eigen::internal::ploadu<Packet>(bias + p * packetSize);

  for (int k = 0; k < taps; ++k)
  {
    const float* in = windows[k] + static_cast<size_t>(frame) * cin;
    for (int c = 0; c < cin; ++c, weights += width)
    {
      Packet w[packets];
      for (int p = 0; p < packets; ++p)
        w[p] = Eigen::internal::ploadu<Packet>(weights + p * packetSize);
      for (int f = 0; f < Frames; ++f)
      {
        const Packet x = Eigen::internal::pset1<Packet>(in[f * cin + c]);
        for (int p = 0; p < packets; ++p)
          acc[f][p] = Eigen::internal::pmadd(w[p], x, acc[f][p]);
      }
    }
  }
  for (int f = 0; f < Frames; ++f)
  {
    float* out = output + static_cast<size_t>(frame + f) * cout;
    if constexpr (Rows == width)
      for (int p = 0; p < packets; ++p)
        Eigen::internal::pstoreu(out + p * packetSize, acc[f][p]);
    else
    {
      float scratch[width];
      for (int p = 0; p < packets; ++p)
        Eigen::internal::pstoreu(scratch + p * packetSize, acc[f][p]);
      std::copy_n(scratch, Rows, out);
    }
  }
}

template<int Rows>
inline void Panel(const float* const* windows, const float* weights, const float* bias,
                  float* output, int cin, int cout, int taps, int frames)
{
  int f = 0;
  for (; f + TileFrames <= frames; f += TileFrames)
    Tile<Rows, TileFrames>(windows, weights, bias, output, cin, cout, taps, f);
  for (; f < frames; ++f)
    Tile<Rows, 1>(windows, weights, bias, output, cin, cout, taps, f);
}

// Padded panels, each [tap][input][output]. Allocate only during setup;
// repack in-place after a weight update without altering the ring history.
class PackedConvolution
{
public:
  void Prepare(int cin, int cout, int taps)
  {
    _cin = cin; _cout = cout; _taps = taps;
    const int padded = (cout / 8) * 8 + (cout % 8 ? Width(cout % 8) : 0);
    _weights.assign(static_cast<size_t>(padded) * cin * taps, 0.f);
    _bias.assign(padded, 0.f);
  }
  template<class GetWeight, class GetBias>
  void Pack(GetWeight getWeight, GetBias getBias)
  {
    size_t base = 0;
    for (int row = 0; row < _cout; row += 8)
    {
      const int rows = std::min(8, _cout - row), width = Width(rows);
      for (int r = 0; r < rows; ++r)
      {
        _bias[row + r] = getBias(row + r);
        for (int k = 0; k < _taps; ++k)
          for (int c = 0; c < _cin; ++c)
            _weights[base + (static_cast<size_t>(k) * _cin + c) * width + r] = getWeight(k, row + r, c);
      }
      base += static_cast<size_t>(width) * _cin * _taps;
    }
  }
  void Process(const float* const* windows, float* output, int frames) const
  {
    size_t base = 0;
    for (int row = 0; row < _cout; row += 8)
    {
      const int rows = std::min(8, _cout - row), width = Width(rows);
      const float* w = _weights.data() + base;
      const float* b = _bias.data() + row;
#define NAM_TILED_PANEL(N) case N: Panel<N>(windows,w,b,output+row,_cin,_cout,_taps,frames); break
      switch (rows)
      {
        NAM_TILED_PANEL(1); NAM_TILED_PANEL(2); NAM_TILED_PANEL(3); NAM_TILED_PANEL(4);
        NAM_TILED_PANEL(5); NAM_TILED_PANEL(6); NAM_TILED_PANEL(7); NAM_TILED_PANEL(8);
      }
#undef NAM_TILED_PANEL
      base += static_cast<size_t>(width) * _cin * _taps;
    }
  }
private:
  int _cin=0, _cout=0, _taps=0;
  std::vector<float> _weights, _bias;
};
} // namespace nam::tiled
