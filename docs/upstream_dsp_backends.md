# Experimental upstream DSP backend comparison

This branch is based on the existing planar Core; production defaults are unchanged.
No plugin needs to adopt this branch until numerical parity and performance are established.

## Selection

- Existing default: specialized planar A2 (including native runtime ISA dispatch).
- `NAM_DISABLE_A2_PLANAR=1`: existing A2 interleaved fast path.
- `NAM_CONV_BACKEND=tiled`: experimental output-channel SIMD panels with
  multi-frame register reuse, adapted from NeuralAudio's tiled convolution.
  Static A2 Full/Lite use a dedicated fixed-shape path. Compatible static
  A2 architectures with per-layer Tanh/Fasttanh also use it, respecting the
  configured Core activation (including the existing fast-tanh/LUT selection).
  The generic Conv1D path uses the same tiled kernel for ungrouped, non-depthwise
  convolutions; unsupported shapes retain the existing paths. Weight updates
  repack existing allocations, never reset history; delta terms preserve their
  existing evaluation. The original FiLM/HyperA2 shape detector is unchanged.
- `NAM_DISABLE_A2_ARM_SPECIALIZED=1`: disable automatic Cortex-A72/A76
  selection, retaining generic NEON. An explicit `NAM_A2_PLANAR_ISA=...`
  benchmark override still takes priority.
- Configure `-DNAM_ENABLE_PFFFT=ON` to compile the optional PFFFT dependency.
  Linear model config `"implementation": "pffft"` uses the Core's established
  zero-latency non-uniform partition schedule with PFFFT transforms instead of
  Eigen FFT. The original direct/FFT engines, channel routing, resampling, and
  prewarm remain unchanged; Auto retains its existing policy. Consumers that
  build Core directly must explicitly compile/link the two PFFFT C files and
  define `NAM_ENABLE_PFFFT` and `PFFFT_STATIC_DEFINE` to expose this choice.
  This is not a wholesale replacement with AudioDsp's convolution scheduler.

The Core already pins the same Eigen revision (5.0.1, bc3b3987) and identical nlohmann JSON 3.12.0 header as the imported NeuralAudio version. Sequential already exists in Core, so neither dependency nor container implementation is duplicated.

Environment switches are for model construction/setup, not for modifying models
already processing audio. All new choices are opt-in. The comparison targets
are built explicitly and do not enter the normal default build.

## Reproducing

```sh
cmake -S . -B build-comparison -DCMAKE_BUILD_TYPE=Release -DNAM_ENABLE_PFFFT=ON
cmake --build build-comparison --target bench_upstream_backends --parallel 3
./build-comparison/tools/bench_upstream_backends --verify-only
./build-comparison/tools/bench_upstream_backends --blocks 25000 > timing.csv
python tools/summarize_upstream_backends.py timing.csv
```

The GitHub workflow builds native x86-64/ARM64 on Linux, Intel/Apple Silicon
on macOS, and x64 Windows. Within each job the existing and candidate backends
use the same compiler flags and signal. Real A2 Full/Lite submodels from the
repository, generic A1/WaveNet, synthetic Tanh/Fasttanh variants, and Linear
responses of 128–48000 taps are compared. A2 includes 16/32/64/128 host frames,
2x time scaling and changing weights (including the weight-ramp update time).
Each benchmark records mean, median, P99/P99.9/P99.99, max, deadline misses,
real-time factor, and max absolute correctness error. Numerical checks use
variable-size blocks, nonzero prewarm, and 2x scaling/resampling. Regression
steps include FiLMA2 and polyphase/time-scale parity. The scheduler/VM makes
tail latency noisy; these are core measurements, not DAW callback timings.
A72/A76 forced schedules on ARM runners are not Raspberry Pi measurements.

## Credits

Tiled panel convolution adapted from [NeuralAudio](https://github.com/mikeoliphant/NeuralAudio)
(Mike Oliphant, MIT; original attribution to NAM Core PR #277), and PFFFT
from the PFFFT distribution used by [AudioDsp](https://github.com/mikeoliphant/AudioDsp)
(commit 48cf792). See THIRD_PARTY and Dependencies/pffft/LICENSE.txt.
