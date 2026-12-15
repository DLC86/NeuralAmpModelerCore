# Experimental planar A2 backend

The draft uses planar histories with power-of-two indexing and mirrored tails.
Time-lane tiling and explicit register unrolling are adapted from
[TONE3000 nam-a2-engine](https://github.com/tone-3000/nam-a2-engine)
at 69e58b70d9c1bbc76befe88be1ecf23bf3603db3 (MIT).

- AVX2+FMA, AVX, SSE2, AArch64 NEON and portable scalar dispatch.
- Direct residual writes, vectorized head, padded vector tails.
- Mutable weights, per-sample alpha ramp, zero matrix-delta skip.
- Existing time scaling, strided processing and phase clones; optional
  Full-model frame OpenMP.
- Constant-input prewarm calculates the steady state without running the
  full receptive field.

Set NAM_DISABLE_A2_PLANAR=1 before model construction to use the previous
interleaved engine. NAM_DISABLE_A2_TURBO=1 disables both SIMD experiments.
NAM_A2_PLANAR_ISA=scalar, sse2 or avx allows safe lower-ISA diagnostics.

Cortex-A72 and Cortex-A76 both use AArch64 NEON. Board-specific tile tuning
and real hardware performance measurements remain follow-up work. No speedup
is claimed until parity and same-model benchmarks have passed.
