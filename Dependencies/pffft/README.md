# pffft

The library files of pffft (https://github.com/marton78/pffft), copied unchanged from tag **v1.3.2**
(commit 74d3570c5f291814454447888ae6bcc4d986b4e3): `src/pffft.c`, `src/pffft_double.c`, `src/pffft_common.c`,
`src/pffft_priv_impl.h`, `src/simd/*.h`, `include/pffft/pffft.h`, `include/pffft/pffft_double.h` and `LICENSE.txt`.
Headers are flattened into this folder. To update, copy the same files from a newer tag and update this file.

pffft picks its SIMD at compile time: SSE (float) and SSE2 (double) on x86-64, AVX for double when the compiler
targets it, NEON on Arm. License: BSD-style (FFTPACK / UCAR), see LICENSE.txt and AudioDsp's THIRD-PARTY-NOTICES.txt.
