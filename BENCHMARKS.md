# Benchmarks

Public API benchmark record. Doc comments state the decision and the
mechanism, then point at this file.

Benchmark hygiene: interleave base and new in one session and keep an
unchanged 1.00x control. Benchmarks are not CI correctness checks.

## Cauchy square inverse

Time per call of the `cauchy_inverse` group: the closed form writing a row-major element slice (`closed_form`, `Cauchy::inverse_into_scratch`), the closed form writing a `gfm` matrix (`closed_form_matrix`, `Cauchy::inverse_into_matrix_scratch`), and `gfm`'s `Ple` elimination, each producing a full `k × k` inverse of `Cauchy::indexed(k, k)`.

| Field | Geometry | Alder Lake `closed_form` (µs) | Alder Lake `closed_form_matrix` (µs) | Alder Lake `Ple` (µs) | Willow Cove `closed_form` (µs) | Willow Cove `closed_form_matrix` (µs) | Willow Cove `Ple` (µs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GF(2^8) | k = 4 | 0.194 | 0.196 | 0.216 | 0.292 | 0.292 | 0.369 |
| GF(2^8) | k = 8 | 0.785 | 0.797 | 0.919 | 1.194 | 1.203 | 1.529 |
| GF(2^8) | k = 16 | 3.474 | 3.543 | 4.652 | 5.656 | 5.717 | 7.524 |
| GF(2^8) | k = 32 | 16.481 | 16.789 | 27.618 | 24.665 | 24.962 | 41.375 |
| GF(2^8) | k = 64 | 71.466 | 72.755 | 192.890 | 102.800 | 103.890 | 290.420 |
| Mersenne31 | k = 4 | 2.171 | 2.796 | 1.950 | 3.331 | 4.156 | 2.814 |
| Mersenne31 | k = 8 | 4.378 | 5.840 | 5.046 | 6.996 | 8.882 | 7.297 |
| Mersenne31 | k = 16 | 10.307 | 13.434 | 18.138 | 17.107 | 21.037 | 25.981 |
| Mersenne31 | k = 32 | 28.535 | 34.929 | 96.562 | 48.625 | 56.297 | 134.080 |
| Mersenne31 | k = 64 | 90.714 | 103.750 | 659.320 | 156.230 | 170.180 | 887.440 |
| Goldilocks | k = 4 | 4.437 | 5.741 | 3.787 | 6.342 | 8.048 | 5.438 |
| Goldilocks | k = 8 | 8.543 | 11.583 | 8.779 | 12.304 | 16.270 | 12.943 |
| Goldilocks | k = 16 | 18.459 | 24.954 | 25.434 | 26.953 | 35.385 | 39.827 |
| Goldilocks | k = 32 | 46.174 | 59.523 | 214.720 | 67.106 | 84.294 | 302.070 |
| Goldilocks | k = 64 | 132.060 | 158.770 | 1623.100 | 189.650 | 223.600 | 2261.100 |

## Fused erasure recovery

Time per call of the `cauchy_fused_erasure` group: one `cauchy_row_combinations_into_scratch` call at geometry `(k, r)`.

| Field | Geometry | Alder Lake `cauchy_row_combinations_into_scratch` (µs) | Willow Cove `cauchy_row_combinations_into_scratch` (µs) |
| --- | --- | ---: | ---: |
| GF(2^8) | (16, 4) | 1.005 | 1.512 |
| GF(2^8) | (32, 8) | 4.688 | 6.398 |
| GF(2^8) | (64, 8) | 9.661 | 13.161 |
| GF(2^8) | (64, 16) | 19.174 | 26.367 |
| Mersenne31 | (16, 4) | 1.545 | 2.748 |
| Mersenne31 | (32, 8) | 4.166 | 7.759 |
| Mersenne31 | (64, 8) | 7.503 | 14.289 |
| Mersenne31 | (64, 16) | 14.824 | 27.382 |
| Goldilocks | (16, 4) | 2.252 | 3.370 |
| Goldilocks | (32, 8) | 5.285 | 7.929 |
| Goldilocks | (64, 8) | 9.080 | 13.731 |
| Goldilocks | (64, 16) | 17.861 | 27.425 |

## Vandermonde square inverse

Time per call of the `vandermonde_inverse` group: the Lagrange closed form writing a row-major element slice (`closed_form`, `Vandermonde::inverse_into`), the closed form writing a `gfm` matrix (`closed_form_matrix`, `Vandermonde::inverse_into_matrix`), and `gfm`'s `Ple` elimination, each producing a full `n × n` inverse.

| Field | Geometry | Alder Lake `closed_form` (µs) | Alder Lake `closed_form_matrix` (µs) | Alder Lake `Ple` (µs) | Willow Cove `closed_form` (µs) | Willow Cove `closed_form_matrix` (µs) | Willow Cove `Ple` (µs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GF(2^8) | n = 4 | 0.208 | 0.217 | 0.190 | 0.339 | 0.349 | 0.317 |
| GF(2^8) | n = 8 | 0.856 | 0.874 | 0.780 | 1.115 | 1.135 | 1.305 |
| GF(2^8) | n = 16 | 3.095 | 2.998 | 3.961 | 4.060 | 4.209 | 6.259 |
| GF(2^8) | n = 32 | 11.857 | 12.232 | 24.246 | 16.506 | 16.965 | 36.191 |
| Mersenne31 | n = 4 | 2.073 | 2.099 | 1.511 | 2.926 | 2.987 | 2.203 |
| Mersenne31 | n = 8 | 5.015 | 5.048 | 4.509 | 6.975 | 7.093 | 6.554 |
| Mersenne31 | n = 16 | 13.227 | 13.339 | 17.209 | 18.494 | 18.808 | 24.740 |
| Mersenne31 | n = 32 | 40.064 | 40.334 | 94.373 | 55.759 | 56.767 | 131.000 |
| Goldilocks | n = 4 | 3.833 | 3.854 | 2.878 | 5.528 | 5.538 | 4.139 |
| Goldilocks | n = 8 | 8.233 | 8.255 | 7.758 | 11.865 | 11.880 | 11.432 |
| Goldilocks | n = 16 | 18.744 | 18.821 | 24.210 | 27.377 | 27.457 | 37.863 |
| Goldilocks | n = 32 | 49.037 | 49.296 | 169.370 | 72.515 | 72.888 | 252.430 |

## Measurement details

Measurement method: Criterion 0.8.2, median time per call, pinned to
`FEC_GOLDEN_CORE=0`, under `rustc 1.98.1`, at revision `903bba2`, harness
`benches/cauchy_inverse.rs`, against `gfm =2.1.1` (`Ple::redecompose`) and
`fgf =4.2.1`, on two hosts: Alder Lake (Linux 7.2.6) and Willow Cove
(Linux 7.2.7).

- Fields: GF(2^8) under the AES polynomial, `Mersenne31`, and `Goldilocks`.
- Cauchy inputs come from `Cauchy::indexed(k, k)`; Vandermonde evaluation
  points are the first `n` field points in index order.
- The fused-erasure geometry `(k, r)` recovers `r` erased rows from `k − r`
  surviving data rows and `r` repairs, as in `bench_fused_erasure`.
- `Ple` protocol: one decomposition's storage is refilled from the
  materialized matrix through `Ple::redecompose` inside the timed loop, so
  neither an allocation nor a drop is timed. The closed-form paths own their
  output and scratch buffers outside the timed loop, so no allocation or
  re-initialization is billed to them.
- Zero-allocation scope: the `Cauchy` `_scratch` forms
  (`Cauchy::inverse_into_scratch`, `Cauchy::inverse_into_matrix_scratch`,
  and the submatrix and fused slice cores) allocate nothing; the counting
  allocator of `tests/zero_alloc.rs` proves it. `Vandermonde::inverse_into`
  and `Vandermonde::inverse_into_matrix` allocate their pre-sized
  polynomial buffers once per call, before the timed work.
- Competitor survey: `gfm::dense::Ple` is the in-domain elimination
  baseline. The surveyed non-copyleft libraries operate over GF(2^8) or
  GF(2^w) byte fields with fixed elimination routines, not over arbitrary
  `fgf` fields, and none exposes a generic closed-form Cauchy or Vandermonde
  inversion API: `reed-solomon-erasure` (MIT, GF(2^8) elimination-based
  submatrix inversion), Intel ISA-L (BSD-3-Clause, GF(2^8)
  `gf_invert_matrix`), and Jerasure (BSD-3-Clause, GF(2^w) Cauchy coding).
  `gfm`'s `Ple` is the matched comparison because it runs general
  elimination over the same arbitrary-field elements these closed forms
  invert.
