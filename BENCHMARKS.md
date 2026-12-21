# Benchmarks

Public API benchmark record. Doc comments state the decision and the
mechanism, then point at this file.

Benchmark hygiene: interleave base and candidate in one session and keep an
unchanged 1.00x control. Benchmarks are not CI correctness checks.

## Cauchy square inverse

Time per call of the `cauchy_inverse` group: the closed form writing a row-major element slice (`closed_form`, `Cauchy::inverse_into_scratch`), the closed form writing a `gfm` matrix (`closed_form_matrix`, `Cauchy::inverse_into_matrix_scratch`), and `gfm`'s `Ple` elimination, each producing a full `k × k` inverse of `Cauchy::indexed(k, k)`.

| Field | Geometry | Golden Cove `closed_form` (µs) | Golden Cove `closed_form_matrix` (µs) | Golden Cove `Ple` (µs) | Willow Cove `closed_form` (µs) | Willow Cove `closed_form_matrix` (µs) | Willow Cove `Ple` (µs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| GF(2^8) | k = 4 | 0.225 | 0.227 | 0.223 | 0.410 | 0.407 | 0.464 |
| GF(2^8) | k = 8 | 0.954 | 0.970 | 0.928 | 1.684 | 1.691 | 1.879 |
| GF(2^8) | k = 16 | 3.991 | 4.064 | 4.689 | 7.040 | 7.112 | 9.366 |
| GF(2^8) | k = 32 | 16.843 | 17.186 | 27.538 | 30.603 | 30.945 | 53.058 |
| GF(2^8) | k = 64 | 72.732 | 74.167 | 182.744 | 128.007 | 130.019 | 370.348 |
| Mersenne31 | k = 4 | 0.580 | 0.589 | 1.504 | 1.293 | 1.306 | 3.031 |
| Mersenne31 | k = 8 | 1.317 | 1.352 | 4.072 | 3.149 | 3.201 | 8.088 |
| Mersenne31 | k = 16 | 4.237 | 4.369 | 16.117 | 10.387 | 10.621 | 30.508 |
| Mersenne31 | k = 32 | 16.246 | 16.684 | 92.449 | 39.217 | 40.069 | 164.107 |
| Mersenne31 | k = 64 | 65.009 | 66.628 | 649.762 | 153.978 | 157.611 | 1110.678 |
| Goldilocks | k = 4 | 0.765 | 0.776 | 2.205 | 1.501 | 1.527 | 4.393 |
| Goldilocks | k = 8 | 1.609 | 1.647 | 5.598 | 3.100 | 3.197 | 11.324 |
| Goldilocks | k = 16 | 5.013 | 5.169 | 19.755 | 9.720 | 10.101 | 41.422 |
| Goldilocks | k = 32 | 19.670 | 20.196 | 215.448 | 36.689 | 38.321 | 386.842 |
| Goldilocks | k = 64 | 79.650 | 81.627 | 1674.814 | 144.133 | 150.693 | 3001.753 |

## Fused erasure recovery

Time per call of the `cauchy_fused_erasure` group: one `cauchy_row_combinations_into_scratch` call at geometry `(k, r)`.

| Field | Geometry | Golden Cove `cauchy_row_combinations_into_scratch` (µs) | Willow Cove `cauchy_row_combinations_into_scratch` (µs) |
| --- | --- | ---: | ---: |
| GF(2^8) | (16, 4) | 1.026 | 1.900 |
| GF(2^8) | (32, 8) | 4.705 | 8.070 |
| GF(2^8) | (64, 8) | 9.729 | 16.648 |
| GF(2^8) | (64, 16) | 19.293 | 33.310 |
| Mersenne31 | (16, 4) | 1.312 | 3.100 |
| Mersenne31 | (32, 8) | 3.735 | 8.893 |
| Mersenne31 | (64, 8) | 6.708 | 16.192 |
| Mersenne31 | (64, 16) | 13.560 | 31.578 |
| Goldilocks | (16, 4) | 1.572 | 3.139 |
| Goldilocks | (32, 8) | 4.244 | 8.344 |
| Goldilocks | (64, 8) | 7.444 | 14.755 |
| Goldilocks | (64, 16) | 15.506 | 30.462 |

## Submatrix fused erasure recovery

Time per call of the `cauchy_submatrix_fused` group: unscaled `Cauchy::indexed` submatrix calls to `Cauchy::submatrix_row_combinations_into_scratch` and `Cauchy::submatrix_column_coefficients_into_scratch` at geometry `(k, r)`.

| Field | Geometry | Golden Cove `row_combinations` (µs) | Golden Cove `column_coefficients` (µs) | Willow Cove `row_combinations` (µs) | Willow Cove `column_coefficients` (µs) |
| --- | --- | ---: | ---: | ---: | ---: |
| GF(2^8) | (16, 4) | 0.875 | 0.867 | 1.573 | 1.584 |
| GF(2^8) | (32, 8) | 3.703 | 3.659 | 6.780 | 6.784 |
| GF(2^8) | (64, 8) | 7.734 | 7.628 | 14.069 | 14.052 |
| GF(2^8) | (64, 16) | 16.314 | 15.895 | 28.753 | 28.668 |
| Mersenne31 | (16, 4) | 1.379 | 1.394 | 3.244 | 3.244 |
| Mersenne31 | (32, 8) | 3.834 | 3.934 | 9.105 | 9.076 |
| Mersenne31 | (64, 8) | 6.917 | 6.943 | 16.488 | 16.432 |
| Mersenne31 | (64, 16) | 13.507 | 13.603 | 31.274 | 31.152 |
| Goldilocks | (16, 4) | 1.659 | 1.638 | 3.233 | 3.259 |
| Goldilocks | (32, 8) | 4.375 | 4.387 | 8.562 | 8.681 |
| Goldilocks | (64, 8) | 7.565 | 7.607 | 15.039 | 15.300 |
| Goldilocks | (64, 16) | 15.530 | 15.565 | 30.220 | 30.432 |

## Vandermonde square inverse

Time per call of the `vandermonde_inverse` group: the Lagrange closed form writing a row-major element slice (`closed_form`, `Vandermonde::inverse_into`), the caller-scratch slice form (`closed_form_scratch`, `Vandermonde::inverse_into_scratch`), the closed form writing a `gfm` matrix (`closed_form_matrix`, `Vandermonde::inverse_into_matrix`), and `gfm`'s `Ple` elimination, each producing a full `n × n` inverse.

| Field | Geometry | Golden Cove `closed_form` (µs) | Golden Cove `closed_form_scratch` (µs) | Golden Cove `closed_form_matrix` (µs) | Golden Cove `Ple` (µs) | Willow Cove `closed_form` (µs) | Willow Cove `closed_form_scratch` (µs) | Willow Cove `closed_form_matrix` (µs) | Willow Cove `Ple` (µs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GF(2^8) | n = 4 | 0.080 | 0.074 | 0.103 | 0.196 | 0.155 | 0.143 | 0.199 | 0.410 |
| GF(2^8) | n = 8 | 0.268 | 0.264 | 0.359 | 0.789 | 0.549 | 0.540 | 0.709 | 1.608 |
| GF(2^8) | n = 16 | 1.103 | 1.100 | 1.399 | 4.027 | 2.338 | 2.334 | 2.950 | 8.006 |
| GF(2^8) | n = 32 | 5.179 | 5.183 | 6.333 | 24.252 | 10.157 | 10.146 | 12.286 | 47.018 |
| Mersenne31 | n = 4 | 0.266 | 0.263 | 0.287 | 1.173 | 0.580 | 0.574 | 0.629 | 2.378 |
| Mersenne31 | n = 8 | 0.603 | 0.599 | 0.694 | 3.644 | 1.321 | 1.316 | 1.556 | 7.307 |
| Mersenne31 | n = 16 | 1.859 | 1.854 | 2.265 | 15.366 | 4.061 | 4.054 | 5.142 | 29.077 |
| Mersenne31 | n = 32 | 6.893 | 6.890 | 8.677 | 90.330 | 14.813 | 14.802 | 19.400 | 160.567 |
| Goldilocks | n = 4 | 0.339 | 0.336 | 0.363 | 1.691 | 0.673 | 0.667 | 0.725 | 3.371 |
| Goldilocks | n = 8 | 0.641 | 0.638 | 0.730 | 4.992 | 1.278 | 1.272 | 1.479 | 10.124 |
| Goldilocks | n = 16 | 1.865 | 1.864 | 2.202 | 18.886 | 3.682 | 3.669 | 4.391 | 39.539 |
| Goldilocks | n = 32 | 6.739 | 6.743 | 8.050 | 174.021 | 13.560 | 13.428 | 16.255 | 327.001 |

## Measurement details

Measurement method: Criterion 0.8.2 (`--warm-up-time 0.10
--measurement-time 0.25 --sample-size 30`, `--noplot`), median of three
interleaved rounds (`AB, BA, AB`) under `setarch -R` and
`RAYON_NUM_THREADS=1`, pinned to each host's exclusive benchmark core
(`ETALE_CORE=8` on Golden Cove, `ETALE_CORE=3` on Willow Cove), under
`rustc 1.100.1`, harness `benches/cauchy_inverse.rs`, against `gfm 2.2.2`
(`Ple::redecompose`) and `fgf 4.4.0`, on two hosts: Golden Cove (12th Gen
Intel Core i7-12700K, Linux 7.2.6) and Willow Cove (11th Gen Intel Core
i5-1135G7, Linux 7.2.7).

- Fields: GF(2^8) under the AES polynomial, `Mersenne31`, and `Goldilocks`.
- Cauchy inputs come from `Cauchy::indexed(k, k)`; Vandermonde evaluation
  points are the first `n` field points in index order.
- The fused-erasure geometry `(k, r)` recovers `r` erased rows from `k − r`
  surviving data rows and `r` repairs, as in `bench_fused_erasure`. The
  submatrix fused geometry uses unscaled `Cauchy::indexed(k, r)` for row
  combinations and `Cauchy::indexed(r, k)` for column coefficients.
- `Ple` protocol: one decomposition's storage is refilled from the
  materialized matrix through `Ple::redecompose` inside the timed loop, so
  neither an allocation nor a drop is timed. The `_scratch` closed-form
  paths own their output and scratch buffers outside the timed loop, so no
  allocation or re-initialization is billed to them.
- Zero-allocation scope: the `Cauchy` `_scratch` forms
  (`Cauchy::inverse_into_scratch`, `Cauchy::inverse_into_matrix_scratch`,
  and the submatrix and fused slice cores) and
  `Vandermonde::inverse_into_scratch` allocate nothing; the counting
  allocator of `tests/zero_alloc.rs` proves it. `Vandermonde::inverse_into`
  and `Vandermonde::inverse_into_matrix` allocate one
  `vandermonde_scratch_len(n)` buffer per call (`0` elements when `n == 0`).
- Control note: untouched `gfm::dense::Ple` remained within ~1% across
  base/candidate on `Mersenne31` and most `GF(2^8)` points, while
  `Goldilocks` `Ple` shifted `-0.4%` to `+10.1%` across both
  microarchitectures under `lto = "thin"` due to binary layout shifts.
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
