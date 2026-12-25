# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.2.0] - 2026-12-25

### Added

- `Cauchy::materialize_into_packed_rows(&self, out: &mut [u8], row_stride: usize)`
  for allocation-free, scratch-free materialization directly into row-major
  packed little-endian byte lanes while leaving tail padding bytes untouched.

### Changed

- Batch `Cauchy::materialize_into` and `Cauchy::materialize_into_matrix` in
  place via Montgomery prefix-product inversion on batched fields (using one
  scalar inversion with no allocation or scratch), hoist row point and row
  scale with unit-scale multiply skips on elementwise fields, and share a
  private indexed emission helper across all three materialization forms.
- Hoist extra-point multipliers out of the inner loop in
  `Cauchy::submatrix_row_combinations_into_scratch` and
  `Cauchy::submatrix_column_coefficients_into_scratch`, folding each
  multiplier once per extra point into the inverted denominator and skipping
  unit multiplications.
  [#14](https://github.com/nanithefkuc/structmat/issues/14).

## [1.1.0] - 2026-12-21

### Added

- `Vandermonde::inverse_into_scratch` and `vandermonde_scratch_len` for
  allocation-free Vandermonde inversion into caller-provided buffers.
  [#10](https://github.com/nanithefkuc/structmat/issues/10),
  [#11](https://github.com/nanithefkuc/structmat/issues/11).

### Changed

- Relax `fgf`, `gfm`, `poly-ring`, `criterion`, and `proptest` exact `=` pins
  to three-component SemVer caret floors (`"4.4.0"`, `"2.2.2"`, `"2.2.0"`,
  `"0.8.2"`, `"1.10.0"`), keeping `default-features = false` on `poly-ring`.
  [#10](https://github.com/nanithefkuc/structmat/issues/10),
  [#11](https://github.com/nanithefkuc/structmat/issues/11).
- Skip unit-scale inversions and batch-invert non-unit multipliers in Cauchy
  factor scaling.
  [#10](https://github.com/nanithefkuc/structmat/issues/10).
- Use one matrix-wide scalar inversion in
  `Cauchy::inverse_into_matrix_scratch` on batched fields, matching
  `Cauchy::inverse_into_scratch`.
  [#10](https://github.com/nanithefkuc/structmat/issues/10).
- Evaluate each extra-point denominator once per point in batched fused Cauchy
  emission (for `k >= 2`), caching it in the destination row until the reverse
  pass overwrites it, and skip trivial prefix/suffix products at `k == 1`.
  [#10](https://github.com/nanithefkuc/structmat/issues/10).
- Back `Vandermonde::inverse_into` and `Vandermonde::inverse_into_matrix` on
  in-place master polynomial construction, synthetic division by `(x − x_i)`
  with simultaneous Horner evaluation, and Montgomery batch inversion of the
  normalizers.
  [#11](https://github.com/nanithefkuc/structmat/issues/11).

## [1.0.2] - 2026-12-10

### Changed

- Pin `fgf = "=4.4.0"`, `gfm = "=2.2.2"`, and `poly-ring = "=2.2.0"`.
  Consumers with direct dependencies on `fgf`, `gfm`, or `poly-ring` must
  match those pins. [#6](https://github.com/nanithefkuc/structmat/issues/6).

## [1.0.1] - 2026-12-09

### Changed

- Pin `fgf = "=4.3.2"`, `gfm = "=2.2.1"`, and `poly-ring = "=2.1.2"`.
  Consumers with direct dependencies on `fgf`, `gfm`, or `poly-ring` must
  match those pins.

## [1.0.0] - 2026-12-03

### Added
- `Cauchy<F>`, a `k × m` matrix `C[i][j] = r_i · s_j / (x_i − y_j)` over
  disjoint index sets, with the contiguous (`Cauchy::indexed`),
  geometric-progression (`Cauchy::geometric`), and arbitrary
  (`Cauchy::from_points`) index-set constructors, and `Cauchy::with_scales`
  for nonzero row and column multipliers — the scaled form systematic
  generalized Reed–Solomon generators need.
- Closed-form Cauchy inverses into caller-provided storage, with no
  elimination and no pivoting: `Cauchy::inverse_into_scratch` and
  `Cauchy::inverse_into_matrix_scratch` for a square matrix, and the
  slice-level `cauchy_inverse_into_scratch` and `cauchy_scratch_len`.
- Ordered submatrix selection on `Cauchy`: `Cauchy::submatrix` returns the
  block on explicit row and column positions, and the
  `Cauchy::submatrix_*_into_scratch` forms invert a square selection,
  optionally fused with the weights expressing other rows over it or the
  coefficients expressing other columns over it.
- Fused slice-level cores for erasure decoding:
  `cauchy_inverse_coefficients_into_scratch` and
  `cauchy_row_combinations_into_scratch` write a Cauchy inverse together with
  its products against further columns or rows, so a decoder cancels known
  symbols without materializing or multiplying by the inverse.
- `Vandermonde<F>`, an `n × n` matrix over distinct evaluation points, with
  `Vandermonde::{inverse_into, inverse_into_matrix}` inverting it by
  Lagrange interpolation, and a documented warning that Vandermonde
  submatrices need not be nonsingular.
- Interoperation with `gfm` dense matrices through
  `Cauchy::{materialize_into_matrix, inverse_into_matrix_scratch}` and
  `Vandermonde::{materialize_into_matrix, inverse_into_matrix}`.
- Condition-specific construction errors: `CapacityError` (a construction
  requests more distinct points than the field order holds, carrying the
  `requested` count and the field `order`), `CollisionError`, and
  `ZeroScaleError`, each implementing
  `core::error::Error` in `std` and `no_std` builds alike and carrying the
  positions of the offending input rather than encoded point values.
- A `no_std` build without default features, and `#![forbid(unsafe_code)]` at
  the crate root.
- Frozen characteristic-two wire fixtures for the three `Cauchy`
  constructors over GF(2^8) (`0x11B`, generator `0x03`), pinned in
  `tests/interop.rs`.

### Changed
- `Cauchy`, `Vandermonde`, and `cauchy_scratch_len` moved here from `gfm`
  and are no longer re-exported there. To migrate, add a `structmat`
  dependency, change the import root from `gfm` to `structmat`, and adjust
  the earlier `gfm` Cauchy helpers:
  - `coeff` is now `coefficient`.
  - A scaled matrix is built as `Cauchy::from_points(&row, &col)` followed
    by `Cauchy::with_scales(&row_scales, &col_scales)`.
  - The inverse forms are destination-first `_into_scratch` functions: the
    output slice (and scratch, sized by `cauchy_scratch_len`) is passed in
    by the caller rather than returned.
  - There is no `simd` feature: the crate is scalar-only, with no kernels
    and no dispatch surface.
- Dependency pins: `fgf` types are part of this crate's public API, so the
  dependencies are pinned to exact registry versions — `fgf =4.3.0`,
  `gfm =2.2.0`, and `poly-ring =2.1.1` — and one `fgf` resolves in every
  graph. To build against `structmat`, pin the same versions.
- The batch-inversion cores route their inversions through
  `fgf::ops::batch_invert_assign_scratch`; results and scratch requirements
  are unchanged.
- The package no longer sets `publish = false` and ships through crates.io.
