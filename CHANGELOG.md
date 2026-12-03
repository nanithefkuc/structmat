# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Ordered submatrix selection on `Cauchy`: `Cauchy::submatrix` returns the
  block on explicit row and column positions with its multipliers, and
  `Cauchy::{submatrix_inverse_into_scratch,
  submatrix_row_combinations_into_scratch,
  submatrix_column_coefficients_into_scratch}` invert a scaled square
  selection — alone, or fused with the weights expressing other rows over it
  or the coefficients expressing other columns over it — in place. A
  position repeated within one slice is a `CollisionError`; an
  out-of-bounds position or a mismatched output is a precondition and
  panics.
- The Cauchy inverse and fused cores now select their inversion strategy by
  field order: elementwise `inv()` at or below 256 elements, Montgomery batch
  inversion above it. Both strategies write bit-for-bit identical results,
  and every input with a single defect reports the same colliding pair
  through both; the threshold is recorded in `BENCHMARKS.md`.
- Frozen characteristic-two wire fixtures for `Cauchy::indexed`,
  `Cauchy::geometric`, and `Cauchy::from_points` over GF(2^8) (`0x11B`,
  generator `0x03`): the coefficient and inverse bytes a peer regenerates
  from its index sets, pinned in `tests/interop.rs`.
- Scaled (generalized) Cauchy matrices: `Cauchy::with_scales` attaches
  nonzero row and column multipliers to the construction,
  `C[i][j] = r_i · s_j / (x_i − y_j)` — the form systematic generalized
  Reed–Solomon generators need. `row_scales` and `col_scales` expose the
  multipliers, `coefficient` and the materialize/inverse forms honor them,
  and the unscaled constructors keep every multiplier at one. A zero
  multiplier is rejected through `ZeroScaleError`; a mismatched multiplier
  length is a shape precondition and panics.
- Initial surface, extracted from `gfm`'s structured-matrix module: `Cauchy<F>`
  with the contiguous (`indexed`),
  geometric-progression (`geometric`), and arbitrary (`from_points`)
  index-set policies, and a closed-form `O(k²)` inverse.
  `Vandermonde<F>` with `O(n²)` Lagrange inversion and a
  `# Warning` that its
  submatrices need not be nonsingular (a concrete singular submatrix is
  exhibited in the tests, over a binary and an odd characteristic). The
  slice-level cores with their `cauchy_scratch_len` bound: the inverse, its
  fused extra-column products, and the fused extra-row combinations.
- Construction failures report through condition-specific error types —
  `CapacityError`, `CollisionError`, `ZeroScaleError` — each implementing
  `core::error::Error` unconditionally, with positional axis-and-index
  details instead of encoded point values.

### Fixed
- Cauchy and Vandermonde results over fields of odd characteristic. The
  formulas were written with field addition where the Cauchy and Lagrange
  definitions call for subtraction, which coincides with addition only in
  characteristic two. The closed-form inverse, the fused extra-column
  products, the coefficients, and the Vandermonde master/quotient algebra now
  use the field-agnostic definitions; binary-field output is unchanged.
- `Cauchy::{inverse_into_scratch, inverse_into_matrix_scratch}` apply the
  row and column multipliers, dividing `G⁻¹[j][i]` by `s_j · r_i`; a scaled
  matrix no longer inverts as its unscaled core.
- `Cauchy::inverse_into_matrix_scratch` writes the matrix directly and needs
  `cauchy_scratch_len(k)` scratch elements, the same bound as
  `inverse_into_scratch`, without the former extra `k * k`.
- `Cauchy::geometric` panics on a zero generator, which has no
  multiplicative order, instead of reporting it as a collision, and detects
  orbit wraparound before attempting an allocation. `Cauchy::indexed` sums
  `k + m` without overflow.
- `Vandermonde::from_points` reports a repeated evaluation point on
  `CollisionAxis::Point`.

### Changed
- **Breaking:** the public surface is normalized for 1.0. Descriptors and
  slice operations bound on `fgf::Field`, with `gfm::dense::Matrix` interop
  on `impl<F: FieldBuffer>` (`materialize_into_matrix`,
  `inverse_into_matrix_scratch`, and the Vandermonde counterparts). Queries
  rename to `row_points`/`col_points` and `coefficient`;
  `Cauchy::from_points_scaled` splits into `from_points` plus
  `with_scales`; collision validation reports through `CollisionError` and
  capacity through `CapacityError` in place of `StructureError`; the fused
  slice cores return `Result<(), CollisionError>` and write nothing on an
  error path; and `Cauchy::is_mds` leaves the public API.
  To migrate, rename `coeff` to `coefficient`, the index-set queries to
  `row_points`/`col_points`, build scaled matrices through
  `from_points(...)?.with_scales(...)`, and match the new error types.
- **Breaking:** the dependency pins move to `fgf =4.2.1`, `gfm =2.1.1`, and
  `poly-ring =2.1.0`, so one `fgf` resolves in every graph. `fgf` types are
  part of this crate's public API, so the dependency's major change is
  breaking here: generic code bounds on `fgf::FieldBuffer` and names
  elements as `fgf::Elem<F>` where it previously named `fgf::FieldKernels`
  and `F::Elem`. Migration: pin `fgf = "=4.2.1"`, `gfm = "=2.1.1"`, and
  `poly-ring = "=2.1.0"` alongside `structmat`, and reach `gfm`'s `Matrix`
  and `Ple` through `gfm::dense`.
- **Breaking:** the slice-level inverse cores follow the destination-first
  naming grammar and declare their scratch in the name:
  `cauchy_inverse_coefficients_into(row, col, extra, inverse,
  extra_coefficients, scratch)` is now
  `cauchy_inverse_coefficients_into_scratch(inverse, extra_coefficients, row,
  col, extra, scratch)`. To migrate, move the destination arguments to the
  front and append `_scratch`. `cauchy_scratch_len` is unchanged.
- **Breaking:** the `simd` feature is removed. The crate owns no kernels and
  no dispatch surface; `std` alone forwards `std` to the dependencies. To
  migrate, drop `simd` from feature lists; vector kernels remain available
  through `fgf` and `gfm` in the crates that own them.
- **Breaking:** the minimum supported Rust version is now 1.93, matching the
  dependency floor.
- **Breaking, relative to `gfm`:** `Cauchy`, `Vandermonde`, and
  `cauchy_scratch_len` moved here
  from `gfm` and are no longer re-exported there. To migrate, add a
  `structmat` dependency and change the import root from `gfm` to
  `structmat`; `gfm` keeps `Matrix`, `Ple`, and the dense/bit-packed/hybrid
  solvers.
