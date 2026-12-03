# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and releases follow
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- Frozen characteristic-two wire fixtures for `Cauchy::indexed`,
  `Cauchy::geometric`, and `Cauchy::from_points` over GF(2^8) (`0x11B`,
  generator `0x03`): the coefficient and inverse bytes a peer regenerates
  from its index sets, pinned in `tests/interop.rs`.
- Scaled (generalized) Cauchy matrices: `Cauchy::from_points_scaled` attaches
  nonzero row and column multipliers to the construction,
  `C[i][j] = r_i · s_j / (x_i − y_j)` — the form systematic generalized
  Reed–Solomon generators need. `row_scales` and `col_scales` expose the
  multipliers, `coeff`, `materialize_into`, `inverse_into`, and `is_mds`
  honor them, and the unscaled constructors keep every multiplier at one.
  Construction rejects mismatched multiplier lengths and zero multipliers
  through the new `StructureError::LengthMismatch`, `ZeroRowScale`, and
  `ZeroColumnScale` variants.
- Initial surface, extracted from `gfm`'s structured-matrix module: `Cauchy<F>`
  with the contiguous (`indexed`),
  geometric-progression (`geometric`), and arbitrary (`from_points`)
  index-set policies, an `is_mds` exhaustive-minor check, and a closed-form
  `O(k²)` inverse. `Vandermonde<F>` with `O(n²)` Lagrange inversion and a
  `# Warning` that its
  submatrices need not be nonsingular (a concrete singular submatrix is
  exhibited in the tests). A single generic `batch_invert` (Montgomery's
  trick) that agrees with elementwise `inv()` on every field, zero included.
  The raw-slice core and its `cauchy_scratch_len` bound, with `internals`
  exposing the inverse-only form.
- Construction failures report through `StructureError` (`Capacity`,
  `Collision`), the variants `gfm`'s `GeometryError` carried for structured
  matrices.

### Fixed
- Cauchy and Vandermonde results over fields of odd characteristic. The
  formulas were written with field addition where the Cauchy and Lagrange
  definitions call for subtraction, which coincides with addition only in
  characteristic two. The closed-form inverse, the fused extra-column
  products, the coefficients, and the Vandermonde master/quotient algebra now
  use the field-agnostic definitions; binary-field output is unchanged.

### Changed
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
  col, extra, scratch)`, and the `internals` core `cauchy_inverse_into` is
  now `cauchy_inverse_into_scratch` with the same destination-first order.
  To migrate, move the destination arguments to the front and append
  `_scratch`. `cauchy_scratch_len` and `batch_invert` are unchanged.
- **Breaking:** the `simd` feature is removed. The crate owns no kernels and
  no dispatch surface; `std` alone forwards `std` to the dependencies. To
  migrate, drop `simd` from feature lists; vector kernels remain available
  through `fgf` and `gfm` in the crates that own them.
- **Breaking:** the minimum supported Rust version is now 1.93, matching the
  dependency floor.
- **Breaking, relative to `gfm`:** `Cauchy`, `Vandermonde`, `batch_invert`,
  and `cauchy_scratch_len` moved here
  from `gfm` and are no longer re-exported there. To migrate, add a
  `structmat` dependency and change the import root from `gfm` to
  `structmat`; `gfm` keeps `Matrix`, `Ple`, and the dense/bit-packed/hybrid
  solvers.
