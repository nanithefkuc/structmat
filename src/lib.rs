//! Structured matrices and their closed-form inverses.
//!
//! `structmat` builds structured matrices — Cauchy and Vandermonde — and
//! inverts them in closed form. It does not solve general systems: dense
//! storage and the PLE elimination the closed forms are checked against come
//! from `gfm`, and field arithmetic from `fgf`; `poly-ring` remains in the
//! manifest with `default-features = false` so `butterfly-fft` never enters
//! normal builds. Nothing here re-implements any of them.
//!
//! Every stable item is re-exported at this root; `internals` is the
//! unstable, feature-gated surface with no compatibility promise.
//!
//! ## Contract
//!
//! A matrix is built from field points and is never materialized unless
//! asked; its coefficients are recomputed on access. Construction validates
//! its points and reports a failure as a value: a construction that needs
//! more distinct points than the field holds returns [`CapacityError`],
//! coinciding points return [`CollisionError`], and a zero Cauchy
//! multiplier returns [`ZeroScaleError`]. A wrong shape, index, or scratch
//! length passed to an operation is a violated precondition and panics,
//! naming the operation and the offending operand.
//!
//! The inverse and fused cores write into caller-provided slices and borrow
//! caller-provided scratch sized by [`cauchy_scratch_len`], so the `Cauchy`
//! `_scratch` paths invert without allocating. Types implementing
//! `fgf::FieldBuffer` also write straight into a `gfm` dense matrix.
//!
//! ## `no_std` and `unsafe`
//!
//! The crate is `#![forbid(unsafe_code)]` and owns no kernels: every
//! operation is scalar over `fgf` elements, with no backend detection and no
//! dispatch surface. Building without the default `std` feature makes it
//! `no_std`; allocating constructors then need a `#[global_allocator]`.
//!
//! ## Examples
//!
//! A Cauchy matrix inverts in closed form into caller-provided storage, and
//! the product with its inverse is the identity:
//!
//! ```
//! use fgf::{FieldElem, FiniteField, binary::{AES, Polynomial}};
//! use structmat::{Cauchy, cauchy_scratch_len};
//!
//! type Gf256 = FiniteField<2, 8, Polynomial<AES>>;
//!
//! let cauchy = Cauchy::<Gf256>::indexed(4, 4).expect("eight points fit the field");
//! let k = cauchy.rows();
//! let mut inverse = vec![fgf::Elem::<Gf256>::ZERO; k * k];
//! let mut scratch = vec![fgf::Elem::<Gf256>::ZERO; cauchy_scratch_len(k)];
//! cauchy
//!     .inverse_into_scratch(&mut inverse, &mut scratch)
//!     .expect("a square Cauchy matrix is nonsingular");
//!
//! // `inverse` is row-major: entry (i, j) sits at `i * k + j`.
//! let one = fgf::Elem::<Gf256>::ONE;
//! for i in 0..k {
//!     for j in 0..k {
//!         let mut dot = fgf::Elem::<Gf256>::ZERO;
//!         for l in 0..k {
//!             dot = dot.add(cauchy.coefficient(i, l).mul(inverse[l * k + j]));
//!         }
//!         let expected = if i == j { one } else { fgf::Elem::<Gf256>::ZERO };
//!         assert_eq!(dot, expected);
//!     }
//! }
//! ```
//!
//! Row and column multipliers turn the plain matrix into a scaled one, the
//! form systematic generalized Reed–Solomon generators need, and a dense `gfm`
//! matrix takes the result directly:
//!
//! ```
//! use fgf::{Elem, FieldElem, FiniteField, binary::{AES, Polynomial}};
//! use gfm::dense::Matrix;
//! use structmat::{Cauchy, ZeroScaleError};
//!
//! type Gf256 = FiniteField<2, 8, Polynomial<AES>>;
//!
//! let point = |i: u128| Elem::<Gf256>::from_index(i).expect("point within the field order");
//! let row = [1, 2, 3].map(point);
//! let col = [5, 6, 7].map(point);
//!
//! let cauchy = Cauchy::<Gf256>::from_points(&row, &col).expect("disjoint point sets");
//!
//! // A zero multiplier would zero a whole row or column, so it is rejected.
//! let zero = cauchy
//!     .clone()
//!     .with_scales(&row, &[Elem::<Gf256>::ZERO; 3])
//!     .unwrap_err();
//! assert_eq!(zero, ZeroScaleError { axis: structmat::ScaleAxis::Col, index: 0 });
//!
//! let scales = [2, 3, 4].map(point);
//! let scaled = cauchy.with_scales(&scales, &scales).expect("nonzero multipliers");
//! let mut dense = Matrix::<Gf256>::zeros(3, 3).expect("a 3 by 3 matrix fits");
//! scaled.materialize_into_matrix(&mut dense);
//! assert_eq!(dense.get(1, 2), scaled.coefficient(1, 2));
//!
//! let mut inverse = Matrix::<Gf256>::zeros(3, 3).expect("a 3 by 3 matrix fits");
//! let mut scratch = vec![Elem::<Gf256>::ZERO; structmat::cauchy_scratch_len(3)];
//! scaled
//!     .inverse_into_matrix_scratch(&mut inverse, &mut scratch)
//!     .expect("a square Cauchy matrix is nonsingular");
//!
//! // The multipliers rescale the inverse without changing the identity.
//! let one = Elem::<Gf256>::ONE;
//! for i in 0..3 {
//!     for j in 0..3 {
//!         let mut dot = Elem::<Gf256>::ZERO;
//!         for l in 0..3 {
//!             dot = dot.add(scaled.coefficient(i, l).mul(inverse.get(l, j)));
//!         }
//!         let expected = if i == j { one } else { Elem::<Gf256>::ZERO };
//!         assert_eq!(dot, expected);
//!     }
//! }
//! ```
//!
//! A square Vandermonde matrix inverts by Lagrange interpolation:
//!
//! ```
//! use fgf::{FieldElem, FiniteField, binary::{AES, Polynomial}};
//! use structmat::Vandermonde;
//!
//! type Gf256 = FiniteField<2, 8, Polynomial<AES>>;
//!
//! let points: Vec<_> = (0..4u128)
//!     .map(|i| fgf::Elem::<Gf256>::from_index(i).expect("point within the field order"))
//!     .collect();
//! let vandermonde = Vandermonde::<Gf256>::from_points(&points).expect("distinct points");
//! let n = vandermonde.rows();
//! let mut inverse = vec![fgf::Elem::<Gf256>::ZERO; n * n];
//! vandermonde.inverse_into(&mut inverse);
//!
//! // `V[i][j] = x_i^j`; the columns of the inverse are the Lagrange basis
//! // coefficient vectors, so `V · V⁻¹` is the identity.
//! let one = fgf::Elem::<Gf256>::ONE;
//! for i in 0..n {
//!     for j in 0..n {
//!         let mut dot = fgf::Elem::<Gf256>::ZERO;
//!         for l in 0..n {
//!             dot = dot.add(vandermonde.coefficient(i, l).mul(inverse[l * n + j]));
//!         }
//!         let expected = if i == j { one } else { fgf::Elem::<Gf256>::ZERO };
//!         assert_eq!(dot, expected);
//!     }
//! }
//! ```
//!
//! A raw Vandermonde block is not a safe parity generator: see the
//! [`Vandermonde`] warning before using one in an erasure code.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![warn(clippy::pedantic)]

extern crate alloc;

mod cauchy;
mod error;
mod vandermonde;

#[cfg(feature = "internals")]
pub mod internals;

pub use cauchy::{
    Cauchy, cauchy_inverse_coefficients_into_scratch, cauchy_inverse_into_scratch,
    cauchy_row_combinations_into_scratch, cauchy_scratch_len,
};
pub use error::{CapacityError, CollisionAxis, CollisionError, ScaleAxis, ZeroScaleError};
pub use vandermonde::{Vandermonde, vandermonde_scratch_len};
