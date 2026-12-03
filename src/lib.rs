//! structmat — displacement-structured matrices over finite fields: the MDS
//! constructions FEC actually uses, with the closed-form inverses that
//! replace elimination on them.
//!
//! > `structmat` builds structured matrices; it does not solve general
//! > systems. Field arithmetic comes from `fgf`, dense storage and the PLE
//! > elimination the closed forms are checked against come from `gfm`, and
//! > the polynomial ring behind the Vandermonde master/quotient algebra
//! > comes from `poly-ring`. Nothing here re-implements any of them.

#![cfg_attr(not(feature = "std"), no_std)]
#![forbid(unsafe_code)]
#![warn(missing_docs, missing_debug_implementations)]
#![warn(clippy::pedantic)]

extern crate alloc;

mod batch_inv;
mod cauchy;
mod cauchy_inv;
mod error;
mod vandermonde;

#[cfg(feature = "internals")]
pub mod internals;

pub use batch_inv::batch_invert;
pub use cauchy::Cauchy;
pub use cauchy_inv::{cauchy_inverse_coefficients_into_scratch, cauchy_scratch_len};
pub use error::StructureError;
pub use vandermonde::Vandermonde;
