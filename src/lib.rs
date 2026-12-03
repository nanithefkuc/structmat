//! Structured matrices and their closed-form inverses.
//!
//! `structmat` builds structured matrices — Cauchy and Vandermonde — and
//! inverts them in closed form. It does not solve general systems: dense
//! storage and the PLE elimination the closed forms are checked against come
//! from `gfm`, field arithmetic from `fgf`, and the polynomial ring behind
//! the Vandermonde inverse from `poly-ring`. Nothing here re-implements any
//! of them.
//!
//! Every stable item is re-exported at this root; `internals` is the
//! unstable, feature-gated surface with no compatibility promise.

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
pub use vandermonde::Vandermonde;
