//! [`Cauchy`] — `C[i][j] = r_i · s_j / (x_i − y_j)` over disjoint index sets
//! `X` and `Y`, with nonzero row multipliers `r_i` and column multipliers
//! `s_j`. Every multiplier at one — the plain Cauchy matrix — is the
//! default; [`Cauchy::with_scales`] attaches explicit multipliers, the
//! scaled form systematic generalized Reed–Solomon generators need.
//!
//! Every square submatrix of a Cauchy matrix is again Cauchy, hence
//! nonsingular, so a Cauchy generator is MDS by construction and erasure
//! decoding is an `O(k²)` closed-form inverse with no elimination and no
//! pivoting. This type unifies the ecosystem's index-set policies into one
//! parameterized construction: [`Cauchy::indexed`] for the contiguous
//! `{0..k}` / `{k..k+m}` assignment, [`Cauchy::geometric`] for the
//! geometric-progression assignment, and [`Cauchy::from_points`] for an
//! arbitrary caller-supplied pair of sets.
//!
//! [`Cauchy::geometric`]'s unscaled matrix is **diagonally scaled Toeplitz**,
//! not Toeplitz as emitted: over a geometric progression `g^e` a coefficient
//! factors as `g^{-i} · g^i / (g^i − g^{k+j}) = g^{-i} / (1 − g^{k+j−i})`,
//! so only the `g^{-i}` row factor breaks the Toeplitz shape.

mod descriptor;
mod inverse;

pub use descriptor::Cauchy;
pub use inverse::{
    cauchy_inverse_coefficients_into_scratch, cauchy_inverse_into_scratch,
    cauchy_row_combinations_into_scratch, cauchy_scratch_len,
};
