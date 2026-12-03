//! [`Cauchy`] — the MDS workhorse: `C[i][j] = r_i · s_j / (x_i − y_j)` over
//! disjoint index sets `X` and `Y`, with nonzero row multipliers `r_i` and
//! column multipliers `s_j`. Every multiplier at one — the plain Cauchy
//! matrix — is the default; explicit multipliers give the scaled form
//! systematic generalized Reed–Solomon generators need.
//!
//! Every square submatrix of a Cauchy matrix is again Cauchy, hence
//! nonsingular, so a Cauchy generator is MDS by construction and erasure
//! decoding is an `O(k²)` closed-form inverse with no elimination and no
//! pivoting. This type unifies the ecosystem's three index-set policies into
//! one parameterized construction: [`Cauchy::indexed`] for the contiguous
//! `{0..k}` / `{k..k+m}` assignment, [`Cauchy::geometric`] for the
//! Toeplitz-structured geometric-progression assignment, and
//! [`Cauchy::from_points`] for an arbitrary caller-supplied pair of sets;
//! [`Cauchy::from_points_scaled`] attaches multipliers to the arbitrary
//! assignment.

use core::marker::PhantomData;

use alloc::vec;
use alloc::vec::Vec;

use fgf::{Elem, FieldBuffer, FieldElem};

use gfm::dense::{Matrix, Ple};

use crate::StructureError;
use crate::cauchy_inv::{cauchy_inverse_into_scratch, cauchy_scratch_len};

/// A Cauchy matrix over field `F`, defined by disjoint index sets `X`
/// (`row_vars`, length `k`) and `Y` (`col_vars`, length `m`).
///
/// The matrix is `k × m` with `C[i][j] = r_i · s_j / (x_i − y_j)` for nonzero
/// row multipliers `r_i` and column multipliers `s_j`; the unscaled
/// constructors keep every multiplier at one. It is not materialized unless
/// asked; coefficients are recomputed on access.
#[derive(Clone)]
pub struct Cauchy<F: FieldBuffer> {
    row: Vec<Elem<F>>,
    col: Vec<Elem<F>>,
    row_scales: Vec<Elem<F>>,
    col_scales: Vec<Elem<F>>,
    field: PhantomData<F>,
}

impl<F: FieldBuffer> Cauchy<F> {
    /// A Cauchy matrix from explicit index sets, every multiplier one.
    ///
    /// # Errors
    ///
    /// [`StructureError::Capacity`] if the two sets together need more distinct
    /// points than the field holds; [`StructureError::Collision`] if any point
    /// repeats within a set or across the two (which would make `x_i − y_j`
    /// zero, or a submatrix singular).
    pub fn from_points(row: &[Elem<F>], col: &[Elem<F>]) -> Result<Self, StructureError> {
        let ones_row = vec![Elem::<F>::ONE; row.len()];
        let ones_col = vec![Elem::<F>::ONE; col.len()];
        Self::from_points_scaled(row, col, &ones_row, &ones_col)
    }

    /// A Cauchy matrix from explicit index sets with row and column
    /// multipliers: `C[i][j] = row_scales[i] · col_scales[j] / (x_i − y_j)`.
    /// The unscaled [`Cauchy::from_points`] is this with every multiplier one.
    ///
    /// The multipliers are diagonal factors, `C = D_r · C₀ · D_s` over the
    /// unscaled `C₀`, so they rescale inverses and products but not
    /// nonsingularity.
    ///
    /// # Errors
    ///
    /// [`StructureError::Capacity`] if the two sets together need more distinct
    /// points than the field holds; [`StructureError::Collision`] if any point
    /// repeats within a set or across the two (which would make `x_i − y_j`
    /// zero, or a submatrix singular); [`StructureError::LengthMismatch`] if a
    /// multiplier slice does not match its point set;
    /// [`StructureError::ZeroRowScale`] or [`StructureError::ZeroColumnScale`]
    /// if a multiplier is zero, which would make a whole row or column
    /// identically zero.
    pub fn from_points_scaled(
        row: &[Elem<F>],
        col: &[Elem<F>],
        row_scales: &[Elem<F>],
        col_scales: &[Elem<F>],
    ) -> Result<Self, StructureError> {
        let requested = row.len() + col.len();
        if (requested as u128) > F::ORDER {
            return Err(StructureError::Capacity {
                requested,
                order: F::ORDER,
            });
        }
        if row_scales.len() != row.len() {
            return Err(StructureError::LengthMismatch {
                expected: row.len(),
                found: row_scales.len(),
            });
        }
        if col_scales.len() != col.len() {
            return Err(StructureError::LengthMismatch {
                expected: col.len(),
                found: col_scales.len(),
            });
        }
        if let Some(index) = row_scales.iter().position(|scale| scale.is_zero()) {
            return Err(StructureError::ZeroRowScale { index });
        }
        if let Some(index) = col_scales.iter().position(|scale| scale.is_zero()) {
            return Err(StructureError::ZeroColumnScale { index });
        }
        // Distinct within each set and disjoint across them: the union is a set
        // of distinct points. Quadratic, but construction is not a hot path and
        // the sets are small.
        let all = || row.iter().chain(col.iter());
        for (i, a) in all().enumerate() {
            for b in all().skip(i + 1) {
                if a == b {
                    return Err(StructureError::Collision {
                        value: elem_to_u64::<F>(*a),
                    });
                }
            }
        }
        Ok(Self {
            row: row.to_vec(),
            col: col.to_vec(),
            row_scales: row_scales.to_vec(),
            col_scales: col_scales.to_vec(),
            field: PhantomData,
        })
    }

    /// The contiguous assignment `X = {0, …, k−1}`, `Y = {k, …, k+m−1}`,
    /// interpreting each index as the field element with that little-endian
    /// byte value. Every multiplier is one.
    ///
    /// # Errors
    ///
    /// [`StructureError::Capacity`] if `k + m` exceeds the field order.
    pub fn indexed(k: usize, m: usize) -> Result<Self, StructureError> {
        let requested = k + m;
        if (requested as u128) > F::ORDER {
            return Err(StructureError::Capacity {
                requested,
                order: F::ORDER,
            });
        }
        let row: Vec<Elem<F>> = (0..k).map(elem_from_index::<F>).collect();
        let col: Vec<Elem<F>> = (k..k + m).map(elem_from_index::<F>).collect();
        Self::from_points(&row, &col)
    }

    /// The geometric assignment `X = {g⁰, …, g^{k−1}}`,
    /// `Y = {g^k, …, g^{k+m−1}}` for a generator `g`, which makes the unscaled
    /// matrix Toeplitz-structured. Passing `F::GENERATOR` gives the field's
    /// canonical multiplicative generator. Every multiplier is one.
    ///
    /// # Errors
    ///
    /// [`StructureError::Capacity`] if `k + m` exceeds the field order, or
    /// [`StructureError::Collision`] if `g`'s multiplicative order is too small
    /// for the powers to stay distinct.
    pub fn geometric(k: usize, m: usize, g: Elem<F>) -> Result<Self, StructureError> {
        let requested = k + m;
        if (requested as u128) > F::ORDER {
            return Err(StructureError::Capacity {
                requested,
                order: F::ORDER,
            });
        }
        let row: Vec<Elem<F>> = (0..k as u128).map(|e| g.pow(e)).collect();
        let col: Vec<Elem<F>> = ((k as u128)..(k + m) as u128).map(|e| g.pow(e)).collect();
        Self::from_points(&row, &col)
    }

    /// Rows (`|X|`).
    #[must_use]
    pub fn rows(&self) -> usize {
        self.row.len()
    }

    /// Columns (`|Y|`).
    #[must_use]
    pub fn cols(&self) -> usize {
        self.col.len()
    }

    /// The row index set `X`.
    #[must_use]
    pub fn row_vars(&self) -> &[Elem<F>] {
        &self.row
    }

    /// The column index set `Y`.
    #[must_use]
    pub fn col_vars(&self) -> &[Elem<F>] {
        &self.col
    }

    /// The row multipliers `r_i`, one per row.
    #[must_use]
    pub fn row_scales(&self) -> &[Elem<F>] {
        &self.row_scales
    }

    /// The column multipliers `s_j`, one per column.
    #[must_use]
    pub fn col_scales(&self) -> &[Elem<F>] {
        &self.col_scales
    }

    /// The `(i, j)` coefficient `r_i · s_j / (x_i − y_j)`.
    ///
    /// # Panics
    ///
    /// Panics if either index is out of bounds.
    #[must_use]
    pub fn coeff(&self, i: usize, j: usize) -> Elem<F> {
        self.row_scales[i]
            .mul(self.col_scales[j])
            .mul(self.row[i].sub(self.col[j]).inv())
    }

    /// Writes the full `k × m` matrix into `out`.
    ///
    /// # Panics
    ///
    /// Panics unless `out` is `rows × cols`.
    pub fn materialize_into(&self, out: &mut Matrix<F>) {
        assert_eq!(
            (out.rows(), out.cols()),
            (self.rows(), self.cols()),
            "cauchy output shape mismatch"
        );
        for i in 0..self.rows() {
            for j in 0..self.cols() {
                out.set(i, j, self.coeff(i, j));
            }
        }
    }

    /// Writes `C⁻¹` into `out` via the closed form, `O(k²)`.
    ///
    /// The multipliers divide out as `G⁻¹[j][i] = C₀⁻¹[j][i] / (s_j · r_i)`
    /// over the unscaled inverse `C₀⁻¹`, since `G = D_r · C₀ · D_s`.
    ///
    /// # Panics
    ///
    /// Panics unless the matrix is square and `out` is `k × k`.
    pub fn inverse_into(&self, out: &mut Matrix<F>) {
        let k = self.rows();
        assert_eq!(self.cols(), k, "cauchy inverse requires a square matrix");
        assert_eq!(
            (out.rows(), out.cols()),
            (k, k),
            "cauchy inverse output shape mismatch"
        );
        let mut inverse = vec![Elem::<F>::ZERO; k * k];
        let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(k)];
        cauchy_inverse_into_scratch::<F>(&mut inverse, &self.row, &self.col, &mut scratch);
        for r in 0..k {
            for c in 0..k {
                let scaled = inverse[r * k + c].div(self.col_scales[r].mul(self.row_scales[c]));
                out.set(r, c, scaled);
            }
        }
    }

    /// Whether the systematic generator `[I_k | C]` is MDS: every square
    /// submatrix of `C` is nonsingular.
    ///
    /// Exhaustive minor enumeration — exponential in `min(rows, cols)`, a
    /// self-check for small sizes, never a hot path. The multipliers are
    /// nonzero by construction, so they change no minor's rank.
    #[must_use]
    pub fn is_mds(&self) -> bool {
        let (k, m) = (self.rows(), self.cols());
        let r_max = k.min(m);
        for r in 1..=r_max {
            for row_sel in combinations(k, r) {
                for col_sel in combinations(m, r) {
                    let mut minor = Matrix::<F>::zeros(r, r)
                        .unwrap_or_else(|_| unreachable!("r is small and bounded"));
                    for (a, &ri) in row_sel.iter().enumerate() {
                        for (b, &cj) in col_sel.iter().enumerate() {
                            minor.set(a, b, self.coeff(ri, cj));
                        }
                    }
                    if Ple::decompose(minor).rank() < r {
                        return false;
                    }
                }
            }
        }
        true
    }
}

impl<F: FieldBuffer> core::fmt::Debug for Cauchy<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Cauchy")
            .field("rows", &self.rows())
            .field("cols", &self.cols())
            .finish_non_exhaustive()
    }
}

/// The field element whose little-endian byte encoding is `i`.
fn elem_from_index<F: FieldBuffer>(i: usize) -> Elem<F> {
    let bytes = (i as u64).to_le_bytes();
    F::decode(&bytes[..F::BYTES])
}

/// The little-endian byte encoding of `e` as a `u64` (fields are ≤ 8 bytes).
fn elem_to_u64<F: FieldBuffer>(e: Elem<F>) -> u64 {
    let mut bytes = [0u8; 8];
    F::encode(&mut bytes[..F::BYTES], e);
    u64::from_le_bytes(bytes)
}

/// Every `r`-element subset of `{0, …, n−1}`, in ascending lexicographic
/// order. Used only by [`Cauchy::is_mds`], at small sizes.
fn combinations(n: usize, r: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    if r > n {
        return out;
    }
    let mut idx: Vec<usize> = (0..r).collect();
    loop {
        out.push(idx.clone());
        // Advance to the next combination.
        let mut i = r;
        while i > 0 {
            i -= 1;
            if idx[i] != i + n - r {
                idx[i] += 1;
                for j in i + 1..r {
                    idx[j] = idx[j - 1] + 1;
                }
                break;
            }
            if i == 0 {
                return out;
            }
        }
        if r == 0 {
            return out;
        }
    }
}
