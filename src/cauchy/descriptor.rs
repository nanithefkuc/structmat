//! The [`Cauchy`] descriptor: index sets, multipliers, construction, and
//! the inverse forms over the closed-form core.

use core::marker::PhantomData;

use alloc::vec;
use alloc::vec::Vec;

use fgf::{Elem, Field, FieldBuffer, FieldElem};

use gfm::dense::Matrix;

use super::inverse::{emit_inverse, scaled_inverse_factors};
use crate::{CapacityError, CollisionAxis, CollisionError, ScaleAxis, ZeroScaleError};

/// A Cauchy matrix over field `F`, defined by disjoint index sets `X`
/// (`row_points`, length `k`) and `Y` (`col_points`, length `m`).
///
/// The matrix is `k × m` with `C[i][j] = r_i · s_j / (x_i − y_j)` for nonzero
/// row multipliers `r_i` and column multipliers `s_j`; the unscaled
/// constructors keep every multiplier at one and
/// [`Cauchy::with_scales`] attaches explicit ones. It is not materialized
/// unless asked; coefficients are recomputed on access.
pub struct Cauchy<F: Field> {
    row: Vec<Elem<F>>,
    col: Vec<Elem<F>>,
    row_scales: Vec<Elem<F>>,
    col_scales: Vec<Elem<F>>,
    field: PhantomData<F>,
}

impl<F: Field> Clone for Cauchy<F> {
    fn clone(&self) -> Self {
        Self {
            row: self.row.clone(),
            col: self.col.clone(),
            row_scales: self.row_scales.clone(),
            col_scales: self.col_scales.clone(),
            field: PhantomData,
        }
    }
}

impl<F: Field> Cauchy<F> {
    /// A Cauchy matrix from explicit index sets, every multiplier one.
    ///
    /// Distinctness within each set and disjointness across the two are
    /// validated in `O(n log n)` over `Elem: Ord`: a repeated point, or
    /// `x_i − y_j = 0`, would make the construction singular or undefined.
    /// The sets together cannot exceed the field order, since their union is
    /// a set of distinct field points.
    ///
    /// # Errors
    ///
    /// [`CollisionError`] if any point repeats within a set or across the two.
    pub fn from_points(row: &[Elem<F>], col: &[Elem<F>]) -> Result<Self, CollisionError> {
        // Sort (point, axis, index) tags by point; stable, so equal points
        // keep the scan order and the error names the earlier pair first.
        let mut tagged: Vec<(Elem<F>, CollisionAxis, usize)> =
            Vec::with_capacity(row.len() + col.len());
        tagged.extend(
            row.iter()
                .enumerate()
                .map(|(i, &x)| (x, CollisionAxis::Row, i)),
        );
        tagged.extend(
            col.iter()
                .enumerate()
                .map(|(j, &y)| (y, CollisionAxis::Col, j)),
        );
        tagged.sort_by_key(|tag| tag.0);
        for pair in tagged.windows(2) {
            if pair[0].0 == pair[1].0 {
                return Err(CollisionError {
                    first_axis: pair[0].1,
                    first_index: pair[0].2,
                    second_axis: pair[1].1,
                    second_index: pair[1].2,
                });
            }
        }
        Ok(Self {
            row: row.to_vec(),
            col: col.to_vec(),
            row_scales: vec![Elem::<F>::ONE; row.len()],
            col_scales: vec![Elem::<F>::ONE; col.len()],
            field: PhantomData,
        })
    }

    /// The contiguous assignment `X = {0, …, k−1}`, `Y = {k, …, k+m−1}`,
    /// interpreting each index as the field element with that presentation
    /// index. Every multiplier is one.
    ///
    /// # Errors
    ///
    /// [`CapacityError`] if `k + m` exceeds the field order. The sum is
    /// taken over `u128` and cannot overflow; a sum that exceeds the order
    /// without fitting `usize` is reported as [`usize::MAX`].
    ///
    /// # Panics
    ///
    /// Never in practice: the capacity check guarantees every drawn index is
    /// below the field order, so the [`FieldElem::from_index`] conversion
    /// cannot fail.
    pub fn indexed(k: usize, m: usize) -> Result<Self, CapacityError> {
        let total = (k as u128) + (m as u128);
        if total > F::ORDER {
            return Err(CapacityError {
                requested: usize::try_from(total).unwrap_or(usize::MAX),
                order: F::ORDER,
            });
        }
        let total = k
            .checked_add(m)
            .expect("cauchy indexed: k + m at or below the field order fits usize");
        let row: Vec<Elem<F>> = (0..k as u128)
            .map(|i| Elem::<F>::from_index(i).expect("indexed point is below the field order"))
            .collect();
        let col: Vec<Elem<F>> = (k as u128..total as u128)
            .map(|i| Elem::<F>::from_index(i).expect("indexed point is below the field order"))
            .collect();
        // The union is a prefix of the index bijection, so distinct by
        // construction.
        Ok(Self {
            row,
            col,
            row_scales: vec![Elem::<F>::ONE; k],
            col_scales: vec![Elem::<F>::ONE; m],
            field: PhantomData,
        })
    }

    /// The geometric assignment `X = {g⁰, …, g^{k−1}}`,
    /// `Y = {g^k, …, g^{k+m−1}}` for a generator `g`. Passing
    /// [`Elem::GENERATOR`] gives the field's canonical multiplicative
    /// generator. Every multiplier is one.
    ///
    /// The unscaled matrix is diagonally scaled Toeplitz, not Toeplitz as
    /// emitted: a coefficient over the progression `g^e` factors as
    /// `g^{-i} · g^i / (g^i − g^{k+j}) = g^{-i} / (1 − g^{k+j−i})`, so only
    /// the `g^{-i}` row factor breaks the Toeplitz shape.
    ///
    /// A nonzero generator has multiplicative order below the field order, so
    /// a request of `k + m` at or beyond it necessarily wraps; the powers
    /// are walked without storing any of them first, so the wraparound is
    /// detected before an allocation is attempted. The sum is taken over
    /// `u128` and cannot overflow.
    ///
    /// # Errors
    ///
    /// [`CollisionError`] when `g`'s multiplicative order is too small for
    /// the powers to stay distinct — detected in `O(k + m)` through the
    /// wraparound `g^e = g⁰`, which a cyclic group's first repeat always
    /// takes. The first repeat pairs exponent `0` with the exponent at
    /// which the orbit closes.
    ///
    /// # Panics
    ///
    /// Panics if `g` is zero, which has no multiplicative order.
    pub fn geometric(k: usize, m: usize, g: Elem<F>) -> Result<Self, CollisionError> {
        assert!(!g.is_zero(), "cauchy geometric: generator g is zero");
        let total = (k as u128) + (m as u128);
        let axis = |e: usize| {
            if e < k {
                (CollisionAxis::Row, e)
            } else {
                (CollisionAxis::Col, e - k)
            }
        };
        // A nonzero generator wraps within the first ORDER exponents, so a
        // request beyond that is pointless work; cap the walk and let the
        // wraparound check fail.
        let limit = total.min(F::ORDER);
        let mut power = Elem::<F>::ONE;
        for e in 1..limit {
            power = power.mul(g);
            if power.is_one() {
                // g^e == g⁰: the multiplicative order wrapped.
                let (second_axis, second_index) = axis(usize::try_from(e).unwrap_or(usize::MAX));
                return Err(CollisionError {
                    first_axis: CollisionAxis::Row,
                    first_index: 0,
                    second_axis,
                    second_index,
                });
            }
        }
        // The walk found no wrap below min(k + m, ORDER), so the request
        // fits the field and can be allocated.
        let total = usize::try_from(total).unwrap_or(usize::MAX);
        let mut points: Vec<Elem<F>> = Vec::with_capacity(total);
        let mut power = Elem::<F>::ONE;
        for _ in 0..total {
            points.push(power);
            power = power.mul(g);
        }
        Ok(Self {
            row: points[..k].to_vec(),
            col: points[k..].to_vec(),
            row_scales: vec![Elem::<F>::ONE; k],
            col_scales: vec![Elem::<F>::ONE; m],
            field: PhantomData,
        })
    }

    /// Attaches row and column multipliers to this matrix:
    /// `C[i][j] = row_scales[i] · col_scales[j] / (x_i − y_j)`.
    ///
    /// The multipliers are diagonal factors, `C = D_r · C₀ · D_s` over the
    /// unscaled `C₀`, so they rescale inverses and products but not
    /// nonsingularity.
    ///
    /// # Errors
    ///
    /// [`ZeroScaleError`] when a multiplier is zero, which would make a whole
    /// row or column identically zero.
    ///
    /// # Panics
    ///
    /// Panics, naming the operation and the offending operand, when a
    /// multiplier slice does not match its point set.
    pub fn with_scales(
        mut self,
        row_scales: &[Elem<F>],
        col_scales: &[Elem<F>],
    ) -> Result<Self, ZeroScaleError> {
        assert_eq!(
            row_scales.len(),
            self.rows(),
            "cauchy with_scales: row_scales has {} entries where {} rows were required",
            row_scales.len(),
            self.rows()
        );
        assert_eq!(
            col_scales.len(),
            self.cols(),
            "cauchy with_scales: col_scales has {} entries where {} columns were required",
            col_scales.len(),
            self.cols()
        );
        if let Some(index) = row_scales.iter().position(|scale| scale.is_zero()) {
            return Err(ZeroScaleError {
                axis: ScaleAxis::Row,
                index,
            });
        }
        if let Some(index) = col_scales.iter().position(|scale| scale.is_zero()) {
            return Err(ZeroScaleError {
                axis: ScaleAxis::Col,
                index,
            });
        }
        self.row_scales = row_scales.to_vec();
        self.col_scales = col_scales.to_vec();
        Ok(self)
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
    pub fn row_points(&self) -> &[Elem<F>] {
        &self.row
    }

    /// The column index set `Y`.
    #[must_use]
    pub fn col_points(&self) -> &[Elem<F>] {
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
    /// Panics, naming the operation and the offending operand, if either
    /// index is out of bounds.
    #[must_use]
    pub fn coefficient(&self, i: usize, j: usize) -> Elem<F> {
        assert!(
            i < self.rows(),
            "cauchy coefficient: row index {i} is at or above {} rows",
            self.rows()
        );
        assert!(
            j < self.cols(),
            "cauchy coefficient: column index {j} is at or above {} columns",
            self.cols()
        );
        self.row_scales[i]
            .mul(self.col_scales[j])
            .mul(self.row[i].sub(self.col[j]).inv())
    }

    /// Writes the full `k × m` matrix into `out`, row-major.
    ///
    /// # Panics
    ///
    /// Panics, naming the operation and the offending operand, unless `out`
    /// holds `rows * cols` elements.
    pub fn materialize_into(&self, out: &mut [Elem<F>]) {
        let area = self
            .rows()
            .checked_mul(self.cols())
            .unwrap_or_else(|| panic!("cauchy materialize_into: rows * cols overflows usize"));
        assert_eq!(
            out.len(),
            area,
            "cauchy materialize_into: output has {} entries where rows * cols = {area} were required",
            out.len()
        );
        for i in 0..self.rows() {
            for j in 0..self.cols() {
                out[i * self.cols() + j] = self.coefficient(i, j);
            }
        }
    }

    /// Writes `C⁻¹` into `out` via the closed form, `O(k²)`, row-major.
    ///
    /// The multipliers divide out as `G⁻¹[j][i] = C₀⁻¹[j][i] / (s_j · r_i)`
    /// over the unscaled inverse `C₀⁻¹`, since `G = D_r · C₀ · D_s`. Each
    /// Lagrange factor is divided by its multiplier once, before the `k²`
    /// emission loop.
    ///
    /// # Errors
    ///
    /// [`CollisionError`] when the index sets collide; constructions validate
    /// their points, so a [`Cauchy`] value never produces one in practice.
    ///
    /// # Panics
    ///
    /// Panics, naming the operation and the offending operand, unless the
    /// matrix is square, `out` holds `k * k` elements, and `scratch` holds
    /// at least `cauchy_scratch_len(k)` elements.
    pub fn inverse_into_scratch(
        &self,
        out: &mut [Elem<F>],
        scratch: &mut [Elem<F>],
    ) -> Result<(), CollisionError> {
        let k = self.rows();
        assert_eq!(
            self.cols(),
            k,
            "cauchy inverse_into_scratch: requires a square matrix, {k} rows by {} columns",
            self.cols()
        );
        let area = k
            .checked_mul(k)
            .unwrap_or_else(|| panic!("cauchy inverse_into_scratch: k * k overflows usize"));
        assert_eq!(
            out.len(),
            area,
            "cauchy inverse_into_scratch: output has {} entries where k * k = {area} were required",
            out.len()
        );
        let factors = scaled_inverse_factors::<F>(
            &self.row,
            &self.col,
            &self.row_scales,
            &self.col_scales,
            scratch,
            "cauchy inverse_into_scratch",
        )?;
        let (row_factors, col_factors) = factors.split_at_mut(k);
        emit_inverse::<F>(&self.row, &self.col, row_factors, col_factors, |j, i, v| {
            out[j * k + i] = v;
        });
        Ok(())
    }
}

impl<F: FieldBuffer> Cauchy<F> {
    /// Writes the full `k × m` matrix into the dense `gfm` matrix.
    ///
    /// # Panics
    ///
    /// Panics, naming the operation and the offending operand, unless `out`
    /// is `rows × cols`.
    pub fn materialize_into_matrix(&self, out: &mut Matrix<F>) {
        assert_eq!(
            (out.rows(), out.cols()),
            (self.rows(), self.cols()),
            "cauchy materialize_into_matrix: output shape mismatch"
        );
        for i in 0..self.rows() {
            for j in 0..self.cols() {
                out.set(i, j, self.coefficient(i, j));
            }
        }
    }

    /// Writes `C⁻¹` into the dense `gfm` matrix via the closed form, `O(k²)`,
    /// directly through `out.set`.
    ///
    /// The multipliers divide out as `G⁻¹[j][i] = C₀⁻¹[j][i] / (s_j · r_i)`
    /// over the unscaled inverse `C₀⁻¹`, since `G = D_r · C₀ · D_s`. Each
    /// Lagrange factor is divided by its multiplier once, before the `k²`
    /// emission loop. No allocation is performed.
    ///
    /// # Errors
    ///
    /// [`CollisionError`] when the index sets collide; constructions validate
    /// their points, so a [`Cauchy`] value never produces one in practice.
    ///
    /// # Panics
    ///
    /// Panics, naming the operation and the offending operand, unless the
    /// matrix is square, `out` is `k × k`, and `scratch` holds at least
    /// `cauchy_scratch_len(k)` elements.
    pub fn inverse_into_matrix_scratch(
        &self,
        out: &mut Matrix<F>,
        scratch: &mut [Elem<F>],
    ) -> Result<(), CollisionError> {
        let k = self.rows();
        assert_eq!(
            self.cols(),
            k,
            "cauchy inverse_into_matrix_scratch: requires a square matrix, {k} rows by {} columns",
            self.cols()
        );
        assert_eq!(
            (out.rows(), out.cols()),
            (k, k),
            "cauchy inverse_into_matrix_scratch: output shape mismatch"
        );
        let factors = scaled_inverse_factors::<F>(
            &self.row,
            &self.col,
            &self.row_scales,
            &self.col_scales,
            scratch,
            "cauchy inverse_into_matrix_scratch",
        )?;
        let (row_factors, col_factors) = factors.split_at_mut(k);
        emit_inverse::<F>(&self.row, &self.col, row_factors, col_factors, |j, i, v| {
            out.set(j, i, v);
        });
        Ok(())
    }
}

impl<F: Field> core::fmt::Debug for Cauchy<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Cauchy")
            .field("rows", &self.rows())
            .field("cols", &self.cols())
            .finish_non_exhaustive()
    }
}
