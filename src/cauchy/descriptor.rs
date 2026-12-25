//! The [`Cauchy`] descriptor: index sets, multipliers, construction, and
//! the inverse forms over the closed-form core.

use core::marker::PhantomData;

use alloc::vec;
use alloc::vec::Vec;

use fgf::{Elem, Field, FieldBuffer, FieldElem};

use gfm::dense::Matrix;

use super::inverse::{
    SelectedFactors, check_scratch, emit_fused_batched, emit_inverse, emit_inverse_batched,
    emit_inverse_batched_matrix, emit_inverse_into_slice, node_denominator, node_products,
    selected_factors, split_node_scratch, use_batched,
};
use crate::{CapacityError, CollisionAxis, CollisionError, ScaleAxis, ZeroScaleError};

/// A Cauchy matrix over field `F`, defined by disjoint index sets `X`
/// (`row_points`, length `k`) and `Y` (`col_points`, length `m`).
///
/// The matrix is `k × m` with `C[i][j] = r_i · s_j / (x_i − y_j)` for nonzero
/// row multipliers `r_i` and column multipliers `s_j`; the unscaled
/// constructors keep every multiplier at one and
/// [`Cauchy::with_scales`] attaches explicit ones. It is not materialized
/// unless asked; coefficients are recomputed on access.
///
/// # Representation
///
/// The multipliers are stored as two element vectors of the same length as
/// their point sets, filled with one by the unscaled constructors, so
/// [`Cauchy::row_scales`] and [`Cauchy::col_scales`] return a borrowed
/// slice of every matrix and the scaled and unscaled inverse cores read the
/// same layout. An unscaled construction allocates those two unit vectors
/// beside its two point vectors; no operation on a constructed matrix
/// allocates beyond its documented output.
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

/// Checks that every index of a selection is below `len`, naming the
/// operation and the offending operand.
fn check_selection(operation: &str, operand: &str, indices: &[usize], len: usize, axis: &str) {
    for &index in indices {
        assert!(
            index < len,
            "{operation}: {operand} index {index} is at or above {len} {axis}"
        );
    }
}

/// Checks that no index repeats within one selection slice. Positions, not
/// the selected indices, are reported: the earlier occurrence first.
fn check_distinct(axis: CollisionAxis, indices: &[usize]) -> Result<(), CollisionError> {
    if let Some(second) = (1..indices.len()).find(|&p| indices[..p].contains(&indices[p])) {
        let first = indices[..second]
            .iter()
            .position(|&q| q == indices[second])
            .expect("a contained index has an earlier position");
        return Err(CollisionError {
            first_axis: axis,
            first_index: first,
            second_axis: axis,
            second_index: second,
        });
    }
    Ok(())
}

/// Checks that a destination holds `a * b` elements.
fn check_area<F: Field>(
    operation: &str,
    operand: &str,
    destination: &[Elem<F>],
    a: usize,
    b: usize,
) {
    let area = a
        .checked_mul(b)
        .unwrap_or_else(|| panic!("{operation}: product overflows usize"));
    assert_eq!(
        destination.len(),
        area,
        "{operation}: {operand} has {} entries where {a} * {b} = {area} were required",
        destination.len()
    );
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
    /// Panics when `k + m` overflows `usize` while remaining at or below the
    /// field order, which the capacity check over `u128` cannot distinguish
    /// on its own. Never otherwise in practice: the capacity check
    /// guarantees every drawn index is below the field order, so the
    /// [`FieldElem::from_index`] conversion cannot fail.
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
            .expect("cauchy indexed: k + m overflows usize");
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
    /// which the orbit closes, each mapped to its own axis: an empty row
    /// set reports column positions.
    ///
    /// # Panics
    ///
    /// Panics when `k + m` overflows `usize` after the walk has found no
    /// wraparound below the field order, which the `u128` sum cannot
    /// distinguish on its own. Panics if `g` is zero, which has no
    /// multiplicative order.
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
                // g^e == g⁰: the multiplicative order wrapped. Exponent 0
                // maps through the same axis helper as its partner.
                let (first_axis, first_index) = axis(0);
                let (second_axis, second_index) = axis(usize::try_from(e).unwrap_or(usize::MAX));
                return Err(CollisionError {
                    first_axis,
                    first_index,
                    second_axis,
                    second_index,
                });
            }
        }
        // The walk found no wrap below min(k + m, ORDER), so the request
        // fits the field and can be allocated.
        let total = k
            .checked_add(m)
            .expect("cauchy geometric: k + m overflows usize");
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
        let (rows, cols) = (self.rows(), self.cols());
        let area = rows
            .checked_mul(cols)
            .unwrap_or_else(|| panic!("cauchy materialize_into: rows * cols overflows usize"));
        assert_eq!(
            out.len(),
            area,
            "cauchy materialize_into: output has {} entries where rows * cols = {area} were required",
            out.len()
        );
        if rows == 0 || cols == 0 {
            return;
        }
        if use_batched::<F>() {
            self.emit_cauchy_batched_indexed(
                out,
                |buf, i, j| buf[i * cols + j],
                |buf, i, j, value| buf[i * cols + j] = value,
            );
        } else {
            let unscaled_cols = self.col_scales.iter().all(|s| s.is_one());
            let col_pts = &self.col[..cols];
            let col_sc = &self.col_scales[..cols];
            for (i, row) in out.chunks_exact_mut(cols).enumerate() {
                let x = self.row[i];
                let r = self.row_scales[i];
                match (r.is_one(), unscaled_cols) {
                    (true, true) => {
                        for (dst, &y) in row.iter_mut().zip(col_pts) {
                            *dst = x.sub(y).inv();
                        }
                    }
                    (false, true) => {
                        for (dst, &y) in row.iter_mut().zip(col_pts) {
                            *dst = r.mul(x.sub(y).inv());
                        }
                    }
                    (true, false) => {
                        for ((dst, &y), &s) in row.iter_mut().zip(col_pts).zip(col_sc) {
                            *dst = s.mul(x.sub(y).inv());
                        }
                    }
                    (false, false) => {
                        for ((dst, &y), &s) in row.iter_mut().zip(col_pts).zip(col_sc) {
                            *dst = r.mul(s).mul(x.sub(y).inv());
                        }
                    }
                }
            }
        }
    }

    /// Emits the full `rows × cols` matrix through caller-supplied `get`/`set`
    /// accessors using one matrix-wide batch inversion of all `rows * cols`
    /// differences.
    ///
    /// The exclusive prefix products occupy the destination through `set` in
    /// the forward pass and are read back through `get` during the reverse
    /// pass, so one scalar inversion serves the whole matrix with no
    /// allocation and no scratch. Every difference is nonzero because the row
    /// and column point sets are disjoint by construction.
    fn emit_cauchy_batched_indexed<T, G, S>(&self, out: &mut T, get: G, mut set: S)
    where
        T: ?Sized,
        G: Fn(&T, usize, usize) -> Elem<F>,
        S: FnMut(&mut T, usize, usize, Elem<F>),
    {
        let (rows, cols) = (self.rows(), self.cols());
        if rows == 0 || cols == 0 {
            return;
        }
        let mut total = Elem::<F>::ONE;
        for i in 0..rows {
            let x = self.row[i];
            for (j, &y) in self.col.iter().enumerate() {
                set(out, i, j, total);
                total = total.mul(x.sub(y));
            }
        }
        let mut suffix_inverse = total.inv();
        let unscaled_cols = self.col_scales.iter().all(|s| s.is_one());
        let col_pts = &self.col[..cols];
        let col_sc = &self.col_scales[..cols];
        for i in (0..rows).rev() {
            let x = self.row[i];
            let r = self.row_scales[i];
            match (r.is_one(), unscaled_cols) {
                (true, true) => {
                    for j in (0..cols).rev() {
                        let difference = x.sub(col_pts[j]);
                        let inv_diff = suffix_inverse.mul(get(out, i, j));
                        set(out, i, j, inv_diff);
                        suffix_inverse = suffix_inverse.mul(difference);
                    }
                }
                (false, true) => {
                    for j in (0..cols).rev() {
                        let difference = x.sub(col_pts[j]);
                        let inv_diff = suffix_inverse.mul(get(out, i, j));
                        set(out, i, j, r.mul(inv_diff));
                        suffix_inverse = suffix_inverse.mul(difference);
                    }
                }
                (true, false) => {
                    for j in (0..cols).rev() {
                        let difference = x.sub(col_pts[j]);
                        let inv_diff = suffix_inverse.mul(get(out, i, j));
                        set(out, i, j, col_sc[j].mul(inv_diff));
                        suffix_inverse = suffix_inverse.mul(difference);
                    }
                }
                (false, false) => {
                    for j in (0..cols).rev() {
                        let difference = x.sub(col_pts[j]);
                        let inv_diff = suffix_inverse.mul(get(out, i, j));
                        set(out, i, j, r.mul(col_sc[j]).mul(inv_diff));
                        suffix_inverse = suffix_inverse.mul(difference);
                    }
                }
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
        let factors = self
            .whole_factors(k, scratch, "cauchy inverse_into_scratch")?
            .0;
        let (row_factors, col_factors) = factors.split_at_mut(k);
        if use_batched::<F>() {
            emit_inverse_batched::<F, _, _>(
                k,
                |i| self.row[i],
                |j| self.col[j],
                row_factors,
                col_factors,
                out,
            );
        } else {
            emit_inverse_into_slice::<F, _, _>(
                k,
                |i| self.row[i],
                |j| self.col[j],
                row_factors,
                col_factors,
                out,
            );
        }
        Ok(())
    }

    /// The square submatrix on the selected row and column positions, in the
    /// exact order given, with the multipliers of those positions.
    ///
    /// The result is again a [`Cauchy`]: a submatrix of a Cauchy matrix over
    /// distinct positions is Cauchy, so it is nonsingular whenever square.
    /// Positions may repeat across the two slices — a row position and a
    /// column position name different point sets — but not within one.
    ///
    /// # Errors
    ///
    /// [`CollisionError`] when a position repeats within `row_indices` or
    /// within `col_indices`; the error carries the axis and the two
    /// positions within that slice.
    ///
    /// # Panics
    ///
    /// Panics, naming the operation and the offending operand, when a
    /// position is at or above the row or column count.
    pub fn submatrix(
        &self,
        row_indices: &[usize],
        col_indices: &[usize],
    ) -> Result<Self, CollisionError> {
        check_selection(
            "cauchy submatrix",
            "row_indices",
            row_indices,
            self.rows(),
            "rows",
        );
        check_selection(
            "cauchy submatrix",
            "col_indices",
            col_indices,
            self.cols(),
            "columns",
        );
        check_distinct(CollisionAxis::Row, row_indices)?;
        check_distinct(CollisionAxis::Col, col_indices)?;
        Ok(Self {
            row: row_indices.iter().map(|&i| self.row[i]).collect(),
            col: col_indices.iter().map(|&j| self.col[j]).collect(),
            row_scales: row_indices.iter().map(|&i| self.row_scales[i]).collect(),
            col_scales: col_indices.iter().map(|&j| self.col_scales[j]).collect(),
            field: PhantomData,
        })
    }

    /// Checks the square selection shared by the submatrix inverse forms and
    /// returns its order `k`.
    fn check_square_selection(
        &self,
        operation: &str,
        base_rows: &[usize],
        base_cols: &[usize],
    ) -> usize {
        let k = base_rows.len();
        assert_eq!(
            base_cols.len(),
            k,
            "{operation}: requires a square selection, {k} rows by {} columns",
            base_cols.len()
        );
        check_selection(operation, "base_rows", base_rows, self.rows(), "rows");
        check_selection(operation, "base_cols", base_cols, self.cols(), "columns");
        k
    }

    /// The scaled Lagrange factor pairs of the square selection, with the
    /// scratch the fused forms need after them.
    fn selection_factors<'a>(
        &'a self,
        k: usize,
        base_rows: &[usize],
        base_cols: &[usize],
        scratch: &'a mut [Elem<F>],
        operation: &str,
    ) -> SelectedFactors<'a, F> {
        selected_factors::<F, _, _, _, _>(
            k,
            |i| self.row[base_rows[i]],
            |j| self.col[base_cols[j]],
            |i| self.row_scales[base_rows[i]],
            |j| self.col_scales[base_cols[j]],
            scratch,
            operation,
        )
    }

    /// Writes the inverse of the scaled square submatrix `G[I, J]` on the
    /// selected row positions `I = row_indices` and column positions
    /// `J = col_indices` into `inverse`, row-major `k × k`, with no
    /// allocation.
    ///
    /// Every square submatrix of a Cauchy matrix is Cauchy, so the closed
    /// form applies to the selected points and multipliers directly: the
    /// cores read them through the position slices and gather nothing. The
    /// within-slice distinctness of the selection is validated through
    /// [`FieldElem::is_zero`] on the Lagrange denominators, and no output
    /// element is written on the error path.
    ///
    /// # Errors
    ///
    /// [`CollisionError`] when a position repeats within either slice, or
    /// the selected points collide; the error carries the axis and the two
    /// positions within the selection.
    ///
    /// # Panics
    ///
    /// Panics, naming the operation and the offending operand, unless the
    /// selection is square, every position is within bounds, `inverse` holds
    /// `k * k` elements, and `scratch` holds at least `cauchy_scratch_len(k)`
    /// elements.
    pub fn submatrix_inverse_into_scratch(
        &self,
        inverse: &mut [Elem<F>],
        row_indices: &[usize],
        col_indices: &[usize],
        scratch: &mut [Elem<F>],
    ) -> Result<(), CollisionError> {
        const OPERATION: &str = "cauchy submatrix_inverse_into_scratch";
        let k = self.check_square_selection(OPERATION, row_indices, col_indices);
        check_area::<F>(OPERATION, "inverse", inverse, k, k);
        let factors = self
            .selection_factors(k, row_indices, col_indices, scratch, OPERATION)?
            .0;
        let (row_factors, col_factors) = factors.split_at_mut(k);
        let row = |i: usize| self.row[row_indices[i]];
        let col = |j: usize| self.col[col_indices[j]];
        if use_batched::<F>() {
            emit_inverse_batched::<F, _, _>(k, row, col, row_factors, col_factors, inverse);
        } else {
            emit_inverse_into_slice::<F, _, _>(k, row, col, row_factors, col_factors, inverse);
        }
        Ok(())
    }

    /// Writes the inverse of the scaled square submatrix `G[I, J]` and the
    /// weights that express other rows of this matrix over it.
    ///
    /// For the row selection `I = base_rows` and column selection
    /// `J = base_cols`, `inverse` receives `G[I, J]⁻¹`, row-major `k × k`,
    /// exactly as [`Cauchy::submatrix_inverse_into_scratch`] writes it. For
    /// every position `z` in `extra_rows`, the corresponding row of
    /// `row_combinations` receives `G[z, J] · G[I, J]⁻¹`, row-major
    /// `[extra_row][base_row]`: the row `G[z, J]` equals
    /// `Σ_i w_i · G[I, J]`'s row `i`. The column multipliers cancel between
    /// the two factors, so each weight is the unscaled Cauchy weight times
    /// `r_z / r_i`; a base-row position repeated in `extra_rows` yields its
    /// unit vector, and repeats within `extra_rows` are harmless.
    ///
    /// An extra row position names this matrix's row set, which is disjoint
    /// from its column set, so every extra denominator is nonzero by
    /// construction and only the base selection is validated. No output
    /// element is written on the error path and nothing is allocated.
    ///
    /// # Errors
    ///
    /// [`CollisionError`] when a position repeats within `base_rows` or
    /// within `base_cols`; the error carries the axis and the two positions
    /// within that slice.
    ///
    /// # Panics
    ///
    /// Panics, naming the operation and the offending operand, unless the
    /// base selection is square, every position is within bounds, `inverse`
    /// holds `k * k` elements, `row_combinations` holds
    /// `extra_rows.len() * k` elements, and `scratch` holds at least
    /// `cauchy_scratch_len(k)` elements.
    pub fn submatrix_row_combinations_into_scratch(
        &self,
        inverse: &mut [Elem<F>],
        row_combinations: &mut [Elem<F>],
        base_rows: &[usize],
        base_cols: &[usize],
        extra_rows: &[usize],
        scratch: &mut [Elem<F>],
    ) -> Result<(), CollisionError> {
        const OPERATION: &str = "cauchy submatrix_row_combinations_into_scratch";
        let k = self.check_square_selection(OPERATION, base_rows, base_cols);
        check_selection(OPERATION, "extra_rows", extra_rows, self.rows(), "rows");
        check_area::<F>(OPERATION, "inverse", inverse, k, k);
        check_area::<F>(
            OPERATION,
            "row_combinations",
            row_combinations,
            extra_rows.len(),
            k,
        );
        if k == 0 {
            // An empty base selection has no inverse and empty fused rows;
            // the batched cores cannot peel through an empty output.
            return Ok(());
        }
        let (factors, rest) =
            self.selection_factors(k, base_rows, base_cols, scratch, OPERATION)?;
        let (row_factors, col_factors) = factors.split_at_mut(k);
        if use_batched::<F>() {
            self.emit_row_combinations_batched(
                k,
                base_rows,
                base_cols,
                extra_rows,
                row_factors,
                col_factors,
                rest,
                inverse,
                row_combinations,
            );
        } else {
            self.emit_row_combinations_elementwise(
                k,
                base_rows,
                base_cols,
                extra_rows,
                row_factors,
                col_factors,
                rest,
                inverse,
                row_combinations,
            );
        }
        Ok(())
    }

    /// The fused rows of [`Self::submatrix_row_combinations_into_scratch`]
    /// through the batch-inverting strategy: the inverse through
    /// [`emit_inverse_batched`], the extra-row column denominators
    /// batch-inverted through the first entry of each fused row by
    /// [`emit_fused_batched`].
    #[allow(clippy::too_many_arguments)]
    fn emit_row_combinations_batched(
        &self,
        k: usize,
        base_rows: &[usize],
        base_cols: &[usize],
        extra_rows: &[usize],
        row_factors: &[Elem<F>],
        col_factors: &[Elem<F>],
        rest: &mut [Elem<F>],
        inverse: &mut [Elem<F>],
        row_combinations: &mut [Elem<F>],
    ) {
        let row = |i: usize| self.row[base_rows[i]];
        let col = |j: usize| self.col[base_cols[j]];
        emit_inverse_batched::<F, _, _>(k, row, col, row_factors, col_factors, inverse);
        let (prefix, suffix) = split_node_scratch::<F>(k, rest);
        emit_fused_batched::<F, _, _, _, _, _>(
            k,
            extra_rows.len(),
            |p| self.row[extra_rows[p]],
            |z| node_denominator::<F, _>(z, k, col),
            row,
            |i| row_factors[i],
            |p| self.row_scales[extra_rows[p]],
            row_combinations,
            prefix,
            suffix,
        );
    }

    /// The fused rows of [`Self::submatrix_row_combinations_into_scratch`]
    /// through the elementwise strategy: the inverse through
    /// [`emit_inverse_into_slice`], one inversion per extra row's
    /// column-denominator product.
    #[allow(clippy::too_many_arguments)]
    fn emit_row_combinations_elementwise(
        &self,
        k: usize,
        base_rows: &[usize],
        base_cols: &[usize],
        extra_rows: &[usize],
        row_factors: &[Elem<F>],
        col_factors: &[Elem<F>],
        rest: &mut [Elem<F>],
        inverse: &mut [Elem<F>],
        row_combinations: &mut [Elem<F>],
    ) {
        let row = |i: usize| self.row[base_rows[i]];
        let col = |j: usize| self.col[base_cols[j]];
        emit_inverse_into_slice::<F, _, _>(k, row, col, row_factors, col_factors, inverse);
        let (prefix, suffix) = split_node_scratch::<F>(k, rest);
        for (p, &position) in extra_rows.iter().enumerate() {
            let z = self.row[position];
            // ∏_h (z − y_h) over the selected columns: nonzero, since the
            // row and column point sets are disjoint.
            let scale = self.row_scales[position];
            let inv = node_denominator::<F, _>(z, k, col).inv();
            let denominator_inv = if scale.is_one() { inv } else { inv.mul(scale) };
            node_products::<F, _>(k, row, z, prefix, suffix);
            for i in 0..k {
                row_combinations[p * k + i] = row_factors[i]
                    .mul(prefix[i])
                    .mul(suffix[i + 1])
                    .mul(denominator_inv);
            }
        }
    }

    /// Writes the inverse of the scaled square submatrix `G[I, J]` and its
    /// products with other columns of this matrix.
    ///
    /// For the row selection `I = base_rows` and column selection
    /// `J = base_cols`, `inverse` receives `G[I, J]⁻¹`, row-major `k × k`,
    /// exactly as [`Cauchy::submatrix_inverse_into_scratch`] writes it. For
    /// every position `z` in `extra_cols`, the corresponding row of
    /// `col_coefficients` receives `G[I, J]⁻¹ · G[I, z]`, row-major
    /// `[extra_col][base_col]`: the column `G[I, z]` equals
    /// `Σ_j c_j · G[I, J]`'s column `j`. The row multipliers cancel between
    /// the two factors, so each coefficient is the unscaled Cauchy
    /// coefficient times `s_z / s_j` — the fused column solve is
    /// `s_z · D_s⁻¹ · C₀⁻¹ · c₀(z)` over the unscaled core's solve
    /// `c₀(z) = C₀[I, J]⁻¹ · C₀[I, z]`. A base-column position repeated in
    /// `extra_cols` yields its unit vector, and repeats within `extra_cols`
    /// are harmless.
    ///
    /// An extra column position names this matrix's column set, which is
    /// disjoint from its row set, so every extra denominator is nonzero by
    /// construction and only the base selection is validated. No output
    /// element is written on the error path and nothing is allocated.
    ///
    /// # Errors
    ///
    /// [`CollisionError`] when a position repeats within `base_rows` or
    /// within `base_cols`; the error carries the axis and the two positions
    /// within that slice.
    ///
    /// # Panics
    ///
    /// Panics, naming the operation and the offending operand, unless the
    /// base selection is square, every position is within bounds, `inverse`
    /// holds `k * k` elements, `col_coefficients` holds
    /// `extra_cols.len() * k` elements, and `scratch` holds at least
    /// `cauchy_scratch_len(k)` elements.
    pub fn submatrix_column_coefficients_into_scratch(
        &self,
        inverse: &mut [Elem<F>],
        col_coefficients: &mut [Elem<F>],
        base_rows: &[usize],
        base_cols: &[usize],
        extra_cols: &[usize],
        scratch: &mut [Elem<F>],
    ) -> Result<(), CollisionError> {
        const OPERATION: &str = "cauchy submatrix_column_coefficients_into_scratch";
        let k = self.check_square_selection(OPERATION, base_rows, base_cols);
        check_selection(OPERATION, "extra_cols", extra_cols, self.cols(), "columns");
        check_area::<F>(OPERATION, "inverse", inverse, k, k);
        check_area::<F>(
            OPERATION,
            "col_coefficients",
            col_coefficients,
            extra_cols.len(),
            k,
        );
        if k == 0 {
            // An empty base selection has no inverse and empty fused rows;
            // the batched cores cannot peel through an empty output.
            return Ok(());
        }
        let (factors, rest) =
            self.selection_factors(k, base_rows, base_cols, scratch, OPERATION)?;
        let (row_factors, col_factors) = factors.split_at_mut(k);
        if use_batched::<F>() {
            self.emit_column_coefficients_batched(
                k,
                base_rows,
                base_cols,
                extra_cols,
                row_factors,
                col_factors,
                rest,
                inverse,
                col_coefficients,
            );
        } else {
            self.emit_column_coefficients_elementwise(
                k,
                base_rows,
                base_cols,
                extra_cols,
                row_factors,
                col_factors,
                rest,
                inverse,
                col_coefficients,
            );
        }
        Ok(())
    }

    /// The fused columns of [`Self::submatrix_column_coefficients_into_scratch`]
    /// through the batch-inverting strategy: the inverse through
    /// [`emit_inverse_batched`], the extra-column row denominators
    /// batch-inverted through the first entry of each fused column row by
    /// [`emit_fused_batched`].
    #[allow(clippy::too_many_arguments)]
    fn emit_column_coefficients_batched(
        &self,
        k: usize,
        base_rows: &[usize],
        base_cols: &[usize],
        extra_cols: &[usize],
        row_factors: &[Elem<F>],
        col_factors: &[Elem<F>],
        rest: &mut [Elem<F>],
        inverse: &mut [Elem<F>],
        col_coefficients: &mut [Elem<F>],
    ) {
        let row = |i: usize| self.row[base_rows[i]];
        let col = |j: usize| self.col[base_cols[j]];
        emit_inverse_batched::<F, _, _>(k, row, col, row_factors, col_factors, inverse);
        let (prefix, suffix) = split_node_scratch::<F>(k, rest);
        emit_fused_batched::<F, _, _, _, _, _>(
            k,
            extra_cols.len(),
            |t| self.col[extra_cols[t]],
            |z| node_denominator::<F, _>(z, k, row),
            col,
            |j| col_factors[j],
            |t| self.col_scales[extra_cols[t]],
            col_coefficients,
            prefix,
            suffix,
        );
    }

    /// The fused columns of [`Self::submatrix_column_coefficients_into_scratch`]
    /// through the elementwise strategy: the inverse through
    /// [`emit_inverse_into_slice`], one inversion per extra column's
    /// row-denominator product.
    #[allow(clippy::too_many_arguments)]
    fn emit_column_coefficients_elementwise(
        &self,
        k: usize,
        base_rows: &[usize],
        base_cols: &[usize],
        extra_cols: &[usize],
        row_factors: &[Elem<F>],
        col_factors: &[Elem<F>],
        rest: &mut [Elem<F>],
        inverse: &mut [Elem<F>],
        col_coefficients: &mut [Elem<F>],
    ) {
        let row = |i: usize| self.row[base_rows[i]];
        let col = |j: usize| self.col[base_cols[j]];
        emit_inverse_into_slice::<F, _, _>(k, row, col, row_factors, col_factors, inverse);
        let (prefix, suffix) = split_node_scratch::<F>(k, rest);
        for (t, &position) in extra_cols.iter().enumerate() {
            let z = self.col[position];
            // ∏_l (z − x_l) over the selected rows: nonzero, since the row
            // and column point sets are disjoint.
            let scale = self.col_scales[position];
            let inv = node_denominator::<F, _>(z, k, row).inv();
            let row_product_inv = if scale.is_one() { inv } else { inv.mul(scale) };
            node_products::<F, _>(k, col, z, prefix, suffix);
            for j in 0..k {
                col_coefficients[t * k + j] = col_factors[j]
                    .mul(prefix[j])
                    .mul(suffix[j + 1])
                    .mul(row_product_inv);
            }
        }
    }

    /// The scaled Lagrange factor pairs of the whole square matrix.
    fn whole_factors<'a>(
        &'a self,
        k: usize,
        scratch: &'a mut [Elem<F>],
        operation: &str,
    ) -> SelectedFactors<'a, F> {
        check_scratch(operation, k, scratch);
        selected_factors::<F, _, _, _, _>(
            k,
            |i| self.row[i],
            |j| self.col[j],
            |i| self.row_scales[i],
            |j| self.col_scales[j],
            scratch,
            operation,
        )
    }

    /// Emits `G⁻¹` of the whole square matrix through `sink` as
    /// `(j, i, value)`.
    fn emit_inverse(
        &self,
        row_factors: &[Elem<F>],
        col_factors: &[Elem<F>],
        sink: impl FnMut(usize, usize, Elem<F>),
    ) {
        emit_inverse::<F, _, _>(
            |i| self.row[i],
            |j| self.col[j],
            row_factors,
            col_factors,
            sink,
        );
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
        let (rows, cols) = (self.rows(), self.cols());
        assert_eq!(
            (out.rows(), out.cols()),
            (rows, cols),
            "cauchy materialize_into_matrix: output shape mismatch"
        );
        if rows == 0 || cols == 0 {
            return;
        }
        if use_batched::<F>() {
            self.emit_cauchy_batched_indexed(out, Matrix::get, Matrix::set);
        } else {
            let unscaled_cols = self.col_scales.iter().all(|s| s.is_one());
            let col_pts = &self.col[..cols];
            let col_sc = &self.col_scales[..cols];
            for i in 0..rows {
                let x = self.row[i];
                let r = self.row_scales[i];
                match (r.is_one(), unscaled_cols) {
                    (true, true) => {
                        for (j, &y) in col_pts.iter().enumerate() {
                            out.set(i, j, x.sub(y).inv());
                        }
                    }
                    (false, true) => {
                        for (j, &y) in col_pts.iter().enumerate() {
                            out.set(i, j, r.mul(x.sub(y).inv()));
                        }
                    }
                    (true, false) => {
                        for (j, (&y, &s)) in col_pts.iter().zip(col_sc).enumerate() {
                            out.set(i, j, s.mul(x.sub(y).inv()));
                        }
                    }
                    (false, false) => {
                        for (j, (&y, &s)) in col_pts.iter().zip(col_sc).enumerate() {
                            out.set(i, j, r.mul(s).mul(x.sub(y).inv()));
                        }
                    }
                }
            }
        }
    }

    /// Writes the full `k × m` matrix as row-major packed little-endian byte
    /// lanes into `out`, with each row starting at a multiple of `row_stride`
    /// bytes.
    ///
    /// For each row `i`, only the canonical packed lanes
    /// `&mut row[..self.cols() * F::BYTES]` are written, matching
    /// `fgf::ops::pack` on the row's elements; any trailing padding bytes
    /// `row[self.cols() * F::BYTES..row_stride]` are left untouched. No
    /// allocation is performed and no scratch buffer is required.
    ///
    /// # Panics
    ///
    /// Panics, naming the operation and the offending operand, if
    /// `cols * F::BYTES` or `rows * row_stride` overflows `usize`, if
    /// `row_stride < cols * F::BYTES`, or if `out.len() != rows * row_stride`.
    pub fn materialize_into_packed_rows(&self, out: &mut [u8], row_stride: usize) {
        const OPERATION: &str = "cauchy materialize_into_packed_rows";
        let (rows, cols) = (self.rows(), self.cols());
        let width = F::BYTES;
        let row_bytes = cols
            .checked_mul(width)
            .unwrap_or_else(|| panic!("{OPERATION}: cols * F::BYTES overflows usize"));
        assert!(
            row_stride >= row_bytes,
            "{OPERATION}: row_stride {row_stride} is below row width {row_bytes} bytes"
        );
        let total_bytes = rows
            .checked_mul(row_stride)
            .unwrap_or_else(|| panic!("{OPERATION}: rows * row_stride overflows usize"));
        assert_eq!(
            out.len(),
            total_bytes,
            "{OPERATION}: output has {} bytes where rows * row_stride = {total_bytes} were required",
            out.len()
        );
        if rows == 0 || cols == 0 {
            return;
        }
        if use_batched::<F>() {
            self.emit_cauchy_batched_indexed(
                out,
                |buf, i, j| {
                    let offset = i * row_stride + j * width;
                    F::decode(&buf[offset..offset + width])
                },
                |buf, i, j, value| {
                    let offset = i * row_stride + j * width;
                    F::encode(&mut buf[offset..offset + width], value);
                },
            );
        } else {
            let unscaled_cols = self.col_scales.iter().all(|s| s.is_one());
            let col_pts = &self.col[..cols];
            let col_sc = &self.col_scales[..cols];
            for i in 0..rows {
                let x = self.row[i];
                let r = self.row_scales[i];
                let row = &mut out[i * row_stride..i * row_stride + row_bytes];
                match (r.is_one(), unscaled_cols) {
                    (true, true) => {
                        for (dst, &y) in row.chunks_exact_mut(width).zip(col_pts) {
                            F::encode(dst, x.sub(y).inv());
                        }
                    }
                    (false, true) => {
                        for (dst, &y) in row.chunks_exact_mut(width).zip(col_pts) {
                            F::encode(dst, r.mul(x.sub(y).inv()));
                        }
                    }
                    (true, false) => {
                        for ((dst, &y), &s) in row.chunks_exact_mut(width).zip(col_pts).zip(col_sc)
                        {
                            F::encode(dst, s.mul(x.sub(y).inv()));
                        }
                    }
                    (false, false) => {
                        for ((dst, &y), &s) in row.chunks_exact_mut(width).zip(col_pts).zip(col_sc)
                        {
                            F::encode(dst, r.mul(s).mul(x.sub(y).inv()));
                        }
                    }
                }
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
        let factors = self
            .whole_factors(k, scratch, "cauchy inverse_into_matrix_scratch")?
            .0;
        let (row_factors, col_factors) = factors.split_at_mut(k);
        if use_batched::<F>() {
            // Mirror `emit_inverse_batched`: stage exclusive prefix products
            // directly in `out`, so one matrix-wide scalar inversion serves
            // all `k²` entries.
            emit_inverse_batched_matrix::<F, _, _, _, _, _>(
                k,
                |i| self.row[i],
                |j| self.col[j],
                row_factors,
                col_factors,
                out,
                Matrix::get,
                Matrix::set,
            );
        } else {
            self.emit_inverse(row_factors, col_factors, |j, i, v| {
                out.set(j, i, v);
            });
        }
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
