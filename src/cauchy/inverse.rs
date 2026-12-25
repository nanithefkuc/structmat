//! Closed-form inverse of a square Cauchy matrix, `O(k²)` and pivot-free.
//!
//! For `C[i][j] = 1/(x_i − y_j)` with the row set `X` and column set `Y`
//! disjoint, write `A(t) = ∏_l (t − x_l)` over the row set and
//! `B(t) = ∏_h (t − y_h)` over the column set. The inverse has the
//! rational-Lagrange form
//!
//! ```text
//! R_i = B(x_i) / A'(x_i)     with A'(x_i) = ∏_{l≠i} (x_i − x_l)
//! C_j = A(y_j) / B'(y_j)     with B'(y_j) = ∏_{h≠j} (y_j − y_h)
//! C⁻¹[j][i] = R_i · C_j / (y_j − x_i).
//! ```
//!
//! The four set products cost `O(k²)`, and every denominator that can vanish
//! is validated with [`FieldElem::is_zero`] — a product of `(a − b)` terms is
//! zero exactly when two points coincide. A column point in the row set is
//! also a row point in the column set, so once the row scan has passed, the
//! column cross products are nonzero by construction and go unchecked.
//! Emitting the inverse is `O(k²)`, so the whole inverse is `O(k²)` with no
//! elimination and no pivoting. Nothing is written until every denominator is
//! known nonzero. The formulas are stated in terms of subtraction, so they
//! hold over every characteristic; in characteristic two `x − y` is `x + y`.
//!
//! Each point `z` outside the square core supports two fused orientations.
//! The column-solve orientation evaluates the extra Cauchy column `c(z)` and
//! emits `C⁻¹ · c(z)`. The generator row-combination orientation expresses
//! the extended row `C[z, J]` over the base rows,
//!
//! ```text
//! w_i = C[z, J] · C[I, J]⁻¹ [i] = R_i · ∏_{l≠i} (z − x_l) / ∏_h (z − y_h),
//! ```
//!
//! by Lagrange interpolation of `q_i(t) = A(t)/(t − x_i)` at the column
//! points. For the scaled matrix `G = D_r · C₀ · D_s` the generator
//! row-combination weights are `w_i^G = (r_z / r_i) · w_i`.
//!
//! The cores address points through an index-to-element closure, so a full
//! set and a selected submatrix share one body: the descriptor's submatrix
//! forms pass closures that read through their index selections, and gather
//! nothing.
//!
//! Each core selects its inversion strategy by field order, monomorphized
//! per field type: at or below 256 elements, the elementwise
//! [`FieldElem::inv`] per entry; above, Montgomery batch inversion through
//! [`batch_invert_assign_scratch`] — one inversion serves every inverse of a
//! product list. The two cores whose destination layout stages the exclusive
//! prefix products in place — the `k²` emission and the fused rows — keep
//! their own pass over a running suffix. Both strategies write bit-for-bit
//! the same values. The selection threshold is a measured decision; its
//! record is this crate's `BENCHMARKS.md`.

use fgf::ops::batch_invert_assign_scratch;
use fgf::prime::PrimeIdentity;
use fgf::{Elem, Field, FieldElem};

use crate::{CollisionAxis, CollisionError};

/// Whether the cores of this module use the batch-inverting strategy for
/// field `F`: above 256 elements, excluding characteristic-two fields up to
/// order 65,536 where direct inversion remains cheaper than batched products.
/// The threshold is a measured decision; its record is this crate's
/// `BENCHMARKS.md`.
pub(super) const fn use_batched<F: Field>() -> bool {
    F::ORDER > 256
        && !(<F::Characteristic as PrimeIdentity>::CHARACTERISTIC == 2 && F::ORDER <= 65_536)
}

/// Scratch element count the slice-level Cauchy inverse cores need for a
/// `k × k` matrix and any number of extra columns or rows.
///
/// # Panics
///
/// Panics when `4 * k + 2` overflows `usize`.
#[must_use]
pub const fn cauchy_scratch_len(k: usize) -> usize {
    match k.checked_mul(4) {
        // `4 * k` at or below `usize::MAX` leaves `4 * k + 2` within range:
        // `usize::MAX` is odd, so `4 * k` is at most `usize::MAX - 3`.
        Some(products) => products + 2,
        None => panic!("cauchy_scratch_len: 4 * k + 2 overflows usize"),
    }
}

/// The collision of two points within one set, at positions `first` and
/// `second`.
fn within_collision(axis: CollisionAxis, first: usize, second: usize) -> CollisionError {
    CollisionError {
        first_axis: axis,
        first_index: first,
        second_axis: axis,
        second_index: second,
    }
}

/// Validates the square core and computes the Lagrange factor pairs.
///
/// `row(i)` and `col(j)` yield the point at position `i` and `j` of the two
/// sets. Writes `R_i = B(x_i)/A'(x_i)` into `factors[..k]` and
/// `C_j = A(y_j)/B'(y_j)` into `factors[k..2k]`, checking every product that
/// can vanish with [`FieldElem::is_zero`] — the column cross products cannot,
/// once the row scan has passed. A zero product means two of its points
/// coincide; the colliding pair is then located by a targeted linear scan so
/// the error carries positions. `factors` must be at least `2 * k` long.
pub(super) fn lagrange_factors<F, R, C>(
    k: usize,
    row: R,
    col: C,
    factors: &mut [Elem<F>],
) -> Result<(), CollisionError>
where
    F: Field,
    R: Fn(usize) -> Elem<F>,
    C: Fn(usize) -> Elem<F>,
{
    let (row_factors, col_factors) = factors.split_at_mut(k);

    for (i, row_factor) in row_factors.iter_mut().enumerate() {
        let x = row(i);
        // ∏_h (x_i − y_h) is zero exactly when x_i lands in the column set.
        let cross = (0..k).fold(Elem::<F>::ONE, |acc, h| acc.mul(x.sub(col(h))));
        if cross.is_zero() {
            let h = (0..k)
                .find(|&h| col(h) == x)
                .expect("zero product implies a coincident point exists");
            return Err(CollisionError {
                first_axis: CollisionAxis::Row,
                first_index: i,
                second_axis: CollisionAxis::Col,
                second_index: h,
            });
        }
        // A'(x_i) is zero exactly when x_i repeats within the row set.
        let within = (0..k)
            .filter(|&l| l != i)
            .fold(Elem::<F>::ONE, |acc, l| acc.mul(x.sub(row(l))));
        if within.is_zero() {
            // The zero product fires at the first occurrence of a repeated
            // point, so the partner is the later position.
            let partner = (0..k)
                .find(|&l| l != i && row(l) == x)
                .expect("zero product implies a repeated point exists");
            return Err(within_collision(CollisionAxis::Row, i, partner));
        }
        *row_factor = cross.mul(within.inv());
    }

    for (j, col_factor) in col_factors.iter_mut().enumerate() {
        let y = col(j);
        // ∏_l (y_j − x_l) cannot vanish here: a column point in the row set
        // is also a row point in the column set, and the row scan above
        // returns on the first such row point.
        let cross = (0..k).fold(Elem::<F>::ONE, |acc, l| acc.mul(y.sub(row(l))));
        // B'(y_j) is zero exactly when y_j repeats within the column set.
        let within = (0..k)
            .filter(|&h| h != j)
            .fold(Elem::<F>::ONE, |acc, h| acc.mul(y.sub(col(h))));
        if within.is_zero() {
            // As in the row scan, the zero product fires at the first
            // occurrence of a repeated point.
            let partner = (0..k)
                .find(|&h| h != j && col(h) == y)
                .expect("zero product implies a repeated point exists");
            return Err(within_collision(CollisionAxis::Col, j, partner));
        }
        *col_factor = cross.mul(within.inv());
    }

    Ok(())
}

/// Shared shape checks of the slice-level Cauchy inverse cores.
///
/// `operation` names the calling operation in every panic message; `fused`
/// is the extra-columns or extra-rows destination, required to hold
/// `extra_len * k` elements.
fn check_shapes<F: Field>(
    operation: &str,
    inverse: &[Elem<F>],
    fused: &[Elem<F>],
    extra_len: usize,
    row: &[Elem<F>],
    col: &[Elem<F>],
    scratch: &[Elem<F>],
) {
    let k = row.len();
    assert_eq!(
        col.len(),
        k,
        "{operation}: col has {} entries where row has {k}",
        col.len()
    );
    let area = k
        .checked_mul(k)
        .unwrap_or_else(|| panic!("{operation}: k * k overflows usize for k = {k}"));
    assert_eq!(
        inverse.len(),
        area,
        "{operation}: inverse has {} entries where k * k = {area} were required",
        inverse.len()
    );
    let fused_area = extra_len
        .checked_mul(k)
        .unwrap_or_else(|| panic!("{operation}: extra.len() * k overflows usize"));
    assert_eq!(
        fused.len(),
        fused_area,
        "{operation}: fused destination has {} entries where extra.len() * k = {fused_area} were required",
        fused.len()
    );
    let need = cauchy_scratch_len(k);
    assert!(
        scratch.len() >= need,
        "{operation}: scratch has {} elements where at least {need} are required",
        scratch.len()
    );
}

/// Checks that `scratch` holds the [`cauchy_scratch_len`] elements the
/// descriptor's inverse forms need; `operation` names the caller in the panic.
pub(super) fn check_scratch<F: Field>(operation: &str, k: usize, scratch: &[Elem<F>]) {
    let need = cauchy_scratch_len(k);
    assert!(
        scratch.len() >= need,
        "{operation}: scratch has {} elements where at least {need} are required",
        scratch.len()
    );
}
/// The Lagrange factor pairs of a selection with the scratch the fused forms
/// need after them, or the collision that invalidated the selection.
pub(super) type SelectedFactors<'a, F> =
    Result<(&'a mut [Elem<F>], &'a mut [Elem<F>]), CollisionError>;

/// Computes the Lagrange factor pairs of a scaled matrix's inverse.
///
/// `row(i)`, `col(j)`, `row_scale(i)`, and `col_scale(j)` yield the points
/// and multipliers of the square core. Writes `R_i / r_i` into `scratch[..k]`
/// and `C_j / s_j` into `scratch[k..2k]`, the row and column multipliers of
/// `G = D_r · C₀ · D_s` divided into the unscaled factors so that
/// `G⁻¹[j][i] = (R_i / r_i) · (C_j / s_j) / (y_j − x_i)`. The multipliers are
/// nonzero by construction, and the factor computation — [`lagrange_factors`]
/// or [`batched_factors`], by field order — validates the point sets before
/// anything is written. Returns the factors and the remaining scratch, which
/// the fused forms use for prefix and suffix products. `operation` names the
/// caller in the panic.
pub(super) fn selected_factors<'a, F, R, C, RS, CS>(
    k: usize,
    row: R,
    col: C,
    row_scale: RS,
    col_scale: CS,
    scratch: &'a mut [Elem<F>],
    operation: &str,
) -> SelectedFactors<'a, F>
where
    F: Field,
    R: Fn(usize) -> Elem<F>,
    C: Fn(usize) -> Elem<F>,
    RS: Fn(usize) -> Elem<F>,
    CS: Fn(usize) -> Elem<F>,
{
    check_scratch(operation, k, scratch);
    let (factors, rest) = scratch.split_at_mut(2 * k);
    if use_batched::<F>() {
        batched_factors::<F, R, C>(k, row, col, factors, rest)?;
    } else {
        lagrange_factors::<F, R, C>(k, row, col, factors)?;
    }
    let (row_factors, col_factors) = factors.split_at_mut(k);
    if use_batched::<F>() {
        apply_scales_batched::<F, RS>(k, row_factors, row_scale, rest);
        apply_scales_batched::<F, CS>(k, col_factors, col_scale, rest);
    } else {
        for (i, factor) in row_factors.iter_mut().enumerate() {
            let scale = row_scale(i);
            if !scale.is_one() {
                *factor = factor.div(scale);
            }
        }
        for (j, factor) in col_factors.iter_mut().enumerate() {
            let scale = col_scale(j);
            if !scale.is_one() {
                *factor = factor.div(scale);
            }
        }
    }
    Ok((factors, rest))
}

/// Divides `factors[..k]` by `scale(0..k)` on batched fields.
///
/// Unit-scale axes return without inverting anything; when any multiplier
/// differs from [`Elem::ONE`], all `k` nonzero multipliers are inverted in a
/// single batch through [`batch_invert_assign_scratch`] using `rest[..2k]`.
fn apply_scales_batched<F, S>(k: usize, factors: &mut [Elem<F>], scale: S, rest: &mut [Elem<F>])
where
    F: Field,
    S: Fn(usize) -> Elem<F>,
{
    let (scales, workspace) = rest.split_at_mut(k);
    let scales = &mut scales[..k];
    let mut any_non_one = false;
    for (i, slot) in scales.iter_mut().enumerate() {
        let s = scale(i);
        any_non_one |= !s.is_one();
        *slot = s;
    }
    if any_non_one {
        batch_invert_assign_scratch::<F>(scales, &mut workspace[..k]);
        for (factor, &inv_scale) in factors.iter_mut().zip(scales.iter()) {
            *factor = factor.mul(inv_scale);
        }
    }
}

/// Emits `C⁻¹[j][i] = R_i · C_j / (y_j − x_i)` through `sink`, with
/// `row_factors` and `col_factors` already computed and validated.
pub(super) fn emit_inverse<F, R, C>(
    row: R,
    col: C,
    row_factors: &[Elem<F>],
    col_factors: &[Elem<F>],
    mut sink: impl FnMut(usize, usize, Elem<F>),
) where
    F: Field,
    R: Fn(usize) -> Elem<F>,
    C: Fn(usize) -> Elem<F>,
{
    for (j, &col_factor) in col_factors.iter().enumerate() {
        let y = col(j);
        for (i, &row_factor) in row_factors.iter().enumerate() {
            sink(j, i, row_factor.mul(col_factor).mul(y.sub(row(i)).inv()));
        }
    }
}

/// Emits `C⁻¹[j][i] = R_i · C_j / (y_j − x_i)` into a row-major `k × k`
/// slice through [`emit_inverse`], with the factors already computed and
/// validated.
pub(super) fn emit_inverse_into_slice<F, R, C>(
    k: usize,
    row: R,
    col: C,
    row_factors: &[Elem<F>],
    col_factors: &[Elem<F>],
    inverse: &mut [Elem<F>],
) where
    F: Field,
    R: Fn(usize) -> Elem<F>,
    C: Fn(usize) -> Elem<F>,
{
    emit_inverse::<F, _, _>(row, col, row_factors, col_factors, |j, i, v| {
        inverse[j * k + i] = v;
    });
}

/// The products of `(z − node_l)` that exclude position `l`: `prefix[l]` is
/// the product over `t < l` and `suffix[l]` the product over `t > l`.
pub(super) fn node_products<F, N>(
    k: usize,
    node: N,
    z: Elem<F>,
    prefix: &mut [Elem<F>],
    suffix: &mut [Elem<F>],
) where
    F: Field,
    N: Fn(usize) -> Elem<F>,
{
    prefix[0] = Elem::<F>::ONE;
    suffix[k] = Elem::<F>::ONE;
    for l in 0..k {
        prefix[l + 1] = prefix[l].mul(z.sub(node(l)));
    }
    for l in (0..k).rev() {
        suffix[l] = suffix[l + 1].mul(z.sub(node(l)));
    }
}

/// Splits fused-form scratch into the prefix and suffix buffers, `k + 1`
/// elements each.
pub(super) fn split_node_scratch<F: Field>(
    k: usize,
    rest: &mut [Elem<F>],
) -> (&mut [Elem<F>], &mut [Elem<F>]) {
    let (prefix, suffix) = rest.split_at_mut(k + 1);
    (prefix, &mut suffix[..=k])
}

/// Writes `C⁻¹` (row-major, `k × k`) into `inverse` for the Cauchy matrix on
/// row set `row` and column set `col`.
///
/// `row` and `col` must have equal length `k`, be distinct within each set,
/// and be disjoint. The [`FieldElem::is_zero`] checks over the
/// already-computed Lagrange denominators detect every violation; the error
/// names the two colliding positions, and no output element is written on
/// the error path.
///
/// # Errors
///
/// [`CollisionError`] when the point sets collide.
///
/// # Panics
/// Panics, naming the operation and the offending operand, when `col` is
/// shorter or longer than `row`, `inverse` is not `k * k` long, or `scratch`
/// is shorter than `cauchy_scratch_len(k)` elements.
pub fn cauchy_inverse_into_scratch<F: Field>(
    inverse: &mut [Elem<F>],
    row: &[Elem<F>],
    col: &[Elem<F>],
    scratch: &mut [Elem<F>],
) -> Result<(), CollisionError> {
    check_shapes(
        "cauchy_inverse_into_scratch",
        inverse,
        &[],
        0,
        row,
        col,
        scratch,
    );
    let k = row.len();
    if k == 0 {
        return Ok(());
    }
    if use_batched::<F>() {
        inverse_batched::<F, _, _>(k, |i| row[i], |j| col[j], scratch, inverse)
    } else {
        inverse_elementwise::<F, _, _>(k, |i| row[i], |j| col[j], scratch, inverse)
    }
}

/// The plain-inverse core through the elementwise strategy: the Lagrange
/// factors from [`lagrange_factors`], the emission through
/// [`emit_inverse_into_slice`]. `scratch` must hold [`cauchy_scratch_len`]
/// elements; no output is written on the error path.
pub(super) fn inverse_elementwise<F, R, C>(
    k: usize,
    row: R,
    col: C,
    scratch: &mut [Elem<F>],
    inverse: &mut [Elem<F>],
) -> Result<(), CollisionError>
where
    F: Field,
    R: Copy + Fn(usize) -> Elem<F>,
    C: Copy + Fn(usize) -> Elem<F>,
{
    let (factors, _) = scratch.split_at_mut(2 * k);
    lagrange_factors::<F, R, C>(k, row, col, factors)?;
    let (row_factors, col_factors) = factors.split_at_mut(k);
    emit_inverse_into_slice::<F, R, C>(k, row, col, row_factors, col_factors, inverse);
    Ok(())
}

/// The plain-inverse core through the batch-inverting strategy: the Lagrange
/// factors from [`batched_factors`], the emission through
/// [`emit_inverse_batched`]. `scratch` must hold [`cauchy_scratch_len`]
/// elements; no output is written on the error path.
pub(super) fn inverse_batched<F, R, C>(
    k: usize,
    row: R,
    col: C,
    scratch: &mut [Elem<F>],
    inverse: &mut [Elem<F>],
) -> Result<(), CollisionError>
where
    F: Field,
    R: Copy + Fn(usize) -> Elem<F>,
    C: Copy + Fn(usize) -> Elem<F>,
{
    let (factors, rest) = scratch.split_at_mut(2 * k);
    batched_factors::<F, R, C>(k, row, col, factors, rest)?;
    let (row_factors, col_factors) = factors.split_at_mut(k);
    emit_inverse_batched::<F, R, C>(k, row, col, row_factors, col_factors, inverse);
    Ok(())
}

/// Writes a Cauchy inverse and its products with additional Cauchy columns.
///
/// For the square matrix `A[i,j] = 1 / (row[i] − col[j])`, `inverse` receives
/// `A⁻¹` in row-major order. For every point `z` in `extra`, the corresponding
/// row of `extra_coefficients` receives `A⁻¹ · c(z)`, where
/// `c(z)[i] = 1 / (row[i] − z)`. This fused form lets erasure decoders cancel
/// already-known columns without materializing or multiplying by `A⁻¹`.
///
/// `row` and `col` must have equal length `k`, be distinct within each set,
/// and be disjoint. Every `extra` point must avoid the row set; repeats
/// within `extra` itself are harmless. The [`FieldElem::is_zero`] checks over
/// the already-computed Lagrange denominators detect every violation; the
/// error names the two colliding positions, and no output element is written
/// on the error path.
///
/// `inverse` must have length `k²`, `extra_coefficients` length
/// `extra.len() * k`, and `scratch` at least [`cauchy_scratch_len`] elements.
///
/// # Errors
///
/// [`CollisionError`] when the point sets collide.
///
/// # Panics
///
/// Panics, naming the operation and the offending operand, when `col` is
/// shorter or longer than `row`, `inverse` is not `k * k` long,
/// `extra_coefficients` is not `extra.len() * k` long, or `scratch` is
/// shorter than `cauchy_scratch_len(k)` elements.
pub fn cauchy_inverse_coefficients_into_scratch<F: Field>(
    inverse: &mut [Elem<F>],
    extra_coefficients: &mut [Elem<F>],
    row: &[Elem<F>],
    col: &[Elem<F>],
    extra: &[Elem<F>],
    scratch: &mut [Elem<F>],
) -> Result<(), CollisionError> {
    check_shapes(
        "cauchy_inverse_coefficients_into_scratch",
        inverse,
        extra_coefficients,
        extra.len(),
        row,
        col,
        scratch,
    );
    let k = row.len();
    if k == 0 {
        return Ok(());
    }
    if use_batched::<F>() {
        coefficients_batched::<F>(inverse, extra_coefficients, row, col, extra, scratch)
    } else {
        coefficients_elementwise::<F>(inverse, extra_coefficients, row, col, extra, scratch)
    }
}

/// Validates the extra points of a column-solve form before anything is
/// written: `∏_l (z − x_l)` is zero exactly when `z` lands in the row set.
fn check_extra_columns<F: Field>(
    k: usize,
    row: &[Elem<F>],
    extra: &[Elem<F>],
) -> Result<(), CollisionError> {
    for (extra_pos, &z) in extra.iter().enumerate() {
        if node_denominator::<F, _>(z, k, |l| row[l]).is_zero() {
            let l = row
                .iter()
                .position(|&x| x == z)
                .expect("zero product implies a coincident point exists");
            return Err(CollisionError {
                first_axis: CollisionAxis::Row,
                first_index: l,
                second_axis: CollisionAxis::Point,
                second_index: extra_pos,
            });
        }
    }
    Ok(())
}

/// Validates the extra row points of a row-combination form before anything
/// is written: `∏_h (z − y_h)` is zero exactly when `z` lands in the column
/// set.
fn check_extra_rows<F: Field>(
    k: usize,
    col: &[Elem<F>],
    extra_rows: &[Elem<F>],
) -> Result<(), CollisionError> {
    for (p, &z) in extra_rows.iter().enumerate() {
        if node_denominator::<F, _>(z, k, |h| col[h]).is_zero() {
            let h = col
                .iter()
                .position(|&y| y == z)
                .expect("zero product implies a coincident point exists");
            return Err(CollisionError {
                first_axis: CollisionAxis::Col,
                first_index: h,
                second_axis: CollisionAxis::Point,
                second_index: p,
            });
        }
    }
    Ok(())
}

/// The column-solve core of [`cauchy_inverse_coefficients_into_scratch`]
/// through the elementwise strategy: the Lagrange factors from
/// [`lagrange_factors`], the emission through [`emit_inverse_into_slice`],
/// and one inversion of each extra point's row-denominator product.
/// `scratch` must hold [`cauchy_scratch_len`] elements; no output is written
/// on the error path.
fn coefficients_elementwise<F: Field>(
    inverse: &mut [Elem<F>],
    extra_coefficients: &mut [Elem<F>],
    row: &[Elem<F>],
    col: &[Elem<F>],
    extra: &[Elem<F>],
    scratch: &mut [Elem<F>],
) -> Result<(), CollisionError> {
    let k = row.len();
    let (factors, rest) = scratch.split_at_mut(2 * k);
    lagrange_factors::<F, _, _>(k, |i| row[i], |j| col[j], factors)?;
    let (row_factors, col_factors) = factors.split_at_mut(k);
    check_extra_columns::<F>(k, row, extra)?;
    emit_inverse_into_slice::<F, _, _>(
        k,
        |i| row[i],
        |j| col[j],
        row_factors,
        col_factors,
        inverse,
    );

    // A⁻¹ · c(z): C_j · ∏_{h≠j}(z − y_h) / ∏_l(z − x_l). The denominator
    // is known nonzero, validated above.
    let (prefix, suffix) = split_node_scratch::<F>(k, rest);
    for (extra_pos, &z) in extra.iter().enumerate() {
        let row_product_inv = node_denominator::<F, _>(z, k, |l| row[l]).inv();
        node_products::<F, _>(k, |j| col[j], z, prefix, suffix);
        for j in 0..k {
            extra_coefficients[extra_pos * k + j] = col_factors[j]
                .mul(prefix[j])
                .mul(suffix[j + 1])
                .mul(row_product_inv);
        }
    }
    Ok(())
}

/// The column-solve core of [`cauchy_inverse_coefficients_into_scratch`]
/// through the batch-inverting strategy: the Lagrange factors from
/// [`batched_factors`], the emission through [`emit_inverse_batched`], and
/// the extra-point row denominators batch-inverted through the first entry
/// of each fused row by [`emit_fused_batched`]. `scratch` must hold
/// [`cauchy_scratch_len`] elements; no output is written on the error path.
#[allow(clippy::too_many_arguments)]
fn coefficients_batched<F: Field>(
    inverse: &mut [Elem<F>],
    extra_coefficients: &mut [Elem<F>],
    row: &[Elem<F>],
    col: &[Elem<F>],
    extra: &[Elem<F>],
    scratch: &mut [Elem<F>],
) -> Result<(), CollisionError> {
    let k = row.len();
    let (factors, rest) = scratch.split_at_mut(2 * k);
    batched_factors::<F, _, _>(k, |i| row[i], |j| col[j], factors, rest)?;
    let (row_factors, col_factors) = factors.split_at_mut(k);
    check_extra_columns::<F>(k, row, extra)?;
    emit_inverse_batched::<F, _, _>(k, |i| row[i], |j| col[j], row_factors, col_factors, inverse);
    let (prefix, suffix) = split_node_scratch::<F>(k, rest);
    emit_fused_batched::<F, _, _, _, _, _>(
        k,
        extra.len(),
        |p| extra[p],
        |z| node_denominator::<F, _>(z, k, |l| row[l]),
        |j| col[j],
        |j| col_factors[j],
        |_| Elem::<F>::ONE,
        extra_coefficients,
        prefix,
        suffix,
    );
    Ok(())
}

/// Writes a Cauchy inverse and the row-combination coefficients of extra row
/// points over the base rows.
///
/// For the square matrix `A` on row set `row` (`I`) and column set `col`
/// (`J`), `inverse` receives `A⁻¹` in row-major order — exactly as
/// [`cauchy_inverse_into_scratch`] writes it. For every point `z` in
/// `extra_rows`, the corresponding output row of `row_combinations` receives
/// `w = C[z, J] · A⁻¹`, row-major `[extra_row][base_row]`: the extended row
/// `C[z, :]` equals `Σ_i w_i · C[I, :]'s row i`, with the closed form
/// `w_i = R_i · ∏_{l≠i}(z − x_l) / ∏_h(z − y_h)`. For the scaled matrix
/// `G = D_r · C₀ · D_s` the generator weights are `w_i^G = (r_z / r_i) · w_i`.
///
/// Every `extra_rows` point must avoid the column set; a point of the row set
/// yields its unit vector, and repeats within `extra_rows` are harmless. The
/// [`FieldElem::is_zero`] checks over the already-computed Lagrange
/// denominators detect every violation; the error names the two colliding
/// positions, and no output element is written on the error path.
///
/// `inverse` must have length `k²`, `row_combinations` length
/// `extra_rows.len() * k`, and `scratch` at least [`cauchy_scratch_len`]
/// elements.
///
/// # Errors
///
/// [`CollisionError`] when the point sets collide.
///
/// # Panics
///
/// Panics, naming the operation and the offending operand, when `col` is
/// shorter or longer than `row`, `inverse` is not `k * k` long,
/// `row_combinations` is not `extra_rows.len() * k` long, or `scratch` is
/// shorter than `cauchy_scratch_len(k)` elements.
pub fn cauchy_row_combinations_into_scratch<F: Field>(
    inverse: &mut [Elem<F>],
    row_combinations: &mut [Elem<F>],
    row: &[Elem<F>],
    col: &[Elem<F>],
    extra_rows: &[Elem<F>],
    scratch: &mut [Elem<F>],
) -> Result<(), CollisionError> {
    check_shapes(
        "cauchy_row_combinations_into_scratch",
        inverse,
        row_combinations,
        extra_rows.len(),
        row,
        col,
        scratch,
    );
    let k = row.len();
    if k == 0 {
        return Ok(());
    }
    if use_batched::<F>() {
        row_combinations_batched::<F>(inverse, row_combinations, row, col, extra_rows, scratch)
    } else {
        row_combinations_elementwise::<F>(inverse, row_combinations, row, col, extra_rows, scratch)
    }
}

/// The row-combination core of [`cauchy_row_combinations_into_scratch`]
/// through the elementwise strategy: the Lagrange factors from
/// [`lagrange_factors`], the emission through [`emit_inverse_into_slice`],
/// and one inversion of each extra row's column-denominator product.
/// `scratch` must hold [`cauchy_scratch_len`] elements; no output is written
/// on the error path.
fn row_combinations_elementwise<F: Field>(
    inverse: &mut [Elem<F>],
    row_combinations: &mut [Elem<F>],
    row: &[Elem<F>],
    col: &[Elem<F>],
    extra_rows: &[Elem<F>],
    scratch: &mut [Elem<F>],
) -> Result<(), CollisionError> {
    let k = row.len();
    let (factors, rest) = scratch.split_at_mut(2 * k);
    lagrange_factors::<F, _, _>(k, |i| row[i], |j| col[j], factors)?;
    let (row_factors, col_factors) = factors.split_at_mut(k);
    check_extra_rows::<F>(k, col, extra_rows)?;
    emit_inverse_into_slice::<F, _, _>(
        k,
        |i| row[i],
        |j| col[j],
        row_factors,
        col_factors,
        inverse,
    );

    // w_i = R_i · ∏_{l≠i}(z − x_l) / ∏_h(z − y_h): the numerator is the
    // Lagrange interpolation of A(t)/(t − x_i) at the column points, built
    // over the row points through the prefix/suffix products. The
    // denominator is known nonzero, validated above.
    let (prefix, suffix) = split_node_scratch::<F>(k, rest);
    for (p, &z) in extra_rows.iter().enumerate() {
        let denominator_inv = node_denominator::<F, _>(z, k, |h| col[h]).inv();
        node_products::<F, _>(k, |i| row[i], z, prefix, suffix);
        for i in 0..k {
            row_combinations[p * k + i] = row_factors[i]
                .mul(prefix[i])
                .mul(suffix[i + 1])
                .mul(denominator_inv);
        }
    }
    Ok(())
}

/// The row-combination core of [`cauchy_row_combinations_into_scratch`]
/// through the batch-inverting strategy: the Lagrange factors from
/// [`batched_factors`], the emission through [`emit_inverse_batched`], and
/// the extra-row column denominators batch-inverted through the first entry
/// of each fused row by [`emit_fused_batched`]. `scratch` must hold
/// [`cauchy_scratch_len`] elements; no output is written on the error path.
fn row_combinations_batched<F: Field>(
    inverse: &mut [Elem<F>],
    row_combinations: &mut [Elem<F>],
    row: &[Elem<F>],
    col: &[Elem<F>],
    extra_rows: &[Elem<F>],
    scratch: &mut [Elem<F>],
) -> Result<(), CollisionError> {
    let k = row.len();
    let (factors, rest) = scratch.split_at_mut(2 * k);
    batched_factors::<F, _, _>(k, |i| row[i], |j| col[j], factors, rest)?;
    let (row_factors, col_factors) = factors.split_at_mut(k);
    check_extra_rows::<F>(k, col, extra_rows)?;
    emit_inverse_batched::<F, _, _>(k, |i| row[i], |j| col[j], row_factors, col_factors, inverse);
    let (prefix, suffix) = split_node_scratch::<F>(k, rest);
    emit_fused_batched::<F, _, _, _, _, _>(
        k,
        extra_rows.len(),
        |p| extra_rows[p],
        |z| node_denominator::<F, _>(z, k, |h| col[h]),
        |i| row[i],
        |i| row_factors[i],
        |_| Elem::<F>::ONE,
        row_combinations,
        prefix,
        suffix,
    );
    Ok(())
}

/// The product of `(z − node_l)` over a `k`-node set: the denominator of the
/// fused value at the extra point `z`, read through `node`.
pub(super) fn node_denominator<F, N>(z: Elem<F>, k: usize, node: N) -> Elem<F>
where
    F: Field,
    N: Fn(usize) -> Elem<F>,
{
    (0..k).fold(Elem::<F>::ONE, |acc, l| acc.mul(z.sub(node(l))))
}

/// Computes the Lagrange factor pairs with a constant number of inversions.
///
/// Writes the same `R_i` and `C_j` as [`lagrange_factors`] into `factors`
/// (at least `2 * k` long), using `prefix` (at least `2 * k` long) as the
/// workspace of [`batch_invert_assign_scratch`]. The within-set products
/// `A'(x_i)` and `B'(y_j)` are formed and checked first, inverted together
/// through one batch inversion, then multiplied by the cross products, of
/// which the row products are checked in a second pass — the column products
/// cannot vanish once the row pass has returned, as in [`lagrange_factors`].
/// An input carrying both a within-set repeat and a cross-set collision
/// reports the within-set repeat, where [`lagrange_factors`] reports
/// whichever it meets first in its scan; every input with one defect reports
/// the same pair through both.
pub(super) fn batched_factors<F, R, C>(
    k: usize,
    row: R,
    col: C,
    factors: &mut [Elem<F>],
    prefix: &mut [Elem<F>],
) -> Result<(), CollisionError>
where
    F: Field,
    R: Fn(usize) -> Elem<F>,
    C: Fn(usize) -> Elem<F>,
{
    if k == 0 {
        return Ok(());
    }
    // The reslice keeps the batch form's write set at the `2k` within-set
    // products.
    let factors = &mut factors[..2 * k];

    // The within-set products, each checked with `is_zero`.
    let (row_factors, col_factors) = factors.split_at_mut(k);

    for (i, row_factor) in row_factors.iter_mut().enumerate() {
        let x = row(i);
        let within = (0..k)
            .filter(|&l| l != i)
            .fold(Elem::<F>::ONE, |acc, l| acc.mul(x.sub(row(l))));
        if within.is_zero() {
            // The zero product fires at the first occurrence of a repeated
            // point, so the partner is the later position.
            let partner = (0..k)
                .find(|&l| l != i && row(l) == x)
                .expect("zero product implies a repeated point exists");
            return Err(within_collision(CollisionAxis::Row, i, partner));
        }
        *row_factor = within;
    }
    for (j, col_factor) in col_factors.iter_mut().enumerate() {
        let y = col(j);
        let within = (0..k)
            .filter(|&h| h != j)
            .fold(Elem::<F>::ONE, |acc, h| acc.mul(y.sub(col(h))));
        if within.is_zero() {
            // As in the row scan, the zero product fires at the first
            // occurrence of a repeated point.
            let partner = (0..k)
                .find(|&h| h != j && col(h) == y)
                .expect("zero product implies a repeated point exists");
            return Err(within_collision(CollisionAxis::Col, j, partner));
        }
        *col_factor = within;
    }

    // Batch inversion of the `2k` within-set products through `fgf`'s batch
    // form: one inversion serves the whole batch. Every product is nonzero —
    // each was checked above — so the form writes exactly the per-entry
    // inverses.
    batch_invert_assign_scratch::<F>(factors, prefix);

    // The cross products, each checked with `is_zero`, fold into the factors.
    let (row_factors, col_factors) = factors.split_at_mut(k);

    for (i, row_factor) in row_factors.iter_mut().enumerate() {
        let x = row(i);
        let cross = (0..k).fold(Elem::<F>::ONE, |acc, h| acc.mul(x.sub(col(h))));
        if cross.is_zero() {
            let h = (0..k)
                .find(|&h| col(h) == x)
                .expect("zero product implies a coincident point exists");
            return Err(CollisionError {
                first_axis: CollisionAxis::Row,
                first_index: i,
                second_axis: CollisionAxis::Col,
                second_index: h,
            });
        }
        *row_factor = cross.mul(*row_factor);
    }
    for (j, col_factor) in col_factors.iter_mut().enumerate() {
        let y = col(j);
        // The cross product cannot vanish here: a column point in the row
        // set is also a row point in the column set, and the row pass above
        // returns on the first such row point.
        let cross = (0..k).fold(Elem::<F>::ONE, |acc, l| acc.mul(y.sub(row(l))));
        *col_factor = cross.mul(*col_factor);
    }
    Ok(())
}

/// Emits `C⁻¹[j][i] = R_i · C_j / (y_j − x_i)` into `inverse` (row-major)
/// through one batch inversion of the `k²` differences.
///
/// The forward pass stores, at each entry, the product of the differences
/// before it; the single inversion of the full product then serves every
/// entry, whose own difference is read back from the running suffix. The
/// pass stays in place: the exclusive prefix products occupy the
/// destination itself, where [`batch_invert_assign_scratch`] would need a
/// `k²` workspace beside the values. Every difference is nonzero: the
/// factor computation has validated each row point against the whole
/// column set.
pub(super) fn emit_inverse_batched<F, R, C>(
    k: usize,
    row: R,
    col: C,
    row_factors: &[Elem<F>],
    col_factors: &[Elem<F>],
    inverse: &mut [Elem<F>],
) where
    F: Field,
    R: Fn(usize) -> Elem<F>,
    C: Fn(usize) -> Elem<F>,
{
    if k == 0 {
        return;
    }
    let mut total = Elem::<F>::ONE;
    for j in 0..k {
        let y = col(j);
        for i in 0..k {
            inverse[j * k + i] = total;
            total = total.mul(y.sub(row(i)));
        }
    }
    let mut suffix_inverse = total.inv();
    for j in (0..k).rev() {
        let y = col(j);
        for i in (0..k).rev() {
            let difference = y.sub(row(i));
            inverse[j * k + i] = row_factors[i]
                .mul(col_factors[j])
                .mul(suffix_inverse.mul(inverse[j * k + i]));
            suffix_inverse = suffix_inverse.mul(difference);
        }
    }
}

/// Emits `C⁻¹[j][i] = R_i · C_j / (y_j − x_i)` through caller-supplied
/// `get`/`set` accessors using one matrix-wide batch inversion of all `k²`
/// differences, matching [`emit_inverse_batched`].
///
/// The exclusive prefix products occupy the destination through `set` in the
/// forward pass and are read back through `get` during the reverse pass, so
/// one scalar inversion serves the whole matrix without allocating or touching
/// `scratch`. Every difference is nonzero: the factor computation has
/// validated each row point against the whole column set.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_inverse_batched_matrix<F, T, R, C, G, S>(
    k: usize,
    row: R,
    col: C,
    row_factors: &[Elem<F>],
    col_factors: &[Elem<F>],
    out: &mut T,
    get: G,
    mut set: S,
) where
    F: Field,
    T: ?Sized,
    R: Fn(usize) -> Elem<F>,
    C: Fn(usize) -> Elem<F>,
    G: Fn(&T, usize, usize) -> Elem<F>,
    S: FnMut(&mut T, usize, usize, Elem<F>),
{
    if k == 0 {
        return;
    }
    let mut total = Elem::<F>::ONE;
    for j in 0..k {
        let y = col(j);
        for i in 0..k {
            set(out, j, i, total);
            total = total.mul(y.sub(row(i)));
        }
    }
    let mut suffix_inverse = total.inv();
    for j in (0..k).rev() {
        let y = col(j);
        for i in (0..k).rev() {
            let difference = y.sub(row(i));
            let value = row_factors[i]
                .mul(col_factors[j])
                .mul(suffix_inverse.mul(get(out, j, i)));
            set(out, j, i, value);
            suffix_inverse = suffix_inverse.mul(difference);
        }
    }
}

/// Emits the fused rows of a batched form into `fused`, batch-inverting the
/// per-extra-point denominators through the output rows in place.
///
/// For the extra point `z = point(p)`, the row `p` of `fused` receives, at
/// position `i`, the value
/// `factor(i) · extra_scale(p) · prefix(i) · suffix(i + 1) / denominator(z(p))`,
/// where the prefix and suffix products exclude position `i` of the node set
/// and `denominator(z)` is the extra point's product over the opposite set.
/// `extra_scale(p)` is folded once per extra point into the inverted
/// denominator (skipping unit multiplications). For `k >= 2`, the exclusive
/// prefix product occupies `fused[p * k]` and the evaluated denominator is
/// cached in `fused[p * k + 1]`, so each extra-point denominator is evaluated
/// once and both slots are read before row `p` is overwritten. For `k == 1`,
/// each row has a single slot, so the denominator is recomputed once in the
/// reverse pass while skipping the trivial prefix/suffix products. An empty
/// base selection (`k == 0`) or empty extra set (`extra_len == 0`) emits
/// nothing.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_fused_batched<F, P, D, N, W, S>(
    k: usize,
    extra_len: usize,
    point: P,
    denominator: D,
    node: N,
    factor: W,
    extra_scale: S,
    fused: &mut [Elem<F>],
    prefix: &mut [Elem<F>],
    suffix: &mut [Elem<F>],
) where
    F: Field,
    P: Fn(usize) -> Elem<F>,
    D: Fn(Elem<F>) -> Elem<F>,
    N: Fn(usize) -> Elem<F>,
    W: Fn(usize) -> Elem<F>,
    S: Fn(usize) -> Elem<F>,
{
    if k == 0 || extra_len == 0 {
        return;
    }
    if k == 1 {
        let mut total = Elem::<F>::ONE;
        for (p, slot) in fused.iter_mut().enumerate().take(extra_len) {
            *slot = total;
            total = total.mul(denominator(point(p)));
        }
        let mut suffix_inverse = total.inv();
        for p in (0..extra_len).rev() {
            let z = point(p);
            let scale = extra_scale(p);
            let denominator_inv = suffix_inverse.mul(fused[p]);
            suffix_inverse = suffix_inverse.mul(denominator(z));
            let scaled_inv = if scale.is_one() {
                denominator_inv
            } else {
                denominator_inv.mul(scale)
            };
            fused[p] = factor(0).mul(scaled_inv);
        }
        return;
    }
    let mut total = Elem::<F>::ONE;
    for p in 0..extra_len {
        let d = denominator(point(p));
        fused[p * k] = total;
        fused[p * k + 1] = d;
        total = total.mul(d);
    }
    let mut suffix_inverse = total.inv();
    for p in (0..extra_len).rev() {
        let z = point(p);
        let scale = extra_scale(p);
        let d = fused[p * k + 1];
        let denominator_inv = suffix_inverse.mul(fused[p * k]);
        suffix_inverse = suffix_inverse.mul(d);
        let scaled_inv = if scale.is_one() {
            denominator_inv
        } else {
            denominator_inv.mul(scale)
        };
        node_products::<F, _>(k, &node, z, prefix, suffix);
        for i in 0..k {
            fused[p * k + i] = factor(i).mul(prefix[i]).mul(suffix[i + 1]).mul(scaled_inv);
        }
    }
}
