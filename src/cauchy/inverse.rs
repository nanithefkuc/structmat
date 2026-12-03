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
//! The four set products cost `O(k²)`, every denominator is validated with
//! [`FieldElem::is_zero`] — a product of `(a − b)` terms is zero exactly when
//! two points coincide — and emitting the inverse is `O(k²)`, so the whole
//! inverse is `O(k²)` with no elimination and no pivoting. Nothing is written
//! until every denominator is known nonzero. The formulas are stated in
//! terms of subtraction, so they hold over every characteristic; in
//! characteristic two `x − y` is `x + y`.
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

use fgf::{Elem, Field, FieldElem};

use crate::{CollisionAxis, CollisionError};

/// Scratch element count the slice-level Cauchy inverse cores need for a
/// `k × k` matrix and any number of extra columns or rows.
///
/// # Panics
///
/// Panics when `4 * k + 2` overflows `usize`.
#[must_use]
pub const fn cauchy_scratch_len(k: usize) -> usize {
    match k.checked_mul(4) {
        Some(products) => match products.checked_add(2) {
            Some(len) => len,
            None => panic!("cauchy_scratch_len: 4 * k + 2 overflows usize"),
        },
        None => panic!("cauchy_scratch_len: 4 * k + 2 overflows usize"),
    }
}

/// Validates the square core and computes the Lagrange factor pairs.
///
/// Writes `R_i = B(x_i)/A'(x_i)` into `factors[..k]` and
/// `C_j = A(y_j)/B'(y_j)` into `factors[k..2k]`, checking every product with
/// [`FieldElem::is_zero`]. A zero product means two of its points coincide;
/// the colliding pair is then located by a targeted linear scan so the error
/// carries positions. `factors` must be at least `2 * row.len()` long.
pub(super) fn lagrange_factors<F: Field>(
    row: &[Elem<F>],
    col: &[Elem<F>],
    factors: &mut [Elem<F>],
) -> Result<(), CollisionError> {
    let k = row.len();
    let (row_factors, col_factors) = factors.split_at_mut(k);

    for (i, &x) in row.iter().enumerate() {
        // ∏_h (x_i − y_h) is zero exactly when x_i lands in the column set.
        let cross = col.iter().fold(Elem::<F>::ONE, |acc, &y| acc.mul(x.sub(y)));
        if cross.is_zero() {
            let h = col
                .iter()
                .position(|&y| y == x)
                .expect("zero product implies a coincident point exists");
            return Err(CollisionError {
                first_axis: CollisionAxis::Row,
                first_index: i,
                second_axis: CollisionAxis::Col,
                second_index: h,
            });
        }
        // A'(x_i) is zero exactly when x_i repeats within the row set.
        let within = row
            .iter()
            .enumerate()
            .filter(|&(l, _)| l != i)
            .fold(Elem::<F>::ONE, |acc, (_, &other)| acc.mul(x.sub(other)));
        if within.is_zero() {
            let partner = (0..k)
                .find(|&l| l != i && row[l] == x)
                .expect("zero product implies a repeated point exists");
            let (first, second) = if partner < i {
                (partner, i)
            } else {
                (i, partner)
            };
            return Err(CollisionError {
                first_axis: CollisionAxis::Row,
                first_index: first,
                second_axis: CollisionAxis::Row,
                second_index: second,
            });
        }
        row_factors[i] = cross.mul(within.inv());
    }

    for (j, &y) in col.iter().enumerate() {
        // ∏_l (y_j − x_l) is zero exactly when y_j lands in the row set.
        let cross = row.iter().fold(Elem::<F>::ONE, |acc, &x| acc.mul(y.sub(x)));
        if cross.is_zero() {
            let l = row
                .iter()
                .position(|&x| x == y)
                .expect("zero product implies a coincident point exists");
            return Err(CollisionError {
                first_axis: CollisionAxis::Row,
                first_index: l,
                second_axis: CollisionAxis::Col,
                second_index: j,
            });
        }
        // B'(y_j) is zero exactly when y_j repeats within the column set.
        let within = col
            .iter()
            .enumerate()
            .filter(|&(h, _)| h != j)
            .fold(Elem::<F>::ONE, |acc, (_, &other)| acc.mul(y.sub(other)));
        if within.is_zero() {
            let partner = (0..k)
                .find(|&h| h != j && col[h] == y)
                .expect("zero product implies a repeated point exists");
            let (first, second) = if partner < j {
                (partner, j)
            } else {
                (j, partner)
            };
            return Err(CollisionError {
                first_axis: CollisionAxis::Col,
                first_index: first,
                second_axis: CollisionAxis::Col,
                second_index: second,
            });
        }
        col_factors[j] = cross.mul(within.inv());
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

/// Emits `C⁻¹[j][i] = R_i · C_j / (y_j − x_i)` through `sink`, with
/// `row_factors` and `col_factors` already computed and validated.
pub(super) fn emit_inverse<F: Field>(
    row: &[Elem<F>],
    col: &[Elem<F>],
    row_factors: &[Elem<F>],
    col_factors: &[Elem<F>],
    mut sink: impl FnMut(usize, usize, Elem<F>),
) {
    for (j, &y) in col.iter().enumerate() {
        for (i, &x) in row.iter().enumerate() {
            sink(j, i, row_factors[i].mul(col_factors[j]).mul(y.sub(x).inv()));
        }
    }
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

/// Computes the Lagrange factor pairs of a scaled matrix's inverse.
///
/// Writes `R_i / r_i` into `scratch[..k]` and `C_j / s_j` into
/// `scratch[k..2k]`, the row and column multipliers of `G = D_r · C₀ · D_s`
/// divided into the unscaled factors so that `G⁻¹[j][i] = (R_i / r_i) ·
/// (C_j / s_j) / (y_j − x_i)`. The multipliers are nonzero by construction,
/// and [`lagrange_factors`] validates the point sets before anything is
/// written. `operation` names the caller in the panic.
pub(super) fn scaled_inverse_factors<'a, F: Field>(
    row: &[Elem<F>],
    col: &[Elem<F>],
    row_scales: &[Elem<F>],
    col_scales: &[Elem<F>],
    scratch: &'a mut [Elem<F>],
    operation: &str,
) -> Result<&'a mut [Elem<F>], CollisionError> {
    let k = row.len();
    check_scratch(operation, k, scratch);
    let (factors, _) = scratch.split_at_mut(2 * k);
    lagrange_factors::<F>(row, col, factors)?;
    let (row_factors, col_factors) = factors.split_at_mut(k);
    for (factor, scale) in row_factors.iter_mut().zip(row_scales) {
        *factor = factor.div(*scale);
    }
    for (factor, scale) in col_factors.iter_mut().zip(col_scales) {
        *factor = factor.div(*scale);
    }
    Ok(factors)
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
///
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
    let (factors, _) = scratch.split_at_mut(2 * k);
    lagrange_factors::<F>(row, col, factors)?;
    let (row_factors, col_factors) = factors.split_at_mut(k);
    emit_inverse::<F>(row, col, row_factors, col_factors, |j, i, v| {
        inverse[j * k + i] = v;
    });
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
    let (factors, rest) = scratch.split_at_mut(2 * k);
    let (prefix, suffix) = rest.split_at_mut(k + 1);
    let suffix = &mut suffix[..=k];
    lagrange_factors::<F>(row, col, factors)?;
    let (row_factors, col_factors) = factors.split_at_mut(k);

    // Validate every extra point's denominator before writing anything:
    // ∏_l (z − x_l) is zero exactly when z lands in the row set.
    for (extra_pos, &z) in extra.iter().enumerate() {
        if row
            .iter()
            .fold(Elem::<F>::ONE, |acc, &x| acc.mul(z.sub(x)))
            .is_zero()
        {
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

    emit_inverse::<F>(row, col, row_factors, col_factors, |j, i, v| {
        inverse[j * k + i] = v;
    });

    // A⁻¹ · c(z): C_j · ∏_{h≠j}(z − y_h) / ∏_l(z − x_l). The denominator is
    // known nonzero, validated above.
    for (extra_pos, &z) in extra.iter().enumerate() {
        let row_product_inv = row
            .iter()
            .fold(Elem::<F>::ONE, |acc, &x| acc.mul(z.sub(x)))
            .inv();
        prefix[0] = Elem::<F>::ONE;
        suffix[k] = Elem::<F>::ONE;
        for j in 0..k {
            prefix[j + 1] = prefix[j].mul(z.sub(col[j]));
        }
        for j in (0..k).rev() {
            suffix[j] = suffix[j + 1].mul(z.sub(col[j]));
        }
        for j in 0..k {
            extra_coefficients[extra_pos * k + j] = col_factors[j]
                .mul(prefix[j])
                .mul(suffix[j + 1])
                .mul(row_product_inv);
        }
    }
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
    let (factors, rest) = scratch.split_at_mut(2 * k);
    let (prefix, suffix) = rest.split_at_mut(k + 1);
    let suffix = &mut suffix[..=k];
    lagrange_factors::<F>(row, col, factors)?;
    let (row_factors, col_factors) = factors.split_at_mut(k);

    // Validate every extra row point's denominator before writing anything:
    // ∏_h (z − y_h) is zero exactly when z lands in the column set.
    for (p, &z) in extra_rows.iter().enumerate() {
        if col
            .iter()
            .fold(Elem::<F>::ONE, |acc, &y| acc.mul(z.sub(y)))
            .is_zero()
        {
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

    emit_inverse::<F>(row, col, row_factors, col_factors, |j, i, v| {
        inverse[j * k + i] = v;
    });

    // w_i = R_i · ∏_{l≠i}(z − x_l) / ∏_h(z − y_h): the numerator is the
    // Lagrange interpolation of A(t)/(t − x_i) at the column points, built
    // over the row points through the prefix/suffix products. The
    // denominator is known nonzero, validated above.
    for (p, &z) in extra_rows.iter().enumerate() {
        let denominator_inv = col
            .iter()
            .fold(Elem::<F>::ONE, |acc, &y| acc.mul(z.sub(y)))
            .inv();
        prefix[0] = Elem::<F>::ONE;
        suffix[k] = Elem::<F>::ONE;
        for i in 0..k {
            prefix[i + 1] = prefix[i].mul(z.sub(row[i]));
        }
        for i in (0..k).rev() {
            suffix[i] = suffix[i + 1].mul(z.sub(row[i]));
        }
        for i in 0..k {
            row_combinations[p * k + i] = row_factors[i]
                .mul(prefix[i])
                .mul(suffix[i + 1])
                .mul(denominator_inv);
        }
    }
    Ok(())
}
