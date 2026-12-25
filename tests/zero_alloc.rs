//! The steady-state scratch forms allocate nothing, proven by a counting
//! global allocator: the submatrix forms read their selection through the
//! descriptor and write only into caller-owned buffers, on the success path
//! and on the error path alike — over the elementwise strategy (`GF(2^8)`,
//! at or below 256 elements) and the batched strategy (`Mersenne31`, above).

#![cfg(feature = "std")]

#[path = "common/zero_alloc.rs"]
mod common;

use common::{TEST_LOCK, count_allocations};
use fgf::binary::{AES, Polynomial};
use fgf::prime::Mersenne31;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use structmat::{
    Cauchy, Vandermonde, cauchy_inverse_coefficients_into_scratch, cauchy_inverse_into_scratch,
    cauchy_row_combinations_into_scratch, cauchy_scratch_len, vandermonde_scratch_len,
};

/// GF(2^8) under the AES polynomial `0x11B`; at or below 256 elements, the
/// elementwise strategy.
type Gf8B = FiniteField<2, 8, Polynomial<AES>>;

/// Scales the row and column multipliers of an unscaled matrix by distinct
/// nonzero elements.
fn scaled<F: FieldBuffer>(cauchy: Cauchy<F>) -> Cauchy<F> {
    let scales = |len: usize, offset: u128| -> Vec<Elem<F>> {
        (0..len as u128)
            .map(|i| Elem::<F>::from_index(i + offset).expect("nonzero index"))
            .collect()
    };
    let row_scales = scales(cauchy.rows(), 100);
    let col_scales = scales(cauchy.cols(), 150);
    cauchy
        .with_scales(&row_scales, &col_scales)
        .expect("nonzero multipliers")
}

/// The descriptor's submatrix and whole-matrix forms write their outputs
/// without one allocation, including across varying selections and sizes
/// served by one scratch buffer.
fn submatrix_and_whole_forms_do_not_allocate<F: FieldBuffer>() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");
    let cauchy = scaled(Cauchy::<F>::indexed(5, 6).expect("within the field order"));
    let base_rows = [4usize, 0, 2];
    let base_cols = [5usize, 1, 3];
    let extra_rows = [1usize, 2, 1];
    let extra_cols = [0usize, 3];
    let mut inverse = vec![Elem::<F>::ZERO; 9];
    let mut row_weights = vec![Elem::<F>::ZERO; 9];
    let mut col_coefficients = vec![Elem::<F>::ZERO; 6];
    let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(3)];
    let square = scaled(Cauchy::<F>::indexed(5, 5).expect("within the field order"));
    let mut whole = vec![Elem::<F>::ZERO; 25];
    let mut whole_scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(5)];
    let mut dense_out = gfm::dense::Matrix::<F>::zeros(5, 5).expect("square matrix");
    // Selections of sizes 1, 2, and 3 with different row and column index
    // subsets, all served by the one scratch buffer above; the destinations
    // are sliced off the buffers the later whole-selection calls rewrite.
    type Selection = (
        &'static [usize],
        &'static [usize],
        &'static [usize],
        &'static [usize],
    );
    let selections: &[Selection] = &[
        (&[3], &[0], &[4], &[2]),
        (&[1, 4], &[5, 2], &[0], &[3, 1]),
        (&[0, 2, 4], &[1, 3, 5], &[2, 2], &[0, 4]),
    ];

    let allocations = count_allocations(|| {
        for &(rows, cols, extra_rows, extra_cols) in selections {
            let k = rows.len();
            cauchy
                .submatrix_inverse_into_scratch(&mut inverse[..k * k], rows, cols, &mut scratch)
                .expect("distinct positions");
            cauchy
                .submatrix_row_combinations_into_scratch(
                    &mut inverse[..k * k],
                    &mut row_weights[..extra_rows.len() * k],
                    rows,
                    cols,
                    extra_rows,
                    &mut scratch,
                )
                .expect("distinct positions");
            cauchy
                .submatrix_column_coefficients_into_scratch(
                    &mut inverse[..k * k],
                    &mut col_coefficients[..extra_cols.len() * k],
                    rows,
                    cols,
                    extra_cols,
                    &mut scratch,
                )
                .expect("distinct positions");
        }
        cauchy
            .submatrix_inverse_into_scratch(&mut inverse, &base_rows, &base_cols, &mut scratch)
            .expect("distinct positions");
        cauchy
            .submatrix_row_combinations_into_scratch(
                &mut inverse,
                &mut row_weights,
                &base_rows,
                &base_cols,
                &extra_rows,
                &mut scratch,
            )
            .expect("distinct positions");
        cauchy
            .submatrix_column_coefficients_into_scratch(
                &mut inverse,
                &mut col_coefficients,
                &base_rows,
                &base_cols,
                &extra_cols,
                &mut scratch,
            )
            .expect("distinct positions");
        square
            .inverse_into_scratch(&mut whole, &mut whole_scratch)
            .expect("valid cauchy inverts");
        square
            .inverse_into_matrix_scratch(&mut dense_out, &mut whole_scratch)
            .expect("valid cauchy inverts");
    });
    assert_eq!(allocations, 0);
}

#[test]
fn submatrix_and_whole_forms_do_not_allocate_on_both_strategies() {
    submatrix_and_whole_forms_do_not_allocate::<Gf8B>();
    submatrix_and_whole_forms_do_not_allocate::<Mersenne31>();
}

/// A repeated base position is reported without any allocation.
fn submatrix_error_paths_do_not_allocate<F: FieldBuffer>() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");
    let cauchy = scaled(Cauchy::<F>::indexed(5, 6).expect("within the field order"));
    let repeated = [0usize, 2, 2];
    let mut inverse = vec![Elem::<F>::ZERO; 9];
    let mut fused = vec![Elem::<F>::ZERO; 3];
    let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(3)];
    let allocations = count_allocations(|| {
        assert!(
            cauchy
                .submatrix_inverse_into_scratch(&mut inverse, &repeated, &[0, 1, 2], &mut scratch)
                .is_err()
        );
        assert!(
            cauchy
                .submatrix_row_combinations_into_scratch(
                    &mut inverse,
                    &mut fused,
                    &repeated,
                    &[0, 1, 2],
                    &[1],
                    &mut scratch
                )
                .is_err()
        );
        assert!(
            cauchy
                .submatrix_column_coefficients_into_scratch(
                    &mut inverse,
                    &mut fused,
                    &[0, 1, 2],
                    &repeated,
                    &[1],
                    &mut scratch
                )
                .is_err()
        );
    });
    assert_eq!(allocations, 0);
}

#[test]
fn submatrix_error_paths_do_not_allocate_on_both_strategies() {
    submatrix_error_paths_do_not_allocate::<Gf8B>();
    submatrix_error_paths_do_not_allocate::<Mersenne31>();
}

/// The slice-level cores and their collision error paths stay
/// allocation-free over both strategies.
fn slice_cores_do_not_allocate<F: FieldBuffer>() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");
    let point = |i: u128| Elem::<F>::from_index(i).expect("index below the order");
    let row: Vec<Elem<F>> = (5..9).map(&point).collect();
    let col: Vec<Elem<F>> = (9..13).map(&point).collect();
    let extra: Vec<Elem<F>> = [point(20), point(21)].into_iter().collect();
    let extra_rows: Vec<Elem<F>> = [point(20), point(21)].into_iter().collect();
    let mut inverse = vec![Elem::<F>::ZERO; 16];
    let mut fused = vec![Elem::<F>::ZERO; 8];
    let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(4)];
    let allocations = count_allocations(|| {
        cauchy_inverse_into_scratch(&mut inverse, &row, &col, &mut scratch)
            .expect("disjoint point sets");
        cauchy_inverse_coefficients_into_scratch(
            &mut inverse,
            &mut fused,
            &row,
            &col,
            &extra,
            &mut scratch,
        )
        .expect("disjoint point sets");
        cauchy_row_combinations_into_scratch(
            &mut inverse,
            &mut fused,
            &row,
            &col,
            &extra_rows,
            &mut scratch,
        )
        .expect("disjoint point sets");

        // The collision error paths: a column point in the row set, an extra
        // point in the row set, and an extra row in the column set, each
        // detected before anything is written. The fused destinations of the
        // error calls hold one extra row each.
        cauchy_inverse_into_scratch(&mut inverse, &row, &row, &mut scratch)
            .expect_err("identical row and column sets collide");
        cauchy_inverse_coefficients_into_scratch(
            &mut inverse,
            &mut fused[..4],
            &row,
            &col,
            &[point(5)],
            &mut scratch,
        )
        .expect_err("an extra point in the row set collides");
        cauchy_row_combinations_into_scratch(
            &mut inverse,
            &mut fused[..4],
            &row,
            &col,
            &[point(9)],
            &mut scratch,
        )
        .expect_err("an extra row in the column set collides");
    });
    assert_eq!(allocations, 0);
}

#[test]
fn slice_cores_do_not_allocate_on_both_strategies() {
    slice_cores_do_not_allocate::<Gf8B>();
    slice_cores_do_not_allocate::<Mersenne31>();
}

/// `Vandermonde::inverse_into_scratch` allocates nothing across empty, unit,
/// and general orders on both field families.
fn vandermonde_inverse_into_scratch_does_not_allocate<F: FieldBuffer>() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");
    let cases: Vec<Vandermonde<F>> = [0usize, 1, 2, 5, 8]
        .into_iter()
        .map(|n| {
            let points: Vec<Elem<F>> = (0..n as u128)
                .map(|i| Elem::<F>::from_index(i).expect("index below the order"))
                .collect();
            Vandermonde::<F>::from_points(&points).expect("distinct points")
        })
        .collect();
    let mut out = [Elem::<F>::ZERO; 64];
    let mut scratch = vec![Elem::<F>::ZERO; vandermonde_scratch_len(8)];
    let allocations = count_allocations(|| {
        for v in &cases {
            let n = v.rows();
            v.inverse_into_scratch(&mut out[..n * n], &mut scratch);
        }
    });
    assert_eq!(allocations, 0);
}

#[test]
fn vandermonde_inverse_into_scratch_does_not_allocate_on_both_strategies() {
    vandermonde_inverse_into_scratch_does_not_allocate::<Gf8B>();
    vandermonde_inverse_into_scratch_does_not_allocate::<Mersenne31>();
}

/// `Cauchy` materialization forms (`materialize_into`,
/// `materialize_into_matrix`, and `materialize_into_packed_rows`) allocate
/// nothing for unscaled, scaled, rectangular, strided, and empty matrices on
/// both strategies.
fn materialize_forms_do_not_allocate<F: FieldBuffer>() {
    let _guard = TEST_LOCK
        .lock()
        .expect("zero-allocation test lock poisoned");
    let unscaled = Cauchy::<F>::indexed(5, 6).expect("within the field order");
    let scaled_rect = scaled(Cauchy::<F>::indexed(5, 6).expect("within the field order"));
    let empty_rows = Cauchy::<F>::indexed(0, 6).expect("within the field order");
    let empty_cols = Cauchy::<F>::indexed(5, 0).expect("within the field order");
    let compact_stride = 6 * F::BYTES;
    let padded_stride = compact_stride + 3;
    let mut slice = vec![Elem::<F>::ZERO; 5 * 6];
    let mut dense = gfm::dense::Matrix::<F>::zeros(5, 6).expect("rectangular matrix");
    let mut packed_compact = vec![0u8; 5 * compact_stride];
    let mut packed_padded = vec![0xA5u8; 5 * padded_stride];
    let mut empty_rows_dense = gfm::dense::Matrix::<F>::zeros(0, 6).expect("empty matrix");
    let mut empty_cols_dense = gfm::dense::Matrix::<F>::zeros(5, 0).expect("empty matrix");
    let mut empty_cols_packed = vec![0xA5u8; 5 * 3];
    let allocations = count_allocations(|| {
        for cauchy in [&unscaled, &scaled_rect] {
            cauchy.materialize_into(&mut slice);
            cauchy.materialize_into_matrix(&mut dense);
            cauchy.materialize_into_packed_rows(&mut packed_compact, compact_stride);
            cauchy.materialize_into_packed_rows(&mut packed_padded, padded_stride);
        }
        empty_rows.materialize_into(&mut []);
        empty_rows.materialize_into_matrix(&mut empty_rows_dense);
        empty_rows.materialize_into_packed_rows(&mut [], compact_stride);
        empty_cols.materialize_into(&mut []);
        empty_cols.materialize_into_matrix(&mut empty_cols_dense);
        empty_cols.materialize_into_packed_rows(&mut empty_cols_packed, 3);
    });
    assert_eq!(allocations, 0);
}

#[test]
fn materialize_forms_do_not_allocate_on_both_strategies() {
    materialize_forms_do_not_allocate::<Gf8B>();
    materialize_forms_do_not_allocate::<Mersenne31>();
}
