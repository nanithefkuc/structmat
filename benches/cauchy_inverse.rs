//! Closed-form structured inverses versus the general `Ple` inverse.
//!
//! The `O(k²)` claims are only worth making if the closed forms actually beat
//! the `O(k³)` elimination across the useful range. Each matched pair computes
//! the same result from the same input matrix; the numbers land in
//! `BENCHMARKS.md`.
//!
//! Fairness rules the harness follows:
//!
//! - the closed-form paths own their output and scratch buffers outside the
//!   timed loop, so no allocation or re-initialization is billed to them;
//! - the `Ple` path reuses one decomposition's storage across iterations
//!   through `Ple::redecompose`, so neither an allocation nor a drop sits in
//!   the timed loop; refilling the input matrix stays paid for, as the input
//!   read does on the closed-form side.

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use fgf::{
    Elem, Field, FieldBuffer, FieldElem, FiniteField,
    binary::{AES, Polynomial, Rijndael16},
    extension::Extension,
    prime::{Goldilocks, Mersenne31},
};
use gfm::dense::{Matrix, Ple};
use std::hint::black_box;
use structmat::{
    Cauchy, Vandermonde, cauchy_row_combinations_into_scratch, cauchy_scratch_len,
    vandermonde_scratch_len,
};

/// GF(2^8) under the AES polynomial `0x11B`, the wire field of the
/// characteristic-two fixtures.
type Gf8B = FiniteField<2, 8, Polynomial<AES>>;

/// GF(2^16) as a degree-two tower over `Rijndael16`.
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

/// Refills `ple`'s storage with `mat`, row by row.
fn refill<F: FieldBuffer>(ple: &mut Ple<F>, mat: &Matrix<F>) {
    ple.redecompose(|view| {
        for r in 0..mat.rows() {
            view.row_mut(r).copy_from_slice(mat.row(r));
        }
    });
}

/// Full `k × k` Cauchy inverse: closed-form slice, closed-form matrix, and
/// `Ple`, all from one materialized matrix.
fn bench_cauchy_inverse<F: FieldBuffer>(c: &mut Criterion, field: &str) {
    let mut group = c.benchmark_group("cauchy_inverse");
    for k in [4usize, 8, 16, 32, 64] {
        let cauchy = Cauchy::<F>::indexed(k, k).expect("2k within the field order");
        let mut mat = Matrix::<F>::zeros(k, k).unwrap();
        cauchy.materialize_into_matrix(&mut mat);
        let mut out = vec![Elem::<F>::ZERO; k * k];
        let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(k)];
        let mut mat_out = Matrix::<F>::zeros(k, k).unwrap();
        let mut mat_scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(k)];
        let mut ple = Ple::decompose(mat.clone());

        group.bench_with_input(
            BenchmarkId::new(format!("{field}/closed_form"), k),
            &k,
            |b, _| {
                b.iter(|| {
                    cauchy
                        .inverse_into_scratch(&mut out, &mut scratch)
                        .expect("valid cauchy inverts");
                    black_box(&out);
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new(format!("{field}/closed_form_matrix"), k),
            &k,
            |b, _| {
                b.iter(|| {
                    cauchy
                        .inverse_into_matrix_scratch(&mut mat_out, &mut mat_scratch)
                        .expect("valid cauchy inverts");
                    black_box(&mat_out);
                });
            },
        );
        group.bench_with_input(BenchmarkId::new(format!("{field}/ple"), k), &k, |b, _| {
            b.iter(|| {
                refill(&mut ple, &mat);
                ple.inverse_into(&mut mat_out).unwrap();
                black_box(&mat_out);
            });
        });
    }
    group.finish();
}

/// Streaming Reed–Solomon erasure geometry at `(k, r)`: `r` erased data rows
/// are recovered from the `k - r` surviving data symbols and `r` received
/// repairs. One `cauchy_row_combinations_into_scratch` call emits the `r × r`
/// inverse of the erased-rows × repairs block and the `(k - r) × r`
/// coefficients that express each surviving data row over the erased rows.
fn bench_fused_erasure<F: Field>(c: &mut Criterion, field: &str) {
    let mut group = c.benchmark_group("cauchy_fused_erasure");
    for (k, r) in [(16usize, 4usize), (32, 8), (64, 8), (64, 16)] {
        let point = |i: u128| Elem::<F>::from_index(i).expect("point within the field order");
        let erased: Vec<Elem<F>> = (0..r as u128).map(point).collect();
        let repairs: Vec<Elem<F>> = (r as u128..2 * r as u128).map(point).collect();
        let surviving: Vec<Elem<F>> = (2 * r as u128..(k + r) as u128).map(point).collect();
        let mut inverse = vec![Elem::<F>::ZERO; r * r];
        let mut row_combinations = vec![Elem::<F>::ZERO; (k - r) * r];
        let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(r)];

        group.bench_with_input(
            BenchmarkId::new(field, format!("{k}+{r}")),
            &(k, r),
            |b, _| {
                b.iter(|| {
                    cauchy_row_combinations_into_scratch::<F>(
                        &mut inverse,
                        &mut row_combinations,
                        &erased,
                        &repairs,
                        &surviving,
                        &mut scratch,
                    )
                    .expect("disjoint point sets");
                    black_box(&inverse);
                    black_box(&row_combinations);
                });
            },
        );
    }
    group.finish();
}

/// Submatrix fused erasure geometry at `(k, r)`: unscaled `Cauchy::indexed`
/// submatrix row combinations and column coefficients exercise both the
/// unit-scale fast path and batched fused denominator caching.
fn bench_cauchy_submatrix_fused<F: Field>(c: &mut Criterion, field: &str) {
    let mut group = c.benchmark_group("cauchy_submatrix_fused");
    for (k, r) in [(16usize, 4usize), (32, 8), (64, 8), (64, 16)] {
        let base_rows: Vec<usize> = (0..r).collect();
        let base_cols: Vec<usize> = (0..r).collect();
        let extra: Vec<usize> = (r..k).collect();
        let row_cauchy = Cauchy::<F>::indexed(k, r).expect("k + r within the field order");
        let col_cauchy = Cauchy::<F>::indexed(r, k).expect("r + k within the field order");
        let mut inverse = vec![Elem::<F>::ZERO; r * r];
        let mut fused = vec![Elem::<F>::ZERO; (k - r) * r];
        let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(r)];

        group.bench_with_input(
            BenchmarkId::new(format!("{field}/row_combinations"), format!("{k}+{r}")),
            &(k, r),
            |b, _| {
                b.iter(|| {
                    row_cauchy
                        .submatrix_row_combinations_into_scratch(
                            &mut inverse,
                            &mut fused,
                            &base_rows,
                            &base_cols,
                            &extra,
                            &mut scratch,
                        )
                        .expect("distinct selection");
                    black_box(&inverse);
                    black_box(&fused);
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new(format!("{field}/column_coefficients"), format!("{k}+{r}")),
            &(k, r),
            |b, _| {
                b.iter(|| {
                    col_cauchy
                        .submatrix_column_coefficients_into_scratch(
                            &mut inverse,
                            &mut fused,
                            &base_rows,
                            &base_cols,
                            &extra,
                            &mut scratch,
                        )
                        .expect("distinct selection");
                    black_box(&inverse);
                    black_box(&fused);
                });
            },
        );
        let non_unit_scales = |len: usize, offset: u128| -> Vec<Elem<F>> {
            (0..len as u128)
                .map(|i| {
                    Elem::<F>::from_index((i + offset) % (F::ORDER - 2) + 2)
                        .expect("nonzero non-unit multiplier")
                })
                .collect()
        };
        let scaled_row_cauchy = row_cauchy
            .with_scales(&non_unit_scales(k, 2), &non_unit_scales(r, 90))
            .expect("nonzero multipliers");
        let scaled_col_cauchy = col_cauchy
            .with_scales(&non_unit_scales(r, 2), &non_unit_scales(k, 90))
            .expect("nonzero multipliers");
        group.bench_with_input(
            BenchmarkId::new(
                format!("{field}/row_combinations_scaled"),
                format!("{k}+{r}"),
            ),
            &(k, r),
            |b, _| {
                b.iter(|| {
                    scaled_row_cauchy
                        .submatrix_row_combinations_into_scratch(
                            &mut inverse,
                            &mut fused,
                            &base_rows,
                            &base_cols,
                            &extra,
                            &mut scratch,
                        )
                        .expect("distinct selection");
                    black_box(&inverse);
                    black_box(&fused);
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new(
                format!("{field}/column_coefficients_scaled"),
                format!("{k}+{r}"),
            ),
            &(k, r),
            |b, _| {
                b.iter(|| {
                    scaled_col_cauchy
                        .submatrix_column_coefficients_into_scratch(
                            &mut inverse,
                            &mut fused,
                            &base_rows,
                            &base_cols,
                            &extra,
                            &mut scratch,
                        )
                        .expect("distinct selection");
                    black_box(&inverse);
                    black_box(&fused);
                });
            },
        );
    }
    group.finish();
}

/// Rectangular Cauchy materialization into a slice, a dense `gfm` matrix, a
/// slice followed by `fgf::ops::pack`, and packed rows directly.
fn bench_cauchy_materialize<F: FieldBuffer>(c: &mut Criterion, field: &str) {
    let mut group = c.benchmark_group("cauchy_materialize");
    for (rows, cols) in [(8usize, 32usize), (32, 223), (64, 128)] {
        let cauchy = Cauchy::<F>::indexed(rows, cols).expect("rows + cols within the field order");
        let shape = format!("{rows}x{cols}");
        let row_stride = cols * F::BYTES;
        let mut slice = vec![Elem::<F>::ZERO; rows * cols];
        let mut mat = Matrix::<F>::zeros(rows, cols).unwrap();
        let mut packed = vec![0u8; rows * row_stride];

        group.bench_with_input(
            BenchmarkId::new(format!("{field}/materialize_into"), &shape),
            &(rows, cols),
            |b, _| {
                b.iter(|| {
                    cauchy.materialize_into(&mut slice);
                    black_box(&slice);
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new(format!("{field}/materialize_into_matrix"), &shape),
            &(rows, cols),
            |b, _| {
                b.iter(|| {
                    cauchy.materialize_into_matrix(&mut mat);
                    black_box(&mat);
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new(format!("{field}/materialize_into_plus_pack"), &shape),
            &(rows, cols),
            |b, _| {
                b.iter(|| {
                    cauchy.materialize_into(&mut slice);
                    fgf::ops::pack::<F>(&mut packed, &slice);
                    black_box(&packed);
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new(format!("{field}/materialize_into_packed_rows"), &shape),
            &(rows, cols),
            |b, _| {
                b.iter(|| {
                    cauchy.materialize_into_packed_rows(&mut packed, row_stride);
                    black_box(&packed);
                });
            },
        );
    }
    group.finish();
}

/// Full `n × n` Vandermonde inverse: the Lagrange closed form writing a slice
/// (allocating and caller-scratch) and a dense matrix, against `Ple` writing
/// the same `n × n` matrix.
fn bench_vandermonde_inverse<F: FieldBuffer>(c: &mut Criterion, field: &str) {
    let mut group = c.benchmark_group("vandermonde_inverse");
    for n in [4usize, 8, 16, 32] {
        let points: Vec<Elem<F>> = (0..n as u128)
            .map(|i| Elem::<F>::from_index(i).expect("evaluation point within the field order"))
            .collect();
        let vandermonde = Vandermonde::<F>::from_points(&points).expect("distinct points");
        let mut mat = Matrix::<F>::zeros(n, n).unwrap();
        vandermonde.materialize_into_matrix(&mut mat);
        let mut out = vec![Elem::<F>::ZERO; n * n];
        let mut scratch = vec![Elem::<F>::ZERO; vandermonde_scratch_len(n)];
        let mut mat_out = Matrix::<F>::zeros(n, n).unwrap();
        let mut ple = Ple::decompose(mat.clone());

        group.bench_with_input(
            BenchmarkId::new(format!("{field}/closed_form"), n),
            &n,
            |b, _| {
                b.iter(|| {
                    vandermonde.inverse_into(&mut out);
                    black_box(&out);
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new(format!("{field}/closed_form_scratch"), n),
            &n,
            |b, _| {
                b.iter(|| {
                    vandermonde.inverse_into_scratch(&mut out, &mut scratch);
                    black_box(&out);
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new(format!("{field}/closed_form_matrix"), n),
            &n,
            |b, _| {
                b.iter(|| {
                    vandermonde.inverse_into_matrix(&mut mat_out);
                    black_box(&mat_out);
                });
            },
        );
        group.bench_with_input(BenchmarkId::new(format!("{field}/ple"), n), &n, |b, _| {
            b.iter(|| {
                refill(&mut ple, &mat);
                ple.inverse_into(&mut mat_out).unwrap();
                black_box(&mat_out);
            });
        });
    }
    group.finish();
}

fn cauchy_inverse(c: &mut Criterion) {
    bench_cauchy_inverse::<Gf8B>(c, "gf2_8");
    bench_cauchy_inverse::<Mersenne31>(c, "m31");
    bench_cauchy_inverse::<Goldilocks>(c, "goldilocks");
    bench_fused_erasure::<Gf8B>(c, "gf2_8");
    bench_fused_erasure::<Mersenne31>(c, "m31");
    bench_fused_erasure::<Goldilocks>(c, "goldilocks");
    bench_cauchy_submatrix_fused::<Gf8B>(c, "gf2_8");
    bench_cauchy_submatrix_fused::<Mersenne31>(c, "m31");
    bench_cauchy_submatrix_fused::<Goldilocks>(c, "goldilocks");
    bench_cauchy_materialize::<Gf8B>(c, "gf2_8");
    bench_cauchy_materialize::<Gf16>(c, "gf16");
    bench_cauchy_materialize::<Mersenne31>(c, "m31");
    bench_cauchy_materialize::<Goldilocks>(c, "goldilocks");
    bench_vandermonde_inverse::<Gf8B>(c, "gf2_8");
    bench_vandermonde_inverse::<Mersenne31>(c, "m31");
    bench_vandermonde_inverse::<Goldilocks>(c, "goldilocks");
}

criterion_group!(benches, cauchy_inverse);
criterion_main!(benches);
