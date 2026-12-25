//! Structured matrices against their acceptance: Cauchy round-trips and the
//! closed forms against `Ple::inverse` under both index-set policies, the
//! fused extra-column and extra-row orientations, condition-specific errors,
//! and the Vandermonde singular-submatrix trap.

#![allow(clippy::needless_range_loop)]

use crate::common;

use common::noise;

use fgf::binary::{
    AES, FanPaar8 as FanPaar8Spec, FanPaar16 as FanPaar16Spec, FanPaar32 as FanPaar32Spec,
    FanPaar64 as FanPaar64Spec, Polynomial, Rijndael16, Rijndael32, Rijndael64,
};
use fgf::extension::Extension;
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, Field, FieldBuffer, FieldElem, FiniteField};
use gfm::dense::{Matrix, Ple};
use structmat::{
    CapacityError, Cauchy, CollisionAxis, CollisionError, ScaleAxis, Vandermonde, ZeroScaleError,
    cauchy_inverse_coefficients_into_scratch, cauchy_row_combinations_into_scratch,
    cauchy_scratch_len, vandermonde_scratch_len,
};

/// GF(2^8) under the AES polynomial `0x11B`.
type Gf8B = FiniteField<2, 8, Polynomial<AES>>;
/// GF(2^16) as a degree-two tower over `Gf8B`.
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
/// GF(2^32) as a degree-two tower over `Gf16`.
type Gf32 = FiniteField<2, 32, Extension<Rijndael32, 2>>;
/// GF(2^64) as a degree-two tower over `Gf32`.
type Gf64 = FiniteField<2, 64, Extension<Rijndael64, 2>>;
/// GF(2^8) as the first Fan-Paar tower step.
type FanPaar8 = FiniteField<2, 8, Extension<FanPaar8Spec, 2>>;
/// GF(2^16) as the second Fan-Paar tower step.
type FanPaar16 = FiniteField<2, 16, Extension<FanPaar16Spec, 2>>;
/// GF(2^32) as the third Fan-Paar tower step.
type FanPaar32 = FiniteField<2, 32, Extension<FanPaar32Spec, 2>>;
/// GF(2^64) as the fourth Fan-Paar tower step.
type FanPaar64 = FiniteField<2, 64, Extension<FanPaar64Spec, 2>>;

/// The field element whose little-endian encoding is `i`.
fn elem<F: FieldBuffer>(i: u64) -> Elem<F> {
    let bytes = i.to_le_bytes();
    F::decode(&bytes[..F::BYTES])
}

/// Naive matrix product over `F`, returned as rows of elements.
fn naive_mul<F: FieldBuffer>(a: &Matrix<F>, b: &Matrix<F>) -> Vec<Vec<Elem<F>>> {
    (0..a.rows())
        .map(|i| {
            (0..b.cols())
                .map(|j| {
                    let mut acc = Elem::<F>::ZERO;
                    for t in 0..a.cols() {
                        acc = acc.add(a.get(i, t).mul(b.get(t, j)));
                    }
                    acc
                })
                .collect()
        })
        .collect()
}

/// Asserts `m` is the `n × n` identity.
fn assert_identity<F: FieldBuffer>(m: &[Vec<Elem<F>>], n: usize) {
    for i in 0..n {
        for j in 0..n {
            assert_eq!(m[i][j], spike::<F>(i, j), "identity mismatch at ({i},{j})");
        }
    }
}

/// A fresh scratch buffer holding exactly `cauchy_scratch_len(k)` elements,
/// the bound of every inverse form.
fn cauchy_scratch<F: FieldBuffer>(k: usize) -> Vec<Elem<F>> {
    vec![Elem::<F>::ZERO; cauchy_scratch_len(k)]
}

/// The elements whose little-endian encodings are `values`.
fn elems<F: FieldBuffer>(values: &[u64]) -> Vec<Elem<F>> {
    values.iter().map(|&i| elem::<F>(i)).collect()
}

/// One at `at`, zero elsewhere.
fn spike<F: Field>(at: usize, i: usize) -> Elem<F> {
    if i == at {
        Elem::<F>::ONE
    } else {
        Elem::<F>::ZERO
    }
}

/// A `CollisionError` literal: `collision!(Row 1, Col 0)`.
macro_rules! collision {
    ($first:ident $first_index:literal, $second:ident $second_index:literal) => {
        CollisionError {
            first_axis: CollisionAxis::$first,
            first_index: $first_index,
            second_axis: CollisionAxis::$second,
            second_index: $second_index,
        }
    };
}

/// Materializes a square Cauchy, checks `C·C⁻¹ == I` by independent multiply,
/// and checks the closed form agrees entry-for-entry with `Ple::inverse`.
fn check_cauchy_square<F: FieldBuffer>(cauchy: &Cauchy<F>) {
    let k = cauchy.rows();
    assert_eq!(cauchy.cols(), k);
    let mut c = Matrix::<F>::zeros(k, k).unwrap();
    cauchy.materialize_into_matrix(&mut c);
    let mut cinv = Matrix::<F>::zeros(k, k).unwrap();
    cauchy
        .inverse_into_matrix_scratch(&mut cinv, &mut cauchy_scratch::<F>(k))
        .expect("valid cauchy inverts");
    assert_identity::<F>(&naive_mul(&c, &cinv), k);
    assert_identity::<F>(&naive_mul(&cinv, &c), k);

    // Closed form vs the general elimination inverse, entry for entry.
    let ple = Ple::decompose(c.clone());
    let mut ple_inv = Matrix::<F>::zeros(k, k).unwrap();
    ple.inverse_into(&mut ple_inv)
        .expect("cauchy is nonsingular");
    for i in 0..k {
        for j in 0..k {
            assert_eq!(
                cinv.get(i, j),
                ple_inv.get(i, j),
                "closed form vs Ple::inverse at ({i},{j}), k={k}"
            );
        }
    }
}

/// Pins the coefficient formula `r_i · s_j / (x_i − y_j)` entry for entry
/// against the point and multiplier sets `scaled` was built from.
fn assert_scaled_coefficients<F: FieldBuffer>(
    scaled: &Cauchy<F>,
    row: &[Elem<F>],
    col: &[Elem<F>],
    row_scales: &[Elem<F>],
    col_scales: &[Elem<F>],
) {
    for i in 0..scaled.rows() {
        for j in 0..scaled.cols() {
            let want = row_scales[i]
                .mul(col_scales[j])
                .mul(row[i].sub(col[j]).inv());
            assert_eq!(
                scaled.coefficient(i, j),
                want,
                "scaled coefficient ({i},{j}) must be r_i · s_j / (x_i − y_j)"
            );
        }
    }
}

/// Asserts `inverse · [entry(j, b)]` is the `k × k` identity, every entry
/// taken from `entry`.
fn assert_inverse_identity<F: FieldBuffer>(
    inverse: &[Elem<F>],
    k: usize,
    label: &str,
    entry: impl Fn(usize, usize) -> Elem<F>,
) {
    for a in 0..k {
        for b in 0..k {
            let product = (0..k).fold(Elem::<F>::ZERO, |acc, j| {
                acc.add(inverse[a * k + j].mul(entry(j, b)))
            });
            assert_eq!(product, spike::<F>(a, b), "{label} at ({a},{b})");
        }
    }
}

/// The fused extra-column output: every row equals `A⁻¹ · c(z)` with
/// `c(z)[i] = 1/(x_i − z)`, and `A · w = c(z)` holds against the raw
/// entries `1/(x_r − y_i)`. When `addition_form_differs`, the
/// characteristic-two form `A⁻¹ · c⁺(z)` with `c⁺(z)[i] = 1/(x_i + z)`
/// must disagree — true only where subtraction is not addition.
fn assert_fused_columns<F: FieldBuffer>(
    inverse: &[Elem<F>],
    fused: &[Elem<F>],
    row: &[Elem<F>],
    col: &[Elem<F>],
    extra: &[Elem<F>],
    addition_form_differs: bool,
) {
    let k = row.len();
    for (z_pos, &z) in extra.iter().enumerate() {
        for inverse_row in 0..k {
            let expected = (0..k).fold(Elem::<F>::ZERO, |acc, i| {
                acc.add(inverse[inverse_row * k + i].mul(row[i].sub(z).inv()))
            });
            assert_eq!(fused[z_pos * k + inverse_row], expected);
            if addition_form_differs {
                let addition_form = (0..k).fold(Elem::<F>::ZERO, |acc, i| {
                    acc.add(inverse[inverse_row * k + i].mul(row[i].add(z).inv()))
                });
                assert_ne!(
                    fused[z_pos * k + inverse_row],
                    addition_form,
                    "subtraction form must differ from the characteristic-two form"
                );
            }
        }
        // The defining property against raw entries alone: `A · w = c(z)`.
        for r in 0..k {
            let solved = (0..k).fold(Elem::<F>::ZERO, |acc, i| {
                acc.add(row[r].sub(col[i]).inv().mul(fused[z_pos * k + i]))
            });
            assert_eq!(solved, row[r].sub(z).inv(), "A · w = c(z)");
        }
    }
}

/// The fused row-combination output: for every extra row `z`, its
/// coefficients reconstruct `C[z, J] = Σ_i w_i · C[I, J][i, j]` from the
/// raw entries `1/(x_i − y_j)`.
fn assert_row_combinations<F: FieldBuffer>(
    combinations: &[Elem<F>],
    row: &[Elem<F>],
    col: &[Elem<F>],
    extra_rows: &[Elem<F>],
) {
    let k = row.len();
    for (p, &z) in extra_rows.iter().enumerate() {
        for j in 0..k {
            let reconstructed = (0..k).fold(Elem::<F>::ZERO, |acc, i| {
                acc.add(combinations[p * k + i].mul(row[i].sub(col[j]).inv()))
            });
            assert_eq!(
                reconstructed,
                z.sub(col[j]).inv(),
                "row combination {p} must reconstruct C[z, {j}]"
            );
        }
    }
}

#[test]
fn cauchy_inverse_indexed_policy() {
    for k in 1..=64usize {
        let cauchy = Cauchy::<Gf8B>::indexed(k, k).expect("k+k <= 256");
        check_cauchy_square(&cauchy);
    }
}

#[test]
fn cauchy_inverse_geometric_policy() {
    let g = Elem::<Gf8B>::GENERATOR;
    for k in 1..=64usize {
        let cauchy = Cauchy::<Gf8B>::geometric(k, k, g).expect("generator has full order");
        check_cauchy_square(&cauchy);
    }
}

#[test]
fn cauchy_inverse_wider_fields() {
    for k in [1usize, 2, 8, 32, 64] {
        check_cauchy_square(&Cauchy::<Gf16>::indexed(k, k).unwrap());
        check_cauchy_square(&Cauchy::<Gf32>::indexed(k, k).unwrap());
    }
    for k in [1usize, 2, 8, 32] {
        check_cauchy_square(&Cauchy::<Gf64>::indexed(k, k).unwrap());
        check_cauchy_square(&Cauchy::<FanPaar8>::indexed(k, k).unwrap());
        check_cauchy_square(&Cauchy::<FanPaar16>::indexed(k, k).unwrap());
        check_cauchy_square(&Cauchy::<FanPaar32>::indexed(k, k).unwrap());
        check_cauchy_square(&Cauchy::<FanPaar64>::indexed(k, k).unwrap());
    }
}

/// Scaled Cauchy with deterministic-noise multipliers over a degree-two
/// tower field: the multipliers come from the fixed-seed LCG, forced nonzero
/// with `| 1`, so the round-trip covers multiplier values beyond the small
/// fixed examples.
#[test]
fn cauchy_scaled_noise_scales_round_trip() {
    let k = 8usize;
    let row: Vec<_> = (0..k as u64).map(elem::<Gf16>).collect();
    let col: Vec<_> = (k as u64..2 * k as u64).map(elem::<Gf16>).collect();
    let row_scales: Vec<_> = noise(k, 0x21)
        .iter()
        .map(|&b| elem::<Gf16>(u64::from(b) | 1))
        .collect();
    let col_scales: Vec<_> = noise(k, 0x22)
        .iter()
        .map(|&b| elem::<Gf16>(u64::from(b) | 1))
        .collect();
    let scaled = Cauchy::<Gf16>::from_points(&row, &col)
        .unwrap()
        .with_scales(&row_scales, &col_scales)
        .unwrap();
    check_cauchy_square(&scaled);
    assert_scaled_coefficients(&scaled, &row, &col, &row_scales, &col_scales);
}

#[test]
fn cauchy_from_points_arbitrary() {
    // The pool policy: arbitrary disjoint sets. Use a scattered selection.
    let row = elems::<Gf8B>(&[1, 7, 42, 200]);
    let col = elems::<Gf8B>(&[3, 9, 100, 255]);
    let cauchy = Cauchy::<Gf8B>::from_points(&row, &col).unwrap();
    check_cauchy_square(&cauchy);
}

/// The empty construction is trivially invertible: every slice-level core
/// accepts `k == 0` and writes nothing.
#[test]
fn cauchy_empty_is_trivially_invertible() {
    let cauchy = Cauchy::<Gf8B>::from_points(&[], &[]).unwrap();
    assert_eq!((cauchy.rows(), cauchy.cols()), (0, 0));
    let mut inverse: [Elem<Gf8B>; 0] = [];
    let mut scratch = vec![Elem::<Gf8B>::ZERO; cauchy_scratch_len(0)];
    cauchy
        .inverse_into_scratch(&mut inverse, &mut scratch)
        .expect("empty construction is valid");
    cauchy
        .inverse_into_matrix_scratch(&mut Matrix::<Gf8B>::zeros(0, 0).unwrap(), &mut scratch)
        .expect("empty construction is valid");
    let mut inverse: [Elem<Gf8B>; 0] = [];
    let mut fused: [Elem<Gf8B>; 0] = [];
    cauchy_inverse_coefficients_into_scratch::<Gf8B>(
        &mut inverse,
        &mut fused,
        &[],
        &[],
        &[],
        &mut scratch,
    )
    .expect("empty construction is valid");
    let mut combinations: [Elem<Gf8B>; 0] = [];
    cauchy_row_combinations_into_scratch::<Gf8B>(
        &mut inverse,
        &mut combinations,
        &[],
        &[],
        &[],
        &mut scratch,
    )
    .expect("empty construction is valid");
}

/// The wire convention for binary fields: a coefficient is exactly
/// `(x_i + y_j)⁻¹`, because subtraction is addition there. Char-2 consumers
/// read these bytes; a refactor that changed the output would be a format
/// break, so the exact value is pinned.
#[test]
fn cauchy_binary_coefficients_pin_char2_convention() {
    let row = elems::<Gf8B>(&[1, 7, 42]);
    let col = elems::<Gf8B>(&[3, 9, 100]);
    let cauchy = Cauchy::<Gf8B>::from_points(&row, &col).unwrap();
    for i in 0..cauchy.rows() {
        for j in 0..cauchy.cols() {
            assert_eq!(
                cauchy.coefficient(i, j),
                row[i].add(col[j]).inv(),
                "coefficient ({i},{j}) must be (x_i + y_j)⁻¹ over GF(2^8)"
            );
        }
    }
}

/// Closed forms over prime fields: the formulas are stated in terms of
/// subtraction, so `Mersenne31` and `Goldilocks` get the same checks as the
/// binary fields — the naive-multiply identity in both directions and the
/// closed form against `Ple::inverse`.
#[test]
fn cauchy_prime_fields_round_trip() {
    for k in [1usize, 2, 8, 17] {
        check_cauchy_square(&Cauchy::<Mersenne31>::indexed(k, k).unwrap());
        check_cauchy_square(&Cauchy::<Goldilocks>::indexed(k, k).unwrap());
    }
    // Arbitrary point sets, negative representatives included.
    let row: Vec<_> = [5u64, 2_147_483_646, 123_456]
        .iter()
        .map(|&i| elem::<Mersenne31>(i))
        .collect();
    let col: Vec<_> = [7u64, 987_654, 2_147_483_645]
        .iter()
        .map(|&i| elem::<Mersenne31>(i))
        .collect();
    check_cauchy_square(&Cauchy::<Mersenne31>::from_points(&row, &col).unwrap());
}

/// The fused extra-column coefficients over a prime field, where `+` and
/// `−` differ: the fused row must equal `A⁻¹ · c(z)` with
/// `c(z)[i] = 1 / (x_i − z)`, and disagree with the addition form.
#[test]
fn cauchy_fused_extra_coefficients_prime_fields() {
    let row = elems::<Mersenne31>(&[5, 70_000, 123]);
    let col = elems::<Mersenne31>(&[9, 654_321, 7]);
    let extra = elems::<Mersenne31>(&[17, 2_147_483_646]);
    let k = row.len();
    let mut inverse = vec![Elem::<Mersenne31>::ZERO; k * k];
    let mut fused = vec![Elem::<Mersenne31>::ZERO; extra.len() * k];
    let mut scratch = vec![Elem::<Mersenne31>::ZERO; cauchy_scratch_len(k)];
    cauchy_inverse_coefficients_into_scratch::<Mersenne31>(
        &mut inverse,
        &mut fused,
        &row,
        &col,
        &extra,
        &mut scratch,
    )
    .expect("valid point sets");
    assert_fused_columns(&inverse, &fused, &row, &col, &extra, true);
}

#[test]
fn cauchy_fused_extra_coefficients_match_multiply() {
    let row = elems::<Gf8B>(&[1, 7, 42]);
    let col = elems::<Gf8B>(&[3, 9, 100]);
    let extra = elems::<Gf8B>(&[17, 33]);
    let k = row.len();
    let mut inverse = vec![Elem::<Gf8B>::ZERO; k * k];
    let mut fused = vec![Elem::<Gf8B>::ZERO; extra.len() * k];
    let mut scratch = vec![Elem::<Gf8B>::ZERO; cauchy_scratch_len(k)];
    cauchy_inverse_coefficients_into_scratch::<Gf8B>(
        &mut inverse,
        &mut fused,
        &row,
        &col,
        &extra,
        &mut scratch,
    )
    .expect("valid point sets");
    assert_fused_columns(&inverse, &fused, &row, &col, &extra, false);
}

/// The row-combination orientation: each extra row point's coefficients
/// `w = C[z, J] · A⁻¹` must reconstruct the extended row
/// `C[z, J] = Σ_i w_i · C[I, J]'s row i`, over a binary and a prime field
/// alike. A point of the row set itself yields its unit vector.
#[test]
fn cauchy_row_combinations_match_multiply() {
    fn check<F: FieldBuffer>(row: &[Elem<F>], col: &[Elem<F>], extra_rows: &[Elem<F>]) {
        let k = row.len();
        let mut inverse = vec![Elem::<F>::ZERO; k * k];
        let mut combinations = vec![Elem::<F>::ZERO; extra_rows.len() * k];
        let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(k)];
        cauchy_row_combinations_into_scratch::<F>(
            &mut inverse,
            &mut combinations,
            row,
            col,
            extra_rows,
            &mut scratch,
        )
        .expect("valid point sets");
        assert_row_combinations(&combinations, row, col, extra_rows);
    }

    check::<Gf8B>(&elems(&[1, 7, 42]), &elems(&[3, 9, 100]), &elems(&[17, 33]));
    // A point of the row set: the combination must be its unit vector.
    check::<Gf8B>(&elems(&[1, 7, 42]), &elems(&[3, 9, 100]), &elems(&[1]));
    // Over a prime field, where `+` and `−` differ.
    check::<Mersenne31>(
        &elems(&[5, 70_000, 123]),
        &elems(&[9, 654_321, 7]),
        &elems(&[17, 2_147_483_646, 70_000]),
    );
}

/// The row-combination unit-vector case, pinned exactly: `z = row[0]` yields
/// one in the base-row-0 slot and zero elsewhere.
#[test]
fn cauchy_row_combinations_of_a_row_point_is_its_unit_vector() {
    let row = elems::<Gf8B>(&[1, 7, 42]);
    let col = elems::<Gf8B>(&[3, 9, 100]);
    let k = row.len();
    let mut inverse = vec![Elem::<Gf8B>::ZERO; k * k];
    let mut combinations = vec![Elem::<Gf8B>::ZERO; k];
    let mut scratch = vec![Elem::<Gf8B>::ZERO; cauchy_scratch_len(k)];
    cauchy_row_combinations_into_scratch::<Gf8B>(
        &mut inverse,
        &mut combinations,
        &row,
        &col,
        &[row[0]],
        &mut scratch,
    )
    .expect("a row point is disjoint from the column set");
    assert_eq!(combinations[0], Elem::<Gf8B>::ONE);
    assert!(combinations[1..].iter().all(|v| v.is_zero()));
}

/// The slice-level cores validate the square core through the already-
/// computed Lagrange denominators: every colliding kind — row against
/// column, repeat within a set — is reported positionally, and nothing is
/// written. The cases run on a field at or below 256 elements and on one
/// above it, so both inversion strategies report the same pairs.
#[test]
fn slice_cores_reject_colliding_core_points() {
    fn check<F: FieldBuffer>() {
        let sentinel = elem::<F>(0x5A);
        let cases: &[(&[u64], &[u64], CollisionError)] = &[
            (&[1, 2], &[2, 3], collision!(Row 1, Col 0)),
            (&[5, 5], &[1, 2], collision!(Row 0, Row 1)),
            (&[1, 7], &[2, 1], collision!(Row 0, Col 1)),
            (&[1, 7], &[3, 3], collision!(Col 0, Col 1)),
        ];
        for &(points, columns, want) in cases {
            let row = elems::<F>(points);
            let col = elems::<F>(columns);
            let k = row.len();
            let mut inverse = vec![sentinel; k * k];
            let mut scratch = cauchy_scratch::<F>(k);
            assert_eq!(
                structmat::cauchy_inverse_into_scratch(&mut inverse, &row, &col, &mut scratch)
                    .unwrap_err(),
                want,
                "row {points:?}, col {columns:?}"
            );
            assert!(
                inverse.iter().all(|&v| v == sentinel),
                "nothing may be written"
            );
        }
    }
    check::<Gf8B>();
    check::<Mersenne31>();
}

/// An extra row point landing in the column set is a collision; the error
/// names the column and the extra point, and no output is written.
#[test]
fn cauchy_row_combinations_reject_column_point_without_writing() {
    let row = elems::<Gf8B>(&[1, 7, 42]);
    let col = elems::<Gf8B>(&[3, 9, 100]);
    let k = row.len();
    let sentinel = elem::<Gf8B>(0x5A);
    let mut inverse = vec![sentinel; k * k];
    let mut combinations = vec![sentinel; k];
    let mut scratch = cauchy_scratch::<Gf8B>(k);
    assert_eq!(
        cauchy_row_combinations_into_scratch(
            &mut inverse,
            &mut combinations,
            &row,
            &col,
            &[elem::<Gf8B>(9)],
            &mut scratch
        )
        .unwrap_err(),
        collision!(Col 1, Point 0)
    );
    assert!(inverse.iter().all(|&v| v == sentinel));
    assert!(combinations.iter().all(|&v| v == sentinel));
}

/// An extra column point landing in the row set is a collision; the error
/// names the row and the extra point, and no output is written.
#[test]
fn cauchy_coefficients_reject_row_point_without_writing() {
    let row = elems::<Gf8B>(&[1, 7, 42]);
    let col = elems::<Gf8B>(&[3, 9, 100]);
    let k = row.len();
    let sentinel = elem::<Gf8B>(0x5A);
    let mut inverse = vec![sentinel; k * k];
    let mut fused = vec![sentinel; 2 * k];
    let mut scratch = cauchy_scratch::<Gf8B>(k);
    assert_eq!(
        cauchy_inverse_coefficients_into_scratch(
            &mut inverse,
            &mut fused,
            &row,
            &col,
            &[elem::<Gf8B>(33), elem::<Gf8B>(7)],
            &mut scratch
        )
        .unwrap_err(),
        collision!(Row 1, Point 1)
    );
    assert!(inverse.iter().all(|&v| v == sentinel));
    assert!(fused.iter().all(|&v| v == sentinel));
}

/// Whether every square minor of `cauchy` is nonsingular: the MDS property,
/// checked by exhaustive minor enumeration through `Ple` at small sizes.
fn is_mds<F: FieldBuffer>(cauchy: &Cauchy<F>) -> bool {
    let (k, m) = (cauchy.rows(), cauchy.cols());
    for r in 1..=k.min(m) {
        for row_sel in combinations(k, r) {
            for col_sel in combinations(m, r) {
                let mut minor = Matrix::<F>::zeros(r, r).unwrap();
                for (a, &ri) in row_sel.iter().enumerate() {
                    for (b, &cj) in col_sel.iter().enumerate() {
                        minor.set(a, b, cauchy.coefficient(ri, cj));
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

#[test]
fn cauchy_mds_matches_reference() {
    // Every valid Cauchy is MDS; the exhaustive check agrees across sizes.
    for k in 1..=5usize {
        for m in 1..=5usize {
            assert!(
                is_mds(&Cauchy::<Gf8B>::indexed(k, m).unwrap()),
                "indexed Cauchy {k}x{m} should be MDS"
            );
        }
    }
    // The geometric policy is MDS too.
    let g = Elem::<Gf8B>::GENERATOR;
    assert!(is_mds(&Cauchy::<Gf8B>::geometric(4, 4, g).unwrap()));
    // Prime fields and nonzero multipliers change no minor's rank.
    for k in 1..=4usize {
        for m in 1..=4usize {
            assert!(
                is_mds(&Cauchy::<Mersenne31>::indexed(k, m).unwrap()),
                "indexed Cauchy {k}x{m} over Mersenne31 should be MDS"
            );
        }
    }
    let row = elems::<Mersenne31>(&[5, 70_000, 123]);
    let col = elems::<Mersenne31>(&[9, 654_321, 7]);
    let row_scales = elems::<Mersenne31>(&[2, 3, 5]);
    let col_scales = elems::<Mersenne31>(&[11, 13, 17]);
    let scaled = Cauchy::<Mersenne31>::from_points(&row, &col)
        .unwrap()
        .with_scales(&row_scales, &col_scales)
        .unwrap();
    assert!(is_mds(&scaled), "scaled Cauchy should be MDS");
}

/// Builds a scaled Cauchy from raw integer encodings, runs the square checks
/// of [`check_cauchy_square`] (independent-multiply identity and the
/// `Ple::inverse` differential), and pins the coefficient formula
/// `r_i · s_j / (x_i − y_j)` entry for entry.
fn check_scaled_cauchy<F: FieldBuffer>(row: &[u64], col: &[u64], rs: &[u64], cs: &[u64]) {
    let row = elems::<F>(row);
    let col = elems::<F>(col);
    let row_scales = elems::<F>(rs);
    let col_scales = elems::<F>(cs);
    let scaled = Cauchy::<F>::from_points(&row, &col)
        .expect("valid sets")
        .with_scales(&row_scales, &col_scales)
        .expect("nonzero scales");
    check_cauchy_square(&scaled);
    assert_scaled_coefficients(&scaled, &row, &col, &row_scales, &col_scales);
}

/// Scaled Cauchy: multipliers are diagonal factors, so the scaled matrix
/// round-trips over a binary and two prime fields, each checked against
/// `Ple::inverse` through [`check_cauchy_square`].
#[test]
fn cauchy_scaled_round_trips() {
    let row = elems::<Gf8B>(&[1, 7, 42]);
    let col = elems::<Gf8B>(&[3, 9, 100]);
    let row_scales = elems::<Gf8B>(&[2, 3, 5]);
    let col_scales = elems::<Gf8B>(&[11, 13, 17]);
    let scaled = Cauchy::<Gf8B>::from_points(&row, &col)
        .unwrap()
        .with_scales(&row_scales, &col_scales)
        .unwrap();
    check_cauchy_square(&scaled);
    assert_scaled_coefficients(&scaled, &row, &col, &row_scales, &col_scales);

    check_scaled_cauchy::<Mersenne31>(
        &[5, 70_000, 123],
        &[9, 654_321, 7],
        &[2, 3, 5],
        &[11, 13, 17],
    );
    check_scaled_cauchy::<Goldilocks>(
        &[12, 34, 56],
        &[78, 90, 1_000_003],
        &[7, 11, 13],
        &[17, 19, 23],
    );
}

/// Scale attachment rejects multiplier slices that do not match their point
/// sets (a shape precondition, so a panic), and zero multipliers (a
/// condition-specific error).
#[test]
fn cauchy_with_scales_rejects_bad_scales() {
    let row = elems::<Gf8B>(&[1, 2, 3]);
    let col = elems::<Gf8B>(&[4, 5]);
    let unscaled = Cauchy::<Gf8B>::from_points(&row, &col).unwrap();
    let two = elems::<Gf8B>(&[2, 2, 2]);
    let col_two = elems::<Gf8B>(&[2, 2]);

    // Zero row multiplier at index 1.
    let bad_row = vec![two[0], Elem::<Gf8B>::ZERO, two[2]];
    assert_eq!(
        unscaled
            .clone()
            .with_scales(&bad_row, &col_two)
            .unwrap_err(),
        ZeroScaleError {
            axis: ScaleAxis::Row,
            index: 1
        }
    );
    // Zero column multiplier at index 0.
    let bad_col = vec![Elem::<Gf8B>::ZERO, two[0]];
    assert_eq!(
        unscaled.clone().with_scales(&two, &bad_col).unwrap_err(),
        ZeroScaleError {
            axis: ScaleAxis::Col,
            index: 0
        }
    );
}

#[test]
#[should_panic(expected = "cauchy with_scales: row_scales")]
fn cauchy_with_scales_rejects_short_row_scales() {
    let unscaled = Cauchy::<Gf8B>::from_points(&elems::<Gf8B>(&[1, 2, 3]), &elems(&[4, 5]))
        .expect("valid sets");
    let _ = unscaled.with_scales(&elems(&[2, 2]), &elems(&[2, 2]));
}

#[test]
#[should_panic(expected = "cauchy with_scales: col_scales")]
fn cauchy_with_scales_rejects_long_col_scales() {
    let unscaled = Cauchy::<Gf8B>::from_points(&elems::<Gf8B>(&[1, 2, 3]), &elems(&[4, 5]))
        .expect("valid sets");
    let _ = unscaled.with_scales(&elems(&[2, 2, 2]), &elems(&[2, 2, 2]));
}

#[test]
fn cauchy_rejects_bad_construction() {
    // Capacity: too many points for the field.
    assert_eq!(
        Cauchy::<Gf8B>::indexed(200, 200).unwrap_err(),
        CapacityError {
            requested: 400,
            order: 256
        }
    );
    // An overflowed k + m is reported as usize::MAX, beyond every order.
    assert_eq!(
        Cauchy::<Gf8B>::indexed(usize::MAX, usize::MAX).unwrap_err(),
        CapacityError {
            requested: usize::MAX,
            order: 256
        }
    );
    // A sum beyond usize but within u128 is the same capacity error.
    assert_eq!(
        Cauchy::<Gf8B>::indexed(usize::MAX, 1).unwrap_err(),
        CapacityError {
            requested: usize::MAX,
            order: 256
        }
    );
    // On a 64-bit target the sum still exceeds the Goldilocks order,
    // without overflow; on a narrower target `usize::MAX` is below the
    // order, so the capacity error would not fire.
    #[cfg(target_pointer_width = "64")]
    assert_eq!(
        Cauchy::<Goldilocks>::indexed(usize::MAX, 0).unwrap_err(),
        CapacityError {
            requested: usize::MAX,
            order: Goldilocks::ORDER
        }
    );
}

/// Both descriptor inverse forms honor the row and column multipliers: the
/// slice and matrix outputs agree entry for entry with `Ple::inverse` of the
/// materialized scaled matrix, from scratch of exactly `cauchy_scratch_len(k)`.
fn check_scaled_slice_inverse<F: FieldBuffer>(row: &[u64], col: &[u64], rs: &[u64], cs: &[u64]) {
    let k = row.len();
    let row = elems::<F>(row);
    let col = elems::<F>(col);
    let scales = elems::<F>(rs);
    let col_scales = elems::<F>(cs);
    let cauchy = Cauchy::<F>::from_points(&row, &col)
        .unwrap()
        .with_scales(&scales, &col_scales)
        .unwrap();
    let mut c = Matrix::<F>::zeros(k, k).unwrap();
    cauchy.materialize_into_matrix(&mut c);
    let mut expected = Matrix::<F>::zeros(k, k).unwrap();
    Ple::decompose(c.clone())
        .inverse_into(&mut expected)
        .expect("scaled cauchy is nonsingular");

    let mut out = vec![Elem::<F>::ZERO; k * k];
    cauchy
        .inverse_into_scratch(&mut out, &mut cauchy_scratch::<F>(k))
        .expect("valid cauchy inverts");
    let mut got = Matrix::<F>::zeros(k, k).unwrap();
    cauchy
        .inverse_into_matrix_scratch(&mut got, &mut cauchy_scratch::<F>(k))
        .expect("valid cauchy inverts");

    for j in 0..k {
        for i in 0..k {
            assert_eq!(
                out[j * k + i],
                expected.get(j, i),
                "slice inverse vs Ple::inverse at (row {j}, column {i})"
            );
            assert_eq!(
                got.get(j, i),
                expected.get(j, i),
                "matrix inverse vs Ple::inverse at ({j},{i})"
            );
        }
    }
    assert_identity::<F>(&naive_mul(&c, &got), k);
}

/// Scaled Cauchy slice inverse against `Ple`, over two prime fields.
#[test]
fn cauchy_scaled_slice_inverse_matches_ple() {
    check_scaled_slice_inverse::<Mersenne31>(
        &[5, 70_000, 123, 1_000],
        &[9, 654_321, 7, 42],
        &[2, 3, 5, 7],
        &[11, 13, 17, 19],
    );
    check_scaled_slice_inverse::<Goldilocks>(
        &[12, 34, 56, 78],
        &[90, 1_000_003, 2_000_003, 3_000_003],
        &[7, 11, 13, 17],
        &[17, 19, 23, 29],
    );
}

/// The slice-level core writes the same unscaled inverse as the descriptor's
/// slice form, including the empty matrix.
#[test]
fn slice_core_matches_descriptor_inverse() {
    for k in [0usize, 1, 6] {
        let cauchy = Cauchy::<Gf8B>::indexed(k, k).unwrap();
        let mut core = vec![Elem::<Gf8B>::ZERO; k * k];
        let mut descriptor = vec![Elem::<Gf8B>::ZERO; k * k];
        let mut scratch = cauchy_scratch::<Gf8B>(k);
        structmat::cauchy_inverse_into_scratch::<Gf8B>(
            &mut core,
            cauchy.row_points(),
            cauchy.col_points(),
            &mut scratch,
        )
        .unwrap();
        cauchy
            .inverse_into_scratch(&mut descriptor, &mut scratch)
            .unwrap();
        assert_eq!(core, descriptor, "k = {k}");
    }
}

/// A cloned Vandermonde evaluates to the same matrix as its original.
#[test]
fn vandermonde_clone_is_an_equal_matrix() {
    let points = elems::<Gf8B>(&[1, 2, 3]);
    let vandermonde = Vandermonde::<Gf8B>::from_points(&points).unwrap();
    let clone = vandermonde.clone();
    let mut original = vec![Elem::<Gf8B>::ZERO; 9];
    let mut copied = vec![Elem::<Gf8B>::ZERO; 9];
    vandermonde.materialize_into(&mut original);
    clone.materialize_into(&mut copied);
    assert_eq!(original, copied);
}

#[test]
#[should_panic(expected = "cauchy inverse_into_scratch: scratch")]
fn cauchy_inverse_rejects_short_scratch() {
    let cauchy = Cauchy::<Gf8B>::indexed(1, 1).unwrap();
    let mut out = vec![Elem::<Gf8B>::ZERO; 1];
    let mut scratch = vec![Elem::<Gf8B>::ZERO; 5];
    let _ = cauchy.inverse_into_scratch(&mut out, &mut scratch);
}

#[test]
#[should_panic(expected = "cauchy inverse_into_matrix_scratch: scratch")]
fn cauchy_inverse_matrix_rejects_short_scratch() {
    let cauchy = Cauchy::<Gf8B>::indexed(1, 1).unwrap();
    let mut out = Matrix::<Gf8B>::zeros(1, 1).unwrap();
    let mut scratch = vec![Elem::<Gf8B>::ZERO; 5];
    let _ = cauchy.inverse_into_matrix_scratch(&mut out, &mut scratch);
}

#[test]
#[should_panic(expected = "cauchy inverse_into_matrix_scratch: requires a square matrix")]
fn cauchy_inverse_matrix_requires_square() {
    let cauchy = Cauchy::<Gf8B>::indexed(1, 2).expect("within the field order");
    let mut scratch = cauchy_scratch::<Gf8B>(1);
    let _ =
        cauchy.inverse_into_matrix_scratch(&mut Matrix::<Gf8B>::zeros(1, 1).unwrap(), &mut scratch);
}

/// Collision errors carry positions, not encoded bytes: within a set the
/// earlier occurrence is first; across sets the row scan order wins.
#[test]
fn cauchy_collision_errors_are_positional() {
    // Repeated row point: indices 1 and 2.
    let row = elems::<Gf8B>(&[1, 2, 2]);
    let col = elems::<Gf8B>(&[3, 4]);
    assert_eq!(
        Cauchy::<Gf8B>::from_points(&row, &col).unwrap_err(),
        collision!(Row 1, Row 2)
    );
    // Row point equal to a column point.
    let row = elems::<Gf8B>(&[1, 2]);
    let col = elems::<Gf8B>(&[2, 3]);
    assert_eq!(
        Cauchy::<Gf8B>::from_points(&row, &col).unwrap_err(),
        collision!(Row 1, Col 0)
    );
}

/// The geometric policy detects a request beyond the generator's
/// multiplicative order as a collision between exponent 0 and the first
/// repeat, walking the powers before any allocation. A zero generator has
/// no multiplicative order and is a precondition, not a collision.
#[test]
fn cauchy_geometric_rejects_degenerate_generator() {
    // g = 1: every power is one, so the two sets collide at once.
    let one = Elem::<Gf8B>::ONE;
    assert_eq!(
        Cauchy::<Gf8B>::geometric(2, 2, one).unwrap_err(),
        collision!(Row 0, Row 1)
    );
    // A request whose sum overflows usize is caught at the first repeat,
    // with no allocation attempted, on the widest field as well.
    let one = Elem::<Goldilocks>::ONE;
    assert_eq!(
        Cauchy::<Goldilocks>::geometric(usize::MAX, usize::MAX, one).unwrap_err(),
        collision!(Row 0, Row 1)
    );
    // An empty row set maps every exponent through the column axis: the
    // wrap repeat pairs Col(0) with Col(1), not a nonexistent Row(0).
    let one = Elem::<Gf8B>::ONE;
    assert_eq!(
        Cauchy::<Gf8B>::geometric(0, 2, one).unwrap_err(),
        collision!(Col 0, Col 1)
    );
    // Capacity: a full-order generator over GF(2^8) has order 255, so
    // 256 powers must wrap; the error is a collision, not a capacity value.
    // The wrap pairs exponent 0 (row 0) with exponent 255 (column 127).
    let g = Elem::<Gf8B>::GENERATOR;
    assert_eq!(
        Cauchy::<Gf8B>::geometric(128, 128, g).unwrap_err(),
        collision!(Row 0, Col 127)
    );
}

#[test]
#[should_panic(expected = "cauchy geometric: generator g is zero")]
fn cauchy_geometric_rejects_zero_generator() {
    let _ = Cauchy::<Gf8B>::geometric(2, 2, Elem::<Gf8B>::ZERO);
}

#[test]
fn cauchy_exposes_its_index_sets() {
    let cauchy = Cauchy::<Gf8B>::indexed(3, 4).unwrap();
    assert_eq!(cauchy.rows(), 3);
    assert_eq!(cauchy.cols(), 4);
    assert_eq!(
        cauchy.row_points(),
        &[elem::<Gf8B>(0), elem::<Gf8B>(1), elem::<Gf8B>(2)]
    );
    assert_eq!(
        cauchy.col_points(),
        &[
            elem::<Gf8B>(3),
            elem::<Gf8B>(4),
            elem::<Gf8B>(5),
            elem::<Gf8B>(6)
        ]
    );
}

#[test]
#[should_panic(expected = "cauchy coefficient: row index")]
fn cauchy_coefficient_rejects_out_of_bounds_row() {
    let cauchy = Cauchy::<Gf8B>::indexed(2, 2).unwrap();
    let _ = cauchy.coefficient(2, 0);
}

#[test]
#[should_panic(expected = "cauchy coefficient: column index")]
fn cauchy_coefficient_rejects_out_of_bounds_column() {
    let cauchy = Cauchy::<Gf8B>::indexed(2, 2).unwrap();
    let _ = cauchy.coefficient(0, 5);
}

/// The slice-level materialize writes the same row-major values the dense
/// `gfm` matrix does.
fn slice_matches_matrix<F: FieldBuffer>(mat: &Matrix<F>, slice: &[Elem<F>]) {
    let (rows, cols) = (mat.rows(), mat.cols());
    for i in 0..rows {
        for j in 0..cols {
            assert_eq!(slice[i * cols + j], mat.get(i, j), "({i},{j})");
        }
    }
}

#[test]
fn slice_materialize_matches_the_matrix_forms() {
    let cauchy = Cauchy::<Gf8B>::indexed(3, 4).unwrap();
    let mut slice = vec![Elem::<Gf8B>::ZERO; 3 * 4];
    cauchy.materialize_into(&mut slice);
    let mut mat = Matrix::<Gf8B>::zeros(3, 4).unwrap();
    cauchy.materialize_into_matrix(&mut mat);
    slice_matches_matrix(&mat, &slice);

    let points: Vec<_> = (0..5u64).map(elem::<Gf8B>).collect();
    let v = Vandermonde::<Gf8B>::from_points(&points).unwrap();
    let mut slice = vec![Elem::<Gf8B>::ZERO; 5 * 5];
    v.materialize_into(&mut slice);
    let mut mat = Matrix::<Gf8B>::zeros(5, 5).unwrap();
    v.materialize_into_matrix(&mut mat);
    slice_matches_matrix(&mat, &slice);
}

#[test]
#[should_panic(expected = "cauchy materialize_into_matrix: output shape mismatch")]
fn cauchy_materialize_requires_matching_shape() {
    let cauchy = Cauchy::<Gf8B>::indexed(3, 4).unwrap();
    let mut out = Matrix::<Gf8B>::zeros(3, 3).unwrap();
    cauchy.materialize_into_matrix(&mut out);
}

#[test]
#[should_panic(expected = "cauchy materialize_into: output")]
fn cauchy_materialize_into_rejects_wrong_length() {
    let cauchy = Cauchy::<Gf8B>::indexed(3, 4).unwrap();
    let mut out = vec![Elem::<Gf8B>::ZERO; 11];
    cauchy.materialize_into(&mut out);
}

#[test]
#[should_panic(expected = "cauchy inverse_into_scratch: requires a square matrix")]
fn cauchy_inverse_requires_a_square_matrix() {
    let cauchy = Cauchy::<Gf8B>::indexed(3, 4).unwrap();
    let mut out = vec![Elem::<Gf8B>::ZERO; 9];
    let mut scratch = vec![Elem::<Gf8B>::ZERO; cauchy_scratch_len(3)];
    let _ = cauchy.inverse_into_scratch(&mut out, &mut scratch);
}

#[test]
#[should_panic(expected = "cauchy inverse_into_scratch: output")]
fn cauchy_inverse_requires_matching_output() {
    let cauchy = Cauchy::<Gf8B>::indexed(3, 3).unwrap();
    let mut out = vec![Elem::<Gf8B>::ZERO; 4];
    let mut scratch = vec![Elem::<Gf8B>::ZERO; cauchy_scratch_len(3)];
    let _ = cauchy.inverse_into_scratch(&mut out, &mut scratch);
}

/// The slice-level cores panic, naming the operation and the offending
/// operand, on any shape violation.
#[test]
#[should_panic(expected = "cauchy_inverse_coefficients_into_scratch: col")]
fn slice_cores_reject_mismatched_col() {
    let row = [elem::<Gf8B>(1), elem::<Gf8B>(2), elem::<Gf8B>(3)];
    let col = [elem::<Gf8B>(4), elem::<Gf8B>(5)];
    let mut inverse = vec![Elem::<Gf8B>::ZERO; 9];
    let mut scratch = vec![Elem::<Gf8B>::ZERO; cauchy_scratch_len(3)];
    let _ = cauchy_inverse_coefficients_into_scratch::<Gf8B>(
        &mut inverse,
        &mut [],
        &row,
        &col,
        &[],
        &mut scratch,
    );
}

#[test]
#[should_panic(expected = "cauchy_inverse_coefficients_into_scratch: inverse")]
fn slice_cores_reject_wrong_inverse_length() {
    let row = [elem::<Gf8B>(1), elem::<Gf8B>(2), elem::<Gf8B>(3)];
    let col = [elem::<Gf8B>(4), elem::<Gf8B>(5), elem::<Gf8B>(6)];
    let mut inverse = vec![Elem::<Gf8B>::ZERO; 8];
    let mut scratch = vec![Elem::<Gf8B>::ZERO; cauchy_scratch_len(3)];
    let _ = cauchy_inverse_coefficients_into_scratch::<Gf8B>(
        &mut inverse,
        &mut [],
        &row,
        &col,
        &[],
        &mut scratch,
    );
}

#[test]
#[should_panic(expected = "cauchy_row_combinations_into_scratch: fused destination")]
fn slice_cores_reject_wrong_combinations_length() {
    let row = [elem::<Gf8B>(1), elem::<Gf8B>(2)];
    let col = [elem::<Gf8B>(3), elem::<Gf8B>(4)];
    let extra_rows = [elem::<Gf8B>(5), elem::<Gf8B>(6)];
    let mut inverse = vec![Elem::<Gf8B>::ZERO; 4];
    let mut combinations = vec![Elem::<Gf8B>::ZERO; 2];
    let mut scratch = vec![Elem::<Gf8B>::ZERO; cauchy_scratch_len(2)];
    let _ = cauchy_row_combinations_into_scratch::<Gf8B>(
        &mut inverse,
        &mut combinations,
        &row,
        &col,
        &extra_rows,
        &mut scratch,
    );
}

#[test]
#[should_panic(
    expected = "cauchy_inverse_into_scratch: scratch has 5 elements where at least 6 are required"
)]
fn slice_cores_reject_short_scratch() {
    let row = [elem::<Gf8B>(1)];
    let col = [elem::<Gf8B>(2)];
    let mut inverse = vec![Elem::<Gf8B>::ZERO; 1];
    let mut scratch = vec![Elem::<Gf8B>::ZERO; 5];
    let _ = structmat::cauchy_inverse_into_scratch::<Gf8B>(&mut inverse, &row, &col, &mut scratch);
}

/// `cauchy_scratch_len` checks its arithmetic.
#[test]
#[should_panic(expected = "cauchy_scratch_len: 4 * k + 2 overflows usize")]
fn scratch_len_rejects_overflow() {
    let _ = cauchy_scratch_len(usize::MAX / 4 + 1);
}

/// Every condition-specific error is a `core::error::Error` unconditionally.
#[test]
fn construction_errors_implement_core_error() {
    let capacity = CapacityError {
        requested: 300,
        order: 256,
    };
    let collision = CollisionError {
        first_axis: CollisionAxis::Row,
        first_index: 0,
        second_axis: CollisionAxis::Col,
        second_index: 1,
    };
    let zero_scale = ZeroScaleError {
        axis: ScaleAxis::Row,
        index: 0,
    };
    let _: &dyn core::error::Error = &capacity;
    let _: &dyn core::error::Error = &collision;
    let _: &dyn core::error::Error = &zero_scale;
}

/// The condition-specific errors render their condition, axes, and
/// positions: the `Display` messages a caller reports with, exact per
/// variant.
#[test]
fn error_displays_name_the_condition_and_position() {
    assert_eq!(
        CollisionError {
            first_axis: CollisionAxis::Row,
            first_index: 1,
            second_axis: CollisionAxis::Col,
            second_index: 0,
        }
        .to_string(),
        "structured-matrix points coincide: row index 1 and column index 0"
    );
    assert_eq!(
        CollisionError {
            first_axis: CollisionAxis::Point,
            first_index: 0,
            second_axis: CollisionAxis::Point,
            second_index: 2,
        }
        .to_string(),
        "structured-matrix points coincide: point index 0 and point index 2"
    );
    assert_eq!(
        CapacityError {
            requested: 300,
            order: 256,
        }
        .to_string(),
        "structured-matrix construction needs 300 distinct points over a field of 256 elements"
    );
    assert_eq!(
        ZeroScaleError {
            axis: ScaleAxis::Row,
            index: 1,
        }
        .to_string(),
        "cauchy row scale at index 1 is zero"
    );
    assert_eq!(
        ZeroScaleError {
            axis: ScaleAxis::Col,
            index: 2,
        }
        .to_string(),
        "cauchy column scale at index 2 is zero"
    );
}

/// Materializes the Vandermonde on `{0..n}`, inverts it, and checks both
/// products with the naive multiply against the identity.
fn check_vandermonde_round_trip<F: FieldBuffer>(n: usize) {
    let points: Vec<_> = (0..n as u64).map(elem::<F>).collect();
    let v = Vandermonde::<F>::from_points(&points).unwrap();
    let mut vm = Matrix::<F>::zeros(n, n).unwrap();
    v.materialize_into_matrix(&mut vm);
    let mut vinv = Matrix::<F>::zeros(n, n).unwrap();
    v.inverse_into_matrix(&mut vinv);
    assert_identity::<F>(&naive_mul(&vm, &vinv), n);
    assert_identity::<F>(&naive_mul(&vinv, &vm), n);
}

#[test]
fn vandermonde_round_trips() {
    for n in [1usize, 2, 5, 16, 40] {
        check_vandermonde_round_trip::<Gf8B>(n);
    }
    // Prime fields, where subtraction is not addition: the master/quotient
    // algebra must use (x − x_m) exactly.
    for n in [1usize, 2, 5, 12, 40] {
        check_vandermonde_round_trip::<Mersenne31>(n);
    }
    check_vandermonde_round_trip::<Goldilocks>(8);
}

/// The differential runs over a binary and two prime fields; round-trips
/// without the oracle run in `vandermonde_round_trips`.
#[test]
fn vandermonde_inverse_matches_ple() {
    for n in [3usize, 7, 20] {
        check_vandermonde_inverse_ple::<Gf16>(n);
        check_vandermonde_inverse_ple::<Mersenne31>(n);
    }
    for n in [3usize, 5, 8] {
        check_vandermonde_inverse_ple::<Goldilocks>(n);
    }
}

/// Materializes the Vandermonde on `{0..n}`, inverts it through
/// `inverse_into_matrix`, `inverse_into`, and `inverse_into_scratch`, and
/// compares every entry against `Ple::inverse`.
fn check_vandermonde_inverse_ple<F: FieldBuffer>(n: usize) {
    let points: Vec<_> = (0..n as u64).map(elem::<F>).collect();
    let v = Vandermonde::<F>::from_points(&points).unwrap();
    let mut vm = Matrix::<F>::zeros(n, n).unwrap();
    v.materialize_into_matrix(&mut vm);
    let mut vinv = Matrix::<F>::zeros(n, n).unwrap();
    v.inverse_into_matrix(&mut vinv);
    let mut slice_inv = vec![Elem::<F>::ZERO; n * n];
    v.inverse_into(&mut slice_inv);
    let mut scratch_inv = vec![Elem::<F>::ZERO; n * n];
    let mut scratch = vec![Elem::<F>::ZERO; vandermonde_scratch_len(n)];
    v.inverse_into_scratch(&mut scratch_inv, &mut scratch);
    assert_eq!(scratch_inv, slice_inv, "scratch vs inverse_into n={n}");
    let ple = Ple::decompose(vm.clone());
    let mut ple_inv = Matrix::<F>::zeros(n, n).unwrap();
    ple.inverse_into(&mut ple_inv).unwrap();
    for i in 0..n {
        for j in 0..n {
            let want = ple_inv.get(i, j);
            assert_eq!(vinv.get(i, j), want, "matrix ({i},{j}) n={n}");
            assert_eq!(scratch_inv[i * n + j], want, "scratch ({i},{j}) n={n}");
        }
    }
}

/// Non-contiguous and shuffled evaluation points (including zero) match
/// `Ple::inverse` through `inverse_into_scratch` and `inverse_into_matrix`.
#[test]
fn vandermonde_inverse_shuffled_points_match_ple() {
    fn check<F: FieldBuffer>(raw: &[u64]) {
        let n = raw.len();
        let points: Vec<_> = raw.iter().copied().map(elem::<F>).collect();
        let v = Vandermonde::<F>::from_points(&points).unwrap();
        let mut vm = Matrix::<F>::zeros(n, n).unwrap();
        v.materialize_into_matrix(&mut vm);
        let ple = Ple::decompose(vm);
        let mut ple_inv = Matrix::<F>::zeros(n, n).unwrap();
        ple.inverse_into(&mut ple_inv).unwrap();
        let mut mat_inv = Matrix::<F>::zeros(n, n).unwrap();
        v.inverse_into_matrix(&mut mat_inv);
        let mut slice_inv = vec![Elem::<F>::ZERO; n * n];
        let mut scratch = vec![Elem::<F>::ZERO; vandermonde_scratch_len(n)];
        v.inverse_into_scratch(&mut slice_inv, &mut scratch);
        for i in 0..n {
            for j in 0..n {
                assert_eq!(mat_inv.get(i, j), ple_inv.get(i, j));
                assert_eq!(slice_inv[i * n + j], ple_inv.get(i, j));
            }
        }
    }
    check::<Gf8B>(&[0x85, 0, 0x13, 0xFE, 0x07, 0x42]);
    check::<Gf16>(&[0x1234, 0, 0x00FF, 0xBEEF, 0x0003]);
    check::<Mersenne31>(&[99, 0, 17, 1_000_003, 5, 42]);
    check::<Goldilocks>(&[1_000_000_007, 0, 7, 13, 999]);
}

/// Cauchy `inverse_into_matrix_scratch` matches `inverse_into_scratch`
/// bit-for-bit across unscaled, partially unit-scaled, and fully scaled
/// matrices on both elementwise and batched strategies.
#[test]
fn cauchy_matrix_inverse_matches_slice_across_scale_patterns() {
    fn check<F: FieldBuffer>() {
        for k in [0usize, 1, 2, 4, 8, 16] {
            let base = Cauchy::<F>::indexed(k, k).expect("2k within the field order");
            let ones = vec![Elem::<F>::ONE; k];
            let mixed_row: Vec<_> = (0..k)
                .map(|i| {
                    if i % 2 == 0 {
                        Elem::<F>::ONE
                    } else {
                        elem::<F>(i as u64 + 3)
                    }
                })
                .collect();
            let mixed_col: Vec<_> = (0..k)
                .map(|j| {
                    if j % 2 == 1 {
                        Elem::<F>::ONE
                    } else {
                        elem::<F>(j as u64 + 5)
                    }
                })
                .collect();
            let full_row: Vec<_> = (0..k).map(|i| elem::<F>(i as u64 + 7)).collect();
            let full_col: Vec<_> = (0..k).map(|j| elem::<F>(j as u64 + 11)).collect();

            let cases = [
                base.clone(),
                base.clone().with_scales(&ones, &full_col).unwrap(),
                base.clone().with_scales(&full_row, &ones).unwrap(),
                base.clone().with_scales(&mixed_row, &mixed_col).unwrap(),
                base.with_scales(&full_row, &full_col).unwrap(),
            ];
            let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(k)];
            let mut slice_out = vec![Elem::<F>::ZERO; k * k];
            let mut mat_out = Matrix::<F>::zeros(k, k).unwrap();
            for cauchy in cases {
                cauchy
                    .inverse_into_scratch(&mut slice_out, &mut scratch)
                    .unwrap();
                cauchy
                    .inverse_into_matrix_scratch(&mut mat_out, &mut scratch)
                    .unwrap();
                slice_matches_matrix(&mat_out, &slice_out);
            }
        }
    }
    check::<Gf8B>();
    check::<Mersenne31>();
    check::<Goldilocks>();
}

/// Fused batched emission at `k = 1`, `k = 2`, and `extra_len = 0, 1, 5`
/// agrees with explicit matrix multiplication.
#[test]
fn cauchy_fused_batched_edge_geometries_match_multiply() {
    fn check<F: FieldBuffer>() {
        for (k, extra_len) in [(1usize, 0usize), (1, 1), (1, 5), (2, 1), (2, 5), (4, 3)] {
            let cauchy = Cauchy::<F>::indexed(k + extra_len, k + extra_len).unwrap();
            let base_rows: Vec<usize> = (0..k).collect();
            let base_cols: Vec<usize> = (0..k).collect();
            let extra_rows: Vec<usize> = (k..k + extra_len).collect();
            let extra_cols: Vec<usize> = (k..k + extra_len).collect();
            let mut inverse = vec![Elem::<F>::ZERO; k * k];
            let mut weights = vec![Elem::<F>::ZERO; extra_len * k];
            let mut coeffs = vec![Elem::<F>::ZERO; extra_len * k];
            let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(k)];
            cauchy
                .submatrix_row_combinations_into_scratch(
                    &mut inverse,
                    &mut weights,
                    &base_rows,
                    &base_cols,
                    &extra_rows,
                    &mut scratch,
                )
                .unwrap();
            for (p, &zr) in extra_rows.iter().enumerate() {
                for &bc in &base_cols {
                    let sum = (0..k).fold(Elem::<F>::ZERO, |acc, i| {
                        acc.add(weights[p * k + i].mul(cauchy.coefficient(base_rows[i], bc)))
                    });
                    assert_eq!(sum, cauchy.coefficient(zr, bc));
                }
            }
            cauchy
                .submatrix_column_coefficients_into_scratch(
                    &mut inverse,
                    &mut coeffs,
                    &base_rows,
                    &base_cols,
                    &extra_cols,
                    &mut scratch,
                )
                .unwrap();
            for (t, &zc) in extra_cols.iter().enumerate() {
                for &br in &base_rows {
                    let sum = (0..k).fold(Elem::<F>::ZERO, |acc, j| {
                        acc.add(cauchy.coefficient(br, base_cols[j]).mul(coeffs[t * k + j]))
                    });
                    assert_eq!(sum, cauchy.coefficient(br, zc));
                }
            }
        }
    }
    check::<Mersenne31>();
    check::<Goldilocks>();
}

/// The documented orientation: the Lagrange basis coefficient vectors are
/// the **columns** of `V⁻¹`. Column `i` evaluated at each point must give
/// one at `x_i` and zero elsewhere.
#[test]
fn vandermonde_inverse_columns_are_lagrange_vectors() {
    let n = 5usize;
    let points: Vec<_> = (0..n as u64).map(elem::<Gf8B>).collect();
    let v = Vandermonde::<Gf8B>::from_points(&points).unwrap();
    let mut vinv = vec![Elem::<Gf8B>::ZERO; n * n];
    v.inverse_into(&mut vinv);
    for i in 0..n {
        for (m, &point) in points.iter().enumerate() {
            // Evaluate column i's coefficient vector at x_m.
            let mut power = Elem::<Gf8B>::ONE;
            let value = (0..n).fold(Elem::<Gf8B>::ZERO, |acc, j| {
                let term = vinv[j * n + i].mul(power);
                power = power.mul(point);
                acc.add(term)
            });
            let want = if m == i {
                Elem::<Gf8B>::ONE
            } else {
                Elem::<Gf8B>::ZERO
            };
            assert_eq!(value, want, "column {i} of V⁻¹ at x_{m}");
        }
    }
}

/// The documented trap: a *submatrix* of a Vandermonde matrix need not be
/// nonsingular, so a raw `[I | V']` generator is not MDS for every erasure
/// pattern. The witness is concrete and every point is nonzero: `0xBC` has
/// multiplicative order three (`0xBC³ = 1`, `0xBC ≠ 1`), so the points
/// `0x02` and `0x02 · 0xBC = 0x63` agree in every third power, and the rows
/// the matrix on `{0x02, 0x63, 0x01, 0x03}` places over the columns `x⁰`
/// and `x³` are equal — a singular 2 × 2 minor with no zero row. This
/// backs the `# Warning` on [`Vandermonde`].
#[test]
fn singular_submatrix_exists() {
    let omega = elem::<Gf8B>(0xBC);
    assert_eq!(
        omega.mul(omega).mul(omega),
        Elem::<Gf8B>::ONE,
        "0xBC has multiplicative order three"
    );
    let a = elem::<Gf8B>(0x02);
    let b = a.mul(omega);
    assert_eq!(b, elem::<Gf8B>(0x63), "0x02 · 0xBC");
    let points = [a, b, elem::<Gf8B>(0x01), elem::<Gf8B>(0x03)];
    let v = Vandermonde::<Gf8B>::from_points(&points).expect("distinct nonzero points");
    let mut minor = Matrix::<Gf8B>::zeros(2, 2).expect("square minor");
    minor.set(0, 0, v.coefficient(0, 0));
    minor.set(0, 1, v.coefficient(0, 3));
    minor.set(1, 0, v.coefficient(1, 0));
    minor.set(1, 1, v.coefficient(1, 3));
    assert_eq!(minor.get(0, 0), Elem::<Gf8B>::ONE, "x⁰ at the first point");
    assert_eq!(minor.get(1, 0), Elem::<Gf8B>::ONE, "x⁰ at the second point");
    assert_eq!(
        minor.get(0, 1),
        minor.get(1, 1),
        "a³ = (a · ω)³ = a³ · ω³ = a³"
    );
    assert!(
        Ple::decompose(minor).rank() < 2,
        "the rows on the columns x⁰ and x³ must be singular"
    );
}

/// The same trap over an odd characteristic: the points `1` and `−1` on
/// Mersenne31 with the power columns `x⁰` and `x²` give two equal rows,
/// since `x² = 1` at both.
#[test]
fn singular_submatrix_exists_over_odd_field() {
    let points = [elem::<Mersenne31>(0), elem(1), elem(2_147_483_646)];
    let v = Vandermonde::<Mersenne31>::from_points(&points).unwrap();
    let mut minor = Matrix::<Mersenne31>::zeros(2, 2).unwrap();
    minor.set(0, 0, v.coefficient(1, 0));
    minor.set(0, 1, v.coefficient(1, 2));
    minor.set(1, 0, v.coefficient(2, 0));
    minor.set(1, 1, v.coefficient(2, 2));
    assert_eq!(minor.get(0, 0), minor.get(1, 0), "x^0 = 1 at 1 and −1");
    assert_eq!(minor.get(0, 1), minor.get(1, 1), "x^2 = 1 at 1 and −1");
    assert!(
        Ple::decompose(minor).rank() < 2,
        "the rows 1 and 2, columns 0 and 2 submatrix on 0, 1, −1 must be singular"
    );
}

#[test]
fn vandermonde_rejects_bad_construction() {
    // More distinct points than the field holds is impossible, so the
    // collision check fires: a 257-point selection over GF(2^8) must repeat.
    let many: Vec<_> = (0..257u64).map(elem::<Gf8B>).collect();
    assert!(matches!(
        Vandermonde::<Gf8B>::from_points(&many),
        Err(CollisionError { .. })
    ));
    // Collision: a repeated evaluation point, reported positionally.
    let points = [elem::<Gf8B>(5), elem::<Gf8B>(9), elem::<Gf8B>(5)];
    assert_eq!(
        Vandermonde::<Gf8B>::from_points(&points).unwrap_err(),
        CollisionError {
            first_axis: CollisionAxis::Point,
            first_index: 0,
            second_axis: CollisionAxis::Point,
            second_index: 2,
        }
    );
}

#[test]
fn vandermonde_empty_is_trivially_invertible() {
    let v = Vandermonde::<Gf8B>::from_points(&[]).unwrap();
    assert_eq!((v.rows(), v.cols()), (0, 0));
    assert!(v.points().is_empty());
    let mut out = Matrix::<Gf8B>::zeros(0, 0).unwrap();
    v.materialize_into_matrix(&mut out);
    v.inverse_into_matrix(&mut out);
    let mut slice: [Elem<Gf8B>; 0] = [];
    v.materialize_into(&mut slice);
    v.inverse_into(&mut slice);
    let mut scratch = vec![Elem::<Gf8B>::ZERO; vandermonde_scratch_len(0)];
    v.inverse_into_scratch(&mut slice, &mut scratch);
}

#[test]
#[should_panic(expected = "vandermonde_scratch_len: 2 * n + 1 overflows usize")]
fn vandermonde_scratch_len_rejects_overflow() {
    let _ = vandermonde_scratch_len(usize::MAX / 2 + 1);
}

#[test]
#[should_panic(expected = "vandermonde inverse_into_scratch: output")]
fn vandermonde_inverse_into_scratch_rejects_wrong_length() {
    let v = Vandermonde::<Gf8B>::from_points(&[elem::<Gf8B>(1), elem::<Gf8B>(2)]).unwrap();
    let mut out = vec![Elem::<Gf8B>::ZERO; 3];
    let mut scratch = vec![Elem::<Gf8B>::ZERO; vandermonde_scratch_len(2)];
    v.inverse_into_scratch(&mut out, &mut scratch);
}

#[test]
#[should_panic(expected = "vandermonde inverse_into_scratch: scratch")]
fn vandermonde_inverse_into_scratch_rejects_short_scratch() {
    let v = Vandermonde::<Gf8B>::from_points(&[elem::<Gf8B>(1), elem::<Gf8B>(2)]).unwrap();
    let mut out = vec![Elem::<Gf8B>::ZERO; 4];
    let mut scratch = vec![Elem::<Gf8B>::ZERO; vandermonde_scratch_len(2) - 1];
    v.inverse_into_scratch(&mut out, &mut scratch);
}

#[test]
#[should_panic(expected = "vandermonde coefficient: row index")]
fn vandermonde_coefficient_rejects_out_of_bounds_row() {
    let v = Vandermonde::<Gf8B>::from_points(&[elem::<Gf8B>(1)]).unwrap();
    let _ = v.coefficient(1, 0);
}

#[test]
#[should_panic(expected = "vandermonde coefficient: column index")]
fn vandermonde_coefficient_rejects_out_of_bounds_column() {
    let v = Vandermonde::<Gf8B>::from_points(&[elem::<Gf8B>(1)]).unwrap();
    let _ = v.coefficient(0, 1);
}

#[test]
#[should_panic(expected = "vandermonde materialize_into_matrix: output shape mismatch")]
fn vandermonde_materialize_requires_matching_shape() {
    let v = Vandermonde::<Gf8B>::from_points(&[elem::<Gf8B>(1), elem::<Gf8B>(2)]).unwrap();
    let mut out = Matrix::<Gf8B>::zeros(2, 3).unwrap();
    v.materialize_into_matrix(&mut out);
}

#[test]
#[should_panic(expected = "vandermonde inverse_into_matrix: output shape mismatch")]
fn vandermonde_inverse_requires_matching_shape() {
    let v = Vandermonde::<Gf8B>::from_points(&[elem::<Gf8B>(1), elem::<Gf8B>(2)]).unwrap();
    let mut out = Matrix::<Gf8B>::zeros(3, 3).unwrap();
    v.inverse_into_matrix(&mut out);
}

#[test]
#[should_panic(expected = "vandermonde inverse_into: output")]
fn vandermonde_inverse_into_rejects_wrong_length() {
    let v = Vandermonde::<Gf8B>::from_points(&[elem::<Gf8B>(1), elem::<Gf8B>(2)]).unwrap();
    let mut out = vec![Elem::<Gf8B>::ZERO; 3];
    v.inverse_into(&mut out);
}

#[test]
#[should_panic(expected = "vandermonde materialize_into: output")]
fn vandermonde_materialize_into_rejects_wrong_length() {
    let v = Vandermonde::<Gf8B>::from_points(&[elem::<Gf8B>(1), elem::<Gf8B>(2)]).unwrap();
    let mut out = vec![Elem::<Gf8B>::ZERO; 3];
    v.materialize_into(&mut out);
}

/// Every `r`-subset of `0..n`, ascending.
fn combinations(n: usize, r: usize) -> Vec<Vec<usize>> {
    let mut out = Vec::new();
    if r > n {
        return out;
    }
    let mut idx: Vec<usize> = (0..r).collect();
    loop {
        out.push(idx.clone());
        let mut i = r;
        loop {
            if i == 0 {
                return out;
            }
            i -= 1;
            if idx[i] != i + n - r {
                idx[i] += 1;
                for j in i + 1..r {
                    idx[j] = idx[j - 1] + 1;
                }
                break;
            }
        }
    }
}

/// A scaled Cauchy over `F` on the little-endian points `row` and `col`,
/// with multipliers drawn from the fixed-seed LCG stream `seed`, offset by
/// one so none is zero.
fn scaled_cauchy<F: FieldBuffer>(row: &[u64], col: &[u64], seed: u64) -> Cauchy<F> {
    let scales = |len: usize, offset: u64| -> Vec<Elem<F>> {
        noise(len, seed + offset)
            .into_iter()
            .map(|byte| elem::<F>(u64::from(byte) + 1))
            .collect()
    };
    Cauchy::<F>::from_points(&elems::<F>(row), &elems::<F>(col))
        .expect("disjoint point sets")
        .with_scales(&scales(row.len(), 0), &scales(col.len(), 1))
        .expect("nonzero multipliers")
}

/// One scaled Cauchy per field family on shared shapes: the fixture behind
/// the submatrix checks.
fn binary_sample() -> Cauchy<Gf8B> {
    scaled_cauchy::<Gf8B>(&[1, 3, 5, 7, 9], &[2, 4, 6, 8, 10, 12], 11)
}

fn mersenne_sample() -> Cauchy<Mersenne31> {
    scaled_cauchy::<Mersenne31>(
        &[5, 70_000, 123, 1_000, 2_000_000_000],
        &[9, 654_321, 7, 42, 1_000_003, 3],
        23,
    )
}

fn goldilocks_sample() -> Cauchy<Goldilocks> {
    scaled_cauchy::<Goldilocks>(
        &[12, 34, 56, 78, 90],
        &[1_000_003, 2_000_003, 3_000_003, 17, 29, 41],
        37,
    )
}

/// The selected submatrix keeps the exact position order and carries the
/// points and multipliers of those positions.
#[test]
fn cauchy_submatrix_preserves_order_and_scales() {
    let cauchy = scaled_cauchy::<Gf8B>(&[1, 3, 5, 7], &[2, 4, 6, 8, 10], 11);
    let rows = [3usize, 0, 2];
    let cols = [4usize, 1];
    let sub = cauchy.submatrix(&rows, &cols).expect("distinct positions");
    assert_eq!((sub.rows(), sub.cols()), (3, 2));
    for (i, &position) in rows.iter().enumerate() {
        assert_eq!(sub.row_points()[i], cauchy.row_points()[position]);
        assert_eq!(sub.row_scales()[i], cauchy.row_scales()[position]);
    }
    for (j, &position) in cols.iter().enumerate() {
        assert_eq!(sub.col_points()[j], cauchy.col_points()[position]);
        assert_eq!(sub.col_scales()[j], cauchy.col_scales()[position]);
    }
    for i in 0..rows.len() {
        for j in 0..cols.len() {
            assert_eq!(sub.coefficient(i, j), cauchy.coefficient(rows[i], cols[j]));
        }
    }

    // The full selection, in order, is the same matrix.
    let all = cauchy
        .submatrix(&[0, 1, 2, 3], &[0, 1, 2, 3, 4])
        .expect("distinct positions");
    assert_eq!(all.row_points(), cauchy.row_points());
    assert_eq!(all.col_points(), cauchy.col_points());
    assert_eq!(all.row_scales(), cauchy.row_scales());
    assert_eq!(all.col_scales(), cauchy.col_scales());
    let mut full = vec![Elem::<Gf8B>::ZERO; 20];
    let mut same = vec![Elem::<Gf8B>::ZERO; 20];
    cauchy.materialize_into(&mut full);
    all.materialize_into(&mut same);
    assert_eq!(full, same);
}

/// A repeated position within one selection slice is a collision carrying
/// the two positions in that slice; a row position and a column position
/// may coincide, since they select from different sets.
#[test]
fn cauchy_submatrix_rejects_repeated_positions() {
    let cauchy = Cauchy::<Gf8B>::indexed(4, 5).unwrap();
    assert_eq!(
        cauchy.submatrix(&[0, 3, 1, 3], &[0, 1]).unwrap_err(),
        collision!(Row 1, Row 3)
    );
    assert_eq!(
        cauchy.submatrix(&[0, 1], &[4, 2, 2, 0]).unwrap_err(),
        collision!(Col 1, Col 2)
    );
    cauchy
        .submatrix(&[2, 0], &[2, 0])
        .expect("positions across the two slices are independent");
}

#[test]
#[should_panic(expected = "cauchy submatrix: row_indices")]
fn cauchy_submatrix_rejects_out_of_bounds_row() {
    let _ = Cauchy::<Gf8B>::indexed(4, 5)
        .unwrap()
        .submatrix(&[0, 4], &[0]);
}

#[test]
#[should_panic(expected = "cauchy submatrix: col_indices")]
fn cauchy_submatrix_rejects_out_of_bounds_col() {
    let _ = Cauchy::<Gf8B>::indexed(4, 5).unwrap().submatrix(&[0], &[5]);
}

/// Writes the inverse of a scaled square submatrix and checks it against the
/// `Ple` inverse of the materialized submatrix and against multiplication
/// by the submatrix itself.
fn check_submatrix_inverse<F: FieldBuffer>(
    cauchy: &Cauchy<F>,
    base_rows: &[usize],
    base_cols: &[usize],
) {
    let k = base_rows.len();
    let mut inverse = vec![Elem::<F>::ZERO; k * k];
    let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(k)];
    cauchy
        .submatrix_inverse_into_scratch(&mut inverse, base_rows, base_cols, &mut scratch)
        .expect("distinct positions");

    let sub = cauchy
        .submatrix(base_rows, base_cols)
        .expect("distinct positions");
    let mut matrix = Matrix::<F>::zeros(k, k).unwrap();
    sub.materialize_into_matrix(&mut matrix);
    let mut expected = Matrix::<F>::zeros(k, k).unwrap();
    Ple::decompose(matrix.clone())
        .inverse_into(&mut expected)
        .expect("a square Cauchy submatrix is nonsingular");
    for row in 0..k {
        for column in 0..k {
            assert_eq!(
                inverse[row * k + column],
                expected.get(row, column),
                "submatrix inverse vs Ple::inverse at ({row},{column})"
            );
        }
    }

    // `inverse · G[I, J]` is the identity, by an independent multiply.
    assert_inverse_identity(&inverse, k, "inverse · submatrix", |j, b| {
        sub.coefficient(j, b)
    });
}

/// Scaled square submatrices selected out of rectangular matrices invert
/// correctly over a binary and two odd-characteristic fields, in a
/// non-monotonic position order.
#[test]
fn cauchy_submatrix_inverse_matches_ple() {
    check_submatrix_inverse(&binary_sample(), &[4, 0, 2], &[5, 1, 3]);
    check_submatrix_inverse(&mersenne_sample(), &[1, 3, 0, 4], &[2, 0, 5, 4]);
    check_submatrix_inverse(&goldilocks_sample(), &[3, 1, 4, 0, 2], &[4, 0, 3, 1, 2]);
}

/// The identity selection writes exactly the slice-level core's inverse,
/// and the empty selection writes nothing.
#[test]
fn cauchy_submatrix_inverse_equals_the_slice_core_on_the_full_matrix() {
    let cauchy = Cauchy::<Gf8B>::indexed(5, 5).unwrap();
    let identity: Vec<usize> = (0..5).collect();
    let mut selected = vec![Elem::<Gf8B>::ZERO; 25];
    cauchy
        .submatrix_inverse_into_scratch(
            &mut selected,
            &identity,
            &identity,
            &mut cauchy_scratch::<Gf8B>(5),
        )
        .expect("distinct positions");
    let mut core = vec![Elem::<Gf8B>::ZERO; 25];
    structmat::cauchy_inverse_into_scratch::<Gf8B>(
        &mut core,
        cauchy.row_points(),
        cauchy.col_points(),
        &mut cauchy_scratch::<Gf8B>(5),
    )
    .expect("distinct points");
    assert_eq!(selected, core);

    let mut empty: [Elem<Gf8B>; 0] = [];
    cauchy
        .submatrix_inverse_into_scratch(&mut empty, &[], &[], &mut cauchy_scratch::<Gf8B>(0))
        .expect("no positions to repeat");
}

/// A repeated base position is reported in every submatrix form with its
/// two positions in the slice, and nothing is written to either output.
#[test]
fn cauchy_submatrix_forms_reject_repeated_base_positions_without_writing() {
    let cauchy = Cauchy::<Gf8B>::indexed(4, 5).unwrap();
    let sentinel = elem::<Gf8B>(0x5A);
    let mut inverse = vec![sentinel; 16];
    let mut combinations = vec![sentinel; 8];
    let mut coefficients = vec![sentinel; 8];
    let mut scratch = vec![Elem::<Gf8B>::ZERO; cauchy_scratch_len(4)];
    let repeated_row = collision!(Row 1, Row 3);
    let repeated_col = collision!(Col 1, Col 3);
    let rows = [0usize, 2, 1, 2];
    let cols = [0usize, 1, 2, 3];
    let assert_untouched = |inverse: &[Elem<Gf8B>], fused: &[Elem<Gf8B>]| {
        assert!(inverse.iter().all(|&v| v == sentinel));
        assert!(fused.iter().all(|&v| v == sentinel));
    };

    assert_eq!(
        cauchy
            .submatrix_inverse_into_scratch(&mut inverse, &rows, &cols, &mut scratch)
            .unwrap_err(),
        repeated_row
    );
    assert_untouched(&inverse, &[]);
    assert_eq!(
        cauchy
            .submatrix_row_combinations_into_scratch(
                &mut inverse,
                &mut combinations,
                &rows,
                &cols,
                &[1, 3],
                &mut scratch,
            )
            .unwrap_err(),
        repeated_row
    );
    assert_untouched(&inverse, &combinations);
    assert_eq!(
        cauchy
            .submatrix_column_coefficients_into_scratch(
                &mut inverse,
                &mut coefficients,
                &cols,
                &rows,
                &[1, 4],
                &mut scratch,
            )
            .unwrap_err(),
        repeated_col
    );
    assert_untouched(&inverse, &coefficients);
}

/// Writes the inverse of a scaled square submatrix and the weights that
/// express other rows over it, checking every weight row by multiplication.
fn check_submatrix_row_combinations<F: FieldBuffer>(
    cauchy: &Cauchy<F>,
    base_rows: &[usize],
    base_cols: &[usize],
    extra_rows: &[usize],
    unit_at: (usize, usize),
) {
    let k = base_rows.len();
    let mut inverse = vec![Elem::<F>::ZERO; k * k];
    let mut combinations = vec![Elem::<F>::ZERO; extra_rows.len() * k];
    let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(k)];
    cauchy
        .submatrix_row_combinations_into_scratch(
            &mut inverse,
            &mut combinations,
            base_rows,
            base_cols,
            extra_rows,
            &mut scratch,
        )
        .expect("distinct base positions");

    let mut expected_inverse = vec![Elem::<F>::ZERO; k * k];
    cauchy
        .submatrix_inverse_into_scratch(&mut expected_inverse, base_rows, base_cols, &mut scratch)
        .expect("distinct base positions");
    assert_eq!(inverse, expected_inverse);

    // Σ_i w_i · G[I_i, J_j] reconstructs G[z, J_j].
    for (p, &z) in extra_rows.iter().enumerate() {
        for &jc in base_cols {
            let reconstructed = (0..k).fold(Elem::<F>::ZERO, |acc, i| {
                acc.add(combinations[p * k + i].mul(cauchy.coefficient(base_rows[i], jc)))
            });
            assert_eq!(
                reconstructed,
                cauchy.coefficient(z, jc),
                "row combination {p} must reconstruct G[{z}, {jc}]"
            );
        }
    }
    let (p, a) = unit_at;
    for i in 0..k {
        assert_eq!(
            combinations[p * k + i],
            spike::<F>(a, i),
            "unit vector at ({p},{i})"
        );
    }
}

/// Row combinations of a scaled submatrix: repeated extra rows, and an extra
/// row that is a base row yielding its unit vector.
#[test]
fn cauchy_submatrix_row_combinations_match_multiply() {
    check_submatrix_row_combinations(&binary_sample(), &[3, 0, 4], &[5, 1, 2], &[1, 4, 1], (1, 2));
    check_submatrix_row_combinations(&mersenne_sample(), &[1, 3], &[2, 5], &[4, 3, 0], (1, 1));
    check_submatrix_row_combinations(
        &goldilocks_sample(),
        &[3, 1, 4, 0],
        &[4, 0, 3, 1],
        &[2, 0, 2],
        (1, 3),
    );
}

/// Writes the inverse of a scaled square submatrix and its products with
/// other columns, checking every coefficient row by multiplication.
fn check_submatrix_column_coefficients<F: FieldBuffer>(
    cauchy: &Cauchy<F>,
    base_rows: &[usize],
    base_cols: &[usize],
    extra_cols: &[usize],
    unit_at: (usize, usize),
) {
    let k = base_rows.len();
    let mut inverse = vec![Elem::<F>::ZERO; k * k];
    let mut coefficients = vec![Elem::<F>::ZERO; extra_cols.len() * k];
    let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(k)];
    cauchy
        .submatrix_column_coefficients_into_scratch(
            &mut inverse,
            &mut coefficients,
            base_rows,
            base_cols,
            extra_cols,
            &mut scratch,
        )
        .expect("distinct base positions");

    let mut expected_inverse = vec![Elem::<F>::ZERO; k * k];
    cauchy
        .submatrix_inverse_into_scratch(&mut expected_inverse, base_rows, base_cols, &mut scratch)
        .expect("distinct base positions");
    assert_eq!(inverse, expected_inverse);

    // Σ_j c_j · G[I_i, J_j] reconstructs G[I_i, z].
    for (t, &z) in extra_cols.iter().enumerate() {
        for &ir in base_rows {
            let reconstructed = (0..k).fold(Elem::<F>::ZERO, |acc, j| {
                acc.add(coefficients[t * k + j].mul(cauchy.coefficient(ir, base_cols[j])))
            });
            assert_eq!(
                reconstructed,
                cauchy.coefficient(ir, z),
                "column coefficients {t} must reconstruct G[{ir}, {z}]"
            );
        }
    }
    let (t, b) = unit_at;
    for j in 0..k {
        assert_eq!(
            coefficients[t * k + j],
            spike::<F>(b, j),
            "unit vector at ({t},{j})"
        );
    }
}

/// Column coefficients of a scaled submatrix: repeated extra columns, and
/// an extra column that is a base column yielding its unit vector.
#[test]
fn cauchy_submatrix_column_coefficients_match_multiply() {
    check_submatrix_column_coefficients(
        &binary_sample(),
        &[3, 0, 4],
        &[5, 1, 2],
        &[0, 2, 0],
        (1, 2),
    );
    check_submatrix_column_coefficients(&mersenne_sample(), &[1, 3], &[2, 5], &[4, 2, 0], (1, 0));
    check_submatrix_column_coefficients(
        &goldilocks_sample(),
        &[3, 1, 4, 0],
        &[4, 0, 3, 1],
        &[2, 1, 2],
        (1, 3),
    );
}

/// The submatrix forms panic, naming the operation and the offending
/// operand, on every shape and bounds violation.
#[test]
#[should_panic(expected = "cauchy submatrix_inverse_into_scratch: requires a square selection")]
fn submatrix_inverse_rejects_non_square_selection() {
    let cauchy = Cauchy::<Gf8B>::indexed(4, 5).unwrap();
    let _ = cauchy.submatrix_inverse_into_scratch(
        &mut [Elem::<Gf8B>::ZERO; 9],
        &[0, 1, 2],
        &[0, 1],
        &mut cauchy_scratch::<Gf8B>(3),
    );
}

#[test]
#[should_panic(expected = "cauchy submatrix_inverse_into_scratch: base_rows")]
fn submatrix_inverse_rejects_out_of_bounds_row() {
    let cauchy = Cauchy::<Gf8B>::indexed(4, 5).unwrap();
    let _ = cauchy.submatrix_inverse_into_scratch(
        &mut [Elem::<Gf8B>::ZERO; 1],
        &[4],
        &[0],
        &mut cauchy_scratch::<Gf8B>(1),
    );
}

#[test]
#[should_panic(expected = "cauchy submatrix_inverse_into_scratch: base_cols")]
fn submatrix_inverse_rejects_out_of_bounds_col() {
    let cauchy = Cauchy::<Gf8B>::indexed(4, 5).unwrap();
    let _ = cauchy.submatrix_inverse_into_scratch(
        &mut [Elem::<Gf8B>::ZERO; 1],
        &[0],
        &[5],
        &mut cauchy_scratch::<Gf8B>(1),
    );
}

#[test]
#[should_panic(expected = "cauchy submatrix_inverse_into_scratch: inverse")]
fn submatrix_inverse_rejects_short_output() {
    let cauchy = Cauchy::<Gf8B>::indexed(4, 5).unwrap();
    let _ = cauchy.submatrix_inverse_into_scratch(
        &mut [Elem::<Gf8B>::ZERO; 8],
        &[0, 1, 2, 3],
        &[0, 1, 2, 3],
        &mut cauchy_scratch::<Gf8B>(4),
    );
}

#[test]
#[should_panic(expected = "cauchy submatrix_inverse_into_scratch: scratch")]
fn submatrix_inverse_rejects_short_scratch() {
    let cauchy = Cauchy::<Gf8B>::indexed(4, 5).unwrap();
    let _ = cauchy.submatrix_inverse_into_scratch(
        &mut [Elem::<Gf8B>::ZERO; 16],
        &[0, 1, 2, 3],
        &[0, 1, 2, 3],
        &mut [Elem::<Gf8B>::ZERO; 17],
    );
}

#[test]
#[should_panic(expected = "cauchy submatrix_row_combinations_into_scratch: extra_rows")]
fn submatrix_row_combinations_reject_out_of_bounds_extra_row() {
    let cauchy = Cauchy::<Gf8B>::indexed(4, 5).unwrap();
    let _ = cauchy.submatrix_row_combinations_into_scratch(
        &mut [Elem::<Gf8B>::ZERO; 16],
        &mut [Elem::<Gf8B>::ZERO; 8],
        &[0, 1, 2, 3],
        &[0, 1, 2, 3],
        &[0, 4],
        &mut cauchy_scratch::<Gf8B>(4),
    );
}

#[test]
#[should_panic(expected = "cauchy submatrix_row_combinations_into_scratch: row_combinations")]
fn submatrix_row_combinations_rejects_short_fused_output() {
    let cauchy = Cauchy::<Gf8B>::indexed(4, 5).unwrap();
    let _ = cauchy.submatrix_row_combinations_into_scratch(
        &mut [Elem::<Gf8B>::ZERO; 16],
        &mut [Elem::<Gf8B>::ZERO; 6],
        &[0, 1, 2, 3],
        &[0, 1, 2, 3],
        &[0, 1],
        &mut cauchy_scratch::<Gf8B>(4),
    );
}

#[test]
#[should_panic(expected = "cauchy submatrix_column_coefficients_into_scratch: extra_cols")]
fn submatrix_column_coefficients_reject_out_of_bounds_extra_col() {
    let cauchy = Cauchy::<Gf8B>::indexed(4, 5).unwrap();
    let _ = cauchy.submatrix_column_coefficients_into_scratch(
        &mut [Elem::<Gf8B>::ZERO; 16],
        &mut [Elem::<Gf8B>::ZERO; 8],
        &[0, 1, 2, 3],
        &[0, 1, 2, 3],
        &[0, 5],
        &mut cauchy_scratch::<Gf8B>(4),
    );
}

#[test]
#[should_panic(expected = "cauchy submatrix_column_coefficients_into_scratch: col_coefficients")]
fn submatrix_column_coefficients_rejects_long_fused_output() {
    let cauchy = Cauchy::<Gf8B>::indexed(4, 5).unwrap();
    let _ = cauchy.submatrix_column_coefficients_into_scratch(
        &mut [Elem::<Gf8B>::ZERO; 16],
        &mut [Elem::<Gf8B>::ZERO; 9],
        &[0, 1, 2, 3],
        &[0, 1, 2, 3],
        &[0, 1],
        &mut cauchy_scratch::<Gf8B>(4),
    );
}

/// An empty base selection with nonempty extra positions is a clean `Ok`:
/// the inverse and every fused row are empty, and the batched cores must not
/// peel denominators through an empty destination. Both dispatch strategies
/// run the same guard.
#[test]
fn cauchy_submatrix_fused_forms_accept_an_empty_selection_with_extras() {
    fn check<F: FieldBuffer>() {
        let cauchy = Cauchy::<F>::indexed(3, 3).expect("within the field order");
        let mut scratch = cauchy_scratch::<F>(0);
        let mut inverse: [Elem<F>; 0] = [];
        let mut fused: [Elem<F>; 0] = [];
        cauchy
            .submatrix_row_combinations_into_scratch(
                &mut inverse,
                &mut fused,
                &[],
                &[],
                &[1, 2],
                &mut scratch,
            )
            .expect("an empty selection has no positions to collide");
        cauchy
            .submatrix_column_coefficients_into_scratch(
                &mut inverse,
                &mut fused,
                &[],
                &[],
                &[0, 2],
                &mut scratch,
            )
            .expect("an empty selection has no positions to collide");
    }
    check::<Gf8B>();
    check::<Mersenne31>();
}

/// Dirt for a destination: nonzero elements that differ between two offsets
/// at every position. A destination written under both offsets and agreeing
/// with a zeroed run has had every entry overwritten.
fn dirt<F: FieldBuffer>(len: usize, offset: u64) -> Vec<Elem<F>> {
    (0..len).map(|i| elem::<F>(i as u64 + offset)).collect()
}

/// Runs `form` once on zeroed destinations and once per dirt pattern,
/// requiring every dirty result to equal the clean one: the form must have
/// overwritten every entry.
fn compare_writes<F: FieldBuffer>(
    name: &str,
    lens: &[usize],
    mut form: impl FnMut(&mut [Vec<Elem<F>>]),
) {
    let mut clean: Vec<Vec<Elem<F>>> = lens.iter().map(|&len| vec![Elem::<F>::ZERO; len]).collect();
    form(&mut clean);
    for offset in [1u64, 2] {
        let mut dirty: Vec<Vec<Elem<F>>> = lens.iter().map(|&len| dirt(len, offset)).collect();
        form(&mut dirty);
        for (buffer, expected) in dirty.iter().zip(&clean) {
            assert_eq!(
                buffer, expected,
                "{name}: dirt pattern {offset} survived at an entry"
            );
        }
    }
}

/// The single-destination form of [`compare_writes`].
fn writes_every_entry<F: FieldBuffer>(
    name: &str,
    len: usize,
    mut form: impl FnMut(&mut Vec<Elem<F>>),
) {
    compare_writes::<F>(
        name,
        &[len],
        &mut |destinations: &mut [Vec<Elem<F>>]| match destinations {
            [out] => form(out),
            _ => unreachable!("destination count"),
        },
    );
}

/// The two-destination form of [`compare_writes`].
fn writes_every_entry_pair<F: FieldBuffer>(
    name: &str,
    lens: [usize; 2],
    mut form: impl FnMut(&mut Vec<Elem<F>>, &mut Vec<Elem<F>>),
) {
    compare_writes::<F>(
        name,
        &lens,
        &mut |destinations: &mut [Vec<Elem<F>>]| match destinations {
            [first, second] => form(first, second),
            _ => unreachable!("destination count"),
        },
    );
}

/// The dense-matrix form of [`writes_every_entry`].
fn writes_every_matrix_entry<F: FieldBuffer>(
    name: &str,
    rows: usize,
    cols: usize,
    mut form: impl FnMut(&mut Matrix<F>),
) {
    let mut clean = Matrix::<F>::zeros(rows, cols).expect("matrix fits");
    form(&mut clean);
    for offset in [1u64, 2] {
        let mut dirty = Matrix::<F>::zeros(rows, cols).expect("matrix fits");
        for i in 0..rows {
            for j in 0..cols {
                dirty.set(i, j, elem::<F>((i * cols + j) as u64 + offset));
            }
        }
        form(&mut dirty);
        for i in 0..rows {
            for j in 0..cols {
                assert_eq!(dirty.get(i, j), clean.get(i, j), "{name}: ({i}, {j})");
            }
        }
    }
}

/// Every output-writing form overwrites a dirty destination completely,
/// over the elementwise and the batched strategy alike: nothing written
/// depends on what the destination held.
#[test]
fn destinations_are_fully_overwritten() {
    fn check<F: FieldBuffer>() {
        let cauchy = scaled_cauchy::<F>(&[1, 3, 5, 7, 9], &[2, 4, 6, 8, 10, 12], 11);
        let square = Cauchy::<F>::indexed(3, 3).expect("within the field order");
        let (x, y) = (square.row_points().to_vec(), square.col_points().to_vec());
        let z = elems::<F>(&[10, 11]);
        let (rows, cols, extra_rows, extra_cols) = (
            &[3usize, 0, 4][..],
            &[5usize, 1, 2][..],
            &[1usize, 2][..],
            &[0usize, 3][..],
        );
        let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(5)];
        let vandermonde =
            Vandermonde::<F>::from_points(&(0..4u64).map(elem::<F>).collect::<Vec<_>>())
                .expect("distinct points");

        writes_every_entry::<F>("cauchy materialize_into", 30, |out| {
            cauchy.materialize_into(out)
        });
        writes_every_matrix_entry::<F>("cauchy materialize_into_matrix", 5, 6, |out| {
            cauchy.materialize_into_matrix(out)
        });
        {
            let row_stride = 6 * F::BYTES;
            let mut clean = vec![0u8; 5 * row_stride];
            cauchy.materialize_into_packed_rows(&mut clean, row_stride);
            let mut dirty = vec![0xA5u8; 5 * row_stride];
            cauchy.materialize_into_packed_rows(&mut dirty, row_stride);
            assert_eq!(dirty, clean, "cauchy materialize_into_packed_rows");
        }
        writes_every_entry::<F>("cauchy inverse_into_scratch", 9, |out| {
            square
                .inverse_into_scratch(out, &mut scratch)
                .expect("square matrix")
        });
        writes_every_matrix_entry::<F>("cauchy inverse_into_matrix_scratch", 3, 3, |out| {
            square
                .inverse_into_matrix_scratch(out, &mut scratch)
                .expect("square matrix")
        });
        writes_every_entry::<F>("cauchy_inverse_into_scratch", 9, |inverse| {
            structmat::cauchy_inverse_into_scratch(inverse, &x, &y, &mut scratch)
                .expect("disjoint point sets")
        });
        writes_every_entry_pair::<F>(
            "cauchy_inverse_coefficients_into_scratch",
            [9, 6],
            |inverse, fused| {
                cauchy_inverse_coefficients_into_scratch(inverse, fused, &x, &y, &z, &mut scratch)
                    .expect("extra columns avoid the row set")
            },
        );
        writes_every_entry_pair::<F>(
            "cauchy_row_combinations_into_scratch",
            [9, 6],
            |inverse, combinations| {
                cauchy_row_combinations_into_scratch(
                    inverse,
                    combinations,
                    &x,
                    &y,
                    &z,
                    &mut scratch,
                )
                .expect("extra rows avoid the column set")
            },
        );
        writes_every_entry::<F>("cauchy submatrix_inverse_into_scratch", 9, |inverse| {
            cauchy
                .submatrix_inverse_into_scratch(inverse, rows, cols, &mut scratch)
                .expect("distinct positions")
        });
        writes_every_entry_pair::<F>(
            "cauchy submatrix_row_combinations_into_scratch",
            [9, 6],
            |inverse, combinations| {
                cauchy
                    .submatrix_row_combinations_into_scratch(
                        inverse,
                        combinations,
                        rows,
                        cols,
                        extra_rows,
                        &mut scratch,
                    )
                    .expect("distinct positions")
            },
        );
        writes_every_entry_pair::<F>(
            "cauchy submatrix_column_coefficients_into_scratch",
            [9, 6],
            |inverse, coefficients| {
                cauchy
                    .submatrix_column_coefficients_into_scratch(
                        inverse,
                        coefficients,
                        rows,
                        cols,
                        extra_cols,
                        &mut scratch,
                    )
                    .expect("distinct positions")
            },
        );
        writes_every_entry::<F>("vandermonde materialize_into", 16, |out| {
            vandermonde.materialize_into(out)
        });
        writes_every_matrix_entry::<F>("vandermonde materialize_into_matrix", 4, 4, |out| {
            vandermonde.materialize_into_matrix(out)
        });
        writes_every_entry::<F>("vandermonde inverse_into", 16, |out| {
            vandermonde.inverse_into(out)
        });
        let mut v_scratch = vec![Elem::<F>::ZERO; vandermonde_scratch_len(4)];
        writes_every_entry::<F>("vandermonde inverse_into_scratch", 16, |out| {
            vandermonde.inverse_into_scratch(out, &mut v_scratch)
        });
        writes_every_matrix_entry::<F>("vandermonde inverse_into_matrix", 4, 4, |out| {
            vandermonde.inverse_into_matrix(out)
        });
    }
    check::<Gf8B>();
    check::<Mersenne31>();
}

/// A submatrix selection: base rows, base columns, extra rows, extra columns.
type Selection = (
    &'static [usize],
    &'static [usize],
    &'static [usize],
    &'static [usize],
);

/// Runs the three submatrix forms on `selection`, writing the inverse and
/// both fused outputs.
fn run_selection<F: FieldBuffer>(
    cauchy: &Cauchy<F>,
    (rows, cols, extra_rows, extra_cols): Selection,
    inverse: &mut [Elem<F>],
    combinations: &mut [Elem<F>],
    coefficients: &mut [Elem<F>],
    scratch: &mut [Elem<F>],
) {
    cauchy
        .submatrix_inverse_into_scratch(inverse, rows, cols, scratch)
        .expect("distinct positions");
    cauchy
        .submatrix_row_combinations_into_scratch(
            inverse,
            combinations,
            rows,
            cols,
            extra_rows,
            scratch,
        )
        .expect("distinct positions");
    cauchy
        .submatrix_column_coefficients_into_scratch(
            inverse,
            coefficients,
            rows,
            cols,
            extra_cols,
            scratch,
        )
        .expect("distinct positions");
}

/// One scratch buffer, sized for the largest selection and reused across
/// selections whose order and point sets change, serves every scratch form:
/// each result equals the one written through a fresh exact buffer, the
/// inverse inverts the raw entries it was built from, and the fused outputs
/// satisfy their defining equations against those raw entries.
#[test]
fn scratch_is_reused_across_changing_selections() {
    fn check<F: FieldBuffer>() {
        const MAX_K: usize = 5;
        let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(MAX_K)];
        let stain = |scratch: &mut [Elem<F>]| scratch.fill(elem::<F>(0x5A));
        let fresh = |k: usize| vec![Elem::<F>::ZERO; cauchy_scratch_len(k)];

        // The descriptor forms over a 5 × 6 scaled matrix.
        let cauchy = scaled_cauchy::<F>(&[1, 3, 5, 7, 9], &[2, 4, 6, 8, 10, 12], 11);
        let selections: &[Selection] = &[
            (&[4, 0, 2, 1, 3], &[5, 1, 3, 0, 2], &[1], &[4]),
            (&[3], &[2], &[0, 2, 4], &[1, 3]),
            (&[1, 4], &[3, 0], &[0, 2], &[5]),
            (&[2, 0, 4, 3], &[1, 5, 2, 4], &[], &[]),
            (&[], &[], &[1, 2], &[0, 3]),
        ];
        for &selection in selections {
            let (rows, cols, extra_rows, extra_cols) = selection;
            let k = rows.len();
            let mut inverse = vec![Elem::<F>::ZERO; k * k];
            let mut combinations = vec![Elem::<F>::ZERO; extra_rows.len() * k];
            let mut coefficients = vec![Elem::<F>::ZERO; extra_cols.len() * k];
            let mut expected_inverse = inverse.clone();
            let mut expected_combinations = combinations.clone();
            let mut expected_coefficients = coefficients.clone();
            stain(&mut scratch);
            run_selection(
                &cauchy,
                selection,
                &mut inverse,
                &mut combinations,
                &mut coefficients,
                &mut scratch,
            );
            run_selection(
                &cauchy,
                selection,
                &mut expected_inverse,
                &mut expected_combinations,
                &mut expected_coefficients,
                &mut fresh(k),
            );
            assert_eq!(inverse, expected_inverse, "rows {rows:?}, cols {cols:?}");
            assert_eq!(combinations, expected_combinations);
            assert_eq!(coefficients, expected_coefficients);
            assert_inverse_identity(&inverse, k, "G[I, J]⁻¹ · G[I, J]", |j, b| {
                cauchy.coefficient(rows[j], cols[b])
            });
        }

        // The slice-level cores over changing point sets drawn from one pool.
        let pool: Vec<Elem<F>> = (0..12u64).map(elem::<F>).collect();
        for k in 0..=MAX_K {
            let (x, y) = (&pool[..k], &pool[6..6 + k]);
            let (extra, extra_rows) = (&pool[k..6], &pool[6 + k..]);
            let mut inverse = vec![Elem::<F>::ZERO; k * k];
            let mut fused = vec![Elem::<F>::ZERO; extra.len() * k];
            let mut combinations = vec![Elem::<F>::ZERO; extra_rows.len() * k];
            stain(&mut scratch);
            structmat::cauchy_inverse_into_scratch(&mut inverse, x, y, &mut scratch)
                .expect("disjoint point sets");
            cauchy_inverse_coefficients_into_scratch(
                &mut inverse,
                &mut fused,
                x,
                y,
                extra,
                &mut scratch,
            )
            .expect("extra columns avoid the row set");
            cauchy_row_combinations_into_scratch(
                &mut inverse,
                &mut combinations,
                x,
                y,
                extra_rows,
                &mut scratch,
            )
            .expect("extra rows avoid the column set");
            assert_inverse_identity(&inverse, k, "C · C⁻¹", |i, col| x[i].sub(y[col]).inv());
            // The fused outputs against their defining equations, every
            // entry taken from the raw form `1/(x_i − y_j)`.
            assert_fused_columns(&inverse, &fused, x, y, extra, false);
            assert_row_combinations(&combinations, x, y, extra_rows);
        }
    }
    check::<Gf8B>();
    check::<Mersenne31>();
}

/// Checks `materialize_into`, `materialize_into_matrix`, and
/// `materialize_into_packed_rows` (compact and padded stride) against scalar
/// `coefficient(i, j)` and `fgf::ops::pack`.
fn assert_cauchy_materialize_matches<F: FieldBuffer>(cauchy: &Cauchy<F>, label: &str) {
    let (rows, cols) = (cauchy.rows(), cauchy.cols());
    let width = F::BYTES;
    let row_bytes = cols * width;

    let mut expected = Vec::with_capacity(rows * cols);
    for i in 0..rows {
        for j in 0..cols {
            expected.push(cauchy.coefficient(i, j));
        }
    }

    let mut slice = vec![Elem::<F>::ZERO; rows * cols];
    cauchy.materialize_into(&mut slice);
    assert_eq!(slice, expected, "{label}: materialize_into");

    let mut mat = Matrix::<F>::zeros(rows, cols).expect("matrix fits");
    cauchy.materialize_into_matrix(&mut mat);
    for i in 0..rows {
        for j in 0..cols {
            assert_eq!(
                mat.get(i, j),
                expected[i * cols + j],
                "{label}: materialize_into_matrix ({i},{j})"
            );
        }
    }

    let mut expected_row_bytes = vec![0u8; row_bytes];
    for extra_pad in [0usize, 7usize] {
        let row_stride = row_bytes + extra_pad;
        let mut packed = vec![0xA5u8; rows * row_stride];
        cauchy.materialize_into_packed_rows(&mut packed, row_stride);
        for i in 0..rows {
            let row = &packed[i * row_stride..(i + 1) * row_stride];
            fgf::ops::pack::<F>(&mut expected_row_bytes, &expected[i * cols..(i + 1) * cols]);
            assert_eq!(
                &row[..row_bytes],
                expected_row_bytes.as_slice(),
                "{label}: packed row {i} (pad={extra_pad})"
            );
            assert!(
                row[row_bytes..].iter().all(|&b| b == 0xA5),
                "{label}: tail padding modified on row {i} (pad={extra_pad})"
            );
        }
    }
}

/// Builds a Cauchy matrix with unscaled (`mode == 0`), all-non-unit
/// (`mode == 1`), or mixed unit/non-unit (`mode == 2`) multipliers.
fn cauchy_with_scale_mode<F: FieldBuffer>(rows: usize, cols: usize, mode: u8) -> Cauchy<F> {
    let base = Cauchy::<F>::indexed(rows, cols).expect("rows + cols within field order");
    if mode == 0 {
        return base;
    }
    let scales = |len: usize, offset: u128| -> Vec<Elem<F>> {
        (0..len)
            .map(|i| {
                if mode == 2 && i % 2 == 0 {
                    Elem::<F>::ONE
                } else {
                    Elem::<F>::from_index((i as u128 + offset) % (F::ORDER - 2) + 2)
                        .expect("nonzero non-unit multiplier")
                }
            })
            .collect()
    };
    base.with_scales(&scales(rows, 2), &scales(cols, 50))
        .expect("nonzero multipliers")
}

/// All three `Cauchy` materialization forms match scalar `coefficient(i, j)`
/// and `fgf::ops::pack` across elementwise and batched fields, rectangular
/// and empty shapes, unscaled/scaled/mixed multipliers, and padded strides.
#[test]
fn cauchy_materialize_forms_match_scalar_and_pack() {
    fn check<F: FieldBuffer>(name: &str) {
        let shapes = [
            (0usize, 0usize),
            (0, 4),
            (4, 0),
            (1, 1),
            (1, 4),
            (4, 1),
            (3, 5),
            (5, 3),
        ];
        for &(rows, cols) in &shapes {
            for mode in [0u8, 1, 2] {
                let cauchy = cauchy_with_scale_mode::<F>(rows, cols, mode);
                assert_cauchy_materialize_matches(
                    &cauchy,
                    &format!("{name} {rows}x{cols} m{mode}"),
                );
            }
        }
    }
    check::<Gf8B>("gf2_8");
    check::<Gf16>("gf16");
    check::<Mersenne31>("m31");
    check::<Goldilocks>("goldilocks");
}

#[test]
#[should_panic(expected = "cauchy materialize_into_packed_rows: row_stride")]
fn cauchy_materialize_into_packed_rows_rejects_short_stride() {
    let cauchy = Cauchy::<Mersenne31>::indexed(2, 3).unwrap();
    let row_stride = 3 * Mersenne31::BYTES - 1;
    let mut out = vec![0u8; 2 * row_stride];
    cauchy.materialize_into_packed_rows(&mut out, row_stride);
}

#[test]
#[should_panic(expected = "cauchy materialize_into_packed_rows: output")]
fn cauchy_materialize_into_packed_rows_rejects_short_output() {
    let cauchy = Cauchy::<Gf8B>::indexed(2, 3).unwrap();
    let row_stride = 5;
    let mut out = vec![0u8; 2 * row_stride - 1];
    cauchy.materialize_into_packed_rows(&mut out, row_stride);
}

#[test]
#[should_panic(expected = "cauchy materialize_into_packed_rows: output")]
fn cauchy_materialize_into_packed_rows_rejects_long_output() {
    let cauchy = Cauchy::<Mersenne31>::indexed(2, 3).unwrap();
    let row_stride = 3 * Mersenne31::BYTES + 4;
    let mut out = vec![0u8; 2 * row_stride + 1];
    cauchy.materialize_into_packed_rows(&mut out, row_stride);
}

#[test]
#[should_panic(expected = "cauchy materialize_into_packed_rows: rows * row_stride overflows usize")]
fn cauchy_materialize_into_packed_rows_rejects_overflow() {
    let cauchy = Cauchy::<Mersenne31>::indexed(2, 1).unwrap();
    let mut out = [];
    cauchy.materialize_into_packed_rows(&mut out, usize::MAX);
}

/// Scaled and mixed-unit-scale submatrix fused row combinations and column
/// coefficients match direct reconstruction across both `k == 1` and `k >= 2`
/// on elementwise and batched fields (including `Gf16` and `Goldilocks`).
#[test]
fn cauchy_submatrix_fused_scaled_and_mixed_k1_and_general() {
    fn check<F: FieldBuffer>() {
        for mode in [1u8, 2] {
            let cauchy = cauchy_with_scale_mode::<F>(5, 6, mode);
            // `k = 1` exercises both unit (index 0 in mode 2) and non-unit (index 1) extra scales.
            check_submatrix_row_combinations(&cauchy, &[2], &[4], &[0, 1, 2], (2, 0));
            check_submatrix_column_coefficients(&cauchy, &[2], &[4], &[0, 1, 4], (2, 0));
            // `k = 3` exercises the general path with both unit and non-unit extra scales.
            check_submatrix_row_combinations(&cauchy, &[3, 0, 4], &[5, 1, 2], &[0, 1, 2], (0, 1));
            check_submatrix_column_coefficients(
                &cauchy,
                &[3, 0, 4],
                &[5, 1, 2],
                &[0, 1, 3],
                (1, 1),
            );
        }
    }
    check::<Gf8B>();
    check::<Gf16>();
    check::<Mersenne31>();
    check::<Goldilocks>();
}
