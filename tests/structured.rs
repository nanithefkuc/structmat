//! Structured matrices against their acceptance: batch inversion versus
//! elementwise `inv` on every field (zero included), Cauchy round-trips and
//! the closed form against `Ple::inverse` under both index-set policies,
//! `is_mds` by exhaustive minors, and the Vandermonde singular-submatrix trap.

#![allow(clippy::needless_range_loop)]

mod common;

use common::noise;
use fgf::binary::{
    AES, FanPaar8 as FanPaar8Spec, FanPaar16 as FanPaar16Spec, FanPaar32 as FanPaar32Spec,
    FanPaar64 as FanPaar64Spec, Polynomial, Rijndael16, Rijndael32, Rijndael64,
};
use fgf::extension::Extension;
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};
use gfm::dense::{Matrix, Ple};
use structmat::{
    Cauchy, StructureError, Vandermonde, batch_invert, cauchy_inverse_coefficients_into_scratch,
    cauchy_scratch_len,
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

/// `n` elements read from deterministic noise, with a few forced to zero so
/// the zero path is exercised.
fn elems<F: FieldBuffer>(n: usize, seed: u64) -> Vec<Elem<F>> {
    let bytes = noise(n * F::BYTES, seed);
    let mut v: Vec<Elem<F>> = (0..n)
        .map(|i| F::decode(&bytes[i * F::BYTES..(i + 1) * F::BYTES]))
        .collect();
    // Force a scatter of zeros.
    for i in (0..n).step_by(5) {
        v[i] = Elem::<F>::ZERO;
    }
    v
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
            let want = if i == j {
                Elem::<F>::ONE
            } else {
                Elem::<F>::ZERO
            };
            assert_eq!(m[i][j], want, "identity mismatch at ({i},{j})");
        }
    }
}

fn check_batch_invert<F: FieldBuffer>(seed: u64) {
    for n in [0usize, 1, 2, 7, 16, 33, 64] {
        let values = elems::<F>(n, seed ^ (n as u64));
        let mut got = values.clone();
        batch_invert::<F>(&mut got);
        for (i, (&v, &g)) in values.iter().zip(&got).enumerate() {
            assert_eq!(g, v.inv(), "batch_invert[{i}] disagrees with inv() (n={n})");
        }
    }
}

#[test]
fn batch_invert_matches_elementwise_every_field() {
    check_batch_invert::<Gf8B>(0x1000);
    check_batch_invert::<Gf16>(0x2000);
    check_batch_invert::<Gf32>(0x3000);
    check_batch_invert::<Gf64>(0x4000);
    check_batch_invert::<FanPaar8>(0x5000);
    check_batch_invert::<FanPaar16>(0x6000);
    check_batch_invert::<FanPaar32>(0x7000);
    check_batch_invert::<FanPaar64>(0x8000);
}

#[test]
fn batch_invert_handles_the_zero_element() {
    // inv(0) == 0 (I3): a zero in the buffer must not collapse the product.
    let mut v = [
        Gf8B::decode(&[0]),
        Gf8B::decode(&[5]),
        Gf8B::decode(&[0]),
        Gf8B::decode(&[9]),
    ];
    let expect: Vec<_> = v.iter().map(|e| e.inv()).collect();
    batch_invert::<Gf8B>(&mut v);
    assert_eq!(v.to_vec(), expect);
    assert_eq!(v[0], Elem::<Gf8B>::ZERO);
}

/// Materializes a square Cauchy, checks `C·C⁻¹ == I` by independent multiply,
/// and checks the closed form agrees entry-for-entry with `Ple::inverse`.
fn check_cauchy_square<F: FieldBuffer>(cauchy: &Cauchy<F>) {
    let k = cauchy.rows();
    assert_eq!(cauchy.cols(), k);
    let mut c = Matrix::<F>::zeros(k, k).unwrap();
    cauchy.materialize_into(&mut c);
    let mut cinv = Matrix::<F>::zeros(k, k).unwrap();
    cauchy.inverse_into(&mut cinv);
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
}

#[test]
fn cauchy_from_points_arbitrary() {
    // The pool policy: arbitrary disjoint sets. Use a scattered selection.
    let row: Vec<_> = [1u64, 7, 42, 200]
        .iter()
        .map(|&i| elem::<Gf8B>(i))
        .collect();
    let col: Vec<_> = [3u64, 9, 100, 255]
        .iter()
        .map(|&i| elem::<Gf8B>(i))
        .collect();
    let cauchy = Cauchy::<Gf8B>::from_points(&row, &col).unwrap();
    check_cauchy_square(&cauchy);
}

/// The wire convention for binary fields: a coefficient is exactly
/// `(x_i + y_j)⁻¹`, because subtraction is addition there. Char-2 consumers
/// read these bytes; a refactor that changed the output would be a format
/// break, so the exact value is pinned.
#[test]
fn cauchy_binary_coefficients_pin_char2_convention() {
    let row: Vec<_> = [1u64, 7, 42].iter().map(|&i| elem::<Gf8B>(i)).collect();
    let col: Vec<_> = [3u64, 9, 100].iter().map(|&i| elem::<Gf8B>(i)).collect();
    let cauchy = Cauchy::<Gf8B>::from_points(&row, &col).unwrap();
    for i in 0..cauchy.rows() {
        for j in 0..cauchy.cols() {
            assert_eq!(
                cauchy.coeff(i, j),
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
    let row: Vec<_> = [5u64, 70_000, 123]
        .iter()
        .map(|&i| elem::<Mersenne31>(i))
        .collect();
    let col: Vec<_> = [9u64, 654_321, 7]
        .iter()
        .map(|&i| elem::<Mersenne31>(i))
        .collect();
    let extra: Vec<_> = [17u64, 2_147_483_646]
        .iter()
        .map(|&i| elem::<Mersenne31>(i))
        .collect();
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
    );

    for (z_pos, &z) in extra.iter().enumerate() {
        for inverse_row in 0..k {
            let expected = (0..k).fold(Elem::<Mersenne31>::ZERO, |acc, i| {
                acc.add(inverse[inverse_row * k + i].mul(row[i].sub(z).inv()))
            });
            assert_eq!(fused[z_pos * k + inverse_row], expected);
            let addition_form = (0..k).fold(Elem::<Mersenne31>::ZERO, |acc, i| {
                acc.add(inverse[inverse_row * k + i].mul(row[i].add(z).inv()))
            });
            assert_ne!(
                fused[z_pos * k + inverse_row],
                addition_form,
                "subtraction form must differ from the characteristic-two form"
            );
        }
    }
}

/// Builds a scaled Cauchy from raw integer encodings, runs the square checks
/// of [`check_cauchy_square`] (independent-multiply identity and the
/// `Ple::inverse` differential), and pins the coefficient formula
/// `r_i · s_j / (x_i − y_j)` entry for entry.
fn check_scaled_cauchy<F: FieldBuffer>(row: &[u64], col: &[u64], rs: &[u64], cs: &[u64]) {
    let row: Vec<_> = row.iter().map(|&i| elem::<F>(i)).collect();
    let col: Vec<_> = col.iter().map(|&i| elem::<F>(i)).collect();
    let row_scales: Vec<_> = rs.iter().map(|&i| elem::<F>(i)).collect();
    let col_scales: Vec<_> = cs.iter().map(|&i| elem::<F>(i)).collect();
    let scaled =
        Cauchy::<F>::from_points_scaled(&row, &col, &row_scales, &col_scales).expect("valid");
    check_cauchy_square(&scaled);
    for i in 0..scaled.rows() {
        for j in 0..scaled.cols() {
            let want = row_scales[i]
                .mul(col_scales[j])
                .mul(row[i].sub(col[j]).inv());
            assert_eq!(
                scaled.coeff(i, j),
                want,
                "scaled coefficient ({i},{j}) must be r_i · s_j / (x_i − y_j)"
            );
        }
    }
}

/// Scaled Cauchy: multipliers are diagonal factors, so the scaled matrix
/// round-trips over a binary and two prime fields, each checked against
/// `Ple::inverse` through [`check_cauchy_square`].
#[test]
fn cauchy_scaled_round_trips() {
    let row: Vec<_> = [1u64, 7, 42].iter().map(|&i| elem::<Gf8B>(i)).collect();
    let col: Vec<_> = [3u64, 9, 100].iter().map(|&i| elem::<Gf8B>(i)).collect();
    let row_scales: Vec<_> = [2u64, 3, 5].iter().map(|&i| elem::<Gf8B>(i)).collect();
    let col_scales: Vec<_> = [11u64, 13, 17].iter().map(|&i| elem::<Gf8B>(i)).collect();
    let scaled = Cauchy::<Gf8B>::from_points_scaled(&row, &col, &row_scales, &col_scales).unwrap();
    check_cauchy_square(&scaled);
    for i in 0..scaled.rows() {
        for j in 0..scaled.cols() {
            let want = row_scales[i]
                .mul(col_scales[j])
                .mul(row[i].sub(col[j]).inv());
            assert_eq!(scaled.coeff(i, j), want, "scaled coefficient ({i},{j})");
        }
    }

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

/// Scaled construction rejects multiplier slices that do not match their
/// point sets, and zero multipliers, with the specific variant.
#[test]
fn cauchy_scaled_rejects_bad_scales() {
    let row: Vec<_> = [1u64, 2, 3].iter().map(|&i| elem::<Gf8B>(i)).collect();
    let col: Vec<_> = [4u64, 5].iter().map(|&i| elem::<Gf8B>(i)).collect();
    let two: Vec<_> = [elem::<Gf8B>(2), elem::<Gf8B>(2), elem::<Gf8B>(2)].to_vec();
    let col_two: Vec<_> = [elem::<Gf8B>(2), elem::<Gf8B>(2)].to_vec();
    let zero = elem::<Gf8B>(0);

    // Row-multiplier length mismatch: 3 points, 2 multipliers.
    assert_eq!(
        Cauchy::<Gf8B>::from_points_scaled(&row, &col, &two[..2], &col_two).unwrap_err(),
        StructureError::LengthMismatch {
            expected: 3,
            found: 2
        }
    );
    // Column-multiplier length mismatch: 2 points, 3 multipliers.
    let col_three: Vec<_> = [elem::<Gf8B>(2), elem::<Gf8B>(2), elem::<Gf8B>(2)].to_vec();
    assert_eq!(
        Cauchy::<Gf8B>::from_points_scaled(&row, &col, &two, &col_three).unwrap_err(),
        StructureError::LengthMismatch {
            expected: 2,
            found: 3
        }
    );
    // Zero row multiplier at index 1.
    let bad_row: Vec<_> = [two[0], zero, two[2]].to_vec();
    assert_eq!(
        Cauchy::<Gf8B>::from_points_scaled(&row, &col, &bad_row, &col_two).unwrap_err(),
        StructureError::ZeroRowScale { index: 1 }
    );
    // Zero column multiplier at index 0.
    let bad_col: Vec<_> = [zero, two[0]].to_vec();
    assert_eq!(
        Cauchy::<Gf8B>::from_points_scaled(&row, &col, &two, &bad_col).unwrap_err(),
        StructureError::ZeroColumnScale { index: 0 }
    );

    // The Display strings name the offense.
    let mismatch = StructureError::LengthMismatch {
        expected: 3,
        found: 2,
    };
    assert!(
        mismatch
            .to_string()
            .contains("2 entries where 3 were required"),
        "length mismatch message: {mismatch}"
    );
    let zero_row = StructureError::ZeroRowScale { index: 1 };
    assert!(
        zero_row.to_string().contains("row scale at index 1"),
        "zero row scale message: {zero_row}"
    );
    let zero_col = StructureError::ZeroColumnScale { index: 0 };
    assert!(
        zero_col.to_string().contains("column scale at index 0"),
        "zero column scale message: {zero_col}"
    );
}

/// The unscaled constructors carry every multiplier at one, so they are the
/// plain Cauchy matrix.
#[test]
fn cauchy_unscaled_constructors_carry_unit_scales() {
    let indexed = Cauchy::<Gf8B>::indexed(3, 4).unwrap();
    assert!(indexed.row_scales().iter().all(|s| s.is_one()));
    assert!(indexed.col_scales().iter().all(|s| s.is_one()));
    let g = Elem::<Gf8B>::GENERATOR;
    let geometric = Cauchy::<Gf8B>::geometric(2, 2, g).unwrap();
    assert!(geometric.row_scales().iter().all(|s| s.is_one()));
    assert!(geometric.col_scales().iter().all(|s| s.is_one()));
    let from_points =
        Cauchy::<Gf8B>::from_points(&[elem::<Gf8B>(1), elem::<Gf8B>(2)], &[elem::<Gf8B>(3)])
            .unwrap();
    assert_eq!(from_points.row_scales(), &[Elem::<Gf8B>::ONE; 2]);
    assert_eq!(from_points.col_scales(), &[Elem::<Gf8B>::ONE]);
}

#[test]
fn cauchy_fused_extra_coefficients_match_multiply() {
    let row: Vec<_> = [1u64, 7, 42].iter().map(|&i| elem::<Gf8B>(i)).collect();
    let col: Vec<_> = [3u64, 9, 100].iter().map(|&i| elem::<Gf8B>(i)).collect();
    let extra: Vec<_> = [17u64, 33].iter().map(|&i| elem::<Gf8B>(i)).collect();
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
    );

    for (z_pos, &z) in extra.iter().enumerate() {
        for inverse_row in 0..k {
            let expected = (0..k).fold(Elem::<Gf8B>::ZERO, |acc, i| {
                acc.add(inverse[inverse_row * k + i].mul(row[i].sub(z).inv()))
            });
            assert_eq!(fused[z_pos * k + inverse_row], expected);
        }
    }
}

#[test]
fn cauchy_is_mds_matches_reference() {
    // Every valid Cauchy is MDS; `is_mds` returns true across these sizes.
    for k in 1..=5usize {
        for m in 1..=5usize {
            assert!(
                Cauchy::<Gf8B>::indexed(k, m).unwrap().is_mds(),
                "indexed Cauchy {k}x{m} should be MDS"
            );
        }
    }
    // The geometric policy is MDS too.
    let g = Elem::<Gf8B>::GENERATOR;
    assert!(Cauchy::<Gf8B>::geometric(4, 4, g).unwrap().is_mds());
    // Prime fields and nonzero multipliers change no minor's rank.
    for k in 1..=4usize {
        for m in 1..=4usize {
            assert!(
                Cauchy::<Mersenne31>::indexed(k, m).unwrap().is_mds(),
                "indexed Cauchy {k}x{m} over Mersenne31 should be MDS"
            );
        }
    }
    let row: Vec<_> = [5u64, 70_000, 123]
        .iter()
        .map(|&i| elem::<Mersenne31>(i))
        .collect();
    let col: Vec<_> = [9u64, 654_321, 7]
        .iter()
        .map(|&i| elem::<Mersenne31>(i))
        .collect();
    let row_scales: Vec<_> = [2u64, 3, 5]
        .iter()
        .map(|&i| elem::<Mersenne31>(i))
        .collect();
    let col_scales: Vec<_> = [11u64, 13, 17]
        .iter()
        .map(|&i| elem::<Mersenne31>(i))
        .collect();
    let scaled =
        Cauchy::<Mersenne31>::from_points_scaled(&row, &col, &row_scales, &col_scales).unwrap();
    assert!(scaled.is_mds(), "scaled Cauchy should be MDS");
}

#[test]
fn cauchy_rejects_bad_construction() {
    // Capacity: too many points for the field.
    assert_eq!(
        Cauchy::<Gf8B>::indexed(200, 200).unwrap_err(),
        StructureError::Capacity {
            requested: 400,
            order: 256
        }
    );
    // Collision: overlapping sets.
    let row = [elem::<Gf8B>(1), elem::<Gf8B>(2)];
    let col = [elem::<Gf8B>(2), elem::<Gf8B>(3)];
    assert!(matches!(
        Cauchy::<Gf8B>::from_points(&row, &col),
        Err(StructureError::Collision { .. })
    ));
}

#[test]
fn vandermonde_round_trips() {
    for n in [1usize, 2, 5, 16, 40] {
        let points: Vec<_> = (0..n as u64).map(elem::<Gf8B>).collect();
        let v = Vandermonde::<Gf8B>::from_points(&points).unwrap();
        let mut vm = Matrix::<Gf8B>::zeros(n, n).unwrap();
        v.materialize_into(&mut vm);
        let mut vinv = Matrix::<Gf8B>::zeros(n, n).unwrap();
        v.inverse_into(&mut vinv);
        assert_identity::<Gf8B>(&naive_mul(&vm, &vinv), n);
        assert_identity::<Gf8B>(&naive_mul(&vinv, &vm), n);
    }
    // Prime fields, where subtraction is not addition: the master/quotient
    // algebra must use (x − x_m) exactly.
    for n in [1usize, 2, 5, 12, 40] {
        let points: Vec<_> = (0..n as u64).map(elem::<Mersenne31>).collect();
        let v = Vandermonde::<Mersenne31>::from_points(&points).unwrap();
        let mut vm = Matrix::<Mersenne31>::zeros(n, n).unwrap();
        v.materialize_into(&mut vm);
        let mut vinv = Matrix::<Mersenne31>::zeros(n, n).unwrap();
        v.inverse_into(&mut vinv);
        assert_identity::<Mersenne31>(&naive_mul(&vm, &vinv), n);
        assert_identity::<Mersenne31>(&naive_mul(&vinv, &vm), n);
    }
    let points: Vec<_> = (0..8u64).map(elem::<Goldilocks>).collect();
    let v = Vandermonde::<Goldilocks>::from_points(&points).unwrap();
    let mut vm = Matrix::<Goldilocks>::zeros(8, 8).unwrap();
    v.materialize_into(&mut vm);
    let mut vinv = Matrix::<Goldilocks>::zeros(8, 8).unwrap();
    v.inverse_into(&mut vinv);
    assert_identity::<Goldilocks>(&naive_mul(&vm, &vinv), 8);
    assert_identity::<Goldilocks>(&naive_mul(&vinv, &vm), 8);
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

/// Materializes the Vandermonde on `{0..n}`, inverts it both ways, and
/// compares the closed form against `Ple::inverse` entry for entry.
fn check_vandermonde_inverse_ple<F: FieldBuffer>(n: usize) {
    let points: Vec<_> = (0..n as u64).map(elem::<F>).collect();
    let v = Vandermonde::<F>::from_points(&points).unwrap();
    let mut vm = Matrix::<F>::zeros(n, n).unwrap();
    v.materialize_into(&mut vm);
    let mut vinv = Matrix::<F>::zeros(n, n).unwrap();
    v.inverse_into(&mut vinv);
    let ple = Ple::decompose(vm.clone());
    let mut ple_inv = Matrix::<F>::zeros(n, n).unwrap();
    ple.inverse_into(&mut ple_inv).unwrap();
    for i in 0..n {
        for j in 0..n {
            assert_eq!(vinv.get(i, j), ple_inv.get(i, j), "({i},{j}) n={n}");
        }
    }
}

/// The documented trap: a *submatrix* of a Vandermonde matrix need not be
/// nonsingular, so "Vandermonde RS" is not MDS for every erasure pattern.
/// This exhibits a concrete singular square submatrix, backing the `# Warning`
/// on [`Vandermonde`].
#[test]
fn singular_submatrix_exists() {
    let n = 7usize;
    let points: Vec<_> = (0..n as u64).map(elem::<Gf8B>).collect();
    let v = Vandermonde::<Gf8B>::from_points(&points).unwrap();
    // Search every square submatrix (row subset × column subset) for one that
    // is rank-deficient.
    let mut found = None;
    'search: for r in 2..=n {
        for rows in combinations(n, r) {
            for cols in combinations(n, r) {
                let mut minor = Matrix::<Gf8B>::zeros(r, r).unwrap();
                for (a, &ri) in rows.iter().enumerate() {
                    for (b, &cj) in cols.iter().enumerate() {
                        minor.set(a, b, v.coeff(ri, cj));
                    }
                }
                if Ple::decompose(minor).rank() < r {
                    found = Some((rows.clone(), cols.clone()));
                    break 'search;
                }
            }
        }
    }
    assert!(
        found.is_some(),
        "expected a singular Vandermonde submatrix to exist"
    );
}

#[test]
fn structure_error_display_names_the_offense() {
    let capacity = StructureError::Capacity {
        requested: 300,
        order: 256,
    };
    assert!(
        capacity
            .to_string()
            .contains("300 distinct points over a field of 256"),
        "capacity message: {}",
        capacity
    );
    let collision = StructureError::Collision { value: 0xAB };
    assert!(
        collision
            .to_string()
            .contains("point 0xab is repeated or not disjoint"),
        "collision message: {}",
        collision
    );
}

#[cfg(feature = "std")]
#[test]
fn structure_error_implements_std_error() {
    let capacity = StructureError::Capacity {
        requested: 300,
        order: 256,
    };
    let collision = StructureError::Collision { value: 0xAB };
    let _: &dyn std::error::Error = &capacity;
    let _: &dyn std::error::Error = &collision;
}

#[test]
fn vandermonde_rejects_bad_construction() {
    // Capacity: more points than the field holds.
    let many: Vec<_> = (0..257u64).map(elem::<Gf8B>).collect();
    assert!(matches!(
        Vandermonde::<Gf8B>::from_points(&many),
        Err(StructureError::Capacity { .. })
    ));
    // Collision: a repeated evaluation point.
    let points = [elem::<Gf8B>(5), elem::<Gf8B>(9), elem::<Gf8B>(5)];
    assert!(matches!(
        Vandermonde::<Gf8B>::from_points(&points),
        Err(StructureError::Collision { .. })
    ));
}

#[test]
fn vandermonde_empty_is_trivially_invertible() {
    let v = Vandermonde::<Gf8B>::from_points(&[]).unwrap();
    assert_eq!(v.order(), 0);
    assert!(v.points().is_empty());
    let mut out = Matrix::<Gf8B>::zeros(0, 0).unwrap();
    v.materialize_into(&mut out);
    v.inverse_into(&mut out);
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn vandermonde_coeff_rejects_out_of_bounds() {
    let v = Vandermonde::<Gf8B>::from_points(&[elem::<Gf8B>(1)]).unwrap();
    let _ = v.coeff(0, 1);
}

#[test]
#[should_panic(expected = "vandermonde output shape mismatch")]
fn vandermonde_materialize_requires_matching_shape() {
    let v = Vandermonde::<Gf8B>::from_points(&[elem::<Gf8B>(1), elem::<Gf8B>(2)]).unwrap();
    let mut out = Matrix::<Gf8B>::zeros(2, 3).unwrap();
    v.materialize_into(&mut out);
}

#[test]
#[should_panic(expected = "vandermonde inverse output shape mismatch")]
fn vandermonde_inverse_requires_matching_shape() {
    let v = Vandermonde::<Gf8B>::from_points(&[elem::<Gf8B>(1), elem::<Gf8B>(2)]).unwrap();
    let mut out = Matrix::<Gf8B>::zeros(3, 3).unwrap();
    v.inverse_into(&mut out);
}

#[test]
fn cauchy_geometric_rejects_degenerate_generator() {
    // g = 1: every power is one, so the two sets collide at once.
    let one = Elem::<Gf8B>::ONE;
    assert!(matches!(
        Cauchy::<Gf8B>::geometric(2, 2, one),
        Err(StructureError::Collision { .. })
    ));
    // Capacity fires before any power is drawn.
    assert!(matches!(
        Cauchy::<Gf8B>::geometric(200, 200, one),
        Err(StructureError::Capacity { .. })
    ));
}

#[test]
fn cauchy_exposes_its_index_sets() {
    let cauchy = Cauchy::<Gf8B>::indexed(3, 4).unwrap();
    assert_eq!(cauchy.rows(), 3);
    assert_eq!(cauchy.cols(), 4);
    assert_eq!(
        cauchy.row_vars(),
        &[elem::<Gf8B>(0), elem::<Gf8B>(1), elem::<Gf8B>(2)]
    );
    assert_eq!(
        cauchy.col_vars(),
        &[
            elem::<Gf8B>(3),
            elem::<Gf8B>(4),
            elem::<Gf8B>(5),
            elem::<Gf8B>(6)
        ]
    );
}

#[test]
#[should_panic(expected = "index out of bounds")]
fn cauchy_coeff_rejects_out_of_bounds() {
    let cauchy = Cauchy::<Gf8B>::indexed(2, 2).unwrap();
    let _ = cauchy.coeff(2, 0);
}

#[test]
#[should_panic(expected = "cauchy output shape mismatch")]
fn cauchy_materialize_requires_matching_shape() {
    let cauchy = Cauchy::<Gf8B>::indexed(3, 4).unwrap();
    let mut out = Matrix::<Gf8B>::zeros(3, 3).unwrap();
    cauchy.materialize_into(&mut out);
}

#[test]
#[should_panic(expected = "cauchy inverse requires a square matrix")]
fn cauchy_inverse_requires_a_square_matrix() {
    let cauchy = Cauchy::<Gf8B>::indexed(3, 4).unwrap();
    let mut out = Matrix::<Gf8B>::zeros(3, 3).unwrap();
    cauchy.inverse_into(&mut out);
}

#[test]
#[should_panic(expected = "cauchy inverse output shape mismatch")]
fn cauchy_inverse_requires_matching_output() {
    let cauchy = Cauchy::<Gf8B>::indexed(3, 3).unwrap();
    let mut out = Matrix::<Gf8B>::zeros(2, 2).unwrap();
    cauchy.inverse_into(&mut out);
}

#[test]
fn debug_reports_shape_without_the_point_sets() {
    let cauchy = Cauchy::<Gf8B>::indexed(3, 5).unwrap();
    let cauchy_debug = format!("{cauchy:?}");
    assert!(cauchy_debug.contains("Cauchy"), "{cauchy_debug}");
    let v = Vandermonde::<Gf8B>::from_points(&[elem::<Gf8B>(1), elem::<Gf8B>(2)]).unwrap();
    let vandermonde_debug = format!("{v:?}");
    assert!(
        vandermonde_debug.contains("Vandermonde"),
        "{vandermonde_debug}"
    );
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
