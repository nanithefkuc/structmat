//! Structured matrices over every field family, against definitions written
//! out directly in the test: the matrices come from raw entries
//! (`1 / (x_i − y_j)` with its multipliers, `x_i^j`), never from a
//! `materialize` form, and an inverse passes when the naive product with its
//! matrix is the identity in both orders. Where `F` carries a byte form, the
//! closed form is also checked entry for entry against `gfm`'s `Ple`.
//!
//! The tiny fields GF(4), GF(5), GF(7), and GF(8) are enumerated
//! exhaustively: every square Cauchy matrix, every disjoint rectangular pair
//! up to the full field capacity, every generator orbit of `geometric`,
//! every colliding small construction, and every Vandermonde point set.
#![allow(clippy::needless_range_loop)]

use fgf::binary::{
    AES, Cantor, FanPaar2, FanPaar4, Normal, Polynomial, Rijndael16, Rijndael32, Rijndael64,
};
use fgf::extension::{Components, Extension, ExtensionSpec, Relation};
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, Field, FieldBuffer, FieldElem, FiniteField, HasGenerator};
use gfm::dense::{Matrix, Ple};
use structmat::{
    Cauchy, CollisionAxis, CollisionError, Vandermonde, cauchy_inverse_coefficients_into_scratch,
    cauchy_inverse_into_scratch, cauchy_row_combinations_into_scratch, cauchy_scratch_len,
};

type Gf8Aes = FiniteField<2, 8, Polynomial<AES>>;
type Gf8Normal = FiniteField<2, 8, Normal<AES, 0x20>>;
type Gf8Cantor = FiniteField<2, 8, Cantor<AES, 0x20>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
type Gf32 = FiniteField<2, 32, Extension<Rijndael32, 2>>;
type Gf64 = FiniteField<2, 64, Extension<Rijndael64, 2>>;
type Gf4 = FiniteField<2, 2, Polynomial<7>>;
type Gf5 = FiniteField<5, 1>;
type Gf7 = FiniteField<7, 1>;
type Gf8 = FiniteField<2, 3, Polynomial<0xB>>;

/// GF(2^2) and GF(2^4) under the Fan-Paar tower: `PackedPadded` storage, so
/// the rows implement `Field` without a byte form (`FieldBuffer`).
type ScalarGf4 = FiniteField<2, 2, Extension<FanPaar2, 2>>;
type ScalarGf16 = FiniteField<2, 4, Extension<FanPaar4, 2>>;

/// `GF(p^2)` as `GF(p)[t] / (t^2 − 7)` over Goldilocks: `7` is a quadratic
/// non-residue modulo `p = 2^64 − 2^32 + 1`, so the relation is irreducible.
/// Component storage concatenates two 8-byte limbs, 16 bytes per element.
struct GoldilocksSquare;
impl ExtensionSpec<2> for GoldilocksSquare {
    type Base = Goldilocks;
    type Storage = Components;
    const NAME: &'static str = "GF(p^2) over Goldilocks";
    const RELATION: Relation = Relation::from_coordinates(&[Goldilocks::ORDER as u64 - 7, 0]);
}
type GoldilocksSquareField = FiniteField<0xFFFF_FFFF_0000_0001, 2, Extension<GoldilocksSquare, 2>>;

/// A dense matrix as rows of elements.
type Dense<F> = Vec<Vec<Elem<F>>>;

/// Every element of a field small enough to enumerate, in presentation-index
/// order.
fn all_elements<F: Field>() -> Vec<Elem<F>> {
    (0..F::ORDER)
        .map(|i| Elem::<F>::from_index(i).expect("index below the field order"))
        .collect()
}

/// The field element whose little-endian encoding is `i`.
fn elem<F: FieldBuffer>(i: u64) -> Elem<F> {
    let bytes = i.to_le_bytes();
    F::decode(&bytes[..F::BYTES])
}

/// The element at presentation index `i`.
fn at<F: Field>(i: u128) -> Elem<F> {
    Elem::<F>::from_index(i).expect("index below the field order")
}

/// Every multiplier one.
fn unit_scales<F: Field>(n: usize) -> Vec<Elem<F>> {
    vec![Elem::<F>::ONE; n]
}

/// The Cauchy entry `r_i · s_j / (x_i − y_j)` from the definition.
fn cauchy_entry<F: Field>(x: Elem<F>, y: Elem<F>, r: Elem<F>, s: Elem<F>) -> Elem<F> {
    r.mul(s).mul(x.sub(y).inv())
}

/// The Cauchy matrix from raw entries, row-major as rows.
fn cauchy_matrix<F: Field>(x: &[Elem<F>], y: &[Elem<F>], r: &[Elem<F>], s: &[Elem<F>]) -> Dense<F> {
    x.iter()
        .zip(r)
        .map(|(&xi, &ri)| {
            y.iter()
                .zip(s)
                .map(|(&yj, &sj)| cauchy_entry(xi, yj, ri, sj))
                .collect()
        })
        .collect()
}

/// The Vandermonde matrix `x_i^j` from raw entries, each row built by
/// repeated multiplication on one.
fn vandermonde_matrix<F: Field>(points: &[Elem<F>]) -> Dense<F> {
    points
        .iter()
        .map(|&p| {
            let mut power = Elem::<F>::ONE;
            (0..points.len())
                .map(|_| {
                    let value = power;
                    power = power.mul(p);
                    value
                })
                .collect()
        })
        .collect()
}

/// The naive matrix product.
fn multiply<F: Field>(a: &Dense<F>, b: &Dense<F>) -> Dense<F> {
    assert_eq!(a.len(), b.len(), "conformable operands");
    a.iter()
        .map(|row| {
            (0..b[0].len())
                .map(|j| {
                    row.iter()
                        .zip(b)
                        .fold(Elem::<F>::ZERO, |acc, (&aij, brow)| {
                            acc.add(aij.mul(brow[j]))
                        })
                })
                .collect()
        })
        .collect()
}

/// The `n × n` identity.
fn identity<F: Field>(n: usize) -> Dense<F> {
    (0..n)
        .map(|i| {
            (0..n)
                .map(|j| {
                    if i == j {
                        Elem::<F>::ONE
                    } else {
                        Elem::<F>::ZERO
                    }
                })
                .collect()
        })
        .collect()
}

/// A row-major square slice as rows.
fn rows_of<F: Field>(flat: &[Elem<F>], n: usize) -> Dense<F> {
    if n == 0 {
        return vec![];
    }
    flat.chunks(n).map(<[Elem<F>]>::to_vec).collect()
}

/// A row-major `r × c` slice as a `gfm` matrix.
fn matrix_of<F: FieldBuffer>(flat: &[Elem<F>], r: usize, c: usize) -> Matrix<F> {
    let mut out = Matrix::<F>::zeros(r, c).expect("matrix fits");
    for (position, &value) in flat.iter().enumerate() {
        out.set(position / c, position % c, value);
    }
    out
}

/// The inverse of the square scaled Cauchy matrix on `(x, y)`, row-major, as
/// the descriptor's slice form writes it.
fn cauchy_inverse<F: Field>(
    x: &[Elem<F>],
    y: &[Elem<F>],
    r: &[Elem<F>],
    s: &[Elem<F>],
) -> Vec<Elem<F>> {
    let k = x.len();
    let cauchy = Cauchy::<F>::from_points(x, y)
        .expect("disjoint point sets")
        .with_scales(r, s)
        .expect("nonzero multipliers");
    let mut inverse = vec![Elem::<F>::ZERO; k * k];
    let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(k)];
    cauchy
        .inverse_into_scratch(&mut inverse, &mut scratch)
        .expect("a square Cauchy matrix inverts");
    inverse
}

/// The inverse of the Vandermonde matrix on `points`, row-major, as the
/// slice form writes it.
fn vandermonde_inverse<F: FieldBuffer>(points: &[Elem<F>]) -> Vec<Elem<F>> {
    let n = points.len();
    let vandermonde = Vandermonde::<F>::from_points(points).expect("distinct points");
    let mut inverse = vec![Elem::<F>::ZERO; n * n];
    vandermonde.inverse_into(&mut inverse);
    inverse
}

/// A scaled square Cauchy matrix on disjoint points: the descriptor's
/// coefficient and materialize forms agree with the raw entries, and the
/// closed-form inverse is a two-sided inverse of the raw matrix.
fn check_cauchy<F: Field>(x: &[Elem<F>], y: &[Elem<F>], r: &[Elem<F>], s: &[Elem<F>]) {
    let k = x.len();
    assert_eq!(y.len(), k, "square");
    let a = cauchy_matrix(x, y, r, s);
    let cauchy = Cauchy::<F>::from_points(x, y)
        .expect("disjoint point sets")
        .with_scales(r, s)
        .expect("nonzero multipliers");
    let mut materialized = vec![Elem::<F>::ZERO; k * k];
    cauchy.materialize_into(&mut materialized);
    assert_eq!(
        rows_of(&materialized, k),
        a,
        "materialize matches the entries"
    );
    for i in 0..k {
        for j in 0..k {
            assert_eq!(cauchy.coefficient(i, j), a[i][j], "coefficient ({i}, {j})");
        }
    }

    let inverse = cauchy_inverse(x, y, r, s);
    let inverse = rows_of(&inverse, k);
    assert_eq!(
        multiply(&a, &inverse),
        identity(k),
        "C · C⁻¹ over {}",
        F::NAME
    );
    assert_eq!(
        multiply(&inverse, &a),
        identity(k),
        "C⁻¹ · C over {}",
        F::NAME
    );
}

/// The closed-form Cauchy inverse agrees entry for entry with the general
/// elimination inverse of the raw matrix.
fn check_cauchy_elimination<F: FieldBuffer>(
    x: &[Elem<F>],
    y: &[Elem<F>],
    r: &[Elem<F>],
    s: &[Elem<F>],
) {
    let k = x.len();
    let a = matrix_of(&cauchy_matrix(x, y, r, s).concat(), k, k);
    let mut expected = Matrix::<F>::zeros(k, k).expect("square matrix");
    Ple::decompose(a)
        .inverse_into(&mut expected)
        .expect("a Cauchy matrix is nonsingular");
    let inverse = cauchy_inverse(x, y, r, s);
    for position in 0..k * k {
        assert_eq!(
            inverse[position],
            expected.get(position / k, position % k),
            "closed form vs elimination at {position}"
        );
    }
}

/// A Vandermonde matrix on distinct points: the coefficient form agrees
/// with the raw entries and the closed-form inverse is a two-sided inverse.
fn check_vandermonde<F: FieldBuffer>(points: &[Elem<F>]) {
    let n = points.len();
    let v = vandermonde_matrix(points);
    let vandermonde = Vandermonde::<F>::from_points(points).expect("distinct points");
    let mut materialized = vec![Elem::<F>::ZERO; n * n];
    vandermonde.materialize_into(&mut materialized);
    assert_eq!(rows_of(&materialized, n), v, "materialize matches x_i^j");
    for i in 0..n {
        for j in 0..n {
            assert_eq!(vandermonde.coefficient(i, j), v[i][j]);
        }
    }
    let inverse = vandermonde_inverse(points);
    let inverse = rows_of(&inverse, n);
    assert_eq!(multiply(&v, &inverse), identity(n), "V · V⁻¹");
    assert_eq!(multiply(&inverse, &v), identity(n), "V⁻¹ · V");
}

/// The closed-form Vandermonde inverse agrees entry for entry with the
/// general elimination inverse of the raw matrix.
fn check_vandermonde_elimination<F: FieldBuffer>(points: &[Elem<F>]) {
    let n = points.len();
    let v = matrix_of(&vandermonde_matrix(points).concat(), n, n);
    let mut expected = Matrix::<F>::zeros(n, n).expect("square matrix");
    Ple::decompose(v)
        .inverse_into(&mut expected)
        .expect("a Vandermonde matrix on distinct points is nonsingular");
    let inverse = vandermonde_inverse(points);
    for position in 0..n * n {
        assert_eq!(
            inverse[position],
            expected.get(position / n, position % n),
            "closed form vs elimination at {position}"
        );
    }
}

/// A generator of the multiplicative group, found by enumeration: full
/// order, meaning `g^(q−1) = 1` and `g^((q−1)/ℓ) ≠ 1` for every prime `ℓ`
/// dividing `q − 1`.
fn find_generator<F: Field>(order_minus_one_prime_factors: &[u128]) -> Elem<F> {
    let order = F::ORDER - 1;
    (1..F::ORDER)
        .map(|i| at::<F>(i))
        .find(|&g| {
            g.pow(order).is_one()
                && order_minus_one_prime_factors
                    .iter()
                    .all(|&prime| !g.pow(order / prime).is_one())
        })
        .expect("a finite field multiplicative group is cyclic")
}

// ---------------------------------------------------------------------------
// Binary fields
// ---------------------------------------------------------------------------

/// The AES polynomial basis and the two ordered bases (Normal and Cantor)
/// over it: every Cauchy policy and the Vandermonde inverse, against raw
/// entries and the elimination oracle.
#[test]
fn binary_bases_invert() {
    fn check<F: FieldBuffer>(g: Elem<F>) {
        for k in [1usize, 2, 3, 5] {
            check_cauchy::<F>(
                Cauchy::<F>::indexed(k, k).unwrap().row_points(),
                Cauchy::<F>::indexed(k, k).unwrap().col_points(),
                &unit_scales(k),
                &unit_scales(k),
            );
            let geometric = Cauchy::<F>::geometric(k, k, g).expect("generator has full order");
            check_cauchy::<F>(
                geometric.row_points(),
                geometric.col_points(),
                &unit_scales(k),
                &unit_scales(k),
            );
            check_cauchy_elimination::<F>(
                geometric.row_points(),
                geometric.col_points(),
                &unit_scales(k),
                &unit_scales(k),
            );
        }
        // Scattered byte-coded points with nonzero multipliers.
        let x: Vec<_> = [1u64, 7, 42, 200, 0x5A]
            .iter()
            .map(|&i| elem::<F>(i))
            .collect();
        let y: Vec<_> = [3u64, 9, 100, 255, 0x11]
            .iter()
            .map(|&i| elem::<F>(i))
            .collect();
        let r: Vec<_> = [2u64, 3, 5, 17, 0x21]
            .iter()
            .map(|&i| elem::<F>(i))
            .collect();
        let s: Vec<_> = [11u64, 13, 0x40, 0x7F, 29]
            .iter()
            .map(|&i| elem::<F>(i))
            .collect();
        check_cauchy::<F>(&x, &y, &r, &s);
        check_cauchy_elimination::<F>(&x, &y, &r, &s);
        check_vandermonde::<F>(&x);
        check_vandermonde_elimination::<F>(&x);
    }
    check::<Gf8Aes>(Elem::<Gf8Aes>::GENERATOR);
    check::<Gf8Normal>(find_generator::<Gf8Normal>(&[3, 5, 17]));
    check::<Gf8Cantor>(find_generator::<Gf8Cantor>(&[3, 5, 17]));
}

/// The wide binary towers GF(2^16), GF(2^32), and GF(2^64).
#[test]
fn wide_binary_fields_invert() {
    fn check<F: FieldBuffer>(g: Elem<F>) {
        for k in [1usize, 2, 5, 8] {
            let indexed = Cauchy::<F>::indexed(k, k).unwrap();
            check_cauchy::<F>(
                indexed.row_points(),
                indexed.col_points(),
                &unit_scales(k),
                &unit_scales(k),
            );
            check_cauchy_elimination::<F>(
                indexed.row_points(),
                indexed.col_points(),
                &unit_scales(k),
                &unit_scales(k),
            );
            let geometric = Cauchy::<F>::geometric(k, k, g).expect("generator has full order");
            check_cauchy::<F>(
                geometric.row_points(),
                geometric.col_points(),
                &unit_scales(k),
                &unit_scales(k),
            );
        }
        let x: Vec<_> = (1..=6u64).map(elem::<F>).collect();
        let y: Vec<_> = (11..=16u64).map(elem::<F>).collect();
        let r: Vec<_> = (100..=105u64).map(elem::<F>).collect();
        let s: Vec<_> = (200..=205u64).map(elem::<F>).collect();
        check_cauchy::<F>(&x, &y, &r, &s);
        check_cauchy_elimination::<F>(&x, &y, &r, &s);
        check_vandermonde::<F>(&x);
        check_vandermonde_elimination::<F>(&x);
    }
    check::<Gf16>(Elem::<Gf16>::GENERATOR);
    check::<Gf32>(Elem::<Gf32>::GENERATOR);
    check::<Gf64>(Elem::<Gf64>::GENERATOR);
}

// ---------------------------------------------------------------------------
// Prime fields and the wide extension
// ---------------------------------------------------------------------------

/// `Mersenne31` and `Goldilocks`: subtraction differs from addition here,
/// so the raw entries `1/(x − y)` with negative representatives pin the
/// sign convention through both inverse orders and the elimination oracle.
#[test]
fn prime_fields_invert() {
    fn check<F: FieldBuffer + HasGenerator>(modulus: u64) {
        for k in [1usize, 2, 5, 17] {
            let indexed = Cauchy::<F>::indexed(k, k).unwrap();
            check_cauchy::<F>(
                indexed.row_points(),
                indexed.col_points(),
                &unit_scales(k),
                &unit_scales(k),
            );
            check_cauchy_elimination::<F>(
                indexed.row_points(),
                indexed.col_points(),
                &unit_scales(k),
                &unit_scales(k),
            );
        }
        let x: Vec<_> = [5u64, modulus - 1, 123_456, modulus - 2_147, 3]
            .iter()
            .map(|&i| elem::<F>(i))
            .collect();
        let y: Vec<_> = [7u64, 987_654, modulus - 9, modulus - 2, modulus - 1_000]
            .iter()
            .map(|&i| elem::<F>(i))
            .collect();
        let r: Vec<_> = [2u64, modulus - 1, 5, modulus - 3, 7]
            .iter()
            .map(|&i| elem::<F>(i))
            .collect();
        let s: Vec<_> = [11u64, 13, modulus - 5, 17, modulus - 2]
            .iter()
            .map(|&i| elem::<F>(i))
            .collect();
        check_cauchy::<F>(&x, &y, &r, &s);
        check_cauchy_elimination::<F>(&x, &y, &r, &s);
        let geometric = Cauchy::<F>::geometric(4, 4, Elem::<F>::GENERATOR).unwrap();
        check_cauchy::<F>(
            geometric.row_points(),
            geometric.col_points(),
            &unit_scales(4),
            &unit_scales(4),
        );
        check_vandermonde::<F>(&x);
        check_vandermonde_elimination::<F>(&x);
    }
    check::<Mersenne31>(2_147_483_647);
    check::<Goldilocks>(0xFFFF_FFFF_0000_0001);
}

/// A `BYTES > 8` extension field: GF(p²) over Goldilocks keeps two limbs per
/// element, so every slice reads the component layout.
#[test]
fn goldilocks_square_extension_inverts() {
    assert_eq!(GoldilocksSquareField::BYTES, 16);
    // `1 + 3t`, a generator of the multiplicative group of order p² − 1.
    let g = Elem::<GoldilocksSquareField>::from_raw([1, 3]);
    for k in [1usize, 2, 3, 5] {
        let indexed = Cauchy::<GoldilocksSquareField>::indexed(k, k).unwrap();
        let unit = unit_scales::<GoldilocksSquareField>(k);
        check_cauchy(indexed.row_points(), indexed.col_points(), &unit, &unit);
        check_cauchy_elimination(indexed.row_points(), indexed.col_points(), &unit, &unit);
        let geometric = Cauchy::geometric(k, k, g).expect("generator has full order");
        check_cauchy(geometric.row_points(), geometric.col_points(), &unit, &unit);
    }
    // Component points: the base elements `a`, the indeterminate `t`, their
    // negatives, and mixed limbs.
    let point = |re: u64, im: u64| Elem::<GoldilocksSquareField>::from_raw([re, im]);
    let t = point(0, 1);
    let x = [
        point(5, 0),
        t,
        point(1, 1),
        point(0, 7),
        point(0xFFFF_FFFF_0000_0000, 3),
    ];
    let y = [
        point(9, 0),
        point(0, 0xFFFF_FFFF_0000_0000),
        point(2, 0xFFFF_FFFF_0000_0002),
        point(7, 7),
        point(3, 0),
    ];
    let r = [
        point(2, 0),
        point(0, 3),
        point(1, 1),
        point(0xFFFF_FFFF_0000_0005, 0),
        point(4, 9),
    ];
    let s = [
        point(11, 0),
        point(1, 1),
        point(0, 5),
        point(13, 2),
        point(6, 6),
    ];
    check_cauchy(&x, &y, &r, &s);
    check_cauchy_elimination(&x, &y, &r, &s);
    check_vandermonde(&x);
    check_vandermonde_elimination(&x);

    // Collisions carry positions, in components as in any field.
    let collision =
        Cauchy::<GoldilocksSquareField>::from_points(&x[..3], &[point(2, 1), t]).unwrap_err();
    assert_eq!(
        collision,
        CollisionError {
            first_axis: CollisionAxis::Row,
            first_index: 1,
            second_axis: CollisionAxis::Col,
            second_index: 1,
        }
    );
    assert_eq!(
        Vandermonde::<GoldilocksSquareField>::from_points(&[point(1, 1), t, point(1, 1)])
            .unwrap_err(),
        CollisionError {
            first_axis: CollisionAxis::Point,
            first_index: 0,
            second_axis: CollisionAxis::Point,
            second_index: 2,
        }
    );
}

// ---------------------------------------------------------------------------
// Scalar-only fields
// ---------------------------------------------------------------------------

/// Fields without a byte form reach every `F: Field` form: the `Cauchy`
/// constructors, coefficients, materialize, inverse, and the slice-level
/// cores, plus the `Vandermonde` constructors and materialize.
#[test]
fn scalar_only_fields_invert() {
    fn check<F: Field>(primes: &[u128]) {
        let g = find_generator::<F>(primes);
        for k in 1..=(F::ORDER / 2) as usize {
            let indexed = Cauchy::<F>::indexed(k, k).expect("within the field order");
            let unit = unit_scales::<F>(k);
            check_cauchy(indexed.row_points(), indexed.col_points(), &unit, &unit);
        }
        // A generator's orbit stops one short of the field order.
        for k in 1..=((F::ORDER - 1) / 2) as usize {
            let unit = unit_scales::<F>(k);
            let geometric = Cauchy::<F>::geometric(k, k, g).expect("generator has full order");
            check_cauchy(geometric.row_points(), geometric.col_points(), &unit, &unit);
        }
        let k = 3.min((F::ORDER / 2) as usize);
        let points: Vec<_> = (0..2 * k as u128).map(|i| at::<F>(i)).collect();
        let (x, y) = (&points[..k], &points[k..]);
        // Presentation indices `1..` name nonzero elements.
        let scale = |i: usize| at::<F>((i % (F::ORDER as usize - 1) + 1) as u128);
        let r: Vec<_> = (0..k).map(scale).collect();
        let s: Vec<_> = (0..k).map(|i| scale(k + i)).collect();
        check_cauchy(x, y, &r, &s);

        // The slice-level cores on the same points. Extra columns avoid
        // `x`, extra rows avoid `y`; each output is checked against the raw
        // entries alone.
        let elements = all_elements::<F>();
        let a = cauchy_matrix(x, y, &unit_scales(k), &unit_scales(k));
        let mut inverse = vec![Elem::<F>::ZERO; k * k];
        let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(k)];
        cauchy_inverse_into_scratch::<F>(&mut inverse, x, y, &mut scratch).expect("disjoint sets");
        assert_eq!(
            rows_of(&inverse, k),
            rows_of(&cauchy_inverse(x, y, &unit_scales(k), &unit_scales(k)), k)
        );

        let z: Vec<_> = elements
            .iter()
            .copied()
            .filter(|value| !x.contains(value))
            .collect();
        let mut fused = vec![Elem::<F>::ZERO; z.len() * k];
        cauchy_inverse_coefficients_into_scratch::<F>(
            &mut inverse,
            &mut fused,
            x,
            y,
            &z,
            &mut scratch,
        )
        .expect("extra columns avoid the row set");
        let w: Vec<_> = elements
            .iter()
            .copied()
            .filter(|value| !y.contains(value))
            .collect();
        let mut combinations = vec![Elem::<F>::ZERO; w.len() * k];
        cauchy_row_combinations_into_scratch::<F>(
            &mut inverse,
            &mut combinations,
            x,
            y,
            &w,
            &mut scratch,
        )
        .expect("extra rows avoid the column set");
        for (position, &z) in z.iter().enumerate() {
            for row in 0..k {
                let solved = (0..k).fold(Elem::<F>::ZERO, |acc, i| {
                    acc.add(a[row][i].mul(fused[position * k + i]))
                });
                assert_eq!(solved, x[row].sub(z).inv(), "A · (A⁻¹ c(z)) = c(z)");
            }
        }
        for (position, &z) in w.iter().enumerate() {
            for col in 0..k {
                let extended = (0..k).fold(Elem::<F>::ZERO, |acc, i| {
                    acc.add(combinations[position * k + i].mul(a[i][col]))
                });
                assert_eq!(extended, z.sub(y[col]).inv(), "w · A = C[z, J]");
            }
        }

        // Vandermonde forms reachable without a byte form.
        let vandermonde = Vandermonde::<F>::from_points(&points[..2 * k]).expect("distinct points");
        let mut materialized = vec![Elem::<F>::ZERO; 4 * k * k];
        vandermonde.materialize_into(&mut materialized);
        assert_eq!(
            rows_of(&materialized, 2 * k),
            vandermonde_matrix(&points[..2 * k])
        );
        assert_eq!(vandermonde.points(), &points[..2 * k]);
    }
    check::<ScalarGf4>(&[3]);
    check::<ScalarGf16>(&[3, 5]);
}

// ---------------------------------------------------------------------------
// Exhaustive tiny fields
// ---------------------------------------------------------------------------

/// Every ordered `k`-tuple of distinct elements of `pool`.
fn tuples<F: Field>(pool: &[Elem<F>], k: usize) -> Vec<Vec<Elem<F>>> {
    if k == 0 {
        return vec![vec![]];
    }
    let mut out = Vec::new();
    for (position, &head) in pool.iter().enumerate() {
        let rest: Vec<_> = pool
            .iter()
            .enumerate()
            .filter(|&(i, _)| i != position)
            .map(|(_, &value)| value)
            .collect();
        for mut tail in tuples(&rest, k - 1) {
            tail.insert(0, head);
            out.push(tail);
        }
    }
    out
}

/// Every unordered subset of `pool` of size `n`, in pool order: the point
/// sets of the Vandermonde enumerations.
fn subsets<T: Copy>(pool: &[T], n: usize) -> Vec<Vec<T>> {
    if n == 0 {
        return vec![vec![]];
    }
    let mut out = Vec::new();
    for (position, &head) in pool.iter().enumerate() {
        for mut tail in subsets(&pool[position + 1..], n - 1) {
            tail.insert(0, head);
            out.push(tail);
        }
    }
    out
}

/// The multiplicative order of a nonzero element, by walking its powers.
fn multiplicative_order<F: Field>(g: Elem<F>) -> u128 {
    let mut power = Elem::<F>::ONE;
    for order in 1..=F::ORDER {
        power = power.mul(g);
        if power.is_one() {
            return order;
        }
    }
    unreachable!("a nonzero element of a finite field has an order")
}

/// The axis-and-index of exponent `e` in a geometric construction of `k` rows
/// and `m` columns.
fn geometric_axis(e: usize, k: usize) -> (CollisionAxis, usize) {
    if e < k {
        (CollisionAxis::Row, e)
    } else {
        (CollisionAxis::Col, e - k)
    }
}

/// The exhaustive sweep of one tiny field.
///
/// * Every square Cauchy matrix: every ordered pair of disjoint `(X, Y)` of
///   equal size, inverted and checked both ways against raw entries and the
///   elimination oracle, with unit and with nonzero positional multipliers.
/// * Every disjoint rectangular `(X, Y)` with `k + m ≤ q`: the construction
///   succeeds and `materialize` writes the raw entries.
/// * Every small `(X, Y)` with at most two points per set. Each set is
///   internally distinct by construction, so every collision here is a
///   point shared across the two axes: the construction fails exactly when
///   a point repeats, and the error names two distinct positions, earlier
///   scan order first, that hold that point.
/// * Every nonzero generator and every `(k, m)`: `geometric` succeeds
///   exactly when the orbit is long enough, and its matrix is the raw
///   Cauchy entries of the powers.
/// * The fused column solve and row combinations on every square core and
///   every admissible extra point.
/// * Every Vandermonde point set, and the singular-minor witnesses: pinned
///   concrete minors over nonzero points, so the singular case is asserted
///   exactly, not through a boolean a trivial zero row could satisfy.
fn exhaustive_tiny_field<F: FieldBuffer>() {
    let elements = all_elements::<F>();
    let q = elements.len();
    let mut square_cases = 0usize;
    for size in 0..=q / 2 {
        for x in tuples(&elements, size) {
            let rest: Vec<_> = elements
                .iter()
                .copied()
                .filter(|value| !x.contains(value))
                .collect();
            let unit = unit_scales::<F>(size);
            for y in tuples(&rest, size) {
                square_cases += 1;
                check_cauchy(&x, &y, &unit, &unit);
                // The raw-entry identity runs on every case; the `Ple`
                // elimination oracle is redundant with it, so it samples
                // every fourth case in enumeration order to keep the
                // exhaustive sweep fast.
                if square_cases.is_multiple_of(4) {
                    check_cauchy_elimination(&x, &y, &unit, &unit);
                }
                // Positional multipliers, each forced nonzero, invert by the
                // diagonal identity `G⁻¹[j][i] = C⁻¹[j][i] / (s_j · r_i)`.
                let scale = |source: &[Elem<F>]| -> Vec<Elem<F>> {
                    source
                        .iter()
                        .map(|&value| {
                            let candidate = value.mul(value).add(value).add(Elem::<F>::ONE);
                            if candidate.is_zero() {
                                Elem::<F>::ONE
                            } else {
                                candidate
                            }
                        })
                        .collect()
                };
                let (r, s) = (scale(&x), scale(&y));
                let plain = cauchy_inverse(&x, &y, &unit, &unit);
                let scaled = cauchy_inverse(&x, &y, &r, &s);
                for j in 0..size {
                    for i in 0..size {
                        let want = plain[j * size + i].mul(s[j].mul(r[i]).inv());
                        assert_eq!(scaled[j * size + i], want, "scaled inverse at ({j}, {i})");
                    }
                }
                check_fused_cores(&x, &y, &elements);
            }
        }
    }
    assert!(square_cases > 0);

    // Rectangular pairs up to the full field capacity.
    let mut rectangular_cases = 0usize;
    for k in 0..=q {
        for x in tuples(&elements, k) {
            let rest: Vec<_> = elements
                .iter()
                .copied()
                .filter(|value| !x.contains(value))
                .collect();
            for m in 0..=q - k {
                for y in tuples(&rest, m) {
                    rectangular_cases += 1;
                    let cauchy = Cauchy::<F>::from_points(&x, &y).expect("disjoint sets");
                    let mut materialized = vec![Elem::<F>::ZERO; k * m];
                    cauchy.materialize_into(&mut materialized);
                    let expected = cauchy_matrix(&x, &y, &unit_scales(k), &unit_scales(m)).concat();
                    assert_eq!(materialized, expected);
                }
            }
        }
    }

    // The count of ordered disjoint pairs: each set is an ordered selection
    // from the elements the other set left.
    let falling = |n: usize, r: usize| -> usize { (0..r).fold(1, |acc, i| acc * (n - i)) };
    let expected_cases: usize = (0..=q)
        .flat_map(|k| (0..=q - k).map(move |m| falling(q, k) * falling(q - k, m)))
        .sum();
    assert_eq!(rectangular_cases, expected_cases);

    // Colliding constructions, two points per set at most.
    let small: Vec<_> = tuples(&elements, 2)
        .into_iter()
        .chain(tuples(&elements, 1))
        .chain([vec![]])
        .collect();
    for x in &small {
        for y in &small {
            let tagged: Vec<(Elem<F>, CollisionAxis, usize)> = x
                .iter()
                .enumerate()
                .map(|(i, &value)| (value, CollisionAxis::Row, i))
                .chain(
                    y.iter()
                        .enumerate()
                        .map(|(j, &value)| (value, CollisionAxis::Col, j)),
                )
                .collect();
            let collides =
                (0..tagged.len()).any(|a| tagged[a + 1..].iter().any(|t| t.0 == tagged[a].0));
            match Cauchy::<F>::from_points(x, y) {
                Ok(cauchy) => {
                    assert!(!collides, "a colliding construction must fail");
                    assert_eq!((cauchy.rows(), cauchy.cols()), (x.len(), y.len()));
                }
                Err(error) => {
                    assert!(collides, "a disjoint construction must succeed");
                    let point = |axis: CollisionAxis, index: usize| match axis {
                        CollisionAxis::Row => x[index],
                        CollisionAxis::Col => y[index],
                        CollisionAxis::Point => {
                            unreachable!("a construction reports no extra point")
                        }
                    };
                    assert_eq!(
                        point(error.first_axis, error.first_index),
                        point(error.second_axis, error.second_index),
                        "the reported positions hold one point"
                    );
                    let scan = |axis: CollisionAxis, index: usize| match axis {
                        CollisionAxis::Row => index,
                        CollisionAxis::Col => x.len() + index,
                        CollisionAxis::Point => {
                            unreachable!("a construction reports no extra point")
                        }
                    };
                    assert!(
                        scan(error.first_axis, error.first_index)
                            < scan(error.second_axis, error.second_index)
                    );
                }
            }
        }
    }

    // Every generator orbit.
    for &g in &elements[1..] {
        let order = multiplicative_order(g);
        for k in 0..=q {
            for m in 0..=q {
                let want = (k as u128 + m as u128 <= order).then(|| {
                    let power = |e: u128| g.pow(e);
                    let x: Vec<_> = (0..k as u128).map(power).collect();
                    let y: Vec<_> = (k as u128..k as u128 + m as u128).map(power).collect();
                    (x, y)
                });
                match (Cauchy::<F>::geometric(k, m, g), want) {
                    (Ok(cauchy), Some((x, y))) => {
                        assert_eq!(cauchy.row_points(), x.as_slice());
                        assert_eq!(cauchy.col_points(), y.as_slice());
                    }
                    (Err(error), None) => {
                        let e = usize::try_from(order).expect("a tiny field order fits usize");
                        assert_eq!(
                            (error.first_axis, error.first_index),
                            geometric_axis(0, k),
                            "g = {g:?}, k = {k}, m = {m}"
                        );
                        assert_eq!(
                            (error.second_axis, error.second_index),
                            geometric_axis(e, k),
                            "g = {g:?}, k = {k}, m = {m}"
                        );
                    }
                    (result, _) => {
                        panic!("geometric({k}, {m}, {g:?}) disagreed with the orbit: {result:?}")
                    }
                }
            }
        }
    }

    // Every Vandermonde point set.
    for n in 0..=q {
        for points in subsets(&elements, n) {
            check_vandermonde(&points);
            check_vandermonde_elimination(&points);
        }
    }

    // The concrete singular-minor witnesses, pinned exactly and with every
    // entry nonzero. Over an odd characteristic the points `1` and `−1`
    // share the columns `x⁰` and `x²`, since `x² = 1` at both; in every
    // field two distinct nonzero points share the columns `x⁰` and
    // `x^{q−1}`, since every nonzero element's `(q−1)`-st power is one.
    // The point `0` contributes only the trivial zero row when `x⁰` is not
    // a selected column, so neither witness uses it.
    let full = elements.clone();
    let v = vandermonde_matrix(&full);
    if F::ORDER % 2 == 1 {
        let one = full
            .iter()
            .position(|p| p.is_one())
            .expect("one is an element");
        let minus_one = full
            .iter()
            .position(|p| *p == at::<F>(F::ORDER - 1))
            .expect("−1 is an element");
        let mut minor = Matrix::<F>::zeros(2, 2).expect("square minor");
        minor.set(0, 0, v[one][0]);
        minor.set(0, 1, v[one][2]);
        minor.set(1, 0, v[minus_one][0]);
        minor.set(1, 1, v[minus_one][2]);
        assert_eq!(minor.get(0, 0), minor.get(1, 0), "x⁰ = 1 at 1 and −1");
        assert_eq!(minor.get(0, 1), minor.get(1, 1), "x² = 1 at 1 and −1");
        assert!(
            Ple::decompose(minor).rank() < 2,
            "the rows 1 and −1 over the columns x⁰ and x² must be singular over {}",
            F::NAME
        );
    }
    let nonzero: Vec<usize> = (0..q).filter(|&i| !elements[i].is_zero()).collect();
    let mut minor = Matrix::<F>::zeros(2, 2).expect("square minor");
    minor.set(0, 0, v[nonzero[0]][0]);
    minor.set(0, 1, v[nonzero[0]][q - 1]);
    minor.set(1, 0, v[nonzero[1]][0]);
    minor.set(1, 1, v[nonzero[1]][q - 1]);
    assert_eq!(minor.get(0, 0), minor.get(1, 0), "x⁰ = 1 at both points");
    assert_eq!(
        minor.get(0, 1),
        minor.get(1, 1),
        "a^(q−1) = b^(q−1) = 1 at distinct nonzero a and b"
    );
    assert!(
        Ple::decompose(minor).rank() < 2,
        "two distinct nonzero points over the columns x⁰ and x^(q−1) must be singular over {}",
        F::NAME
    );

    // The exhaustive sweep agrees: some square minor with no zero row —
    // the row of the point `0` over columns without `x⁰` is the only
    // trivially singular shape — is singular too.
    let mut found_singular_minor = false;
    let column_indices: Vec<usize> = (0..q).collect();
    for size in 2..=q {
        for rows in subsets(&full, size) {
            for cols in subsets(&column_indices, size) {
                if rows.contains(&Elem::<F>::ZERO) && !cols.contains(&0) {
                    continue; // the trivial zero row of the point 0
                }
                let mut minor = Matrix::<F>::zeros(size, size).expect("square minor");
                for (a, row_point) in rows.iter().enumerate() {
                    for (b, col) in cols.iter().enumerate() {
                        let i = full
                            .iter()
                            .position(|p| p == row_point)
                            .expect("a point of the set");
                        let j = *col;
                        minor.set(a, b, v[i][j]);
                    }
                }
                if Ple::decompose(minor).rank() < size {
                    found_singular_minor = true;
                }
            }
        }
    }
    assert!(
        found_singular_minor,
        "a raw Vandermonde block has a non-trivial singular minor over {}",
        F::NAME
    );
}

/// The fused cores on a square core `(x, y)`: for every point `z` outside
/// `x`, the column solve satisfies `A · w = c(z)` with `c(z)_i = 1/(x_i − z)`
/// built from raw entries; for every `z` outside `y`, the row combination
/// satisfies `w · A = C[z, J]`.
fn check_fused_cores<F: Field>(x: &[Elem<F>], y: &[Elem<F>], elements: &[Elem<F>]) {
    let k = x.len();
    let a = cauchy_matrix(x, y, &unit_scales(k), &unit_scales(k));
    let mut inverse = vec![Elem::<F>::ZERO; k * k];
    let mut scratch = vec![Elem::<F>::ZERO; cauchy_scratch_len(k)];

    let extra_columns: Vec<_> = elements
        .iter()
        .copied()
        .filter(|z| !x.contains(z))
        .collect();
    let mut fused = vec![Elem::<F>::ZERO; extra_columns.len() * k];
    cauchy_inverse_coefficients_into_scratch::<F>(
        &mut inverse,
        &mut fused,
        x,
        y,
        &extra_columns,
        &mut scratch,
    )
    .expect("extra columns avoid the row set");
    assert_eq!(
        rows_of(&inverse, k),
        rows_of(&cauchy_inverse(x, y, &unit_scales(k), &unit_scales(k)), k)
    );
    for (position, &z) in extra_columns.iter().enumerate() {
        for row in 0..k {
            let solved = (0..k).fold(Elem::<F>::ZERO, |acc, i| {
                acc.add(a[row][i].mul(fused[position * k + i]))
            });
            assert_eq!(solved, x[row].sub(z).inv(), "A · w = c(z)");
        }
    }

    let extra_rows: Vec<_> = elements
        .iter()
        .copied()
        .filter(|z| !y.contains(z))
        .collect();
    let mut combinations = vec![Elem::<F>::ZERO; extra_rows.len() * k];
    cauchy_row_combinations_into_scratch::<F>(
        &mut inverse,
        &mut combinations,
        x,
        y,
        &extra_rows,
        &mut scratch,
    )
    .expect("extra rows avoid the column set");
    for (position, &z) in extra_rows.iter().enumerate() {
        for col in 0..k {
            let extended = (0..k).fold(Elem::<F>::ZERO, |acc, i| {
                acc.add(combinations[position * k + i].mul(a[i][col]))
            });
            assert_eq!(extended, z.sub(y[col]).inv(), "w · A = C[z, J]");
        }
    }
}

#[test]
fn exhaustive_gf4() {
    exhaustive_tiny_field::<Gf4>();
}

#[test]
fn exhaustive_gf5() {
    exhaustive_tiny_field::<Gf5>();
}

#[test]
fn exhaustive_gf7() {
    exhaustive_tiny_field::<Gf7>();
}

#[test]
fn exhaustive_gf8() {
    exhaustive_tiny_field::<Gf8>();
}
