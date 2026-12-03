//! Frozen characteristic-two wire fixtures for the Cauchy constructions.
//!
//! Every byte below is a wire value a peer regenerates from an identifier
//! (the row and column index sets), so the generator behind each construction
//! is a format: changing a coefficient byte is a format break, not a refactor.
//! The fixtures pin GF(2^8) under the AES polynomial `0x11B` with generator
//! `0x03`, where a coefficient is `(x_i + y_j)⁻¹`. The expected bytes were
//! derived independently of this crate, by hand from the GF(2^8) AES
//! arithmetic definition alone (`0x11B`, generator `0x03`: integer
//! carry-less multiplication and inversion), then cross-checked against
//! srs's Cauchy conventions, so each byte agrees with both sources.
use fgf::FieldBuffer;
use fgf::binary::{AES, Polynomial};
use fgf::{Elem, FiniteField};

use gfm::dense::Matrix;
use structmat::{Cauchy, cauchy_scratch_len};

/// GF(2^8) under the AES polynomial `0x11B`: the wire field.
type Gf8B = FiniteField<2, 8, Polynomial<AES>>;

/// The multiplicative generator the geometric progression steps by.
const GENERATOR: u8 = 0x03;

/// The little-endian byte encoding of `i`.
fn byte(i: u64) -> Elem<Gf8B> {
    Gf8B::decode(&i.to_le_bytes()[..Gf8B::BYTES])
}

/// The wire bytes of a `rows × cols` coefficient matrix, row-major.
fn coefficients(cauchy: &Cauchy<Gf8B>) -> Vec<u8> {
    let mut out = Vec::with_capacity(cauchy.rows() * cauchy.cols());
    for i in 0..cauchy.rows() {
        for j in 0..cauchy.cols() {
            let mut lane = [0u8; 1];
            Gf8B::encode(&mut lane, cauchy.coefficient(i, j));
            out.push(lane[0]);
        }
    }
    out
}

/// The wire bytes of `C⁻¹` for a square Cauchy, row-major, as written by
/// [`Cauchy::inverse_into_matrix_scratch`].
fn inverse(cauchy: &Cauchy<Gf8B>) -> Vec<u8> {
    let k = cauchy.rows();
    let mut out = Matrix::<Gf8B>::zeros(k, k).unwrap();
    let mut scratch = vec![Elem::<Gf8B>::ZERO; cauchy_scratch_len(k)];
    cauchy
        .inverse_into_matrix_scratch(&mut out, &mut scratch)
        .expect("the wire sets are valid");
    (0..k).flat_map(|r| out.row(r).iter().copied()).collect()
}

#[test]
fn wire_field_is_aes_with_generator_three() {
    // The fixtures below only mean something over this field and this
    // generator; pin both before pinning any byte.
    assert_eq!(AES, 0x11B);
    assert_eq!(Elem::<Gf8B>::GENERATOR.to_raw(), GENERATOR);
    assert_eq!(byte(0x53).mul(byte(0xCA)), byte(0x01));
    assert_eq!(byte(0x57).mul(byte(0x83)), byte(0xC1));
}

#[test]
fn indexed_coefficients_are_frozen() {
    // `X = {0, 1, 2, 3}`, `Y = {4, 5, 6}`: the contiguous assignment a
    // systematic encoder regenerates from `(k, m)` alone.
    let cauchy = Cauchy::<Gf8B>::indexed(4, 3).unwrap();
    assert_eq!(
        coefficients(&cauchy),
        [
            0xCB, 0x52, 0x7B, // 1 / (0 + y)
            0x52, 0xCB, 0xD1, // 1 / (1 + y)
            0x7B, 0xD1, 0xCB, // 1 / (2 + y)
            0xD1, 0x7B, 0x52, // 1 / (3 + y)
        ]
    );
}

#[test]
fn indexed_inverse_is_frozen() {
    let cauchy = Cauchy::<Gf8B>::indexed(3, 3).unwrap();
    assert_eq!(
        coefficients(&cauchy),
        [0xF6, 0xCB, 0x52, 0x8D, 0x52, 0xCB, 0x01, 0x7B, 0xD1]
    );
    assert_eq!(
        inverse(&cauchy),
        [0x6B, 0xBB, 0x01, 0x19, 0xCF, 0x14, 0x6C, 0x6C, 0x12]
    );

    // `X = {0..4}`, `Y = {4..8}`: the inverse is a symmetric Toeplitz-like
    // pattern, `0x63` on the diagonal and `0x31` on the anti-diagonal.
    let cauchy = Cauchy::<Gf8B>::indexed(4, 4).unwrap();
    assert_eq!(
        inverse(&cauchy),
        [
            0x63, 0x7C, 0x42, 0x31, //
            0x7C, 0x63, 0x31, 0x42, //
            0x42, 0x31, 0x63, 0x7C, //
            0x31, 0x42, 0x7C, 0x63,
        ]
    );
}

#[test]
fn geometric_coefficients_are_frozen() {
    // `X = {g⁰..g³}`, `Y = {g⁴..g⁶}` for `g = 0x03`: the progression
    // `1, 3, 5, 0F, 11, 33, 55`, the assignment behind the "good Cauchy"
    // systematic encoder.
    let g = byte(u64::from(GENERATOR));
    let cauchy = Cauchy::<Gf8B>::geometric(4, 3, g).unwrap();
    assert_eq!(
        coefficients(&cauchy),
        [
            0x74, 0x92, 0x4C, //
            0xAA, 0x2C, 0x87, //
            0x99, 0x66, 0xED, //
            0xEE, 0x77, 0x22,
        ]
    );
    // The same construction must come out of the canonical generator.
    let canonical = Cauchy::<Gf8B>::geometric(4, 3, Elem::<Gf8B>::GENERATOR).unwrap();
    assert_eq!(coefficients(&canonical), coefficients(&cauchy));
}

#[test]
fn geometric_inverse_is_frozen() {
    let g = byte(u64::from(GENERATOR));
    let cauchy = Cauchy::<Gf8B>::geometric(3, 3, g).unwrap();
    assert_eq!(
        coefficients(&cauchy),
        [0xE5, 0x74, 0x92, 0xB0, 0xAA, 0x2C, 0x29, 0x99, 0x66]
    );
    assert_eq!(
        inverse(&cauchy),
        [0xFB, 0x17, 0x2A, 0x9A, 0xEF, 0x39, 0x2F, 0xB5, 0x3A]
    );
}

#[test]
fn from_points_coefficients_are_frozen() {
    // The arbitrary-set policy: `X = {0x01, 0x07, 0x2A}`, `Y = {0x03, 0x09, 0x64}`.
    let row = [byte(0x01), byte(0x07), byte(0x2A)];
    let col = [byte(0x03), byte(0x09), byte(0x64)];
    let cauchy = Cauchy::<Gf8B>::from_points(&row, &col).unwrap();
    assert_eq!(
        coefficients(&cauchy),
        [0x8D, 0xE8, 0xA6, 0xCB, 0xE5, 0xD3, 0x0A, 0xF1, 0xE9]
    );
    assert_eq!(
        inverse(&cauchy),
        [0x62, 0xE2, 0xCA, 0x4E, 0xB9, 0xBB, 0x13, 0x10, 0x47]
    );
}

#[test]
fn materialized_rows_match_the_wire_bytes() {
    // The packed row layout `gfm` writes is the same byte stream as the
    // elementwise encoding, so a peer reading a materialized row sees the
    // frozen bytes.
    let cauchy = Cauchy::<Gf8B>::indexed(4, 3).unwrap();
    let mut out = Matrix::<Gf8B>::zeros(4, 3).unwrap();
    cauchy.materialize_into_matrix(&mut out);
    let packed: Vec<u8> = (0..4).flat_map(|r| out.row(r).iter().copied()).collect();
    assert_eq!(packed, coefficients(&cauchy));
}
