//! [`Vandermonde`] — `V[i][j] = x_i^j` over distinct evaluation points, with
//! `O(n²)` inversion by Lagrange interpolation.
//!
//! The **columns** of `V⁻¹` are the coefficient vectors of the Lagrange
//! basis polynomials: `V⁻¹[j][i]` is the coefficient of `x^j` in
//! `L_i(x) = ∏_{m≠i}(x − x_m) / ∏_{m≠i}(x_i − x_m)`, obtained by dividing the
//! master polynomial `∏_m(x − x_m)` by each `(x − x_i)` and normalizing. The
//! construction is stated in terms of subtraction, so it holds over every
//! characteristic.
//!
//! # Warning
//!
//! A full Vandermonde matrix over distinct points is nonsingular, but a
//! *submatrix* of one is **not necessarily** nonsingular. An erasure-code
//! generator that uses a raw Vandermonde block for its parity part — an
//! `[I | V']` whose parity columns are some rows of a Vandermonde matrix —
//! is therefore **not MDS for every erasure pattern**: some sets of `k`
//! received symbols select a singular `k × k` submatrix and cannot be
//! decoded. This has shipped as a data-loss bug in real storage systems. A
//! properly systematicized Reed–Solomon evaluation generator — the first `k`
//! power columns of a Vandermonde, evaluated at `n` points (`n × k` as stored,
//! `k × n` transposed) and reduced to systematic form by its leading `k × k`
//! block — is MDS; the trap is only the raw block. Use [`crate::Cauchy`] when
//! an MDS guarantee is required; a concrete singular submatrix is exhibited
//! by the `singular_submatrix_exists` test in `tests/structured.rs`, over a
//! binary and an odd characteristic alike.

use core::marker::PhantomData;

use alloc::vec::Vec;

use fgf::{Elem, Field, FieldBuffer, FieldElem};
use poly_ring::poly::Polynomial;

use gfm::dense::Matrix;

use crate::{CollisionAxis, CollisionError};

/// An `n × n` Vandermonde matrix over field `F`, defined by `n` distinct
/// evaluation points; `V[i][j] = x_i^j`.
pub struct Vandermonde<F: Field> {
    points: Vec<Elem<F>>,
    field: PhantomData<F>,
}

impl<F: Field> Clone for Vandermonde<F> {
    fn clone(&self) -> Self {
        Self {
            points: self.points.clone(),
            field: PhantomData,
        }
    }
}

impl<F: Field> Vandermonde<F> {
    /// A Vandermonde matrix from explicit, distinct evaluation points.
    ///
    /// Distinctness is validated in `O(n log n)` over `Elem: Ord`. The
    /// points cannot number more than the field holds, since they are
    /// distinct field points.
    ///
    /// # Errors
    ///
    /// [`CollisionError`] if any point repeats.
    pub fn from_points(points: &[Elem<F>]) -> Result<Self, CollisionError> {
        // Sort (point, index) tags by point; stable, so a repeated point is
        // reported at its earlier occurrence first.
        let mut tagged: Vec<(Elem<F>, usize)> = Vec::with_capacity(points.len());
        tagged.extend(points.iter().enumerate().map(|(i, &x)| (x, i)));
        tagged.sort_by_key(|tag| tag.0);
        for pair in tagged.windows(2) {
            if pair[0].0 == pair[1].0 {
                return Err(CollisionError {
                    first_axis: CollisionAxis::Point,
                    first_index: pair[0].1,
                    second_axis: CollisionAxis::Point,
                    second_index: pair[1].1,
                });
            }
        }
        Ok(Self {
            points: points.to_vec(),
            field: PhantomData,
        })
    }

    /// Rows, which is also the order `n` and the column count.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.points.len()
    }

    /// Columns, which is also the order `n` and the row count.
    #[must_use]
    pub fn cols(&self) -> usize {
        self.points.len()
    }

    /// The evaluation points.
    #[must_use]
    pub fn points(&self) -> &[Elem<F>] {
        &self.points
    }

    /// The `(i, j)` coefficient `x_i^j`.
    ///
    /// # Panics
    ///
    /// Panics, naming the operation and the offending operand, if either
    /// index is out of bounds.
    #[must_use]
    pub fn coefficient(&self, i: usize, j: usize) -> Elem<F> {
        assert!(
            i < self.points.len(),
            "vandermonde coefficient: row index {i} is at or above {} rows",
            self.points.len()
        );
        assert!(
            j < self.points.len(),
            "vandermonde coefficient: column index {j} is at or above {} columns",
            self.points.len()
        );
        self.points[i].pow(j as u128)
    }

    /// Writes the full `n × n` matrix into `out`, row-major.
    ///
    /// # Panics
    ///
    /// Panics, naming the operation and the offending operand, unless `out`
    /// holds `n * n` elements.
    pub fn materialize_into(&self, out: &mut [Elem<F>]) {
        let n = self.points.len();
        let area = n
            .checked_mul(n)
            .unwrap_or_else(|| panic!("vandermonde materialize_into: n * n overflows usize"));
        assert_eq!(
            out.len(),
            area,
            "vandermonde materialize_into: output has {} entries where n * n = {area} were required",
            out.len()
        );
        for (i, &point) in self.points.iter().enumerate() {
            let mut power = Elem::<F>::ONE;
            for entry in &mut out[i * n..(i + 1) * n] {
                *entry = power;
                power = power.mul(point);
            }
        }
    }
}

impl<F: FieldBuffer> Vandermonde<F> {
    /// Writes the full `n × n` matrix into the dense `gfm` matrix.
    ///
    /// # Panics
    ///
    /// Panics, naming the operation and the offending operand, unless `out`
    /// is `n × n`.
    pub fn materialize_into_matrix(&self, out: &mut Matrix<F>) {
        let n = self.points.len();
        assert_eq!(
            (out.rows(), out.cols()),
            (n, n),
            "vandermonde materialize_into_matrix: output shape mismatch"
        );
        for (i, &point) in self.points.iter().enumerate() {
            let mut power = Elem::<F>::ONE;
            for j in 0..n {
                out.set(i, j, power);
                power = power.mul(point);
            }
        }
    }

    /// Writes `V⁻¹` into `out` via Lagrange interpolation, `O(n²)`, row-major.
    ///
    /// The Lagrange basis coefficient vectors are the **columns** of `V⁻¹`:
    /// `out[j * n + i]` is the coefficient of `x^j` in `L_i(x)`, with `L_i`
    /// the degree-`n−1` polynomial that is one at `x_i` and zero at the other
    /// evaluation points. The master/quotient algebra comes from `poly-ring`.
    ///
    /// # Panics
    ///
    /// Panics, naming the operation and the offending operand, unless `out`
    /// holds `n * n` elements.
    pub fn inverse_into(&self, out: &mut [Elem<F>]) {
        let n = self.points.len();
        let area = n
            .checked_mul(n)
            .unwrap_or_else(|| panic!("vandermonde inverse_into: n * n overflows usize"));
        assert_eq!(
            out.len(),
            area,
            "vandermonde inverse_into: output has {} entries where n * n = {area} were required",
            out.len()
        );
        self.inverse_columns(|i, inv_di, quotient| {
            for (j, coefficient) in quotient.coefficients().enumerate() {
                out[j * n + i] = coefficient.mul(inv_di);
            }
        });
    }

    /// Writes `V⁻¹` into the dense `gfm` matrix via Lagrange interpolation,
    /// `O(n²)`, directly through `out.set`.
    ///
    /// # Panics
    ///
    /// Panics, naming the operation and the offending operand, unless `out`
    /// is `n × n`.
    pub fn inverse_into_matrix(&self, out: &mut Matrix<F>) {
        let n = self.points.len();
        assert_eq!(
            (out.rows(), out.cols()),
            (n, n),
            "vandermonde inverse_into_matrix: output shape mismatch"
        );
        self.inverse_columns(|i, inv_di, quotient| {
            for (j, coefficient) in quotient.coefficients().enumerate() {
                out.set(j, i, coefficient.mul(inv_di));
            }
        });
    }

    /// Passes each Lagrange basis column to `emit` as its point index, the
    /// inverse of its normalizer `d_i`, and the numerator `N_i = P / (x − x_i)`
    /// whose scaled coefficients form the column.
    ///
    /// The master polynomial `P(x) = ∏_m (x − x_m)` is built once, and the
    /// linear factor, product, quotient, and remainder are a fixed set of
    /// `poly-ring` buffers reused across the points through `multiply_into`,
    /// `set_coefficient`, and `div_rem_into`, so no polynomial is allocated
    /// inside either loop.
    fn inverse_columns(&self, mut emit: impl FnMut(usize, Elem<F>, &Polynomial<F>)) {
        let n = self.points.len();
        let mut master = Polynomial::<F>::zero();
        let mut product = Polynomial::<F>::zero();
        let mut linear = Polynomial::<F>::from_coefficients(&[Elem::<F>::ZERO, Elem::<F>::ONE])
            .expect("linear factor x");
        // The largest shape each reused buffer takes: the master and the
        // product alternate through the swap and each reaches degree `n`
        // (`n + 1` coefficients), the quotient degree `n - 1`, and the
        // remainder degree zero. Reserving up front keeps both loops free
        // of reallocation. `resize_coefficients` zero-fills, so the master
        // constant term is written after the reservation.
        master.resize_coefficients(n + 1).expect("master presize");
        master.set_zero();
        product.resize_coefficients(n + 1).expect("product presize");
        product.set_zero();
        master
            .set_coefficient(0, Elem::<F>::ONE)
            .expect("master constant");
        for &xm in &self.points {
            linear
                .set_coefficient(0, xm.neg())
                .expect("linear factor buffer");
            master
                .multiply_into(&linear, &mut product)
                .expect("master product");
            core::mem::swap(&mut master, &mut product);
        }

        // For each point, N_i(x) = P(x) / (x − x_i) and the normalizer
        // d_i = N_i(x_i) = ∏_{m≠i}(x_i − x_m). The coefficient vector of
        // N_i / d_i is column i of V⁻¹.
        let mut quotient = Polynomial::<F>::zero();
        let mut remainder = Polynomial::<F>::zero();
        quotient.resize_coefficients(n).expect("quotient presize");
        quotient.set_zero();
        remainder.resize_coefficients(1).expect("remainder presize");
        remainder.set_zero();
        for (i, &xi) in self.points.iter().enumerate() {
            linear
                .set_coefficient(0, xi.neg())
                .expect("linear factor buffer");
            master
                .div_rem_into(&linear, &mut quotient, &mut remainder)
                .expect("exact linear factor");
            debug_assert!(remainder.is_zero());
            emit(i, quotient.evaluate(xi).inv(), &quotient);
        }
    }
}

impl<F: Field> core::fmt::Debug for Vandermonde<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Vandermonde")
            .field("rows", &self.rows())
            .finish_non_exhaustive()
    }
}
