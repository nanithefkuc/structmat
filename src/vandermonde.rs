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
        for i in 0..n {
            let mut power = Elem::<F>::ONE;
            for j in 0..n {
                out.set(i, j, power);
                power = power.mul(self.points[i]);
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
        if n == 0 {
            return;
        }
        // Master polynomial P(x) = ∏_m (x − x_m), degree n, monic, built
        // through the shared poly-ring crate.
        let mut master = Polynomial::<F>::one().expect("one is a constant");
        for &xm in &self.points {
            let linear = Polynomial::<F>::from_coefficients(&[xm.neg(), Elem::<F>::ONE])
                .expect("linear factor x − x_m");
            master = master.multiply(&linear).expect("master product");
        }
        // For each point, N_i(x) = P(x) / (x − x_i) and the normalizer
        // d_i = N_i(x_i) = ∏_{m≠i}(x_i − x_m). The coefficient vector of
        // N_i / d_i is column i of V⁻¹.
        for (i, &xi) in self.points.iter().enumerate() {
            let linear = Polynomial::<F>::from_coefficients(&[xi.neg(), Elem::<F>::ONE])
                .expect("linear factor x − x_i");
            let (quotient, remainder) = master.div_rem(&linear).expect("exact linear factor");
            debug_assert!(remainder.is_zero());
            let inv_di = quotient.evaluate(xi).inv();
            for (j, coefficient) in quotient.coefficients().enumerate() {
                out[j * n + i] = coefficient.mul(inv_di);
            }
        }
    }

    /// Writes `V⁻¹` into the dense `gfm` matrix via Lagrange interpolation,
    /// `O(n²)`, computed through a temporary row-major `n × n` buffer.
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
        if n == 0 {
            return;
        }
        let mut buf = alloc::vec![Elem::<F>::ZERO; n * n];
        self.inverse_into(&mut buf);
        for (r, row_values) in buf.chunks_exact(n).enumerate() {
            for (c, value) in row_values.iter().enumerate() {
                out.set(r, c, *value);
            }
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
