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

use alloc::vec;
use alloc::vec::Vec;

use fgf::ops::batch_invert_assign_scratch;
use fgf::{Elem, Field, FieldBuffer, FieldElem};

use gfm::dense::Matrix;

use crate::{CollisionAxis, CollisionError};

/// Scratch element count needed by [`Vandermonde::inverse_into_scratch`] for
/// an `n × n` matrix.
///
/// # Panics
///
/// Panics when `2 * n + 1` overflows `usize`.
#[must_use]
pub const fn vandermonde_scratch_len(n: usize) -> usize {
    match n.checked_mul(2) {
        // `usize::MAX` is odd, so `2 * n <= usize::MAX` leaves room for `+ 1`.
        Some(twice) => twice + 1,
        None => panic!("vandermonde_scratch_len: 2 * n + 1 overflows usize"),
    }
}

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

    /// Writes `V⁻¹` into `out` via Lagrange interpolation using
    /// caller-provided `scratch`, `O(n²)`, row-major, without allocating.
    ///
    /// The Lagrange basis coefficient vectors are the **columns** of `V⁻¹`:
    /// `out[j * n + i]` is the coefficient of `x^j` in `L_i(x)`, with `L_i`
    /// the degree-`n−1` polynomial that is one at `x_i` and zero at the other
    /// evaluation points. The monic master polynomial `∏_m (x − x_m)` is
    /// formed in place inside `scratch`, each numerator `N_i = P / (x − x_i)`
    /// and its normalizer `d_i = N_i(x_i)` are computed by synthetic division
    /// with simultaneous Horner evaluation, and all `n` normalizers are
    /// inverted in one batch through `fgf::ops::batch_invert_assign_scratch`.
    ///
    /// `out` must hold `n * n` elements and `scratch` at least
    /// [`vandermonde_scratch_len`] elements.
    ///
    /// # Panics
    ///
    /// Panics, naming the operation and the offending operand, unless `out`
    /// holds `n * n` elements and `scratch` holds at least
    /// `vandermonde_scratch_len(n)` elements.
    pub fn inverse_into_scratch(&self, out: &mut [Elem<F>], scratch: &mut [Elem<F>]) {
        let n = self.points.len();
        let area = n
            .checked_mul(n)
            .unwrap_or_else(|| panic!("vandermonde inverse_into_scratch: n * n overflows usize"));
        assert_eq!(
            out.len(),
            area,
            "vandermonde inverse_into_scratch: output has {} entries where n * n = {area} were required",
            out.len()
        );
        let need = vandermonde_scratch_len(n);
        assert!(
            scratch.len() >= need,
            "vandermonde inverse_into_scratch: scratch has {} elements where at least {need} are required",
            scratch.len()
        );
        if n == 0 {
            return;
        }
        self.inverse_columns_with_scratch(
            out,
            scratch,
            |buf, j, i, value| buf[j * n + i] = value,
            |buf, j, i, inv_di| buf[j * n + i] = buf[j * n + i].mul(inv_di),
        );
    }

    /// Computes each unnormalized Lagrange numerator column through `set`,
    /// batch-inverts all `n` normalizers `d_i = N_i(x_i)`, and scales every
    /// entry through `scale`.
    ///
    /// `scratch` must hold at least [`vandermonde_scratch_len`] elements and
    /// `self.points` must be non-empty.
    fn inverse_columns_with_scratch<T: ?Sized>(
        &self,
        out: &mut T,
        scratch: &mut [Elem<F>],
        mut set: impl FnMut(&mut T, usize, usize, Elem<F>),
        mut scale: impl FnMut(&mut T, usize, usize, Elem<F>),
    ) {
        let n = self.points.len();
        let (master, normalizers) = scratch.split_at_mut(n + 1);
        let normalizers = &mut normalizers[..n];

        // Build the monic master polynomial P(x) = ∏_m (x − x_m) in place.
        master[0] = Elem::<F>::ONE;
        for (deg, &xm) in self.points.iter().enumerate() {
            let neg_xm = xm.neg();
            master[deg + 1] = master[deg];
            for j in (1..=deg).rev() {
                master[j] = master[j - 1].add(master[j].mul(neg_xm));
            }
            master[0] = master[0].mul(neg_xm);
        }

        // Synthetic division by (x − x_i) yields N_i(x) = P(x) / (x − x_i)
        // while Horner evaluation accumulates d_i = N_i(x_i) in the same pass.
        for (i, &xi) in self.points.iter().enumerate() {
            let mut q = master[n];
            set(out, n - 1, i, q);
            let mut d = q;
            for j in (0..n - 1).rev() {
                q = master[j + 1].add(q.mul(xi));
                set(out, j, i, q);
                d = d.mul(xi).add(q);
            }
            debug_assert!(master[0].add(q.mul(xi)).is_zero());
            normalizers[i] = d;
        }

        // `master` is dead after the synthetic divisions; its first `n` slots
        // serve as the workspace for inverting all `n` nonzero normalizers.
        batch_invert_assign_scratch::<F>(normalizers, &mut master[..n]);

        for j in 0..n {
            for (i, &inv_di) in normalizers.iter().enumerate() {
                scale(out, j, i, inv_di);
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
    /// evaluation points. Allocates a [`vandermonde_scratch_len`]-element
    /// workspace and delegates to [`Vandermonde::inverse_into_scratch`].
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
        let mut scratch = vec![Elem::<F>::ZERO; vandermonde_scratch_len(n)];
        self.inverse_into_scratch(out, &mut scratch);
    }

    /// Writes `V⁻¹` into the dense `gfm` matrix via Lagrange interpolation,
    /// `O(n²)`, directly through `out.set` and `out.get`.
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
        let mut scratch = vec![Elem::<F>::ZERO; vandermonde_scratch_len(n)];
        self.inverse_columns_with_scratch(out, &mut scratch, Matrix::set, |mat, j, i, inv_di| {
            let value = mat.get(j, i).mul(inv_di);
            mat.set(j, i, value);
        });
    }
}

impl<F: Field> core::fmt::Debug for Vandermonde<F> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("Vandermonde")
            .field("rows", &self.rows())
            .finish_non_exhaustive()
    }
}
