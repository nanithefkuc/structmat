//! Condition-specific construction errors.
//!
//! One small type per failure condition. Fields carry the offending positions
//! and limits, so a caller can report or recover without re-running the
//! check. Every type implements [`core::error::Error`] unconditionally, in
//! `no_std` and `std` builds alike.

use core::fmt;

/// Which point set of a construction a condition names.
///
/// `Row` is the Cauchy row set `X` and `Col` the Cauchy column set `Y`.
/// `Point` names the evaluation points of a Vandermonde matrix and the extra
/// points supplied beside a square Cauchy core: extra columns for the fused
/// inverse, extra rows for the row combinations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollisionAxis {
    /// The Cauchy row index set `X`.
    Row,
    /// The Cauchy column index set `Y`.
    Col,
    /// The Vandermonde evaluation points, or the extra points supplied
    /// beside a square Cauchy core.
    Point,
}

impl fmt::Display for CollisionAxis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Row => "row",
            Self::Col => "column",
            Self::Point => "point",
        })
    }
}

/// Two construction points coincide — a repeated evaluation point, or
/// overlapping Cauchy index sets `X ∩ Y ≠ ∅`, which makes the construction
/// singular or undefined.
///
/// The axes and indices name both colliding positions: `first_*` is the
/// earlier point in the scan order (row set, then column set, then the extra
/// points), `second_*` the later one. No encoded point value is carried; a
/// caller wanting the value reads it from its own slices at the two indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CollisionError {
    /// Axis of the first colliding point.
    pub first_axis: CollisionAxis,
    /// Index, within the axis' set, of the first colliding point.
    pub first_index: usize,
    /// Axis of the second colliding point.
    pub second_axis: CollisionAxis,
    /// Index, within the axis' set, of the second colliding point.
    pub second_index: usize,
}

impl fmt::Display for CollisionError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "structured-matrix points coincide: {} index {} and {} index {}",
            self.first_axis, self.first_index, self.second_axis, self.second_index
        )
    }
}

impl core::error::Error for CollisionError {}

/// A construction asked for more distinct points than the field holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapacityError {
    /// Number of distinct field points the construction needs.
    pub requested: usize,
    /// The field's element count.
    pub order: u128,
}

impl fmt::Display for CapacityError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "structured-matrix construction needs {} distinct points over a field of {} elements",
            self.requested, self.order
        )
    }
}

impl core::error::Error for CapacityError {}

/// Which Cauchy multiplier vector a zero-scale condition names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScaleAxis {
    /// The row multipliers `r_i`.
    Row,
    /// The column multipliers `s_j`.
    Col,
}

impl fmt::Display for ScaleAxis {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Row => "row",
            Self::Col => "column",
        })
    }
}

/// A Cauchy row or column multiplier is zero. A zero multiplier makes its
/// whole row or column identically zero, so the matrix cannot be MDS.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ZeroScaleError {
    /// Which multiplier vector holds the zero.
    pub axis: ScaleAxis,
    /// The index of the offending multiplier.
    pub index: usize,
}

impl fmt::Display for ZeroScaleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "cauchy {} scale at index {} is zero",
            self.axis, self.index
        )
    }
}

impl core::error::Error for ZeroScaleError {}
