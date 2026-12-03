//! Error types, one small enum per failure domain.
//!
//! Hand-rolled, matching the rest of the stack. Struct-variant fields carry
//! both the offending value and the limit it violated, so a caller can
//! report or recover without re-running the check.

use core::fmt;

/// A structured-matrix construction is impossible as posed.
///
/// Constructions validate their point sets before allocating, so receiving
/// this error guarantees no matrix was built.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum StructureError {
    /// A construction asked for more distinct points than the field holds:
    /// `requested` points over a field of `order` elements.
    Capacity {
        /// Number of distinct field points the construction needs.
        requested: usize,
        /// The field's element count.
        order: u128,
    },
    /// Two construction points coincide — a repeated evaluation point, or
    /// overlapping Cauchy index sets `X ∩ Y ≠ ∅` — which makes the
    /// construction singular or undefined.
    Collision {
        /// The raw byte value of the point that recurred.
        value: u64,
    },
    /// A construction received two slices that were required to have the same
    /// length — a Cauchy multiplier vector and its point set — with different
    /// lengths.
    LengthMismatch {
        /// The length the point set fixes.
        expected: usize,
        /// The length the multiplier slice actually had.
        found: usize,
    },
    /// A Cauchy row multiplier is zero. A zero multiplier makes its whole row
    /// identically zero, so the matrix cannot be MDS.
    ZeroRowScale {
        /// The index of the offending row multiplier.
        index: usize,
    },
    /// A Cauchy column multiplier is zero. A zero multiplier makes its whole
    /// column identically zero, so the matrix cannot be MDS.
    ZeroColumnScale {
        /// The index of the offending column multiplier.
        index: usize,
    },
}

impl fmt::Display for StructureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::Capacity { requested, order } => write!(
                f,
                "structured matrix needs {requested} distinct points over a field of {order}"
            ),
            Self::Collision { value } => {
                write!(
                    f,
                    "structured-matrix point {value:#x} is repeated or not disjoint"
                )
            }
            Self::LengthMismatch { expected, found } => {
                write!(
                    f,
                    "structured-matrix slice has {found} entries where {expected} were required"
                )
            }
            Self::ZeroRowScale { index } => {
                write!(f, "cauchy row scale at index {index} is zero")
            }
            Self::ZeroColumnScale { index } => {
                write!(f, "cauchy column scale at index {index} is zero")
            }
        }
    }
}

#[cfg(feature = "std")]
impl std::error::Error for StructureError {}
