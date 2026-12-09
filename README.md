> [!WARNING]
> This library was made with the help of AI. While the library has tests
> to check for regressions, things may break. Audit the code yourself, or with
> your own agent before using.

# structmat — structured matrices

`structmat` builds the structured matrices FEC codes are defined by and
inverts them in closed form. It does not solve general systems: field
arithmetic comes from [`fgf`](https://github.com/nanithefkuc/fgf), dense
storage and the `Ple` elimination the closed forms are differential-tested
against come from [`gfm`](https://github.com/nanithefkuc/gfm), and the
polynomial ring behind the Vandermonde inverse comes from
[`poly-ring`](https://github.com/nanithefkuc/poly-ring). Nothing here
re-implements any of them.

The crate is `#![forbid(unsafe_code)]` (see
[UNSAFE.md](https://github.com/nanithefkuc/structmat/blob/main/UNSAFE.md) for
the test-only allocation counter) and owns no kernels: every operation
is scalar over `fgf` elements, with no backend detection and no dispatch
surface. It builds as `no_std` without default features.

## Cauchy matrices

`Cauchy<F>` is `C[i][j] = r_i · s_j / (x_i − y_j)` over disjoint index sets
`X` and `Y`, with nonzero row multipliers `r_i` and column multipliers
`s_j`. Three constructors supply the index sets:

| Constructor | Index sets |
| --- | --- |
| `Cauchy::indexed(k, m)` | contiguous `{0..k}` and `{k..k+m}` |
| `Cauchy::geometric(k, m, g)` | successive powers of a nonzero generator `g`; the unscaled matrix is diagonally scaled Toeplitz |
| `Cauchy::from_points(&row, &col)` | any two disjoint caller-supplied sets |

Every multiplier is one unless `Cauchy::with_scales` attaches explicit ones —
the scaled form systematic generalized Reed–Solomon generators need. Every
square submatrix of a Cauchy matrix is again Cauchy, and a Cauchy matrix is
nonsingular whenever square, so a systematic `[I | C]` generator whose parity
part is a Cauchy matrix is MDS by construction: every erasure pattern leaves
a square Cauchy submatrix, which the closed forms below invert.

`Cauchy::submatrix` selects a block by ordered row and column positions and
returns it as a `Cauchy` value; it is again nonsingular whenever square. The
inverse forms need no elimination and no pivoting:

| Operation | Writes |
| --- | --- |
| `Cauchy::inverse_into_scratch` | the inverse of a square matrix, row-major, into an element slice |
| `Cauchy::inverse_into_matrix_scratch` | the same into a `gfm` dense matrix |
| `Cauchy::submatrix_inverse_into_scratch` | the inverse of a square position selection |
| `Cauchy::submatrix_row_combinations_into_scratch` | that inverse plus the weights expressing other rows over the selected rows |
| `Cauchy::submatrix_column_coefficients_into_scratch` | that inverse plus the coefficients expressing other columns over the selected columns |

Each borrows scratch sized by `cauchy_scratch_len` and allocates nothing.
The slice-level cores `cauchy_inverse_into_scratch`,
`cauchy_inverse_coefficients_into_scratch`, and
`cauchy_row_combinations_into_scratch` do the same from raw point slices,
without a `Cauchy` value; the fused forms let an erasure decoder cancel known
columns or rows without materializing or multiplying by the inverse.

## Vandermonde matrices

`Vandermonde<F>` is `V[i][j] = x_i^j` over distinct evaluation points, and
`Vandermonde::{inverse_into, inverse_into_matrix}` invert a square one by
Lagrange interpolation.

**Read this before using one in an erasure code.** A full Vandermonde matrix
over distinct points is nonsingular, but a *submatrix* of one need not be. A
generator `[I | V]` built from a raw Vandermonde block as its parity part is
therefore not MDS for every erasure pattern: some erasure sets select a
singular square submatrix and cannot be decoded. A properly systematicized
Reed–Solomon evaluation generator is MDS; the trap is only the raw block.
Use [`Cauchy`](#cauchy-matrices) when an MDS guarantee is required.

## Errors

Construction failures are condition-specific values, each implementing
`core::error::Error` in `std` and `no_std` builds alike:

| Error | Condition |
| --- | --- |
| `CapacityError` | a construction needs more distinct points than the field holds |
| `CollisionError` | two construction points coincide, or a position repeats within one submatrix selection; carries both axes and indices |
| `ZeroScaleError` | a Cauchy row or column multiplier is zero; carries the axis and the index |

`CollisionError` is returned both by the point-set constructors
(`Cauchy::from_points`, `Cauchy::geometric`) and by the closed-form inverse
and fused functions, whose selection slices reject a repeated position.
Construction failures are returned as values; a wrong shape, index, or
scratch length passed to an operation is instead a violated precondition and
panics, naming the operation and the offending operand. Functions that
return `Result` document `# Errors`; panicking operations document
`# Panics`.

## Usage

The MSRV is Rust 1.93. `structmat` is published through crates.io; its
dependencies are pinned to exact registry versions, so the graph resolves one
copy of each.

```toml
[dependencies]
structmat = "=1.0.1"
fgf = "=4.3.2"
# Match these pins if your crate also depends on gfm or poly-ring directly:
# gfm = "=2.2.1"
# poly-ring = "=2.1.2"
```

For a `no_std` build, drop the default features:

```toml
[dependencies]
structmat = { version = "=1.0.1", default-features = false }
fgf = { version = "=4.3.2", default-features = false }
```

### Features

| Feature | Result |
| --- | --- |
| `std` (default) | `std` support in `fgf`, `gfm`, and `poly-ring` |
| `internals` | unstable implementation surface for experiments; not a compatibility promise |

### Example

A Cauchy matrix inverts into caller-provided storage, and the product with
its inverse is the identity:

```rust
use fgf::{FieldElem, FiniteField, binary::{AES, Polynomial}};
use structmat::{Cauchy, cauchy_scratch_len};

type Gf256 = FiniteField<2, 8, Polynomial<AES>>;

let cauchy = Cauchy::<Gf256>::indexed(4, 4).expect("eight points fit the field");
let k = cauchy.rows();
let mut inverse = vec![fgf::Elem::<Gf256>::ZERO; k * k];
let mut scratch = vec![fgf::Elem::<Gf256>::ZERO; cauchy_scratch_len(k)];
cauchy
    .inverse_into_scratch(&mut inverse, &mut scratch)
    .expect("a square Cauchy matrix is nonsingular");

// `inverse` is row-major: entry (i, j) sits at `i * k + j`.
let one = fgf::Elem::<Gf256>::ONE;
for i in 0..k {
    for j in 0..k {
        let mut dot = fgf::Elem::<Gf256>::ZERO;
        for l in 0..k {
            dot = dot.add(cauchy.coefficient(i, l).mul(inverse[l * k + j]));
        }
        let expected = if i == j { one } else { fgf::Elem::<Gf256>::ZERO };
        assert_eq!(dot, expected);
    }
}
```

## Performance

[BENCHMARKS.md](https://github.com/nanithefkuc/structmat/blob/main/BENCHMARKS.md)
records closed-form inversion measurements against `gfm` PLE elimination and
reproduction details.

## Building

From the repository root, `cargo build` and `cargo test` cover the fast inner
loop. The `justfile` wraps the verification gates CI runs (`just --list`):
`just test` runs the host suite and `just validate` runs the full pull-request
gate.

## License

MIT — see [LICENSE](https://github.com/nanithefkuc/structmat/blob/main/LICENSE).
