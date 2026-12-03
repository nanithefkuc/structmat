> [!WARNING]
> This library was made with the help of AI. While the library has tests
> to check for regressions, things may break. Audit the code yourself, or with
> your own agent before using.

# structmat — structured matrices

`structmat` builds the displacement-structured matrices FEC actually uses and
inverts them in closed form. `Cauchy<F>` (`C[i][j] = r_i · s_j / (x_i − y_j)`
over disjoint index sets, with nonzero row multipliers `r_i` and column
multipliers `s_j`; the unscaled constructors keep every multiplier at one)
carries the three index-set policies — contiguous `indexed`,
Toeplitz-structured `geometric`, arbitrary `from_points` — plus
`from_points_scaled` for the scaled form systematic generalized Reed–Solomon
generators need, an exhaustive-minor `is_mds` self-check, and a `O(k²)`
rational-Lagrange inverse with no elimination and no pivoting.
`Vandermonde<F>` inverts by Lagrange interpolation in `O(n²)`, with the
`documented warning that Vandermonde *submatrices* need not be nonsingular, so
a `[I | V]` generator is not MDS for every erasure pattern. Every formula is
stated in terms of subtraction, so results are correct over binary and prime
fields alike.

`structmat` builds matrices; it does not solve general systems. Field
arithmetic comes from [`fgf`](https://github.com/nanithefkuc/fgf), dense
storage and the `Ple` elimination the closed forms are differential-tested
against come from [`gfm`](https://github.com/nanithefkuc/gfm), and the
polynomial ring behind the Vandermonde master/quotient algebra comes from
[`poly-ring`](https://github.com/nanithefkuc/poly-ring). Nothing here
re-implements any of them, and the crate is `#![forbid(unsafe_code)]`. It
owns no kernels: all operations are scalar over `fgf` elements, with no
backend detection and no dispatch surface.

The closed-form cores operate on raw element slices:
`cauchy_inverse_coefficients_into_scratch` writes `A⁻¹` together with its
already-fused products against additional Cauchy columns, so an erasure
decoder can cancel known columns without materializing or multiplying by
`A⁻¹`. `cauchy_scratch_len` gives the scratch bound. `Cauchy::submatrix`
selects a square or rectangular block by position, and the
`submatrix_*_into_scratch` forms invert a scaled square selection — alone
or fused with the row combinations or column coefficients of the matrix's
other rows and columns — without gathering the selected points. Each inverse
core selects its inversion strategy by field order: elementwise `inv()` at or
below 256 elements, Montgomery batch inversion above it, so large prime
fields pay few inversions instead of one per entry.

**Early development.** Nothing here is stable.

## Usage

The MSRV is Rust 1.93.

`structmat` is distributed through git only; it is not published to
[crates.io](https://crates.io), and its dependencies are pinned to exact
registry versions, so the graph resolves one copy of each.

```toml
[dependencies]
structmat = { git = "https://github.com/nanithefkuc/structmat" }
```

Portable `no_std` builds are also available:

```toml
[dependencies]
structmat = { git = "https://github.com/nanithefkuc/structmat", default-features = false }
```

### Features

| Feature | Result |
| --- | --- |
| default (`std`) | `std` support in `fgf`, `gfm`, and `poly-ring` |
| `internals` | unstable implementation surface for experiments; not a compatibility promise |
| `--no-default-features` | `no_std` |

## Building

Run the shared recipes from inside the crate directory:

```sh
just build        # release build, all features
just test         # the host test run
just validate     # fmt, clippy, deps, docs, features, tests, coverage
```

## License

MIT — see [LICENSE](LICENSE).
