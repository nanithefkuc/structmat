# Benchmarks

Numbers that justify dispatch and layout decisions live here, and only here.
Doc comments state the decision and the mechanism, then point at this file.

Measurement hygiene, inherited from `fgf`: interleave base/new, take the
maximum of at least three runs per key, keep an unchanged 1.00x control, and
treat 16–128 byte rows as noise. Benchmarks are not CI correctness checks.

## Cauchy inverse: closed form vs `Ple`

`benches/cauchy_inverse.rs`, Intel Core Ultra 7 258V, rustc 1.93, `cargo bench
--bench cauchy_inverse`. Both paths produce a full `k × k` GF(2^8) inverse from
scratch: `closed_form` is [`Cauchy::inverse_into`] (rational-Lagrange, `O(k²)`
scalar field ops), `ple` is `gfm`'s `Ple::decompose` + `inverse_into` (`O(k³)`,
but the row updates run `fgf`'s SIMD byte kernels).

| k | closed form (µs) | `Ple` (µs) | closed / `Ple` |
| ---: | ---: | ---: | ---: |
| 16 | 4.89 | 4.30 | 1.14 |
| 32 | 21.19 | 16.98 | 1.25 |
| 48 | 49.21 | 38.35 | 1.28 |
| 64 | 88.22 | 70.00 | 1.26 |

**The closed form is not yet faster than `Ple` at `k ≤ 64` on a SIMD host.**
The asymptotics are not in question — the closed form is `Θ(k²)` field
operations against elimination's `Θ(k³)` — but `Ple`'s inner loop is 16–64
bytes of GF(2^8) per SIMD instruction, while the closed form's per-entry
products and inversions are scalar. Below the crossover, `k³` SIMD lanes beat
`k²` scalar ops. Switching the inverse core from Montgomery batch inversion to
elementwise table `inv()` cut the closed form from ~1.9x slower to ~1.25x, but
did not cross over.

Two things move this: (1) vectorizing the closed form's product and fill
loops through `fgf::ops` (the small-matrix kernel tuning that `gfm`'s
`SmallMatrix` and the Newton–John tables target), and (2) the closed form's
real production role — fusing coefficient generation with payload application
so the `O(k²)` is amortized across the whole decode rather than spent
materializing a bare inverse. Recorded here rather than asserted as a passing
crossover, per the measure-don't-reason rule.

- Host: Intel Core Ultra 7 258V, rustc 1.93, default backend resolution.
- The `Ple` column is the in-domain baseline: general GF(2^m) matrix libraries
  invert structured matrices by elimination, which is that column.
- No direct competitor found: no surveyed non-copyleft library ships a
  closed-form Cauchy or Vandermonde inversion over GF(2^m); the elimination
  baselines the umbrella measures for general GF(2^m) linear algebra are
  recorded in `gfm`'s `BENCHMARKS.md`.
