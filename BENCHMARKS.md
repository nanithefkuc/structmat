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

## Inversion strategy by field order

The closed-form cores pick between the elementwise strategy — one
[`FieldElem::inv`] per entry and per extra point — and the Montgomery
batch-inversion strategy, which inverts a whole product list through one
inversion and peels the rest off a running suffix. The table below is the
interleaved elementwise/batched comparison the threshold was set from; the
cores select the elementwise strategy at or below 256 elements and the batched
strategy above it, so both columns below exercise the production paths of the
fields they name.

`benches/cauchy_inverse.rs`, Intel Core Ultra 7 258V, rustc 1.99.1, `cargo
bench --bench cauchy_inverse`. Median wall time per call.

| Field | Form | Geometry | elementwise (µs) | batched (µs) |
| --- | --- | --- | ---: | ---: |
| GF(2^8) | full inverse | k = 4 | 0.296 | 0.348 |
| GF(2^8) | full inverse | k = 8 | 1.122 | 1.496 |
| GF(2^8) | full inverse | k = 16 | 4.365 | 6.045 |
| GF(2^8) | full inverse | k = 32 | 17.180 | 24.113 |
| GF(2^8) | full inverse | k = 64 | 68.570 | 96.357 |
| GF(2^8) | fused erasure | 16+4 | 0.871 | 1.242 |
| GF(2^8) | fused erasure | 32+8 | 3.988 | 5.595 |
| GF(2^8) | fused erasure | 64+8 | 8.324 | 11.057 |
| GF(2^8) | fused erasure | 64+16 | 16.754 | 22.459 |
| Mersenne31 | full inverse | k = 4 | 5.441 | 0.595 |
| Mersenne31 | full inverse | k = 8 | 16.496 | 1.291 |
| Mersenne31 | full inverse | k = 16 | 55.398 | 4.069 |
| Mersenne31 | full inverse | k = 32 | 201.41 | 15.418 |
| Mersenne31 | full inverse | k = 64 | 759.95 | 61.891 |
| Mersenne31 | fused erasure | 16+4 | 6.636 | 1.397 |
| Mersenne31 | fused erasure | 32+8 | 19.856 | 3.847 |
| Mersenne31 | fused erasure | 64+8 | 27.871 | 7.053 |
| Mersenne31 | fused erasure | 64+16 | 66.223 | 13.893 |
| Goldilocks | full inverse | k = 4 | 12.962 | 1.138 |
| Goldilocks | full inverse | k = 8 | 39.108 | 1.980 |
| Goldilocks | full inverse | k = 16 | 130.95 | 5.628 |
| Goldilocks | full inverse | k = 32 | 474.70 | 21.116 |
| Goldilocks | full inverse | k = 64 | 1791.3 | 84.208 |
| Goldilocks | fused erasure | 16+4 | 15.031 | 2.227 |
| Goldilocks | fused erasure | 32+8 | 44.674 | 5.379 |
| Goldilocks | fused erasure | 64+8 | 60.583 | 9.335 |
| Goldilocks | fused erasure | 64+16 | 147.37 | 19.122 |

- Host: Intel Core Ultra 7 258V, rustc 1.99.1, `cargo 1.99.1`, default backend
  resolution, no core pinning.
- Measured before adoption, from the pre-adoption harness: the elementwise
  column is the then-stable core, the batched column the candidate core
  reached through `internals`, run interleaved in one session (30 samples, 3 s
  measurement, 1 s warm-up per key; the median is reported).
- The fused-erasure geometry `(k, r)` recovers `r` erased rows from `k − r`
  surviving data rows and `r` repairs, as in `bench_fused_erasure`.
- The GF(2^8) rows are consistent with the elementwise switch recorded above;
  the batched strategy never wins there, while it leads every Mersenne31 and
  Goldilocks geometry.
