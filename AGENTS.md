# structmat

> `structmat` builds structured matrices and inverts them in closed form. It
> does not solve general systems: dense storage and the PLE elimination the
> closed forms are checked against come from `gfm`, field arithmetic from
> `fgf`, and the polynomial ring behind the Vandermonde inverse from
> `poly-ring`. This crate receives point sets and returns structured matrices
> and their closed-form inverses.

## Non-negotiables

1. **Closed forms only.** A structured matrix is inverted through its
   structure, never by hosting a copy of `gfm`'s elimination. Differential
   tests against `Ple` keep the two honest.
2. **No `unsafe`.** Forbidden at the crate root. Vector kernels come from
   `fgf` through `gfm`.
3. **Three dependencies, registry-pinned.** `fgf`, `gfm`, `poly-ring` at
   exact registry versions (`=4.2.1`, `=2.1.1`, `=2.1.0`); `fgf`'s pin is the
   version `gfm` and `poly-ring` require, so the graph resolves one copy.
   `poly-ring` is taken with `default-features = false`, which leaves its
   optional `fft` feature off, so `butterfly-fft` is in no build graph. Its
   `std` feature names `butterfly-fft?/std`, which makes `Cargo.lock` list
   the package as never-activated lock bookkeeping; `just dep-graph` is the
   check, not a lockfile grep.
   Adding `butterfly-fft`, `simdispatch`, or `archmage` directly inverts or
   crosses the stack's layering; CI fails the build.
4. **Never re-host field arithmetic.** Call `fgf` ops directly. Do not wrap,
   rename, or re-export them under a new name.
5. **`inv(0) == 0` is inherited.** Never infer singularity from a division
   result; test pivots with `is_zero()`.
6. **The Vandermonde warning stays.** "A submatrix of a Vandermonde matrix
   need not be nonsingular" is a documented data-loss trap, and the test
   exhibiting a concrete singular submatrix stays with the warning.
7. **Numbers live in `BENCHMARKS.md`.** Doc comments state the decision and
   the mechanism and point there.
8. **Oracles stay independent.** The closed forms are checked against `gfm`'s
   `Ple` and naive multiply, never against themselves.

## Tooling

`just validate` is the pull-request gate; the shared recipe surface is
documented once in the umbrella's root `AGENTS.md`.

- **`TIERS` is empty** — this crate owns no kernels and no dispatch surface,
  so there is nothing to re-run per backend tier; `just test-tiers` and `just
  cover` run the host path once.
- **`MIRI` is empty** — non-negotiable 2, no `unsafe` in the crate, so
  `just unsafe-check` reports that and skips. The one test-side exception is
  the counting global allocator of `tests/common/zero_alloc.rs`, the
  zero-allocation fixture every scratch form is held to. `COV_IGNORE` is
  empty: every line counts toward the 95% gate.
- **Bench target:** `cauchy_inverse` — `just bench-save cauchy_inverse`, then
  `just bench cauchy_inverse`. It compares the closed form against `gfm`'s
  `Ple`; the record lives in `BENCHMARKS.md`, which also carries the measured
  inversion-strategy threshold the cores select by field order.
- **`just cross`** builds the `no_std` closure for
  `aarch64-unknown-linux-gnu` and `wasm32-unknown-unknown` via
  `just cross-target <TARGET>`, the two targets the host cannot execute;
  CI builds the same pair. **`just dep-graph`** verifies `butterfly-fft`
  appears in no normal build graph — `--no-default-features`, default, and
  `--all-features` — while `just deps` checks the direct runtime dependency
  set against the ground-rule-3 allowlist.
- **`just api`** regenerates the stable API inventory (`api/inventory`,
  `api/metadata.txt`) from the portable, default, and all-stable-feature
  configurations with the pinned nightly and `cargo-public-api`, then fails on
  any difference from the committed copy and on any stable item with more
  than one export path; CI runs it as a gate. **`just api-update`** rewrites
  the committed inventory and runs only inside an explicitly authorized API
  change, followed by a review of `git diff -- api/`. The inventory is never
  regenerated to turn a red check green.
- `justfile` is a byte-identical vendored copy — editing it here fails the
  umbrella's `just drift` check. Crate-specific values and recipes go in
  `crate.just`.
- The `cauchy` subtree follows that layout rule: `src/cauchy.rs` holds the
  module doc, `mod descriptor; mod inverse;`, and the re-exports; `Cauchy<F>`
  and its inherent methods live in `src/cauchy/descriptor.rs`, and the
  slice-level closed-form cores in `src/cauchy/inverse.rs`. `Clone` on
  `Cauchy` and `Vandermonde` is a manual `impl<F: Field>`: a derive would
  add `F: Clone` to the inventory's bounds.

## Residue ledger

Test-only; the library surface has none (non-negotiable 2). Entries follow
the umbrella's residue classes.

- `tests/common/zero_alloc.rs` — the counting global allocator. Class 4 of
  the umbrella's residue classes: the `unsafe impl GlobalAlloc` forwards
  every allocation request to
  `std::alloc::System`, whose allocation contract is the caller's to honor.
  Each `unsafe fn` passes its arguments through unchanged and returns the
  result uninspected, so MEMORY VALIDITY and ALIASING remain `System`'s own
  contract; the wrapper only counts calls on the tracking thread.

## Working here

- Edition 2024, MSRV 1.93 — the dependency floor: `fgf` 4.2.1, `gfm` 2.1.1,
  and `poly-ring` 2.1.0 all require it. No toolchain pin; `just msrv`
  selects `+1.93` from `crate.just`.
- Features: `default = ["std"]`, forwarding `std` to `fgf`, `gfm`, and
  `poly-ring`; `internals` exposes this crate's unstable surface (never
  `fgf`'s — this crate does not enable it). The crate is scalar-only: no
  `simd` feature, no kernels, no dispatch surface.
- Subtrees are declared by a module-named file beside the directory
  (`kernel.rs` + `kernel/`); `mod.rs` is legacy inventory, converted when a
  directory is restructured. A module-named file or `lib.rs` holds the module
  doc, submodule declarations, re-exports, and the subtree's shared surface
  only — concrete implementations are submodules. Public items are re-exported
  at the crate root.
- Errors are condition-specific in `src/error.rs`: one small type per failure
  condition (`CapacityError`, `CollisionError`, `ZeroScaleError`), each
  deriving `Debug, Clone, Copy, PartialEq, Eq`, with a manual `Display` and an
  unconditional `core::error::Error`. Collision and scale errors carry
  positional axis-and-index pairs, not encoded point values. Every fallible
  public function documents `# Errors`. The classification table below
  assigns each condition its class.
- Generic code bounds on `fgf::FieldBuffer` and names elements as
  `fgf::Elem<F>`; scalar arithmetic enters through the `fgf::FieldElem`
  trait. `fgf` exports no field aliases, so each test and bench target
  declares the rows it runs on (`FiniteField<2, 8, Polynomial<AES>>` and
  the like).
- Test placement follows visibility: in-module `#[cfg(test)]` for private
  state, `tests/` for the public surface. Fixed-seed LCG only (`fgf`'s
  `noise(len, seed)` shape); no `rand`, no nondeterminism. Exact values, not
  predicates. `tests/interop.rs` holds the frozen characteristic-two wire
  fixtures (GF(2^8) under `0x11B`, generator `0x03`); its expected bytes
  come from an arithmetic derivation outside this crate and change only as a
  format break.
- `tests/zero_alloc.rs` proves the scratch forms — the slice-level cores,
  the whole-matrix forms, and the submatrix forms on their success and error
  paths — allocate nothing, through that counting allocator.
- `tests/fields.rs` checks both matrices against definitions written out
  in the test — raw entries `r_i · s_j / (x_i − y_j)` and `x_i^j`, the naive
  product as the two-sided-inverse oracle, `Ple::inverse` as the elimination
  oracle — over the AES, Normal, and Cantor bases, the GF(2^16), GF(2^32),
  and GF(2^64) towers, `Mersenne31`, `Goldilocks`, a 16-byte component
  extension over Goldilocks, and the byte-less Fan-Paar GF(2^2) and GF(2^4)
  rows that reach the `F: Field` forms alone. GF(4), GF(5), GF(7), and
  GF(8) are enumerated exhaustively.
- `tests/properties.rs` holds the `proptest` algebraic invariants — the
  two-sided inverses, the diagonal conjugation of a scaled inverse, and the
  defining equations of the fused forms — over GF(2^8) (elementwise
  strategy) and `Mersenne31` (batched strategy).
- Checks run through recipes, never bare `cargo`: `just validate` is the
  pull-request gate, `just msrv` the minimum-toolchain check, and `just
  cross` the foreign-target type-check. Run `just doctor` before assuming a
  tool is present.
- Benchmarks go through `criterion`; baselines are deliberately not committed.
- Measurement hygiene: interleave base/new, keep an unchanged 1.00x control,
  pin `FEC_GOLDEN_CORE`, and let Criterion's median per key decide; records
  follow the umbrella's `BENCHMARKS.md` rules.
- Commit subjects are at most ~10 words, shaped `structmat: short verb
  phrase`. What changed and why lives in the pull request and `CHANGELOG.md`.

## Public API surface

New public items follow umbrella A1–A3 and A7; no change extends an existing
violation of the rest.

The stable module set is closed for the major version: `{crate root,
internals}`. The crate root re-exports every stable item;
`src/internals.rs` is the feature-gated, re-export-only facade and carries no
compatibility promise.

New stable items are placed by this ordered first-match list:

1. A structured matrix, its closed-form inverse or product kernel, a
   selection on one (the `Cauchy::submatrix*` forms), the scratch-size query
   for one of them, or a generic field-element operation shared by several
   constructions goes at the crate root.
2. A slice-level form that exists only to drive a benchmark or a downstream
   experiment goes in `internals`.
3. An error type for a construction or kernel condition goes at the crate
   root.
4. Otherwise, stop and ask the maintainer.

The stable API exposes no backend facts: no tier list, threshold,
capability boolean, or kernel name. The one size query is
`cauchy_scratch_len`, the element count the slice-level Cauchy inverse cores
require.

## Error classification

Umbrella E1–E4 decides whether a broken contract is a compile-time
assertion, a panic, or a value. The table below is the crate's contract;
moving a row is an API change.

- **E1 — compile-time assertions.** None of this crate's checks depend on a
  type constant alone; every condition depends on runtime data, so nothing
  is a const assertion.
- **E2 — type-dependent runtime construction checks.** None.
- **E3 — consuming-operation preconditions.** These panic, naming the
  operation and the offending operand, before any output is written:
  - coefficient index queries: `Cauchy::coefficient` and
    `Vandermonde::coefficient`;
  - output shapes and lengths: `Cauchy::{materialize_into,
    materialize_into_matrix, inverse_into_scratch,
    inverse_into_matrix_scratch, submatrix_inverse_into_scratch,
    submatrix_row_combinations_into_scratch,
    submatrix_column_coefficients_into_scratch}` and
    `Vandermonde::{materialize_into, materialize_into_matrix, inverse_into,
    inverse_into_matrix}`, the submatrix forms rejecting a non-square base
    selection and a fused destination not `extra.len() * k` long;
  - selection bounds: `Cauchy::{submatrix, submatrix_inverse_into_scratch,
    submatrix_row_combinations_into_scratch,
    submatrix_column_coefficients_into_scratch}`, which reject a position
    at or above the row or column count it selects from;
  - slice lengths and scratch size: `cauchy_inverse_into_scratch`,
    `cauchy_inverse_coefficients_into_scratch`,
    `cauchy_row_combinations_into_scratch`, `Cauchy::inverse_into_scratch`,
    `Cauchy::inverse_into_matrix_scratch`, and the three submatrix forms,
    which reject a `col` set shorter or longer than `row`, an `inverse`
    slice not `k * k` long, a fused destination not `extra.len() * k` long,
    and a `scratch` shorter than `cauchy_scratch_len(k)`;
  - multiplier length: `Cauchy::with_scales`;
  - generator value: `Cauchy::geometric` with a zero generator, which has no
    multiplicative order;
  - arithmetic overflow: `Cauchy::{indexed, geometric}` panic when `k + m`
    overflows `usize` after the capacity check and the wraparound walk have
    passed; the `u128` sum each uses for its own check cannot distinguish
    this on its own.

- **E4 — recoverable, data-dependent construction outcomes.** These return
  `Result`, and each error type implements `core::error::Error`
  unconditionally:
  - `CapacityError` when a construction needs more distinct points than the
    field holds (`Cauchy::indexed`);
  - `CollisionError` when two construction points coincide, carrying the
    axis and index of both repeat positions — also when a position repeats
    within one selection slice of `Cauchy::{submatrix,
    submatrix_inverse_into_scratch, submatrix_row_combinations_into_scratch,
    submatrix_column_coefficients_into_scratch}`, where the indices are
    positions within that slice;
  - `ZeroScaleError` when a Cauchy row or column multiplier is zero,
    carrying the axis and the offending index.
- **Allocator.** Allocation failure is not classified: `Vec` growth aborts
  or panics, so every allocating constructor can panic for lack of memory
  even when its operands satisfy the table.
