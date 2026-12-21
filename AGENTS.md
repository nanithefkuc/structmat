# AGENTS.md — `structmat`

Crate-local operating guide for `structmat` (shared ecosystem rules live in
root `AGENTS.md`, `RULES.md`, and `CONTRIBUTING.md`).

- **Unsafe residue ledger:** `UNSAFE.md`
- **Branch model & contribution rules:** `CONTRIBUTING.md`
- **Public measurements:** `BENCHMARKS.md`
- **Tooling scripts & constants:** `scripts/common.sh` (`scripts/{api,bench,checks,coverage}.sh`)

---

## Scope & Tooling Quick Start

`structmat` builds displacement-structured matrices (`Cauchy`, `Vandermonde`)
and inverts them in closed form. Field arithmetic comes from `fgf` and dense
storage and `Ple` elimination from `gfm`; `poly-ring` remains in the manifest
with `default-features = false` so `butterfly-fft` never enters normal builds.
Never re-host any of them.

Run all build, test, and benchmark commands on a remote compute node (`U1`);
run `just --list` for the exact recipe surface:

- `just doctor` — verify required tools and MSRV (`1.93`, edition 2024).
- `just test [ARGS]` — host test suite (scalar-only; no dispatch tiers).
- `just validate` / `just validate <check>` — full PR gate or single check
  (`lint`, `doc`, `deps`, `dep-graph`, `features`, `miri`, `coverage`,
  `coverage-html`, `api`, `msrv`, `cross`, `package`, `publish-dry`).
- `just api-update` — regenerate the committed `api/` inventory (only inside
  an authorized API change).
- `just bench <mode> [ARGS]` — crate benchmarks (pin to `ETALE_CORE` under
  `etale-bench` per `B2`); modes in `scripts/bench.sh`.

Normal `cargo` commands are fine for fast inner-loop work.

---

## Closed Public Module Surface (`A1`, `A2`)

The stable module set is closed for 1.x: `{crate root, internals}`. The crate
root re-exports every stable item; `src/internals.rs` is the feature-gated,
re-export-only facade with no stability promise.

**Placement rules (first match):**
1. Structured matrix, closed-form inverse/product kernel, submatrix selection,
   scratch-size query (`cauchy_scratch_len`, `vandermonde_scratch_len`), or
   shared generic element op → crate root.
2. Benchmark/experiment slice-level form → `internals`.
3. Condition-specific error type → crate root.
4. Otherwise → stop and ask the maintainer.

**Surface constraints:**
- Subtrees use module-named parent files beside their directories (`src/cauchy.rs`
  + `src/cauchy/{descriptor,inverse}.rs`), with no `mod.rs`.
- `Clone` on `Cauchy` and `Vandermonde` is manual `impl<F: Field>` so `F: Clone`
  never leaks into the API inventory.
- Stable APIs expose no backend facts, thresholds, or kernel names (`A2`).

---

## Error Classification (`A3`)

Changing any row is a breaking API change:

| Check | Class |
| --- | --- |
| Compile-time const assertions / type-dependent runtime checks | `E1` / `E2` (none) |
| Coefficient index queries (`Cauchy::coefficient`, `Vandermonde::coefficient`) | `E3` (runtime panic) |
| Output shapes, slice lengths, scratch size (`< cauchy_scratch_len(k)`), selection bounds, `with_scales` length, zero generator in `Cauchy::geometric`, `k + m` `usize` overflow | `E3` (runtime panic before writes) |
| More distinct points needed than field holds (`Cauchy::indexed`) | `E4` (`Result<_, CapacityError>`) |
| Coinciding construction points or repeated selection position | `E4` (`Result<_, CollisionError>`) |
| Zero Cauchy row or column multiplier | `E4` (`Result<_, ZeroScaleError>`) |

Every `E4` error derives `Debug, Clone, Copy, PartialEq, Eq`, implements manual
`Display` and unconditional `core::error::Error`. Allocator/OOM failure is
unclassified.

---

## Domain Invariants (Frozen for 1.x)

- **Closed forms only:** Invert via structure, never by hosting `gfm`'s
  elimination; differential tests against `gfm::dense::Ple` keep both honest.
- **Vandermonde warning stays:** Document that raw Vandermonde submatrices can
  be singular and keep the concrete singular-submatrix witness test.
- **`inv(0) == 0` is inherited:** Test pivots with `is_zero()`, never division.
- **Dependencies & layering:** Three-component SemVer caret floors on `fgf`,
  `gfm`, and `poly-ring` (`default-features = false` so `poly-ring/fft` and
  `butterfly-fft` never enter the normal build graph — enforced by
  `just validate dep-graph`). Never depend directly on `butterfly-fft`,
  `simdispatch`, or `archmage`.
- **Scalar-only & `no_std`:** `default = ["std"]`; no `simd` feature, no
  kernels, no dispatch surface (`TIERS` is empty).
- **Unsafe / Miri / Coverage:** Library code enforces `#![forbid(unsafe_code)]`
  (`MIRI` is empty; see `UNSAFE.md` for `tests/common/zero_alloc.rs`).
  `COV_IGNORE` is empty (≥95% line coverage).
- **Benchmarks (`B1–B5`):** `cauchy_inverse` compares the closed form against
  `gfm::dense::Ple`; numbers live only in `BENCHMARKS.md`.
