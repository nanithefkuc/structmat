# `structmat` Unsafe Residue Ledger

Library code in `src/` enforces `#![forbid(unsafe_code)]` at the crate root and
owns zero `unsafe`: every operation is scalar over `fgf` elements, with no
backend detection and no dispatch surface. `benches/` contains no `unsafe`
either.

The sole surviving `unsafe` residue in the repository is the trait-mandated
`GlobalAlloc` surface of the test-only counting allocator used to prove
steady-state zero-allocation guarantees for the scratch forms. Any new `unsafe`
requires a per-item `#[allow(unsafe_code)]`, an adjacent `SINCE–THUS` safety
proof, and an entry here.

| Where | Why unsafe remains |
| --- | --- |
| `tests/common/zero_alloc.rs`: `CountingAllocator` (`GlobalAlloc`) | Test-only allocation counter proving steady-state zero allocation across the slice-level cores, whole-matrix forms, and submatrix forms. Every callback forwards unchanged pointers and layouts to `std::alloc::System` and only increments the counter on the tracking thread. |

`MIRI` is empty: the library owns no `unsafe`, so `just validate miri` reports
and skips.
