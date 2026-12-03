//! Closed-form Cauchy inverse versus the general `Ple` inverse.
//!
//! The O(k²) claim is only worth making if the closed form actually beats the
//! O(k³) elimination across the useful range. Both paths compute a full
//! `k × k` inverse from scratch; the numbers land in `BENCHMARKS.md`.

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use fgf::{
    FiniteField,
    binary::{AES, Polynomial},
};
use gfm::dense::{Matrix, Ple};
use std::hint::black_box;
use structmat::Cauchy;

/// GF(2^8) under the AES polynomial `0x11B`, the wire field of the
/// characteristic-two fixtures.
type Gf8B = FiniteField<2, 8, Polynomial<AES>>;

fn cauchy_inverse(c: &mut Criterion) {
    let mut group = c.benchmark_group("cauchy_inverse");
    for k in [4usize, 8, 16, 32, 48, 64] {
        let cauchy = Cauchy::<Gf8B>::indexed(k, k).expect("2k <= 256");
        let mut mat = Matrix::<Gf8B>::zeros(k, k).unwrap();
        cauchy.materialize_into(&mut mat);
        let mut out = Matrix::<Gf8B>::zeros(k, k).unwrap();

        group.bench_with_input(BenchmarkId::new("closed_form", k), &k, |b, _| {
            b.iter(|| {
                cauchy.inverse_into(&mut out);
                black_box(&out);
            });
        });
        group.bench_with_input(BenchmarkId::new("ple", k), &k, |b, _| {
            b.iter(|| {
                let ple = Ple::decompose(mat.clone());
                ple.inverse_into(&mut out).unwrap();
                black_box(&out);
            });
        });
    }
    group.finish();
}

criterion_group!(benches, cauchy_inverse);
criterion_main!(benches);
