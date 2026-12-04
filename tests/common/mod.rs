//! Shared test helpers. The fixed-seed LCG noise convention mirrors `fgf`'s
//! kernel tests: deterministic bytes, no `rand`, same stream everywhere.

/// `len` deterministic pseudo-random bytes from `seed`.
pub fn noise(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed | 1;
    (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            (state >> 33) as u8
        })
        .collect()
}
