# Crate-specific values for the shared `justfile`, which is vendored verbatim
# from the ecosystem's canonical copy and must not be edited here. Recipes
# unique to structmat belong in this file and are documented in `AGENTS.md`.

CRATE := 'structmat'
MSRV := '1.93'

# Empty: the crate owns no dispatch surface, so there is nothing to re-run per
# backend tier.
TIERS := ''

# `cargo miri test` argument sets, one per line. Empty when the crate declares
# no unsafe surface, in which case `just unsafe-check` reports and skips.
MIRI := ''

# Coverage exclusions for code that cannot execute on a CI host. Empty means
# every line of the crate counts.
COV_IGNORE := ''

# Build the `no_std` closure on one target CI cannot execute: the
# other-architecture target or the wasm target.
[group('test')]
cross-target TARGET:
    cargo build --target {{TARGET}} --no-default-features

# Both foreign targets, one after the other.
[group('test')]
cross:
    just cross-target aarch64-unknown-linux-gnu
    just cross-target wasm32-unknown-unknown

# `butterfly-fft` must not enter the normal build graph under any feature
# set: `poly-ring`'s optional `fft` feature stays off (non-negotiable 3).
[group('lint')]
dep-graph:
    #!/usr/bin/env bash
    set -euo pipefail
    check() {
        local tree
        if [[ -n "$1" ]]; then
            tree=$(cargo tree -e normal "$1")
        else
            tree=$(cargo tree -e normal)
        fi
        if grep -q 'butterfly-fft v' <<<"$tree"; then
            echo "butterfly-fft in the normal graph ($2)" >&2
            exit 1
        fi
    }
    check "--no-default-features" "--no-default-features"
    check "" "default features"
    check "--all-features" "--all-features"
    echo "butterfly-fft is in no normal build graph"
