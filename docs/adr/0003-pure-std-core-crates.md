# 0003. Pure-std Core Crates for Zero-Dependency Single-File Submission

- Status: accepted

The `sim` (exact CodinGame physics) and `anfis` (inference engine) crates must depend solely on Rust `std` with zero external crates, while training and benchmarking dependencies (`rayon`, `rand`, etc.) are isolated to `ga` and experiment crates.

## Considered Options

- Allowing `nalgebra`/`glam`/`serde`/`rand` across all crates and rewriting a separate inference file for CodinGame
- Maintaining a single monolithic `main.rs` with conditional compilation flags

## Consequences

- Eliminates sim-to-submission drift because the exact `anfis` (and optionally `sim` for RHEA) code tested locally is bundled into the `< 100 KB` single-file CodinGame submission via `cg-bundler` or a minimal module stitcher.
- Keeps core math and physics auditable and fast to compile.
