# 0006. Pure-std Bi-Level RHEA with Progress-Anchored Value ANFIS

- Status: accepted

To overcome the single-step reactive and multi-Pod coordination ceiling while respecting ADR-0002 and ADR-0003, Stage B introduces a zero-dependency pure-`std` Rolling Horizon Evolutionary Algorithm (`rhea`) crate bundled inside the `< 100,000`-character single-file CodinGame submission (enabled by token-safe source minification and `#[cfg(test)]` stripping in `export`). RHEA optimizes $H = 5$-**Turn** action sequences (including discrete `Boost` and `Shield` mutations masked when unavailable) for both 1v1 and 2v2 matches, warm-started from shifted prior plans and frozen reactive ANFIS policies, using deterministic rollout counts (`40` rollouts/**Turn**) during offline bi-level evolution and an anytime wall-clock budget (`50 ms`/**Turn**) online. At the **Horizon** boundary, `Terminal Value` applies an overwhelming win/timeout override (`±1e9`, disabled during unknown Lap-1 single-**Checkpoint** 1v1 simulation to prevent false lap completion), followed by a strictly monotonic `Race Progress` lead anchor (`100` per **Checkpoint**) plus an unsymmetrized 4-input scalar `Value ANFIS` bounded to `[-40, +40]`. For 2v2 play, RHEA jointly plans both team **Pods** directly over the horizon, acting as a tactical lookahead generalization of ADR-0001's dynamic role assignment while retaining evolved Racer/Blocker ANFIS modules for warm-starts and opponent modeling.

## Considered Options

- Expanding reactive ANFIS directly to 12–18 inputs (`Boost`/`Shield`/teammate/opponent states)
- Hardcoding deeper multi-turn `Boost`/`Shield`/teammate rules outside evolution
- Bundling `rhea` without minifying `export` or relying on external crates

## Consequences

- Unifies multi-turn corner braking, `Boost`/`Shield` tactical combos, enemy collision evasion, and teammate deconfliction under exact physics without violating ADR-0002's `$d \le 4$` rule-grid bound or ADR-0003's pure-`std` mandate.
- Enables offline surrogate-to-online full-budget scaling while guaranteeing CodinGame submission size headroom (`< 95,000` characters) and strict `50 ms` anytime safety below the `75 ms` turn limit.
