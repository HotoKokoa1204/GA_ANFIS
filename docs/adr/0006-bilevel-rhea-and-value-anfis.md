# 0006. Pure-std Bi-Level RHEA with Dual-ANFIS Progress-Anchored Terminal Value

- Status: accepted (refined for dual `V_race` + `V_space` decomposition)

To overcome the single-step reactive and multi-Pod coordination ceiling while respecting ADR-0002 and ADR-0003, Stage B introduces a zero-dependency pure-`std` Rolling Horizon Evolutionary Algorithm (`rhea`) crate bundled inside the `< 100,000`-character single-file CodinGame submission (enabled by token-safe source minification, offline track-generator stripping, and `#[cfg(test)]` removal in `export`). RHEA optimizes $H = 5$-**Turn** action sequences (including unrestricted legal `Shield` and shared-team `Boost` mutations, seeded with temporal shift, reactive ANFIS warm-starts, and unbiased random/factorized trajectories) for both 1v1 and 2v2 matches. Offline bi-level CMA-ES runs deterministic rollout counts (`32`–`40` rollouts/**Turn**) against both reactive baselines and a frozen pure-progress (`V_space = 0`) same-budget RHEA opponent; online play switches to an anytime wall-clock budget (`40`–`50 ms`/**Turn**). At the **Horizon** boundary, `Terminal Value` applies an overwhelming win/timeout override (`±1e9`, disabled during unknown Lap-1 single-**Checkpoint** 1v1 simulation to prevent false lap completion), followed by a strictly monotonic `Race Progress` lead anchor (`100` per **Checkpoint**) plus two additive ADR-0002-compliant zero-order Sugeno ANFIS modules (`82` joint genes total):

1. **`V_race` (`d = 3`, `3x3x3 = 27` rules, `36` genes, output in `[-20, +20]`)**: `(racer_align, net_boost, net_lock_turns)`, where `net_lock_turns = (opp_lock - my_lock) / 6.0` (clamped to `[-1, 1]`) accounts for cumulative `locked_steps_in_horizon + final_cooldown` so early-step `Shield` activations never appear free at the `H = 5` boundary.
2. **`V_space` (`d = 4`, `3x3x2x2 = 36` rules, `46` genes, output in `[-25, +25]`)**: `(d_opp_pods, d_opp_cp1, d_opp_cp2, d_enemy_to_cp1)` computed dynamically at `s_H` from the non-leading allied **Pod** and dynamic leading enemy **Pod**, normalized globally over arena diagonal `20,000` (with zero `4,000`-unit cutoff), clamping `opp_cp2 = opp_cp1` on the enemy's final-lap **Checkpoint**, degrading smoothly to `0.0` in 1v1, and initializing all `36` consequents neutrally to `0.0` so CMA-ES evolves checkpoint-camping or pursuit strategies purely from 2v2 outcomes without human tactical bias. Combined tactical magnitude stays bounded within `±45 < 100` so `Race Progress` crossings always dominate.

## Considered Options

- Expanding reactive ANFIS directly to 12–18 inputs (`Boost`/`Shield`/teammate/opponent states)
- Keeping a single 4D `93`-gene `ValueAnfis` (unable to simultaneously observe both enemies, `opp_cp1`, `opp_cp2`, and shield lockouts under `$d \le 4$`)
- Hardcoding checkpoint-camping or distance-thresholded `Shield` rules outside evolution

## Consequences

- Preserves ADR-0002's `$d \le 4$` interpretability and small parameter count (`82` genes vs `93`) while eliminating the 5-step `Shield` horizon blind spot and `4,000`-unit spatial cutoff.
- Lets checkpoint ambush (`opp_cp1` vs `opp_cp2` via `d_enemy_to_cp1`), multi-enemy disruption, and defensive `Shield` timing emerge strictly through CMA-ES competition against both reactive and RHEA opponents.
