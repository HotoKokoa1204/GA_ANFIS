# 0004. GA Geometric Annealing, Stagnation Recovery, and Track Curriculum Isolation

- Status: accepted

The core `GaEngine` uses normalized progress `p = (gen / max_gens).clamp(0.0, 1.0)` for geometric mutation annealing (`Polynomial` `eta`: `10.0 -> 100.0`; `Gaussian` `sigma`: `0.20 -> 0.01`) and triggers in-place stagnation recovery (after 25 generations without `1e-4` improvement, suppressed in the final 15 generations) replacing non-elite slots with 55% perturbed-elite variants, 20% random individuals, and 20% crossover offspring, all immediately repaired for Ruspini constraints. Track curricula are strictly layered: the baseline 12 tracks remain frozen for fair comparisons, `--tight-hairpins` appends 4 close-range hairpin tracks (1400–2000 spacing) for Gold/leaderboard robustness, `--blind-lap1` suppresses `theta_next` on Lap 1 exclusively for Wood–Silver 1v1 transition training, and `--fuzzy-prior` remains an explicit opt-in seeding 1 exact prior plus 15–20% perturbed variants alongside ~80% random individuals.

## Considered Options

- Constant mutation scale `eta = 20.0` with post-GA local hill climbing
- Pure-random restarts on stagnation or Island Model sub-populations
- Enabling `--fuzzy-prior` or `--blind-lap1` unconditionally by default

## Consequences

- Preserves exact evaluation-budget parity between GA-ANFIS and GA-MLP while enabling coarse early exploration and fine late-stage polishing.
- Keeps formal Gold 2v2 and baseline MLP comparisons free of Lap-1 blind-turn bias or asymmetric prior leakage, while letting opt-in flags showcase white-box prior injection and maximize online leaderboard performance.
