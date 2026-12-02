# 0005. Dynamic CRN Track Curricula, Hall-of-Fame Self-Play, and Constrained CMA-ES

- Status: accepted

Stage A strengthens offline evolution through three opt-in mechanisms that preserve the frozen 12-track and 24-track evaluation baselines from ADR-0004: (1) Common Random Numbers (`CRN`) dynamic track mini-batches rotated every `K = 5` generations from a seed namespace disjoint from unseen evaluation tracks (including compact 3-Checkpoint tight-reversal triangles), forcing mandatory re-evaluation of retained elites and `best_so_far` upon each rotation and selecting the final champion on an independent fixed validation track suite; (2) a sliding-window Hall-of-Fame league combining fixed baseline anchors with an early milestone and recent champions; and (3) a constrained `(mu/mu_w, lambda)` CMA-ES optimizer aligned by total evaluation count (`max_evals`), using repaired-gene evaluation plus directional quadratic repair penalty, covariance symmetrization, and lower eigenvalue clamping (`>= 1e-12`).

## Considered Options

- Keeping static 12/16-track training indefinitely and adding post-GA random restarts
- Unconstrained sigmoid mapping for CMA-ES gene bounds
- Pure same-generation round-robin self-play without fixed anchors or sliding Hall-of-Fame
- Aligning CMA-ES and GA by generation count instead of total fitness evaluations

## Consequences

- Prevents track memorization, eliminates stale-fitness elite lock-in across rotations, and resists intransitive cycling in 2v2 opponent matchups.
- Avoids sigmoid boundary gradient collapse when optimal ANFIS rules saturate near `0` or `1`, while keeping CMA-ES numerically stable and strictly comparable against SBX-GA at equal evaluation budgets.
