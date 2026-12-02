# 0001. Staged Role Training and Dynamic Role Assignment

- Status: accepted

Each team fields two Pods (Racer and Blocker) whose control objectives differ fundamentally. At runtime, roles are assigned dynamically every turn based on Race Progress (the leading Pod becomes Racer, the trailing Pod becomes Blocker). During offline evolution, training is staged: Stage 1 evolves the Racer controller in solo time-trial, and Stage 2 freezes the best Stage 1 Racer while evolving the Blocker controller in 2v2 matches against a mixed opponent pool.

## Considered Options

- Joint simultaneous co-evolution of both Racer and Blocker chromosomes
- Static fixed roles assigned at match start
- Single shared ANFIS for both Pods

## Consequences

- Halves the search space per GA stage and prevents early Blocker instability from corrupting Racer evolution.
- Dynamic role switching recovers seamlessly when the trailing Pod overtakes or the leading Pod is knocked off-line.
