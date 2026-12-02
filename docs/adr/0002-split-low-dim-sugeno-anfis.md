# 0002. Split Low-Dimensional Zero-Order Sugeno ANFIS with Symmetry Compression

- Status: accepted

Each ANFIS controller is strictly bounded to at most 4 inputs ($d \le 4$) and 81 full-grid rules with Ruspini triangular membership functions. Because steering and thrust rely on different physical cues, they are split into separate Steering (odd-symmetric signed inputs, zero-locked center rule) and Thrust (non-negative even inputs) ANFIS controllers rather than combined into one 5–6D network.

## Considered Options

- Single joint 5–6D ANFIS outputting both steering angle and thrust
- Sparse/clustered rule base with arbitrary $K$ rules instead of full-grid Ruspini partition

## Consequences

- Prevents exponential rule explosion ($m^d$), preserves complete state-space coverage with zero dead zones, and keeps 3D control surfaces directly inspectable.
- Odd-symmetry parameter tying cuts Steering trainable parameters roughly in half and guarantees zero straight-line drift.
