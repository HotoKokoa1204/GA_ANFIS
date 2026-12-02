# GA-ANFIS Racing Control

Domain terminology for continuous-physics two-pod racing and interception in CodinGame Mad Pod Racing.

## Language

**Pod**:
A racing craft in the arena; each team fields two **Pods** per match.
_Avoid_: Ship, vehicle, agent, car

**Racer**:
The **Pod** on a team currently leading in **Race Progress**, responsible for clearing **Checkpoints** as fast as possible.
_Avoid_: Runner, striker, lead pod

**Blocker**:
The **Pod** on a team currently trailing in **Race Progress**, responsible for intercepting the opponent's **Racer**.
_Avoid_: Defender, chaser, interceptor

**Checkpoint**:
A circular waypoint on the track that a **Racer** must pass through in sequence to advance **Race Progress**.
_Avoid_: Gate, target, waypoint

**Race Progress**:
A team's or **Pod**'s monotonic advancement along the ordered **Checkpoints** across laps.
_Avoid_: Score, lap count

**Turn**:
A single discrete simulation step in which each **Pod** issues a target heading and thrust (or special action) and physics resolves continuously.
_Avoid_: Tick, frame, step

**Boost**:
A single-use per-match **Pod** action that replaces normal thrust with maximum acceleration impulse for one **Turn**.
_Avoid_: Nitro, turbo

**Shield**:
A defensive **Pod** action that raises effective collision mass tenfold for one **Turn** at the cost of zero thrust for that **Turn** and the next three **Turns**.
_Avoid_: Guard, armor
