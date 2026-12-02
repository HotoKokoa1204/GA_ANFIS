use sim::{Action, PodCommand, PodState, SimState, Vec2, MAX_THRUST, MAX_TURN_DEG};

use crate::features::{extract_blocker_features, extract_racer_features, BlockerFeatures, RacerFeatures};
use crate::role::{leading_pod, Role};
use crate::triggers::resolve_action;

/// Projection distance (in `[5000, 10000]`) for converting steering angle deltas into integer
/// `(target_x, target_y)` commands without integer quantization error.
pub const STEERING_PROJECTION_DIST: f64 = 8000.0;

/// Continuous steering & thrust command emitted prior to integer projection and Boost/Shield triggers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ContinuousControl {
    pub delta_angle_deg: f64,
    pub thrust: i32,
}

/// Read-only view of the arena centered on a single Pod and its assigned [`Role`].
#[derive(Debug, Clone, Copy)]
pub struct PodObservation<'a> {
    pub state: &'a SimState,
    pub pod_idx: usize,
    pub role: Role,
}

impl<'a> PodObservation<'a> {
    #[inline]
    pub const fn new(state: &'a SimState, pod_idx: usize, role: Role) -> Self {
        Self {
            state,
            pod_idx,
            role,
        }
    }

    #[inline]
    pub fn pod(&self) -> &'a PodState {
        &self.state.pods()[self.pod_idx]
    }

    #[inline]
    pub fn turn(&self) -> usize {
        self.state.turn()
    }

    #[inline]
    pub fn checkpoints(&self) -> &'a [Vec2] {
        &self.state.track().checkpoints
    }

    /// Next target Checkpoint `cp1` for this Pod.
    #[inline]
    pub fn cp1(&self) -> Vec2 {
        let cps = self.checkpoints();
        if cps.is_empty() {
            return self.pod().pos;
        }
        cps[self.pod().next_checkpoint_id % cps.len()]
    }

    /// Following Checkpoint `cp2` after `cp1` for this Pod.
    #[inline]
    pub fn cp2(&self) -> Vec2 {
        let cps = self.checkpoints();
        if cps.is_empty() {
            return self.pod().pos;
        }
        cps[(self.pod().next_checkpoint_id + 1) % cps.len()]
    }

    /// Extracts normalized deduplicated Racer polar features for this Pod.
    #[inline]
    pub fn racer_features(&self) -> RacerFeatures {
        extract_racer_features(self.pod(), self.cp1(), self.cp2())
    }

    /// Identifies the opponent team's leading Pod (**Racer**) by Race Progress, if any opponent exists.
    pub fn opponent_racer(&self) -> Option<&'a PodState> {
        let my_team = self.pod().team;
        let opponents: Vec<&PodState> = self
            .state
            .pods()
            .iter()
            .filter(|p| p.team != my_team)
            .collect();
        leading_pod(&opponents, self.checkpoints())
    }

    /// Returns the next Checkpoint position for an opponent Pod.
    #[inline]
    pub fn opponent_next_cp(&self, opp: &PodState) -> Vec2 {
        let cps = self.checkpoints();
        if cps.is_empty() {
            return opp.pos;
        }
        cps[opp.next_checkpoint_id % cps.len()]
    }

    /// Extracts normalized deduplicated Blocker polar features relative to the opponent's Racer.
    pub fn blocker_features(&self) -> Option<BlockerFeatures> {
        let opp = self.opponent_racer()?;
        Some(extract_blocker_features(
            self.pod(),
            opp,
            self.opponent_next_cp(opp),
        ))
    }
}

/// Projects a [`ContinuousControl`] into an integer `(target_x, target_y, Action::Thrust)` command,
/// clamping `delta_angle_deg` to `[-18°, +18°]` once oriented (`pod.has_oriented == true`) and
/// preserving unrestricted initial orientation on Turn `0` (`!pod.has_oriented`).
pub fn project_pod_command(pod: &PodState, control: ContinuousControl) -> PodCommand {
    let delta = if !pod.has_oriented {
        if control.delta_angle_deg.is_finite() {
            control.delta_angle_deg
        } else {
            0.0
        }
    } else if control.delta_angle_deg.is_finite() {
        control.delta_angle_deg.clamp(-MAX_TURN_DEG, MAX_TURN_DEG)
    } else {
        0.0
    };
    let target_angle = pod.angle_deg + delta;
    let target = pod.pos + Vec2::from_angle_deg(target_angle) * STEERING_PROJECTION_DIST;
    let thrust = control.thrust.clamp(0, MAX_THRUST);
    PodCommand::new(
        target.x.round() as i32,
        target.y.round() as i32,
        Action::Thrust(thrust),
    )
}

/// Unified Pod controller boundary shared by GA-ANFIS, Vector Heuristic, and GA-MLP.
pub trait Controller {
    /// Computes continuous `(delta_angle_deg, thrust)` for the observed Pod.
    ///
    /// Once oriented (`pod.has_oriented`), `delta_angle_deg` should be clamped to `[-18°, +18°]`
    /// and `thrust` to `0..=100`.
    fn control_continuous(&self, obs: &PodObservation<'_>) -> ContinuousControl;

    /// Converts continuous control to a projected `PodCommand` and applies the shared
    /// deterministic `Boost` / `Shield` triggers.
    fn decide(&self, obs: &PodObservation<'_>) -> PodCommand {
        let continuous = self.control_continuous(obs);
        let base_cmd = project_pod_command(obs.pod(), continuous);
        resolve_action(obs.state, obs.pod_idx, obs.role, base_cmd)
    }
}
