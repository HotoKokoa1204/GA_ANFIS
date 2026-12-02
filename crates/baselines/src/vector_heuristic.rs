use controller::{
    blocker_intercept_point, signed_angle_rad, ContinuousControl, Controller, PodObservation, Role,
};
use sim::{
    generate_training_tracks, FinishReason, MatchConfig, MatchStatus, PodState, SimState, Track,
    Vec2, MAX_THRUST, MAX_TURN_DEG,
};

/// Tunable parameters for the handcrafted vector heuristic controller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VectorHeuristicParams {
    /// Velocity compensation gain `k` in `aim = cp1 - k * vel`.
    pub vel_comp_k: f64,
    /// Angle error (deg) at or below which angle-based thrust scaling stays at `1.0`.
    pub turn_full_angle_deg: f64,
    /// Angle error (deg) at or above which angle-based thrust scaling drops to `0.0`.
    pub turn_stop_angle_deg: f64,
    /// Distance to `cp1` below which corner braking engages.
    pub brake_dist: f64,
    /// Minimum next-Checkpoint corner turn angle (deg) that triggers corner braking.
    pub corner_angle_deg: f64,
    /// Minimum thrust fraction `[0, 1]` preserved under maximal corner braking.
    pub corner_min_thrust_factor: f64,
}

impl Default for VectorHeuristicParams {
    fn default() -> Self {
        Self {
            vel_comp_k: 3.0,
            turn_full_angle_deg: 18.0,
            turn_stop_angle_deg: 95.0,
            brake_dist: 1800.0,
            corner_angle_deg: 45.0,
            corner_min_thrust_factor: 0.25,
        }
    }
}

impl VectorHeuristicParams {
    /// Untuned naive pursuit baseline (`k = 0`, no corner braking).
    pub const fn untuned() -> Self {
        Self {
            vel_comp_k: 0.0,
            turn_full_angle_deg: 15.0,
            turn_stop_angle_deg: 90.0,
            brake_dist: 0.0,
            corner_angle_deg: 180.0,
            corner_min_thrust_factor: 1.0,
        }
    }
}

/// Handcrafted vector heuristic baseline (**Racer**: `next_cp - k * vel`, angle scaling,
/// corner braking).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct VectorHeuristicController {
    pub params: VectorHeuristicParams,
}

impl VectorHeuristicController {
    pub const fn new(params: VectorHeuristicParams) -> Self {
        Self { params }
    }

    /// Computes continuous `(delta_angle_deg, thrust)` for the **Racer** role.
    pub fn racer_control(&self, obs: &PodObservation<'_>) -> ContinuousControl {
        let pod = obs.pod();
        let cp1 = obs.cp1();
        let cp2 = obs.cp2();
        let to_cp1 = cp1 - pod.pos;
        let k = finite_or_zero(self.params.vel_comp_k).max(0.0);
        let compensated = (cp1 - pod.vel * k) - pod.pos;
        let aim = if compensated.norm_sq() > 1e-12 {
            compensated
        } else {
            to_cp1
        };

        let (delta_angle_deg, angle_scale) = steering_and_angle_scale(pod, aim, &self.params);

        let d_cp1 = to_cp1.norm();
        let corner_deg = signed_angle_rad(to_cp1, cp2 - cp1).to_degrees().abs();
        let brake_scale = corner_brake_scale(
            d_cp1,
            corner_deg,
            self.params.brake_dist,
            self.params.corner_angle_deg,
            self.params.corner_min_thrust_factor,
        );

        let thrust = ((MAX_THRUST as f64) * angle_scale * brake_scale)
            .round()
            .clamp(0.0, MAX_THRUST as f64) as i32;

        ContinuousControl {
            delta_angle_deg,
            thrust,
        }
    }

    /// Computes continuous `(delta_angle_deg, thrust)` for the simple rule-based **Blocker**.
    pub fn blocker_control(&self, obs: &PodObservation<'_>) -> ContinuousControl {
        let Some(opp) = obs.opponent_racer() else {
            return self.racer_control(obs);
        };
        let pod = obs.pod();
        let intercept = blocker_intercept_point(pod.pos, opp);
        let (delta_angle_deg, angle_scale) =
            steering_and_angle_scale(pod, intercept - pod.pos, &self.params);
        let thrust = ((MAX_THRUST as f64) * angle_scale)
            .round()
            .clamp(0.0, MAX_THRUST as f64) as i32;

        ContinuousControl {
            delta_angle_deg,
            thrust,
        }
    }
}

impl Controller for VectorHeuristicController {
    fn control_continuous(&self, obs: &PodObservation<'_>) -> ContinuousControl {
        match obs.role {
            Role::Racer => self.racer_control(obs),
            Role::Blocker => self.blocker_control(obs),
        }
    }
}

/// Simple rule-based **Blocker** baseline intended for the Stage 2 2v2 mixed opponent pool.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RuleBlockerController {
    inner: VectorHeuristicController,
}

impl RuleBlockerController {
    pub const fn new(params: VectorHeuristicParams) -> Self {
        Self {
            inner: VectorHeuristicController::new(params),
        }
    }
}

impl Controller for RuleBlockerController {
    fn control_continuous(&self, obs: &PodObservation<'_>) -> ContinuousControl {
        self.inner.control_continuous(obs)
    }
}

/// Summary of deterministic parameter tuning for [`VectorHeuristicController`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TuningReport {
    pub params: VectorHeuristicParams,
    pub total_score: f64,
    pub completed_tracks: usize,
    pub baseline_score: f64,
}

/// Evaluates a [`VectorHeuristicController`] in solo time-trials across `tracks`, returning
/// `(total_continuous_score, completed_track_count)` where lower score is faster.
pub fn evaluate_solo_tracks(controller: &VectorHeuristicController, tracks: &[Track]) -> (f64, usize) {
    let config = MatchConfig::default();
    let mut total_score = 0.0;
    let mut completed = 0usize;

    for track in tracks {
        let mut sim = SimState::new_solo(track.clone(), config);
        let max_turns = track.total_checkpoints().saturating_mul(config.timeout_turns) + 16;
        for _ in 0..max_turns {
            if matches!(sim.status(), MatchStatus::Finished { .. }) {
                break;
            }
            let obs = PodObservation::new(&sim, 0, Role::Racer);
            let cmd = controller.decide(&obs);
            sim.advance_turn(&[cmd]);
        }

        match sim.status() {
            MatchStatus::Finished {
                winner: Some(0),
                reason: FinishReason::CompletedLaps,
                finish_turn,
                finish_fraction,
            } => {
                completed += 1;
                total_score += finish_turn as f64 + finish_fraction;
            }
            _ => {
                let pod = &sim.pods()[0];
                let cp = track.checkpoints[pod.next_checkpoint_id % track.checkpoints.len()];
                let dist = pod.pos.dist(cp);
                total_score +=
                    10_000.0 - (pod.passed_checkpoints as f64) * 100.0 + (dist / 10_000.0).min(0.99);
            }
        }
    }

    (total_score, completed)
}

/// Deterministically tunes [`VectorHeuristicParams`] across the provided `tracks` using a coarse
/// grid search followed by coordinate pattern refinement.
pub fn tune_vector_heuristic_on_tracks(tracks: &[Track]) -> TuningReport {
    let (baseline_score, _) = evaluate_solo_tracks(
        &VectorHeuristicController::new(VectorHeuristicParams::untuned()),
        tracks,
    );

    let mut best_params = VectorHeuristicParams::default();
    let (mut best_score, mut best_completed) =
        evaluate_solo_tracks(&VectorHeuristicController::new(best_params), tracks);

    for &k in &[1.5, 2.5, 3.5, 4.5] {
        for &brake_dist in &[1000.0, 1800.0, 2600.0] {
            for &min_factor in &[0.15, 0.35] {
                let cand = VectorHeuristicParams {
                    vel_comp_k: k,
                    brake_dist,
                    corner_min_thrust_factor: min_factor,
                    ..VectorHeuristicParams::default()
                };
                let (score, completed) =
                    evaluate_solo_tracks(&VectorHeuristicController::new(cand), tracks);
                if score < best_score {
                    best_score = score;
                    best_completed = completed;
                    best_params = cand;
                }
            }
        }
    }

    let mut steps = [0.6, 5.0, 10.0, 400.0, 10.0, 0.12];
    for _round in 0..3 {
        let mut improved = true;
        while improved {
            improved = false;
            for (axis, &step) in steps.iter().enumerate() {
                for dir in [-1.0_f64, 1.0_f64] {
                    let cand = perturb_param(best_params, axis, dir * step);
                    let (score, completed) =
                        evaluate_solo_tracks(&VectorHeuristicController::new(cand), tracks);
                    if score + 1e-9 < best_score {
                        best_score = score;
                        best_completed = completed;
                        best_params = cand;
                        improved = true;
                    }
                }
            }
        }
        for s in &mut steps {
            *s *= 0.5;
        }
    }

    TuningReport {
        params: best_params,
        total_score: best_score,
        completed_tracks: best_completed,
        baseline_score,
    }
}

/// Deterministically tunes [`VectorHeuristicParams`] on the 12 shared `sim` training tracks.
pub fn tune_vector_heuristic_default() -> TuningReport {
    let tracks = generate_training_tracks();
    tune_vector_heuristic_on_tracks(&tracks)
}

fn perturb_param(mut p: VectorHeuristicParams, axis: usize, delta: f64) -> VectorHeuristicParams {
    match axis {
        0 => p.vel_comp_k = (p.vel_comp_k + delta).clamp(0.0, 6.0),
        1 => p.turn_full_angle_deg = (p.turn_full_angle_deg + delta).clamp(0.0, 45.0),
        2 => {
            p.turn_stop_angle_deg =
                (p.turn_stop_angle_deg + delta).clamp(p.turn_full_angle_deg + 10.0, 150.0)
        }
        3 => p.brake_dist = (p.brake_dist + delta).clamp(0.0, 4000.0),
        4 => p.corner_angle_deg = (p.corner_angle_deg + delta).clamp(10.0, 135.0),
        5 => p.corner_min_thrust_factor = (p.corner_min_thrust_factor + delta).clamp(0.0, 1.0),
        _ => {}
    }
    p
}

#[inline]
fn steering_and_angle_scale(
    pod: &PodState,
    aim: Vec2,
    params: &VectorHeuristicParams,
) -> (f64, f64) {
    let heading = Vec2::from_angle_deg(pod.angle_deg);
    let raw_delta_deg = finite_or_zero(signed_angle_rad(heading, aim).to_degrees());
    let delta_angle_deg = if !pod.has_oriented {
        raw_delta_deg
    } else {
        raw_delta_deg.clamp(-MAX_TURN_DEG, MAX_TURN_DEG)
    };
    let post_turn_err_deg = if !pod.has_oriented {
        0.0
    } else {
        raw_delta_deg.abs()
    };
    let angle_scale = angle_thrust_scale(
        post_turn_err_deg,
        params.turn_full_angle_deg,
        params.turn_stop_angle_deg,
    );
    (delta_angle_deg, angle_scale)
}

#[inline]
fn finite_or_zero(x: f64) -> f64 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

#[inline]
fn angle_thrust_scale(abs_err_deg: f64, full_deg: f64, stop_deg: f64) -> f64 {
    let full = finite_or_zero(full_deg).clamp(0.0, 180.0);
    let stop = finite_or_zero(stop_deg).clamp(full + 1e-6, 180.0);
    if abs_err_deg <= full {
        1.0
    } else if abs_err_deg >= stop {
        0.0
    } else {
        (1.0 - (abs_err_deg - full) / (stop - full)).clamp(0.0, 1.0)
    }
}

#[inline]
fn corner_brake_scale(
    d_cp1: f64,
    corner_deg: f64,
    brake_dist: f64,
    corner_angle_deg: f64,
    min_factor: f64,
) -> f64 {
    if brake_dist <= 0.0 || d_cp1 >= brake_dist || corner_deg <= corner_angle_deg {
        return 1.0;
    }
    let dist_ratio = (1.0 - d_cp1 / brake_dist).clamp(0.0, 1.0);
    let denom = (180.0 - corner_angle_deg).max(1.0);
    let corner_ratio = ((corner_deg - corner_angle_deg) / denom).clamp(0.0, 1.0);
    let min_f = finite_or_zero(min_factor).clamp(0.0, 1.0);
    (1.0 - dist_ratio * corner_ratio * (1.0 - min_f)).clamp(min_f, 1.0)
}
