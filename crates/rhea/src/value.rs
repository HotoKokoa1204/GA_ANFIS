use anfis::{AnfisError, AnfisSpec, MembershipFunction, SugenoAnfis, MAX_TERMINAL_VALUE};
use controller::{leading_pod, unit_or_zero, V_MAX};
use sim::{FinishReason, MatchStatus, PodState, SimState, Vec2, SHIELD_LOCKOUT_TURNS};

pub const TERMINAL_WIN_SCORE: f64 = 1.0e9;
pub const TERMINAL_TURN_BONUS: f64 = 1.0e3;
pub const PROGRESS_CHECKPOINT_WEIGHT: f64 = 100.0;
pub const PROGRESS_DIST_SCALE: f64 = 20_000.0;

/// Computes strictly monotonic continuous **Race Progress** for a single Pod across checkpoint crossings.
#[inline]
pub fn continuous_pod_progress(pod: &PodState, checkpoints: &[Vec2]) -> f64 {
    if checkpoints.is_empty() {
        return pod.passed_checkpoints as f64;
    }
    let cp = checkpoints[pod.next_checkpoint_id % checkpoints.len()];
    let dist = pod.pos.dist(cp);
    (pod.passed_checkpoints as f64) - (dist / PROGRESS_DIST_SCALE).min(0.99)
}

/// Returns the leading Pod's continuous **Race Progress** on `team`.
pub fn team_continuous_progress(state: &SimState, team: usize) -> f64 {
    let cps = &state.track().checkpoints;
    state
        .pods()
        .iter()
        .filter(|p| p.team == team)
        .map(|p| continuous_pod_progress(p, cps))
        .fold(f64::NEG_INFINITY, f64::max)
}

fn team_boost_reserve(state: &SimState, team: usize) -> f64 {
    let pods: Vec<&PodState> = state.pods().iter().filter(|p| p.team == team).collect();
    if pods.is_empty() {
        return 0.0;
    }
    if state.config().shared_team_boost {
        if pods.iter().all(|p| !p.boost_used) {
            1.0
        } else {
            0.0
        }
    } else {
        let avail = pods.iter().filter(|p| !p.boost_used).count() as f64;
        avail / (pods.len() as f64)
    }
}

fn team_shield_lock_ratio(
    state: &SimState,
    team: usize,
    horizon: usize,
    locked_steps_in_horizon: usize,
) -> f64 {
    let mut final_cd = 0usize;
    let mut count = 0usize;
    for pod in state.pods().iter().filter(|p| p.team == team) {
        final_cd += pod.shield_cooldown as usize;
        count += 1;
    }
    if count == 0 {
        return 0.0;
    }
    let denom = count * (horizon + SHIELD_LOCKOUT_TURNS as usize).max(1);
    ((locked_steps_in_horizon + final_cd) as f64 / (denom as f64)).clamp(0.0, 1.0)
}

/// Extracts the 4 bounded, NaN-free normalized tactical features (`[-1, 1]`) for `ValueAnfis`
/// from terminal state `state` for `team` without rollout lockout history.
pub fn extract_value_features(state: &SimState, team: usize) -> [f64; 4] {
    extract_value_features_with_lockout(state, team, 0, 0, 0)
}

/// Extracts the 4 bounded normalized tactical features (`[-1, 1]`), incorporating cumulative
/// engine-lockout turns observed during the `horizon`-step rollout so `SHIELD` activations inside
/// early rollout steps remain physically visible even after their 3-turn cooldown expires at `t=H`.
pub fn extract_value_features_with_lockout(
    state: &SimState,
    team: usize,
    horizon: usize,
    my_locked_steps: usize,
    opp_locked_steps: usize,
) -> [f64; 4] {
    let cps = &state.track().checkpoints;
    let my_pods: Vec<&PodState> = state.pods().iter().filter(|p| p.team == team).collect();
    let opp_pods: Vec<&PodState> = state.pods().iter().filter(|p| p.team != team).collect();
    let opp_team = opp_pods.first().map_or(1 - team.min(1), |p| p.team);

    let x0_racer_align = match leading_pod(&my_pods, cps) {
        Some(racer) if !cps.is_empty() => {
            let cp1 = cps[racer.next_checkpoint_id % cps.len()];
            let dir1 = unit_or_zero(cp1 - racer.pos);
            let proj = (racer.vel.dot(dir1) / V_MAX).clamp(-1.0, 1.0);
            let heading_bonus = (dir1.dot(Vec2::from_angle_deg(racer.angle_deg)) * 0.25).clamp(-0.25, 0.25);
            (proj * 0.8 + heading_bonus).clamp(-1.0, 1.0)
        }
        _ => 0.0,
    };

    let chaser = if my_pods.len() >= 2 {
        let my_racer_id = leading_pod(&my_pods, cps).map(|p| p.id);
        my_pods.iter().copied().find(|p| Some(p.id) != my_racer_id)
    } else {
        my_pods.first().copied()
    };

    let x1_opp_disrupt = if !opp_pods.is_empty() && !cps.is_empty() {
        let mut sum_misalign = 0.0;
        let mut sum_prox = 0.0;
        let mut max_prox = 0.0_f64;
        for &enemy in &opp_pods {
            let opp_cp = cps[enemy.next_checkpoint_id % cps.len()];
            let opp_dir = unit_or_zero(opp_cp - enemy.pos);
            let misalign = (-(enemy.vel.dot(opp_dir) / V_MAX)).clamp(-1.0, 1.0);
            sum_misalign += misalign;
            if let Some(c) = chaser {
                let dist = c.pos.dist(enemy.pos);
                let prox = (1.0 - (dist / PROGRESS_DIST_SCALE)).clamp(0.0, 1.0);
                sum_prox += prox;
                max_prox = max_prox.max(prox);
            }
        }
        let n = opp_pods.len() as f64;
        let avg_misalign = sum_misalign / n;
        if chaser.is_some() {
            let avg_prox = sum_prox / n;
            let prox_agg = 0.65 * max_prox + 0.35 * avg_prox;
            let prox_signed = 2.0 * prox_agg - 1.0;
            (0.5 * avg_misalign + 0.5 * prox_signed).clamp(-1.0, 1.0)
        } else {
            avg_misalign.clamp(-1.0, 1.0)
        }
    } else {
        0.0
    };

    let x2_boost_edge = (team_boost_reserve(state, team) - team_boost_reserve(state, opp_team)).clamp(-1.0, 1.0);
    let my_lock = team_shield_lock_ratio(state, team, horizon, my_locked_steps);
    let opp_lock = team_shield_lock_ratio(state, opp_team, horizon, opp_locked_steps);
    let x3_shield_health = (opp_lock - my_lock).clamp(-1.0, 1.0);

    [
        if x0_racer_align.is_finite() { x0_racer_align } else { 0.0 },
        if x1_opp_disrupt.is_finite() { x1_opp_disrupt } else { 0.0 },
        if x2_boost_edge.is_finite() { x2_boost_edge } else { 0.0 },
        if x3_shield_health.is_finite() { x3_shield_health } else { 0.0 },
    ]
}

/// Progress-anchored terminal state evaluator pairing an analytical `Race Progress` lead
/// with an unsymmetrized 4-input scalar `Value ANFIS` bounded to `[-40, +40]`.
#[derive(Debug, Clone, PartialEq)]
pub struct ValueAnfis {
    pub anfis: SugenoAnfis,
}

impl ValueAnfis {
    pub const GENE_COUNT: usize = 93;

    pub fn from_genes(genes: &[f64]) -> Result<Self, AnfisError> {
        Ok(Self {
            anfis: SugenoAnfis::from_genes(AnfisSpec::terminal_value(), genes)?,
        })
    }

    pub fn to_genes(&self) -> Vec<f64> {
        self.anfis.to_genes()
    }

    /// Principled 93-gene baseline prior giving mild positive weights to aligned speed,
    /// enemy disruption, Boost conservation, and un-locked Shield health.
    pub fn default_prior_genes() -> Vec<f64> {
        let spec = AnfisSpec::terminal_value();
        let mfs = [
            MembershipFunction::general_signed_3([-0.75, 0.0, 0.75]).unwrap(),
            MembershipFunction::general_signed_3([-0.75, 0.0, 0.75]).unwrap(),
            MembershipFunction::general_signed_3([-0.75, 0.0, 0.75]).unwrap(),
            MembershipFunction::general_signed_3([-0.75, 0.0, 0.75]).unwrap(),
        ];
        let mut cons = Vec::with_capacity(spec.free_consequent_count());
        for i0 in 0..3 {
            for i1 in 0..3 {
                for i2 in 0..3 {
                    for i3 in 0..3 {
                        let a0 = (i0 as f64) - 1.0;
                        let a1 = (i1 as f64) - 1.0;
                        let a2 = (i2 as f64) - 1.0;
                        let a3 = (i3 as f64) - 1.0;
                        let val = (14.0 * a0 + 10.0 * a1 + 8.0 * a2 + 8.0 * a3)
                            .clamp(-MAX_TERMINAL_VALUE, MAX_TERMINAL_VALUE);
                        cons.push(val);
                    }
                }
            }
        }
        SugenoAnfis::new(spec, &mfs, &cons)
            .expect("valid terminal value prior")
            .to_genes()
    }

    /// Scores terminal state `state` for `team` (higher is better).
    ///
    /// Terminal lap wins/losses override all tactical shaping with `±1e9` when `allow_lap_override`
    /// is `true` (must be `false` during unknown Lap-1 1v1 simulation to prevent false lap wins).
    pub fn score_state(&self, state: &SimState, team: usize, allow_lap_override: bool) -> f64 {
        self.score_state_with_lockout(state, team, allow_lap_override, 0, 0, 0)
    }

    /// Scores terminal state `state` after an `H`-step rollout with cumulative Shield lockout counts.
    pub fn score_state_with_lockout(
        &self,
        state: &SimState,
        team: usize,
        allow_lap_override: bool,
        horizon: usize,
        my_locked_steps: usize,
        opp_locked_steps: usize,
    ) -> f64 {
        let timeout = state.config().timeout_turns;
        if state.turns_without_checkpoint(team) >= timeout {
            return -TERMINAL_WIN_SCORE + TERMINAL_TURN_BONUS * (state.turn() as f64);
        }

        if allow_lap_override {
            if let MatchStatus::Finished {
                winner,
                reason: FinishReason::CompletedLaps,
                finish_turn,
                finish_fraction,
            } = state.status()
            {
                let turn_score = TERMINAL_TURN_BONUS * ((finish_turn as f64) + finish_fraction.clamp(0.0, 1.0));
                if winner == Some(team) {
                    return TERMINAL_WIN_SCORE - turn_score;
                }
                return -TERMINAL_WIN_SCORE + turn_score;
            }
        }

        let opp_team = state
            .pods()
            .iter()
            .find(|p| p.team != team)
            .map_or(1 - team.min(1), |p| p.team);
        let my_prog = team_continuous_progress(state, team);
        let opp_prog = team_continuous_progress(state, opp_team);
        let progress_anchor = if my_prog.is_finite() && opp_prog.is_finite() {
            PROGRESS_CHECKPOINT_WEIGHT * (my_prog - opp_prog)
        } else {
            0.0
        };
        let feats = extract_value_features_with_lockout(
            state,
            team,
            horizon,
            my_locked_steps,
            opp_locked_steps,
        );
        let tactical = self
            .anfis
            .evaluate(&feats)
            .clamp(-MAX_TERMINAL_VALUE, MAX_TERMINAL_VALUE);
        progress_anchor + tactical
    }
}
