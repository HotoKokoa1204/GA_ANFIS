use anfis::{
    AnfisError, AnfisSpec, MembershipFunction, SugenoAnfis, MAX_TERMINAL_RACE_VALUE,
    MAX_TERMINAL_SPACE_VALUE,
};
use controller::{leading_pod, unit_or_zero, V_MAX};
use sim::{FinishReason, MatchStatus, PodState, SimState, Vec2};

pub const TERMINAL_WIN_SCORE: f64 = 1.0e9;
pub const TERMINAL_TURN_BONUS: f64 = 1.0e3;
pub const PROGRESS_CHECKPOINT_WEIGHT: f64 = 100.0;
pub const PROGRESS_DIST_SCALE: f64 = 20_000.0;
pub const LOCK_TURN_NORM_SCALE: f64 = 6.0;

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

fn team_total_lock_turns(state: &SimState, team: usize, locked_steps_in_horizon: usize) -> usize {
    let final_cd: usize = state
        .pods()
        .iter()
        .filter(|p| p.team == team)
        .map(|p| p.shield_cooldown as usize)
        .sum();
    locked_steps_in_horizon + final_cd
}

/// Extracts the 3 bounded racing features (`[-1, 1]`) for `V_race`:
/// `[racer_align, net_boost, net_lock_turns]`.
pub fn extract_race_features(
    state: &SimState,
    team: usize,
    my_locked_steps: usize,
    opp_locked_steps: usize,
) -> [f64; 3] {
    let cps = &state.track().checkpoints;
    let my_pods: Vec<&PodState> = state.pods().iter().filter(|p| p.team == team).collect();
    let opp_pods: Vec<&PodState> = state.pods().iter().filter(|p| p.team != team).collect();
    let opp_team = opp_pods.first().map_or(1 - team.min(1), |p| p.team);

    let x0_racer_align = match leading_pod(&my_pods, cps) {
        Some(racer) if !cps.is_empty() => {
            let cp1 = cps[racer.next_checkpoint_id % cps.len()];
            let dir1 = unit_or_zero(cp1 - racer.pos);
            let proj = (racer.vel.dot(dir1) / V_MAX).clamp(-1.0, 1.0);
            let heading_bonus =
                (dir1.dot(Vec2::from_angle_deg(racer.angle_deg)) * 0.25).clamp(-0.25, 0.25);
            (proj * 0.8 + heading_bonus).clamp(-1.0, 1.0)
        }
        _ => 0.0,
    };

    let x1_net_boost =
        (team_boost_reserve(state, team) - team_boost_reserve(state, opp_team)).clamp(-1.0, 1.0);

    let my_lock = team_total_lock_turns(state, team, my_locked_steps) as f64;
    let opp_lock = team_total_lock_turns(state, opp_team, opp_locked_steps) as f64;
    let x2_net_lock_turns = ((opp_lock - my_lock) / LOCK_TURN_NORM_SCALE).clamp(-1.0, 1.0);

    [
        if x0_racer_align.is_finite() { x0_racer_align } else { 0.0 },
        if x1_net_boost.is_finite() { x1_net_boost } else { 0.0 },
        if x2_net_lock_turns.is_finite() { x2_net_lock_turns } else { 0.0 },
    ]
}

/// Extracts the 4 arena-wide `[0, 1]` distance features for `V_space` in 2v2:
/// `[d_opp_pods, d_opp_cp1, d_opp_cp2, d_enemy_to_cp1]`.
/// Returns `None` in 1v1 (`my_pods.len() < 2`) so `V_space` degrades smoothly to `0.0`.
pub fn extract_space_features(state: &SimState, team: usize) -> Option<[f64; 4]> {
    let cps = &state.track().checkpoints;
    if cps.is_empty() {
        return None;
    }
    let my_pods: Vec<&PodState> = state.pods().iter().filter(|p| p.team == team).collect();
    if my_pods.len() < 2 {
        return None;
    }
    let opp_pods: Vec<&PodState> = state.pods().iter().filter(|p| p.team != team).collect();
    if opp_pods.is_empty() {
        return None;
    }

    let my_racer = leading_pod(&my_pods, cps)?;
    let my_secondary = my_pods
        .iter()
        .copied()
        .find(|p| p.id != my_racer.id)
        .unwrap_or(my_racer);
    let enemy_leader = leading_pod(&opp_pods, cps)?;

    let mut min_enemy_d = f64::INFINITY;
    let mut sum_enemy_d = 0.0;
    for &enemy in &opp_pods {
        let d = (my_secondary.pos.dist(enemy.pos) / PROGRESS_DIST_SCALE).clamp(0.0, 1.0);
        min_enemy_d = min_enemy_d.min(d);
        sum_enemy_d += d;
    }
    let mean_enemy_d = sum_enemy_d / (opp_pods.len() as f64);
    let d_opp_pods = (0.65 * min_enemy_d + 0.35 * mean_enemy_d).clamp(0.0, 1.0);

    let opp_cp1_idx = enemy_leader.next_checkpoint_id % cps.len();
    let opp_cp1 = cps[opp_cp1_idx];
    // Final-lap guard: when enemy leader is already approaching the final finish checkpoint,
    // clamp opp_cp2 = opp_cp1 rather than pointing toward a non-existent 4th lap.
    let on_final_leg =
        enemy_leader.passed_checkpoints + 1 >= state.track().total_checkpoints();
    let opp_cp2 = if on_final_leg {
        opp_cp1
    } else {
        cps[(opp_cp1_idx + 1) % cps.len()]
    };

    let d_opp_cp1 = (my_secondary.pos.dist(opp_cp1) / PROGRESS_DIST_SCALE).clamp(0.0, 1.0);
    let d_opp_cp2 = (my_secondary.pos.dist(opp_cp2) / PROGRESS_DIST_SCALE).clamp(0.0, 1.0);
    let d_enemy_to_cp1 = (enemy_leader.pos.dist(opp_cp1) / PROGRESS_DIST_SCALE).clamp(0.0, 1.0);

    Some([
        if d_opp_pods.is_finite() { d_opp_pods } else { 0.5 },
        if d_opp_cp1.is_finite() { d_opp_cp1 } else { 0.5 },
        if d_opp_cp2.is_finite() { d_opp_cp2 } else { 0.5 },
        if d_enemy_to_cp1.is_finite() { d_enemy_to_cp1 } else { 0.5 },
    ])
}

/// Progress-anchored dual-ANFIS terminal evaluator (`82` joint genes):
/// `Race Progress` lead (`100` per Checkpoint) + `V_race` (`3D`, `[-20, +20]`) + `V_space` (`4D`, `[-25, +25]`).
#[derive(Debug, Clone, PartialEq)]
pub struct ValueAnfis {
    pub race_anfis: SugenoAnfis,
    pub space_anfis: SugenoAnfis,
}

impl ValueAnfis {
    pub const RACE_GENE_COUNT: usize = 36;
    pub const SPACE_GENE_COUNT: usize = 46;
    pub const GENE_COUNT: usize = Self::RACE_GENE_COUNT + Self::SPACE_GENE_COUNT;

    pub fn from_genes(genes: &[f64]) -> Result<Self, AnfisError> {
        if genes.len() != Self::GENE_COUNT {
            return Err(AnfisError::GeneLengthMismatch {
                expected: Self::GENE_COUNT,
                actual: genes.len(),
            });
        }
        Ok(Self {
            race_anfis: SugenoAnfis::from_genes(
                AnfisSpec::terminal_race(),
                &genes[..Self::RACE_GENE_COUNT],
            )?,
            space_anfis: SugenoAnfis::from_genes(
                AnfisSpec::terminal_space(),
                &genes[Self::RACE_GENE_COUNT..],
            )?,
        })
    }

    pub fn to_genes(&self) -> Vec<f64> {
        let mut out = self.race_anfis.to_genes();
        out.extend(self.space_anfis.to_genes());
        out
    }

    /// Principled `82`-gene baseline prior: `V_race` favors aligned speed, Boost reserve, and
    /// lower engine lock turns; `V_space` starts at strict `0.0` neutrality across all `36` rules.
    pub fn default_prior_genes() -> Vec<f64> {
        let race_spec = AnfisSpec::terminal_race();
        let race_mfs = [
            MembershipFunction::general_signed_3([-0.75, 0.0, 0.75]).unwrap(),
            MembershipFunction::general_signed_3([-0.75, 0.0, 0.75]).unwrap(),
            MembershipFunction::general_signed_3([-0.75, 0.0, 0.75]).unwrap(),
        ];
        let mut race_cons = Vec::with_capacity(race_spec.free_consequent_count());
        for i0 in 0..3 {
            for i1 in 0..3 {
                for i2 in 0..3 {
                    let a0 = (i0 as f64) - 1.0;
                    let a1 = (i1 as f64) - 1.0;
                    let a2 = (i2 as f64) - 1.0;
                    let val = (10.0 * a0 + 5.0 * a1 + 5.0 * a2)
                        .clamp(-MAX_TERMINAL_RACE_VALUE, MAX_TERMINAL_RACE_VALUE);
                    race_cons.push(val);
                }
            }
        }
        let race = SugenoAnfis::new(race_spec, &race_mfs, &race_cons)
            .expect("valid terminal race prior");

        let space_spec = AnfisSpec::terminal_space();
        let space_mfs = [
            MembershipFunction::non_negative_3([0.0, 0.5, 1.0]).unwrap(),
            MembershipFunction::non_negative_3([0.0, 0.5, 1.0]).unwrap(),
            MembershipFunction::non_negative_2([0.0, 1.0]).unwrap(),
            MembershipFunction::non_negative_2([0.0, 1.0]).unwrap(),
        ];
        let space_cons = vec![0.0; space_spec.free_consequent_count()];
        let space = SugenoAnfis::new(space_spec, &space_mfs, &space_cons)
            .expect("valid neutral terminal space prior");

        let mut genes = race.to_genes();
        genes.extend(space.to_genes());
        genes
    }

    /// Scores terminal state `state` for `team` (higher is better).
    ///
    /// Terminal lap wins/losses override all tactical shaping with `±1e9` when `allow_lap_override`
    /// is `true` (must be `false` during unknown Lap-1 1v1 simulation to prevent false lap wins).
    pub fn score_state(&self, state: &SimState, team: usize, allow_lap_override: bool) -> f64 {
        self.score_state_with_lockout(state, team, allow_lap_override, 0, 0)
    }

    /// Scores terminal state `state` after an `H`-step rollout with cumulative Shield lockout counts.
    pub fn score_state_with_lockout(
        &self,
        state: &SimState,
        team: usize,
        allow_lap_override: bool,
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
        let race_feats = extract_race_features(state, team, my_locked_steps, opp_locked_steps);
        let v_race = self
            .race_anfis
            .evaluate(&race_feats)
            .clamp(-MAX_TERMINAL_RACE_VALUE, MAX_TERMINAL_RACE_VALUE);
        let v_space = match extract_space_features(state, team) {
            Some(space_feats) => self
                .space_anfis
                .evaluate(&space_feats)
                .clamp(-MAX_TERMINAL_SPACE_VALUE, MAX_TERMINAL_SPACE_VALUE),
            None => 0.0,
        };
        progress_anchor + v_race + v_space
    }
}
