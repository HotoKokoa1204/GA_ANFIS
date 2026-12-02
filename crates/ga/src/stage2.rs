use std::sync::Arc;

use anfis::AnfisError;
use baselines::{
    MlpController, MlpError, MlpSpec, RoleMlp, RuleBlockerController, VectorHeuristicController,
    VectorHeuristicParams,
};
use controller::{
    AnfisController, ContinuousControl, Controller, PodObservation, RoleAnfis, TeamController,
};
use sim::{
    generate_training_tracks, Action, FinishReason, MatchConfig, MatchStatus, PodCommand, SimState,
    Track,
};

use crate::engine::{
    AnfisRepair, Evaluator, GaConfig, GaEngine, GaResult, GeneRepair, GenerationStats, NoopRepair,
};

const ARENA_DIAGONAL_SCALE: f64 = 20_000.0;

#[derive(Clone, Copy)]
struct ControllerRef<'a, C: ?Sized>(&'a C);

impl<C: Controller + ?Sized> Controller for ControllerRef<'_, C> {
    #[inline]
    fn control_continuous(&self, obs: &PodObservation<'_>) -> ContinuousControl {
        self.0.control_continuous(obs)
    }

    #[inline]
    fn decide(&self, obs: &PodObservation<'_>) -> PodCommand {
        self.0.decide(obs)
    }
}

/// Configuration and fitness weights for Stage 2 2v2 **Blocker** evaluation.
///
/// Fitness is minimized: lower values are better. Match outcome and net **Race Progress** lead
/// dominate, while opponent delay and allied friendly-fire collisions act as secondary shaping.
#[derive(Debug, Clone, PartialEq)]
pub struct Stage2Config {
    /// Maximum turns simulated per 2v2 match before scoring as a draw.
    pub max_turns_per_match: usize,
    /// Primary outcome weight: `-outcome_weight` for a win, `+outcome_weight` for a loss.
    pub outcome_weight: f64,
    /// Primary net Race Progress lead weight applied to normalized lead `(team0 - team1) / total_cps`.
    pub progress_lead_weight: f64,
    /// Secondary shaping reward weight for delaying opponent progress / finish time.
    pub opponent_delay_weight: f64,
    /// Secondary shaping penalty per collision between Team 0's allied Pods.
    pub friendly_fire_collision_penalty: f64,
    /// Secondary shaping penalty scaled by `relative_speed / 1000.0` for allied collisions.
    pub friendly_fire_speed_penalty: f64,
    /// Simulator match configuration (100-turn no-checkpoint timeout by default).
    pub match_config: MatchConfig,
}

impl Default for Stage2Config {
    fn default() -> Self {
        Self {
            max_turns_per_match: 600,
            outcome_weight: 1_000.0,
            progress_lead_weight: 200.0,
            opponent_delay_weight: 20.0,
            friendly_fire_collision_penalty: 15.0,
            friendly_fire_speed_penalty: 5.0,
            match_config: MatchConfig::default(),
        }
    }
}

/// Archetypes in the Stage 2 mixed opponent pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OpponentKind {
    /// Frozen Stage 1 **Racer** paired with handcrafted [`RuleBlockerController`].
    RacerWithRuleBlocker,
    /// Dual frozen Stage 1 **Racers** (both opponent Pods race).
    DualRacers,
    /// Tuned handcrafted [`VectorHeuristicController`] baseline for both opponent roles.
    TunedVectorBaseline,
}

/// One 2v2 opponent team configuration in the Stage 2 mixed opponent pool.
#[derive(Clone)]
pub struct OpponentEntry {
    pub kind: OpponentKind,
    pub label: String,
    pub racer: Arc<dyn Controller + Send + Sync>,
    pub blocker: Arc<dyn Controller + Send + Sync>,
}

impl std::fmt::Debug for OpponentEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpponentEntry")
            .field("kind", &self.kind)
            .field("label", &self.label)
            .finish()
    }
}

impl OpponentEntry {
    pub fn new(
        kind: OpponentKind,
        label: impl Into<String>,
        racer: impl Controller + Send + Sync + 'static,
        blocker: impl Controller + Send + Sync + 'static,
    ) -> Self {
        Self {
            kind,
            label: label.into(),
            racer: Arc::new(racer),
            blocker: Arc::new(blocker),
        }
    }
}

/// Builds the 3-archetype Stage 2 mixed opponent pool from a frozen Stage 1 **Racer** and tuned
/// handcrafted vector heuristic parameters.
pub fn build_mixed_opponent_pool<R>(
    frozen_racer: R,
    tuned_vector_params: VectorHeuristicParams,
) -> Vec<OpponentEntry>
where
    R: Controller + Send + Sync + Clone + 'static,
{
    let rule_blocker = RuleBlockerController::new(tuned_vector_params);
    let vector_ctrl = VectorHeuristicController::new(tuned_vector_params);
    vec![
        OpponentEntry::new(
            OpponentKind::RacerWithRuleBlocker,
            "frozen_racer+rule_blocker",
            frozen_racer.clone(),
            rule_blocker,
        ),
        OpponentEntry::new(
            OpponentKind::DualRacers,
            "dual_frozen_racers",
            frozen_racer.clone(),
            frozen_racer,
        ),
        OpponentEntry::new(
            OpponentKind::TunedVectorBaseline,
            "tuned_vector_baseline",
            vector_ctrl,
            vector_ctrl,
        ),
    ]
}

/// Outcome and fitness breakdown for a single 2v2 Stage 2 match.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatchEvalResult {
    pub track_index: usize,
    pub opponent_kind: OpponentKind,
    pub swapped: bool,
    pub winner: Option<usize>,
    pub reason: Option<FinishReason>,
    pub turns_played: usize,
    pub finish_fraction: f64,
    pub team0_progress: f64,
    pub team1_progress: f64,
    pub net_progress_lead: f64,
    pub opponent_delay_score: f64,
    pub friendly_fire_collisions: usize,
    pub friendly_fire_impact_speed: f64,
    pub enemy_blocker_collisions: usize,
    pub fitness: f64,
}

/// Aggregated Stage 2 evaluation report across all `(track, opponent, start_order)` matches.
#[derive(Debug, Clone, PartialEq)]
pub struct Stage2Report {
    pub total_fitness: f64,
    pub matches_played: usize,
    pub wins: usize,
    pub draws: usize,
    pub losses: usize,
    pub total_friendly_fire_collisions: usize,
    pub match_results: Vec<MatchEvalResult>,
}

impl Stage2Report {
    pub fn mean_fitness(&self) -> f64 {
        if self.matches_played == 0 {
            f64::INFINITY
        } else {
            self.total_fitness / (self.matches_played as f64)
        }
    }

    pub fn win_rate(&self) -> f64 {
        if self.matches_played == 0 {
            0.0
        } else {
            (self.wins as f64) / (self.matches_played as f64)
        }
    }
}

/// Evaluates a single 2v2 match between Team 0 (`team0_racer`, `team0_blocker`) and Team 1
/// (`opp_racer`, `opp_blocker`) on `track` with optional swapped starting positions.
#[allow(clippy::too_many_arguments)]
pub fn evaluate_2v2_match<R, B, OR, OB>(
    track: &Track,
    swapped: bool,
    team0_racer: &R,
    team0_blocker: &B,
    opp_racer: &OR,
    opp_blocker: &OB,
    opponent_kind: OpponentKind,
    track_index: usize,
    config: &Stage2Config,
) -> MatchEvalResult
where
    R: Controller + ?Sized,
    B: Controller + ?Sized,
    OR: Controller + ?Sized,
    OB: Controller + ?Sized,
{
    let mut state = if swapped {
        SimState::new_2v2_swapped(track.clone(), config.match_config)
    } else {
        SimState::new_2v2(track.clone(), config.match_config)
    };
    let mut team0 = TeamController::new(0, ControllerRef(team0_racer), ControllerRef(team0_blocker));
    let mut team1 = TeamController::new(1, ControllerRef(opp_racer), ControllerRef(opp_blocker));

    let mut friendly_fire_collisions = 0usize;
    let mut friendly_fire_impact_speed = 0.0_f64;
    let mut enemy_blocker_collisions = 0usize;
    let mut status = state.status();

    for _ in 0..config.max_turns_per_match {
        if matches!(status, MatchStatus::Finished { .. }) {
            break;
        }
        let cmds0 = team0.decide_team(&state);
        let cmds1 = team1.decide_team(&state);
        let team0_racer_id = team0.role_assigner().current_racer_id();

        let mut commands = vec![PodCommand::new(0, 0, Action::Thrust(0)); state.pods().len()];
        for (idx, cmd) in cmds0.into_iter().chain(cmds1) {
            commands[idx] = cmd;
        }

        let turn_res = state.advance_turn(&commands);
        let pods = state.pods();
        for col in &turn_res.events.collisions {
            let ta = pods[col.pod_a].team;
            let tb = pods[col.pod_b].team;
            if ta == 0 && tb == 0 {
                friendly_fire_collisions += 1;
                friendly_fire_impact_speed += col.relative_speed;
            } else if (ta == 0 && tb == 1) || (ta == 1 && tb == 0) {
                let t0_idx = if ta == 0 { col.pod_a } else { col.pod_b };
                if Some(pods[t0_idx].id) != team0_racer_id {
                    enemy_blocker_collisions += 1;
                }
            }
        }

        status = turn_res.status;
        if matches!(status, MatchStatus::Finished { .. }) {
            break;
        }
    }

    let (winner, reason, turns_played, finish_fraction) = match status {
        MatchStatus::Finished {
            winner,
            reason,
            finish_turn,
            finish_fraction,
        } => (winner, Some(reason), finish_turn + 1, finish_fraction),
        MatchStatus::Ongoing => (None, None, state.turn(), 1.0),
    };

    let total_cps = track.total_checkpoints().max(1) as f64;
    let team0_progress = team_progress(&state, 0, winner, reason, finish_fraction);
    let team1_progress = team_progress(&state, 1, winner, reason, finish_fraction);
    let net_progress_lead = team0_progress - team1_progress;
    let net_progress_ratio = (net_progress_lead / total_cps).clamp(-1.5, 1.5);
    let team1_progress_ratio = (team1_progress / total_cps).clamp(0.0, 1.5);

    let outcome_term = match winner {
        Some(0) => -config.outcome_weight,
        None => 0.0,
        Some(_) => config.outcome_weight,
    };
    let progress_term = -config.progress_lead_weight * net_progress_ratio;

    let max_turns = config.max_turns_per_match.max(1) as f64;
    let delay_for_loss = if winner == Some(1) {
        (turns_played as f64 / max_turns).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let opponent_delay_score = (1.0 - team1_progress_ratio).clamp(0.0, 1.0) + delay_for_loss;
    let delay_term = -config.opponent_delay_weight * opponent_delay_score;

    let friendly_fire_term = config.friendly_fire_collision_penalty
        * (friendly_fire_collisions as f64)
        + config.friendly_fire_speed_penalty * (friendly_fire_impact_speed / 1_000.0);

    let fitness = outcome_term + progress_term + delay_term + friendly_fire_term;

    MatchEvalResult {
        track_index,
        opponent_kind,
        swapped,
        winner,
        reason,
        turns_played,
        finish_fraction,
        team0_progress,
        team1_progress,
        net_progress_lead,
        opponent_delay_score,
        friendly_fire_collisions,
        friendly_fire_impact_speed,
        enemy_blocker_collisions,
        fitness,
    }
}

fn team_progress(
    state: &SimState,
    team: usize,
    winner: Option<usize>,
    reason: Option<FinishReason>,
    finish_fraction: f64,
) -> f64 {
    let track = state.track();
    let num_cps = track.checkpoints.len().max(1);
    let target_cps = track.total_checkpoints();
    let total_cps = target_cps.max(1) as f64;

    state
        .pods()
        .iter()
        .filter(|p| p.team == team)
        .map(|p| {
            if p.passed_checkpoints >= target_cps {
                let bonus = if winner == Some(team) && reason == Some(FinishReason::CompletedLaps) {
                    1.0 - finish_fraction.clamp(0.0, 1.0)
                } else {
                    0.0
                };
                total_cps + bonus
            } else {
                let cp = track.checkpoints[p.next_checkpoint_id % num_cps];
                let dist = p.pos.dist(cp);
                (p.passed_checkpoints as f64)
                    + (1.0 - (dist / ARENA_DIAGONAL_SCALE).clamp(0.0, 0.9999))
            }
        })
        .fold(0.0_f64, f64::max)
}

/// Generic Stage 2 swapped-start 2v2 **Blocker** [`Evaluator`] parameterized by a frozen Stage 1
/// **Racer**, a mixed [`OpponentEntry`] pool, and a candidate **Blocker** controller factory `F`.
#[derive(Clone)]
pub struct Stage2Evaluator<R, F> {
    tracks: Vec<Track>,
    frozen_racer: R,
    opponents: Vec<OpponentEntry>,
    config: Stage2Config,
    build_blocker: F,
}

pub type AnfisBlockerFactory = fn(&[f64]) -> Result<AnfisBlockerAdapter, AnfisError>;
pub type MlpBlockerFactory = fn(&[f64]) -> Result<MlpBlockerAdapter, MlpError>;

/// Lightweight [`Controller`] wrapper around a Stage 2 [`RoleAnfis`] **Blocker**.
#[derive(Debug, Clone)]
pub struct AnfisBlockerAdapter {
    ctrl: AnfisController,
}

impl AnfisBlockerAdapter {
    pub fn from_genes(genes: &[f64]) -> Result<Self, AnfisError> {
        let blocker = RoleAnfis::blocker_from_genes(genes)?;
        // RoleAnfis::blocker_from_genes validates the 81 Blocker genes; TeamController only
        // invokes this controller for Role::Blocker, while fallback uses the same module.
        Ok(Self {
            ctrl: AnfisController::new(blocker.clone(), blocker),
        })
    }
}

impl Controller for AnfisBlockerAdapter {
    #[inline]
    fn control_continuous(&self, obs: &PodObservation<'_>) -> ContinuousControl {
        self.ctrl.control_continuous(obs)
    }
}

/// Lightweight [`Controller`] wrapper around a Stage 2 [`RoleMlp`] **Blocker**.
#[derive(Debug, Clone)]
pub struct MlpBlockerAdapter {
    ctrl: MlpController,
}

impl MlpBlockerAdapter {
    pub fn from_genes(genes: &[f64]) -> Result<Self, MlpError> {
        let blocker = RoleMlp::blocker_from_genes(genes)?;
        Ok(Self {
            ctrl: MlpController::new(blocker.clone(), blocker),
        })
    }
}

impl Controller for MlpBlockerAdapter {
    #[inline]
    fn control_continuous(&self, obs: &PodObservation<'_>) -> ContinuousControl {
        self.ctrl.control_continuous(obs)
    }
}

impl Stage2Evaluator<AnfisController, AnfisBlockerFactory> {
    /// Builds a Stage 2 evaluator for the GA-ANFIS Blocker (`81` genes) across `tracks` against
    /// the 3-archetype mixed opponent pool.
    pub fn anfis_blocker(
        tracks: Vec<Track>,
        frozen_racer: AnfisController,
        tuned_vector_params: VectorHeuristicParams,
        config: Stage2Config,
    ) -> Self {
        let opponents = build_mixed_opponent_pool(frozen_racer.clone(), tuned_vector_params);
        Self::new(
            tracks,
            frozen_racer,
            opponents,
            config,
            AnfisBlockerAdapter::from_genes,
        )
    }

    /// Builds a Stage 2 evaluator for the GA-ANFIS Blocker across the 12 `sim` training tracks.
    pub fn anfis_blocker_training(
        frozen_racer: AnfisController,
        tuned_vector_params: VectorHeuristicParams,
        config: Stage2Config,
    ) -> Self {
        Self::anfis_blocker(
            generate_training_tracks(),
            frozen_racer,
            tuned_vector_params,
            config,
        )
    }
}

impl Stage2Evaluator<MlpController, MlpBlockerFactory> {
    /// Builds a Stage 2 evaluator for the parameter-matched GA-MLP Blocker (`82` genes) across
    /// `tracks` against the 3-archetype mixed opponent pool.
    pub fn mlp_blocker(
        tracks: Vec<Track>,
        frozen_racer: MlpController,
        tuned_vector_params: VectorHeuristicParams,
        config: Stage2Config,
    ) -> Self {
        let opponents = build_mixed_opponent_pool(frozen_racer.clone(), tuned_vector_params);
        Self::new(
            tracks,
            frozen_racer,
            opponents,
            config,
            MlpBlockerAdapter::from_genes,
        )
    }

    /// Builds a Stage 2 evaluator for the parameter-matched GA-MLP Blocker across the 12 `sim`
    /// training tracks.
    pub fn mlp_blocker_training(
        frozen_racer: MlpController,
        tuned_vector_params: VectorHeuristicParams,
        config: Stage2Config,
    ) -> Self {
        Self::mlp_blocker(
            generate_training_tracks(),
            frozen_racer,
            tuned_vector_params,
            config,
        )
    }
}

impl<R, F> Stage2Evaluator<R, F> {
    pub fn new(
        tracks: Vec<Track>,
        frozen_racer: R,
        opponents: Vec<OpponentEntry>,
        config: Stage2Config,
        build_blocker: F,
    ) -> Self {
        assert!(!tracks.is_empty(), "Stage2Evaluator requires at least one track");
        assert!(
            !opponents.is_empty(),
            "Stage2Evaluator requires at least one opponent entry"
        );
        Self {
            tracks,
            frozen_racer,
            opponents,
            config,
            build_blocker,
        }
    }

    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    pub fn opponents(&self) -> &[OpponentEntry] {
        &self.opponents
    }

    pub const fn config(&self) -> &Stage2Config {
        &self.config
    }

    /// Evaluates a candidate Blocker [`Controller`] across every `(track, opponent, swapped)` tuple.
    pub fn evaluate_controller<B: Controller>(&self, blocker: &B) -> Stage2Report
    where
        R: Controller,
    {
        let mut match_results =
            Vec::with_capacity(self.tracks.len() * self.opponents.len() * 2);
        let mut total_fitness = 0.0;
        let mut wins = 0usize;
        let mut draws = 0usize;
        let mut losses = 0usize;
        let mut total_friendly_fire_collisions = 0usize;

        for (track_index, track) in self.tracks.iter().enumerate() {
            for opp in &self.opponents {
                for swapped in [false, true] {
                    let res = evaluate_2v2_match(
                        track,
                        swapped,
                        &self.frozen_racer,
                        blocker,
                        opp.racer.as_ref(),
                        opp.blocker.as_ref(),
                        opp.kind,
                        track_index,
                        &self.config,
                    );
                    match res.winner {
                        Some(0) => wins += 1,
                        None => draws += 1,
                        Some(_) => losses += 1,
                    }
                    total_friendly_fire_collisions += res.friendly_fire_collisions;
                    total_fitness += res.fitness;
                    match_results.push(res);
                }
            }
        }

        Stage2Report {
            total_fitness,
            matches_played: match_results.len(),
            wins,
            draws,
            losses,
            total_friendly_fire_collisions,
            match_results,
        }
    }
}

impl<R, F, B, Err> Stage2Evaluator<R, F>
where
    R: Controller,
    F: Fn(&[f64]) -> Result<B, Err> + Sync,
    B: Controller,
{
    pub fn evaluate_detailed(&self, genes: &[f64]) -> Stage2Report {
        match (self.build_blocker)(genes) {
            Ok(blocker) => self.evaluate_controller(&blocker),
            Err(_) => Stage2Report {
                total_fitness: f64::INFINITY,
                matches_played: 0,
                wins: 0,
                draws: 0,
                losses: 0,
                total_friendly_fire_collisions: 0,
                match_results: Vec::new(),
            },
        }
    }
}

impl<R, F, B, Err> Evaluator for Stage2Evaluator<R, F>
where
    R: Controller + Sync,
    F: Fn(&[f64]) -> Result<B, Err> + Sync,
    B: Controller,
{
    fn evaluate(&self, genes: &[f64]) -> f64 {
        self.evaluate_detailed(genes).total_fitness
    }
}

/// Runs Stage 2 Blocker evolution on custom `tracks` and `opponents` for any [`Controller`] family.
#[allow(clippy::too_many_arguments)]
pub fn evolve_stage2_blocker_on_tracks<R, F, B, Err, Rep>(
    tracks: Vec<Track>,
    frozen_racer: R,
    opponents: Vec<OpponentEntry>,
    ga_config: GaConfig,
    stage2_config: Stage2Config,
    gene_len: usize,
    repair: &Rep,
    build_blocker: F,
) -> GaResult
where
    R: Controller + Sync,
    F: Fn(&[f64]) -> Result<B, Err> + Sync,
    B: Controller,
    Rep: GeneRepair,
{
    evolve_stage2_blocker_on_tracks_with_progress(
        tracks,
        frozen_racer,
        opponents,
        ga_config,
        stage2_config,
        gene_len,
        repair,
        build_blocker,
        |_, _| {},
    )
}

/// Runs Stage 2 Blocker evolution on custom `tracks` and `opponents` while reporting progress.
#[allow(clippy::too_many_arguments)]
pub fn evolve_stage2_blocker_on_tracks_with_progress<R, F, B, Err, Rep, P>(
    tracks: Vec<Track>,
    frozen_racer: R,
    opponents: Vec<OpponentEntry>,
    ga_config: GaConfig,
    stage2_config: Stage2Config,
    gene_len: usize,
    repair: &Rep,
    build_blocker: F,
    on_generation: P,
) -> GaResult
where
    R: Controller + Sync,
    F: Fn(&[f64]) -> Result<B, Err> + Sync,
    B: Controller,
    Rep: GeneRepair,
    P: FnMut(&GenerationStats, usize),
{
    let evaluator = Stage2Evaluator::new(
        tracks,
        frozen_racer,
        opponents,
        stage2_config,
        build_blocker,
    );
    GaEngine::new(ga_config).run_with_progress(gene_len, &[], &evaluator, repair, on_generation)
}

/// Runs Stage 2 GA-ANFIS Blocker (`81` genes) evolution on `tracks` with a frozen Stage 1
/// `AnfisController` Racer against the mixed opponent pool.
pub fn evolve_stage2_anfis_blocker(
    tracks: Vec<Track>,
    frozen_racer: AnfisController,
    tuned_vector_params: VectorHeuristicParams,
    ga_config: GaConfig,
    stage2_config: Stage2Config,
) -> GaResult {
    evolve_stage2_anfis_blocker_with_progress(
        tracks,
        frozen_racer,
        tuned_vector_params,
        ga_config,
        stage2_config,
        |_, _| {},
    )
}

/// Runs Stage 2 GA-ANFIS Blocker evolution while reporting per-generation progress.
pub fn evolve_stage2_anfis_blocker_with_progress<P>(
    tracks: Vec<Track>,
    frozen_racer: AnfisController,
    tuned_vector_params: VectorHeuristicParams,
    ga_config: GaConfig,
    stage2_config: Stage2Config,
    on_generation: P,
) -> GaResult
where
    P: FnMut(&GenerationStats, usize),
{
    evolve_stage2_anfis_blocker_seeded(
        tracks,
        frozen_racer,
        tuned_vector_params,
        ga_config,
        stage2_config,
        &[],
        on_generation,
    )
}

/// Runs Stage 2 GA-ANFIS Blocker evolution starting from optional `seed_chromosomes`.
pub fn evolve_stage2_anfis_blocker_seeded<P>(
    tracks: Vec<Track>,
    frozen_racer: AnfisController,
    tuned_vector_params: VectorHeuristicParams,
    ga_config: GaConfig,
    stage2_config: Stage2Config,
    seed_chromosomes: &[Vec<f64>],
    on_generation: P,
) -> GaResult
where
    P: FnMut(&GenerationStats, usize),
{
    let repair = AnfisRepair::blocker();
    let evaluator =
        Stage2Evaluator::anfis_blocker(tracks, frozen_racer, tuned_vector_params, stage2_config);
    GaEngine::new(ga_config).run_with_progress(
        RoleAnfis::BLOCKER_GENE_COUNT,
        seed_chromosomes,
        &evaluator,
        &repair,
        on_generation,
    )
}

/// Runs Stage 2 GA-MLP Blocker (`82` genes) evolution on `tracks` with a frozen Stage 1
/// `MlpController` Racer against the mixed opponent pool under identical GA operators.
pub fn evolve_stage2_mlp_blocker(
    tracks: Vec<Track>,
    frozen_racer: MlpController,
    tuned_vector_params: VectorHeuristicParams,
    ga_config: GaConfig,
    stage2_config: Stage2Config,
) -> GaResult {
    evolve_stage2_mlp_blocker_with_progress(
        tracks,
        frozen_racer,
        tuned_vector_params,
        ga_config,
        stage2_config,
        |_, _| {},
    )
}

/// Runs Stage 2 GA-MLP Blocker evolution while reporting per-generation progress.
pub fn evolve_stage2_mlp_blocker_with_progress<P>(
    tracks: Vec<Track>,
    frozen_racer: MlpController,
    tuned_vector_params: VectorHeuristicParams,
    ga_config: GaConfig,
    stage2_config: Stage2Config,
    on_generation: P,
) -> GaResult
where
    P: FnMut(&GenerationStats, usize),
{
    evolve_stage2_mlp_blocker_seeded(
        tracks,
        frozen_racer,
        tuned_vector_params,
        ga_config,
        stage2_config,
        &[],
        on_generation,
    )
}

/// Runs Stage 2 GA-MLP Blocker evolution starting from optional `seed_chromosomes`.
pub fn evolve_stage2_mlp_blocker_seeded<P>(
    tracks: Vec<Track>,
    frozen_racer: MlpController,
    tuned_vector_params: VectorHeuristicParams,
    ga_config: GaConfig,
    stage2_config: Stage2Config,
    seed_chromosomes: &[Vec<f64>],
    on_generation: P,
) -> GaResult
where
    P: FnMut(&GenerationStats, usize),
{
    let evaluator =
        Stage2Evaluator::mlp_blocker(tracks, frozen_racer, tuned_vector_params, stage2_config);
    GaEngine::new(ga_config).run_with_progress(
        MlpSpec::blocker().gene_count(),
        seed_chromosomes,
        &evaluator,
        &NoopRepair,
        on_generation,
    )
}
