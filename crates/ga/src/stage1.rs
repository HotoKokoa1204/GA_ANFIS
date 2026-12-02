use anfis::AnfisError;
use controller::{AnfisController, Controller, PodObservation, Role, RoleAnfis};
use sim::{generate_training_tracks, FinishReason, MatchConfig, MatchStatus, SimState, Track};

use crate::engine::{AnfisRepair, Evaluator, GaConfig, GaEngine, GaResult, GeneRepair, GenerationStats};

const ARENA_DIAGONAL_SCALE: f64 = 20_000.0;

/// Configuration for Stage 1 solo time-trial evaluation across racing tracks.
#[derive(Debug, Clone, PartialEq)]
pub struct Stage1Config {
    /// Maximum turns simulated per track before treating the run as uncompleted.
    pub max_turns_per_track: usize,
    /// Base penalty applied to any uncompleted track so every completed track ranks strictly better.
    pub uncompleted_base_penalty: f64,
    /// Penalty multiplier per remaining checkpoint (plus normalized distance fraction to next checkpoint).
    pub remaining_checkpoint_penalty: f64,
    /// When `true`, hides `cp2` (`theta_next = 0.0`) on Lap 1 to match Wood–Silver 1v1 discovery.
    /// Keep `false` for Gold 2v2 formal training where all checkpoints are known from Turn 0.
    pub blind_lap1: bool,
    /// Simulator match configuration (100-turn no-checkpoint timeout by default).
    pub match_config: MatchConfig,
}

impl Default for Stage1Config {
    fn default() -> Self {
        Self {
            max_turns_per_track: 600,
            uncompleted_base_penalty: 2_000.0,
            remaining_checkpoint_penalty: 200.0,
            blind_lap1: false,
            match_config: MatchConfig::default(),
        }
    }
}

/// Outcome and fitness breakdown for a single solo time-trial track.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TrackEvalResult {
    pub completed: bool,
    pub finish_turn: usize,
    pub finish_fraction: f64,
    pub passed_checkpoints: usize,
    pub total_checkpoints: usize,
    pub distance_to_next_cp: f64,
    pub fitness: f64,
}

/// Aggregated Stage 1 evaluation report across all tracks in an evaluator's suite.
#[derive(Debug, Clone, PartialEq)]
pub struct Stage1Report {
    pub total_fitness: f64,
    pub completed_tracks: usize,
    pub track_results: Vec<TrackEvalResult>,
}

impl Stage1Report {
    pub fn all_completed(&self) -> bool {
        !self.track_results.is_empty() && self.completed_tracks == self.track_results.len()
    }

    pub fn mean_fitness(&self) -> f64 {
        if self.track_results.is_empty() {
            f64::INFINITY
        } else {
            self.total_fitness / (self.track_results.len() as f64)
        }
    }
}

/// Generic Stage 1 solo time-trial [`Evaluator`] parameterized by a controller factory `F`.
///
/// Works identically for GA-ANFIS (`AnfisController`), GA-MLP, or any custom [`Controller`].
#[derive(Debug, Clone)]
pub struct Stage1Evaluator<F> {
    tracks: Vec<Track>,
    config: Stage1Config,
    build_controller: F,
}

pub type AnfisRacerFactory = fn(&[f64]) -> Result<AnfisController, AnfisError>;

impl Stage1Evaluator<AnfisRacerFactory> {
    /// Builds a Stage 1 evaluator for the GA-ANFIS Racer (`110` genes) on custom `tracks`.
    pub fn anfis_racer(tracks: Vec<Track>, config: Stage1Config) -> Self {
        Self::new(tracks, config, AnfisController::from_racer_genes)
    }

    /// Builds a Stage 1 evaluator for the GA-ANFIS Racer across the 12 `sim` training tracks.
    pub fn anfis_racer_training(config: Stage1Config) -> Self {
        Self::anfis_racer(generate_training_tracks(), config)
    }
}

impl<F> Stage1Evaluator<F> {
    pub fn new(tracks: Vec<Track>, config: Stage1Config, build_controller: F) -> Self {
        assert!(!tracks.is_empty(), "Stage1Evaluator requires at least one track");
        Self {
            tracks,
            config,
            build_controller,
        }
    }

    pub fn tracks(&self) -> &[Track] {
        &self.tracks
    }

    pub const fn config(&self) -> &Stage1Config {
        &self.config
    }

    /// Evaluates a [`Controller`] across all configured tracks and returns the detailed report.
    pub fn evaluate_controller<C: Controller>(&self, controller: &C) -> Stage1Report {
        let mut track_results = Vec::with_capacity(self.tracks.len());
        let mut total_fitness = 0.0;
        let mut completed_tracks = 0usize;

        for track in &self.tracks {
            let res = evaluate_solo_track(track, controller, &self.config);
            if res.completed {
                completed_tracks += 1;
            }
            total_fitness += res.fitness;
            track_results.push(res);
        }

        Stage1Report {
            total_fitness,
            completed_tracks,
            track_results,
        }
    }
}

/// Evaluates a single [`Controller`] on a single [`Track`] using continuous finish time
/// `(finish_turn + finish_fraction)` (`t` in `[0, 1]`) or uncompleted progress penalty,
/// with zero steering smoothness penalty.
pub fn evaluate_solo_track<C: Controller>(
    track: &Track,
    controller: &C,
    config: &Stage1Config,
) -> TrackEvalResult {
    let mut state = SimState::new_solo(track.clone(), config.match_config);
    let total_checkpoints = track.total_checkpoints();
    let mut status = state.status();

    for _ in 0..config.max_turns_per_track {
        let obs = PodObservation::new(&state, 0, Role::Racer).with_blind_lap1(config.blind_lap1);
        let cmd = controller.decide(&obs);
        let turn_res = state.advance_turn(&[cmd]);
        status = turn_res.status;
        if matches!(status, MatchStatus::Finished { .. }) {
            break;
        }
    }

    let pod = &state.pods()[0];
    let cp = track.checkpoints[pod.next_checkpoint_id % track.checkpoints.len()];
    let distance_to_next_cp = (cp - pod.pos).norm();

    match status {
        MatchStatus::Finished {
            reason: FinishReason::CompletedLaps,
            finish_turn,
            finish_fraction,
            ..
        } => {
            let t = finish_fraction.clamp(0.0, 1.0);
            TrackEvalResult {
                completed: true,
                finish_turn,
                finish_fraction: t,
                passed_checkpoints: total_checkpoints,
                total_checkpoints,
                distance_to_next_cp: 0.0,
                fitness: (finish_turn as f64) + t,
            }
        }
        _ => {
            let passed = pod.passed_checkpoints.min(total_checkpoints);
            let remaining_cps = total_checkpoints - passed;
            let dist_frac = (distance_to_next_cp / ARENA_DIAGONAL_SCALE).clamp(0.0, 0.9999);
            let base = config
                .uncompleted_base_penalty
                .max((config.max_turns_per_track as f64) + 10.0);
            let fitness =
                base + ((remaining_cps as f64) + dist_frac) * config.remaining_checkpoint_penalty;
            TrackEvalResult {
                completed: false,
                finish_turn: state.turn(),
                finish_fraction: 1.0,
                passed_checkpoints: passed,
                total_checkpoints,
                distance_to_next_cp,
                fitness,
            }
        }
    }
}

impl<F, C, Err> Stage1Evaluator<F>
where
    F: Fn(&[f64]) -> Result<C, Err> + Sync,
    C: Controller,
{
    /// Decodes `genes` into a controller and returns the per-track Stage 1 evaluation report.
    pub fn evaluate_detailed(&self, genes: &[f64]) -> Stage1Report {
        match (self.build_controller)(genes) {
            Ok(controller) => self.evaluate_controller(&controller),
            Err(_) => Stage1Report {
                total_fitness: f64::INFINITY,
                completed_tracks: 0,
                track_results: Vec::new(),
            },
        }
    }
}

impl<F, C, Err> Evaluator for Stage1Evaluator<F>
where
    F: Fn(&[f64]) -> Result<C, Err> + Sync,
    C: Controller,
{
    fn evaluate(&self, genes: &[f64]) -> f64 {
        self.evaluate_detailed(genes).total_fitness
    }
}

/// Runs Stage 1 evolution on custom `tracks` for any [`Controller`] family (ANFIS, MLP, etc.).
pub fn evolve_stage1_racer_on_tracks<F, C, Err, R>(
    tracks: Vec<Track>,
    ga_config: GaConfig,
    stage1_config: Stage1Config,
    gene_len: usize,
    repair: &R,
    build_controller: F,
) -> GaResult
where
    F: Fn(&[f64]) -> Result<C, Err> + Sync,
    C: Controller,
    R: GeneRepair,
{
    evolve_stage1_racer_on_tracks_with_progress(
        tracks,
        ga_config,
        stage1_config,
        gene_len,
        repair,
        build_controller,
        |_, _| {},
    )
}

/// Runs Stage 1 evolution on custom `tracks` while reporting per-generation progress.
pub fn evolve_stage1_racer_on_tracks_with_progress<F, C, Err, R, P>(
    tracks: Vec<Track>,
    ga_config: GaConfig,
    stage1_config: Stage1Config,
    gene_len: usize,
    repair: &R,
    build_controller: F,
    on_generation: P,
) -> GaResult
where
    F: Fn(&[f64]) -> Result<C, Err> + Sync,
    C: Controller,
    R: GeneRepair,
    P: FnMut(&GenerationStats, usize),
{
    evolve_stage1_racer_on_tracks_seeded(
        tracks,
        ga_config,
        stage1_config,
        gene_len,
        &[],
        repair,
        build_controller,
        on_generation,
    )
}

/// Runs Stage 1 evolution on custom `tracks` starting from optional `seed_chromosomes` while
/// reporting per-generation progress.
#[allow(clippy::too_many_arguments)]
pub fn evolve_stage1_racer_on_tracks_seeded<F, C, Err, R, P>(
    tracks: Vec<Track>,
    ga_config: GaConfig,
    stage1_config: Stage1Config,
    gene_len: usize,
    seed_chromosomes: &[Vec<f64>],
    repair: &R,
    build_controller: F,
    on_generation: P,
) -> GaResult
where
    F: Fn(&[f64]) -> Result<C, Err> + Sync,
    C: Controller,
    R: GeneRepair,
    P: FnMut(&GenerationStats, usize),
{
    let evaluator = Stage1Evaluator::new(tracks, stage1_config, build_controller);
    GaEngine::new(ga_config).run_with_progress(
        gene_len,
        seed_chromosomes,
        &evaluator,
        repair,
        on_generation,
    )
}

/// Runs Stage 1 evolution across the 12 `sim::generate_training_tracks()` for any [`Controller`] family.
pub fn evolve_stage1_racer<F, C, Err, R>(
    ga_config: GaConfig,
    stage1_config: Stage1Config,
    gene_len: usize,
    repair: &R,
    build_controller: F,
) -> GaResult
where
    F: Fn(&[f64]) -> Result<C, Err> + Sync,
    C: Controller,
    R: GeneRepair,
{
    evolve_stage1_racer_on_tracks(
        generate_training_tracks(),
        ga_config,
        stage1_config,
        gene_len,
        repair,
        build_controller,
    )
}

/// Convenience helper running Stage 1 GA-ANFIS Racer evolution across the 12 training tracks.
pub fn evolve_stage1_anfis_racer(ga_config: GaConfig, stage1_config: Stage1Config) -> GaResult {
    let repair = AnfisRepair::racer();
    evolve_stage1_racer(
        ga_config,
        stage1_config,
        RoleAnfis::RACER_GENE_COUNT,
        &repair,
        AnfisController::from_racer_genes,
    )
}
