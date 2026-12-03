use std::fmt::Write as _;
use std::fs;
use std::path::Path;
use std::sync::RwLock;

use anfis::AnfisSpec;
use baselines::VectorHeuristicParams;
use controller::{AnfisController, Controller};
use rayon::prelude::*;
use rhea::{RheaConfig, RheaPlanner, SearchBudget, ValueAnfis};
use sim::{generate_dynamic_training_tracks, Action, MatchConfig, MatchStatus, PodCommand, SimState, Track};

use crate::checkpoint::CheckpointError;
use crate::cmaes::{CmaEsConfig, CmaEsEngine, OptimizerKind};
use crate::engine::{AnfisRepair, Evaluator, GaConfig, GaEngine, GenerationStats, StepContext};
use crate::stage2::{build_mixed_opponent_pool, MatchEvalResult, OpponentEntry, OpponentKind, Stage2Config};

/// Configuration for Stage B bi-level evolution of the dual `82`-gene [`ValueAnfis`]
/// (`V_race` + `V_space`) driving an inner deterministic proxy [`RheaPlanner`].
#[derive(Debug, Clone, PartialEq)]
pub struct BilevelConfig {
    pub horizon: usize,
    pub rollout_budget: usize,
    pub max_turns_per_match: usize,
    pub match_config: MatchConfig,
    pub optimizer: OptimizerKind,
    pub max_evaluations: usize,
    pub seed: u64,
    /// Enable CRN dynamic track mini-batch rotation during Stage B evolution.
    pub dynamic_tracks: bool,
    /// Number of generations between CRN dynamic batch rotations.
    pub crn_rotate_every: usize,
    /// Tracks per dynamic CRN mini-batch (`6`–`8` recommended).
    pub dynamic_batch_size: usize,
}

impl Default for BilevelConfig {
    fn default() -> Self {
        Self {
            horizon: 5,
            rollout_budget: 40,
            max_turns_per_match: 400,
            match_config: MatchConfig::default(),
            optimizer: OptimizerKind::CmaEs,
            max_evaluations: 2200,
            seed: 1,
            dynamic_tracks: true,
            crn_rotate_every: 5,
            dynamic_batch_size: 6,
        }
    }
}

enum Team1Runner<'a, R: Controller, B: Controller> {
    Reactive(controller::TeamController<OppRef<'a>, OppRef<'a>>),
    ProgressRhea(Box<RheaPlanner<R, B, R, B>>),
}

/// Evaluates a single 2v2 match where Team 0 runs [`RheaPlanner`] (warm-started from
/// `frozen_racer`/`frozen_blocker`, scoring $H$-step horizon states with `value_fn`) against
/// a frozen reactive [`OpponentEntry`].
#[allow(clippy::too_many_arguments)]
pub fn evaluate_rhea_2v2_match<R, B>(
    track: &Track,
    swapped: bool,
    frozen_racer: R,
    frozen_blocker: B,
    value_fn: ValueAnfis,
    opp: &OpponentEntry,
    track_index: usize,
    bilevel_cfg: &BilevelConfig,
    stage2_cfg: &Stage2Config,
) -> MatchEvalResult
where
    R: Controller + Clone,
    B: Controller + Clone,
{
    let runner = Team1Runner::<R, B>::Reactive(controller::TeamController::new(
        1,
        OppRef(opp.racer.as_ref()),
        OppRef(opp.blocker.as_ref()),
    ));
    evaluate_rhea_2v2_with_runner(
        track,
        swapped,
        frozen_racer,
        frozen_blocker,
        value_fn,
        runner,
        opp.kind,
        track_index,
        bilevel_cfg,
        stage2_cfg,
    )
}

/// Evaluates a single 2v2 self-play match where Team 0 runs evolved `value_fn` and Team 1 runs a
/// frozen same-budget pure-progress RHEA (`V_space = 0` neutral baseline).
#[allow(clippy::too_many_arguments)]
pub fn evaluate_rhea_vs_progress_baseline_2v2_match<R, B>(
    track: &Track,
    swapped: bool,
    frozen_racer: R,
    frozen_blocker: B,
    value_fn: ValueAnfis,
    track_index: usize,
    bilevel_cfg: &BilevelConfig,
    stage2_cfg: &Stage2Config,
) -> MatchEvalResult
where
    R: Controller + Clone,
    B: Controller + Clone,
{
    let baseline_val =
        ValueAnfis::from_genes(&ValueAnfis::default_prior_genes()).expect("valid 82-gene prior");
    let opp_planner = RheaPlanner::new(
        frozen_racer.clone(),
        frozen_blocker.clone(),
        frozen_racer.clone(),
        frozen_blocker.clone(),
        baseline_val,
        RheaConfig {
            horizon: bilevel_cfg.horizon,
            population_size: 6,
            budget: SearchBudget::Rollouts(bilevel_cfg.rollout_budget),
            seed: (bilevel_cfg.seed ^ 0xA5A5_5A5A_1234_5678)
                ^ ((track_index as u64 + 1) * 0x9E37_79B9_7F4A_7C15),
            blind_lap1_single_cp: false,
        },
    );
    evaluate_rhea_2v2_with_runner(
        track,
        swapped,
        frozen_racer,
        frozen_blocker,
        value_fn,
        Team1Runner::ProgressRhea(Box::new(opp_planner)),
        OpponentKind::DualRacers,
        track_index,
        bilevel_cfg,
        stage2_cfg,
    )
}

#[allow(clippy::too_many_arguments)]
fn evaluate_rhea_2v2_with_runner<R, B>(
    track: &Track,
    swapped: bool,
    frozen_racer: R,
    frozen_blocker: B,
    value_fn: ValueAnfis,
    mut opp_runner: Team1Runner<'_, R, B>,
    opp_kind: OpponentKind,
    track_index: usize,
    bilevel_cfg: &BilevelConfig,
    stage2_cfg: &Stage2Config,
) -> MatchEvalResult
where
    R: Controller + Clone,
    B: Controller + Clone,
{
    let mut state = if swapped {
        SimState::new_2v2_swapped(track.clone(), bilevel_cfg.match_config)
    } else {
        SimState::new_2v2(track.clone(), bilevel_cfg.match_config)
    };
    let mut planner = RheaPlanner::new(
        frozen_racer.clone(),
        frozen_blocker.clone(),
        frozen_racer,
        frozen_blocker,
        value_fn,
        RheaConfig {
            horizon: bilevel_cfg.horizon,
            population_size: 6,
            budget: SearchBudget::Rollouts(bilevel_cfg.rollout_budget),
            seed: bilevel_cfg.seed ^ ((track_index as u64 + 1) * 0x9E37_79B9_7F4A_7C15),
            blind_lap1_single_cp: false,
        },
    );

    let mut friendly_fire_collisions = 0usize;
    let mut friendly_fire_impact_speed = 0.0_f64;
    let mut status = state.status();

    for _ in 0..bilevel_cfg.max_turns_per_match {
        if matches!(status, MatchStatus::Finished { .. }) {
            break;
        }
        let cmds0 = planner.decide_team(&state, 0);
        let cmds1 = match &mut opp_runner {
            Team1Runner::Reactive(team_ctrl) => {
                let mut cmds = team_ctrl.decide_team(&state);
                if bilevel_cfg.match_config.max_thrust > 100 {
                    for (_, cmd) in &mut cmds {
                        if let Action::Thrust(t) = cmd.action {
                            cmd.action =
                                Action::Thrust((t * bilevel_cfg.match_config.max_thrust) / 100);
                        }
                    }
                }
                cmds
            }
            Team1Runner::ProgressRhea(opp_planner) => opp_planner.decide_team(&state, 1),
        };
        let mut commands = vec![PodCommand::new(0, 0, Action::Thrust(0)); state.pods().len()];
        for (idx, cmd) in cmds0 {
            commands[idx] = cmd;
        }
        for (idx, cmd) in cmds1 {
            commands[idx] = cmd;
        }

        let turn_res = state.advance_turn(&commands);
        let pods = state.pods();
        for col in &turn_res.events.collisions {
            if pods[col.pod_a].team == 0 && pods[col.pod_b].team == 0 {
                friendly_fire_collisions += 1;
                friendly_fire_impact_speed += col.relative_speed;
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
    let t0 = rhea::team_continuous_progress(&state, 0).max(0.0);
    let t1 = rhea::team_continuous_progress(&state, 1).max(0.0);
    let lead = ((t0 - t1) / total_cps).clamp(-1.5, 1.5);
    let t1_ratio = (t1 / total_cps).clamp(0.0, 1.5);

    let outcome_term = match winner {
        Some(0) => -stage2_cfg.outcome_weight,
        None => 0.0,
        Some(_) => stage2_cfg.outcome_weight,
    };
    let progress_term = -stage2_cfg.progress_lead_weight * lead;
    let max_turns = bilevel_cfg.max_turns_per_match.max(1) as f64;
    let delay_for_loss = if winner == Some(1) {
        (turns_played as f64 / max_turns).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let delay_score = (1.0 - t1_ratio).clamp(0.0, 1.0) + delay_for_loss;
    let delay_term = -stage2_cfg.opponent_delay_weight * delay_score;
    let ff_term = stage2_cfg.friendly_fire_collision_penalty * (friendly_fire_collisions as f64)
        + stage2_cfg.friendly_fire_speed_penalty * (friendly_fire_impact_speed / 1_000.0);

    MatchEvalResult {
        track_index,
        opponent_kind: opp_kind,
        swapped,
        winner,
        reason,
        turns_played,
        finish_fraction,
        team0_progress: t0,
        team1_progress: t1,
        net_progress_lead: t0 - t1,
        opponent_delay_score: delay_score,
        friendly_fire_collisions,
        friendly_fire_impact_speed,
        enemy_blocker_collisions: 0,
        fitness: outcome_term + progress_term + delay_term + ff_term,
    }
}

#[derive(Clone, Copy)]
struct OppRef<'a>(&'a dyn Controller);

impl Controller for OppRef<'_> {
    fn control_continuous(&self, obs: &controller::PodObservation<'_>) -> controller::ContinuousControl {
        self.0.control_continuous(obs)
    }

    fn decide(&self, obs: &controller::PodObservation<'_>) -> PodCommand {
        self.0.decide(obs)
    }
}

/// Parallel rotating evaluator evolving an `82`-gene [`ValueAnfis`] inside proxy RHEA 2v2 matches.
pub struct BilevelValueEvaluator {
    tracks: RwLock<Vec<Track>>,
    frozen_racer: AnfisController,
    frozen_blocker: AnfisController,
    opponents: Vec<OpponentEntry>,
    bilevel_cfg: BilevelConfig,
    stage2_cfg: Stage2Config,
}

impl BilevelValueEvaluator {
    pub fn new(
        tracks: Vec<Track>,
        racer_genes: &[f64],
        blocker_genes: &[f64],
        tuned_vector_params: VectorHeuristicParams,
        bilevel_cfg: BilevelConfig,
        stage2_cfg: Stage2Config,
    ) -> Result<Self, anfis::AnfisError> {
        assert!(!tracks.is_empty(), "BilevelValueEvaluator requires at least one track");
        let ctrl = AnfisController::from_genes(racer_genes, blocker_genes)?;
        let pool = build_mixed_opponent_pool(ctrl.clone(), tuned_vector_params);
        let opponents: Vec<OpponentEntry> = pool
            .into_iter()
            .filter(|e| matches!(e.kind, OpponentKind::TunedVectorBaseline | OpponentKind::RacerWithRuleBlocker))
            .collect();
        Ok(Self {
            tracks: RwLock::new(tracks),
            frozen_racer: ctrl.clone(),
            frozen_blocker: ctrl,
            opponents,
            bilevel_cfg,
            stage2_cfg,
        })
    }

    pub fn set_tracks(&self, new_tracks: Vec<Track>) {
        assert!(!new_tracks.is_empty(), "cannot rotate BilevelValueEvaluator to empty tracks");
        let mut guard = self.tracks.write().expect("bilevel tracks lock poisoned");
        *guard = new_tracks;
    }
}

impl Evaluator for BilevelValueEvaluator {
    fn evaluate(&self, genes: &[f64]) -> f64 {
        let Ok(value_fn) = ValueAnfis::from_genes(genes) else {
            return f64::INFINITY;
        };
        let tracks = self
            .tracks
            .read()
            .expect("bilevel tracks lock poisoned")
            .clone();
        let mut total = 0.0;
        for (ti, track) in tracks.iter().enumerate() {
            for opp in &self.opponents {
                for swapped in [false, true] {
                    total += evaluate_rhea_2v2_match(
                        track,
                        swapped,
                        self.frozen_racer.clone(),
                        self.frozen_blocker.clone(),
                        value_fn.clone(),
                        opp,
                        ti,
                        &self.bilevel_cfg,
                        &self.stage2_cfg,
                    )
                    .fitness;
                }
            }
            for swapped in [false, true] {
                total += evaluate_rhea_vs_progress_baseline_2v2_match(
                    track,
                    swapped,
                    self.frozen_racer.clone(),
                    self.frozen_blocker.clone(),
                    value_fn.clone(),
                    ti,
                    &self.bilevel_cfg,
                    &self.stage2_cfg,
                )
                .fitness;
            }
        }
        total
    }
}

/// Result of Stage B bi-level evolution for [`ValueAnfis`].
#[derive(Debug, Clone, PartialEq)]
pub struct BilevelResult {
    pub best_genes: Vec<f64>,
    pub best_fitness: f64,
    pub total_evaluations: usize,
    pub history: Vec<GenerationStats>,
}

/// Evolves an `82`-gene dual [`ValueAnfis`] (`V_race` + `V_space`) using CMA-ES or GA under
/// `bilevel_cfg`. When `bilevel_cfg.dynamic_tracks` is `true`, trains on rotating CRN dynamic
/// track mini-batches every `crn_rotate_every` generations (refreshing `best_so_far` on swap)
/// and selects the final champion on the fixed independent `validation_tracks`.
pub fn evolve_bilevel_value_anfis_with_progress<P>(
    validation_tracks: Vec<Track>,
    racer_genes: &[f64],
    blocker_genes: &[f64],
    tuned_vector_params: VectorHeuristicParams,
    bilevel_cfg: BilevelConfig,
    stage2_cfg: Stage2Config,
    mut on_generation: P,
) -> Result<BilevelResult, CheckpointError>
where
    P: FnMut(&GenerationStats, usize),
{
    let val_eval = BilevelValueEvaluator::new(
        validation_tracks,
        racer_genes,
        blocker_genes,
        tuned_vector_params,
        bilevel_cfg.clone(),
        stage2_cfg.clone(),
    )
    .map_err(|e| CheckpointError::Validation(e.to_string()))?;

    let crn_seed = bilevel_cfg.seed ^ 0xB11E_7E10_0000_0001;
    let batch_size = bilevel_cfg.dynamic_batch_size.max(1);
    let rotate_every = bilevel_cfg.crn_rotate_every.max(1);

    let dyn_eval = if bilevel_cfg.dynamic_tracks {
        Some(
            BilevelValueEvaluator::new(
                generate_dynamic_training_tracks(crn_seed, 0, batch_size),
                racer_genes,
                blocker_genes,
                tuned_vector_params,
                bilevel_cfg.clone(),
                stage2_cfg,
            )
            .map_err(|e| CheckpointError::Validation(e.to_string()))?,
        )
    } else {
        None
    };

    let active_eval: &BilevelValueEvaluator = dyn_eval.as_ref().unwrap_or(&val_eval);
    let repair = AnfisRepair::new(vec![AnfisSpec::terminal_race(), AnfisSpec::terminal_space()]);
    let prior = vec![ValueAnfis::default_prior_genes()];

    let mut batch_idx = 0usize;
    let mut epoch_candidates: Vec<Vec<f64>> = vec![prior[0].clone()];
    let mut schedule_step = |ctx: &StepContext<'_>, stats: &GenerationStats, total: usize| -> bool {
        on_generation(stats, total);
        if let Some(d_eval) = dyn_eval.as_ref() {
            if ctx.generation > 0 && ctx.generation.is_multiple_of(rotate_every) {
                if !epoch_candidates.iter().any(|c| c == ctx.best_genes) {
                    epoch_candidates.push(ctx.best_genes.to_vec());
                }
                batch_idx += 1;
                d_eval.set_tracks(generate_dynamic_training_tracks(crn_seed, batch_idx, batch_size));
                return true;
            }
        }
        false
    };

    let mut res = match bilevel_cfg.optimizer {
        OptimizerKind::CmaEs => CmaEsEngine::new(CmaEsConfig {
            max_evaluations: bilevel_cfg.max_evaluations.max(1),
            seed: bilevel_cfg.seed,
            minimize: true,
            ..CmaEsConfig::default()
        })
        .run_with_schedule(
            ValueAnfis::GENE_COUNT,
            &prior,
            active_eval,
            &repair,
            &mut schedule_step,
        ),
        OptimizerKind::Ga => {
            let pop = 16usize;
            let gens = (bilevel_cfg.max_evaluations / pop).saturating_sub(1);
            let cfg = GaConfig {
                population_size: pop,
                generations: gens,
                seed: bilevel_cfg.seed,
                ..GaConfig::default()
            };
            GaEngine::new(cfg).run_with_schedule(
                ValueAnfis::GENE_COUNT,
                &prior,
                active_eval,
                &repair,
                &mut schedule_step,
            )
        }
    };

    if bilevel_cfg.dynamic_tracks {
        if !epoch_candidates.iter().any(|c| c == &res.best_genes) {
            epoch_candidates.push(res.best_genes.clone());
        }
        let scored: Vec<(usize, f64)> = epoch_candidates
            .par_iter()
            .enumerate()
            .map(|(i, genes)| (i, val_eval.evaluate(genes)))
            .collect();
        if let Some((best_idx, best_fit)) = scored
            .into_iter()
            .filter(|(_, f)| f.is_finite())
            .min_by(|a, b| a.1.total_cmp(&b.1))
        {
            res.best_genes = epoch_candidates[best_idx].clone();
            res.best_fitness = best_fit;
        }
    }

    Ok(BilevelResult {
        best_genes: res.best_genes,
        best_fitness: res.best_fitness,
        total_evaluations: res.total_evaluations,
        history: res.history,
    })
}

/// Saves evolved 82-gene dual `ValueAnfis` weights to JSON compatible with `export --value-checkpoint`.
pub fn save_value_genes_json(
    genes: &[f64],
    seed: u64,
    evaluations: usize,
    fitness: f64,
    path: impl AsRef<Path>,
) -> Result<(), CheckpointError> {
    if genes.len() != ValueAnfis::GENE_COUNT || genes.iter().any(|g| !g.is_finite()) {
        return Err(CheckpointError::Validation(
            "value_genes must contain 82 finite floats".to_string(),
        ));
    }
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let mut arr = String::from("[");
    for (i, &g) in genes.iter().enumerate() {
        if i > 0 {
            arr.push_str(", ");
        }
        let _ = write!(arr, "{g:?}");
    }
    arr.push(']');
    let json = format!(
        "{{\n  \"model\": \"rhea-value-anfis\",\n  \"seed\": {seed},\n  \"evaluations\": {evaluations},\n  \"fitness\": {fitness:?},\n  \"value_genes\": {arr}\n}}\n"
    );
    fs::write(path, json)?;
    Ok(())
}
