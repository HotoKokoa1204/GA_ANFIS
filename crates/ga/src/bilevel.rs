use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use anfis::AnfisSpec;
use baselines::VectorHeuristicParams;
use controller::{AnfisController, Controller};
use rhea::{RheaConfig, RheaPlanner, SearchBudget, ValueAnfis};
use sim::{Action, MatchConfig, MatchStatus, PodCommand, SimState, Track};

use crate::checkpoint::CheckpointError;
use crate::cmaes::{CmaEsConfig, CmaEsEngine, OptimizerKind};
use crate::engine::{AnfisRepair, Evaluator, GaConfig, GaEngine, GenerationStats};
use crate::stage2::{build_mixed_opponent_pool, MatchEvalResult, OpponentEntry, OpponentKind, Stage2Config};

/// Configuration for Stage B bi-level evolution of a 4D terminal [`ValueAnfis`] (`93` genes)
/// driving an inner deterministic proxy [`RheaPlanner`].
#[derive(Debug, Clone, PartialEq)]
pub struct BilevelConfig {
    pub horizon: usize,
    pub rollout_budget: usize,
    pub max_turns_per_match: usize,
    pub match_config: MatchConfig,
    pub optimizer: OptimizerKind,
    pub max_evaluations: usize,
    pub seed: u64,
}

impl Default for BilevelConfig {
    fn default() -> Self {
        Self {
            horizon: 5,
            rollout_budget: 40,
            max_turns_per_match: 400,
            match_config: MatchConfig::default(),
            optimizer: OptimizerKind::CmaEs,
            max_evaluations: 240,
            seed: 1,
        }
    }
}

/// Evaluates a single 2v2 match where Team 0 runs [`RheaPlanner`] (warm-started from
/// `frozen_racer`/`frozen_blocker`, scoring $H$-step horizon states with `value_fn`).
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
    let mut opp_team = controller::TeamController::new(1, OppRef(opp.racer.as_ref()), OppRef(opp.blocker.as_ref()));

    let mut friendly_fire_collisions = 0usize;
    let mut friendly_fire_impact_speed = 0.0_f64;
    let mut status = state.status();

    for _ in 0..bilevel_cfg.max_turns_per_match {
        if matches!(status, MatchStatus::Finished { .. }) {
            break;
        }
        let cmds0 = planner.decide_team(&state, 0);
        let cmds1 = opp_team.decide_team(&state);
        let mut commands = vec![PodCommand::new(0, 0, Action::Thrust(0)); state.pods().len()];
        for (idx, cmd) in cmds0 {
            commands[idx] = cmd;
        }
        for (idx, mut cmd) in cmds1 {
            if bilevel_cfg.match_config.max_thrust > 100 {
                if let Action::Thrust(t) = cmd.action {
                    cmd.action = Action::Thrust((t * bilevel_cfg.match_config.max_thrust) / 100);
                }
            }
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
        opponent_kind: opp.kind,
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

/// Parallel evaluator evolving a 93-gene [`ValueAnfis`] inside proxy RHEA 2v2 matches.
pub struct BilevelValueEvaluator {
    tracks: Vec<Track>,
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
        let ctrl = AnfisController::from_genes(racer_genes, blocker_genes)?;
        let pool = build_mixed_opponent_pool(ctrl.clone(), tuned_vector_params);
        let opponents: Vec<OpponentEntry> = pool
            .into_iter()
            .filter(|e| matches!(e.kind, OpponentKind::TunedVectorBaseline | OpponentKind::RacerWithRuleBlocker))
            .collect();
        Ok(Self {
            tracks,
            frozen_racer: ctrl.clone(),
            frozen_blocker: ctrl,
            opponents,
            bilevel_cfg,
            stage2_cfg,
        })
    }
}

impl Evaluator for BilevelValueEvaluator {
    fn evaluate(&self, genes: &[f64]) -> f64 {
        let Ok(value_fn) = ValueAnfis::from_genes(genes) else {
            return f64::INFINITY;
        };
        let mut total = 0.0;
        for (ti, track) in self.tracks.iter().enumerate() {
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

/// Evolves a 93-gene 4D terminal [`ValueAnfis`] using either CMA-ES or GA under `bilevel_cfg`.
pub fn evolve_bilevel_value_anfis_with_progress<P>(
    tracks: Vec<Track>,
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
    let evaluator = BilevelValueEvaluator::new(
        tracks,
        racer_genes,
        blocker_genes,
        tuned_vector_params,
        bilevel_cfg.clone(),
        stage2_cfg,
    )
    .map_err(|e| CheckpointError::Validation(e.to_string()))?;

    let repair = AnfisRepair::new(vec![AnfisSpec::terminal_value()]);
    let prior = vec![ValueAnfis::default_prior_genes()];
    let res = match bilevel_cfg.optimizer {
        OptimizerKind::CmaEs => CmaEsEngine::new(CmaEsConfig {
            max_evaluations: bilevel_cfg.max_evaluations.max(1),
            seed: bilevel_cfg.seed,
            minimize: true,
            ..CmaEsConfig::default()
        })
        .run_with_progress(ValueAnfis::GENE_COUNT, &prior, &evaluator, &repair, on_generation),
        OptimizerKind::Ga => {
            let pop = 16usize;
            let gens = (bilevel_cfg.max_evaluations / pop).saturating_sub(1);
            let mut full_seeds = Vec::new();
            full_seeds.extend(prior);
            let cfg = GaConfig {
                population_size: pop,
                generations: gens,
                seed: bilevel_cfg.seed,
                ..GaConfig::default()
            };
            let out = GaEngine::new(cfg).run_with_progress(
                ValueAnfis::GENE_COUNT,
                &full_seeds,
                &evaluator,
                &repair,
                &mut on_generation,
            );
            let _ = &on_generation;
            out
        }
    };

    Ok(BilevelResult {
        best_genes: res.best_genes,
        best_fitness: res.best_fitness,
        total_evaluations: res.total_evaluations,
        history: res.history,
    })
}

/// Saves evolved 93-gene `ValueAnfis` weights to JSON compatible with `export --value-checkpoint`.
pub fn save_value_genes_json(
    genes: &[f64],
    seed: u64,
    evaluations: usize,
    fitness: f64,
    path: impl AsRef<Path>,
) -> Result<(), CheckpointError> {
    if genes.len() != ValueAnfis::GENE_COUNT || genes.iter().any(|g| !g.is_finite()) {
        return Err(CheckpointError::Validation(
            "value_genes must contain 93 finite floats".to_string(),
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
