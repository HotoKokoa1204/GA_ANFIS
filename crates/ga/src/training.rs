use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use baselines::{
    tune_vector_heuristic_on_tracks, MlpController, MlpSpec, RuleBlockerController,
    VectorHeuristicController, VectorHeuristicParams,
};
use controller::{AnfisController, Controller, RoleAnfis};
use sim::{generate_dynamic_training_tracks, generate_training_tracks, Track};

use crate::checkpoint::{CheckpointError, WeightCheckpoint};
use crate::cmaes::{CmaEsConfig, CmaEsEngine, OptimizerKind};
use crate::engine::{
    AnfisRepair, Evaluator, GaConfig, GaEngine, GaResult, GeneRepair, GenerationStats, NoopRepair,
    StepContext,
};
use crate::hof::{AdaptiveStage2Evaluator, DynamicStage1Evaluator, HallOfFame};
use crate::prior::{blocker_fuzzy_prior_population, racer_fuzzy_prior_population};
use crate::stage1::{Stage1Config, Stage1Evaluator};
use crate::stage2::{build_mixed_opponent_pool, OpponentEntry, OpponentKind, Stage2Config, Stage2Evaluator};

/// Per-generation progress snapshot emitted during Stage 1 and Stage 2 training.
#[derive(Debug, Clone, Copy)]
pub struct StageProgress<'a> {
    pub model: &'static str,
    pub seed: u64,
    pub stage: &'static str,
    pub stats: &'a GenerationStats,
    pub total_generations: usize,
}

/// Default 5 training seeds used for full multi-seed equal-budget runs.
pub const DEFAULT_SEEDS: [u64; 5] = [1, 2, 3, 4, 5];

/// Model family selection for [`run_training_suite`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelSelection {
    Both,
    AnfisOnly,
    MlpOnly,
}

/// Full Stage 1 + Stage 2 multi-seed training configuration shared identically across GA-ANFIS and GA-MLP.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainingConfig {
    pub optimizer: OptimizerKind,
    /// Optional explicit evaluation budget per stage (`None` uses `pop * (gens + 1)`).
    pub max_evaluations: Option<usize>,
    pub stage1_ga: GaConfig,
    pub stage2_ga: GaConfig,
    pub stage1: Stage1Config,
    pub stage2: Stage2Config,
    pub seeds: Vec<u64>,
    pub models: ModelSelection,
    pub fuzzy_prior: bool,
    /// Enables CRN dynamic track mini-batches rotated every `crn_rotate_every` generations.
    pub dynamic_tracks: bool,
    pub crn_rotate_every: usize,
    /// Enables sliding-window Hall-of-Fame opponent pool in Stage 2.
    pub hof: bool,
    pub hof_interval: usize,
    pub hof_capacity: usize,
    pub resume_anfis: Option<WeightCheckpoint>,
    pub resume_mlp: Option<WeightCheckpoint>,
}

impl Default for TrainingConfig {
    fn default() -> Self {
        Self {
            optimizer: OptimizerKind::Ga,
            max_evaluations: None,
            stage1_ga: GaConfig::default(),
            stage2_ga: GaConfig::default(),
            stage1: Stage1Config::default(),
            stage2: Stage2Config::default(),
            seeds: DEFAULT_SEEDS.to_vec(),
            models: ModelSelection::Both,
            fuzzy_prior: false,
            dynamic_tracks: false,
            crn_rotate_every: 5,
            hof: false,
            hof_interval: 10,
            hof_capacity: 3,
            resume_anfis: None,
            resume_mlp: None,
        }
    }
}

/// Complete Stage 1 + Stage 2 result for a single `(model, seed)` run.
#[derive(Debug, Clone, PartialEq)]
pub struct SeedRunResult {
    pub model: String,
    pub seed: u64,
    pub stage1_fitness: f64,
    pub stage1_evaluations: usize,
    pub stage2_fitness: f64,
    pub stage2_evaluations: usize,
    pub stage1_history: Vec<GenerationStats>,
    pub stage2_history: Vec<GenerationStats>,
    pub stage1_checkpoint: WeightCheckpoint,
    pub checkpoint: WeightCheckpoint,
}

/// Bundled multi-seed training output for GA-ANFIS, GA-MLP, and the tuned handcrafted baseline.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainingBundle {
    pub tuned_vector_params: VectorHeuristicParams,
    pub anfis_runs: Vec<SeedRunResult>,
    pub mlp_runs: Vec<SeedRunResult>,
}

impl TrainingBundle {
    pub fn best_anfis(&self) -> Option<&SeedRunResult> {
        best_run(&self.anfis_runs)
    }

    pub fn best_mlp(&self) -> Option<&SeedRunResult> {
        best_run(&self.mlp_runs)
    }

    /// Saves all per-seed and best [`WeightCheckpoint`] files, `vector_params.json`,
    /// `convergence_history.csv`, and `manifest.json` into `out_dir`.
    pub fn save_to_dir(&self, out_dir: impl AsRef<Path>) -> Result<(), CheckpointError> {
        let dir = out_dir.as_ref();
        fs::create_dir_all(dir)?;

        save_vector_params_json(&self.tuned_vector_params, dir.join("vector_params.json"))?;
        save_model_runs(&self.anfis_runs, &dir.join("ga-anfis"))?;
        save_model_runs(&self.mlp_runs, &dir.join("ga-mlp"))?;

        fs::write(dir.join("convergence_history.csv"), self.convergence_history_csv())?;
        let manifest = self.manifest_json();
        fs::write(dir.join("manifest.json"), manifest)?;
        Ok(())
    }

    /// Renders per-generation Stage 1 + Stage 2 convergence history across all completed runs as CSV.
    pub fn convergence_history_csv(&self) -> String {
        let mut out = String::from(
            "model,seed,stage,generation,evaluations,best_fitness,mean_fitness,worst_fitness\n",
        );
        for run in self.anfis_runs.iter().chain(self.mlp_runs.iter()) {
            write_stage_history(&mut out, &run.model, run.seed, "stage1", &run.stage1_history);
            write_stage_history(&mut out, &run.model, run.seed, "stage2", &run.stage2_history);
        }
        out
    }

    fn manifest_json(&self) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str("{\n");
        let _ = writeln!(
            out,
            "  \"best_anfis_seed\": {},",
            self.best_anfis()
                .map_or_else(|| "null".to_string(), |r| r.seed.to_string())
        );
        let _ = writeln!(
            out,
            "  \"best_mlp_seed\": {},",
            self.best_mlp()
                .map_or_else(|| "null".to_string(), |r| r.seed.to_string())
        );
        out.push_str("  \"ga_anfis\": ");
        write_runs_summary(&mut out, &self.anfis_runs);
        out.push_str(",\n  \"ga_mlp\": ");
        write_runs_summary(&mut out, &self.mlp_runs);
        out.push_str("\n}\n");
        out
    }
}

fn best_run(runs: &[SeedRunResult]) -> Option<&SeedRunResult> {
    runs.iter().min_by(|a, b| {
        a.stage2_fitness
            .total_cmp(&b.stage2_fitness)
            .then_with(|| a.seed.cmp(&b.seed))
    })
}

fn save_model_runs(runs: &[SeedRunResult], model_dir: &Path) -> Result<(), CheckpointError> {
    if runs.is_empty() {
        return Ok(());
    }
    fs::create_dir_all(model_dir)?;
    for run in runs {
        run.stage1_checkpoint
            .save_to_path(model_dir.join(format!("stage1_seed_{}.json", run.seed)))?;
        run.checkpoint
            .save_to_path(model_dir.join(format!("seed_{}.json", run.seed)))?;
    }
    if let Some(best) = best_run(runs) {
        best.checkpoint.save_to_path(model_dir.join("best.json"))?;
    }
    Ok(())
}

fn write_runs_summary(out: &mut String, runs: &[SeedRunResult]) {
    out.push('[');
    for (i, r) in runs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "\n    {{\"seed\": {}, \"stage1_fitness\": {:?}, \"stage1_evaluations\": {}, \"stage2_fitness\": {:?}, \"stage2_evaluations\": {}}}",
            r.seed, r.stage1_fitness, r.stage1_evaluations, r.stage2_fitness, r.stage2_evaluations
        );
    }
    if !runs.is_empty() {
        out.push_str("\n  ");
    }
    out.push(']');
}

/// Runs deterministic Stage 1 + Stage 2 GA-ANFIS evolution for a single `seed`.
pub fn run_anfis_pipeline(
    tracks: &[Track],
    tuned_vector_params: VectorHeuristicParams,
    config: &TrainingConfig,
    seed: u64,
) -> SeedRunResult {
    run_anfis_pipeline_with_progress(tracks, tuned_vector_params, config, seed, |_| {})
}

fn write_stage_history(
    out: &mut String,
    model: &str,
    seed: u64,
    stage: &str,
    history: &[GenerationStats],
) {
    for h in history {
        let _ = writeln!(
            out,
            "{model},{seed},{stage},{},{},{:.6},{:.6},{:.6}",
            h.generation, h.evaluations, h.best_fitness, h.mean_fitness, h.worst_fitness
        );
    }
}

fn resume_seeds(ckpt: Option<&WeightCheckpoint>) -> (Vec<Vec<f64>>, Vec<Vec<f64>>) {
    match ckpt {
        Some(c) => {
            let s1 = vec![c.racer_genes.clone()];
            let s2 = c.blocker_genes.as_ref().map_or_else(Vec::new, |b| vec![b.clone()]);
            (s1, s2)
        }
        None => (Vec::new(), Vec::new()),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_optimizer_with_schedule<E: Evaluator, R: GeneRepair, F>(
    optimizer: OptimizerKind,
    max_evaluations: Option<usize>,
    ga_cfg: GaConfig,
    gene_len: usize,
    seeds: &[Vec<f64>],
    evaluator: &E,
    repair: &R,
    on_step: F,
) -> GaResult
where
    F: FnMut(&StepContext<'_>, &GenerationStats, usize) -> bool,
{
    match optimizer {
        OptimizerKind::Ga => {
            GaEngine::new(ga_cfg).run_with_schedule(gene_len, seeds, evaluator, repair, on_step)
        }
        OptimizerKind::CmaEs => {
            let max_evals = max_evaluations
                .unwrap_or_else(|| ga_cfg.population_size * (ga_cfg.generations + 1))
                .max(1);
            let cma_cfg = CmaEsConfig {
                max_evaluations: max_evals,
                seed: ga_cfg.seed,
                minimize: true,
                ..CmaEsConfig::default()
            };
            CmaEsEngine::new(cma_cfg).run_with_schedule(gene_len, seeds, evaluator, repair, on_step)
        }
    }
}

fn push_unique_candidate(candidates: &mut Vec<Vec<f64>>, candidate: &[f64]) {
    if !candidates.iter().any(|c| c == candidate) {
        candidates.push(candidate.to_vec());
    }
}

fn select_best_on_validation<E: Evaluator>(
    evaluator: &E,
    candidates: &[Vec<f64>],
    fallback_genes: Vec<f64>,
    fallback_fitness: f64,
) -> (Vec<f64>, f64) {
    let mut best_genes = fallback_genes;
    let mut best_fit = f64::INFINITY;
    for cand in candidates {
        let fit = evaluator.evaluate(cand);
        if fit.is_finite() && fit < best_fit {
            best_fit = fit;
            best_genes = cand.clone();
        }
    }
    if best_fit.is_finite() {
        (best_genes, best_fit)
    } else {
        (best_genes, fallback_fitness)
    }
}

#[allow(clippy::too_many_arguments)]
fn run_stage1_generic<F, C, Err, R, P>(
    tracks: &[Track],
    ga_cfg: GaConfig,
    stage1_cfg: &Stage1Config,
    config: &TrainingConfig,
    seed: u64,
    model_label: &'static str,
    gene_len: usize,
    seeds: &[Vec<f64>],
    repair: &R,
    build_controller: F,
    on_progress: &mut P,
) -> GaResult
where
    F: Fn(&[f64]) -> Result<C, Err> + Sync + Copy,
    C: Controller,
    R: GeneRepair,
    P: FnMut(StageProgress<'_>),
{
    let val_eval = Stage1Evaluator::new(tracks.to_vec(), stage1_cfg.clone(), build_controller);
    if !config.dynamic_tracks {
        return run_optimizer_with_schedule(
            config.optimizer,
            config.max_evaluations,
            ga_cfg,
            gene_len,
            seeds,
            &val_eval,
            repair,
            |_, stats, total_generations| {
                on_progress(StageProgress {
                    model: model_label,
                    seed,
                    stage: "stage1",
                    stats,
                    total_generations,
                });
                false
            },
        );
    }

    let batch_size = tracks.len().max(12);
    let rotate_every = config.crn_rotate_every.max(1);
    let dyn_eval = DynamicStage1Evaluator::new(
        generate_dynamic_training_tracks(seed, 0, batch_size),
        stage1_cfg.clone(),
        build_controller,
    );
    let mut batch_idx = 0usize;
    let mut epoch_candidates: Vec<Vec<f64>> = Vec::new();
    let mut res = run_optimizer_with_schedule(
        config.optimizer,
        config.max_evaluations,
        ga_cfg,
        gene_len,
        seeds,
        &dyn_eval,
        repair,
        |ctx, stats, total_generations| {
            on_progress(StageProgress {
                model: model_label,
                seed,
                stage: "stage1",
                stats,
                total_generations,
            });
            if ctx.generation > 0 && ctx.generation.is_multiple_of(rotate_every) {
                push_unique_candidate(&mut epoch_candidates, ctx.best_genes);
                batch_idx += 1;
                dyn_eval.set_tracks(generate_dynamic_training_tracks(seed, batch_idx, batch_size));
                true
            } else {
                false
            }
        },
    );
    push_unique_candidate(&mut epoch_candidates, &res.best_genes);
    let (best_genes, best_fitness) =
        select_best_on_validation(&val_eval, &epoch_candidates, res.best_genes, res.best_fitness);
    res.best_genes = best_genes;
    res.best_fitness = best_fitness;
    res
}

fn build_hof_anchors<Rc>(
    frozen_racer: Rc,
    tuned_vector_params: VectorHeuristicParams,
) -> Vec<OpponentEntry>
where
    Rc: Controller + Send + Sync + 'static,
{
    let rule_blocker = RuleBlockerController::new(tuned_vector_params);
    let vector_ctrl = VectorHeuristicController::new(tuned_vector_params);
    vec![
        OpponentEntry::new(
            OpponentKind::TunedVectorBaseline,
            "tuned_vector_baseline",
            vector_ctrl,
            vector_ctrl,
        ),
        OpponentEntry::new(
            OpponentKind::RacerWithRuleBlocker,
            "frozen_racer+rule_blocker",
            frozen_racer,
            rule_blocker,
        ),
    ]
}

#[allow(clippy::too_many_arguments)]
fn run_stage2_generic<Rc, F, B, Err, R, P>(
    tracks: &[Track],
    frozen_racer: Rc,
    tuned_vector_params: VectorHeuristicParams,
    ga_cfg: GaConfig,
    stage2_cfg: &Stage2Config,
    config: &TrainingConfig,
    seed: u64,
    s2_seed: u64,
    model_label: &'static str,
    gene_len: usize,
    seeds: &[Vec<f64>],
    repair: &R,
    build_blocker: F,
    on_progress: &mut P,
) -> GaResult
where
    Rc: Controller + Send + Sync + Clone + 'static,
    F: Fn(&[f64]) -> Result<B, Err> + Sync + Copy,
    B: Controller + Send + Sync + 'static,
    R: GeneRepair,
    P: FnMut(StageProgress<'_>),
{
    let val_opponents = build_mixed_opponent_pool(frozen_racer.clone(), tuned_vector_params);
    let val_eval = Stage2Evaluator::new(
        tracks.to_vec(),
        frozen_racer.clone(),
        val_opponents.clone(),
        stage2_cfg.clone(),
        build_blocker,
    );

    if !config.dynamic_tracks && !config.hof {
        return run_optimizer_with_schedule(
            config.optimizer,
            config.max_evaluations,
            ga_cfg,
            gene_len,
            seeds,
            &val_eval,
            repair,
            |_, stats, total_generations| {
                on_progress(StageProgress {
                    model: model_label,
                    seed,
                    stage: "stage2",
                    stats,
                    total_generations,
                });
                false
            },
        );
    }

    let batch_size = tracks.len().max(12);
    let initial_tracks = if config.dynamic_tracks {
        generate_dynamic_training_tracks(s2_seed, 0, batch_size)
    } else {
        tracks.to_vec()
    };
    let anchors = if config.hof {
        build_hof_anchors(frozen_racer.clone(), tuned_vector_params)
    } else {
        val_opponents
    };
    let adaptive_eval = AdaptiveStage2Evaluator::new(
        initial_tracks,
        frozen_racer.clone(),
        anchors.clone(),
        stage2_cfg.clone(),
        build_blocker,
    );

    let rotate_every = config.crn_rotate_every.max(1);
    let hof_interval = config.hof_interval.max(1);
    let mut hof = HallOfFame::new(config.hof_capacity.max(1));
    let mut batch_idx = 0usize;
    let mut epoch_candidates: Vec<Vec<f64>> = Vec::new();

    let mut res = run_optimizer_with_schedule(
        config.optimizer,
        config.max_evaluations,
        ga_cfg,
        gene_len,
        seeds,
        &adaptive_eval,
        repair,
        |ctx, stats, total_generations| {
            on_progress(StageProgress {
                model: model_label,
                seed,
                stage: "stage2",
                stats,
                total_generations,
            });
            let mut changed = false;
            if config.dynamic_tracks && ctx.generation > 0 && ctx.generation.is_multiple_of(rotate_every)
            {
                push_unique_candidate(&mut epoch_candidates, ctx.best_genes);
                batch_idx += 1;
                adaptive_eval.set_tracks(generate_dynamic_training_tracks(
                    s2_seed, batch_idx, batch_size,
                ));
                changed = true;
            }
            if config.hof && ctx.generation > 0 && ctx.generation.is_multiple_of(hof_interval) {
                if let Ok(champ_blocker) = build_blocker(ctx.best_genes) {
                    let entry = OpponentEntry::new(
                        OpponentKind::RacerWithRuleBlocker,
                        format!("hof_gen_{}", ctx.generation),
                        frozen_racer.clone(),
                        champ_blocker,
                    );
                    hof.push(entry);
                    let mut pool = anchors.clone();
                    pool.extend(hof.entries());
                    adaptive_eval.set_opponents(pool);
                    changed = true;
                }
            }
            changed
        },
    );

    if config.dynamic_tracks || config.hof {
        push_unique_candidate(&mut epoch_candidates, &res.best_genes);
        let (best_genes, best_fitness) = select_best_on_validation(
            &val_eval,
            &epoch_candidates,
            res.best_genes,
            res.best_fitness,
        );
        res.best_genes = best_genes;
        res.best_fitness = best_fitness;
    }
    res
}

/// Runs deterministic Stage 1 + Stage 2 GA-ANFIS evolution for a single `seed` while reporting
/// per-generation progress.
pub fn run_anfis_pipeline_with_progress<P>(
    tracks: &[Track],
    tuned_vector_params: VectorHeuristicParams,
    config: &TrainingConfig,
    seed: u64,
    mut on_progress: P,
) -> SeedRunResult
where
    P: FnMut(StageProgress<'_>),
{
    let (mut s1_seeds, mut s2_seeds) = resume_seeds(config.resume_anfis.as_ref());
    let s1_ga = GaConfig {
        seed,
        ..config.stage1_ga.clone()
    };
    let s2_seed = derive_stage2_seed(seed);
    let s2_ga = GaConfig {
        seed: s2_seed,
        ..config.stage2_ga.clone()
    };
    if config.fuzzy_prior {
        s1_seeds.extend(racer_fuzzy_prior_population(s1_ga.population_size, seed));
        s2_seeds.extend(blocker_fuzzy_prior_population(s2_ga.population_size, s2_seed));
    }
    let s1_gen = s1_ga.generations;
    let s1_res = run_stage1_generic(
        tracks,
        s1_ga,
        &config.stage1,
        config,
        seed,
        "ga-anfis",
        RoleAnfis::RACER_GENE_COUNT,
        &s1_seeds,
        &AnfisRepair::racer(),
        AnfisController::from_racer_genes,
        &mut on_progress,
    );

    let frozen_racer = AnfisController::from_racer_genes(&s1_res.best_genes)
        .expect("evolved Stage 1 ANFIS Racer genes must decode cleanly");

    let s2_gen = s2_ga.generations;
    let s2_res = run_stage2_generic(
        tracks,
        frozen_racer,
        tuned_vector_params,
        s2_ga,
        &config.stage2,
        config,
        seed,
        s2_seed,
        "ga-anfis",
        RoleAnfis::BLOCKER_GENE_COUNT,
        &s2_seeds,
        &AnfisRepair::blocker(),
        crate::stage2::AnfisBlockerAdapter::from_genes,
        &mut on_progress,
    );

    build_seed_result(
        "ga-anfis",
        seed,
        s1_gen,
        s1_res.best_fitness,
        s1_res.total_evaluations,
        s1_res.best_genes,
        s1_res.history,
        s2_gen,
        s2_res.best_fitness,
        s2_res.total_evaluations,
        s2_res.best_genes,
        s2_res.history,
    )
}

/// Runs deterministic Stage 1 + Stage 2 GA-MLP evolution for a single `seed` under identical GA
/// operators and evaluation budgets.
pub fn run_mlp_pipeline(
    tracks: &[Track],
    tuned_vector_params: VectorHeuristicParams,
    config: &TrainingConfig,
    seed: u64,
) -> SeedRunResult {
    run_mlp_pipeline_with_progress(tracks, tuned_vector_params, config, seed, |_| {})
}

/// Runs deterministic Stage 1 + Stage 2 GA-MLP evolution for a single `seed` while reporting
/// per-generation progress.
pub fn run_mlp_pipeline_with_progress<P>(
    tracks: &[Track],
    tuned_vector_params: VectorHeuristicParams,
    config: &TrainingConfig,
    seed: u64,
    mut on_progress: P,
) -> SeedRunResult
where
    P: FnMut(StageProgress<'_>),
{
    let (s1_seeds, s2_seeds) = resume_seeds(config.resume_mlp.as_ref());
    let s1_ga = GaConfig {
        seed,
        ..config.stage1_ga.clone()
    };
    let s1_gen = s1_ga.generations;
    let s1_res = run_stage1_generic(
        tracks,
        s1_ga,
        &config.stage1,
        config,
        seed,
        "ga-mlp",
        MlpSpec::racer().gene_count(),
        &s1_seeds,
        &NoopRepair,
        MlpController::from_racer_genes,
        &mut on_progress,
    );

    let frozen_racer = MlpController::from_racer_genes(&s1_res.best_genes)
        .expect("evolved Stage 1 MLP Racer genes must decode cleanly");

    let s2_seed = derive_stage2_seed(seed);
    let s2_ga = GaConfig {
        seed: s2_seed,
        ..config.stage2_ga.clone()
    };
    let s2_gen = s2_ga.generations;
    let s2_res = run_stage2_generic(
        tracks,
        frozen_racer,
        tuned_vector_params,
        s2_ga,
        &config.stage2,
        config,
        seed,
        s2_seed,
        "ga-mlp",
        MlpSpec::blocker().gene_count(),
        &s2_seeds,
        &NoopRepair,
        crate::stage2::MlpBlockerAdapter::from_genes,
        &mut on_progress,
    );

    build_seed_result(
        "ga-mlp",
        seed,
        s1_gen,
        s1_res.best_fitness,
        s1_res.total_evaluations,
        s1_res.best_genes,
        s1_res.history,
        s2_gen,
        s2_res.best_fitness,
        s2_res.total_evaluations,
        s2_res.best_genes,
        s2_res.history,
    )
}

/// Runs the complete multi-seed equal-budget training suite on `tracks`.
pub fn run_training_suite(tracks: &[Track], config: &TrainingConfig) -> TrainingBundle {
    run_training_suite_with_progress(tracks, config, |_| {}, |_| {})
}

/// Runs the complete multi-seed equal-budget training suite while emitting per-generation progress
/// and per-seed completion callbacks.
pub fn run_training_suite_with_progress<P, S>(
    tracks: &[Track],
    config: &TrainingConfig,
    mut on_progress: P,
    mut on_seed_complete: S,
) -> TrainingBundle
where
    P: FnMut(StageProgress<'_>),
    S: FnMut(&SeedRunResult),
{
    assert!(
        !tracks.is_empty(),
        "run_training_suite requires at least one track"
    );
    assert!(
        !config.seeds.is_empty(),
        "run_training_suite requires at least one seed"
    );

    let tuning = tune_vector_heuristic_on_tracks(tracks);
    let tuned_vector_params = tuning.params;

    let mut anfis_runs = Vec::new();
    let mut mlp_runs = Vec::new();

    for &seed in &config.seeds {
        if matches!(config.models, ModelSelection::Both | ModelSelection::AnfisOnly) {
            let run = run_anfis_pipeline_with_progress(
                tracks,
                tuned_vector_params,
                config,
                seed,
                &mut on_progress,
            );
            on_seed_complete(&run);
            anfis_runs.push(run);
        }
        if matches!(config.models, ModelSelection::Both | ModelSelection::MlpOnly) {
            let run = run_mlp_pipeline_with_progress(
                tracks,
                tuned_vector_params,
                config,
                seed,
                &mut on_progress,
            );
            on_seed_complete(&run);
            mlp_runs.push(run);
        }
    }

    TrainingBundle {
        tuned_vector_params,
        anfis_runs,
        mlp_runs,
    }
}

/// Runs the multi-seed training suite while reporting live progress and incrementally saving
/// `vector_params.json`, per-seed checkpoints, `best.json`, and `manifest.json` after each seed.
pub fn run_training_suite_to_dir<P>(
    tracks: &[Track],
    config: &TrainingConfig,
    out_dir: impl AsRef<Path>,
    mut on_progress: P,
) -> Result<TrainingBundle, CheckpointError>
where
    P: FnMut(StageProgress<'_>),
{
    assert!(
        !tracks.is_empty(),
        "run_training_suite_to_dir requires at least one track"
    );
    assert!(
        !config.seeds.is_empty(),
        "run_training_suite_to_dir requires at least one seed"
    );

    let dir = out_dir.as_ref();
    fs::create_dir_all(dir)?;

    let tuning = tune_vector_heuristic_on_tracks(tracks);
    let tuned_vector_params = tuning.params;
    save_vector_params_json(&tuned_vector_params, dir.join("vector_params.json"))?;

    let mut bundle = TrainingBundle {
        tuned_vector_params,
        anfis_runs: Vec::new(),
        mlp_runs: Vec::new(),
    };

    for &seed in &config.seeds {
        if matches!(config.models, ModelSelection::Both | ModelSelection::AnfisOnly) {
            let run = run_anfis_pipeline_with_progress(
                tracks,
                tuned_vector_params,
                config,
                seed,
                &mut on_progress,
            );
            bundle.anfis_runs.push(run);
            save_model_runs(&bundle.anfis_runs, &dir.join("ga-anfis"))?;
            fs::write(dir.join("convergence_history.csv"), bundle.convergence_history_csv())?;
            fs::write(dir.join("manifest.json"), bundle.manifest_json())?;
        }
        if matches!(config.models, ModelSelection::Both | ModelSelection::MlpOnly) {
            let run = run_mlp_pipeline_with_progress(
                tracks,
                tuned_vector_params,
                config,
                seed,
                &mut on_progress,
            );
            bundle.mlp_runs.push(run);
            save_model_runs(&bundle.mlp_runs, &dir.join("ga-mlp"))?;
            fs::write(dir.join("convergence_history.csv"), bundle.convergence_history_csv())?;
            fs::write(dir.join("manifest.json"), bundle.manifest_json())?;
        }
    }

    Ok(bundle)
}

/// Runs [`run_training_suite`] across the 12 shared `sim::generate_training_tracks()`.
pub fn run_default_training_suite(config: &TrainingConfig) -> TrainingBundle {
    let tracks = generate_training_tracks();
    run_training_suite(&tracks, config)
}

#[allow(clippy::too_many_arguments)]
fn build_seed_result(
    model: &str,
    seed: u64,
    s1_gen: usize,
    s1_fitness: f64,
    s1_evals: usize,
    racer_genes: Vec<f64>,
    stage1_history: Vec<GenerationStats>,
    s2_gen: usize,
    s2_fitness: f64,
    s2_evals: usize,
    blocker_genes: Vec<f64>,
    stage2_history: Vec<GenerationStats>,
) -> SeedRunResult {
    let stage1_checkpoint = WeightCheckpoint {
        model: model.to_string(),
        stage: "stage1".to_string(),
        seed,
        generation: s1_gen,
        evaluations: s1_evals,
        fitness: s1_fitness,
        racer_genes: racer_genes.clone(),
        blocker_genes: None,
    };
    let checkpoint = WeightCheckpoint {
        model: model.to_string(),
        stage: "stage2".to_string(),
        seed,
        generation: s2_gen,
        evaluations: s1_evals + s2_evals,
        fitness: s2_fitness,
        racer_genes,
        blocker_genes: Some(blocker_genes),
    };
    SeedRunResult {
        model: model.to_string(),
        seed,
        stage1_fitness: s1_fitness,
        stage1_evaluations: s1_evals,
        stage2_fitness: s2_fitness,
        stage2_evaluations: s2_evals,
        stage1_history,
        stage2_history,
        stage1_checkpoint,
        checkpoint,
    }
}

#[inline]
const fn derive_stage2_seed(seed: u64) -> u64 {
    seed ^ 0x9E37_79B9_7F4A_7C15
}

/// Saves tuned [`VectorHeuristicParams`] to JSON without external serialization crates.
pub fn save_vector_params_json(
    params: &VectorHeuristicParams,
    path: impl AsRef<Path>,
) -> Result<(), CheckpointError> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let json = format!(
        "{{\n  \"vel_comp_k\": {:?},\n  \"turn_full_angle_deg\": {:?},\n  \"turn_stop_angle_deg\": {:?},\n  \"brake_dist\": {:?},\n  \"corner_angle_deg\": {:?},\n  \"corner_min_thrust_factor\": {:?}\n}}\n",
        params.vel_comp_k,
        params.turn_full_angle_deg,
        params.turn_stop_angle_deg,
        params.brake_dist,
        params.corner_angle_deg,
        params.corner_min_thrust_factor,
    );
    fs::write(path, json)?;
    Ok(())
}

/// Loads [`VectorHeuristicParams`] from a JSON file written by [`save_vector_params_json`].
pub fn load_vector_params_json(
    path: impl AsRef<Path>,
) -> Result<VectorHeuristicParams, CheckpointError> {
    let text = fs::read_to_string(path)?;
    parse_vector_params_json(&text)
}

fn parse_vector_params_json(text: &str) -> Result<VectorHeuristicParams, CheckpointError> {
    let trimmed = text.trim();
    let inner = trimmed
        .strip_prefix('{')
        .and_then(|s| s.strip_suffix('}'))
        .ok_or_else(|| CheckpointError::Parse("expected JSON object for VectorHeuristicParams".to_string()))?;

    let mut params = VectorHeuristicParams::default();
    let mut seen = [false; 6];
    for entry in inner.split(',') {
        let entry = entry.trim();
        if entry.is_empty() {
            continue;
        }
        let (k_raw, v_raw) = entry.split_once(':').ok_or_else(|| {
            CheckpointError::Parse(format!("invalid key-value entry '{entry}'"))
        })?;
        let key = k_raw.trim().trim_matches('"');
        let val: f64 = v_raw
            .trim()
            .parse()
            .map_err(|e| CheckpointError::Parse(format!("invalid f64 for '{key}': {e}")))?;
        if !val.is_finite() {
            return Err(CheckpointError::Validation(format!(
                "non-finite value for '{key}'"
            )));
        }
        match key {
            "vel_comp_k" => {
                params.vel_comp_k = val;
                seen[0] = true;
            }
            "turn_full_angle_deg" => {
                params.turn_full_angle_deg = val;
                seen[1] = true;
            }
            "turn_stop_angle_deg" => {
                params.turn_stop_angle_deg = val;
                seen[2] = true;
            }
            "brake_dist" => {
                params.brake_dist = val;
                seen[3] = true;
            }
            "corner_angle_deg" => {
                params.corner_angle_deg = val;
                seen[4] = true;
            }
            "corner_min_thrust_factor" => {
                params.corner_min_thrust_factor = val;
                seen[5] = true;
            }
            other => {
                return Err(CheckpointError::Parse(format!(
                    "unknown VectorHeuristicParams field '{other}'"
                )));
            }
        }
    }

    if !seen.iter().all(|&s| s) {
        return Err(CheckpointError::Parse(
            "missing required field in VectorHeuristicParams JSON".to_string(),
        ));
    }
    Ok(params)
}
