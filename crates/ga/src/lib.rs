//! Multi-core parallel real-coded GA trainer for Stage 1 Racer and Stage 2 Blocker evolution.

pub mod bilevel;
pub mod checkpoint;
pub mod cmaes;
pub mod engine;
pub mod hof;
pub mod prior;
pub mod stage1;
pub mod stage2;
pub mod training;

pub use bilevel::{
    evaluate_rhea_2v2_match, evaluate_rhea_vs_progress_baseline_2v2_match,
    evolve_bilevel_value_anfis_with_progress, save_value_genes_json, BilevelConfig, BilevelResult,
    BilevelValueEvaluator,
};

pub use checkpoint::{CheckpointError, WeightCheckpoint};
pub use cmaes::{CmaEsConfig, CmaEsEngine, OptimizerKind};
pub use engine::{
    compute_stagnation_slots, effective_mutation, AnfisRepair, Evaluator, GaConfig, GaEngine,
    GaResult, GeneRepair, GenerationStats, MutationKind, NoopRepair, StagnationSlots, StepContext,
};
pub use hof::{AdaptiveStage2Evaluator, DynamicStage1Evaluator, HallOfFame};
pub use prior::{
    blocker_fuzzy_prior_genes, blocker_fuzzy_prior_population, racer_fuzzy_prior_genes,
    racer_fuzzy_prior_population,
};
pub use stage1::{
    evaluate_solo_track, evolve_stage1_anfis_racer, evolve_stage1_racer,
    evolve_stage1_racer_on_tracks, evolve_stage1_racer_on_tracks_seeded,
    evolve_stage1_racer_on_tracks_with_progress, AnfisRacerFactory, Stage1Config,
    Stage1Evaluator, Stage1Report, TrackEvalResult,
};
pub use stage2::{
    build_mixed_opponent_pool, evaluate_2v2_match, evolve_stage2_anfis_blocker,
    evolve_stage2_anfis_blocker_seeded, evolve_stage2_anfis_blocker_with_progress,
    evolve_stage2_blocker_on_tracks, evolve_stage2_blocker_on_tracks_with_progress,
    evolve_stage2_mlp_blocker, evolve_stage2_mlp_blocker_seeded,
    evolve_stage2_mlp_blocker_with_progress, AnfisBlockerAdapter, AnfisBlockerFactory,
    MatchEvalResult, MlpBlockerAdapter, MlpBlockerFactory, OpponentEntry, OpponentKind,
    Stage2Config, Stage2Evaluator, Stage2Report,
};
pub use training::{
    load_vector_params_json, run_anfis_pipeline, run_anfis_pipeline_with_progress,
    run_default_training_suite, run_mlp_pipeline, run_mlp_pipeline_with_progress,
    run_training_suite, run_training_suite_to_dir, run_training_suite_with_progress,
    save_vector_params_json, ModelSelection, SeedRunResult, StageProgress, TrainingBundle,
    TrainingConfig, DEFAULT_SEEDS,
};
