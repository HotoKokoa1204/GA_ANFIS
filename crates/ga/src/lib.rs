//! Multi-core parallel real-coded GA trainer for Stage 1 Racer and Stage 2 Blocker evolution.

pub mod checkpoint;
pub mod engine;
pub mod stage1;

pub use checkpoint::{CheckpointError, WeightCheckpoint};
pub use engine::{
    AnfisRepair, Evaluator, GaConfig, GaEngine, GaResult, GeneRepair, GenerationStats,
    MutationKind, NoopRepair,
};
pub use stage1::{
    evaluate_solo_track, evolve_stage1_anfis_racer, evolve_stage1_racer,
    evolve_stage1_racer_on_tracks, AnfisRacerFactory, Stage1Config, Stage1Evaluator, Stage1Report,
    TrackEvalResult,
};
