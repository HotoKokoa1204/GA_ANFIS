//! Handcrafted vector heuristic Racer/Blocker baselines and parameter-matched GA-MLP controllers.

pub mod mlp;
pub mod vector_heuristic;

pub use mlp::{MlpController, MlpError, MlpSpec, RoleMlp, DEFAULT_WEIGHT_BOUND};
pub use vector_heuristic::{
    evaluate_solo_tracks, tune_vector_heuristic_default, tune_vector_heuristic_on_tracks,
    RuleBlockerController, TuningReport, VectorHeuristicController, VectorHeuristicParams,
};
