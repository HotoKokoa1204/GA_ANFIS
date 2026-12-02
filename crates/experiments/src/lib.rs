//! Evaluation suite for unseen tracks, Gaussian sensor noise, win-rate matrix, and 3D surface CSV export.

pub mod csv_export;
pub mod loader;
pub mod matrix;
pub mod noise;
pub mod runner;
pub mod stats;
pub mod unseen;

pub use csv_export::{
    export_anfis_surface_slice_csv, export_interpretability_csvs, render_anfis_mfs_csv,
    render_module_mfs_csv, render_surface_slice_csv, standard_surface_slices, AnfisModuleKind,
    ExportedCsvManifest, SurfaceSliceSpec, DEFAULT_MF_SAMPLE_POINTS, DEFAULT_SURFACE_GRID_STEPS,
};
pub use loader::{
    decode_anfis_checkpoint, decode_mlp_checkpoint, ExperimentError, ExperimentWeights, SeededMlp,
};
pub use matrix::{
    evaluate_pairwise_2v2_matrix, evaluate_win_rate_matrix, ContestantMeta, FamilyPairwiseSummary,
    MatrixContestant, PairwiseRecord, WinRateMatrix,
};
pub use noise::{
    evaluate_noise_stress_suite, perturb_blocker_features, perturb_racer_features, GaussianRng,
    NoiseLevelResult, NoiseStressConfig, NoiseStressReport, NoisyAnfisController,
    NoisyMlpController, NoisyVectorController, DEFAULT_NOISE_LEVELS, DEFAULT_NOISE_SEEDS,
};
pub use runner::{run_experiment_suite, ExperimentSuiteConfig, ExperimentSuiteReport};
pub use stats::MeanStd;
pub use unseen::{
    evaluate_default_unseen_suite, evaluate_unseen_suite, evaluate_unseen_tracks,
    UnseenBenchmarkConfig, UnseenModelSummary, UnseenSuiteReport, DEFAULT_UNSEEN_TRACK_COUNT,
};
