use std::fmt::Write as _;
use std::path::Path;

use controller::Controller;
use ga::{evaluate_solo_track, Stage1Config, TrackEvalResult};
use sim::{generate_unseen_tracks, Track};

use crate::csv_export::write_csv_file;
use crate::loader::{ExperimentError, ExperimentWeights};
use crate::stats::MeanStd;

/// Default number of disjoint unseen evaluation tracks (`>= 20` per spec).
pub const DEFAULT_UNSEEN_TRACK_COUNT: usize = 24;

/// Configuration for the unseen-track generalization benchmark.
#[derive(Debug, Clone, PartialEq)]
pub struct UnseenBenchmarkConfig {
    pub track_count: usize,
    pub stage1: Stage1Config,
}

impl Default for UnseenBenchmarkConfig {
    fn default() -> Self {
        Self {
            track_count: DEFAULT_UNSEEN_TRACK_COUNT,
            stage1: Stage1Config::default(),
        }
    }
}

/// Solo time-trial generalization summary for a single controller across unseen tracks.
#[derive(Debug, Clone, PartialEq)]
pub struct UnseenModelSummary {
    pub model_name: String,
    pub tracks_total: usize,
    pub completed_tracks: usize,
    pub completion_rate: f64,
    pub completed_turns: Option<MeanStd>,
    pub fitness_score: MeanStd,
    pub track_results: Vec<TrackEvalResult>,
}

/// Aggregated unseen-track comparison across GA-ANFIS, Tuned Vector Heuristic, and multi-seed GA-MLP.
#[derive(Debug, Clone, PartialEq)]
pub struct UnseenSuiteReport {
    pub tracks_total: usize,
    pub anfis: UnseenModelSummary,
    pub vector_heuristic: UnseenModelSummary,
    pub mlp_per_seed: Vec<(u64, UnseenModelSummary)>,
    pub mlp_completion_rate: Option<MeanStd>,
    pub mlp_completed_turns: Option<MeanStd>,
    pub mlp_fitness_score: Option<MeanStd>,
}

impl UnseenSuiteReport {
    /// Serializes the unseen-track benchmark summary table as CSV.
    pub fn to_csv_string(&self) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str(
            "model,tracks_total,completed_tracks,completion_rate,mean_continuous_turns,std_continuous_turns,mean_fitness,std_fitness\n",
        );
        append_summary_row(&mut out, &self.anfis);
        append_summary_row(&mut out, &self.vector_heuristic);
        for (_, summary) in &self.mlp_per_seed {
            append_summary_row(&mut out, summary);
        }
        if let (Some(cr), Some(fit)) = (&self.mlp_completion_rate, &self.mlp_fitness_score) {
            let (turns_mean, turns_std) = match &self.mlp_completed_turns {
                Some(t) => (format!("{:.6}", t.mean), format!("{:.6}", t.std)),
                None => (String::new(), String::new()),
            };
            let _ = writeln!(
                out,
                "ga-mlp-mean,{},,{:.6},{},{},{:.6},{:.6}",
                self.tracks_total, cr.mean, turns_mean, turns_std, fit.mean, fit.std
            );
        }
        out
    }

    pub fn write_csv(&self, path: impl AsRef<Path>) -> Result<(), ExperimentError> {
        write_csv_file(path, &self.to_csv_string())
    }
}

fn append_summary_row(out: &mut String, s: &UnseenModelSummary) {
    let (turns_mean, turns_std) = match &s.completed_turns {
        Some(t) => (format!("{:.6}", t.mean), format!("{:.6}", t.std)),
        None => (String::new(), String::new()),
    };
    let _ = writeln!(
        out,
        "{},{},{},{:.6},{},{},{:.6},{:.6}",
        s.model_name,
        s.tracks_total,
        s.completed_tracks,
        s.completion_rate,
        turns_mean,
        turns_std,
        s.fitness_score.mean,
        s.fitness_score.std
    );
}

/// Evaluates a single [`Controller`] across `tracks`, recording completion rate and continuous
/// finish turns (`finish_turn + finish_fraction`).
pub fn evaluate_unseen_tracks<C: Controller>(
    model_name: impl Into<String>,
    controller: &C,
    tracks: &[Track],
    config: &Stage1Config,
) -> UnseenModelSummary {
    let model_name = model_name.into();
    let mut track_results = Vec::with_capacity(tracks.len());
    let mut completed_turns_samples = Vec::new();
    let mut fitness_samples = Vec::with_capacity(tracks.len());

    for track in tracks {
        let res = evaluate_solo_track(track, controller, config);
        if res.completed {
            completed_turns_samples.push(res.fitness);
        }
        fitness_samples.push(res.fitness);
        track_results.push(res);
    }

    let tracks_total = tracks.len();
    let completed_tracks = completed_turns_samples.len();
    let completion_rate = if tracks_total == 0 {
        0.0
    } else {
        (completed_tracks as f64) / (tracks_total as f64)
    };
    let completed_turns = MeanStd::from_samples(&completed_turns_samples);
    let fitness_score = MeanStd::from_samples(&fitness_samples).unwrap_or(MeanStd {
        mean: f64::INFINITY,
        std: 0.0,
        min: f64::INFINITY,
        max: f64::INFINITY,
        count: 0,
    });

    UnseenModelSummary {
        model_name,
        tracks_total,
        completed_tracks,
        completion_rate,
        completed_turns,
        fitness_score,
        track_results,
    }
}

/// Evaluates GA-ANFIS, tuned vector heuristic, and all loaded GA-MLP seeds on `tracks`.
pub fn evaluate_unseen_suite(
    weights: &ExperimentWeights,
    tracks: &[Track],
    config: &Stage1Config,
) -> UnseenSuiteReport {
    let anfis = evaluate_unseen_tracks("ga-anfis", &weights.anfis, tracks, config);
    let vector_ctrl = weights.vector_controller();
    let vector_heuristic =
        evaluate_unseen_tracks("vector-heuristic", &vector_ctrl, tracks, config);

    let mlp_per_seed: Vec<(u64, UnseenModelSummary)> = weights
        .mlp_runs
        .iter()
        .map(|run| {
            let summary = evaluate_unseen_tracks(
                format!("ga-mlp-seed-{}", run.seed),
                &run.controller,
                tracks,
                config,
            );
            (run.seed, summary)
        })
        .collect();

    let completion_samples: Vec<f64> = mlp_per_seed
        .iter()
        .map(|(_, s)| s.completion_rate)
        .collect();
    let turns_samples: Vec<f64> = mlp_per_seed
        .iter()
        .filter_map(|(_, s)| s.completed_turns.map(|t| t.mean))
        .collect();
    let fitness_samples: Vec<f64> = mlp_per_seed
        .iter()
        .map(|(_, s)| s.fitness_score.mean)
        .collect();

    UnseenSuiteReport {
        tracks_total: tracks.len(),
        anfis,
        vector_heuristic,
        mlp_per_seed,
        mlp_completion_rate: MeanStd::from_samples(&completion_samples),
        mlp_completed_turns: MeanStd::from_samples(&turns_samples),
        mlp_fitness_score: MeanStd::from_samples(&fitness_samples),
    }
}

/// Evaluates [`evaluate_unseen_suite`] on `sim::generate_unseen_tracks(config.track_count)`.
pub fn evaluate_default_unseen_suite(
    weights: &ExperimentWeights,
    config: &UnseenBenchmarkConfig,
) -> UnseenSuiteReport {
    let tracks = generate_unseen_tracks(config.track_count);
    evaluate_unseen_suite(weights, &tracks, &config.stage1)
}
