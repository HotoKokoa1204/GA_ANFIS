use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};

use anfis::AnfisError;
use baselines::{MlpController, MlpError, VectorHeuristicController, VectorHeuristicParams};
use controller::AnfisController;
use ga::{load_vector_params_json, CheckpointError, WeightCheckpoint};

/// Errors produced while loading model weights, running experiments, or writing CSV reports.
#[derive(Debug)]
pub enum ExperimentError {
    Io(std::io::Error),
    Checkpoint(CheckpointError),
    Anfis(AnfisError),
    Mlp(MlpError),
    InvalidConfig(String),
}

impl fmt::Display for ExperimentError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "experiment I/O error: {err}"),
            Self::Checkpoint(err) => write!(f, "checkpoint error: {err}"),
            Self::Anfis(err) => write!(f, "ANFIS decode error: {err}"),
            Self::Mlp(err) => write!(f, "MLP decode error: {err}"),
            Self::InvalidConfig(msg) => write!(f, "invalid experiment configuration: {msg}"),
        }
    }
}

impl std::error::Error for ExperimentError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Checkpoint(err) => Some(err),
            Self::Anfis(err) => Some(err),
            Self::Mlp(err) => Some(err),
            Self::InvalidConfig(_) => None,
        }
    }
}

impl From<std::io::Error> for ExperimentError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<CheckpointError> for ExperimentError {
    fn from(err: CheckpointError) -> Self {
        Self::Checkpoint(err)
    }
}

impl From<AnfisError> for ExperimentError {
    fn from(err: AnfisError) -> Self {
        Self::Anfis(err)
    }
}

impl From<MlpError> for ExperimentError {
    fn from(err: MlpError) -> Self {
        Self::Mlp(err)
    }
}

/// Decoded per-seed GA-MLP controller paired with its source [`WeightCheckpoint`].
#[derive(Debug, Clone, PartialEq)]
pub struct SeededMlp {
    pub seed: u64,
    pub checkpoint: WeightCheckpoint,
    pub controller: MlpController,
}

/// Complete set of trained controllers and tuned baseline parameters loaded for evaluation.
#[derive(Debug, Clone, PartialEq)]
pub struct ExperimentWeights {
    pub anfis_checkpoint: WeightCheckpoint,
    pub anfis: AnfisController,
    pub vector_params: VectorHeuristicParams,
    pub mlp_runs: Vec<SeededMlp>,
}

impl ExperimentWeights {
    /// Decodes GA-ANFIS, multi-seed GA-MLP, and tuned vector parameters directly from in-memory checkpoints.
    pub fn from_checkpoints(
        anfis_checkpoint: WeightCheckpoint,
        mlp_checkpoints: Vec<WeightCheckpoint>,
        vector_params: VectorHeuristicParams,
    ) -> Result<Self, ExperimentError> {
        let anfis = decode_anfis_checkpoint(&anfis_checkpoint)?;
        let mut mlp_runs = Vec::with_capacity(mlp_checkpoints.len());
        for ckpt in mlp_checkpoints {
            let controller = decode_mlp_checkpoint(&ckpt)?;
            mlp_runs.push(SeededMlp {
                seed: ckpt.seed,
                checkpoint: ckpt,
                controller,
            });
        }
        mlp_runs.sort_by_key(|r| r.seed);
        Ok(Self {
            anfis_checkpoint,
            anfis,
            vector_params,
            mlp_runs,
        })
    }

    /// Loads checkpoints from a training output directory produced by `ga::TrainingBundle::save_to_dir`.
    ///
    /// Expects `vector_params.json`, `ga-anfis/best.json` (or `seed_*.json`), and
    /// `ga-mlp/seed_*.json` (falling back to `ga-mlp/best.json`).
    pub fn load_from_dir(dir: impl AsRef<Path>) -> Result<Self, ExperimentError> {
        let dir = dir.as_ref();
        let vector_params = load_vector_params_json(dir.join("vector_params.json"))?;

        let anfis_path = resolve_anfis_checkpoint_path(&dir.join("ga-anfis"))?;
        let anfis_checkpoint = WeightCheckpoint::load_from_path(anfis_path)?;

        let mlp_paths = collect_mlp_checkpoint_paths(&dir.join("ga-mlp"))?;
        let mut mlp_checkpoints = Vec::with_capacity(mlp_paths.len());
        for p in mlp_paths {
            mlp_checkpoints.push(WeightCheckpoint::load_from_path(p)?);
        }

        Self::from_checkpoints(anfis_checkpoint, mlp_checkpoints, vector_params)
    }

    /// Loads weights from explicit file paths (`anfis_path`, `mlp_paths`, `vector_params_path`).
    pub fn load_from_files(
        anfis_path: impl AsRef<Path>,
        mlp_paths: &[PathBuf],
        vector_params_path: impl AsRef<Path>,
    ) -> Result<Self, ExperimentError> {
        let anfis_checkpoint = WeightCheckpoint::load_from_path(anfis_path)?;
        let vector_params = load_vector_params_json(vector_params_path)?;
        let mut mlp_checkpoints = Vec::with_capacity(mlp_paths.len());
        for p in mlp_paths {
            mlp_checkpoints.push(WeightCheckpoint::load_from_path(p)?);
        }
        Self::from_checkpoints(anfis_checkpoint, mlp_checkpoints, vector_params)
    }

    pub const fn vector_controller(&self) -> VectorHeuristicController {
        VectorHeuristicController::new(self.vector_params)
    }

    /// Returns the best GA-MLP seed run by Stage 2 checkpoint fitness (lowest is best).
    pub fn best_mlp(&self) -> Option<&SeededMlp> {
        self.mlp_runs.iter().min_by(|a, b| {
            a.checkpoint
                .fitness
                .total_cmp(&b.checkpoint.fitness)
                .then_with(|| a.seed.cmp(&b.seed))
        })
    }
}

/// Decodes a [`WeightCheckpoint`] into an [`AnfisController`].
pub fn decode_anfis_checkpoint(ckpt: &WeightCheckpoint) -> Result<AnfisController, ExperimentError> {
    ckpt.validate()?;
    let ctrl = match &ckpt.blocker_genes {
        Some(blocker) => AnfisController::from_genes(&ckpt.racer_genes, blocker)?,
        None => AnfisController::from_racer_genes(&ckpt.racer_genes)?,
    };
    Ok(ctrl)
}

/// Decodes a [`WeightCheckpoint`] into an [`MlpController`].
pub fn decode_mlp_checkpoint(ckpt: &WeightCheckpoint) -> Result<MlpController, ExperimentError> {
    ckpt.validate()?;
    let ctrl = match &ckpt.blocker_genes {
        Some(blocker) => MlpController::from_genes(&ckpt.racer_genes, blocker)?,
        None => MlpController::from_racer_genes(&ckpt.racer_genes)?,
    };
    Ok(ctrl)
}

fn resolve_anfis_checkpoint_path(anfis_dir: &Path) -> Result<PathBuf, ExperimentError> {
    let best = anfis_dir.join("best.json");
    if best.is_file() {
        return Ok(best);
    }
    let mut seeds = collect_seed_files(anfis_dir)?;
    if let Some(first) = seeds.drain(..).next() {
        return Ok(first);
    }
    Err(ExperimentError::InvalidConfig(format!(
        "no GA-ANFIS checkpoint found in {}",
        anfis_dir.display()
    )))
}

fn collect_mlp_checkpoint_paths(mlp_dir: &Path) -> Result<Vec<PathBuf>, ExperimentError> {
    let seed_files = collect_seed_files(mlp_dir)?;
    if !seed_files.is_empty() {
        return Ok(seed_files);
    }
    let best = mlp_dir.join("best.json");
    if best.is_file() {
        return Ok(vec![best]);
    }
    Ok(Vec::new())
}

fn collect_seed_files(dir: &Path) -> Result<Vec<PathBuf>, ExperimentError> {
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut entries = Vec::new();
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            if name.starts_with("seed_") && name.ends_with(".json") {
                entries.push(path);
            }
        }
    }
    entries.sort();
    Ok(entries)
}
