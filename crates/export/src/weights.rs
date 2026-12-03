use core::fmt;

use anfis::AnfisError;
use controller::{AnfisController, RoleAnfis};
use rhea::ValueAnfis;

/// Maximum single-file source character count permitted by CodinGame (`< 100,000`).
pub const MAX_CODINGAME_SOURCE_CHARS: usize = 100_000;

/// Errors produced during weight validation, checkpoint loading, or single-file bundling.
#[derive(Debug)]
pub enum ExportError {
    Io(std::io::Error),
    Anfis(AnfisError),
    InvalidCheckpoint(String),
    SourceTooLarge { chars: usize, limit: usize },
    Bundler(String),
}

impl fmt::Display for ExportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "export I/O error: {err}"),
            Self::Anfis(err) => write!(f, "export ANFIS weight error: {err}"),
            Self::InvalidCheckpoint(msg) => write!(f, "invalid checkpoint: {msg}"),
            Self::SourceTooLarge { chars, limit } => {
                write!(
                    f,
                    "generated submission ({chars} chars) exceeds CodinGame limit ({limit})"
                )
            }
            Self::Bundler(msg) => write!(f, "bundler error: {msg}"),
        }
    }
}

impl std::error::Error for ExportError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Anfis(err) => Some(err),
            Self::InvalidCheckpoint(_) | Self::SourceTooLarge { .. } | Self::Bundler(_) => None,
        }
    }
}

impl From<std::io::Error> for ExportError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

impl From<AnfisError> for ExportError {
    fn from(err: AnfisError) -> Self {
        Self::Anfis(err)
    }
}

/// Validated GA-ANFIS Racer (`110` genes), optional Blocker (`81` genes), and optional
/// dual RHEA terminal `ValueAnfis` (`82` genes) chromosomes.
#[derive(Debug, Clone, PartialEq)]
pub struct TrainedWeights {
    pub racer_genes: Vec<f64>,
    pub blocker_genes: Option<Vec<f64>>,
    pub value_genes: Option<Vec<f64>>,
}

impl TrainedWeights {
    /// Validates gene counts, finiteness, and ANFIS construction for Racer and optional Blocker.
    pub fn new(racer_genes: Vec<f64>, blocker_genes: Option<Vec<f64>>) -> Result<Self, ExportError> {
        let weights = Self {
            racer_genes,
            blocker_genes,
            value_genes: None,
        };
        weights.validate()?;
        Ok(weights)
    }

    /// Attaches and validates 82-gene dual terminal [`ValueAnfis`] weights for Stage B RHEA bundling.
    pub fn with_value_genes(mut self, value_genes: Vec<f64>) -> Result<Self, ExportError> {
        let _ = ValueAnfis::from_genes(&value_genes)?;
        self.value_genes = Some(value_genes);
        Ok(self)
    }

    /// Validates weights by constructing the workspace [`AnfisController`] and optional [`ValueAnfis`].
    pub fn validate(&self) -> Result<(), ExportError> {
        let _ = self.to_controller()?;
        if let Some(vg) = &self.value_genes {
            let _ = ValueAnfis::from_genes(vg)?;
        }
        Ok(())
    }

    /// Returns the configured [`ValueAnfis`] or the built-in progress-anchored prior if omitted.
    pub fn to_value_anfis(&self) -> Result<ValueAnfis, ExportError> {
        match &self.value_genes {
            Some(vg) => Ok(ValueAnfis::from_genes(vg)?),
            None => Ok(ValueAnfis::from_genes(&ValueAnfis::default_prior_genes())?),
        }
    }

    /// Instantiates the workspace [`AnfisController`] from these weights.
    pub fn to_controller(&self) -> Result<AnfisController, ExportError> {
        if self.racer_genes.len() != RoleAnfis::RACER_GENE_COUNT {
            return Err(ExportError::Anfis(AnfisError::GeneLengthMismatch {
                expected: RoleAnfis::RACER_GENE_COUNT,
                actual: self.racer_genes.len(),
            }));
        }
        match &self.blocker_genes {
            Some(bg) => Ok(AnfisController::from_genes(&self.racer_genes, bg)?),
            None => Ok(AnfisController::from_racer_genes(&self.racer_genes)?),
        }
    }
}

/// Builds a clean, valid default GA-ANFIS Racer (`110` genes) and Blocker (`81` genes)
/// parameter set suitable when no `--checkpoint` file is supplied.
pub fn default_trained_weights() -> TrainedWeights {
    let racer_genes = build_default_racer_genes().to_vec();
    let blocker_genes = build_default_blocker_genes().to_vec();
    TrainedWeights::new(racer_genes, Some(blocker_genes))
        .expect("default trained weights must be valid")
}

fn init_default_steering_genes(genes: &mut [f64]) {
    // Steering (45 genes): 6 MF genes + 39 free consequents.
    genes[0] = 1.0; // theta_norm: [-1, 0, 1]
    genes[1] = 1.0; // v_perp_norm: [-1, 0, 1]
    genes[2] = 1.0; // theta_next_norm: [-1, 0, 1]
    genes[3] = 0.0; // d_norm: [0, 0.5, 1]
    genes[4] = 0.5;
    genes[5] = 1.0;

    for idx in 0..39 {
        let triple = idx / 3;
        let i0 = triple / 9;
        let i1 = (triple / 3) % 3;
        genes[6 + idx] = if i0 == 0 {
            0.0 // negative heading error -> steer negative
        } else {
            // i0 == 1 (aligned): damp lateral drift
            match i1 {
                0 => 0.65,
                2 => 0.35,
                _ => 0.5,
            }
        };
    }
}

fn build_default_racer_genes() -> [f64; RoleAnfis::RACER_GENE_COUNT] {
    let mut genes = [0.5_f64; RoleAnfis::RACER_GENE_COUNT];
    init_default_steering_genes(&mut genes[..45]);

    // Racer Thrust (65 genes = 11 MF genes + 54 consequents).
    let t_off = 45;
    // NonNegative3 x 3: [0, 0.5, 1] -> [0.0, 0.5, 1.0]
    for axis in 0..3 {
        genes[t_off + axis * 3] = 0.0;
        genes[t_off + axis * 3 + 1] = 0.5;
        genes[t_off + axis * 3 + 2] = 1.0;
    }
    // NonNegative2: [0, 1]
    genes[t_off + 9] = 0.0;
    genes[t_off + 10] = 1.0;

    for rule in 0..54 {
        let i0 = rule / 18; // |theta_cp1_norm| term (0=small, 1=med, 2=large)
        let i1 = (rule / 6) % 3; // d_cp1_norm term (0=near, 1=mid, 2=far)
        let thrust = match (i0, i1) {
            (0, 0) => 0.85,
            (0, _) => 1.0,
            (1, 0) => 0.5,
            (1, _) => 0.75,
            (2, _) => 0.2,
            _ => 0.5,
        };
        genes[t_off + 11 + rule] = thrust;
    }

    genes
}

fn build_default_blocker_genes() -> [f64; RoleAnfis::BLOCKER_GENE_COUNT] {
    let mut genes = [0.5_f64; RoleAnfis::BLOCKER_GENE_COUNT];
    init_default_steering_genes(&mut genes[..45]);

    // Blocker Thrust (36 genes = 9 MF genes + 27 consequents).
    let t_off = 45;
    // NonNegative3 x 2
    for axis in 0..2 {
        genes[t_off + axis * 3] = 0.0;
        genes[t_off + axis * 3 + 1] = 0.5;
        genes[t_off + axis * 3 + 2] = 1.0;
    }
    // GeneralSigned3: [-1, 0, 1] -> [0.0, 0.5, 1.0]
    genes[t_off + 6] = 0.0;
    genes[t_off + 7] = 0.5;
    genes[t_off + 8] = 1.0;

    for rule in 0..27 {
        let i0 = rule / 9; // |theta_int_norm|
        genes[t_off + 9 + rule] = match i0 {
            0 => 1.0,
            1 => 0.7,
            _ => 0.25,
        };
    }

    genes
}
