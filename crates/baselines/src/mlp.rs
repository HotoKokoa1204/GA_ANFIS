use core::fmt;

use controller::{
    BlockerFeatures, ContinuousControl, Controller, PodObservation, RacerFeatures, Role, RoleAnfis,
};
use sim::{MAX_THRUST, MAX_TURN_DEG};

/// Default symmetric weight/bias bound (`[-4.0, +4.0]`) mapped from normalized `[0, 1]` genes.
pub const DEFAULT_WEIGHT_BOUND: f64 = 4.0;

/// Errors returned when constructing or encoding a parameter-matched GA-MLP.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MlpError {
    InvalidArchitecture(&'static str),
    GeneLengthMismatch { expected: usize, actual: usize },
    NonFiniteGene,
}

impl fmt::Display for MlpError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidArchitecture(msg) => write!(f, "invalid MLP architecture: {msg}"),
            Self::GeneLengthMismatch { expected, actual } => {
                write!(f, "MLP gene length mismatch: expected {expected}, got {actual}")
            }
            Self::NonFiniteGene => write!(f, "MLP gene value must be finite"),
        }
    }
}

impl std::error::Error for MlpError {}

/// Single-hidden-layer `tanh` MLP architecture specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MlpSpec {
    pub num_inputs: usize,
    pub hidden_size: usize,
    pub num_outputs: usize,
    pub weight_bound: f64,
}

impl MlpSpec {
    pub fn new(
        num_inputs: usize,
        hidden_size: usize,
        num_outputs: usize,
        weight_bound: f64,
    ) -> Result<Self, MlpError> {
        if num_inputs == 0 || hidden_size == 0 || num_outputs != 2 {
            return Err(MlpError::InvalidArchitecture(
                "input and hidden dimensions must be positive and num_outputs must equal 2",
            ));
        }
        if !weight_bound.is_finite() || weight_bound <= 0.0 {
            return Err(MlpError::InvalidArchitecture(
                "weight_bound must be finite and positive",
            ));
        }
        Ok(Self {
            num_inputs,
            hidden_size,
            num_outputs,
            weight_bound,
        })
    }

    /// Computes total weight + bias parameter count for a single-hidden-layer MLP.
    #[inline]
    pub const fn param_count_for(num_inputs: usize, hidden_size: usize, num_outputs: usize) -> usize {
        hidden_size * (num_inputs + 1 + num_outputs) + num_outputs
    }

    /// Chooses `hidden_size >= 1` whose total weight + bias count most closely matches `target_genes`.
    pub fn matched_hidden_size(num_inputs: usize, num_outputs: usize, target_genes: usize) -> usize {
        let mut best_h = 1usize;
        let mut best_diff = Self::param_count_for(num_inputs, 1, num_outputs).abs_diff(target_genes);
        let mut h = 2usize;
        loop {
            let count = Self::param_count_for(num_inputs, h, num_outputs);
            let diff = count.abs_diff(target_genes);
            if diff < best_diff {
                best_diff = diff;
                best_h = h;
            }
            if count >= target_genes {
                break;
            }
            h += 1;
        }
        best_h
    }

    /// Racer MLP specification (`5` inputs -> `H=13` `tanh` -> `2` outputs = `106` genes,
    /// matched to Racer ANFIS's `110` post-symmetry-compressed genes).
    pub fn racer() -> Self {
        let num_inputs = RacerFeatures::NUM_FEATURES;
        let num_outputs = 2;
        Self {
            num_inputs,
            hidden_size: Self::matched_hidden_size(
                num_inputs,
                num_outputs,
                RoleAnfis::RACER_GENE_COUNT,
            ),
            num_outputs,
            weight_bound: DEFAULT_WEIGHT_BOUND,
        }
    }

    /// Blocker MLP specification (`5` inputs -> `H=10` `tanh` -> `2` outputs = `82` genes,
    /// matched to Blocker ANFIS's `81` post-symmetry-compressed genes).
    pub fn blocker() -> Self {
        let num_inputs = BlockerFeatures::NUM_FEATURES;
        let num_outputs = 2;
        Self {
            num_inputs,
            hidden_size: Self::matched_hidden_size(
                num_inputs,
                num_outputs,
                RoleAnfis::BLOCKER_GENE_COUNT,
            ),
            num_outputs,
            weight_bound: DEFAULT_WEIGHT_BOUND,
        }
    }

    #[inline]
    pub const fn gene_count(&self) -> usize {
        Self::param_count_for(self.num_inputs, self.hidden_size, self.num_outputs)
    }

    /// Repairs a normalized `[0, 1]` gene chromosome slice in-place, clamping every gene to
    /// `[0, 1]` and mapping non-finite values to `0.5` (`weight = 0.0`).
    pub fn repair_genes(&self, genes: &mut [f64]) -> Result<(), MlpError> {
        let expected = self.gene_count();
        if genes.len() != expected {
            return Err(MlpError::GeneLengthMismatch {
                expected,
                actual: genes.len(),
            });
        }
        for g in genes {
            *g = if g.is_finite() { g.clamp(0.0, 1.0) } else { 0.5 };
        }
        Ok(())
    }
}

/// Single-hidden-layer `tanh` MLP module for one tactical role (**Racer** or **Blocker**).
#[derive(Debug, Clone, PartialEq)]
pub struct RoleMlp {
    spec: MlpSpec,
    w1: Vec<f64>,
    b1: Vec<f64>,
    w2: Vec<f64>,
    b2: Vec<f64>,
}

impl RoleMlp {
    pub const RACER_ANFIS_GENE_COUNT: usize = RoleAnfis::RACER_GENE_COUNT;
    pub const BLOCKER_ANFIS_GENE_COUNT: usize = RoleAnfis::BLOCKER_GENE_COUNT;

    pub fn from_genes(spec: MlpSpec, genes: &[f64]) -> Result<Self, MlpError> {
        MlpSpec::new(
            spec.num_inputs,
            spec.hidden_size,
            spec.num_outputs,
            spec.weight_bound,
        )?;
        let expected = spec.gene_count();
        if genes.len() != expected {
            return Err(MlpError::GeneLengthMismatch {
                expected,
                actual: genes.len(),
            });
        }
        for &g in genes {
            if !g.is_finite() {
                return Err(MlpError::NonFiniteGene);
            }
        }

        let decode = |g: f64| -> f64 { (2.0 * g.clamp(0.0, 1.0) - 1.0) * spec.weight_bound };
        let w1_len = spec.hidden_size * spec.num_inputs;
        let b1_len = spec.hidden_size;
        let w2_len = spec.num_outputs * spec.hidden_size;

        let mut offset = 0usize;
        let w1 = genes[offset..offset + w1_len]
            .iter()
            .copied()
            .map(decode)
            .collect();
        offset += w1_len;
        let b1 = genes[offset..offset + b1_len]
            .iter()
            .copied()
            .map(decode)
            .collect();
        offset += b1_len;
        let w2 = genes[offset..offset + w2_len]
            .iter()
            .copied()
            .map(decode)
            .collect();
        offset += w2_len;
        let b2 = genes[offset..].iter().copied().map(decode).collect();

        Ok(Self {
            spec,
            w1,
            b1,
            w2,
            b2,
        })
    }

    pub fn racer_from_genes(genes: &[f64]) -> Result<Self, MlpError> {
        Self::from_genes(MlpSpec::racer(), genes)
    }

    pub fn blocker_from_genes(genes: &[f64]) -> Result<Self, MlpError> {
        Self::from_genes(MlpSpec::blocker(), genes)
    }

    #[inline]
    pub const fn spec(&self) -> MlpSpec {
        self.spec
    }

    #[inline]
    pub const fn gene_count(&self) -> usize {
        self.spec.gene_count()
    }

    pub fn write_genes(&self, out: &mut [f64]) -> Result<usize, MlpError> {
        let expected = self.gene_count();
        if out.len() != expected {
            return Err(MlpError::GeneLengthMismatch {
                expected,
                actual: out.len(),
            });
        }
        let encode = |w: f64| -> f64 { ((w / self.spec.weight_bound) + 1.0) * 0.5 };
        for (idx, w) in self
            .w1
            .iter()
            .chain(self.b1.iter())
            .chain(self.w2.iter())
            .chain(self.b2.iter())
            .enumerate()
        {
            out[idx] = encode(*w).clamp(0.0, 1.0);
        }
        Ok(expected)
    }

    pub fn to_genes(&self) -> Vec<f64> {
        let mut out = vec![0.0_f64; self.gene_count()];
        self.write_genes(&mut out)
            .expect("allocated exact gene_count length");
        out
    }

    /// Evaluates the single-hidden-layer `tanh` MLP on `inputs` and returns raw output pre-activations.
    pub fn forward_raw(&self, inputs: &[f64]) -> [f64; 2] {
        let n_in = self.spec.num_inputs;
        let n_hid = self.spec.hidden_size;
        let mut out = [0.0_f64; 2];
        out.copy_from_slice(&self.b2[..2]);

        for j in 0..n_hid {
            let mut sum = self.b1[j];
            let row = &self.w1[j * n_in..(j + 1) * n_in];
            for (i, &w) in row.iter().enumerate() {
                let x = inputs.get(i).copied().unwrap_or(0.0);
                let x = if x.is_finite() { x } else { 0.0 };
                sum += w * x;
            }
            let h = sum.tanh();
            out[0] += self.w2[j] * h;
            out[1] += self.w2[n_hid + j] * h;
        }
        out
    }

    /// Evaluates the MLP and maps its 2 continuous outputs to `(delta_angle_deg, thrust)`.
    pub fn evaluate(&self, inputs: &[f64]) -> ContinuousControl {
        let [z_angle, z_thrust] = self.forward_raw(inputs);
        let delta_angle_deg = (z_angle.tanh() * 20.0).clamp(-MAX_TURN_DEG, MAX_TURN_DEG);
        let thrust = ((z_thrust.tanh() * 0.55 + 0.5) * (MAX_THRUST as f64))
            .round()
            .clamp(0.0, MAX_THRUST as f64) as i32;
        ContinuousControl {
            delta_angle_deg,
            thrust,
        }
    }
}

/// Parameter-matched GA-MLP baseline controller containing a **Racer** MLP and optional **Blocker** MLP.
#[derive(Debug, Clone, PartialEq)]
pub struct MlpController {
    pub racer: RoleMlp,
    pub blocker: Option<RoleMlp>,
}

impl MlpController {
    pub const fn new(racer: RoleMlp, blocker: RoleMlp) -> Self {
        Self {
            racer,
            blocker: Some(blocker),
        }
    }

    pub const fn racer_only(racer: RoleMlp) -> Self {
        Self {
            racer,
            blocker: None,
        }
    }

    pub fn from_racer_genes(racer_genes: &[f64]) -> Result<Self, MlpError> {
        Ok(Self::racer_only(RoleMlp::racer_from_genes(racer_genes)?))
    }

    pub fn from_genes(racer_genes: &[f64], blocker_genes: &[f64]) -> Result<Self, MlpError> {
        Ok(Self::new(
            RoleMlp::racer_from_genes(racer_genes)?,
            RoleMlp::blocker_from_genes(blocker_genes)?,
        ))
    }

    pub fn to_genes(&self) -> (Vec<f64>, Option<Vec<f64>>) {
        (
            self.racer.to_genes(),
            self.blocker.as_ref().map(RoleMlp::to_genes),
        )
    }

    pub fn write_genes(
        &self,
        racer_out: &mut [f64],
        blocker_out: Option<&mut [f64]>,
    ) -> Result<(), MlpError> {
        self.racer.write_genes(racer_out)?;
        match (&self.blocker, blocker_out) {
            (Some(b), Some(out)) => {
                b.write_genes(out)?;
            }
            (None, None) => {}
            (Some(b), None) => {
                return Err(MlpError::GeneLengthMismatch {
                    expected: b.gene_count(),
                    actual: 0,
                });
            }
            (None, Some(out)) => {
                return Err(MlpError::GeneLengthMismatch {
                    expected: 0,
                    actual: out.len(),
                });
            }
        }
        Ok(())
    }

    #[inline]
    pub fn evaluate_racer_features(&self, features: RacerFeatures) -> ContinuousControl {
        let f = features.clamped();
        self.racer.evaluate(&f.as_array())
    }

    #[inline]
    pub fn evaluate_blocker_features(&self, features: BlockerFeatures) -> ContinuousControl {
        let f = features.clamped();
        match &self.blocker {
            Some(blocker) => blocker.evaluate(&f.as_array()),
            None => self.racer.evaluate(&f.as_array()),
        }
    }
}

impl Controller for MlpController {
    fn control_continuous(&self, obs: &PodObservation<'_>) -> ContinuousControl {
        let unrestricted_turn0 = !obs.pod().has_oriented;
        match obs.role {
            Role::Racer => {
                let f = obs.racer_features();
                if unrestricted_turn0 {
                    let mut post_turn_f = f;
                    post_turn_f.theta_cp1_norm = 0.0;
                    let thrust = self.evaluate_racer_features(post_turn_f).thrust;
                    ContinuousControl {
                        delta_angle_deg: f.theta_cp1_norm * 180.0,
                        thrust,
                    }
                } else {
                    self.evaluate_racer_features(f)
                }
            }
            Role::Blocker => {
                if let Some(bf) = obs.blocker_features() {
                    if unrestricted_turn0 {
                        let mut post_turn_bf = bf;
                        post_turn_bf.theta_int_norm = 0.0;
                        let thrust = self.evaluate_blocker_features(post_turn_bf).thrust;
                        ContinuousControl {
                            delta_angle_deg: bf.theta_int_norm * 180.0,
                            thrust,
                        }
                    } else {
                        self.evaluate_blocker_features(bf)
                    }
                } else {
                    let f = obs.racer_features();
                    self.evaluate_racer_features(f)
                }
            }
        }
    }
}
