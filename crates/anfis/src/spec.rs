use crate::{AnfisError, MfKind};

/// Maximum number of inputs allowed per ANFIS module (ADR-0002).
pub const MAX_INPUTS: usize = 4;

/// Maximum number of full-grid rules allowed per ANFIS module (ADR-0002).
pub const MAX_RULES: usize = 81;

/// Maximum steering consequent magnitude in degrees (`[-36°, +36°]`).
pub const MAX_STEERING_CONSEQUENT_DEG: f64 = 36.0;

/// Maximum thrust consequent value (`[0, 100]`).
pub const MAX_THRUST: f64 = 100.0;

/// Maximum magnitude of the RHEA terminal race value ANFIS (`[-20, +20]`).
pub const MAX_TERMINAL_RACE_VALUE: f64 = 20.0;

/// Maximum magnitude of the RHEA terminal space value ANFIS (`[-25, +25]`).
pub const MAX_TERMINAL_SPACE_VALUE: f64 = 25.0;

/// Combined maximum magnitude of `V_race + V_space` (`[-45, +45]`), strictly below 100-pt CP progress.
pub const MAX_TERMINAL_VALUE: f64 = MAX_TERMINAL_RACE_VALUE + MAX_TERMINAL_SPACE_VALUE;

/// Symmetry parameter-tying mode for zero-order Sugeno rule consequents.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Symmetry {
    /// All full-grid rules have independent consequents.
    None,
    /// First three inputs are odd-symmetric `[-c, 0, +c]` (`(1, 1, 1, *)` rules locked to `0.0`,
    /// mirror pairs share negated consequents). Optional 4th input is non-negative.
    OddFirstThree,
}

/// Architectural specification of a low-dimensional zero-order Sugeno ANFIS module.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnfisSpec {
    num_inputs: usize,
    axes: [MfKind; MAX_INPUTS],
    symmetry: Symmetry,
    consequent_min: f64,
    consequent_max: f64,
}

impl AnfisSpec {
    /// Validates and constructs an [`AnfisSpec`] constrained to `1 <= d <= 4` and `rules <= 81`.
    pub fn new(
        axes: &[MfKind],
        symmetry: Symmetry,
        consequent_min: f64,
        consequent_max: f64,
    ) -> Result<Self, AnfisError> {
        if axes.is_empty() || axes.len() > MAX_INPUTS {
            return Err(AnfisError::InvalidSpec(
                "number of inputs must be in 1..=4",
            ));
        }
        if !consequent_min.is_finite()
            || !consequent_max.is_finite()
            || consequent_min >= consequent_max
        {
            return Err(AnfisError::InvalidSpec(
                "consequent bounds must be finite with min < max",
            ));
        }

        let rule_count: usize = axes.iter().map(|a| a.term_count()).product();
        if rule_count > MAX_RULES {
            return Err(AnfisError::InvalidSpec(
                "full-grid rule count must not exceed 81",
            ));
        }

        if symmetry == Symmetry::OddFirstThree {
            if axes.len() < 3
                || axes[0] != MfKind::OddSymmetric3
                || axes[1] != MfKind::OddSymmetric3
                || axes[2] != MfKind::OddSymmetric3
            {
                return Err(AnfisError::InvalidSpec(
                    "OddFirstThree symmetry requires first 3 axes to be OddSymmetric3",
                ));
            }
            if axes.len() == 4
                && !matches!(axes[3], MfKind::NonNegative3 | MfKind::NonNegative2)
            {
                return Err(AnfisError::InvalidSpec(
                    "OddFirstThree 4th axis must be NonNegative3 or NonNegative2",
                ));
            }
            if (consequent_min + consequent_max).abs() > 1e-12 {
                return Err(AnfisError::InvalidSpec(
                    "OddFirstThree symmetry requires symmetric consequent bounds [-M, +M]",
                ));
            }
        }

        let mut stored = [MfKind::NonNegative3; MAX_INPUTS];
        stored[..axes.len()].copy_from_slice(axes);
        Ok(Self {
            num_inputs: axes.len(),
            axes: stored,
            symmetry,
            consequent_min,
            consequent_max,
        })
    }

    /// Racer Steering ANFIS (`d = 4`, `3x3x3x3 = 81` rules, odd-symmetric, `39` free consequents in `[-36, 36]`, `45` genes).
    pub const fn racer_steering() -> Self {
        Self {
            num_inputs: 4,
            axes: [
                MfKind::OddSymmetric3,
                MfKind::OddSymmetric3,
                MfKind::OddSymmetric3,
                MfKind::NonNegative3,
            ],
            symmetry: Symmetry::OddFirstThree,
            consequent_min: -MAX_STEERING_CONSEQUENT_DEG,
            consequent_max: MAX_STEERING_CONSEQUENT_DEG,
        }
    }

    /// Racer Thrust ANFIS (`d = 4`, `3x3x3x2 = 54` rules, independent consequents in `[0, 100]`, `65` genes).
    pub const fn racer_thrust() -> Self {
        Self {
            num_inputs: 4,
            axes: [
                MfKind::NonNegative3,
                MfKind::NonNegative3,
                MfKind::NonNegative3,
                MfKind::NonNegative2,
            ],
            symmetry: Symmetry::None,
            consequent_min: 0.0,
            consequent_max: MAX_THRUST,
        }
    }

    /// Blocker Steering ANFIS (`d = 4`, `3x3x3x3 = 81` rules, odd-symmetric, `39` free consequents in `[-36, 36]`, `45` genes).
    pub const fn blocker_steering() -> Self {
        Self::racer_steering()
    }

    /// Blocker Thrust ANFIS (`d = 3`, `3x3x3 = 27` rules, independent consequents in `[0, 100]`, `36` genes).
    pub const fn blocker_thrust() -> Self {
        Self {
            num_inputs: 3,
            axes: [
                MfKind::NonNegative3,
                MfKind::NonNegative3,
                MfKind::GeneralSigned3,
                MfKind::NonNegative3,
            ],
            symmetry: Symmetry::None,
            consequent_min: 0.0,
            consequent_max: MAX_THRUST,
        }
    }

    /// RHEA Terminal Race Value ANFIS (`d = 3`, `3x3x3 = 27` rules, 3 signed inputs,
    /// `27` independent consequents in `[-20, +20]`, `36` genes).
    pub const fn terminal_race() -> Self {
        Self {
            num_inputs: 3,
            axes: [
                MfKind::GeneralSigned3,
                MfKind::GeneralSigned3,
                MfKind::GeneralSigned3,
                MfKind::NonNegative2,
            ],
            symmetry: Symmetry::None,
            consequent_min: -MAX_TERMINAL_RACE_VALUE,
            consequent_max: MAX_TERMINAL_RACE_VALUE,
        }
    }

    /// RHEA Terminal Space Value ANFIS (`d = 4`, `3x3x2x2 = 36` rules, 4 non-negative distance
    /// inputs in `[0, 1]`, `36` independent consequents in `[-25, +25]`, `46` genes).
    pub const fn terminal_space() -> Self {
        Self {
            num_inputs: 4,
            axes: [
                MfKind::NonNegative3,
                MfKind::NonNegative3,
                MfKind::NonNegative2,
                MfKind::NonNegative2,
            ],
            symmetry: Symmetry::None,
            consequent_min: -MAX_TERMINAL_SPACE_VALUE,
            consequent_max: MAX_TERMINAL_SPACE_VALUE,
        }
    }

    /// Validates all architectural invariants of an [`AnfisSpec`].
    pub fn validate(&self) -> Result<(), AnfisError> {
        Self::new(
            &self.axes[..self.num_inputs],
            self.symmetry,
            self.consequent_min,
            self.consequent_max,
        )
        .map(|_| ())
    }

    /// Number of input dimensions (`1..=4`).
    pub const fn num_inputs(&self) -> usize {
        self.num_inputs
    }

    /// Active membership function kinds per input axis.
    pub fn axes(&self) -> &[MfKind] {
        &self.axes[..self.num_inputs]
    }

    /// Symmetry mode of this specification.
    pub const fn symmetry(&self) -> Symmetry {
        self.symmetry
    }

    /// Minimum allowed consequent value.
    pub const fn consequent_min(&self) -> f64 {
        self.consequent_min
    }

    /// Maximum allowed consequent value.
    pub const fn consequent_max(&self) -> f64 {
        self.consequent_max
    }

    /// Total number of full-grid rules (`<= 81`).
    pub fn rule_count(&self) -> usize {
        self.axes().iter().map(|a| a.term_count()).product()
    }

    /// Number of free (evolvable) consequent parameters after symmetry compression.
    pub fn free_consequent_count(&self) -> usize {
        let total = self.rule_count();
        match self.symmetry {
            Symmetry::None => total,
            Symmetry::OddFirstThree => {
                let d4_terms = if self.num_inputs == 4 {
                    self.axes[3].term_count()
                } else {
                    1
                };
                (total - d4_terms) / 2
            }
        }
    }

    /// Total number of normalized `[0, 1]` genes encoding all MF knots and free consequents.
    pub fn gene_count(&self) -> usize {
        let mf_genes: usize = self.axes().iter().map(|a| a.gene_count()).sum();
        mf_genes + self.free_consequent_count()
    }

    /// Repairs a full normalized `[0, 1]` chromosome slice in-place, clamping every gene to
    /// `[0, 1]` and repairing each axis's Ruspini monotonicity and `0.05` minimum spacing.
    pub fn repair_genes(&self, genes: &mut [f64]) -> Result<(), AnfisError> {
        self.validate()?;
        let expected = self.gene_count();
        if genes.len() != expected {
            return Err(AnfisError::GeneLengthMismatch {
                expected,
                actual: genes.len(),
            });
        }

        let mut offset = 0usize;
        for &kind in self.axes() {
            let n = kind.gene_count();
            kind.repair_genes(&mut genes[offset..offset + n])?;
            offset += n;
        }
        for g in &mut genes[offset..] {
            *g = if g.is_finite() { g.clamp(0.0, 1.0) } else { 0.5 };
        }
        Ok(())
    }
}
