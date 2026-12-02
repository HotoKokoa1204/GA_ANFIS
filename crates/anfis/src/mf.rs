use crate::AnfisError;

/// Minimum spacing required between adjacent Ruspini triangular MF centers.
pub const MIN_MF_SPACING: f64 = 0.05;

/// Maximum allowed `c0` for [`MfKind::NonNegative3`].
pub const NON_NEGATIVE_3_C0_MAX: f64 = 0.25;

/// Classification of Ruspini triangular membership function partitions along one input axis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MfKind {
    /// Odd-symmetric 3-MF `[-c, 0, +c]` with `c` in `[0.05, 1.0]`.
    OddSymmetric3,
    /// Non-negative 3-MF `[c0, c1, c2]` with `c0` in `[0.0, 0.25]`, `c0 < c1 < c2 <= 1.0`, min spacing `0.05`.
    NonNegative3,
    /// Non-negative 2-MF `[c0, c1]` with `0.0 <= c0 < c1 <= 1.0`, min spacing `0.05`.
    NonNegative2,
    /// General signed 3-MF `[c0, c1, c2]` with `-1.0 <= c0 < c1 < c2 <= 1.0`, min spacing `0.05`.
    GeneralSigned3,
}

impl MfKind {
    /// Number of membership functions (linguistic terms) produced along this axis.
    pub const fn term_count(self) -> usize {
        match self {
            Self::OddSymmetric3 | Self::NonNegative3 | Self::GeneralSigned3 => 3,
            Self::NonNegative2 => 2,
        }
    }

    /// Number of normalized `[0, 1]` genes required to encode this axis's membership functions.
    pub const fn gene_count(self) -> usize {
        match self {
            Self::OddSymmetric3 => 1,
            Self::NonNegative3 | Self::GeneralSigned3 => 3,
            Self::NonNegative2 => 2,
        }
    }

    /// Repairs a normalized `[0, 1]` gene slice for this MF kind in-place, enforcing `[0, 1]`
    /// bounds, monotonic ordering, and minimum `0.05` center spacing.
    pub fn repair_genes(self, genes: &mut [f64]) -> Result<(), AnfisError> {
        let expected = self.gene_count();
        if genes.len() != expected {
            return Err(AnfisError::GeneLengthMismatch {
                expected,
                actual: genes.len(),
            });
        }
        for g in genes.iter_mut() {
            *g = if g.is_finite() { g.clamp(0.0, 1.0) } else { 0.5 };
        }
        match self {
            Self::OddSymmetric3 => Ok(()),
            Self::NonNegative3 => {
                let mut c = [genes[0] * NON_NEGATIVE_3_C0_MAX, genes[1], genes[2]];
                repair_ordered(&mut c, 0.0, NON_NEGATIVE_3_C0_MAX, 1.0);
                genes[0] = (c[0] / NON_NEGATIVE_3_C0_MAX).clamp(0.0, 1.0);
                genes[1] = c[1].clamp(0.0, 1.0);
                genes[2] = c[2].clamp(0.0, 1.0);
                Ok(())
            }
            Self::NonNegative2 => {
                let mut c = [genes[0], genes[1]];
                repair_ordered(&mut c, 0.0, 1.0 - MIN_MF_SPACING, 1.0);
                genes[0] = c[0].clamp(0.0, 1.0);
                genes[1] = c[1].clamp(0.0, 1.0);
                Ok(())
            }
            Self::GeneralSigned3 => {
                let mut c = [
                    -1.0 + 2.0 * genes[0],
                    -1.0 + 2.0 * genes[1],
                    -1.0 + 2.0 * genes[2],
                ];
                repair_ordered(&mut c, -1.0, 1.0 - 2.0 * MIN_MF_SPACING, 1.0);
                for (g, &ci) in genes.iter_mut().zip(c.iter()) {
                    *g = ((ci + 1.0) * 0.5).clamp(0.0, 1.0);
                }
                // Ensure the decoded centers still satisfy strict >= 0.05 after 0.5 scaling.
                for i in 1..3 {
                    let prev_c = -1.0 + 2.0 * genes[i - 1];
                    while (-1.0 + 2.0 * genes[i]) - prev_c < MIN_MF_SPACING && genes[i] < 1.0 {
                        genes[i] = next_up_f64(genes[i]).min(1.0);
                    }
                }
                for i in (0..2).rev() {
                    let next_c = -1.0 + 2.0 * genes[i + 1];
                    while next_c - (-1.0 + 2.0 * genes[i]) < MIN_MF_SPACING && genes[i] > 0.0 {
                        genes[i] = next_down_f64(genes[i]).max(0.0);
                    }
                }
                Ok(())
            }
        }
    }
}

/// Ruspini triangular membership function partition for a single ANFIS input axis.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MembershipFunction {
    OddSymmetric3 { c: f64 },
    NonNegative3 { centers: [f64; 3] },
    NonNegative2 { centers: [f64; 2] },
    GeneralSigned3 { centers: [f64; 3] },
}

impl MembershipFunction {
    /// Constructs and validates an odd-symmetric 3-MF `[-c, 0, +c]` with `c` in `[0.05, 1.0]`.
    pub fn odd_symmetric_3(c: f64) -> Result<Self, AnfisError> {
        if !c.is_finite() || !(MIN_MF_SPACING..=1.0).contains(&c) {
            return Err(AnfisError::InvalidMembershipFunction(
                "odd_symmetric_3 c must be finite and in [0.05, 1.0]",
            ));
        }
        Ok(Self::OddSymmetric3 { c })
    }

    /// Constructs and validates a non-negative 3-MF `[c0, c1, c2]`.
    pub fn non_negative_3(centers: [f64; 3]) -> Result<Self, AnfisError> {
        validate_ordered(&centers, 0.0, NON_NEGATIVE_3_C0_MAX, 1.0)?;
        Ok(Self::NonNegative3 { centers })
    }

    /// Constructs and validates a non-negative 2-MF `[c0, c1]`.
    pub fn non_negative_2(centers: [f64; 2]) -> Result<Self, AnfisError> {
        validate_ordered(&centers, 0.0, 1.0 - MIN_MF_SPACING, 1.0)?;
        Ok(Self::NonNegative2 { centers })
    }

    /// Constructs and validates a general signed 3-MF `[c0, c1, c2]`.
    pub fn general_signed_3(centers: [f64; 3]) -> Result<Self, AnfisError> {
        validate_ordered(&centers, -1.0, 1.0 - 2.0 * MIN_MF_SPACING, 1.0)?;
        Ok(Self::GeneralSigned3 { centers })
    }

    /// Returns the [`MfKind`] variant of this membership function.
    pub const fn kind(&self) -> MfKind {
        match self {
            Self::OddSymmetric3 { .. } => MfKind::OddSymmetric3,
            Self::NonNegative3 { .. } => MfKind::NonNegative3,
            Self::NonNegative2 { .. } => MfKind::NonNegative2,
            Self::GeneralSigned3 { .. } => MfKind::GeneralSigned3,
        }
    }

    /// Validates that this membership function satisfies all bounds, monotonicity, and spacing invariants.
    pub fn validate(&self) -> Result<(), AnfisError> {
        match *self {
            Self::OddSymmetric3 { c } => Self::odd_symmetric_3(c).map(|_| ()),
            Self::NonNegative3 { centers } => Self::non_negative_3(centers).map(|_| ()),
            Self::NonNegative2 { centers } => Self::non_negative_2(centers).map(|_| ()),
            Self::GeneralSigned3 { centers } => Self::general_signed_3(centers).map(|_| ()),
        }
    }

    /// Returns the ordered centers `([c0, c1, c2], term_count)` for this membership function.
    pub const fn centers(&self) -> ([f64; 3], usize) {
        match *self {
            Self::OddSymmetric3 { c } => ([-c, 0.0, c], 3),
            Self::NonNegative3 { centers } => (centers, 3),
            Self::NonNegative2 { centers } => ([centers[0], centers[1], 0.0], 2),
            Self::GeneralSigned3 { centers } => (centers, 3),
        }
    }

    /// Writes normalized `[0, 1]` genes into `out` and returns the number of genes written.
    ///
    /// Panics if `out.len() < self.kind().gene_count()`.
    pub fn write_genes(&self, out: &mut [f64]) -> usize {
        let count = self.kind().gene_count();
        assert!(
            out.len() >= count,
            "output slice too small: need {count}, got {}",
            out.len()
        );
        match *self {
            Self::OddSymmetric3 { c } => {
                out[0] = ((c - MIN_MF_SPACING) / (1.0 - MIN_MF_SPACING)).clamp(0.0, 1.0);
            }
            Self::NonNegative3 { centers } => {
                out[0] = (centers[0] / NON_NEGATIVE_3_C0_MAX).clamp(0.0, 1.0);
                out[1] = centers[1].clamp(0.0, 1.0);
                out[2] = centers[2].clamp(0.0, 1.0);
            }
            Self::NonNegative2 { centers } => {
                out[0] = centers[0].clamp(0.0, 1.0);
                out[1] = centers[1].clamp(0.0, 1.0);
            }
            Self::GeneralSigned3 { centers } => {
                out[0] = ((centers[0] + 1.0) * 0.5).clamp(0.0, 1.0);
                out[1] = ((centers[1] + 1.0) * 0.5).clamp(0.0, 1.0);
                out[2] = ((centers[2] + 1.0) * 0.5).clamp(0.0, 1.0);
            }
        }
        count
    }

    /// Decodes a normalized `[0, 1]` gene slice into a valid [`MembershipFunction`],
    /// clamping finite out-of-range inputs and repairing Ruspini monotonicity and spacing.
    pub fn from_genes(kind: MfKind, genes: &[f64]) -> Result<Self, AnfisError> {
        let expected = kind.gene_count();
        if genes.len() != expected {
            return Err(AnfisError::GeneLengthMismatch {
                expected,
                actual: genes.len(),
            });
        }
        if genes.iter().any(|g| !g.is_finite()) {
            return Err(AnfisError::NonFiniteValue);
        }
        let mut buf = [0.0_f64; 3];
        buf[..expected].copy_from_slice(genes);
        kind.repair_genes(&mut buf[..expected])?;
        match kind {
            MfKind::OddSymmetric3 => {
                let c = (MIN_MF_SPACING + buf[0] * (1.0 - MIN_MF_SPACING)).clamp(MIN_MF_SPACING, 1.0);
                Ok(Self::OddSymmetric3 { c })
            }
            MfKind::NonNegative3 => Ok(Self::NonNegative3 {
                centers: [buf[0] * NON_NEGATIVE_3_C0_MAX, buf[1], buf[2]],
            }),
            MfKind::NonNegative2 => Ok(Self::NonNegative2 {
                centers: [buf[0], buf[1]],
            }),
            MfKind::GeneralSigned3 => Ok(Self::GeneralSigned3 {
                centers: [
                    -1.0 + 2.0 * buf[0],
                    -1.0 + 2.0 * buf[1],
                    -1.0 + 2.0 * buf[2],
                ],
            }),
        }
    }

    /// Evaluates the Ruspini triangular partition at `x`, returning `([mu0, mu1, mu2], term_count)`.
    ///
    /// Outer saturation clamps `x` outside `[c_first, c_last]` to `1.0` on the boundary term,
    /// guaranteeing `sum(mu[..term_count]) == 1.0`.
    pub fn evaluate(&self, x: f64) -> Result<([f64; 3], usize), AnfisError> {
        if x.is_nan() {
            return Err(AnfisError::NonFiniteValue);
        }
        let res = match *self {
            Self::OddSymmetric3 { c } => (eval_odd_symmetric_3(x, c), 3),
            Self::NonNegative3 { centers } => (eval_ordered_3(&centers, x), 3),
            Self::NonNegative2 { centers } => (eval_ordered_2(&centers, x), 2),
            Self::GeneralSigned3 { centers } => (eval_ordered_3(&centers, x), 3),
        };
        Ok(res)
    }
}

fn validate_ordered(
    centers: &[f64],
    lo: f64,
    c0_max: f64,
    hi: f64,
) -> Result<(), AnfisError> {
    if centers.iter().any(|c| !c.is_finite()) {
        return Err(AnfisError::InvalidMembershipFunction("centers must be finite"));
    }
    if centers[0] < lo || centers[0] > c0_max || centers[centers.len() - 1] > hi {
        return Err(AnfisError::InvalidMembershipFunction("center out of bounds"));
    }
    for w in centers.windows(2) {
        if w[1] - w[0] < MIN_MF_SPACING {
            return Err(AnfisError::InvalidMembershipFunction(
                "centers must be strictly ordered with min spacing 0.05",
            ));
        }
    }
    Ok(())
}

fn repair_ordered(centers: &mut [f64], lo: f64, c0_max: f64, hi: f64) {
    if validate_ordered(centers, lo, c0_max, hi).is_ok() {
        return;
    }
    for c in centers.iter_mut() {
        *c = c.clamp(lo, hi);
    }
    centers.sort_by(f64::total_cmp);
    centers[0] = centers[0].min(c0_max);

    for i in 1..centers.len() {
        if centers[i] - centers[i - 1] < MIN_MF_SPACING {
            centers[i] = centers[i - 1] + MIN_MF_SPACING;
            while centers[i] - centers[i - 1] < MIN_MF_SPACING {
                centers[i] = next_up_f64(centers[i]);
            }
        }
    }

    let last = centers.len() - 1;
    if centers[last] > hi {
        centers[last] = hi;
        for i in (0..last).rev() {
            if centers[i + 1] - centers[i] < MIN_MF_SPACING {
                centers[i] = centers[i + 1] - MIN_MF_SPACING;
                while centers[i + 1] - centers[i] < MIN_MF_SPACING {
                    centers[i] = next_down_f64(centers[i]);
                }
            }
        }
    }
}

#[inline]
fn next_up_f64(x: f64) -> f64 {
    if x.is_nan() || x == f64::INFINITY {
        return x;
    }
    if x == 0.0 {
        return f64::from_bits(1);
    }
    let bits = x.to_bits();
    if x > 0.0 {
        f64::from_bits(bits + 1)
    } else {
        f64::from_bits(bits - 1)
    }
}

#[inline]
fn next_down_f64(x: f64) -> f64 {
    -next_up_f64(-x)
}

/// Evaluates `[-c, 0, +c]` using `|x|` so `mu(-x)` is bit-for-bit mirrored to `mu(x)`.
#[inline]
fn eval_odd_symmetric_3(x: f64, c: f64) -> [f64; 3] {
    let ax = x.abs();
    if ax >= c {
        if x < 0.0 {
            [1.0, 0.0, 0.0]
        } else {
            [0.0, 0.0, 1.0]
        }
    } else {
        let t = ax / c;
        let mu_center = 1.0 - t;
        if x < 0.0 {
            [t, mu_center, 0.0]
        } else {
            [0.0, mu_center, t]
        }
    }
}

#[inline]
fn eval_ordered_3(c: &[f64; 3], x: f64) -> [f64; 3] {
    if x <= c[0] {
        [1.0, 0.0, 0.0]
    } else if x >= c[2] {
        [0.0, 0.0, 1.0]
    } else if x <= c[1] {
        let t = (x - c[0]) / (c[1] - c[0]);
        [1.0 - t, t, 0.0]
    } else {
        let t = (x - c[1]) / (c[2] - c[1]);
        [0.0, 1.0 - t, t]
    }
}

#[inline]
fn eval_ordered_2(c: &[f64; 2], x: f64) -> [f64; 3] {
    if x <= c[0] {
        [1.0, 0.0, 0.0]
    } else if x >= c[1] {
        [0.0, 1.0, 0.0]
    } else {
        let t = (x - c[0]) / (c[1] - c[0]);
        [1.0 - t, t, 0.0]
    }
}
