use crate::{AnfisError, AnfisSpec, MembershipFunction, Symmetry, MAX_INPUTS, MAX_RULES};

/// Pure-`std` zero-order Sugeno ANFIS inference engine with fixed-size stack storage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SugenoAnfis {
    spec: AnfisSpec,
    mfs: [MembershipFunction; MAX_INPUTS],
    free_consequents: [f64; MAX_RULES],
}

impl SugenoAnfis {
    /// Constructs a validated [`SugenoAnfis`] from a specification, axis membership functions,
    /// and free (post-symmetry-compression) rule consequents.
    pub fn new(
        spec: AnfisSpec,
        mfs: &[MembershipFunction],
        free_consequents: &[f64],
    ) -> Result<Self, AnfisError> {
        spec.validate()?;
        if mfs.len() != spec.num_inputs() {
            return Err(AnfisError::InputLengthMismatch {
                expected: spec.num_inputs(),
                actual: mfs.len(),
            });
        }
        for (i, (&mf, &expected_kind)) in mfs.iter().zip(spec.axes().iter()).enumerate() {
            if mf.kind() != expected_kind {
                return Err(AnfisError::InvalidMembershipFunction(match i {
                    0 => "axis 0 MF kind does not match spec",
                    1 => "axis 1 MF kind does not match spec",
                    2 => "axis 2 MF kind does not match spec",
                    _ => "axis 3 MF kind does not match spec",
                }));
            }
            mf.validate()?;
        }

        let expected_consequents = spec.free_consequent_count();
        if free_consequents.len() != expected_consequents {
            return Err(AnfisError::InvalidConsequent(
                "consequent count does not match spec",
            ));
        }
        let c_min = spec.consequent_min();
        let c_max = spec.consequent_max();
        for &c in free_consequents {
            if !c.is_finite() || c < c_min || c > c_max {
                return Err(AnfisError::InvalidConsequent(
                    "consequent value must be finite and within spec bounds",
                ));
            }
        }

        let mut stored_mfs = [MembershipFunction::OddSymmetric3 { c: 1.0 }; MAX_INPUTS];
        stored_mfs[..mfs.len()].copy_from_slice(mfs);
        let mut stored_consequents = [0.0_f64; MAX_RULES];
        stored_consequents[..free_consequents.len()].copy_from_slice(free_consequents);

        Ok(Self {
            spec,
            mfs: stored_mfs,
            free_consequents: stored_consequents,
        })
    }

    /// Decodes a normalized `[0, 1]` gene slice into a valid [`SugenoAnfis`], clamping finite
    /// out-of-range genes and repairing Ruspini monotonicity and `0.05` spacing.
    pub fn from_genes(spec: AnfisSpec, genes: &[f64]) -> Result<Self, AnfisError> {
        spec.validate()?;
        let expected = spec.gene_count();
        if genes.len() != expected {
            return Err(AnfisError::GeneLengthMismatch {
                expected,
                actual: genes.len(),
            });
        }
        if genes.iter().any(|g| !g.is_finite()) {
            return Err(AnfisError::NonFiniteValue);
        }

        let mut mfs = [MembershipFunction::OddSymmetric3 { c: 1.0 }; MAX_INPUTS];
        let mut offset = 0usize;
        for (i, &kind) in spec.axes().iter().enumerate() {
            let n = kind.gene_count();
            mfs[i] = MembershipFunction::from_genes(kind, &genes[offset..offset + n])?;
            offset += n;
        }

        let c_min = spec.consequent_min();
        let c_span = spec.consequent_max() - c_min;
        let mut consequents = [0.0_f64; MAX_RULES];
        let free_count = spec.free_consequent_count();
        for (dst, &g) in consequents[..free_count].iter_mut().zip(&genes[offset..]) {
            *dst = (c_min + g.clamp(0.0, 1.0) * c_span).clamp(c_min, spec.consequent_max());
        }

        Ok(Self {
            spec,
            mfs,
            free_consequents: consequents,
        })
    }

    /// Serializes all membership function knots and free consequents into normalized `[0, 1]` genes.
    pub fn to_genes(&self) -> Vec<f64> {
        let mut out = vec![0.0_f64; self.spec.gene_count()];
        self.write_genes(&mut out)
            .expect("allocated exact gene_count length");
        out
    }

    /// Writes normalized `[0, 1]` genes into `out` and returns the number of genes written.
    pub fn write_genes(&self, out: &mut [f64]) -> Result<usize, AnfisError> {
        let expected = self.spec.gene_count();
        if out.len() != expected {
            return Err(AnfisError::GeneLengthMismatch {
                expected,
                actual: out.len(),
            });
        }
        let mut offset = 0usize;
        for mf in self.membership_functions() {
            offset += mf.write_genes(&mut out[offset..]);
        }
        let c_min = self.spec.consequent_min();
        let c_span = self.spec.consequent_max() - c_min;
        let free_count = self.spec.free_consequent_count();
        for (dst, &c) in out[offset..].iter_mut().zip(&self.free_consequents[..free_count]) {
            *dst = ((c - c_min) / c_span).clamp(0.0, 1.0);
        }
        Ok(expected)
    }

    /// Returns the architectural specification of this ANFIS.
    pub const fn spec(&self) -> &AnfisSpec {
        &self.spec
    }

    /// Total number of full-grid rules.
    pub fn rule_count(&self) -> usize {
        self.spec.rule_count()
    }

    /// Number of free (post-symmetry-compression) consequent parameters.
    pub fn free_consequent_count(&self) -> usize {
        self.spec.free_consequent_count()
    }

    /// Total number of normalized `[0, 1]` genes.
    pub fn gene_count(&self) -> usize {
        self.spec.gene_count()
    }

    /// Evaluates the membership function partition on `axis` at `x`.
    pub fn evaluate_mf(&self, axis: usize, x: f64) -> Result<([f64; 3], usize), AnfisError> {
        let num_inputs = self.spec.num_inputs();
        if axis >= num_inputs {
            return Err(AnfisError::AxisOutOfRange { axis, num_inputs });
        }
        self.mfs[axis].evaluate(x)
    }

    /// Returns the active membership functions for all inputs.
    pub fn membership_functions(&self) -> &[MembershipFunction] {
        &self.mfs[..self.spec.num_inputs()]
    }

    /// Returns the slice of free (post-symmetry-compression) consequent values.
    pub fn free_consequents(&self) -> &[f64] {
        &self.free_consequents[..self.spec.free_consequent_count()]
    }

    /// Expands all full-grid rule consequents in lexicographical input order.
    pub fn full_rule_consequents(&self) -> Vec<f64> {
        let total = self.spec.rule_count();
        match self.spec.symmetry() {
            Symmetry::None => self.free_consequents[..total].to_vec(),
            Symmetry::OddFirstThree => {
                let n3 = if self.spec.num_inputs() == 4 {
                    self.mfs[3].kind().term_count()
                } else {
                    1
                };
                let mut out = Vec::with_capacity(total);
                for idx in 0..total {
                    let triple = idx / n3;
                    let i3 = idx % n3;
                    let val = if triple < 13 {
                        self.free_consequents[idx]
                    } else if triple == 13 {
                        0.0
                    } else {
                        let mirror_idx = (26 - triple) * n3 + i3;
                        let c = self.free_consequents[mirror_idx];
                        if c == 0.0 { 0.0 } else { -c }
                    };
                    out.push(val);
                }
                out
            }
        }
    }

    /// Evaluates the zero-order Sugeno fuzzy inference output for `inputs`.
    pub fn try_evaluate(&self, inputs: &[f64]) -> Result<f64, AnfisError> {
        let d = self.spec.num_inputs();
        if inputs.len() != d {
            return Err(AnfisError::InputLengthMismatch {
                expected: d,
                actual: inputs.len(),
            });
        }

        let mut mu = [[0.0_f64; 3]; MAX_INPUTS];
        let mut counts = [1usize; MAX_INPUTS];
        for i in 0..d {
            let (vals, n) = self.mfs[i].evaluate(inputs[i])?;
            mu[i] = vals;
            counts[i] = n;
        }

        let output = match self.spec.symmetry() {
            Symmetry::None => self.eval_independent(d, &mu, &counts),
            Symmetry::OddFirstThree => self.eval_odd_symmetric(d, &mu, counts[3]),
        };
        Ok(output)
    }

    /// Evaluates the zero-order Sugeno fuzzy inference output, panicking on invalid input slice length or `NaN`.
    pub fn evaluate(&self, inputs: &[f64]) -> f64 {
        self.try_evaluate(inputs)
            .expect("invalid inputs passed to SugenoAnfis::evaluate")
    }

    fn eval_independent(&self, d: usize, mu: &[[f64; 3]; MAX_INPUTS], counts: &[usize; MAX_INPUTS]) -> f64 {
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        let mut rule_idx = 0usize;

        let n0 = counts[0];
        let n1 = if d >= 2 { counts[1] } else { 1 };
        let n2 = if d >= 3 { counts[2] } else { 1 };
        let n3 = if d >= 4 { counts[3] } else { 1 };

        for &m0 in mu[0].iter().take(n0) {
            for &m1 in mu[1].iter().take(n1) {
                let w1 = if d >= 2 { m0 * m1 } else { m0 };
                for &m2 in mu[2].iter().take(n2) {
                    let w2 = if d >= 3 { w1 * m2 } else { w1 };
                    for &m3 in mu[3].iter().take(n3) {
                        let w = if d >= 4 { w2 * m3 } else { w2 };
                        num += w * self.free_consequents[rule_idx];
                        den += w;
                        rule_idx += 1;
                    }
                }
            }
        }

        if den == 0.0 {
            0.0
        } else {
            num / den
        }
    }

    fn eval_odd_symmetric(&self, d: usize, mu: &[[f64; 3]; MAX_INPUTS], counts_3: usize) -> f64 {
        let n3 = if d == 4 { counts_3 } else { 1 };
        let mut num = 0.0_f64;
        let mut den = 0.0_f64;
        let mut p = 0usize;

        for triple in 0..13usize {
            let i0 = triple / 9;
            let i1 = (triple / 3) % 3;
            let i2 = triple % 3;
            let w_pos_3 = mu[0][i0] * mu[1][i1] * mu[2][i2];
            let w_mir_3 = mu[0][2 - i0] * mu[1][2 - i1] * mu[2][2 - i2];
            for &m3_val in mu[3].iter().take(n3) {
                let m3 = if d == 4 { m3_val } else { 1.0 };
                let w_pos = w_pos_3 * m3;
                let w_mir = w_mir_3 * m3;
                num += (w_pos - w_mir) * self.free_consequents[p];
                den += w_pos + w_mir;
                p += 1;
            }
        }

        let w_center_3 = mu[0][1] * mu[1][1] * mu[2][1];
        for &m3_val in mu[3].iter().take(n3) {
            let m3 = if d == 4 { m3_val } else { 1.0 };
            den += w_center_3 * m3;
        }

        if num == 0.0 || den == 0.0 {
            0.0
        } else {
            num / den
        }
    }
}
