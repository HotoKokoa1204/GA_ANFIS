use anfis::{AnfisError, AnfisSpec, SugenoAnfis};
use sim::{MAX_THRUST, MAX_TURN_DEG};

use crate::controller::{ContinuousControl, Controller, PodObservation};
use crate::features::{BlockerFeatures, RacerFeatures};
use crate::role::Role;

/// Paired Steering and Thrust zero-order Sugeno ANFIS modules for one tactical role.
#[derive(Debug, Clone, PartialEq)]
pub struct RoleAnfis {
    pub steering: SugenoAnfis,
    pub thrust: SugenoAnfis,
}

impl RoleAnfis {
    pub const RACER_GENE_COUNT: usize = 45 + 65;
    pub const BLOCKER_GENE_COUNT: usize = 45 + 36;

    pub const fn new(steering: SugenoAnfis, thrust: SugenoAnfis) -> Self {
        Self { steering, thrust }
    }

    pub fn from_specs_and_genes(
        steering_spec: AnfisSpec,
        thrust_spec: AnfisSpec,
        genes: &[f64],
    ) -> Result<Self, AnfisError> {
        let s_len = steering_spec.gene_count();
        let t_len = thrust_spec.gene_count();
        let expected = s_len + t_len;
        if genes.len() != expected {
            return Err(AnfisError::GeneLengthMismatch {
                expected,
                actual: genes.len(),
            });
        }
        let steering = SugenoAnfis::from_genes(steering_spec, &genes[..s_len])?;
        let thrust = SugenoAnfis::from_genes(thrust_spec, &genes[s_len..])?;
        Ok(Self { steering, thrust })
    }

    pub fn racer_from_genes(genes: &[f64]) -> Result<Self, AnfisError> {
        Self::from_specs_and_genes(
            AnfisSpec::racer_steering(),
            AnfisSpec::racer_thrust(),
            genes,
        )
    }

    pub fn blocker_from_genes(genes: &[f64]) -> Result<Self, AnfisError> {
        Self::from_specs_and_genes(
            AnfisSpec::blocker_steering(),
            AnfisSpec::blocker_thrust(),
            genes,
        )
    }

    pub fn gene_count(&self) -> usize {
        self.steering.gene_count() + self.thrust.gene_count()
    }

    pub fn write_genes(&self, out: &mut [f64]) -> Result<usize, AnfisError> {
        let s_len = self.steering.gene_count();
        let t_len = self.thrust.gene_count();
        let expected = s_len + t_len;
        if out.len() != expected {
            return Err(AnfisError::GeneLengthMismatch {
                expected,
                actual: out.len(),
            });
        }
        self.steering.write_genes(&mut out[..s_len])?;
        self.thrust.write_genes(&mut out[s_len..])?;
        Ok(expected)
    }

    pub fn to_genes(&self) -> Vec<f64> {
        let mut out = vec![0.0_f64; self.gene_count()];
        self.write_genes(&mut out)
            .expect("allocated exact gene_count length");
        out
    }

    #[inline]
    pub fn evaluate(&self, steering_inputs: &[f64], thrust_inputs: &[f64]) -> ContinuousControl {
        let raw_angle = self.steering.evaluate(steering_inputs);
        let raw_thrust = self.thrust.evaluate(thrust_inputs);
        ContinuousControl {
            delta_angle_deg: raw_angle.clamp(-MAX_TURN_DEG, MAX_TURN_DEG),
            thrust: (raw_thrust.round() as i32).clamp(0, MAX_THRUST),
        }
    }
}

/// Complete GA-ANFIS controller containing a **Racer** module and optional **Blocker** module.
#[derive(Debug, Clone, PartialEq)]
pub struct AnfisController {
    pub racer: RoleAnfis,
    pub blocker: Option<RoleAnfis>,
}

impl AnfisController {
    pub const fn new(racer: RoleAnfis, blocker: RoleAnfis) -> Self {
        Self {
            racer,
            blocker: Some(blocker),
        }
    }

    pub const fn racer_only(racer: RoleAnfis) -> Self {
        Self {
            racer,
            blocker: None,
        }
    }

    pub fn from_racer_genes(racer_genes: &[f64]) -> Result<Self, AnfisError> {
        Ok(Self::racer_only(RoleAnfis::racer_from_genes(racer_genes)?))
    }

    pub fn from_genes(racer_genes: &[f64], blocker_genes: &[f64]) -> Result<Self, AnfisError> {
        Ok(Self::new(
            RoleAnfis::racer_from_genes(racer_genes)?,
            RoleAnfis::blocker_from_genes(blocker_genes)?,
        ))
    }

    pub fn to_genes(&self) -> (Vec<f64>, Option<Vec<f64>>) {
        (
            self.racer.to_genes(),
            self.blocker.as_ref().map(RoleAnfis::to_genes),
        )
    }

    pub fn write_genes(
        &self,
        racer_out: &mut [f64],
        blocker_out: Option<&mut [f64]>,
    ) -> Result<(), AnfisError> {
        self.racer.write_genes(racer_out)?;
        match (&self.blocker, blocker_out) {
            (Some(b), Some(out)) => {
                b.write_genes(out)?;
            }
            (None, None) => {}
            (Some(b), None) => {
                return Err(AnfisError::GeneLengthMismatch {
                    expected: b.gene_count(),
                    actual: 0,
                });
            }
            (None, Some(out)) => {
                return Err(AnfisError::GeneLengthMismatch {
                    expected: 0,
                    actual: out.len(),
                });
            }
        }
        Ok(())
    }

    /// Evaluates Racer ANFIS on clamped normalized features (safe under sensor noise).
    #[inline]
    pub fn evaluate_racer_features(&self, features: RacerFeatures) -> ContinuousControl {
        let f = features.clamped();
        self.racer
            .evaluate(&f.steering_inputs(), &f.thrust_inputs())
    }

    /// Evaluates Blocker ANFIS (falling back to Racer ANFIS if Blocker is absent) on clamped
    /// normalized features (safe under sensor noise).
    #[inline]
    pub fn evaluate_blocker_features(&self, features: BlockerFeatures) -> ContinuousControl {
        let f = features.clamped();
        match &self.blocker {
            Some(blocker) => blocker.evaluate(&f.steering_inputs(), &f.thrust_inputs()),
            None => {
                // Fallback only if no Blocker module is configured.
                let rf = RacerFeatures {
                    theta_cp1_norm: f.theta_int_norm,
                    v_perp_norm: f.v_perp_rel_norm,
                    theta_next_norm: f.theta_opp_cp_norm,
                    d_cp1_norm: f.d_int_norm,
                    speed_norm: f.v_parallel_rel_norm.abs(),
                }
                .clamped();
                self.racer
                    .evaluate(&rf.steering_inputs(), &rf.thrust_inputs())
            }
        }
    }
}

impl Controller for AnfisController {
    fn control_continuous(&self, obs: &PodObservation<'_>) -> ContinuousControl {
        let unrestricted_turn0 = !obs.pod().has_oriented;
        match obs.role {
            Role::Racer => {
                let f = obs.racer_features();
                if unrestricted_turn0 {
                    // Turn 0 snaps heading directly to target before applying thrust.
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
