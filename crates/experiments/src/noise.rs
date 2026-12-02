use core::f64::consts::{PI, TAU};
use std::fmt::Write as _;
use std::path::Path;
use std::sync::Mutex;

use baselines::{MlpController, VectorHeuristicController, VectorHeuristicParams};
use controller::{
    control_features_for_role, unit_or_zero, AnfisController, BlockerFeatures, ContinuousControl,
    Controller, PodObservation, RacerFeatures, Role, D_MAX, V_MAX,
};
use ga::Stage1Config;
use sim::{MatchConfig, PodState, SimState, Track, Vec2, Xorshift64};

use crate::csv_export::write_csv_file;
use crate::loader::{ExperimentError, ExperimentWeights};
use crate::stats::MeanStd;
use crate::unseen::evaluate_unseen_tracks;

/// Standard Gaussian sensor noise levels (`0%`, `2%`, `5%`, `10%` of normalized feature scale).
pub const DEFAULT_NOISE_LEVELS: [f64; 4] = [0.0, 0.02, 0.05, 0.10];

/// Default multi-seed PRNG seeds used for Gaussian sensor noise stress evaluation.
pub const DEFAULT_NOISE_SEEDS: [u64; 5] = [101, 102, 103, 104, 105];

/// Pure-`std` deterministic Box-Muller Gaussian PRNG backed by [`sim::Xorshift64`].
#[derive(Debug, Clone)]
pub struct GaussianRng {
    rng: Xorshift64,
}

impl GaussianRng {
    pub fn new(seed: u64) -> Self {
        Self {
            rng: Xorshift64::new(seed),
        }
    }

    /// Samples a standard normal variate `N(0, 1)`.
    pub fn next_standard_normal(&mut self) -> f64 {
        let u1 = self.rng.next_f64().max(1e-15);
        let u2 = self.rng.next_f64();
        (-2.0 * u1.ln()).sqrt() * (TAU * u2).cos()
    }
}

/// Adds i.i.d. `N(0, sigma^2)` Gaussian noise to each normalized Racer feature and clamps the
/// result to legal input bounds (`[-1, 1]` or `[0, 1]`) via [`RacerFeatures::clamped`].
pub fn perturb_racer_features(
    features: RacerFeatures,
    sigma: f64,
    rng: &mut GaussianRng,
) -> RacerFeatures {
    if !sigma.is_finite() || sigma <= 0.0 {
        return features.clamped();
    }
    let mut arr = features.as_array();
    for val in &mut arr {
        *val += sigma * rng.next_standard_normal();
    }
    RacerFeatures::from_array(arr).clamped()
}

/// Adds i.i.d. `N(0, sigma^2)` Gaussian noise to each normalized Blocker feature and clamps the
/// result to legal input bounds (`[-1, 1]` or `[0, 1]`) via [`BlockerFeatures::clamped`].
pub fn perturb_blocker_features(
    features: BlockerFeatures,
    sigma: f64,
    rng: &mut GaussianRng,
) -> BlockerFeatures {
    if !sigma.is_finite() || sigma <= 0.0 {
        return features.clamped();
    }
    let mut arr = features.as_array();
    for val in &mut arr {
        *val += sigma * rng.next_standard_normal();
    }
    BlockerFeatures::from_array(arr).clamped()
}

/// Sensor-noise wrapper around [`AnfisController`] that clamps noisy normalized features before inference.
pub struct NoisyAnfisController<'a> {
    inner: &'a AnfisController,
    sigma: f64,
    rng: Mutex<GaussianRng>,
}

impl<'a> NoisyAnfisController<'a> {
    pub fn new(inner: &'a AnfisController, sigma: f64, seed: u64) -> Self {
        Self {
            inner,
            sigma,
            rng: Mutex::new(GaussianRng::new(seed)),
        }
    }
}

fn noisy_feature_control<FR, FB>(
    obs: &PodObservation<'_>,
    sigma: f64,
    rng: &mut GaussianRng,
    eval_racer: FR,
    eval_blocker: FB,
) -> ContinuousControl
where
    FR: Fn(RacerFeatures) -> ContinuousControl,
    FB: Fn(BlockerFeatures) -> ContinuousControl,
{
    control_features_for_role(
        obs,
        rng,
        |r, rf| perturb_racer_features(rf, sigma, r),
        |r, bf| perturb_blocker_features(bf, sigma, r),
        eval_racer,
        eval_blocker,
    )
}

impl Controller for NoisyAnfisController<'_> {
    fn control_continuous(&self, obs: &PodObservation<'_>) -> ContinuousControl {
        let mut rng = self.rng.lock().expect("noise rng lock poisoned");
        noisy_feature_control(
            obs,
            self.sigma,
            &mut rng,
            |rf| self.inner.evaluate_racer_features(rf),
            |bf| self.inner.evaluate_blocker_features(bf),
        )
    }
}

/// Sensor-noise wrapper around [`MlpController`] that clamps noisy normalized features before inference.
pub struct NoisyMlpController<'a> {
    inner: &'a MlpController,
    sigma: f64,
    rng: Mutex<GaussianRng>,
}

impl<'a> NoisyMlpController<'a> {
    pub fn new(inner: &'a MlpController, sigma: f64, seed: u64) -> Self {
        Self {
            inner,
            sigma,
            rng: Mutex::new(GaussianRng::new(seed)),
        }
    }
}

impl Controller for NoisyMlpController<'_> {
    fn control_continuous(&self, obs: &PodObservation<'_>) -> ContinuousControl {
        let mut rng = self.rng.lock().expect("noise rng lock poisoned");
        noisy_feature_control(
            obs,
            self.sigma,
            &mut rng,
            |rf| self.inner.evaluate_racer_features(rf),
            |bf| self.inner.evaluate_blocker_features(bf),
        )
    }
}

/// Sensor-noise wrapper around [`VectorHeuristicController`] using clamped noisy normalized observations.
pub struct NoisyVectorController {
    inner: VectorHeuristicController,
    sigma: f64,
    rng: Mutex<GaussianRng>,
}

impl NoisyVectorController {
    pub fn new(params: VectorHeuristicParams, sigma: f64, seed: u64) -> Self {
        Self {
            inner: VectorHeuristicController::new(params),
            sigma,
            rng: Mutex::new(GaussianRng::new(seed)),
        }
    }

    fn racer_control(&self, obs: &PodObservation<'_>, rng: &mut GaussianRng) -> ContinuousControl {
        let pod = obs.pod();
        let to_cp1 = obs.cp1() - pod.pos;
        let dir_cp1 = unit_or_zero(to_cp1);
        let raw_v_parallel_norm = (dir_cp1.dot(pod.vel) / V_MAX).clamp(-1.0, 1.0);
        let noisy_v_parallel_norm = noisy_scalar(raw_v_parallel_norm, -1.0, 1.0, self.sigma, rng);
        let noisy = perturb_racer_features(obs.racer_features(), self.sigma, rng);

        // Reconstruct an equivalent local observation from the clamped noisy measurements.
        let angle_cp1 = noisy.theta_cp1_norm * PI;
        let dist_cp1 = (noisy.d_cp1_norm * D_MAX).max(1.0);
        let cp1 = Vec2::new(angle_cp1.cos(), angle_cp1.sin()) * dist_cp1;
        let d_cp1 = unit_or_zero(cp1);
        let perp_cp1 = Vec2::new(-d_cp1.y, d_cp1.x);
        let vel = d_cp1 * (noisy_v_parallel_norm * V_MAX) + perp_cp1 * (noisy.v_perp_norm * V_MAX);
        let angle_cp2 = angle_cp1 + noisy.theta_next_norm * PI;
        let cp2 = cp1 + Vec2::new(angle_cp2.cos(), angle_cp2.sin()) * 2_000.0;

        let mut noisy_pod = pod.clone();
        noisy_pod.pos = Vec2::ZERO;
        noisy_pod.vel = vel;
        noisy_pod.angle_deg = 0.0;
        noisy_pod.next_checkpoint_id = 0;
        let track = Track::new(vec![cp1, cp2], 1);
        let sim = SimState::from_pods(track, vec![noisy_pod], MatchConfig::default());
        let noisy_obs = PodObservation::new(&sim, 0, Role::Racer);
        self.inner.racer_control(&noisy_obs)
    }

    fn blocker_control(
        &self,
        obs: &PodObservation<'_>,
        bf: BlockerFeatures,
        rng: &mut GaussianRng,
    ) -> ContinuousControl {
        let pod = obs.pod();
        let noisy = perturb_blocker_features(bf, self.sigma, rng);

        // Reconstruct local Blocker observation from clamped noisy BlockerFeatures.
        let angle_int = noisy.theta_int_norm * PI;
        let dist_int = (noisy.d_int_norm * D_MAX).max(1.0);
        let intercept = Vec2::new(angle_int.cos(), angle_int.sin()) * dist_int;

        let mut noisy_pod = pod.clone();
        noisy_pod.id = 0;
        noisy_pod.team = 0;
        noisy_pod.pos = Vec2::ZERO;
        noisy_pod.vel = Vec2::ZERO;
        noisy_pod.angle_deg = 0.0;
        noisy_pod.next_checkpoint_id = 0;

        let noisy_opp = PodState::new(0, 1, intercept, 0);
        let track = Track::new(vec![intercept, intercept + Vec2::new(2_000.0, 0.0)], 1);
        let sim = SimState::from_pods(track, vec![noisy_pod, noisy_opp], MatchConfig::default());
        let noisy_obs = PodObservation::new(&sim, 0, Role::Blocker);
        self.inner.blocker_control(&noisy_obs)
    }
}

fn noisy_scalar(val: f64, lo: f64, hi: f64, sigma: f64, rng: &mut GaussianRng) -> f64 {
    let perturbed = if !sigma.is_finite() || sigma <= 0.0 {
        val
    } else {
        val + sigma * rng.next_standard_normal()
    };
    perturbed.clamp(lo, hi)
}

impl Controller for NoisyVectorController {
    fn control_continuous(&self, obs: &PodObservation<'_>) -> ContinuousControl {
        let mut rng = self.rng.lock().expect("noise rng lock poisoned");
        if obs.role == Role::Blocker {
            if let Some(bf) = obs.blocker_features() {
                return self.blocker_control(obs, bf, &mut rng);
            }
        }
        self.racer_control(obs, &mut rng)
    }
}

/// Configuration for multi-seed Gaussian sensor noise stress tests.
#[derive(Debug, Clone, PartialEq)]
pub struct NoiseStressConfig {
    pub noise_levels: Vec<f64>,
    pub noise_seeds: Vec<u64>,
    pub stage1: Stage1Config,
}

impl Default for NoiseStressConfig {
    fn default() -> Self {
        Self {
            noise_levels: DEFAULT_NOISE_LEVELS.to_vec(),
            noise_seeds: DEFAULT_NOISE_SEEDS.to_vec(),
            stage1: Stage1Config::default(),
        }
    }
}

/// Aggregated multi-seed metrics for one `(model, noise_level)` pair.
#[derive(Debug, Clone, PartialEq)]
pub struct NoiseLevelResult {
    pub model_name: String,
    pub noise_level: f64,
    pub seed_count: usize,
    pub completion_rate: MeanStd,
    pub completed_turns: Option<MeanStd>,
    pub fitness_score: MeanStd,
}

/// Complete Gaussian sensor noise stress-test report across models and noise levels.
#[derive(Debug, Clone, PartialEq)]
pub struct NoiseStressReport {
    pub tracks_total: usize,
    pub noise_levels: Vec<f64>,
    pub noise_seeds: Vec<u64>,
    pub results: Vec<NoiseLevelResult>,
}

impl NoiseStressReport {
    pub fn to_csv_string(&self) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str(
            "model,noise_level,seed_count,completion_rate_mean,completion_rate_std,continuous_turns_mean,continuous_turns_std,fitness_mean,fitness_std\n",
        );
        for row in &self.results {
            let (turns_mean, turns_std) = match &row.completed_turns {
                Some(t) => (format!("{:.6}", t.mean), format!("{:.6}", t.std)),
                None => (String::new(), String::new()),
            };
            let _ = writeln!(
                out,
                "{},{:.4},{},{:.6},{:.6},{},{},{:.6},{:.6}",
                row.model_name,
                row.noise_level,
                row.seed_count,
                row.completion_rate.mean,
                row.completion_rate.std,
                turns_mean,
                turns_std,
                row.fitness_score.mean,
                row.fitness_score.std
            );
        }
        out
    }

    pub fn write_csv(&self, path: impl AsRef<Path>) -> Result<(), ExperimentError> {
        write_csv_file(path, &self.to_csv_string())
    }
}

/// Runs multi-seed Gaussian sensor noise evaluation across GA-ANFIS, tuned vector heuristic, and
/// all loaded GA-MLP models on `tracks`.
pub fn evaluate_noise_stress_suite(
    weights: &ExperimentWeights,
    tracks: &[Track],
    config: &NoiseStressConfig,
) -> NoiseStressReport {
    let mut results = Vec::new();

    for &sigma in &config.noise_levels {
        results.push(eval_noise_level(
            "ga-anfis",
            sigma,
            &config.noise_seeds,
            |seed| {
                let ctrl = NoisyAnfisController::new(&weights.anfis, sigma, seed);
                evaluate_unseen_tracks("ga-anfis", &ctrl, tracks, &config.stage1)
            },
        ));

        results.push(eval_noise_level(
            "vector-heuristic",
            sigma,
            &config.noise_seeds,
            |seed| {
                let ctrl = NoisyVectorController::new(weights.vector_params, sigma, seed);
                evaluate_unseen_tracks("vector-heuristic", &ctrl, tracks, &config.stage1)
            },
        ));

        if !weights.mlp_runs.is_empty() {
            let mut completion_samples = Vec::new();
            let mut turns_samples = Vec::new();
            let mut fitness_samples = Vec::new();

            for run in &weights.mlp_runs {
                for &noise_seed in &config.noise_seeds {
                    let combined_seed = noise_seed ^ (run.seed.wrapping_mul(0x9E37_79B9_7F4A_7C15));
                    let ctrl = NoisyMlpController::new(&run.controller, sigma, combined_seed);
                    let summary =
                        evaluate_unseen_tracks("ga-mlp", &ctrl, tracks, &config.stage1);
                    completion_samples.push(summary.completion_rate);
                    if let Some(turns) = summary.completed_turns {
                        turns_samples.push(turns.mean);
                    }
                    fitness_samples.push(summary.fitness_score.mean);
                }
            }

            results.push(NoiseLevelResult {
                model_name: "ga-mlp".to_string(),
                noise_level: sigma,
                seed_count: completion_samples.len(),
                completion_rate: MeanStd::from_samples(&completion_samples)
                    .expect("non-empty completion samples"),
                completed_turns: MeanStd::from_samples(&turns_samples),
                fitness_score: MeanStd::from_samples(&fitness_samples)
                    .expect("non-empty fitness samples"),
            });
        }
    }

    NoiseStressReport {
        tracks_total: tracks.len(),
        noise_levels: config.noise_levels.clone(),
        noise_seeds: config.noise_seeds.clone(),
        results,
    }
}

fn eval_noise_level<F>(
    model_name: &str,
    sigma: f64,
    seeds: &[u64],
    mut run_seed: F,
) -> NoiseLevelResult
where
    F: FnMut(u64) -> crate::unseen::UnseenModelSummary,
{
    let mut completion_samples = Vec::with_capacity(seeds.len());
    let mut turns_samples = Vec::new();
    let mut fitness_samples = Vec::with_capacity(seeds.len());

    for &seed in seeds {
        let summary = run_seed(seed);
        completion_samples.push(summary.completion_rate);
        if let Some(turns) = summary.completed_turns {
            turns_samples.push(turns.mean);
        }
        fitness_samples.push(summary.fitness_score.mean);
    }

    NoiseLevelResult {
        model_name: model_name.to_string(),
        noise_level: sigma,
        seed_count: seeds.len(),
        completion_rate: MeanStd::from_samples(&completion_samples)
            .expect("at least one noise seed required"),
        completed_turns: MeanStd::from_samples(&turns_samples),
        fitness_score: MeanStd::from_samples(&fitness_samples)
            .expect("at least one noise seed required"),
    }
}
