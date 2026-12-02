use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

use crate::engine::{Evaluator, GaResult, GeneRepair, GenerationStats, StepContext};

/// Optimizer algorithm selection shared across Stage 1 and Stage 2 at equal evaluation budgets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OptimizerKind {
    #[default]
    Ga,
    CmaEs,
}

/// Configuration for the parallel constrained `(mu/mu_w, lambda)` CMA-ES optimizer.
#[derive(Debug, Clone, PartialEq)]
pub struct CmaEsConfig {
    /// Hard upper bound on objective evaluations (`total_evaluations <= max_evaluations`).
    pub max_evaluations: usize,
    /// Optional offspring population size `lambda`; `None` uses Hansen's `4 + floor(3 * ln(n))`.
    pub lambda: Option<usize>,
    /// Initial isotropic step size in normalized `[0, 1]` gene space.
    pub sigma0: f64,
    /// Deterministic RNG seed.
    pub seed: u64,
    /// Quadratic penalty weight multiplied by `||x - repair(x)||^2` in the search ranking.
    pub penalty_weight: f64,
    /// Optimization direction (`true` = minimize, `false` = maximize).
    pub minimize: bool,
}

impl Default for CmaEsConfig {
    fn default() -> Self {
        Self {
            max_evaluations: 64 * 51,
            lambda: None,
            sigma0: 0.25,
            seed: 1,
            penalty_weight: 1e4,
            minimize: true,
        }
    }
}

/// Deterministic seeded parallel `(mu/mu_w, lambda)` CMA-ES engine with repaired evaluation,
/// directional quadratic repair penalty, covariance symmetrization, and eigenvalue clamping.
#[derive(Debug, Clone)]
pub struct CmaEsEngine {
    config: CmaEsConfig,
}

impl CmaEsEngine {
    pub fn new(config: CmaEsConfig) -> Self {
        assert!(config.max_evaluations >= 1, "max_evaluations must be >= 1");
        assert!(
            config.sigma0.is_finite() && config.sigma0 > 0.0,
            "sigma0 must be finite and > 0"
        );
        assert!(
            config.penalty_weight.is_finite() && config.penalty_weight >= 0.0,
            "penalty_weight must be finite and >= 0"
        );
        Self { config }
    }

    pub const fn config(&self) -> &CmaEsConfig {
        &self.config
    }

    pub fn default_lambda(gene_len: usize) -> usize {
        let n = gene_len.max(1) as f64;
        (4 + (3.0 * n.ln()).floor() as usize).max(4)
    }

    pub fn run<E: Evaluator, R: GeneRepair>(
        &self,
        gene_len: usize,
        evaluator: &E,
        repair: &R,
    ) -> GaResult {
        self.run_with_seeds(gene_len, &[], evaluator, repair)
    }

    pub fn run_with_seeds<E: Evaluator, R: GeneRepair>(
        &self,
        gene_len: usize,
        seed_chromosomes: &[Vec<f64>],
        evaluator: &E,
        repair: &R,
    ) -> GaResult {
        self.run_with_progress(gene_len, seed_chromosomes, evaluator, repair, |_, _| {})
    }

    pub fn run_with_progress<E: Evaluator, R: GeneRepair, P: FnMut(&GenerationStats, usize)>(
        &self,
        gene_len: usize,
        seed_chromosomes: &[Vec<f64>],
        evaluator: &E,
        repair: &R,
        mut on_generation: P,
    ) -> GaResult {
        self.run_with_schedule(gene_len, seed_chromosomes, evaluator, repair, |_, stats, total| {
            on_generation(stats, total);
            false
        })
    }

    /// Runs CMA-ES with a per-generation hook that may mutate the evaluator's landscape
    /// (returning `true` when CRN track batches or Hall-of-Fame opponents changed).
    pub fn run_with_schedule<E: Evaluator, R: GeneRepair, F>(
        &self,
        gene_len: usize,
        seed_chromosomes: &[Vec<f64>],
        evaluator: &E,
        repair: &R,
        mut on_step: F,
    ) -> GaResult
    where
        F: FnMut(&StepContext<'_>, &GenerationStats, usize) -> bool,
    {
        assert!(gene_len > 0, "gene_len must be > 0");
        let n = gene_len;
        let nf = n as f64;
        let lambda = self
            .config
            .lambda
            .unwrap_or_else(|| Self::default_lambda(n))
            .max(2);
        let mu = (lambda / 2).max(1);
        let est_total_gens = (self.config.max_evaluations / lambda).max(1);

        let raw_weights: Vec<f64> = (0..mu)
            .map(|i| ((mu as f64) + 0.5).ln() - ((i + 1) as f64).ln())
            .collect();
        let w_sum: f64 = raw_weights.iter().sum();
        let weights: Vec<f64> = raw_weights.into_iter().map(|w| w / w_sum).collect();
        let mu_eff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();

        let c_sigma = (mu_eff + 2.0) / (nf + mu_eff + 5.0);
        let d_sigma = 1.0
            + 2.0 * (((mu_eff - 1.0) / (nf + 1.0)).sqrt() - 1.0).max(0.0)
            + c_sigma;
        let c_c = (4.0 + mu_eff / nf) / (nf + 4.0 + 2.0 * mu_eff / nf);
        let c_1 = 2.0 / ((nf + 1.3).powi(2) + mu_eff);
        let c_mu = (1.0 - c_1).min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((nf + 2.0).powi(2) + mu_eff));
        let chi_n = nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf));
        let eig_interval = ((1.0 / ((c_1 + c_mu) * nf * 10.0)).floor() as usize).max(1);

        let mut mean = if let Some(first) = seed_chromosomes.first() {
            assert_eq!(first.len(), n, "seed chromosome length mismatch");
            let mut s = first.clone();
            repair.repair(&mut s);
            s
        } else {
            let mut center = vec![0.5_f64; n];
            repair.repair(&mut center);
            center
        };
        let mut sigma = self.config.sigma0;
        let mut p_sigma = vec![0.0_f64; n];
        let mut p_c = vec![0.0_f64; n];
        let mut cov = identity_matrix(n);
        let mut basis = identity_matrix(n);
        let mut diag = vec![1.0_f64; n];

        let mut rng = StdRng::seed_from_u64(self.config.seed);
        let mut total_evaluations = 0usize;
        let mut generation = 0usize;
        let mut history = Vec::new();

        // Always evaluate the starting mean cleanly as the initial incumbent (consumes 1 eval if
        // seeds were provided or before the first batch, or starts from batch 0). Actually keep
        // exact budget by tracking best from evaluated candidates (and seed mean if budget allows).
        let mut best_genes = mean.clone();
        let mut best_fitness = evaluator.evaluate(&best_genes);
        total_evaluations += 1;
        if !best_fitness.is_finite() {
            best_fitness = self.fallback_worst();
        }

        if total_evaluations >= self.config.max_evaluations {
            let stats = GenerationStats {
                generation: 0,
                best_fitness,
                mean_fitness: best_fitness,
                worst_fitness: best_fitness,
                evaluations: total_evaluations,
            };
            let _ = on_step(
                &StepContext {
                    generation: 0,
                    evaluations: total_evaluations,
                    best_genes: &best_genes,
                    best_fitness,
                },
                &stats,
                est_total_gens,
            );
            history.push(stats);
            return GaResult {
                best_genes,
                best_fitness,
                history,
                total_evaluations,
            };
        }

        while total_evaluations < self.config.max_evaluations {
            let remaining = self.config.max_evaluations - total_evaluations;
            let batch_len = lambda.min(remaining);

            let mut z_samples = Vec::with_capacity(batch_len);
            let mut y_samples = Vec::with_capacity(batch_len);
            let mut x_samples = Vec::with_capacity(batch_len);
            let mut repaired_samples = Vec::with_capacity(batch_len);
            let mut sq_dists = Vec::with_capacity(batch_len);

            for k in 0..batch_len {
                // On generation 0, inject extra seed chromosomes (after seed[0]) if present.
                let (z, y, x) = if generation == 0 && k + 1 < seed_chromosomes.len() {
                    let seed_k = &seed_chromosomes[k + 1];
                    assert_eq!(seed_k.len(), n, "seed chromosome length mismatch");
                    let mut x = seed_k.clone();
                    repair.repair(&mut x);
                    let y: Vec<f64> = x
                        .iter()
                        .zip(&mean)
                        .map(|(&xi, &mi)| (xi - mi) / sigma.max(1e-8))
                        .collect();
                    let z = project_basis_transpose_inv_diag(&basis, &diag, &y);
                    (z, y, x)
                } else {
                    let z: Vec<f64> = (0..n).map(|_| sample_standard_normal(&mut rng)).collect();
                    let y = mul_basis_diag(&basis, &diag, &z);
                    let x: Vec<f64> = mean
                        .iter()
                        .zip(&y)
                        .map(|(&mi, &yi)| mi + sigma * yi)
                        .collect();
                    (z, y, x)
                };

                let mut rep = x.clone();
                repair.repair(&mut rep);
                let sq_dist: f64 = x
                    .iter()
                    .zip(&rep)
                    .map(|(&xi, &ri)| {
                        let d = xi - ri;
                        d * d
                    })
                    .sum();
                z_samples.push(z);
                y_samples.push(y);
                x_samples.push(x);
                repaired_samples.push(rep);
                sq_dists.push(sq_dist);
            }

            let raw_fitnesses: Vec<f64> = repaired_samples
                .par_iter()
                .map(|genes| {
                    let f = evaluator.evaluate(genes);
                    if f.is_finite() {
                        f
                    } else {
                        self.fallback_worst()
                    }
                })
                .collect();
            total_evaluations += batch_len;

            let mut mean_repaired = mean.clone();
            repair.repair(&mut mean_repaired);
            let mean_sq_violation: f64 = mean
                .iter()
                .zip(&mean_repaired)
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum();
            let batch_spread = interquartile_spread(&raw_fitnesses);
            let active_penalty = if mean_sq_violation > 1e-12 {
                self.config.penalty_weight
            } else {
                (2.0 * batch_spread).clamp(1e-6, self.config.penalty_weight)
            };

            let penalized: Vec<f64> = raw_fitnesses
                .iter()
                .zip(&sq_dists)
                .map(|(&raw, &sq)| {
                    if self.config.minimize {
                        raw + active_penalty * sq
                    } else {
                        raw - active_penalty * sq
                    }
                })
                .collect();

            for (k, &raw) in raw_fitnesses.iter().enumerate() {
                if self.is_better(raw, best_fitness) {
                    best_fitness = raw;
                    best_genes = repaired_samples[k].clone();
                }
            }

            let stats = self.batch_stats(generation, &raw_fitnesses, best_fitness, total_evaluations);
            history.push(stats);

            let ranked = self.rank_indices(&penalized);
            let active_mu = mu.min(batch_len);
            if batch_len >= 2 && active_mu >= 1 {
                let mut active_weights = weights[..active_mu].to_vec();
                let aw_sum: f64 = active_weights.iter().sum();
                for w in &mut active_weights {
                    *w /= aw_sum;
                }

                let mut y_w = vec![0.0_f64; n];
                for (rank_i, &sample_idx) in ranked.iter().take(active_mu).enumerate() {
                    let w = active_weights[rank_i];
                    for d in 0..n {
                        y_w[d] += w * y_samples[sample_idx][d];
                    }
                }
                for d in 0..n {
                    mean[d] += sigma * y_w[d];
                }
                repair.repair(&mut mean);

                // Compute C^{-1/2} * y_w = B * D^{-1} * B^T * y_w
                let inv_sqrt_y = project_basis_transpose_inv_diag(&basis, &diag, &y_w);
                let ps_scale = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
                for d in 0..n {
                    p_sigma[d] = (1.0 - c_sigma) * p_sigma[d] + ps_scale * inv_sqrt_y[d];
                }
                let ps_norm = p_sigma.iter().map(|v| v * v).sum::<f64>().sqrt();
                let h_sigma = if ps_norm
                    / (1.0 - (1.0 - c_sigma).powi(2 * (generation as i32 + 1))).sqrt()
                    / chi_n
                    < (1.4 + 2.0 / (nf + 1.0))
                {
                    1.0
                } else {
                    0.0
                };

                let pc_scale = (c_c * (2.0 - c_c) * mu_eff).sqrt();
                for d in 0..n {
                    p_c[d] = (1.0 - c_c) * p_c[d] + h_sigma * pc_scale * y_w[d];
                }

                let rank_one_delta = (1.0 - h_sigma) * c_c * (2.0 - c_c);
                let base_decay = 1.0 - c_1 - c_mu + c_1 * rank_one_delta;
                for i in 0..n {
                    for j in i..n {
                        let mut rank_mu_ij = 0.0;
                        for (rank_i, &sample_idx) in ranked.iter().take(active_mu).enumerate() {
                            rank_mu_ij +=
                                active_weights[rank_i] * y_samples[sample_idx][i] * y_samples[sample_idx][j];
                        }
                        let updated = base_decay * cov[i][j]
                            + c_1 * p_c[i] * p_c[j]
                            + c_mu * rank_mu_ij;
                        cov[i][j] = updated;
                        cov[j][i] = updated;
                    }
                }
                symmetrize_matrix(&mut cov);

                sigma = (sigma * ((c_sigma / d_sigma) * (ps_norm / chi_n - 1.0)).exp())
                    .clamp(1e-8, 1.5);

                if (generation + 1).is_multiple_of(eig_interval)
                    || cov.iter().enumerate().any(|(i, row)| row[i] <= 1e-12 || !row[i].is_finite())
                {
                    let (new_basis, new_diag, clamped) = decompose_and_clamp_cov(&mut cov);
                    basis = new_basis;
                    diag = new_diag;
                    if clamped {
                        reconstruct_cov(&mut cov, &basis, &diag);
                    }
                }
            }

            let step_ctx = StepContext {
                generation,
                evaluations: total_evaluations,
                best_genes: &best_genes,
                best_fitness,
            };
            let rotated = on_step(&step_ctx, &stats, est_total_gens);
            if rotated {
                let refreshed = evaluator.evaluate(&best_genes);
                if refreshed.is_finite() {
                    best_fitness = refreshed;
                }
            }

            generation += 1;
        }

        GaResult {
            best_genes,
            best_fitness,
            history,
            total_evaluations,
        }
    }

    fn fallback_worst(&self) -> f64 {
        if self.config.minimize {
            f64::MAX
        } else {
            f64::MIN
        }
    }

    #[inline]
    fn is_better(&self, cand: f64, incumbent: f64) -> bool {
        if self.config.minimize {
            cand < incumbent
        } else {
            cand > incumbent
        }
    }

    fn rank_indices(&self, values: &[f64]) -> Vec<usize> {
        let mut idx: Vec<usize> = (0..values.len()).collect();
        idx.sort_by(|&a, &b| {
            let ord = values[a].total_cmp(&values[b]);
            let dir = if self.config.minimize {
                ord
            } else {
                ord.reverse()
            };
            dir.then_with(|| a.cmp(&b))
        });
        idx
    }

    fn batch_stats(
        &self,
        generation: usize,
        raw_fitnesses: &[f64],
        best_so_far: f64,
        evaluations: usize,
    ) -> GenerationStats {
        let mut worst = if self.config.minimize {
            f64::NEG_INFINITY
        } else {
            f64::INFINITY
        };
        let mut sum = 0.0;
        for &f in raw_fitnesses {
            if self.config.minimize {
                if f > worst {
                    worst = f;
                }
            } else if f < worst {
                worst = f;
            }
            sum += f;
        }
        GenerationStats {
            generation,
            best_fitness: best_so_far,
            mean_fitness: sum / (raw_fitnesses.len().max(1) as f64),
            worst_fitness: worst,
            evaluations,
        }
    }
}

#[inline]
fn interquartile_spread(values: &[f64]) -> f64 {
    let mut finite: Vec<f64> = values.iter().copied().filter(|v| v.is_finite()).collect();
    if finite.len() < 2 {
        return 0.0;
    }
    finite.sort_by(|a, b| a.total_cmp(b));
    let q25 = finite[finite.len() / 4];
    let q75 = finite[(finite.len() * 3) / 4];
    (q75 - q25).abs()
}

#[inline]
fn sample_standard_normal<R: Rng>(rng: &mut R) -> f64 {
    let u1 = (1.0 - rng.gen::<f64>()).max(1e-15);
    let u2 = rng.gen::<f64>();
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

fn identity_matrix(n: usize) -> Vec<Vec<f64>> {
    let mut m = vec![vec![0.0; n]; n];
    for (i, row) in m.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    m
}

fn symmetrize_matrix(m: &mut [Vec<f64>]) {
    let n = m.len();
    for i in 0..n {
        if !m[i][i].is_finite() {
            m[i][i] = 1.0;
        }
        for j in (i + 1)..n {
            let avg = 0.5 * (m[i][j] + m[j][i]);
            let clean = if avg.is_finite() { avg } else { 0.0 };
            m[i][j] = clean;
            m[j][i] = clean;
        }
    }
}

fn mul_basis_diag(basis: &[Vec<f64>], diag: &[f64], z: &[f64]) -> Vec<f64> {
    let n = z.len();
    let scaled: Vec<f64> = diag.iter().zip(z).map(|(&d, &zi)| d * zi).collect();
    let mut out = vec![0.0; n];
    for (i, row) in basis.iter().enumerate() {
        let mut s = 0.0;
        for (j, &b_ij) in row.iter().enumerate() {
            s += b_ij * scaled[j];
        }
        out[i] = s;
    }
    out
}

fn project_basis_transpose_inv_diag(basis: &[Vec<f64>], diag: &[f64], y: &[f64]) -> Vec<f64> {
    let n = y.len();
    let mut bt_y = vec![0.0; n];
    for (i, row) in basis.iter().enumerate() {
        let yi = y[i];
        for (j, &b_ij) in row.iter().enumerate() {
            bt_y[j] += b_ij * yi;
        }
    }
    let mut inv_diag_bt_y = vec![0.0; n];
    for j in 0..n {
        inv_diag_bt_y[j] = bt_y[j] / diag[j].max(1e-6);
    }
    let mut out = vec![0.0; n];
    for (i, row) in basis.iter().enumerate() {
        let mut s = 0.0;
        for (j, &b_ij) in row.iter().enumerate() {
            s += b_ij * inv_diag_bt_y[j];
        }
        out[i] = s;
    }
    out
}

fn reconstruct_cov(cov: &mut [Vec<f64>], basis: &[Vec<f64>], diag: &[f64]) {
    let n = cov.len();
    for i in 0..n {
        for j in i..n {
            let mut s = 0.0;
            for k in 0..n {
                s += basis[i][k] * diag[k] * diag[k] * basis[j][k];
            }
            cov[i][j] = s;
            cov[j][i] = s;
        }
    }
    symmetrize_matrix(cov);
}

/// Cyclic Jacobi symmetric eigendecomposition returning `(basis_B, sqrt_eigenvalues_D, any_clamped)`.
fn decompose_and_clamp_cov(cov: &mut [Vec<f64>]) -> (Vec<Vec<f64>>, Vec<f64>, bool) {
    symmetrize_matrix(cov);
    let n = cov.len();
    let mut a = cov.to_vec();
    let mut v = identity_matrix(n);

    for _sweep in 0..8 {
        let mut max_off = 0.0_f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p][q];
                if apq.abs() <= 1e-14 {
                    continue;
                }
                max_off = max_off.max(apq.abs());
                let app = a[p][p];
                let aqq = a[q][q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p][p] = app - t * apq;
                a[q][q] = aqq + t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let arp = a[r][p];
                    let arq = a[r][q];
                    a[r][p] = c * arp - s * arq;
                    a[p][r] = a[r][p];
                    a[r][q] = s * arp + c * arq;
                    a[q][r] = a[r][q];
                }
                for row in &mut v {
                    let vrp = row[p];
                    let vrq = row[q];
                    row[p] = c * vrp - s * vrq;
                    row[q] = s * vrp + c * vrq;
                }
            }
        }
        if max_off <= 1e-12 {
            break;
        }
    }

    let mut diag = Vec::with_capacity(n);
    let mut clamped = false;
    for (i, row) in a.iter().enumerate() {
        let eig = row[i];
        if !eig.is_finite() || eig < 1e-12 {
            clamped = true;
            diag.push(1e-6);
        } else {
            diag.push(eig.sqrt());
        }
    }
    (v, diag, clamped)
}
