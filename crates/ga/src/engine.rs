use anfis::AnfisSpec;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rayon::prelude::*;

/// Mutation operator used by [`GaEngine`] in normalized `[0, 1]` gene space.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MutationKind {
    /// Bounded Deb polynomial mutation with distribution index `eta` (typically `20.0`).
    Polynomial { eta: f64 },
    /// Zero-mean Gaussian perturbation with standard deviation `sigma`, clamped to `[0, 1]`.
    Gaussian { sigma: f64 },
}

/// Hyperparameters for the multi-core parallel real-coded GA engine.
#[derive(Debug, Clone, PartialEq)]
pub struct GaConfig {
    pub population_size: usize,
    pub generations: usize,
    pub seed: u64,
    pub tournament_k: usize,
    pub crossover_rate: f64,
    pub sbx_eta: f64,
    /// Per-gene mutation probability; `None` defaults to `1.0 / gene_len`.
    pub mutation_rate: Option<f64>,
    pub mutation: MutationKind,
    /// Fraction of top individuals preserved verbatim each generation (`0.05` = top 5%).
    pub elitism_fraction: f64,
}

impl Default for GaConfig {
    fn default() -> Self {
        Self {
            population_size: 64,
            generations: 50,
            seed: 1,
            tournament_k: 3,
            crossover_rate: 0.9,
            sbx_eta: 15.0,
            mutation_rate: None,
            mutation: MutationKind::Polynomial { eta: 20.0 },
            elitism_fraction: 0.05,
        }
    }
}

/// Objective evaluator minimizing scalar fitness over normalized `[0, 1]` chromosomes.
///
/// Must be `Sync` because [`GaEngine`] evaluates populations in parallel via `rayon`.
pub trait Evaluator: Sync {
    fn evaluate(&self, genes: &[f64]) -> f64;
}

impl<F> Evaluator for F
where
    F: Fn(&[f64]) -> f64 + Sync,
{
    fn evaluate(&self, genes: &[f64]) -> f64 {
        self(genes)
    }
}

/// Post-variation chromosome repair hook executed immediately after initialization, crossover, and mutation.
pub trait GeneRepair: Sync {
    fn repair(&self, genes: &mut [f64]);
}

impl<F> GeneRepair for F
where
    F: Fn(&mut [f64]) + Sync,
{
    fn repair(&self, genes: &mut [f64]) {
        self(genes);
    }
}

/// Default repair hook that clamps every gene to `[0, 1]` and replaces non-finite values with `0.5`.
#[derive(Debug, Clone, Copy, Default)]
pub struct NoopRepair;

impl GeneRepair for NoopRepair {
    fn repair(&self, genes: &mut [f64]) {
        clamp_unit_genes(genes);
    }
}

/// Repairs ANFIS chromosomes by clamping to `[0, 1]` and enforcing Ruspini monotonicity and
/// `0.05` minimum spacing across all component [`AnfisSpec`] segments.
#[derive(Debug, Clone)]
pub struct AnfisRepair {
    specs: Vec<AnfisSpec>,
}

impl AnfisRepair {
    pub fn new(specs: Vec<AnfisSpec>) -> Self {
        for spec in &specs {
            spec.validate().expect("AnfisRepair spec must be valid");
        }
        Self { specs }
    }

    /// Repair hook for a Stage 1 / Stage 2 Racer ANFIS chromosome (`45 + 65 = 110` genes).
    pub fn racer() -> Self {
        Self::new(vec![AnfisSpec::racer_steering(), AnfisSpec::racer_thrust()])
    }

    /// Repair hook for a Stage 2 Blocker ANFIS chromosome (`45 + 36 = 81` genes).
    pub fn blocker() -> Self {
        Self::new(vec![
            AnfisSpec::blocker_steering(),
            AnfisSpec::blocker_thrust(),
        ])
    }

    pub fn gene_count(&self) -> usize {
        self.specs.iter().map(AnfisSpec::gene_count).sum()
    }
}

impl GeneRepair for AnfisRepair {
    fn repair(&self, genes: &mut [f64]) {
        let expected = self.gene_count();
        assert_eq!(
            genes.len(),
            expected,
            "AnfisRepair expected {expected} genes, got {}",
            genes.len()
        );
        let mut offset = 0usize;
        for spec in &self.specs {
            let n = spec.gene_count();
            spec.repair_genes(&mut genes[offset..offset + n])
                .expect("validated AnfisSpec repair must succeed");
            offset += n;
        }
    }
}

/// Summary statistics recorded at the end of each GA generation (including generation 0).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GenerationStats {
    pub generation: usize,
    pub best_fitness: f64,
    pub mean_fitness: f64,
    pub worst_fitness: f64,
    pub evaluations: usize,
}

/// Final result returned by [`GaEngine::run`].
#[derive(Debug, Clone, PartialEq)]
pub struct GaResult {
    pub best_genes: Vec<f64>,
    pub best_fitness: f64,
    pub history: Vec<GenerationStats>,
    pub total_evaluations: usize,
}

/// Deterministic seeded real-coded Genetic Algorithm with `rayon` parallel fitness evaluation.
#[derive(Debug, Clone)]
pub struct GaEngine {
    config: GaConfig,
}

impl GaEngine {
    pub fn new(config: GaConfig) -> Self {
        assert!(
            config.population_size >= 2,
            "population_size must be at least 2"
        );
        assert!(config.tournament_k >= 1, "tournament_k must be at least 1");
        Self { config }
    }

    pub const fn config(&self) -> &GaConfig {
        &self.config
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
        assert!(gene_len > 0, "gene_len must be > 0");
        let pop_size = self.config.population_size;
        let mut rng = StdRng::seed_from_u64(self.config.seed);

        let mut population = Vec::with_capacity(pop_size);
        for seed in seed_chromosomes.iter().take(pop_size) {
            assert_eq!(seed.len(), gene_len, "seed chromosome length mismatch");
            let mut ind = seed.clone();
            repair.repair(&mut ind);
            population.push(ind);
        }
        while population.len() < pop_size {
            let mut ind: Vec<f64> = (0..gene_len).map(|_| rng.gen::<f64>()).collect();
            repair.repair(&mut ind);
            population.push(ind);
        }

        let mut fitnesses = evaluate_parallel(&population, evaluator);
        let mut total_evaluations = population.len();
        let mut history = Vec::with_capacity(self.config.generations + 1);
        let gen0_stats = compute_stats(0, &fitnesses, total_evaluations);
        on_generation(&gen0_stats, self.config.generations);
        history.push(gen0_stats);

        let mut best_idx = best_index(&fitnesses);
        let mut best_genes = population[best_idx].clone();
        let mut best_fitness = fitnesses[best_idx];

        let elite_count = if self.config.elitism_fraction > 0.0 {
            ((pop_size as f64 * self.config.elitism_fraction).ceil() as usize)
                .max(1)
                .min(pop_size)
        } else {
            0
        };
        let mutation_rate = self
            .config
            .mutation_rate
            .unwrap_or_else(|| 1.0 / (gene_len as f64))
            .clamp(0.0, 1.0);

        for generation in 1..=self.config.generations {
            let ranked = rank_indices(&fitnesses);
            let mut next_pop = Vec::with_capacity(pop_size);

            for &idx in ranked.iter().take(elite_count) {
                next_pop.push(population[idx].clone());
            }

            while next_pop.len() < pop_size {
                let p1 = tournament_select(&fitnesses, self.config.tournament_k, &mut rng);
                let p2 = tournament_select(&fitnesses, self.config.tournament_k, &mut rng);
                let (mut c1, mut c2) = if rng.gen::<f64>() <= self.config.crossover_rate {
                    sbx_crossover(&population[p1], &population[p2], self.config.sbx_eta, &mut rng)
                } else {
                    (population[p1].clone(), population[p2].clone())
                };

                mutate(&mut c1, mutation_rate, self.config.mutation, &mut rng);
                repair.repair(&mut c1);
                next_pop.push(c1);

                if next_pop.len() < pop_size {
                    mutate(&mut c2, mutation_rate, self.config.mutation, &mut rng);
                    repair.repair(&mut c2);
                    next_pop.push(c2);
                }
            }

            population = next_pop;
            fitnesses = evaluate_parallel(&population, evaluator);
            total_evaluations += population.len();
            let gen_stats = compute_stats(generation, &fitnesses, total_evaluations);
            on_generation(&gen_stats, self.config.generations);
            history.push(gen_stats);

            best_idx = best_index(&fitnesses);
            if fitnesses[best_idx] < best_fitness {
                best_fitness = fitnesses[best_idx];
                best_genes = population[best_idx].clone();
            }
        }

        GaResult {
            best_genes,
            best_fitness,
            history,
            total_evaluations,
        }
    }
}

fn clamp_unit_genes(genes: &mut [f64]) {
    for g in genes {
        *g = if g.is_finite() { g.clamp(0.0, 1.0) } else { 0.5 };
    }
}

fn evaluate_parallel<E: Evaluator>(population: &[Vec<f64>], evaluator: &E) -> Vec<f64> {
    population
        .par_iter()
        .map(|genes| {
            let f = evaluator.evaluate(genes);
            if f.is_finite() {
                f
            } else {
                f64::MAX
            }
        })
        .collect()
}

fn rank_indices(fitnesses: &[f64]) -> Vec<usize> {
    let mut indices: Vec<usize> = (0..fitnesses.len()).collect();
    indices.sort_by(|&a, &b| fitnesses[a].total_cmp(&fitnesses[b]).then_with(|| a.cmp(&b)));
    indices
}

fn best_index(fitnesses: &[f64]) -> usize {
    rank_indices(fitnesses)[0]
}

fn compute_stats(generation: usize, fitnesses: &[f64], evaluations: usize) -> GenerationStats {
    let mut best = f64::INFINITY;
    let mut worst = f64::NEG_INFINITY;
    let mut sum = 0.0;
    for &f in fitnesses {
        if f < best {
            best = f;
        }
        if f > worst {
            worst = f;
        }
        sum += f;
    }
    GenerationStats {
        generation,
        best_fitness: best,
        mean_fitness: sum / (fitnesses.len() as f64),
        worst_fitness: worst,
        evaluations,
    }
}

fn tournament_select<R: Rng>(fitnesses: &[f64], k: usize, rng: &mut R) -> usize {
    let n = fitnesses.len();
    let mut best_idx = rng.gen_range(0..n);
    let mut best_fit = fitnesses[best_idx];
    for _ in 1..k {
        let cand = rng.gen_range(0..n);
        let fit = fitnesses[cand];
        if fit < best_fit {
            best_fit = fit;
            best_idx = cand;
        }
    }
    best_idx
}

fn sbx_crossover<R: Rng>(p1: &[f64], p2: &[f64], eta: f64, rng: &mut R) -> (Vec<f64>, Vec<f64>) {
    let len = p1.len();
    let mut c1 = p1.to_vec();
    let mut c2 = p2.to_vec();
    let eta = eta.max(0.0);

    for i in 0..len {
        if rng.gen::<f64>() > 0.5 {
            continue;
        }
        let a = p1[i].clamp(0.0, 1.0);
        let b = p2[i].clamp(0.0, 1.0);
        if (a - b).abs() <= 1e-14 {
            continue;
        }
        let (y1, y2) = if a < b { (a, b) } else { (b, a) };
        let span = y2 - y1;
        let u = rng.gen::<f64>();

        let mut child1 = sbx_child(y1, y2, span, 1.0 + 2.0 * y1 / span, eta, u, -1.0);
        let mut child2 = sbx_child(y1, y2, span, 1.0 + 2.0 * (1.0 - y2) / span, eta, u, 1.0);
        if rng.gen::<bool>() {
            std::mem::swap(&mut child1, &mut child2);
        }
        c1[i] = child1.clamp(0.0, 1.0);
        c2[i] = child2.clamp(0.0, 1.0);
    }

    (c1, c2)
}

#[inline]
fn sbx_child(y1: f64, y2: f64, span: f64, beta: f64, eta: f64, u: f64, sign: f64) -> f64 {
    let exp = 1.0 / (eta + 1.0);
    let alpha = 2.0 - beta.powf(-(eta + 1.0));
    let betaq = if u <= (1.0 / alpha) {
        (u * alpha).powf(exp)
    } else {
        (1.0 / (2.0 - u * alpha)).max(1e-15).powf(exp)
    };
    0.5 * ((y1 + y2) + sign * betaq * span)
}

fn mutate<R: Rng>(genes: &mut [f64], mutation_rate: f64, kind: MutationKind, rng: &mut R) {
    match kind {
        MutationKind::Polynomial { eta } => {
            let eta = eta.max(0.0);
            let mut_pow = 1.0 / (eta + 1.0);
            for g in genes.iter_mut() {
                if rng.gen::<f64>() >= mutation_rate {
                    continue;
                }
                let y = g.clamp(0.0, 1.0);
                let delta1 = y;
                let delta2 = 1.0 - y;
                let u = rng.gen::<f64>();
                let deltaq = if u < 0.5 {
                    let xy = 1.0 - delta1;
                    let val = 2.0 * u + (1.0 - 2.0 * u) * xy.powf(eta + 1.0);
                    val.powf(mut_pow) - 1.0
                } else {
                    let xy = 1.0 - delta2;
                    let val = 2.0 * (1.0 - u) + 2.0 * (u - 0.5) * xy.powf(eta + 1.0);
                    1.0 - val.powf(mut_pow)
                };
                *g = (y + deltaq).clamp(0.0, 1.0);
            }
        }
        MutationKind::Gaussian { sigma } => {
            let sigma = sigma.abs();
            for g in genes.iter_mut() {
                if rng.gen::<f64>() >= mutation_rate {
                    continue;
                }
                let u1 = (1.0 - rng.gen::<f64>()).max(1e-15);
                let u2 = rng.gen::<f64>();
                let z = (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos();
                *g = (*g + sigma * z).clamp(0.0, 1.0);
            }
        }
    }
}
