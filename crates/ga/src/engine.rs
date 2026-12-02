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
    /// Geometric generation-annealed polynomial mutation from `eta_start` (coarse) to `eta_end` (fine).
    AnnealedPolynomial { eta_start: f64, eta_end: f64 },
    /// Geometric generation-annealed Gaussian mutation from `sigma_start` (coarse) to `sigma_end` (fine).
    AnnealedGaussian { sigma_start: f64, sigma_end: f64 },
}

/// Computes the effective non-annealed mutation parameters for normalized progress `p = gen / max_gens`.
pub fn effective_mutation(
    kind: MutationKind,
    generation: usize,
    max_generations: usize,
) -> MutationKind {
    let p = if max_generations == 0 {
        1.0
    } else {
        ((generation as f64) / (max_generations as f64)).clamp(0.0, 1.0)
    };
    match kind {
        MutationKind::Polynomial { eta } => MutationKind::Polynomial { eta },
        MutationKind::Gaussian { sigma } => MutationKind::Gaussian { sigma },
        MutationKind::AnnealedPolynomial { eta_start, eta_end } => {
            let s = eta_start.max(1e-6);
            let e = eta_end.max(1e-6);
            MutationKind::Polynomial {
                eta: s * (e / s).powf(p),
            }
        }
        MutationKind::AnnealedGaussian {
            sigma_start,
            sigma_end,
        } => {
            let s = sigma_start.max(1e-9);
            let e = sigma_end.max(1e-9);
            MutationKind::Gaussian {
                sigma: s * (e / s).powf(p),
            }
        }
    }
}

/// Exact in-place stagnation recovery slot counts summing strictly to `pop_size`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StagnationSlots {
    pub elite: usize,
    pub perturbed: usize,
    pub random: usize,
    pub crossover: usize,
}

/// Computes slot counts for stagnation recovery: `>= 1` elite (~5%), ~55% perturbed elites,
/// ~20% random individuals, and ~20% crossover offspring (absorbing rounding remainder),
/// guaranteeing `elite + perturbed + random + crossover == pop_size` for any `pop_size >= 2`.
pub fn compute_stagnation_slots(pop_size: usize, elitism_fraction: f64) -> StagnationSlots {
    let elite = ((pop_size as f64) * elitism_fraction.max(0.0))
        .ceil()
        .max(1.0) as usize;
    let elite = elite.min(pop_size);
    let rem = pop_size - elite;
    let perturbed = ((pop_size as f64 * 0.55).round() as usize).min(rem);
    let random = ((pop_size as f64 * 0.20).round() as usize).min(rem - perturbed);
    let crossover = rem - perturbed - random;
    StagnationSlots {
        elite,
        perturbed,
        random,
        crossover,
    }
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
    /// Generations without improvement >= `stagnation_epsilon` before triggering in-place
    /// stagnation recovery (`0` disables recovery).
    pub stagnation_generations: usize,
    /// Minimum fitness improvement (minimization: `prev_best - new_best >= epsilon`) required to
    /// reset the stagnation counter.
    pub stagnation_epsilon: f64,
    /// Suppresses stagnation restarts when fewer than this many generations remain.
    pub stagnation_tail_guard_gens: usize,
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
            mutation: MutationKind::AnnealedPolynomial {
                eta_start: 10.0,
                eta_end: 100.0,
            },
            elitism_fraction: 0.05,
            stagnation_generations: 25,
            stagnation_epsilon: 1e-4,
            stagnation_tail_guard_gens: 15,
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

/// Snapshot passed to per-generation landscape hooks (CRN rotation / Hall-of-Fame updates).
#[derive(Debug, Clone, Copy)]
pub struct StepContext<'a> {
    pub generation: usize,
    pub evaluations: usize,
    pub best_genes: &'a [f64],
    pub best_fitness: f64,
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
        self.run_with_schedule(gene_len, seed_chromosomes, evaluator, repair, |_, stats, total| {
            on_generation(stats, total);
            false
        })
    }

    /// Runs GA with a per-generation hook returning `true` if the evaluator landscape changed
    /// (e.g., CRN track batch rotation or Hall-of-Fame opponent update), triggering mandatory
    /// re-evaluation of the current population (elites) and `best_so_far`.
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
        history.push(gen0_stats);

        let mut best_idx = best_index(&fitnesses);
        let mut best_genes = population[best_idx].clone();
        let mut best_fitness = fitnesses[best_idx];
        let mut gens_since_improvement = 0usize;
        let mut stagnation_anchor = best_fitness;

        let step0 = StepContext {
            generation: 0,
            evaluations: total_evaluations,
            best_genes: &best_genes,
            best_fitness,
        };
        if self.config.generations > 0 && on_step(&step0, &gen0_stats, self.config.generations) {
            fitnesses = evaluate_parallel(&population, evaluator);
            let refreshed_best = evaluator.evaluate(&best_genes);
            best_fitness = if refreshed_best.is_finite() {
                refreshed_best
            } else {
                f64::MAX
            };
            best_idx = best_index(&fitnesses);
            if fitnesses[best_idx] < best_fitness {
                best_fitness = fitnesses[best_idx];
                best_genes = population[best_idx].clone();
            }
            stagnation_anchor = best_fitness;
            gens_since_improvement = 0;
        } else if self.config.generations == 0 {
            let _ = on_step(&step0, &gen0_stats, 0);
        }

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
            let active_mutation =
                effective_mutation(self.config.mutation, generation, self.config.generations);

            let remaining_gens = self.config.generations - generation + 1;
            let trigger_recovery = self.config.stagnation_generations > 0
                && gens_since_improvement >= self.config.stagnation_generations
                && remaining_gens >= self.config.stagnation_tail_guard_gens;

            if trigger_recovery {
                gens_since_improvement = 0;
                let slots = compute_stagnation_slots(pop_size, self.config.elitism_fraction);
                let perturb_rate = (3.0 / (gene_len as f64)).clamp(mutation_rate, 0.25);
                let perturb_kind = MutationKind::Polynomial { eta: 5.0 };

                for &idx in ranked.iter().take(slots.elite) {
                    next_pop.push(population[idx].clone());
                }
                for p_idx in 0..slots.perturbed {
                    let parent = &population[ranked[p_idx % slots.elite]];
                    let mut child = parent.clone();
                    mutate(&mut child, perturb_rate, perturb_kind, &mut rng);
                    repair.repair(&mut child);
                    next_pop.push(child);
                }
                for _ in 0..slots.random {
                    let mut ind: Vec<f64> = (0..gene_len).map(|_| rng.gen::<f64>()).collect();
                    repair.repair(&mut ind);
                    next_pop.push(ind);
                }
            } else {
                for &idx in ranked.iter().take(elite_count) {
                    next_pop.push(population[idx].clone());
                }
            }

            let ctx = OffspringContext {
                population: &population,
                fitnesses: &fitnesses,
                mutation_rate,
                active_mutation,
                repair,
            };
            self.fill_offspring(&mut next_pop, &ctx, &mut rng);

            population = next_pop;
            fitnesses = evaluate_parallel(&population, evaluator);
            total_evaluations += population.len();
            let gen_stats = compute_stats(generation, &fitnesses, total_evaluations);
            history.push(gen_stats);

            best_idx = best_index(&fitnesses);
            if fitnesses[best_idx] < best_fitness {
                best_fitness = fitnesses[best_idx];
                best_genes = population[best_idx].clone();
            }
            if best_fitness.is_finite()
                && (!stagnation_anchor.is_finite()
                    || (stagnation_anchor - best_fitness) >= self.config.stagnation_epsilon)
            {
                stagnation_anchor = best_fitness;
                gens_since_improvement = 0;
            } else {
                gens_since_improvement += 1;
            }

            let step_ctx = StepContext {
                generation,
                evaluations: total_evaluations,
                best_genes: &best_genes,
                best_fitness,
            };
            let rotated = on_step(&step_ctx, &gen_stats, self.config.generations);
            if rotated && generation < self.config.generations {
                fitnesses = evaluate_parallel(&population, evaluator);
                let refreshed_best = evaluator.evaluate(&best_genes);
                best_fitness = if refreshed_best.is_finite() {
                    refreshed_best
                } else {
                    f64::MAX
                };
                best_idx = best_index(&fitnesses);
                if fitnesses[best_idx] < best_fitness {
                    best_fitness = fitnesses[best_idx];
                    best_genes = population[best_idx].clone();
                }
                stagnation_anchor = best_fitness;
                gens_since_improvement = 0;
            }
        }

        GaResult {
            best_genes,
            best_fitness,
            history,
            total_evaluations,
        }
    }

    fn fill_offspring<R: Rng, Rep: GeneRepair>(
        &self,
        next_pop: &mut Vec<Vec<f64>>,
        ctx: &OffspringContext<'_, Rep>,
        rng: &mut R,
    ) {
        let pop_size = self.config.population_size;
        while next_pop.len() < pop_size {
            let p1 = tournament_select(ctx.fitnesses, self.config.tournament_k, rng);
            let p2 = tournament_select(ctx.fitnesses, self.config.tournament_k, rng);
            let (mut c1, mut c2) = if rng.gen::<f64>() <= self.config.crossover_rate {
                sbx_crossover(
                    &ctx.population[p1],
                    &ctx.population[p2],
                    self.config.sbx_eta,
                    rng,
                )
            } else {
                (ctx.population[p1].clone(), ctx.population[p2].clone())
            };

            mutate(&mut c1, ctx.mutation_rate, ctx.active_mutation, rng);
            ctx.repair.repair(&mut c1);
            next_pop.push(c1);

            if next_pop.len() < pop_size {
                mutate(&mut c2, ctx.mutation_rate, ctx.active_mutation, rng);
                ctx.repair.repair(&mut c2);
                next_pop.push(c2);
            }
        }
    }
}

struct OffspringContext<'a, Rep> {
    population: &'a [Vec<f64>],
    fitnesses: &'a [f64],
    mutation_rate: f64,
    active_mutation: MutationKind,
    repair: &'a Rep,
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
        MutationKind::AnnealedPolynomial { .. } | MutationKind::AnnealedGaussian { .. } => {
            unreachable!("annealed mutation must be resolved via effective_mutation before mutate")
        }
    }
}
