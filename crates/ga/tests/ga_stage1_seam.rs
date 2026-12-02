use anfis::{AnfisSpec, SugenoAnfis};
use controller::{ContinuousControl, Controller, PodObservation};
use ga::{
    evaluate_solo_track, evolve_stage1_anfis_racer, evolve_stage1_racer, AnfisRepair,
    CheckpointError, Evaluator, GaConfig, GaEngine, GeneRepair, MutationKind, NoopRepair,
    Stage1Config, Stage1Evaluator, WeightCheckpoint,
};
use sim::{generate_training_tracks, Track, Vec2};

struct SphereEvaluator {
    target: Vec<f64>,
}

impl Evaluator for SphereEvaluator {
    fn evaluate(&self, genes: &[f64]) -> f64 {
        genes
            .iter()
            .zip(self.target.iter())
            .map(|(g, t)| {
                let d = g - t;
                d * d
            })
            .sum()
    }
}

#[test]
fn ga_engine_is_deterministic_monotonic_and_respects_bounds_and_ruspini_repair() {
    let repair = AnfisRepair::racer();
    assert_eq!(repair.gene_count(), 110);

    // Arbitrary extreme / inverted / out-of-bounds chromosome must repair to valid Ruspini partitions.
    let mut bad_genes = vec![0.0; 110];
    for (i, g) in bad_genes.iter_mut().enumerate() {
        *g = match i % 5 {
            0 => -0.75,
            1 => 1.8,
            2 => 0.99,
            3 => 0.01,
            _ => 0.5,
        };
    }
    repair.repair(&mut bad_genes);
    for &g in &bad_genes {
        assert!((0.0..=1.0).contains(&g), "gene out of [0,1]: {g}");
    }

    let s_len = AnfisSpec::racer_steering().gene_count();
    let steering = SugenoAnfis::from_genes(AnfisSpec::racer_steering(), &bad_genes[..s_len])
        .expect("repaired steering genes must build valid SugenoAnfis");
    let thrust = SugenoAnfis::from_genes(AnfisSpec::racer_thrust(), &bad_genes[s_len..])
        .expect("repaired thrust genes must build valid SugenoAnfis");

    for mf in steering
        .membership_functions()
        .iter()
        .chain(thrust.membership_functions().iter())
    {
        let (centers, count) = mf.centers();
        for w in centers[..count].windows(2) {
            assert!(
                w[1] - w[0] >= 0.05,
                "spacing < 0.05 after repair: {:?}",
                &centers[..count]
            );
        }
        let (mu, n) = mf.evaluate(0.37).unwrap();
        let sum: f64 = mu[..n].iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
    }

    // Verify fixed-seed GA determinism, monotonic elitism, and optimization under both mutation kinds.
    let target: Vec<f64> = (0..16).map(|i| (i as f64) / 15.0).collect();
    let eval = SphereEvaluator {
        target: target.clone(),
    };

    for mutation in [
        MutationKind::Polynomial { eta: 20.0 },
        MutationKind::Gaussian { sigma: 0.1 },
    ] {
        let cfg = GaConfig {
            population_size: 24,
            generations: 12,
            seed: 42,
            mutation,
            ..GaConfig::default()
        };
        let run_a = GaEngine::new(cfg.clone()).run(16, &eval, &NoopRepair);
        let run_b = GaEngine::new(cfg).run(16, &eval, &NoopRepair);

        assert_eq!(run_a.best_genes, run_b.best_genes);
        assert_eq!(run_a.best_fitness, run_b.best_fitness);
        assert_eq!(run_a.history.len(), 13); // gen 0 + 12 evolved generations

        for w in run_a.history.windows(2) {
            assert!(
                w[1].best_fitness <= w[0].best_fitness + 1e-15,
                "elitism violated: gen {} ({}) > gen {} ({})",
                w[1].generation,
                w[1].best_fitness,
                w[0].generation,
                w[0].best_fitness
            );
        }
        assert!(
            run_a.best_fitness < run_a.history[0].best_fitness,
            "expected GA to improve sphere fitness"
        );
        for &g in &run_a.best_genes {
            assert!((0.0..=1.0).contains(&g));
        }
    }
}

#[derive(Clone, Copy)]
struct StraightDashController {
    thrust: i32,
    wiggle_deg: f64,
}

impl Controller for StraightDashController {
    fn control_continuous(&self, obs: &PodObservation<'_>) -> ContinuousControl {
        let f = obs.racer_features();
        let aim_deg = f.theta_cp1_norm * 180.0;
        let delta_angle_deg = if obs.pod().has_oriented {
            let wiggle = if obs.turn().is_multiple_of(2) {
                self.wiggle_deg
            } else {
                -self.wiggle_deg
            };
            (aim_deg + wiggle).clamp(-18.0, 18.0)
        } else {
            aim_deg
        };
        ContinuousControl {
            delta_angle_deg,
            thrust: self.thrust,
        }
    }
}

/// Minimal single-hidden-layer tanh MLP Racer implementing `Controller` to verify
/// identical Stage 1 GA evolution for non-ANFIS controllers (e.g., GA-MLP).
struct TestMlpRacer {
    weights: Vec<f64>,
}

impl TestMlpRacer {
    const INPUTS: usize = 5;
    const HIDDEN: usize = 6;
    const OUTPUTS: usize = 2;
    const GENE_COUNT: usize =
        Self::HIDDEN * (Self::INPUTS + 1) + Self::OUTPUTS * (Self::HIDDEN + 1);

    fn from_genes(genes: &[f64]) -> Result<Self, &'static str> {
        if genes.len() != Self::GENE_COUNT {
            return Err("gene count mismatch");
        }
        Ok(Self {
            weights: genes.iter().map(|&g| (g.clamp(0.0, 1.0) - 0.5) * 6.0).collect(),
        })
    }
}

impl Controller for TestMlpRacer {
    fn control_continuous(&self, obs: &PodObservation<'_>) -> ContinuousControl {
        let x = obs.racer_features().clamped().as_array();
        let mut h = [0.0_f64; Self::HIDDEN];
        let mut idx = 0;
        for hj in &mut h {
            let mut sum = self.weights[idx];
            idx += 1;
            for &xi in &x {
                sum += self.weights[idx] * xi;
                idx += 1;
            }
            *hj = sum.tanh();
        }
        let mut out = [0.0_f64; Self::OUTPUTS];
        for o in &mut out {
            let mut sum = self.weights[idx];
            idx += 1;
            for &hj in &h {
                sum += self.weights[idx] * hj;
                idx += 1;
            }
            *o = sum.tanh();
        }
        ContinuousControl {
            delta_angle_deg: if !obs.pod().has_oriented {
                x[0] * 180.0
            } else {
                out[0] * 18.0
            },
            thrust: ((out[1] + 1.0) * 50.0).round().clamp(0.0, 100.0) as i32,
        }
    }
}

#[test]
fn stage1_evaluator_scores_continuous_finish_time_and_uncompleted_progress_without_steering_penalty() {
    let straight_track = Track::new(
        vec![
            Vec2::new(2000.0, 4500.0),
            Vec2::new(6000.0, 4500.0),
            Vec2::new(10000.0, 4500.0),
        ],
        1,
    );
    let cfg = Stage1Config::default();

    let fast = evaluate_solo_track(
        &straight_track,
        &StraightDashController {
            thrust: 100,
            wiggle_deg: 0.0,
        },
        &cfg,
    );
    let slower = evaluate_solo_track(
        &straight_track,
        &StraightDashController {
            thrust: 85,
            wiggle_deg: 0.0,
        },
        &cfg,
    );
    let stalled = evaluate_solo_track(
        &straight_track,
        &StraightDashController {
            thrust: 0,
            wiggle_deg: 0.0,
        },
        &cfg,
    );

    assert!(fast.completed);
    assert!(slower.completed);
    assert!(!stalled.completed);
    assert!(
        (fast.fitness - (fast.finish_turn as f64 + fast.finish_fraction)).abs() < 1e-12,
        "completed fitness must equal finish_turn + finish_fraction"
    );
    assert!(fast.finish_fraction >= 0.0 && fast.finish_fraction <= 1.0);
    assert!(fast.fitness < slower.fitness);
    assert!(slower.fitness < stalled.fitness);

    // Zero steering smoothness penalty: a 1-turn-faster controller with nonzero wiggle
    // beats a slower smooth controller strictly on continuous finish time.
    let wiggling_fast = evaluate_solo_track(
        &straight_track,
        &StraightDashController {
            thrust: 100,
            wiggle_deg: 2.0,
        },
        &cfg,
    );
    assert!(wiggling_fast.completed);
    assert!(wiggling_fast.fitness < slower.fitness);

    // Uncompleted progress penalty strictly orders further checkpoint/distance progress better.
    let short_budget = Stage1Config {
        max_turns_per_track: 10,
        ..Stage1Config::default()
    };
    let partial_fast = evaluate_solo_track(
        &straight_track,
        &StraightDashController {
            thrust: 100,
            wiggle_deg: 0.0,
        },
        &short_budget,
    );
    let partial_slow = evaluate_solo_track(
        &straight_track,
        &StraightDashController {
            thrust: 40,
            wiggle_deg: 0.0,
        },
        &short_budget,
    );
    let partial_zero = evaluate_solo_track(
        &straight_track,
        &StraightDashController {
            thrust: 0,
            wiggle_deg: 0.0,
        },
        &short_budget,
    );
    assert!(!partial_fast.completed && !partial_slow.completed && !partial_zero.completed);
    assert!(partial_fast.fitness < partial_slow.fitness);
    assert!(partial_slow.fitness < partial_zero.fitness);
}

#[test]
fn stage1_evolves_both_anfis_and_generic_mlp_racers_across_12_training_tracks() {
    let tracks = generate_training_tracks();
    assert_eq!(tracks.len(), 12);

    let ga_cfg = GaConfig {
        population_size: 8,
        generations: 2,
        seed: 77,
        ..GaConfig::default()
    };
    let s1_cfg = Stage1Config {
        max_turns_per_track: 250,
        ..Stage1Config::default()
    };

    let anfis_a = evolve_stage1_anfis_racer(ga_cfg.clone(), s1_cfg.clone());
    let anfis_b = evolve_stage1_anfis_racer(ga_cfg.clone(), s1_cfg.clone());

    assert_eq!(anfis_a.best_genes.len(), 110);
    assert_eq!(anfis_a.best_genes, anfis_b.best_genes);
    assert_eq!(anfis_a.best_fitness, anfis_b.best_fitness);
    for w in anfis_a.history.windows(2) {
        assert!(w[1].best_fitness <= w[0].best_fitness + 1e-15);
    }

    // Verify the evolved ANFIS chromosome decodes into a valid AnfisController.
    let anfis_eval = Stage1Evaluator::anfis_racer(tracks.clone(), s1_cfg.clone());
    let report = anfis_eval.evaluate_detailed(&anfis_a.best_genes);
    assert_eq!(report.track_results.len(), 12);
    assert!((report.total_fitness - anfis_a.best_fitness).abs() < 1e-12);

    // Verify a generic (MLP-style) Controller evolves under identical GA operators & budgets.
    let mlp_res = evolve_stage1_racer(
        ga_cfg,
        s1_cfg,
        TestMlpRacer::GENE_COUNT,
        &NoopRepair,
        TestMlpRacer::from_genes,
    );
    assert_eq!(mlp_res.best_genes.len(), TestMlpRacer::GENE_COUNT);
    assert_eq!(mlp_res.total_evaluations, anfis_a.total_evaluations);
    for w in mlp_res.history.windows(2) {
        assert!(w[1].best_fitness <= w[0].best_fitness + 1e-15);
    }
}

#[test]
fn weight_checkpoint_round_trips_racer_and_optional_blocker_genes_via_json_and_file() {
    let ga_cfg = GaConfig {
        population_size: 6,
        generations: 1,
        seed: 9,
        ..GaConfig::default()
    };
    let s1_cfg = Stage1Config {
        max_turns_per_track: 200,
        ..Stage1Config::default()
    };
    let result = evolve_stage1_anfis_racer(ga_cfg, s1_cfg);

    let stage1_ckpt = WeightCheckpoint {
        model: "ga-anfis".to_string(),
        stage: "stage1".to_string(),
        seed: 9,
        generation: result.history.last().unwrap().generation,
        evaluations: result.total_evaluations,
        fitness: result.best_fitness,
        racer_genes: result.best_genes.clone(),
        blocker_genes: None,
    };

    let json = stage1_ckpt.to_json_string().unwrap();
    let decoded = WeightCheckpoint::from_json_str(&json).unwrap();
    assert_eq!(decoded, stage1_ckpt);

    let stage2_ckpt = WeightCheckpoint {
        model: "ga-anfis".to_string(),
        stage: "stage2".to_string(),
        seed: 9,
        generation: 1,
        evaluations: 12,
        fitness: -3.25,
        racer_genes: result.best_genes.clone(),
        blocker_genes: Some((0..81).map(|i| (i as f64) / 80.0).collect()),
    };

    let mut path = std::env::temp_dir();
    path.push(format!(
        "ga_anfis_test_ckpt_{}_{}.json",
        std::process::id(),
        9
    ));
    stage2_ckpt.save_to_path(&path).unwrap();
    let loaded = WeightCheckpoint::load_from_path(&path).unwrap();
    let _ = std::fs::remove_file(&path);
    assert_eq!(loaded, stage2_ckpt);

    // Invalid / non-finite / malformed checkpoints return structured errors.
    assert!(matches!(
        WeightCheckpoint::from_json_str("{not valid json"),
        Err(CheckpointError::Parse(_))
    ));
    let mut bad = stage1_ckpt;
    bad.fitness = f64::NAN;
    assert!(matches!(
        bad.to_json_string(),
        Err(CheckpointError::Validation(_))
    ));
}

#[test]
fn geometric_annealing_and_in_place_stagnation_recovery_preserve_budget_and_invariants() {
    // 1. Geometric annealing schedule math + zero-generation clamp safety.
    let kind = MutationKind::AnnealedPolynomial {
        eta_start: 10.0,
        eta_end: 100.0,
    };
    match ga::effective_mutation(kind, 0, 100) {
        MutationKind::Polynomial { eta } => assert!((eta - 10.0).abs() < 1e-12),
        other => panic!("unexpected {other:?}"),
    }
    match ga::effective_mutation(kind, 50, 100) {
        MutationKind::Polynomial { eta } => assert!((eta - 10.0 * 10.0_f64.sqrt()).abs() < 1e-9),
        other => panic!("unexpected {other:?}"),
    }
    match ga::effective_mutation(kind, 100, 100) {
        MutationKind::Polynomial { eta } => assert!((eta - 100.0).abs() < 1e-9),
        other => panic!("unexpected {other:?}"),
    }
    match ga::effective_mutation(kind, 0, 0) {
        MutationKind::Polynomial { eta } => assert!((eta - 100.0).abs() < 1e-9),
        other => panic!("unexpected {other:?}"),
    }

    let gauss = MutationKind::AnnealedGaussian {
        sigma_start: 0.20,
        sigma_end: 0.01,
    };
    match ga::effective_mutation(gauss, 0, 10) {
        MutationKind::Gaussian { sigma } => assert!((sigma - 0.20).abs() < 1e-12),
        other => panic!("unexpected {other:?}"),
    }
    match ga::effective_mutation(gauss, 10, 10) {
        MutationKind::Gaussian { sigma } => assert!((sigma - 0.01).abs() < 1e-12),
        other => panic!("unexpected {other:?}"),
    }

    // 2. Stagnation slot arithmetic strictly sums to pop_size and enforces elite >= 1.
    for pop_size in [2, 3, 4, 7, 10, 20, 64, 100] {
        let slots = ga::compute_stagnation_slots(pop_size, 0.05);
        assert!(slots.elite >= 1, "pop={pop_size} must keep >= 1 elite");
        assert_eq!(
            slots.elite + slots.perturbed + slots.random + slots.crossover,
            pop_size,
            "slot sum mismatch for pop={pop_size}: {slots:?}"
        );
    }

    // 3. Stagnation recovery triggers on flat plateau without consuming extra evaluations,
    //    resets counter, and repairs all Ruspini chromosomes.
    struct PlateauThenValley;
    impl Evaluator for PlateauThenValley {
        fn evaluate(&self, genes: &[f64]) -> f64 {
            // Flat plateau of 10.0 unless gene[0] crosses > 0.90, forcing stagnation recovery.
            if genes[0] > 0.90 {
                1.0 + genes[1]
            } else {
                10.0
            }
        }
    }

    let cfg = GaConfig {
        population_size: 20,
        generations: 30,
        seed: 7,
        stagnation_generations: 5,
        stagnation_epsilon: 1e-4,
        stagnation_tail_guard_gens: 15,
        ..GaConfig::default()
    };
    let repair = AnfisRepair::racer();
    let res = GaEngine::new(cfg.clone()).run(110, &PlateauThenValley, &repair);
    // Zero extra fitness evaluations: strictly (generations + 1) * pop_size.
    assert_eq!(res.total_evaluations, (cfg.generations + 1) * cfg.population_size);
    let _ = SugenoAnfis::from_genes(
        AnfisSpec::racer_steering(),
        &res.best_genes[..AnfisSpec::racer_steering().gene_count()],
    )
    .unwrap();
}

#[test]
fn cmaes_enforces_exact_budget_ruspini_repair_directional_penalty_and_stability() {
    use ga::{CmaEsConfig, CmaEsEngine};

    // 1. Correlated elliptical minimization on 12 dimensions with boundary optimum + Ruspini repair
    //    stays finite, stable over >= 150 generations, and respects exact max_evaluations.
    struct Ellipsoid {
        target: Vec<f64>,
    }
    impl Evaluator for Ellipsoid {
        fn evaluate(&self, genes: &[f64]) -> f64 {
            genes
                .iter()
                .zip(&self.target)
                .enumerate()
                .map(|(i, (g, t))| {
                    let scale = 1.0 + (i as f64) * 10.0;
                    let d = g - t;
                    scale * d * d
                })
                .sum()
        }
    }
    let target: Vec<f64> = (0..12)
        .map(|i| if i % 4 == 0 { 0.0 } else if i % 4 == 3 { 1.0 } else { (i as f64) / 11.0 })
        .collect();
    let interior_target: Vec<f64> = (0..12).map(|i| 0.2 + 0.6 * (i as f64) / 11.0).collect();
    let interior_res = CmaEsEngine::new(CmaEsConfig {
        max_evaluations: 3000,
        lambda: Some(12),
        sigma0: 0.25,
        seed: 17,
        penalty_weight: 1e4,
        minimize: true,
    })
    .run(12, &Ellipsoid { target: interior_target }, &NoopRepair);
    assert!(
        interior_res.best_fitness < 1e-6,
        "interior_best={}",
        interior_res.best_fitness
    );

    let cfg = CmaEsConfig {
        max_evaluations: 3000,
        lambda: Some(12),
        sigma0: 0.25,
        seed: 17,
        penalty_weight: 1e4,
        minimize: true,
    };
    let res = CmaEsEngine::new(cfg).run(12, &Ellipsoid { target }, &NoopRepair);
    assert_eq!(res.total_evaluations, 3000);
    assert!(res.history.len() >= 150);
    assert!(
        res.best_fitness.is_finite() && res.best_fitness < 1e-1,
        "best_fitness={}, best_genes={:?}",
        res.best_fitness,
        res.best_genes
    );
    assert!(res.best_genes.iter().all(|g| g.is_finite() && (0.0..=1.0).contains(g)));

    // 2. Maximization mode (minimize = false) subtracts repair penalty instead of adding it,
    //    never preferring infeasible values and converging smoothly toward [1, 1, ..., 1].
    struct MaxSum;
    impl Evaluator for MaxSum {
        fn evaluate(&self, genes: &[f64]) -> f64 {
            genes.iter().sum()
        }
    }
    let max_res = CmaEsEngine::new(CmaEsConfig {
        max_evaluations: 400,
        lambda: Some(10),
        sigma0: 0.25,
        seed: 5,
        penalty_weight: 1e4,
        minimize: false,
    })
    .run(6, &MaxSum, &NoopRepair);
    assert_eq!(max_res.total_evaluations, 400);
    assert!(max_res.best_fitness > 5.0 && max_res.best_fitness <= 6.0);

    // 3. ANFIS 110-gene repair compatibility with CMA-ES.
    let anfis_res = CmaEsEngine::new(CmaEsConfig {
        max_evaluations: 120,
        lambda: Some(16),
        sigma0: 0.20,
        seed: 3,
        penalty_weight: 1e4,
        minimize: true,
    })
    .run(110, &SphereEvaluator { target: vec![0.5; 110] }, &AnfisRepair::racer());
    assert_eq!(anfis_res.total_evaluations, 120);
    let s_len = AnfisSpec::racer_steering().gene_count();
    let _ = SugenoAnfis::from_genes(AnfisSpec::racer_steering(), &anfis_res.best_genes[..s_len])
        .expect("CMA-ES repaired steering genes must decode cleanly");
    let _ = SugenoAnfis::from_genes(AnfisSpec::racer_thrust(), &anfis_res.best_genes[s_len..])
        .expect("CMA-ES repaired thrust genes must decode cleanly");
}

#[test]
fn ga_schedule_refreshes_stale_elite_and_best_so_far_on_crn_batch_rotation() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct ShiftingDifficulty {
        phase: AtomicUsize,
    }
    impl Evaluator for ShiftingDifficulty {
        fn evaluate(&self, genes: &[f64]) -> f64 {
            // Phase 0 is artificially easy (offset 1.0), Phase 1 is much harder (offset 50.0).
            let base = if self.phase.load(Ordering::Relaxed) == 0 {
                1.0
            } else {
                50.0
            };
            base + genes.iter().map(|g| (g - 0.5) * (g - 0.5)).sum::<f64>()
        }
    }

    let eval = ShiftingDifficulty {
        phase: AtomicUsize::new(0),
    };
    let cfg = GaConfig {
        population_size: 10,
        generations: 4,
        seed: 9,
        ..GaConfig::default()
    };
    let res = GaEngine::new(cfg).run_with_schedule(4, &[], &eval, &NoopRepair, |ctx, _, _| {
        if ctx.generation == 2 {
            eval.phase.store(1, Ordering::Relaxed);
            true
        } else {
            false
        }
    });
    assert!(
        res.best_fitness >= 50.0,
        "stale easy-batch fitness must not persist after CRN rotation, got {}",
        res.best_fitness
    );
}
