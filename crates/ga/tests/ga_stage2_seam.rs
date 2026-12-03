use anfis::{AnfisSpec, SugenoAnfis};
use baselines::{MlpController, MlpSpec, VectorHeuristicParams};
use controller::{AnfisController, ContinuousControl, Controller, PodObservation};
use ga::stage2::{
    build_mixed_opponent_pool, evaluate_2v2_match, evolve_stage2_anfis_blocker,
    evolve_stage2_mlp_blocker, OpponentKind, Stage2Config, Stage2Evaluator,
};
use ga::training::{
    load_vector_params_json, run_training_suite, ModelSelection, TrainingConfig,
};
use ga::{AnfisRepair, GaConfig, GeneRepair, Stage1Config, WeightCheckpoint};
use sim::{generate_training_tracks, Track, Vec2};

#[derive(Clone, Copy)]
struct StraightRacer;

impl Controller for StraightRacer {
    fn control_continuous(&self, obs: &PodObservation<'_>) -> ContinuousControl {
        let f = obs.racer_features();
        let aim_deg = f.theta_cp1_norm * 180.0;
        let delta_angle_deg = if obs.pod().has_oriented {
            aim_deg.clamp(-18.0, 18.0)
        } else {
            aim_deg
        };
        ContinuousControl {
            delta_angle_deg,
            thrust: 100,
        }
    }
}

#[derive(Clone, Copy)]
struct YieldingBlocker;

impl Controller for YieldingBlocker {
    fn control_continuous(&self, _obs: &PodObservation<'_>) -> ContinuousControl {
        ContinuousControl {
            delta_angle_deg: 0.0,
            thrust: 0,
        }
    }
}

#[derive(Clone, Copy)]
struct FriendlyFireBlocker;

impl Controller for FriendlyFireBlocker {
    fn control_continuous(&self, obs: &PodObservation<'_>) -> ContinuousControl {
        // Deliberately steers toward allied Racer (other pod on same team) at full thrust.
        let my_pod = obs.pod();
        let ally = obs
            .state
            .pods()
            .iter()
            .find(|p| p.team == my_pod.team && p.id != my_pod.id);
        let aim = match ally {
            Some(a) => a.pos - my_pod.pos,
            None => obs.cp1() - my_pod.pos,
        };
        let heading = Vec2::from_angle_deg(my_pod.angle_deg);
        let raw_deg = controller::signed_angle_rad(heading, aim).to_degrees();
        let delta_angle_deg = if my_pod.has_oriented {
            raw_deg.clamp(-18.0, 18.0)
        } else {
            raw_deg
        };
        ContinuousControl {
            delta_angle_deg,
            thrust: 100,
        }
    }
}

#[test]
fn stage2_match_evaluates_swapped_starts_fairly_and_penalizes_friendly_fire() {
    let track = Track::new(
        vec![
            Vec2::new(2000.0, 4500.0),
            Vec2::new(7000.0, 4500.0),
            Vec2::new(12000.0, 4500.0),
        ],
        1,
    );
    let cfg = Stage2Config {
        max_turns_per_match: 120,
        ..Stage2Config::default()
    };

    // Swapped-start symmetry: identical teams in normal vs swapped start cancel positional bias.
    let res_normal = evaluate_2v2_match(
        &track,
        false,
        &StraightRacer,
        &YieldingBlocker,
        &StraightRacer,
        &YieldingBlocker,
        OpponentKind::DualRacers,
        0,
        &cfg,
    );
    let res_swapped = evaluate_2v2_match(
        &track,
        true,
        &StraightRacer,
        &YieldingBlocker,
        &StraightRacer,
        &YieldingBlocker,
        OpponentKind::DualRacers,
        0,
        &cfg,
    );
    assert!(!res_normal.swapped);
    assert!(res_swapped.swapped);
    let avg_net_lead = 0.5 * (res_normal.net_progress_lead + res_swapped.net_progress_lead);
    assert!(
        avg_net_lead.abs() < 1e-6,
        "swapped starts must cancel spawn offset bias, got avg_net_lead={avg_net_lead}"
    );

    // Friendly-fire penalty: colliding with allied Racer worsens fitness vs yielding blocker.
    let clean = evaluate_2v2_match(
        &track,
        false,
        &StraightRacer,
        &YieldingBlocker,
        &StraightRacer,
        &YieldingBlocker,
        OpponentKind::DualRacers,
        0,
        &cfg,
    );
    let friendly_fire = evaluate_2v2_match(
        &track,
        false,
        &StraightRacer,
        &FriendlyFireBlocker,
        &StraightRacer,
        &YieldingBlocker,
        OpponentKind::DualRacers,
        0,
        &cfg,
    );
    assert!(
        friendly_fire.friendly_fire_collisions > clean.friendly_fire_collisions,
        "expected friendly-fire blocker to collide with allied Racer"
    );
    assert!(
        friendly_fire.fitness > clean.fitness,
        "friendly-fire collisions must worsen (increase) Stage 2 fitness: clean={}, ff={}",
        clean.fitness,
        friendly_fire.fitness
    );

    // Mixed opponent pool builds all 3 required archetypes.
    let vec_params = VectorHeuristicParams::default();
    let pool = build_mixed_opponent_pool(StraightRacer, vec_params);
    assert_eq!(pool.len(), 3);
    assert_eq!(pool[0].kind, OpponentKind::RacerWithRuleBlocker);
    assert_eq!(pool[1].kind, OpponentKind::DualRacers);
    assert_eq!(pool[2].kind, OpponentKind::TunedVectorBaseline);
}

#[test]
fn stage2_fitness_ranks_win_over_draw_over_loss_and_evolves_anfis_and_mlp_with_equal_budget() {
    let tracks = generate_training_tracks();
    let eval_tracks = vec![tracks[0].clone(), tracks[1].clone()];
    let s2_cfg = Stage2Config {
        max_turns_per_match: 140,
        ..Stage2Config::default()
    };

    // Outcome hierarchy: winning match fitness < drawing match fitness < losing match fitness.
    let short_track = Track::new(
        vec![
            Vec2::new(2000.0, 4500.0),
            Vec2::new(4500.0, 4500.0),
            Vec2::new(7000.0, 4500.0),
        ],
        1,
    );
    let win_res = evaluate_2v2_match(
        &short_track,
        false,
        &StraightRacer,
        &YieldingBlocker,
        &YieldingBlocker,
        &YieldingBlocker,
        OpponentKind::TunedVectorBaseline,
        0,
        &s2_cfg,
    );
    let draw_res = evaluate_2v2_match(
        &short_track,
        false,
        &YieldingBlocker,
        &YieldingBlocker,
        &YieldingBlocker,
        &YieldingBlocker,
        OpponentKind::TunedVectorBaseline,
        0,
        &s2_cfg,
    );
    let loss_res = evaluate_2v2_match(
        &short_track,
        false,
        &YieldingBlocker,
        &YieldingBlocker,
        &StraightRacer,
        &YieldingBlocker,
        OpponentKind::TunedVectorBaseline,
        0,
        &s2_cfg,
    );
    assert_eq!(win_res.winner, Some(0));
    assert_eq!(draw_res.winner, None);
    assert_eq!(loss_res.winner, Some(1));
    assert!(win_res.fitness < draw_res.fitness);
    assert!(draw_res.fitness < loss_res.fitness);

    // Stage 2 evolution for both GA-ANFIS and GA-MLP under identical GA operators & budgets.
    let mut racer_anfis_genes = vec![0.5; 110];
    AnfisRepair::racer().repair(&mut racer_anfis_genes);
    let frozen_anfis_racer = AnfisController::from_racer_genes(&racer_anfis_genes).unwrap();

    let mlp_racer_genes = vec![0.5; MlpSpec::racer().gene_count()];
    let frozen_mlp_racer = MlpController::from_racer_genes(&mlp_racer_genes).unwrap();

    let vec_params = VectorHeuristicParams::default();
    let ga_cfg = GaConfig {
        population_size: 4,
        generations: 1,
        seed: 17,
        ..GaConfig::default()
    };

    let anfis_eval = Stage2Evaluator::anfis_blocker(
        eval_tracks.clone(),
        frozen_anfis_racer.clone(),
        vec_params,
        s2_cfg.clone(),
    );
    assert_eq!(anfis_eval.opponents().len(), 3);

    let anfis_s2_a = evolve_stage2_anfis_blocker(
        eval_tracks.clone(),
        frozen_anfis_racer.clone(),
        vec_params,
        ga_cfg.clone(),
        s2_cfg.clone(),
    );
    let anfis_s2_b = evolve_stage2_anfis_blocker(
        eval_tracks.clone(),
        frozen_anfis_racer,
        vec_params,
        ga_cfg.clone(),
        s2_cfg.clone(),
    );
    assert_eq!(anfis_s2_a.best_genes.len(), 81);
    assert_eq!(anfis_s2_a.best_genes, anfis_s2_b.best_genes);
    assert_eq!(anfis_s2_a.best_fitness, anfis_s2_b.best_fitness);

    // Evolved Blocker genes build valid Ruspini steering/thrust ANFIS modules.
    let bs_len = AnfisSpec::blocker_steering().gene_count();
    let bs = SugenoAnfis::from_genes(AnfisSpec::blocker_steering(), &anfis_s2_a.best_genes[..bs_len])
        .unwrap();
    let bt = SugenoAnfis::from_genes(AnfisSpec::blocker_thrust(), &anfis_s2_a.best_genes[bs_len..])
        .unwrap();
    for mf in bs.membership_functions().iter().chain(bt.membership_functions().iter()) {
        let (mu, n) = mf.evaluate(0.2).unwrap();
        let sum: f64 = mu[..n].iter().sum();
        assert!((sum - 1.0).abs() < 1e-12);
    }

    let report = anfis_eval.evaluate_detailed(&anfis_s2_a.best_genes);
    // 2 tracks * 3 opponents * 2 swapped starts = 12 matches
    assert_eq!(report.matches_played, 12);
    assert!((report.total_fitness - anfis_s2_a.best_fitness).abs() < 1e-12);

    // GA-MLP Stage 2 uses identical evaluation count and matched 82-gene Blocker architecture.
    let mlp_s2 = evolve_stage2_mlp_blocker(
        eval_tracks,
        frozen_mlp_racer,
        vec_params,
        ga_cfg,
        s2_cfg,
    );
    assert_eq!(mlp_s2.best_genes.len(), MlpSpec::blocker().gene_count());
    assert_eq!(mlp_s2.total_evaluations, anfis_s2_a.total_evaluations);
}

#[test]
fn multi_seed_equal_budget_training_bundle_saves_and_reloads_anfis_and_mlp_checkpoints() {
    let tracks = generate_training_tracks();
    let eval_tracks = vec![tracks[0].clone(), tracks[3].clone()];

    let ga_cfg = GaConfig {
        population_size: 4,
        generations: 1,
        seed: 1,
        ..GaConfig::default()
    };
    let cfg = TrainingConfig {
        stage1_ga: ga_cfg.clone(),
        stage2_ga: ga_cfg,
        stage1: Stage1Config {
            max_turns_per_track: 100,
            ..Stage1Config::default()
        },
        stage2: Stage2Config {
            max_turns_per_match: 100,
            ..Stage2Config::default()
        },
        seeds: vec![11, 22],
        models: ModelSelection::Both,
        ..TrainingConfig::default()
    };

    let bundle_a = run_training_suite(&eval_tracks, &cfg);
    let bundle_b = run_training_suite(&eval_tracks, &cfg);

    assert_eq!(bundle_a.anfis_runs.len(), 2);
    assert_eq!(bundle_a.mlp_runs.len(), 2);
    assert_eq!(bundle_a.tuned_vector_params, bundle_b.tuned_vector_params);

    for i in 0..2 {
        assert_eq!(
            bundle_a.anfis_runs[i].checkpoint,
            bundle_b.anfis_runs[i].checkpoint
        );
        assert_eq!(bundle_a.mlp_runs[i].checkpoint, bundle_b.mlp_runs[i].checkpoint);

        // Equal Stage 1 and Stage 2 evaluation budgets across GA-ANFIS and GA-MLP.
        assert_eq!(
            bundle_a.anfis_runs[i].stage1_evaluations,
            bundle_a.mlp_runs[i].stage1_evaluations
        );
        assert_eq!(
            bundle_a.anfis_runs[i].stage2_evaluations,
            bundle_a.mlp_runs[i].stage2_evaluations
        );
        assert_eq!(bundle_a.anfis_runs[i].checkpoint.racer_genes.len(), 110);
        assert_eq!(
            bundle_a.anfis_runs[i]
                .checkpoint
                .blocker_genes
                .as_ref()
                .unwrap()
                .len(),
            81
        );
        assert_eq!(
            bundle_a.mlp_runs[i].checkpoint.racer_genes.len(),
            MlpSpec::racer().gene_count()
        );
        assert_eq!(
            bundle_a.mlp_runs[i]
                .checkpoint
                .blocker_genes
                .as_ref()
                .unwrap()
                .len(),
            MlpSpec::blocker().gene_count()
        );
    }

    let mut out_dir = std::env::temp_dir();
    out_dir.push(format!("ga_anfis_bundle_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);
    bundle_a.save_to_dir(&out_dir).unwrap();

    let loaded_vec = load_vector_params_json(out_dir.join("vector_params.json")).unwrap();
    assert_eq!(loaded_vec, bundle_a.tuned_vector_params);

    let best_anfis = WeightCheckpoint::load_from_path(out_dir.join("ga-anfis/best.json")).unwrap();
    assert_eq!(best_anfis.model, "ga-anfis");
    assert_eq!(best_anfis.stage, "stage2");
    let anfis_ctrl = AnfisController::from_genes(
        &best_anfis.racer_genes,
        best_anfis.blocker_genes.as_deref().unwrap(),
    )
    .unwrap();
    assert!(anfis_ctrl.blocker.is_some());

    let best_mlp = WeightCheckpoint::load_from_path(out_dir.join("ga-mlp/best.json")).unwrap();
    assert_eq!(best_mlp.model, "ga-mlp");
    assert_eq!(best_mlp.stage, "stage2");
    let mlp_ctrl = MlpController::from_genes(
        &best_mlp.racer_genes,
        best_mlp.blocker_genes.as_deref().unwrap(),
    )
    .unwrap();
    assert!(mlp_ctrl.blocker.is_some());

    for seed in [11_u64, 22_u64] {
        let a_seed =
            WeightCheckpoint::load_from_path(out_dir.join(format!("ga-anfis/seed_{seed}.json")))
                .unwrap();
        let m_seed =
            WeightCheckpoint::load_from_path(out_dir.join(format!("ga-mlp/seed_{seed}.json")))
                .unwrap();
        assert_eq!(a_seed.seed, seed);
        assert_eq!(m_seed.seed, seed);
    }
    assert!(out_dir.join("manifest.json").exists());

    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn stage2_swapped_starts_cancel_curved_track_bias_and_reward_opponent_delay() {
    let curved_track = Track::new(
        vec![
            Vec2::new(2000.0, 4500.0),
            Vec2::new(7500.0, 4500.0),
            Vec2::new(7500.0, 8200.0),
        ],
        1,
    );
    let cfg = Stage2Config {
        max_turns_per_match: 120,
        ..Stage2Config::default()
    };

    let normal = evaluate_2v2_match(
        &curved_track,
        false,
        &StraightRacer,
        &YieldingBlocker,
        &StraightRacer,
        &YieldingBlocker,
        OpponentKind::DualRacers,
        0,
        &cfg,
    );
    let swapped = evaluate_2v2_match(
        &curved_track,
        true,
        &StraightRacer,
        &YieldingBlocker,
        &StraightRacer,
        &YieldingBlocker,
        OpponentKind::DualRacers,
        0,
        &cfg,
    );
    let avg_net_lead = 0.5 * (normal.net_progress_lead + swapped.net_progress_lead);
    assert!(
        avg_net_lead.abs() < 1e-6,
        "swapped starts must cancel curved-track start bias: normal={}, swapped={}",
        normal.net_progress_lead,
        swapped.net_progress_lead
    );

    // Opponent delay shaping: holding the opponent further back (even on a win) yields better
    // (lower) fitness than letting the opponent advance further.
    let fast_opp = evaluate_2v2_match(
        &curved_track,
        false,
        &StraightRacer,
        &YieldingBlocker,
        &StraightRacer,
        &YieldingBlocker,
        OpponentKind::DualRacers,
        0,
        &cfg,
    );
    let delayed_opp = evaluate_2v2_match(
        &curved_track,
        false,
        &StraightRacer,
        &YieldingBlocker,
        &YieldingBlocker,
        &YieldingBlocker,
        OpponentKind::DualRacers,
        0,
        &cfg,
    );
    assert!(delayed_opp.opponent_delay_score > fast_opp.opponent_delay_score);
    assert!(delayed_opp.fitness < fast_opp.fitness);
}

#[test]
fn cli_binary_runs_seeded_equal_budget_training_and_writes_checkpoints() {
    let mut out_dir = std::env::temp_dir();
    out_dir.push(format!("ga_anfis_cli_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);

    let bin = env!("CARGO_BIN_EXE_ga");
    let output = std::process::Command::new(bin)
        .args([
            "--pop",
            "2",
            "--gens",
            "1",
            "--seeds",
            "2",
            "--tracks",
            "1",
            "--max-turns",
            "60",
            "--out-dir",
        ])
        .arg(&out_dir)
        .output()
        .expect("failed to execute ga binary");

    assert!(
        output.status.success(),
        "ga CLI exited with {}: stderr={}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("[ga-anfis seed=1 stage1]"));
    assert!(stdout.contains("[ga-anfis seed=1 stage2]"));
    assert!(stdout.contains("[ga-mlp   seed=2 stage2]"));

    let anfis_best = WeightCheckpoint::load_from_path(out_dir.join("ga-anfis/best.json")).unwrap();
    let mlp_best = WeightCheckpoint::load_from_path(out_dir.join("ga-mlp/best.json")).unwrap();
    let _vec_params = load_vector_params_json(out_dir.join("vector_params.json")).unwrap();
    assert_eq!(anfis_best.evaluations, mlp_best.evaluations);
    assert!(out_dir.join("ga-anfis/seed_1.json").exists());
    assert!(out_dir.join("ga-anfis/seed_2.json").exists());
    assert!(out_dir.join("ga-mlp/seed_1.json").exists());
    assert!(out_dir.join("ga-mlp/seed_2.json").exists());
    assert!(out_dir.join("manifest.json").exists());

    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn incremental_training_saves_seed1_before_seed2_starts() {
    let mut out_dir = std::env::temp_dir();
    out_dir.push(format!("ga_anfis_inc_save_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);

    let tracks = vec![generate_training_tracks()[0].clone()];
    let ga_cfg = GaConfig {
        population_size: 2,
        generations: 1,
        seed: 1,
        ..GaConfig::default()
    };
    let cfg = TrainingConfig {
        stage1_ga: ga_cfg.clone(),
        stage2_ga: ga_cfg,
        stage1: Stage1Config {
            max_turns_per_track: 50,
            ..Stage1Config::default()
        },
        stage2: Stage2Config {
            max_turns_per_match: 50,
            ..Stage2Config::default()
        },
        seeds: vec![1, 2],
        models: ModelSelection::AnfisOnly,
        ..TrainingConfig::default()
    };

    let mut saw_seed1_saved_before_seed2 = false;
    let mut progress_count = 0usize;
    let bundle = ga::run_training_suite_to_dir(&tracks, &cfg, &out_dir, |p| {
        progress_count += 1;
        if p.seed == 2
            && p.stage == "stage1"
            && out_dir.join("ga-anfis/seed_1.json").exists()
            && out_dir.join("vector_params.json").exists()
        {
            saw_seed1_saved_before_seed2 = true;
        }
    })
    .unwrap();

    assert!(saw_seed1_saved_before_seed2);
    assert_eq!(progress_count, 8); // 2 seeds * 2 stages * (gen 0 + gen 1)
    assert_eq!(bundle.anfis_runs.len(), 2);
    assert!(out_dir.join("ga-anfis/seed_2.json").exists());
    assert!(out_dir.join("ga-anfis/best.json").exists());
    assert!(out_dir.join("convergence_history.csv").exists());
    assert!(out_dir.join("manifest.json").exists());

    let hist_csv = std::fs::read_to_string(out_dir.join("convergence_history.csv")).unwrap();
    let lines: Vec<&str> = hist_csv.lines().collect();
    assert_eq!(
        lines[0],
        "model,seed,stage,generation,evaluations,best_fitness,mean_fitness,worst_fitness"
    );
    // 2 seeds * 2 stages * (gen 0 + gen 1) = 8 data rows
    assert_eq!(lines.len(), 9);

    // Resume from best.json via CLI (--resume): starts at least as strong and outputs valid checkpoint.
    let resumed_dir = out_dir.join("resumed");
    let bin = env!("CARGO_BIN_EXE_ga");
    let prev_best = WeightCheckpoint::load_from_path(out_dir.join("ga-anfis/best.json")).unwrap();
    let resume_out = std::process::Command::new(bin)
        .args([
            "--pop",
            "2",
            "--gens",
            "1",
            "--seeds",
            "99",
            "--tracks",
            "1",
            "--max-turns",
            "50",
            "--resume",
        ])
        .arg(out_dir.join("ga-anfis/best.json"))
        .arg("--out-dir")
        .arg(&resumed_dir)
        .output()
        .expect("run ga --resume");
    assert!(
        resume_out.status.success(),
        "ga --resume failed: {}",
        String::from_utf8_lossy(&resume_out.stderr)
    );
    let resumed_s1 = WeightCheckpoint::load_from_path(resumed_dir.join("ga-anfis/stage1_seed_99.json")).unwrap();
    let prev_s1 = WeightCheckpoint::load_from_path(out_dir.join(format!("ga-anfis/stage1_seed_{}.json", prev_best.seed))).unwrap();
    assert!(resumed_s1.fitness <= prev_s1.fitness + 1e-6);
    assert!(resumed_dir.join("ga-anfis/best.json").exists());
    assert!(resumed_dir.join("convergence_history.csv").exists());

    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn fuzzy_priors_decode_cleanly_and_turn_sharply_at_large_angles() {
    let racer_genes = ga::racer_fuzzy_prior_genes();
    let blocker_genes = ga::blocker_fuzzy_prior_genes();
    assert_eq!(racer_genes.len(), controller::RoleAnfis::RACER_GENE_COUNT);
    assert_eq!(blocker_genes.len(), controller::RoleAnfis::BLOCKER_GENE_COUNT);

    let ctrl = controller::AnfisController::from_genes(&racer_genes, &blocker_genes).unwrap();
    let track = sim::Track::new(
        vec![
            sim::Vec2::new(6503.0, 5791.0),
            sim::Vec2::new(4501.0, 5984.0),
            sim::Vec2::new(13517.0, 1974.0),
        ],
        3,
    );
    let mut pod = sim::PodState::new(0, 0, sim::Vec2::new(6098.0, 6189.0), 1);
    pod.vel = sim::Vec2::new(275.0, -273.0);
    pod.angle_deg = 315.3;
    pod.has_oriented = true;
    let sim_state = sim::SimState::from_pods(track, vec![pod], sim::MatchConfig::default());

    let obs = controller::PodObservation::new(&sim_state, 0, controller::Role::Racer);
    let u = controller::Controller::control_continuous(&ctrl, &obs);
    assert!(u.delta_angle_deg <= -17.5, "must turn sharply left at -127 deg, got {}", u.delta_angle_deg);
    assert!(u.thrust <= 5, "must cut thrust when facing away at -127 deg, got {}", u.thrust);

    // Partial warm-start population injects ~18% (1 exact + perturbed repaired variants) leaving ~80% random.
    let racer_pop = ga::racer_fuzzy_prior_population(100, 1);
    let blocker_pop = ga::blocker_fuzzy_prior_population(100, 2);
    assert_eq!(racer_pop.len(), 18);
    assert_eq!(blocker_pop.len(), 18);
    assert_eq!(racer_pop[0], racer_genes);
    assert_ne!(racer_pop[1], racer_genes);
    for r in &racer_pop {
        assert!(controller::AnfisController::from_racer_genes(r).is_ok());
    }
    for b in &blocker_pop {
        assert!(controller::AnfisController::from_genes(&racer_genes, b).is_ok());
    }
}

#[test]
fn cli_supports_tight_hairpins_and_blind_lap1_flags() {
    let mut out_dir = std::env::temp_dir();
    out_dir.push(format!("ga_anfis_curriculum_cli_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);

    let bin = env!("CARGO_BIN_EXE_ga");
    let output = std::process::Command::new(bin)
        .args([
            "--model",
            "anfis",
            "--fuzzy-prior",
            "--tight-hairpins",
            "--blind-lap1",
            "--stage1-pop",
            "4",
            "--stage1-gens",
            "1",
            "--stage2-pop",
            "2",
            "--stage2-gens",
            "0",
            "--seeds",
            "1",
            "--max-turns",
            "40",
            "--out-dir",
        ])
        .arg(&out_dir)
        .output()
        .expect("run ga with --tight-hairpins --blind-lap1");
    assert!(
        output.status.success(),
        "cli failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("tracks=16"));
    assert!(stdout.contains("hairpins=true"));
    assert!(stdout.contains("blind_lap1=true"));
    assert!(stdout.contains("prior=true"));
    assert!(out_dir.join("ga-anfis/stage1_seed_1.json").exists());

    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn hall_of_fame_preserves_early_milestone_and_slides_recent_window() {
    let params = baselines::VectorHeuristicParams::default();
    let mut hof = ga::HallOfFame::new(3);
    for i in 1..=5 {
        let ctrl = baselines::VectorHeuristicController::new(params);
        hof.push(ga::OpponentEntry::new(
            OpponentKind::TunedVectorBaseline,
            format!("champ_{i}"),
            ctrl,
            ctrl,
        ));
    }
    let entries = hof.entries();
    let labels: Vec<&str> = entries.iter().map(|e| e.label.as_str()).collect();
    assert_eq!(labels, vec!["champ_1", "champ_4", "champ_5"]);
}

#[test]
fn cli_supports_cmaes_dynamic_tracks_and_hof_flags() {
    let mut out_dir = std::env::temp_dir();
    out_dir.push(format!("ga_anfis_cmaes_hof_cli_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);

    let bin = env!("CARGO_BIN_EXE_ga");
    let output = std::process::Command::new(bin)
        .args([
            "--optimizer",
            "cmaes",
            "--max-evals",
            "8",
            "--model",
            "anfis",
            "--fuzzy-prior",
            "--dynamic-tracks",
            "--rotate-every",
            "1",
            "--hof",
            "--tracks",
            "2",
            "--seeds",
            "1",
            "--max-turns",
            "30",
            "--out-dir",
        ])
        .arg(&out_dir)
        .output()
        .expect("run ga with --optimizer cmaes --dynamic-tracks --hof");
    assert!(
        output.status.success(),
        "cli failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("CmaEs"));
    assert!(stdout.contains("dyn=true"));
    assert!(stdout.contains("hof=true"));
    assert!(stdout.contains("8 evals"));
    let ckpt = WeightCheckpoint::load_from_path(out_dir.join("ga-anfis/best.json")).unwrap();
    assert!(ckpt.fitness.is_finite());

    let _ = std::fs::remove_dir_all(&out_dir);
}

#[test]
fn bilevel_value_anfis_evolves_82_genes_with_crn_rotation_and_saves_json() {
    let val_tracks: Vec<Track> = generate_training_tracks().into_iter().take(1).collect();
    let racer_genes = ga::racer_fuzzy_prior_genes();
    let blocker_genes = ga::blocker_fuzzy_prior_genes();
    let cfg = ga::BilevelConfig {
        horizon: 5,
        rollout_budget: 8,
        max_turns_per_match: 20,
        match_config: sim::MatchConfig::legend_2v2(),
        optimizer: ga::OptimizerKind::CmaEs,
        max_evaluations: 24,
        seed: 7,
        dynamic_tracks: true,
        crn_rotate_every: 1,
        dynamic_batch_size: 1,
    };
    let mut progress_calls = 0usize;
    let res = ga::evolve_bilevel_value_anfis_with_progress(
        val_tracks,
        &racer_genes,
        &blocker_genes,
        VectorHeuristicParams::default(),
        cfg,
        Stage2Config::default(),
        |_, _| {
            progress_calls += 1;
        },
    )
    .expect("bilevel evolution succeeds");

    assert_eq!(res.best_genes.len(), rhea::ValueAnfis::GENE_COUNT);
    assert_eq!(rhea::ValueAnfis::GENE_COUNT, 82);
    assert!(res.best_fitness.is_finite());
    assert!(res.total_evaluations >= 1 && res.total_evaluations <= 24);
    assert!(progress_calls >= 2);
    assert!(rhea::ValueAnfis::from_genes(&res.best_genes).is_ok());

    let mut out_path = std::env::temp_dir();
    out_path.push(format!("ga_bilevel_value_{}.json", std::process::id()));
    ga::save_value_genes_json(
        &res.best_genes,
        7,
        res.total_evaluations,
        res.best_fitness,
        &out_path,
    )
    .expect("save value_best.json");
    let raw = std::fs::read_to_string(&out_path).expect("read value json");
    assert!(raw.contains("\"model\": \"rhea-value-anfis\""));
    assert!(raw.contains("\"value_genes\""));
    let _ = std::fs::remove_file(&out_path);
}

#[test]
fn cli_supports_bilevel_and_legend_flags() {
    let mut out_dir = std::env::temp_dir();
    out_dir.push(format!("ga_bilevel_cli_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&out_dir);

    let bin = env!("CARGO_BIN_EXE_ga");
    let output = std::process::Command::new(bin)
        .args([
            "--optimizer",
            "cmaes",
            "--max-evals",
            "4",
            "--model",
            "anfis",
            "--tracks",
            "1",
            "--seeds",
            "1",
            "--max-turns",
            "15",
            "--bilevel",
            "--bilevel-rollouts",
            "6",
            "--bilevel-evals",
            "6",
            "--legend",
            "--out-dir",
        ])
        .arg(&out_dir)
        .output()
        .expect("run ga with --bilevel --legend");
    assert!(
        output.status.success(),
        "cli failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("bilevel=true"));
    assert!(stdout.contains("legend=true"));
    let val_path = out_dir.join("ga-anfis/value_best.json");
    assert!(val_path.exists(), "expected {}", val_path.display());

    let _ = std::fs::remove_dir_all(&out_dir);
}
