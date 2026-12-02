use std::fs;
use std::process::Command;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use controller::{
    AnfisController, BlockerFeatures, Controller, PodObservation, RacerFeatures, Role, RoleAnfis,
};
use baselines::{MlpSpec, VectorHeuristicController, VectorHeuristicParams};
use experiments::{
    export_interpretability_csvs, evaluate_noise_stress_suite, evaluate_unseen_suite,
    evaluate_unseen_tracks, evaluate_win_rate_matrix, perturb_blocker_features,
    perturb_racer_features, run_experiment_suite, ExperimentSuiteConfig, ExperimentWeights,
    GaussianRng, NoiseStressConfig, NoisyVectorController, UnseenBenchmarkConfig,
};
use ga::{save_vector_params_json, Stage1Config, Stage2Config, WeightCheckpoint};
use sim::{
    generate_training_tracks, generate_unseen_tracks, MatchConfig, PodState, SimState, Track, Vec2,
};

fn temp_dir(tag: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock after epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!("ga_anfis_exp_{tag}_{nanos}"));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn fixture_anfis_genes() -> (Vec<f64>, Vec<f64>) {
    // 6 MF genes + 39 free steering consequents + 11 thrust MF genes + 54 thrust consequents.
    let mut racer = vec![0.5; RoleAnfis::RACER_GENE_COUNT];
    // For i0 == 0 (theta_cp1 < 0), triples 0..9 (27 consequents): steer left (-36 deg -> gene 0.0).
    for g in &mut racer[6..6 + 27] {
        *g = 0.0;
    }
    // For i0 == 1 (aligned), i1 == 0 (v_perp < 0, drifting left of cp1 line), triples 9..12 (9 consequents):
    // steer right (+36 deg -> gene 1.0) to cancel drift!
    for g in &mut racer[6 + 27..6 + 36] {
        *g = 1.0;
    }
    // Thrust consequents (last 54 genes = i0(3) * i1(3) * i2(3) * i3(2)):
    // slow down when |theta_cp1| is large (i0 == 1 or i0 == 2) so the pod does not orbit checkpoints.
    let thrust_cons = &mut racer[45 + 11..];
    for (idx, g) in thrust_cons.iter_mut().enumerate() {
        let i0 = idx / 18;
        *g = match i0 {
            0 => 1.0,
            1 => 0.4,
            _ => 0.0,
        };
    }
    let blocker = vec![0.5; RoleAnfis::BLOCKER_GENE_COUNT];
    (racer, blocker)
}

fn fixture_mlp_genes() -> (Vec<f64>, Vec<f64>) {
    let racer = vec![0.5; MlpSpec::racer().gene_count()];
    let blocker = vec![0.5; MlpSpec::blocker().gene_count()];
    (racer, blocker)
}

#[test]
fn loads_serialized_anfis_mlp_and_vector_weights_from_training_dir() {
    let dir = temp_dir("load_weights");
    let vector_params = VectorHeuristicParams::default();
    save_vector_params_json(&vector_params, dir.join("vector_params.json")).unwrap();

    let (ar, ab) = fixture_anfis_genes();
    let anfis_ckpt = WeightCheckpoint {
        model: "ga-anfis".to_string(),
        stage: "stage2".to_string(),
        seed: 1,
        generation: 5,
        evaluations: 100,
        fitness: 123.4,
        racer_genes: ar.clone(),
        blocker_genes: Some(ab.clone()),
    };
    anfis_ckpt
        .save_to_path(dir.join("ga-anfis").join("best.json"))
        .unwrap();

    let (mr, mb) = fixture_mlp_genes();
    for seed in [1u64, 2, 3, 4, 5] {
        let mlp_ckpt = WeightCheckpoint {
            model: "ga-mlp".to_string(),
            stage: "stage2".to_string(),
            seed,
            generation: 5,
            evaluations: 100,
            fitness: 150.0 + seed as f64,
            racer_genes: mr.clone(),
            blocker_genes: Some(mb.clone()),
        };
        mlp_ckpt
            .save_to_path(dir.join("ga-mlp").join(format!("seed_{seed}.json")))
            .unwrap();
    }

    let loaded = ExperimentWeights::load_from_dir(&dir).expect("load weights dir");
    assert_eq!(loaded.vector_params, vector_params);
    assert_eq!(loaded.mlp_runs.len(), 5);
    assert_eq!(
        loaded.anfis,
        AnfisController::from_genes(&ar, &ab).unwrap()
    );

    let track = &generate_training_tracks()[0];
    let state = SimState::new_solo(track.clone(), Default::default());
    let obs = PodObservation::new(&state, 0, Role::Racer);
    let cmd = loaded.anfis.decide(&obs);
    assert!(matches!(cmd.action, sim::Action::Thrust(_) | sim::Action::Boost));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn unseen_track_benchmark_evaluates_20_plus_tracks_deterministically() {
    let (ar, ab) = fixture_anfis_genes();
    let (mr, mb) = fixture_mlp_genes();
    let anfis_ckpt = WeightCheckpoint {
        model: "ga-anfis".to_string(),
        stage: "stage2".to_string(),
        seed: 1,
        generation: 1,
        evaluations: 1,
        fitness: 100.0,
        racer_genes: ar,
        blocker_genes: Some(ab),
    };
    let mlp_ckpts = vec![1u64, 2]
        .into_iter()
        .map(|seed| WeightCheckpoint {
            model: "ga-mlp".to_string(),
            stage: "stage2".to_string(),
            seed,
            generation: 1,
            evaluations: 1,
            fitness: 200.0,
            racer_genes: mr.clone(),
            blocker_genes: Some(mb.clone()),
        })
        .collect();
    let weights =
        ExperimentWeights::from_checkpoints(anfis_ckpt, mlp_ckpts, VectorHeuristicParams::default())
            .unwrap();

    let unseen = generate_unseen_tracks(UnseenBenchmarkConfig::default().track_count);
    assert!(unseen.len() >= 20);

    let s1_cfg = Stage1Config::default();
    let report1 = evaluate_unseen_suite(&weights, &unseen, &s1_cfg);
    let report2 = evaluate_unseen_suite(&weights, &unseen, &s1_cfg);
    assert_eq!(report1, report2);
    assert_eq!(report1.tracks_total, unseen.len());
    assert!(report1.anfis.completion_rate > 0.5);
    assert!(report1.anfis.completed_turns.is_some());
    assert!(report1.vector_heuristic.completion_rate > 0.5);
    assert_eq!(report1.mlp_per_seed.len(), 2);

    let solo = evaluate_unseen_tracks("anfis-smoke", &weights.anfis, &unseen[..4], &s1_cfg);
    assert_eq!(solo.tracks_total, 4);
    assert_eq!(solo.track_results.len(), 4);

    let csv = report1.to_csv_string();
    assert!(csv.starts_with("model,tracks_total,completed_tracks,completion_rate,"));
}

#[test]
fn sensor_noise_clamps_perturbed_features_matches_at_zero_and_aggregates_mean_std() {
    let mut rng = GaussianRng::new(42);
    let extreme_rf = RacerFeatures {
        theta_cp1_norm: 0.99,
        v_perp_norm: -0.99,
        theta_next_norm: 0.5,
        d_cp1_norm: 0.01,
        speed_norm: 0.99,
    };
    let extreme_bf = BlockerFeatures {
        theta_int_norm: -0.99,
        v_perp_rel_norm: 0.99,
        theta_opp_cp_norm: -0.5,
        d_int_norm: 0.01,
        v_parallel_rel_norm: 0.99,
    };

    for _ in 0..200 {
        let rf = perturb_racer_features(extreme_rf, 5.0, &mut rng);
        assert!((-1.0..=1.0).contains(&rf.theta_cp1_norm));
        assert!((-1.0..=1.0).contains(&rf.v_perp_norm));
        assert!((-1.0..=1.0).contains(&rf.theta_next_norm));
        assert!((0.0..=1.0).contains(&rf.d_cp1_norm));
        assert!((0.0..=1.0).contains(&rf.speed_norm));

        let bf = perturb_blocker_features(extreme_bf, 5.0, &mut rng);
        assert!((-1.0..=1.0).contains(&bf.theta_int_norm));
        assert!((-1.0..=1.0).contains(&bf.v_perp_rel_norm));
        assert!((-1.0..=1.0).contains(&bf.theta_opp_cp_norm));
        assert!((0.0..=1.0).contains(&bf.d_int_norm));
        assert!((-1.0..=1.0).contains(&bf.v_parallel_rel_norm));
    }

    let (ar, ab) = fixture_anfis_genes();
    let (mr, mb) = fixture_mlp_genes();
    let anfis_ckpt = WeightCheckpoint {
        model: "ga-anfis".to_string(),
        stage: "stage2".to_string(),
        seed: 1,
        generation: 1,
        evaluations: 1,
        fitness: 100.0,
        racer_genes: ar,
        blocker_genes: Some(ab),
    };
    let mlp_ckpts = vec![WeightCheckpoint {
        model: "ga-mlp".to_string(),
        stage: "stage2".to_string(),
        seed: 1,
        generation: 1,
        evaluations: 1,
        fitness: 200.0,
        racer_genes: mr,
        blocker_genes: Some(mb),
    }];
    let weights =
        ExperimentWeights::from_checkpoints(anfis_ckpt, mlp_ckpts, VectorHeuristicParams::default())
            .unwrap();

    let tracks = generate_unseen_tracks(4);
    let unseen_ref = evaluate_unseen_suite(&weights, &tracks, &Stage1Config::default());
    let noise_cfg = NoiseStressConfig {
        noise_levels: vec![0.0, 0.02, 0.05, 0.10],
        noise_seeds: vec![101, 102, 103],
        stage1: Stage1Config::default(),
    };
    let noise_report = evaluate_noise_stress_suite(&weights, &tracks, &noise_cfg);

    let anfis_zero = noise_report
        .results
        .iter()
        .find(|r| r.model_name == "ga-anfis" && (r.noise_level - 0.0).abs() < 1e-12)
        .expect("ga-anfis 0% noise row");
    assert!((anfis_zero.completion_rate.mean - unseen_ref.anfis.completion_rate).abs() < 1e-12);
    assert!(anfis_zero.completion_rate.std.abs() < 1e-12);
    assert!((anfis_zero.fitness_score.mean - unseen_ref.anfis.fitness_score.mean).abs() < 1e-9);
    assert!(anfis_zero.fitness_score.std.abs() < 1e-9);

    let anfis_ten = noise_report
        .results
        .iter()
        .find(|r| r.model_name == "ga-anfis" && (r.noise_level - 0.10).abs() < 1e-12)
        .expect("ga-anfis 10% noise row");
    assert_eq!(anfis_ten.seed_count, 3);
    assert!(anfis_ten.fitness_score.mean.is_finite());
    assert!(anfis_ten.fitness_score.std >= 0.0);

    let csv = noise_report.to_csv_string();
    assert!(csv.starts_with("model,noise_level,seed_count,completion_rate_mean,"));
}

#[test]
fn noisy_vector_controller_supports_blocker_and_is_continuous_at_zero_sigma() {
    let params = VectorHeuristicParams::default();
    let base_ctrl = VectorHeuristicController::new(params);

    // 1. Racer continuity at sigma == 0.0 vs tiny positive sigma even when d_cp1 > D_MAX (6000).
    let track = Track::new(
        vec![
            Vec2::new(2000.0, 4500.0),
            Vec2::new(12000.0, 4500.0),
            Vec2::new(12000.0, 1500.0),
        ],
        3,
    );
    let mut racer_pod = PodState::new(0, 0, Vec2::new(2000.0, 4500.0), 1);
    racer_pod.has_oriented = true;
    racer_pod.angle_deg = 0.0;
    racer_pod.vel = Vec2::new(0.0, 300.0);

    let mut blocker_pod = PodState::new(1, 0, Vec2::new(2000.0, 4500.0), 1);
    blocker_pod.has_oriented = true;
    blocker_pod.angle_deg = 0.0;

    // Opponent is straight down (+90 deg) from blocker, perpendicular to cp1 (0 deg).
    let mut opp_pod = PodState::new(0, 1, Vec2::new(2000.0, 7500.0), 1);
    opp_pod.has_oriented = true;
    opp_pod.angle_deg = 90.0;
    opp_pod.vel = Vec2::new(0.0, 100.0);

    let sim = SimState::from_pods(
        track,
        vec![racer_pod, blocker_pod, opp_pod],
        MatchConfig::default(),
    );

    let racer_obs = PodObservation::new(&sim, 0, Role::Racer);
    let racer_zero = NoisyVectorController::new(params, 0.0, 101).control_continuous(&racer_obs);
    let racer_eps = NoisyVectorController::new(params, 1e-12, 101).control_continuous(&racer_obs);
    assert!(
        (racer_zero.delta_angle_deg - racer_eps.delta_angle_deg).abs() < 1e-9,
        "Racer 0% vs eps discontinuity: zero={racer_zero:?}, eps={racer_eps:?}"
    );
    assert_eq!(racer_zero.thrust, racer_eps.thrust);

    // 2. Blocker support at sigma == 0.0, continuity at sigma -> 0+, and genuine Blocker control at sigma > 0.
    let blocker_obs = PodObservation::new(&sim, 1, Role::Blocker);
    let expected_blocker = base_ctrl.control_continuous(&blocker_obs);
    assert!(expected_blocker.delta_angle_deg > 17.0);

    let blocker_zero = NoisyVectorController::new(params, 0.0, 101).control_continuous(&blocker_obs);
    assert!(
        (blocker_zero.delta_angle_deg - expected_blocker.delta_angle_deg).abs() < 1e-9,
        "Blocker at sigma=0 should match base blocker_control"
    );
    assert_eq!(blocker_zero.thrust, expected_blocker.thrust);

    let blocker_eps = NoisyVectorController::new(params, 1e-12, 101).control_continuous(&blocker_obs);
    assert!(
        (blocker_zero.delta_angle_deg - blocker_eps.delta_angle_deg).abs() < 1e-9,
        "Blocker 0% vs eps discontinuity: zero={blocker_zero:?}, eps={blocker_eps:?}"
    );
    assert_eq!(blocker_zero.thrust, blocker_eps.thrust);

    let blocker_noisy_a =
        NoisyVectorController::new(params, 0.10, 101).control_continuous(&blocker_obs);
    let blocker_noisy_b =
        NoisyVectorController::new(params, 0.10, 202).control_continuous(&blocker_obs);
    // Must steer toward opponent (+18 deg), NOT toward cp1 (~0 deg)!
    assert!(
        blocker_noisy_a.delta_angle_deg > 10.0 && blocker_noisy_b.delta_angle_deg > 10.0,
        "Blocker with sigma > 0 must track opponent intercept, got a={blocker_noisy_a:?}, b={blocker_noisy_b:?}"
    );
}

#[test]
fn swapped_start_2v2_win_rate_matrix_evaluates_all_pairs_and_families() {
    let (ar, ab) = fixture_anfis_genes();
    let (mr, mb) = fixture_mlp_genes();
    let anfis_ckpt = WeightCheckpoint {
        model: "ga-anfis".to_string(),
        stage: "stage2".to_string(),
        seed: 1,
        generation: 1,
        evaluations: 1,
        fitness: 100.0,
        racer_genes: ar,
        blocker_genes: Some(ab),
    };
    let mlp_ckpts = (1..=5)
        .map(|seed| WeightCheckpoint {
            model: "ga-mlp".to_string(),
            stage: "stage2".to_string(),
            seed,
            generation: 1,
            evaluations: 1,
            fitness: 200.0 + seed as f64,
            racer_genes: mr.clone(),
            blocker_genes: Some(mb.clone()),
        })
        .collect();
    let weights =
        ExperimentWeights::from_checkpoints(anfis_ckpt, mlp_ckpts, VectorHeuristicParams::default())
            .unwrap();

    let tracks = generate_unseen_tracks(2);
    let s2_cfg = Stage2Config {
        max_turns_per_match: 150,
        ..Stage2Config::default()
    };
    let matrix = evaluate_win_rate_matrix(&weights, &tracks, &s2_cfg);

    assert_eq!(matrix.contestants.len(), 7);
    assert_eq!(matrix.cells.len(), 7);
    for (i, row) in matrix.cells.iter().enumerate() {
        assert_eq!(row.len(), 7);
        assert!(row[i].is_none());
        for (j, cell) in row.iter().enumerate() {
            if i != j {
                let rec = cell.as_ref().expect("off-diagonal matchup");
                assert_eq!(rec.matches, 2 * tracks.len());
                assert_eq!(rec.wins + rec.draws + rec.losses, rec.matches);
                assert!((0.0..=1.0).contains(&rec.win_rate));
                assert!((0.0..=1.0).contains(&rec.points_rate));
            }
        }
    }

    let families = matrix.family_summary();
    assert!(families
        .iter()
        .any(|f| f.row_family == "ga-anfis" && f.col_family == "vector-heuristic"));
    assert!(families
        .iter()
        .any(|f| f.row_family == "ga-anfis" && f.col_family == "ga-mlp"));

    let long_csv = matrix.to_csv_string();
    assert!(long_csv.starts_with("row_model,col_model,matches,wins,draws,losses,"));
    let square_csv = matrix.to_square_csv_string();
    assert!(square_csv.starts_with("model,ga-anfis,vector-heuristic,ga-mlp-seed-1"));
}

#[test]
fn csv_exporter_writes_headered_3d_surface_slices_and_ruspini_mfs() {
    let dir = temp_dir("csv_export");
    let (ar, ab) = fixture_anfis_genes();
    let anfis = AnfisController::from_genes(&ar, &ab).unwrap();

    let manifest = export_interpretability_csvs(&anfis, &dir, 11, 21).expect("export CSVs");
    assert!(manifest.membership_functions_path.is_file());
    assert_eq!(manifest.surface_paths.len(), 8);

    let mf_csv = fs::read_to_string(&manifest.membership_functions_path).unwrap();
    let mf_lines: Vec<&str> = mf_csv.lines().collect();
    assert_eq!(
        mf_lines[0],
        "module,axis,axis_name,mf_kind,term_count,x,mu0,mu1,mu2,mu_sum"
    );
    // 4 + 4 + 4 + 3 = 15 axes across all 4 modules, 21 sample points each.
    assert_eq!(mf_lines.len(), 1 + 15 * 21);
    for line in &mf_lines[1..] {
        let cols: Vec<&str> = line.split(',').collect();
        assert_eq!(cols.len(), 10);
        let mu_sum: f64 = cols[9].parse().unwrap();
        assert!((mu_sum - 1.0).abs() < 1e-9);
    }

    let steering_slice = manifest
        .surface_paths
        .iter()
        .find(|p| p.file_name().unwrap().to_str().unwrap().contains("racer_steering_theta_cp1"))
        .expect("racer steering surface file");
    let s_csv = fs::read_to_string(steering_slice).unwrap();
    let s_lines: Vec<&str> = s_csv.lines().collect();
    assert_eq!(s_lines[0], "theta_cp1_norm,v_perp_norm,raw_output,clamped_output");
    assert_eq!(s_lines.len(), 1 + 11 * 11);

    // Grid is 11x11 over [-1, 1]x[-1, 1], so center point (0.0, 0.0) is at row index 5*11 + 5 = 60.
    let center_cols: Vec<f64> = s_lines[1 + 60]
        .split(',')
        .map(|s| s.parse::<f64>().unwrap())
        .collect();
    assert!(center_cols[0].abs() < 1e-9);
    assert!(center_cols[1].abs() < 1e-9);
    assert!(center_cols[2].abs() < 1e-9);
    assert!(center_cols[3].abs() < 1e-9);

    // Opposite corners (-1, -1) and (+1, +1) must satisfy odd symmetry.
    let corner_neg: Vec<f64> = s_lines[1]
        .split(',')
        .map(|s| s.parse::<f64>().unwrap())
        .collect();
    let corner_pos: Vec<f64> = s_lines[121]
        .split(',')
        .map(|s| s.parse::<f64>().unwrap())
        .collect();
    assert!((corner_neg[2] + corner_pos[2]).abs() < 1e-9);

    for path in &manifest.surface_paths {
        let content = fs::read_to_string(path).unwrap();
        assert_eq!(content.lines().count(), 1 + 11 * 11);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn cli_runner_and_suite_load_checkpoints_and_write_all_reports_and_csvs() {
    let base_dir = temp_dir("cli_e2e");
    let weights_dir = base_dir.join("weights");
    let out_dir = base_dir.join("out");

    save_vector_params_json(
        &VectorHeuristicParams::default(),
        weights_dir.join("vector_params.json"),
    )
    .unwrap();
    let (ar, ab) = fixture_anfis_genes();
    WeightCheckpoint {
        model: "ga-anfis".to_string(),
        stage: "stage2".to_string(),
        seed: 1,
        generation: 1,
        evaluations: 1,
        fitness: 100.0,
        racer_genes: ar,
        blocker_genes: Some(ab),
    }
    .save_to_path(weights_dir.join("ga-anfis").join("best.json"))
    .unwrap();

    let (mr, mb) = fixture_mlp_genes();
    for seed in [1u64, 2] {
        WeightCheckpoint {
            model: "ga-mlp".to_string(),
            stage: "stage2".to_string(),
            seed,
            generation: 1,
            evaluations: 1,
            fitness: 200.0 + seed as f64,
            racer_genes: mr.clone(),
            blocker_genes: Some(mb.clone()),
        }
        .save_to_path(weights_dir.join("ga-mlp").join(format!("seed_{seed}.json")))
        .unwrap();
    }

    let weights = ExperimentWeights::load_from_dir(&weights_dir).unwrap();
    let suite_cfg = ExperimentSuiteConfig {
        unseen_tracks: 3,
        max_turns: 150,
        noise_levels: vec![0.0, 0.05],
        noise_seeds: vec![101, 102],
        surface_grid_steps: 5,
        mf_sample_points: 11,
    };
    let report = run_experiment_suite(&weights, &suite_cfg, out_dir.join("api")).unwrap();
    assert_eq!(report.unseen.tracks_total, 3);
    assert!(out_dir.join("api").join("unseen_tracks.csv").is_file());
    assert!(out_dir.join("api").join("sensor_noise.csv").is_file());
    assert!(out_dir.join("api").join("win_rate_matrix.csv").is_file());
    assert!(out_dir.join("api").join("win_rate_square.csv").is_file());
    assert!(out_dir.join("api").join("membership_functions.csv").is_file());

    let cli_out = out_dir.join("cli");
    let output = Command::new(env!("CARGO_BIN_EXE_experiments"))
        .arg("--weights-dir")
        .arg(&weights_dir)
        .arg("--unseen-tracks")
        .arg("3")
        .arg("--max-turns")
        .arg("150")
        .arg("--noise-seeds")
        .arg("2")
        .arg("--grid-size")
        .arg("5")
        .arg("--mf-points")
        .arg("11")
        .arg("--out-dir")
        .arg(&cli_out)
        .output()
        .expect("run experiments CLI");
    assert!(
        output.status.success(),
        "CLI failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(cli_out.join("unseen_tracks.csv").is_file());
    assert!(cli_out.join("sensor_noise.csv").is_file());
    assert!(cli_out.join("win_rate_matrix.csv").is_file());
    assert!(cli_out.join("win_rate_square.csv").is_file());
    assert!(cli_out.join("membership_functions.csv").is_file());
    assert!(cli_out
        .join("surfaces")
        .join("racer_steering_theta_cp1_vs_v_perp.csv")
        .is_file());

    let _ = fs::remove_dir_all(&base_dir);
}
