use baselines::{
    tune_vector_heuristic_default, MlpController, MlpSpec, RoleMlp, RuleBlockerController,
    VectorHeuristicController, VectorHeuristicParams,
};
use controller::{
    BlockerFeatures, Controller, PodObservation, RacerFeatures, Role, RoleAnfis, TeamController,
};
use sim::{generate_training_tracks, Action, MatchConfig, PodCommand, PodState, SimState, Track, Vec2};

#[test]
fn vector_heuristic_racer_handles_edge_cases_and_shares_boost_shield_triggers() {
    let ctrl = VectorHeuristicController::new(VectorHeuristicParams::default());

    // 1. Edge case: v = 0 and dist = 0 must produce finite ContinuousControl and valid PodCommand.
    let cp1 = Vec2::new(5000.0, 4500.0);
    let cp2 = Vec2::new(10000.0, 4500.0);
    let track_zero = Track::new(vec![Vec2::new(2000.0, 4500.0), cp1, cp2], 3);
    let mut pod_zero = PodState::new(0, 0, cp1, 1);
    pod_zero.has_oriented = true;
    let sim_zero = SimState::from_pods(track_zero, vec![pod_zero], MatchConfig::default());
    let obs_zero = PodObservation::new(&sim_zero, 0, Role::Racer);

    let cont = ctrl.control_continuous(&obs_zero);
    assert!(cont.delta_angle_deg.is_finite());
    assert!(cont.delta_angle_deg.abs() <= 18.0 + 1e-12);
    assert!((0..=100).contains(&cont.thrust));

    let cmd_zero = ctrl.decide(&obs_zero);
    assert!(matches!(cmd_zero.action, Action::Thrust(t) if (0..=100).contains(&t)));

    // 2. Shared Boost trigger on Turn 0 when d_cp1 > 4500 (even at 90 deg angle).
    let track_boost = Track::new(
        vec![
            Vec2::new(2000.0, 4500.0),
            Vec2::new(2000.0, 10000.0),
            Vec2::new(10000.0, 4500.0),
        ],
        3,
    );
    let pod_boost = PodState::new(0, 0, Vec2::new(2000.0, 4500.0), 1);
    let sim_boost = SimState::from_pods(track_boost, vec![pod_boost], MatchConfig::default());
    let obs_boost = PodObservation::new(&sim_boost, 0, Role::Racer);
    let cmd_boost = ctrl.decide(&obs_boost);
    assert_eq!(cmd_boost.action, Action::Boost);

    // 3. Shared Shield trigger when enemy head-on collision (> 500 rel speed) worsens Racer progress.
    let mut racer = PodState::new(0, 0, Vec2::new(4000.0, 4500.0), 1);
    racer.has_oriented = true;
    racer.angle_deg = 0.0;
    racer.vel = Vec2::new(300.0, 0.0);

    let mut enemy = PodState::new(0, 1, Vec2::new(5100.0, 4500.0), 1);
    enemy.has_oriented = true;
    enemy.angle_deg = 180.0;
    enemy.vel = Vec2::new(-300.0, 0.0);

    let track_shield = Track::new(
        vec![
            Vec2::new(2000.0, 4500.0),
            Vec2::new(10000.0, 4500.0),
            Vec2::new(14000.0, 2000.0),
        ],
        3,
    );
    let sim_shield = SimState::from_pods(track_shield, vec![racer, enemy], MatchConfig::default());
    let obs_shield = PodObservation::new(&sim_shield, 0, Role::Racer);
    let cmd_shield = ctrl.decide(&obs_shield);
    assert_eq!(cmd_shield.action, Action::Shield);
}

#[test]
fn rule_blocker_intercepts_moving_opponent_handles_zero_edge_cases_and_shares_shield_trigger() {
    let track = Track::new(
        vec![
            Vec2::new(2000.0, 4500.0),
            Vec2::new(10000.0, 4500.0),
            Vec2::new(14000.0, 2000.0),
        ],
        3,
    );

    let vector_ctrl = VectorHeuristicController::default();
    let rule_blocker = RuleBlockerController::default();

    // 1. Moving opponent: intercept point lies ahead along opp.vel, so Blocker steers toward it.
    let mut blocker = PodState::new(1, 0, Vec2::new(5000.0, 6000.0), 1);
    blocker.has_oriented = true;
    blocker.angle_deg = 270.0; // pointing up (-y) toward opp

    let mut opp = PodState::new(0, 1, Vec2::new(5000.0, 4000.0), 1);
    opp.has_oriented = true;
    opp.angle_deg = 0.0;
    opp.vel = Vec2::new(400.0, 0.0); // moving right (+x) -> intercept is to the right of up -> positive delta_angle

    let sim_intercept = SimState::from_pods(track.clone(), vec![blocker, opp], MatchConfig::default());
    let obs_intercept = PodObservation::new(&sim_intercept, 0, Role::Blocker);
    let cont_vec = vector_ctrl.control_continuous(&obs_intercept);
    let cont_rule = rule_blocker.control_continuous(&obs_intercept);
    assert!(cont_vec.delta_angle_deg > 5.0);
    assert_eq!(cont_vec, cont_rule);
    assert!(cont_rule.thrust > 0);

    // 2. Zero velocity and zero distance between blocker and opponent -> zero NaN/Inf, valid command.
    let mut b_zero = PodState::new(1, 0, Vec2::new(5000.0, 4500.0), 1);
    b_zero.has_oriented = true;
    let o_zero = PodState::new(0, 1, Vec2::new(5000.0, 4500.0), 1);
    let sim_zero = SimState::from_pods(track.clone(), vec![b_zero, o_zero], MatchConfig::default());
    let obs_zero = PodObservation::new(&sim_zero, 0, Role::Blocker);
    let cont_zero = rule_blocker.control_continuous(&obs_zero);
    assert!(cont_zero.delta_angle_deg.is_finite());
    assert!((0..=100).contains(&cont_zero.thrust));

    // 3. Blocker shares Shield trigger at rel_speed > 450 and never Boosts.
    let mut b_ram = PodState::new(1, 0, Vec2::new(4000.0, 4500.0), 1);
    b_ram.has_oriented = true;
    b_ram.angle_deg = 0.0;
    b_ram.vel = Vec2::new(180.0, 0.0);

    let mut e_ram = PodState::new(0, 1, Vec2::new(5000.0, 4500.0), 1);
    e_ram.has_oriented = true;
    e_ram.angle_deg = 180.0;
    e_ram.vel = Vec2::new(-100.0, 0.0); // 280 - (-200) = 480 > 450

    let sim_ram = SimState::from_pods(track, vec![b_ram, e_ram], MatchConfig::default());
    let obs_ram = PodObservation::new(&sim_ram, 0, Role::Blocker);
    assert_eq!(rule_blocker.decide(&obs_ram).action, Action::Shield);
    assert_eq!(vector_ctrl.decide(&obs_ram).action, Action::Shield);
}

#[test]
fn vector_heuristic_tuner_is_deterministic_completes_all_12_tracks_and_improves_over_untuned() {
    let report1 = tune_vector_heuristic_default();
    let report2 = tune_vector_heuristic_default();

    assert_eq!(report1, report2);
    assert_eq!(report1.completed_tracks, 12);
    assert!(
        report1.total_score < report1.baseline_score,
        "expected tuned score ({}) < untuned baseline ({})",
        report1.total_score,
        report1.baseline_score
    );
    assert!(report1.params.vel_comp_k > 0.0);
}

#[test]
fn mlp_specs_match_compressed_anfis_gene_counts_and_round_trip_normalized_genes() {
    let racer_spec = MlpSpec::racer();
    let blocker_spec = MlpSpec::blocker();

    assert_eq!(racer_spec.num_inputs, 5);
    assert_eq!(racer_spec.num_outputs, 2);
    assert_eq!(blocker_spec.num_inputs, 5);
    assert_eq!(blocker_spec.num_outputs, 2);

    // Racer ANFIS = 45 + 65 = 110; closest single-hidden-layer 5->H->2 count is H=13 -> 106 (diff=4).
    // Blocker ANFIS = 45 + 36 = 81; closest single-hidden-layer 5->H->2 count is H=10 -> 82 (diff=1).
    assert_eq!(RoleAnfis::RACER_GENE_COUNT, 110);
    assert_eq!(RoleAnfis::BLOCKER_GENE_COUNT, 81);
    assert_eq!(racer_spec.gene_count(), 106);
    assert_eq!(blocker_spec.gene_count(), 82);
    assert!(racer_spec.gene_count().abs_diff(RoleAnfis::RACER_GENE_COUNT) <= 4);
    assert!(blocker_spec.gene_count().abs_diff(RoleAnfis::BLOCKER_GENE_COUNT) <= 1);

    let mut racer_genes: Vec<f64> = (0..racer_spec.gene_count())
        .map(|i| (i as f64) / ((racer_spec.gene_count() - 1) as f64))
        .collect();
    let blocker_genes: Vec<f64> = (0..blocker_spec.gene_count())
        .map(|i| ((i * 7) % 100) as f64 / 99.0)
        .collect();

    let ctrl = MlpController::from_genes(&racer_genes, &blocker_genes).expect("valid mlp genes");
    let (rt_racer, rt_blocker) = ctrl.to_genes();
    let rt_blocker = rt_blocker.expect("blocker present");
    for (a, b) in racer_genes.iter().zip(rt_racer.iter()) {
        assert!((a - b).abs() < 1e-12);
    }
    for (a, b) in blocker_genes.iter().zip(rt_blocker.iter()) {
        assert!((a - b).abs() < 1e-12);
    }

    assert!(RoleMlp::racer_from_genes(&racer_genes[..10]).is_err());

    racer_genes[0] = -0.5;
    racer_genes[1] = 1.8;
    racer_genes[2] = f64::NAN;
    racer_spec.repair_genes(&mut racer_genes).unwrap();
    assert_eq!(racer_genes[0], 0.0);
    assert_eq!(racer_genes[1], 1.0);
    assert_eq!(racer_genes[2], 0.5);
}

#[test]
fn mlp_controller_handles_zero_edge_cases_noisy_features_triggers_and_2v2_team_matches() {
    let racer_genes: Vec<f64> = (0..MlpSpec::racer().gene_count())
        .map(|i| 0.2 + ((i * 17) % 61) as f64 / 100.0)
        .collect();
    let blocker_genes: Vec<f64> = (0..MlpSpec::blocker().gene_count())
        .map(|i| 0.15 + ((i * 19) % 71) as f64 / 100.0)
        .collect();
    let ctrl = MlpController::from_genes(&racer_genes, &blocker_genes).unwrap();

    // 1. Noisy / out-of-bounds / NaN feature clamping yields finite bounded controls.
    let noisy_rf = RacerFeatures::from_array([f64::NAN, 10.0, -10.0, f64::INFINITY, -2.0]);
    let out_rf = ctrl.evaluate_racer_features(noisy_rf);
    assert!(out_rf.delta_angle_deg.is_finite());
    assert!(out_rf.delta_angle_deg.abs() <= 18.0 + 1e-12);
    assert!((0..=100).contains(&out_rf.thrust));

    let noisy_bf = BlockerFeatures::from_array([5.0, f64::NEG_INFINITY, f64::NAN, 9.0, -9.0]);
    let out_bf = ctrl.evaluate_blocker_features(noisy_bf);
    assert!(out_bf.delta_angle_deg.is_finite());
    assert!(out_bf.delta_angle_deg.abs() <= 18.0 + 1e-12);
    assert!((0..=100).contains(&out_bf.thrust));

    // 2. Zero velocity and zero distance for both Racer and Blocker roles.
    let cp = Vec2::new(5000.0, 4500.0);
    let track = Track::new(vec![Vec2::new(2000.0, 4500.0), cp, Vec2::new(10000.0, 4500.0)], 3);
    let mut p0 = PodState::new(0, 0, cp, 1);
    p0.has_oriented = true;
    let mut e0 = PodState::new(0, 1, cp, 1);
    e0.has_oriented = true;
    let sim_zero = SimState::from_pods(track.clone(), vec![p0, e0], MatchConfig::default());
    for (idx, role) in [(0usize, Role::Racer), (0usize, Role::Blocker)] {
        let obs = PodObservation::new(&sim_zero, idx, role);
        let cont = ctrl.control_continuous(&obs);
        assert!(cont.delta_angle_deg.is_finite());
        assert!(cont.delta_angle_deg.abs() <= 18.0 + 1e-12);
        assert!((0..=100).contains(&cont.thrust));
        let cmd = ctrl.decide(&obs);
        assert!(matches!(cmd.action, Action::Thrust(t) if (0..=100).contains(&t)));
    }

    // 3. Shared Boost trigger on Turn 0 and Shield trigger for Blocker.
    let track_boost = Track::new(
        vec![
            Vec2::new(2000.0, 4500.0),
            Vec2::new(2000.0, 10000.0),
            Vec2::new(10000.0, 4500.0),
        ],
        3,
    );
    let pod_t0 = PodState::new(0, 0, Vec2::new(2000.0, 4500.0), 1);
    let sim_t0 = SimState::from_pods(track_boost, vec![pod_t0], MatchConfig::default());
    let cmd_t0 = ctrl.decide(&PodObservation::new(&sim_t0, 0, Role::Racer));
    assert_eq!(cmd_t0.action, Action::Boost);

    let mut b_ram = PodState::new(1, 0, Vec2::new(4000.0, 4500.0), 1);
    b_ram.has_oriented = true;
    b_ram.angle_deg = 0.0;
    b_ram.vel = Vec2::new(350.0, 0.0);
    let mut e_ram = PodState::new(0, 1, Vec2::new(5000.0, 4500.0), 1);
    e_ram.has_oriented = true;
    e_ram.angle_deg = 180.0;
    e_ram.vel = Vec2::new(-250.0, 0.0); // rel_speed >= 650 > 450 regardless of MLP thrust
    let sim_ram = SimState::from_pods(track, vec![b_ram, e_ram], MatchConfig::default());
    assert_eq!(
        ctrl.decide(&PodObservation::new(&sim_ram, 0, Role::Blocker)).action,
        Action::Shield
    );

    // 4. Full 2v2 match via TeamController: MlpController vs VectorHeuristic + RuleBlocker.
    let tracks = generate_training_tracks();
    let mut sim = SimState::new_2v2(tracks[0].clone(), MatchConfig::default());
    let mut team0 = TeamController::uniform(0, ctrl);
    let vec_racer = VectorHeuristicController::new(VectorHeuristicParams::default());
    let mut team1 = TeamController::new(1, vec_racer, RuleBlockerController::default());

    for _ in 0..20 {
        let mut all_cmds = vec![PodCommand::new(0, 0, Action::Thrust(0)); sim.pods().len()];
        for (idx, cmd) in team0.decide_team(&sim) {
            all_cmds[idx] = cmd;
        }
        for (idx, cmd) in team1.decide_team(&sim) {
            all_cmds[idx] = cmd;
        }
        sim.advance_turn(&all_cmds);
    }
    assert_eq!(sim.turn(), 20);
}
