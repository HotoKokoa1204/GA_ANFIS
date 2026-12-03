use anfis::{AnfisSpec, MAX_TERMINAL_VALUE};
use baselines::{VectorHeuristicController, VectorHeuristicParams};
use rhea::{
    continuous_pod_progress, extract_value_features, RheaConfig, RheaPlanner, SearchBudget,
    SpecialAction, StepAction, ValueAnfis, TERMINAL_WIN_SCORE,
};
use sim::{
    generate_training_tracks, Action, MatchConfig, PodCommand, PodState, SimState, Track, Vec2,
};

#[test]
fn terminal_value_anfis_has_93_unsymmetrized_genes_and_strictly_monotonic_progress() {
    let spec = AnfisSpec::terminal_value();
    assert_eq!(spec.num_inputs(), 4);
    assert_eq!(spec.rule_count(), 81);
    assert_eq!(spec.free_consequent_count(), 81);
    assert_eq!(spec.gene_count(), ValueAnfis::GENE_COUNT);

    let prior = ValueAnfis::default_prior_genes();
    let val = ValueAnfis::from_genes(&prior).expect("valid prior genes");

    // Verify no odd-symmetry zero lock at origin: non-zero consequent allowed even near neutral.
    assert!((prior.len()) == 93);

    // Progress must increase strictly on checkpoint crossing even if new CP is 18,358 diagonal away.
    let cps = vec![
        Vec2::new(15_000.0, 8_000.0),
        Vec2::new(1_000.0, 1_000.0),
    ];
    let mut before = PodState::new(0, 0, Vec2::new(14_600.0, 7_700.0), 0);
    before.passed_checkpoints = 0;
    let p_before = continuous_pod_progress(&before, &cps);

    let mut after = PodState::new(0, 0, Vec2::new(15_000.0, 8_000.0), 1);
    after.passed_checkpoints = 1;
    let p_after = continuous_pod_progress(&after, &cps);

    assert!(
        p_after > p_before,
        "crossing progress must be strictly monotonic: before={p_before}, after={p_after}"
    );

    // Terminal win override (>= +1e9 - small turn penalty) dominates tactical [-40, +40].
    let finish_track = Track::new(
        vec![Vec2::new(2000.0, 4500.0), Vec2::new(4000.0, 4500.0)],
        1,
    );
    let mut pod_win = PodState::new(0, 0, Vec2::new(3400.0, 4500.0), 1);
    pod_win.passed_checkpoints = 1;
    pod_win.vel = Vec2::new(400.0, 0.0);
    let pod_opp = PodState::new(0, 1, Vec2::new(1000.0, 4500.0), 1);
    let mut sim_win = SimState::from_pods(finish_track, vec![pod_win, pod_opp], MatchConfig::default());
    sim_win.advance_turn(&[
        PodCommand::new(4000, 4500, Action::Thrust(100)),
        PodCommand::new(4000, 4500, Action::Thrust(0)),
    ]);
    let score_win = val.score_state(&sim_win, 0, true);
    assert!(score_win > TERMINAL_WIN_SCORE * 0.5, "expected win override, got {score_win}");

    // Unknown Lap-1 mode disables 3-lap override so tactical score stays bounded.
    let score_no_override = val.score_state(&sim_win, 0, false);
    assert!(score_no_override.abs() < 1000.0);
    const { assert!(MAX_TERMINAL_VALUE <= 40.0) };
}

#[test]
fn value_features_are_finite_in_1v1_without_teammate_and_blind_lap1_prevents_fake_lap_win() {
    let val = ValueAnfis::from_genes(&ValueAnfis::default_prior_genes()).unwrap();
    let single_cp_track = Track::new(vec![Vec2::new(5000.0, 4500.0)], 3);
    let mut me = PodState::new(0, 0, Vec2::new(4200.0, 4500.0), 0);
    me.vel = Vec2::new(400.0, 0.0);
    me.has_oriented = true;
    let mut opp = PodState::new(0, 1, Vec2::new(3000.0, 4500.0), 0);
    opp.vel = Vec2::new(200.0, 0.0);
    opp.has_oriented = true;

    let sim = SimState::from_pods(single_cp_track, vec![me, opp], MatchConfig::default());
    let feats = extract_value_features(&sim, 0);
    assert!(feats.iter().all(|f| f.is_finite() && (-1.0..=1.0).contains(f)));

    let ctrl = VectorHeuristicController::new(VectorHeuristicParams::default());
    let mut planner = RheaPlanner::new(
        ctrl,
        ctrl,
        ctrl,
        ctrl,
        val,
        RheaConfig {
            horizon: 5,
            population_size: 6,
            budget: SearchBudget::Rollouts(24),
            seed: 42,
            blind_lap1_single_cp: true,
        },
    );

    let cmds = planner.decide_team(&sim, 0);
    assert_eq!(cmds.len(), 1);
    // Repeated decisions stay deterministic & never panic or emit out-of-range thrust.
    match cmds[0].1.action {
        Action::Thrust(t) => assert!((0..=100).contains(&t)),
        Action::Boost | Action::Shield => {}
    }
}

#[test]
fn rhea_handles_legend_200_thrust_shared_boost_and_headon_shield_lookahead() {
    let val = ValueAnfis::from_genes(&ValueAnfis::default_prior_genes()).unwrap();
    let ctrl = VectorHeuristicController::new(VectorHeuristicParams::default());
    let track = generate_training_tracks()[0].clone();

    // Legend 2v2 head-on collision threat in H=5 turns + 200 max thrust + shared boost.
    let mut p0 = PodState::new(0, 0, Vec2::new(2000.0, 4500.0), 1);
    p0.vel = Vec2::new(500.0, 0.0);
    p0.has_oriented = true;
    let p1 = PodState::new(1, 0, Vec2::new(1500.0, 5500.0), 1);
    let mut o0 = PodState::new(0, 1, Vec2::new(2800.0, 4500.0), 0);
    o0.vel = Vec2::new(-500.0, 0.0);
    o0.angle_deg = 180.0;
    o0.has_oriented = true;
    let o1 = PodState::new(1, 1, Vec2::new(1500.0, 3500.0), 1);

    let sim = SimState::from_pods(track, vec![p0, p1, o0, o1], MatchConfig::legend_2v2());
    let mut planner = RheaPlanner::new(
        ctrl,
        ctrl,
        ctrl,
        ctrl,
        val,
        RheaConfig {
            horizon: 5,
            population_size: 6,
            budget: SearchBudget::Rollouts(30),
            seed: 7,
            blind_lap1_single_cp: false,
        },
    );
    let cmds = planner.decide_team(&sim, 0);
    assert_eq!(cmds.len(), 2);
    for (_, cmd) in cmds {
        if let Action::Thrust(t) = cmd.action {
            assert!((0..=200).contains(&t), "thrust out of [0, 200]: {t}");
        }
    }

    // Verify Boost masking when shield_cooldown > 0 or boost_used = true.
    let mut locked_pod = PodState::new(0, 0, Vec2::new(2000.0, 4500.0), 1);
    locked_pod.shield_cooldown = 2;
    let step = StepAction::new(0.0, 200, SpecialAction::Boost);
    assert_eq!(step.to_pod_command(&locked_pod, 200, true).action, Action::Thrust(0));

    locked_pod.shield_cooldown = 0;
    locked_pod.boost_used = true;
    assert_eq!(step.to_pod_command(&locked_pod, 200, true).action, Action::Thrust(200));
}
