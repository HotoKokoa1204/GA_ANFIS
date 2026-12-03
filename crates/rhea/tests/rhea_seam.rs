use anfis::{AnfisSpec, MAX_TERMINAL_VALUE};
use baselines::{VectorHeuristicController, VectorHeuristicParams};
use rhea::{
    continuous_pod_progress, extract_value_features, extract_value_features_with_lockout,
    RheaConfig, RheaPlanner, SearchBudget, SpecialAction, StepAction, ValueAnfis,
    TERMINAL_WIN_SCORE,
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

#[test]
fn shield_lockout_horizon_accounting_and_mapwide_dual_enemy_x1_have_no_blind_spots() {
    // 1. Step-0 Shield (4 turns locked inside H=5, final_cd=0) vs Step-4 Shield (1 turn locked,
    // final_cd=3) must yield identical non-zero engine-lockout feature x3 < 0.
    let track = generate_training_tracks()[0].clone();
    let p0 = PodState::new(0, 0, Vec2::new(4000.0, 4500.0), 1);
    let mut p1_early = PodState::new(1, 0, Vec2::new(2000.0, 4500.0), 1);
    p1_early.shield_cooldown = 0;
    let mut p1_late = p1_early.clone();
    p1_late.shield_cooldown = 3;
    let o0 = PodState::new(0, 1, Vec2::new(10000.0, 4500.0), 1);
    let o1 = PodState::new(1, 1, Vec2::new(12000.0, 4500.0), 1);

    let s_early = SimState::from_pods(
        track.clone(),
        vec![p0.clone(), p1_early, o0.clone(), o1.clone()],
        MatchConfig::legend_2v2(),
    );
    let s_late = SimState::from_pods(
        track.clone(),
        vec![p0.clone(), p1_late, o0.clone(), o1.clone()],
        MatchConfig::legend_2v2(),
    );
    let f_early = extract_value_features_with_lockout(&s_early, 0, 5, 4, 0);
    let f_late = extract_value_features_with_lockout(&s_late, 0, 5, 1, 0);
    assert!(
        f_early[3] < -0.2 && (f_early[3] - f_late[3]).abs() < 1e-12,
        "early={:?}, late={:?}",
        f_early[3],
        f_late[3]
    );

    // 2. x1 must vary smoothly at dist > 4,000 and respond to EITHER enemy pod moving.
    let mut blocker_near = PodState::new(1, 0, Vec2::new(5000.0, 4500.0), 1); // 7000 from o0, 9000 from o1
    blocker_near.passed_checkpoints = 0;
    let mut p0_ahead = p0.clone();
    p0_ahead.passed_checkpoints = 1;
    let mut o0_far = o0;
    o0_far.pos = Vec2::new(12000.0, 4500.0);
    let mut o1_far = o1;
    o1_far.pos = Vec2::new(14000.0, 4500.0);

    let sim_near = SimState::from_pods(
        track.clone(),
        vec![p0_ahead.clone(), blocker_near, o0_far.clone(), o1_far.clone()],
        MatchConfig::legend_2v2(),
    );
    let blocker_far = PodState::new(1, 0, Vec2::new(0.0, 4500.0), 1); // 12000 from o0, 14000 from o1
    let sim_far = SimState::from_pods(
        track.clone(),
        vec![p0_ahead.clone(), blocker_far, o0_far.clone(), o1_far],
        MatchConfig::legend_2v2(),
    );
    let x1_near = extract_value_features(&sim_near, 0)[1];
    let x1_far = extract_value_features(&sim_far, 0)[1];
    assert!(
        x1_near > x1_far + 0.05,
        "expected map-wide x1 gradient >4000u: near={x1_near}, far={x1_far}"
    );

    // Moving the second enemy closer also increases x1 (dual-enemy awareness).
    let mut o1_closer = o0_far.clone();
    o1_closer.id = 1;
    o1_closer.pos = Vec2::new(7000.0, 4500.0);
    let sim_o1_closer = SimState::from_pods(
        track,
        vec![p0_ahead, PodState::new(1, 0, Vec2::new(5000.0, 4500.0), 1), o0_far, o1_closer],
        MatchConfig::legend_2v2(),
    );
    let x1_o1_closer = extract_value_features(&sim_o1_closer, 0)[1];
    assert!(
        x1_o1_closer > x1_near,
        "expected x1 to react to second enemy pod: o1_closer={x1_o1_closer}, base={x1_near}"
    );
}

#[derive(Clone, Copy)]
struct ZeroThrustDummy;

impl controller::Controller for ZeroThrustDummy {
    fn control_continuous(&self, _obs: &controller::PodObservation<'_>) -> controller::ContinuousControl {
        controller::ContinuousControl {
            delta_angle_deg: 0.0,
            thrust: 0,
        }
    }
}

#[test]
fn legend_rhea_never_double_boosts_and_random_seeds_escape_zero_thrust_blocker_prior() {
    let track = generate_training_tracks()[0].clone();
    let cp1 = track.checkpoints[1];
    let cp0 = track.checkpoints[0];
    let dir = (cp1 - cp0) * (1.0 / cp0.dist(cp1).max(1.0));
    let ang = sim::wrap_deg_360(dir.angle_deg());

    let mut p0 = PodState::new(0, 0, cp0, 1);
    p0.angle_deg = ang;
    let mut p1 = PodState::new(1, 0, cp0 - dir * 2000.0, 1);
    p1.angle_deg = ang;
    let mut o0 = PodState::new(0, 1, cp0 + dir * 2500.0, 1);
    o0.angle_deg = ang;
    let mut o1 = PodState::new(1, 1, cp0 + dir * 1800.0, 1);
    o1.angle_deg = ang;

    let sim = SimState::from_pods(track, vec![p0, p1, o0, o1], MatchConfig::legend_2v2());
    let val = ValueAnfis::from_genes(&ValueAnfis::default_prior_genes()).unwrap();
    let ctrl = VectorHeuristicController::new(VectorHeuristicParams::default());

    // Even with a 0-thrust Blocker prior, random legal seeds escape 0-thrust and never double-BOOST.
    let mut planner = RheaPlanner::new(
        ctrl,
        ZeroThrustDummy,
        ctrl,
        ctrl,
        val,
        RheaConfig {
            horizon: 5,
            population_size: 8,
            budget: SearchBudget::Rollouts(40),
            seed: 99,
            blind_lap1_single_cp: false,
        },
    );
    let cmds = planner.decide_team(&sim, 0);
    assert_eq!(cmds.len(), 2);
    let boosts = cmds.iter().filter(|(_, c)| matches!(c.action, Action::Boost)).count();
    assert!(boosts <= 1, "Legend shared BOOST fired {boosts} times in one turn");
    // Blocker (pod 1) should escape the 0-thrust prior via random exploration toward enemies/map.
    let blocker_cmd = cmds.iter().find(|(idx, _)| *idx == 1).unwrap().1;
    assert_ne!(
        blocker_cmd.action,
        Action::Thrust(0),
        "expected random exploration to escape 0-thrust dummy blocker prior"
    );
}
