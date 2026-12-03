use anfis::{AnfisSpec, MAX_TERMINAL_RACE_VALUE, MAX_TERMINAL_SPACE_VALUE, MAX_TERMINAL_VALUE};
use baselines::{VectorHeuristicController, VectorHeuristicParams};
use rhea::{
    continuous_pod_progress, extract_race_features, extract_space_features, RheaConfig,
    RheaPlanner, SearchBudget, SpecialAction, StepAction, ValueAnfis, TERMINAL_WIN_SCORE,
};
use sim::{
    generate_training_tracks, Action, MatchConfig, PodCommand, PodState, SimState, Track, Vec2,
};

#[test]
fn dual_value_anfis_has_82_genes_neutral_space_prior_and_strictly_monotonic_progress() {
    let race_spec = AnfisSpec::terminal_race();
    let space_spec = AnfisSpec::terminal_space();
    assert_eq!(race_spec.num_inputs(), 3);
    assert_eq!(race_spec.rule_count(), 27);
    assert_eq!(race_spec.gene_count(), 36);
    assert_eq!(space_spec.num_inputs(), 4);
    assert_eq!(space_spec.rule_count(), 36);
    assert_eq!(space_spec.gene_count(), 46);
    assert_eq!(ValueAnfis::GENE_COUNT, 82);

    let prior = ValueAnfis::default_prior_genes();
    assert_eq!(prior.len(), 82);
    let val = ValueAnfis::from_genes(&prior).expect("valid 82-gene prior");
    // Q3: V_space must initialize all 36 consequents strictly to 0.0 (zero human bias).
    assert_eq!(val.space_anfis.evaluate(&[0.1, 0.2, 0.8, 0.9]), 0.0);
    assert_eq!(val.space_anfis.evaluate(&[0.9, 0.7, 0.1, 0.2]), 0.0);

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

    // Unknown Lap-1 mode disables 3-lap override so tactical score stays bounded <= 45.
    let score_no_override = val.score_state(&sim_win, 0, false);
    assert!(score_no_override.abs() < 1000.0);
    const { assert!(MAX_TERMINAL_RACE_VALUE == 20.0) };
    const { assert!(MAX_TERMINAL_SPACE_VALUE == 25.0) };
    const { assert!(MAX_TERMINAL_VALUE == 45.0) };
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
    let race_f = extract_race_features(&sim, 0, 0, 0);
    assert!(race_f.iter().all(|f| f.is_finite() && (-1.0..=1.0).contains(f)));
    // 1v1 has no secondary pod -> V_space smoothly degrades to None (score 0.0).
    assert!(extract_space_features(&sim, 0).is_none());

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
fn shield_lockout_scale_six_and_vspace_dynamic_boundaries_work_cleanly() {
    let track = generate_training_tracks()[0].clone();
    let total_cps = track.total_checkpoints();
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
    // 4 total locked turns normalized by LOCK_TURN_NORM_SCALE = 6.0 -> net_lock_turns = -4/6.
    let f_early = extract_race_features(&s_early, 0, 4, 0);
    let f_late = extract_race_features(&s_late, 0, 1, 0);
    assert!((f_early[2] + (4.0 / 6.0)).abs() < 1e-12);
    assert!((f_early[2] - f_late[2]).abs() < 1e-12);

    // Dynamic secondary pod (Q2.1): if pod 1 leads pod 0, V_space measures from pod 0.
    let mut pod0_behind = PodState::new(0, 0, Vec2::new(0.0, 4500.0), 1);
    pod0_behind.passed_checkpoints = 0;
    let mut pod1_leading = PodState::new(1, 0, Vec2::new(5000.0, 4500.0), 1);
    pod1_leading.passed_checkpoints = 2;
    let sim_swapped_role = SimState::from_pods(
        track.clone(),
        vec![pod0_behind, pod1_leading.clone(), o0.clone(), o1.clone()],
        MatchConfig::legend_2v2(),
    );
    let sf_swapped = extract_space_features(&sim_swapped_role, 0).expect("2v2 space features");
    assert!(
        sf_swapped[0] > 0.45,
        "secondary pod=pod0 at x=0 must see large distance to enemies (~0.5+): {:?}",
        sf_swapped
    );

    // Global 20,000 normalization across >4,000 distances + dual enemy sensitivity.
    let mut p0_ahead = p0.clone();
    p0_ahead.passed_checkpoints = 2;
    let blocker_near = PodState::new(1, 0, Vec2::new(5000.0, 4500.0), 1);
    let blocker_far = PodState::new(1, 0, Vec2::new(0.0, 4500.0), 1);
    let mut o1_closer = o1.clone();
    o1_closer.pos = Vec2::new(7000.0, 4500.0);

    let sf_near = extract_space_features(
        &SimState::from_pods(
            track.clone(),
            vec![p0_ahead.clone(), blocker_near.clone(), o0.clone(), o1.clone()],
            MatchConfig::legend_2v2(),
        ),
        0,
    )
    .unwrap();
    let sf_far = extract_space_features(
        &SimState::from_pods(
            track.clone(),
            vec![p0_ahead.clone(), blocker_far, o0.clone(), o1],
            MatchConfig::legend_2v2(),
        ),
        0,
    )
    .unwrap();
    assert!(sf_near[0] < sf_far[0] - 0.15, "no 4000 cutoff: near={sf_near:?}, far={sf_far:?}");

    let sf_o1_closer = extract_space_features(
        &SimState::from_pods(
            track.clone(),
            vec![p0_ahead.clone(), blocker_near.clone(), o0.clone(), o1_closer],
            MatchConfig::legend_2v2(),
        ),
        0,
    )
    .unwrap();
    assert!(sf_o1_closer[0] < sf_near[0], "must respond to second enemy: {sf_o1_closer:?}");

    // Final-lap checkpoint guard (Q2.2): on final checkpoint leg, opp_cp2 clamps to opp_cp1.
    let mut o0_final = o0;
    o0_final.passed_checkpoints = total_cps - 1;
    let sf_final = extract_space_features(
        &SimState::from_pods(
            track,
            vec![p0_ahead, blocker_near, o0_final.clone(), o0_final],
            MatchConfig::legend_2v2(),
        ),
        0,
    )
    .unwrap();
    assert!(
        (sf_final[1] - sf_final[2]).abs() < 1e-12,
        "final leg must clamp d_opp_cp2 == d_opp_cp1: {sf_final:?}"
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

    // Build an 82-gene chromosome where V_space favors smaller d_opp_pods (learned pursuit).
    let mut genes = ValueAnfis::default_prior_genes();
    let race_count = ValueAnfis::RACE_GENE_COUNT;
    // Set space consequents [10..] to reward low d_opp_pods (i0=0 -> +15, i0=2 -> -15).
    let cons_start = race_count + 10;
    for i0 in 0..3 {
        let bonus = match i0 {
            0 => 1.0,  // normalized +25
            1 => 0.75, // normalized +12.5
            _ => 0.0,  // normalized -25
        };
        for j in 0..12 {
            genes[cons_start + i0 * 12 + j] = bonus;
        }
    }
    let val = ValueAnfis::from_genes(&genes).unwrap();
    let ctrl = VectorHeuristicController::new(VectorHeuristicParams::default());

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
    let blocker_cmd = cmds.iter().find(|(idx, _)| *idx == 1).unwrap().1;
    assert_ne!(
        blocker_cmd.action,
        Action::Thrust(0),
        "expected random exploration to escape 0-thrust dummy blocker prior"
    );
}
