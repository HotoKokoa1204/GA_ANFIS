use anfis::AnfisSpec;
use controller::{
    blocker_intercept_point, extract_blocker_features, extract_racer_features, resolve_action,
    AnfisController, BlockerFeatures, Controller, PodObservation, RacerFeatures, Role,
    RoleAssigner, TeamController, ROLE_HYSTERESIS_DIST,
};
use sim::{
    generate_training_tracks, wrap_deg_360, Action, MatchConfig, PodCommand, PodState, SimState,
    Track, Vec2,
};

#[test]
fn role_assigner_defaults_pod0_on_turn0_and_enforces_250_unit_hysteresis() {
    let checkpoints = vec![
        Vec2::new(2000.0, 4500.0),
        Vec2::new(8000.0, 4500.0),
        Vec2::new(14000.0, 4500.0),
    ];
    let mut assigner = RoleAssigner::new();

    // Turn 0: even if pod 1 is closer to cp1 than pod 0, pod_id = 0 must default to Racer.
    let mut pod0 = PodState::new(0, 0, Vec2::new(2000.0, 4500.0), 1);
    let mut pod1 = PodState::new(1, 0, Vec2::new(4000.0, 4500.0), 1);
    assert_eq!(
        assigner.assign(0, [&pod0, &pod1], &checkpoints),
        [Role::Racer, Role::Blocker]
    );

    // Turn 0 with pods passed in reverse order: pod_id == 0 still gets Racer.
    let mut rev_assigner = RoleAssigner::new();
    assert_eq!(
        rev_assigner.assign(0, [&pod1, &pod0], &checkpoints),
        [Role::Blocker, Role::Racer]
    );

    // Turn 1: pod1 is closer by 2000 units (>= 250) with tied passed_checkpoints -> swaps to pod1.
    assert_eq!(
        assigner.assign(1, [&pod0, &pod1], &checkpoints),
        [Role::Blocker, Role::Racer]
    );

    // Turn 2: pod0 catches up to be closer by 249.0 units (< 250.0 hysteresis) -> keeps pod1 as Racer.
    pod1.pos = Vec2::new(4000.0, 4500.0); // dist = 4000
    pod0.pos = Vec2::new(4249.0, 4500.0); // dist = 3751 (diff = 249 < 250)
    assert_eq!(
        assigner.assign(2, [&pod0, &pod1], &checkpoints),
        [Role::Blocker, Role::Racer]
    );

    // Turn 3: pod0 is closer by exact 250.0 units (== ROLE_HYSTERESIS_DIST) -> swaps to pod0.
    pod0.pos = Vec2::new(4250.0, 4500.0); // dist = 3750 (diff = 250)
    assert_eq!(ROLE_HYSTERESIS_DIST, 250.0);
    assert_eq!(
        assigner.assign(3, [&pod0, &pod1], &checkpoints),
        [Role::Racer, Role::Blocker]
    );

    // Turn 4: pod1 passes a checkpoint -> switches immediately even if pod0 is closer to its cp.
    pod1.passed_checkpoints = 1;
    pod1.next_checkpoint_id = 2;
    pod1.pos = Vec2::new(2000.0, 4500.0); // far from cp2 (12000 units)
    pod0.pos = Vec2::new(7900.0, 4500.0); // 100 units from cp1
    assert_eq!(
        assigner.assign(4, [&pod0, &pod1], &checkpoints),
        [Role::Blocker, Role::Racer]
    );
}

#[test]
fn polar_features_handle_zero_velocity_and_zero_distance_without_nan_or_inf() {
    let cp1 = Vec2::new(5000.0, 4500.0);
    let cp2 = Vec2::new(5000.0, 1500.0);

    // Zero velocity (Turn 0)
    let pod_v0 = PodState::new(0, 0, Vec2::new(5000.0, 4500.0), 1);
    let rf_zero_both = extract_racer_features(&pod_v0, cp1, cp2);
    for v in rf_zero_both.as_array() {
        assert!(v.is_finite(), "expected finite racer feature, got {v}");
    }
    assert_eq!(rf_zero_both.d_cp1_norm, 0.0);
    assert_eq!(rf_zero_both.speed_norm, 0.0);
    assert_eq!(rf_zero_both.v_perp_norm, 0.0);

    // Zero velocity, nonzero distance, Y-down 90 deg corner
    let mut pod_turn0 = PodState::new(0, 0, Vec2::new(2000.0, 4500.0), 1);
    pod_turn0.angle_deg = 90.0; // pointing down (+y), cp1 is right (+x) -> -90 deg CCW
    let rf_turn0 = extract_racer_features(&pod_turn0, cp1, cp2);
    assert!((rf_turn0.theta_cp1_norm - (-0.5)).abs() < 1e-12);
    assert!((rf_turn0.theta_next_norm - (-0.5)).abs() < 1e-12);
    assert!((rf_turn0.d_cp1_norm - 0.5).abs() < 1e-12);
    assert_eq!(rf_turn0.speed_norm, 0.0);
    assert_eq!(rf_turn0.v_perp_norm, 0.0);

    // Blocker zero distance and zero velocity + intercept lead clamp [0, 4]
    let opp = PodState::new(0, 1, Vec2::new(5000.0, 4500.0), 1);
    let bf_zero = extract_blocker_features(&pod_v0, &opp, cp2);
    for v in bf_zero.as_array() {
        assert!(v.is_finite(), "expected finite blocker feature, got {v}");
    }

    let mut fast_opp = opp.clone();
    fast_opp.vel = Vec2::new(100.0, 0.0);
    // dist = 3600 -> 3600 / 600 = 6.0 -> clamped to 4.0 -> intercept = opp.pos + 4.0 * opp.vel
    let blocker_far = PodState::new(1, 0, Vec2::new(1400.0, 4500.0), 1);
    let intercept = blocker_intercept_point(blocker_far.pos, &fast_opp);
    assert!((intercept.x - 5400.0).abs() < 1e-12);
    assert!((intercept.y - 4500.0).abs() < 1e-12);

    // Feature clamping under noisy out-of-bounds values
    let noisy_racer = RacerFeatures::from_array([1.5, -2.0, 1.2, -0.3, 1.8]).clamped();
    assert_eq!(noisy_racer.as_array(), [1.0, -1.0, 1.0, 0.0, 1.0]);
    let noisy_blocker = BlockerFeatures::from_array([-1.5, 2.0, -1.1, 1.7, -1.4]).clamped();
    assert_eq!(noisy_blocker.as_array(), [-1.0, 1.0, -1.0, 1.0, -1.0]);
}

fn test_track_for_triggers() -> Track {
    Track::new(
        vec![
            Vec2::new(2000.0, 4500.0),
            Vec2::new(10000.0, 4500.0),
            Vec2::new(14000.0, 2000.0),
        ],
        3,
    )
}

#[test]
fn boost_trigger_enforces_racer_cooldown_distance_angle_and_turn0_exception() {
    let track = test_track_for_triggers();

    // Turn 0: pod is pointing 0 deg, cp1 is 90 deg away at (2000, 10000) -> dist = 5500 > 4500.
    // Turn 0 heading exception allows Boost despite |theta_cp1| == 90 deg >= 12 deg.
    let track_turn0 = Track::new(
        vec![
            Vec2::new(2000.0, 4500.0),
            Vec2::new(2000.0, 10000.0),
            Vec2::new(10000.0, 4500.0),
        ],
        3,
    );
    let pod = PodState::new(0, 0, Vec2::new(2000.0, 4500.0), 1);
    let state_turn0 = SimState::from_pods(track_turn0.clone(), vec![pod], MatchConfig::default());
    let base = PodCommand::new(2000, 10000, Action::Thrust(100));
    let cmd_turn0 = resolve_action(&state_turn0, 0, Role::Racer, base);
    assert_eq!(cmd_turn0.action, Action::Boost);

    // Blocker must NEVER Boost.
    let cmd_blocker = resolve_action(&state_turn0, 0, Role::Blocker, base);
    assert_eq!(cmd_blocker.action, Action::Thrust(100));

    // Turn > 0 guards: shield_cooldown > 0 blocks Boost; |theta| >= 12 blocks Boost; d_cp1 <= 4500 blocks Boost; boost_used blocks Boost.
    let mut pod_t1 = PodState::new(0, 0, Vec2::new(2000.0, 4500.0), 1);
    pod_t1.has_oriented = true;
    pod_t1.angle_deg = 0.0;
    let mut sim_t1 = SimState::from_pods(track.clone(), vec![pod_t1], MatchConfig::default());
    // Step once to turn == 1 (with 0 thrust so position stays far from cp1)
    sim_t1.advance_turn(&[PodCommand::new(10000, 4500, Action::Thrust(0))]);
    assert_eq!(sim_t1.turn(), 1);
    let cmd_ok = resolve_action(&sim_t1, 0, Role::Racer, PodCommand::new(10000, 4500, Action::Thrust(100)));
    assert_eq!(cmd_ok.action, Action::Boost);

    // shield_cooldown > 0 blocks Boost (both on Turn 0 and Turn > 0)
    let mut pod_cd = sim_t1.pods()[0].clone();
    pod_cd.shield_cooldown = 2;
    let sim_cd_t0 = SimState::from_pods(track.clone(), vec![pod_cd.clone()], MatchConfig::default());
    let cmd_cd_t0 = resolve_action(&sim_cd_t0, 0, Role::Racer, PodCommand::new(10000, 4500, Action::Thrust(100)));
    assert_eq!(cmd_cd_t0.action, Action::Thrust(100));

    let mut sim_cd_t1 = SimState::from_pods(track.clone(), vec![pod_cd], MatchConfig::default());
    sim_cd_t1.advance_turn(&[PodCommand::new(10000, 4500, Action::Thrust(0))]);
    assert_eq!(sim_cd_t1.turn(), 1);
    assert!(sim_cd_t1.pods()[0].shield_cooldown > 0);
    let cmd_cd_t1 = resolve_action(&sim_cd_t1, 0, Role::Racer, PodCommand::new(10000, 4500, Action::Thrust(100)));
    assert_eq!(cmd_cd_t1.action, Action::Thrust(100));

    // boost_used blocks Boost
    let mut pod_used = sim_t1.pods()[0].clone();
    pod_used.boost_used = true;
    let sim_used = SimState::from_pods(track.clone(), vec![pod_used], MatchConfig::default());
    let cmd_used = resolve_action(&sim_used, 0, Role::Racer, PodCommand::new(10000, 4500, Action::Thrust(100)));
    assert_eq!(cmd_used.action, Action::Thrust(100));

    // d_cp1 <= 4500 blocks Boost
    let mut pod_close = PodState::new(0, 0, Vec2::new(5500.0, 4500.0), 1); // dist = 4500.0 (not > 4500)
    pod_close.has_oriented = true;
    let mut sim_close = SimState::from_pods(track.clone(), vec![pod_close], MatchConfig::default());
    sim_close.advance_turn(&[PodCommand::new(10000, 4500, Action::Thrust(0))]);
    let cmd_close = resolve_action(&sim_close, 0, Role::Racer, PodCommand::new(10000, 4500, Action::Thrust(100)));
    assert_eq!(cmd_close.action, Action::Thrust(100));

    // Turn > 0 with |theta_cp1| >= 12 deg blocks Boost
    let mut pod_ang = PodState::new(0, 0, Vec2::new(2000.0, 4500.0), 1);
    pod_ang.has_oriented = true;
    pod_ang.angle_deg = 0.0;
    let mut sim_ang = SimState::from_pods(track, vec![pod_ang], MatchConfig::default());
    // Rotate by 15 degrees so next turn |theta_cp1| ~ 15 deg >= 12 deg
    let target_15 = Vec2::new(2000.0, 4500.0) + Vec2::from_angle_deg(15.0) * 8000.0;
    sim_ang.advance_turn(&[PodCommand::new(
        target_15.x.round() as i32,
        target_15.y.round() as i32,
        Action::Thrust(0),
    )]);
    let cmd_ang = resolve_action(&sim_ang, 0, Role::Racer, PodCommand::new(10000, 4500, Action::Thrust(100)));
    assert_eq!(cmd_ang.action, Action::Thrust(100));
}

#[test]
fn shield_trigger_enforces_role_thresholds_and_racer_worsening_guard() {
    let track = test_track_for_triggers();

    // 1. Head-on collision with enemy (rel_speed > 500) worsens Racer's next-turn distance -> Shield!
    let mut racer = PodState::new(0, 0, Vec2::new(4000.0, 4500.0), 1);
    racer.has_oriented = true;
    racer.angle_deg = 0.0;
    racer.vel = Vec2::new(300.0, 0.0);

    let mut enemy_headon = PodState::new(0, 1, Vec2::new(5100.0, 4500.0), 1);
    enemy_headon.has_oriented = true;
    enemy_headon.angle_deg = 180.0;
    enemy_headon.vel = Vec2::new(-300.0, 0.0); // after thrust 100 -> (-400, 0), racer -> (400, 0), rel = 800 > 500

    let state_headon = SimState::from_pods(track.clone(), vec![racer.clone(), enemy_headon], MatchConfig::default());
    let base_racer = PodCommand::new(10000, 4500, Action::Thrust(100));
    assert_eq!(
        resolve_action(&state_headon, 0, Role::Racer, base_racer).action,
        Action::Shield
    );

    // 2. Rear-end collision (enemy pushes Racer TOWARD cp1) with rel_speed > 500 -> does NOT worsen -> NO Shield!
    let mut enemy_rear = PodState::new(0, 1, Vec2::new(3100.0, 4500.0), 1);
    enemy_rear.has_oriented = true;
    enemy_rear.angle_deg = 0.0;
    enemy_rear.vel = Vec2::new(900.0, 0.0); // enemy hits Racer from behind, pushing Racer toward cp1!
    let state_rear = SimState::from_pods(track.clone(), vec![racer.clone(), enemy_rear], MatchConfig::default());
    assert_eq!(
        resolve_action(&state_rear, 0, Role::Racer, base_racer).action,
        Action::Thrust(100)
    );

    // 3. Blocker triggers Shield at rel_speed > 450 (e.g. 480) even when Racer wouldn't (480 <= 500).
    let mut blocker = PodState::new(1, 0, Vec2::new(4000.0, 4500.0), 1);
    blocker.has_oriented = true;
    blocker.angle_deg = 0.0;
    blocker.vel = Vec2::new(180.0, 0.0); // +100 -> 280
    let mut enemy_480 = PodState::new(0, 1, Vec2::new(5000.0, 4500.0), 1);
    enemy_480.has_oriented = true;
    enemy_480.angle_deg = 180.0;
    enemy_480.vel = Vec2::new(-100.0, 0.0); // -100 -> -200, rel = 480 (in (450, 500])
    let state_480 = SimState::from_pods(track, vec![blocker, enemy_480], MatchConfig::default());
    assert_eq!(
        resolve_action(&state_480, 0, Role::Blocker, base_racer).action,
        Action::Shield
    );
    assert_eq!(
        resolve_action(&state_480, 0, Role::Racer, base_racer).action,
        Action::Thrust(100)
    );
}

#[test]
fn lookahead_coasts_allied_pods_and_avoids_phantom_collision_suppression() {
    let track = test_track_for_triggers();

    // Racer (team 0) at (4000, 4500) is eligible for Boost (dist=6000 > 4500, angle=0 < 12).
    let mut racer = PodState::new(0, 0, Vec2::new(4000.0, 4500.0), 1);
    racer.has_oriented = true;
    racer.angle_deg = 0.0;

    // Allied Blocker (team 0) sits right behind Racer pointing toward Racer.
    // Under enemy-only lookahead, ally coasts (thrust=0) and stays at 3150 (dist=850 > 800).
    // If ally erroneously assumed thrust=100, it would rear-end Racer and knock it into enemy at 4830.
    let mut ally = PodState::new(1, 0, Vec2::new(3150.0, 4500.0), 1);
    ally.has_oriented = true;
    ally.angle_deg = 0.0;

    // Enemy (team 1) holds position at 4830 after thrust=100 cancels its (-100, 0) velocity,
    // leaving an 830-unit gap (> 800) with Racer unless the ally erroneously rear-ends Racer.
    let mut enemy = PodState::new(0, 1, Vec2::new(4830.0, 4500.0), 1);
    enemy.has_oriented = true;
    enemy.angle_deg = 0.0;
    enemy.vel = Vec2::new(-100.0, 0.0);

    let state = SimState::from_pods(track, vec![racer, ally, enemy], MatchConfig::default());
    let base_cmd = PodCommand::new(10000, 4500, Action::Thrust(0));
    assert_eq!(
        resolve_action(&state, 0, Role::Racer, base_cmd).action,
        Action::Boost
    );
}

fn build_asymmetric_test_anfis_controller() -> AnfisController {
    let racer_steer_genes: Vec<f64> = (0..AnfisSpec::racer_steering().gene_count())
        .map(|i| 0.2 + ((i * 17) % 61) as f64 / 100.0)
        .collect();
    let racer_thrust_genes: Vec<f64> = (0..AnfisSpec::racer_thrust().gene_count())
        .map(|i| 0.15 + ((i * 13) % 71) as f64 / 100.0)
        .collect();
    let blocker_steer_genes: Vec<f64> = (0..AnfisSpec::blocker_steering().gene_count())
        .map(|i| 0.1 + ((i * 19) % 79) as f64 / 100.0)
        .collect();
    let blocker_thrust_genes: Vec<f64> = (0..AnfisSpec::blocker_thrust().gene_count())
        .map(|i| 0.25 + ((i * 11) % 67) as f64 / 100.0)
        .collect();

    let mut racer_genes = racer_steer_genes;
    racer_genes.extend(racer_thrust_genes);
    let mut blocker_genes = blocker_steer_genes;
    blocker_genes.extend(blocker_thrust_genes);

    AnfisController::from_genes(&racer_genes, &blocker_genes).expect("valid controller genes")
}

fn mirror_point_across_line(p: Vec2, origin: Vec2, unit_axis: Vec2) -> Vec2 {
    let d = p - origin;
    origin + unit_axis * (2.0 * d.dot(unit_axis)) - d
}

fn mirror_vec_across_axis(v: Vec2, unit_axis: Vec2) -> Vec2 {
    unit_axis * (2.0 * v.dot(unit_axis)) - v
}

fn mirror_sim_along_pod_heading(state: &SimState, pod_idx: usize) -> SimState {
    let ref_pod = &state.pods()[pod_idx];
    let origin = ref_pod.pos;
    let axis_deg = ref_pod.angle_deg;
    let unit_axis = Vec2::from_angle_deg(axis_deg);

    let mirrored_cps = state
        .track()
        .checkpoints
        .iter()
        .map(|&cp| mirror_point_across_line(cp, origin, unit_axis))
        .collect();
    let mirrored_track = Track::new(mirrored_cps, state.track().laps);

    let mirrored_pods = state
        .pods()
        .iter()
        .map(|p| {
            let mut mp = p.clone();
            mp.pos = mirror_point_across_line(p.pos, origin, unit_axis);
            mp.vel = mirror_vec_across_axis(p.vel, unit_axis);
            mp.angle_deg = wrap_deg_360(2.0 * axis_deg - p.angle_deg);
            mp
        })
        .collect();

    SimState::from_pods(mirrored_track, mirrored_pods, state.config())
}

#[test]
fn seam2_end_to_end_world_mirror_invariance_for_racer_and_blocker() {
    let ctrl = build_asymmetric_test_anfis_controller();

    // Verify gene round-trip on RoleAnfis / AnfisController
    let (rg, bg) = ctrl.to_genes();
    let rebuilt = AnfisController::from_genes(&rg, &bg.expect("blocker present")).unwrap();
    assert_eq!(ctrl, rebuilt);

    // Construct a rich asymmetric 2v2 SimState at Turn > 0 (step 1 turn first so turn == 1 and has_oriented == true).
    let track = Track::new(
        vec![
            Vec2::new(2000.0, 4500.0),
            Vec2::new(7200.0, 2900.0),
            Vec2::new(12500.0, 6300.0),
            Vec2::new(6000.0, 7400.0),
        ],
        3,
    );

    let mut p0 = PodState::new(0, 0, Vec2::new(3500.0, 4200.0), 1);
    p0.vel = Vec2::new(410.0, -180.0);
    p0.angle_deg = 37.0;
    p0.has_oriented = true;

    let mut p1 = PodState::new(1, 0, Vec2::new(4100.0, 5600.0), 1);
    p1.vel = Vec2::new(290.0, 240.0);
    p1.angle_deg = 312.0;
    p1.has_oriented = true;

    let mut e0 = PodState::new(0, 1, Vec2::new(8300.0, 4100.0), 2);
    e0.vel = Vec2::new(360.0, 210.0);
    e0.angle_deg = 25.0;
    e0.passed_checkpoints = 1;
    e0.has_oriented = true;

    let mut e1 = PodState::new(1, 1, Vec2::new(6100.0, 5000.0), 1);
    e1.vel = Vec2::new(-120.0, 310.0);
    e1.angle_deg = 140.0;
    e1.has_oriented = true;

    let orig_state = SimState::from_pods(track, vec![p0, p1, e0, e1], MatchConfig::default());

    // 1. Oblique-angle (37 deg Racer, 312 deg Blocker) world mirror invariance with full ANFIS evaluation.
    for (pod_idx, role) in [(0usize, Role::Racer), (1usize, Role::Blocker)] {
        let mir_state = mirror_sim_along_pod_heading(&orig_state, pod_idx);
        let obs_o = PodObservation::new(&orig_state, pod_idx, role);
        let obs_m = PodObservation::new(&mir_state, pod_idx, role);

        let out_o = ctrl.control_continuous(&obs_o);
        let out_m = ctrl.control_continuous(&obs_m);

        assert!(
            (out_o.delta_angle_deg + out_m.delta_angle_deg).abs() < 1e-10,
            "Seam 2 oblique mirror invariance failed for {role:?}: orig={}, mirrored={}",
            out_o.delta_angle_deg,
            out_m.delta_angle_deg
        );
        assert_eq!(
            out_o.thrust, out_m.thrust,
            "Seam 2 thrust mirror invariance failed for {role:?}"
        );
        assert!(
            out_o.delta_angle_deg.abs() > 1e-3,
            "expected non-trivial steering for {role:?}"
        );
        assert!(out_o.delta_angle_deg.abs() <= 18.0 + 1e-12);

        let cmd_o = ctrl.decide(&obs_o);
        let cmd_m = ctrl.decide(&obs_m);
        assert_eq!(cmd_o.action, cmd_m.action);
    }

    // 2. Axis-aligned post-turn (turn == 1) exact world mirror invariance through SimState::advance_turn.
    let axis_track = Track::new(
        vec![
            Vec2::new(2000.0, 4500.0),
            Vec2::new(8000.0, 2900.0),
            Vec2::new(13000.0, 6200.0),
            Vec2::new(6000.0, 7400.0),
        ],
        3,
    );
    let mut ap0 = PodState::new(0, 0, Vec2::new(3500.0, 4500.0), 1);
    ap0.vel = Vec2::new(400.0, -180.0);
    ap0.angle_deg = 0.0;
    ap0.has_oriented = true;

    let mut ap1 = PodState::new(1, 0, Vec2::new(4100.0, 5600.0), 1);
    ap1.vel = Vec2::new(280.0, 220.0);
    ap1.angle_deg = 90.0;
    ap1.has_oriented = true;

    let mut ae0 = PodState::new(0, 1, Vec2::new(8300.0, 4100.0), 2);
    ae0.vel = Vec2::new(360.0, 210.0);
    ae0.angle_deg = 25.0;
    ae0.passed_checkpoints = 1;
    ae0.has_oriented = true;

    let mut ae1 = PodState::new(1, 1, Vec2::new(6100.0, 5000.0), 1);
    ae1.vel = Vec2::new(-120.0, 310.0);
    ae1.angle_deg = 140.0;
    ae1.has_oriented = true;

    let axis_base = SimState::from_pods(axis_track, vec![ap0, ap1, ae0, ae1], MatchConfig::default());
    for (pod_idx, role) in [(0usize, Role::Racer), (1usize, Role::Blocker)] {
        let mut s_orig = axis_base.clone();
        let mut s_mir = mirror_sim_along_pod_heading(&s_orig, pod_idx);
        let step_hold = |s: &SimState| -> Vec<PodCommand> {
            s.pods()
                .iter()
                .map(|p| {
                    let t = p.pos + Vec2::from_angle_deg(p.angle_deg) * 8000.0;
                    PodCommand::new(t.x.round() as i32, t.y.round() as i32, Action::Thrust(50))
                })
                .collect()
        };
        let cmds_o = step_hold(&s_orig);
        let cmds_m = step_hold(&s_mir);
        s_orig.advance_turn(&cmds_o);
        s_mir.advance_turn(&cmds_m);
        assert_eq!(s_orig.turn(), 1);
        assert_eq!(s_mir.turn(), 1);

        let obs_o = PodObservation::new(&s_orig, pod_idx, role);
        let obs_m = PodObservation::new(&s_mir, pod_idx, role);
        let out_o = ctrl.control_continuous(&obs_o);
        let out_m = ctrl.control_continuous(&obs_m);
        assert!(
            (out_o.delta_angle_deg + out_m.delta_angle_deg).abs() < 1e-12,
            "Seam 2 stepped mirror invariance failed for {role:?}: orig={}, mirrored={}",
            out_o.delta_angle_deg,
            out_m.delta_angle_deg
        );
        assert_eq!(out_o.thrust, out_m.thrust);
    }

    // Also test exact straight-line zero-drift at Center MF via SugenoAnfis sanity + TeamController 2v2 stepping
    let tracks = generate_training_tracks();
    let mut sim = SimState::new_2v2(tracks[0].clone(), MatchConfig::default());
    let mut team0 = TeamController::uniform(0, ctrl.clone());
    let mut team1 = TeamController::uniform(1, ctrl);
    for _ in 0..10 {
        let mut all_cmds = vec![PodCommand::new(0, 0, Action::Thrust(0)); sim.pods().len()];
        for (idx, cmd) in team0.decide_team(&sim) {
            all_cmds[idx] = cmd;
        }
        for (idx, cmd) in team1.decide_team(&sim) {
            all_cmds[idx] = cmd;
        }
        sim.advance_turn(&all_cmds);
    }
    assert_eq!(sim.turn(), 10);
}

#[test]
fn blind_lap1_sets_cp2_equal_cp1_and_zero_theta_next_until_lap2() {
    let track = Track::new(
        vec![
            Vec2::new(2000.0, 4500.0),
            Vec2::new(8000.0, 4500.0),
            Vec2::new(8000.0, 8000.0),
        ],
        3,
    );
    let mut pod = PodState::new(0, 0, Vec2::new(3000.0, 4500.0), 1);
    pod.angle_deg = 0.0;
    pod.has_oriented = true;
    pod.passed_checkpoints = 2; // still Lap 1 (< 3 checkpoints)

    let state_lap1 = SimState::from_pods(track.clone(), vec![pod.clone()], MatchConfig::default());
    let obs_blind_l1 = PodObservation::new(&state_lap1, 0, Role::Racer).with_blind_lap1(true);
    assert_eq!(obs_blind_l1.cp2(), obs_blind_l1.cp1());
    let feat_l1 = obs_blind_l1.racer_features();
    assert_eq!(feat_l1.theta_next_norm, 0.0);

    // Lap 2 (passed_checkpoints >= 3) restores full cp2 lookahead.
    pod.passed_checkpoints = 3;
    let state_lap2 = SimState::from_pods(track, vec![pod], MatchConfig::default());
    let obs_blind_l2 = PodObservation::new(&state_lap2, 0, Role::Racer).with_blind_lap1(true);
    assert_ne!(obs_blind_l2.cp2(), obs_blind_l2.cp1());
    let feat_l2 = obs_blind_l2.racer_features();
    assert!(feat_l2.theta_next_norm > 0.4);
}
