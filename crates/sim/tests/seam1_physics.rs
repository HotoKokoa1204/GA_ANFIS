use sim::{
    Action, FinishReason, MatchConfig, MatchStatus, PodCommand, PodState, SimState, Track, Vec2,
};

#[test]
fn turn0_unrestricted_y_down_rotation_and_truncation_order() {
    let track = Track::new(
        vec![
            Vec2::new(5000.0, 5000.0),
            Vec2::new(12000.0, 5000.0),
            Vec2::new(12000.0, 2000.0),
        ],
        3,
    );
    let pod = PodState::new(0, 0, Vec2::new(5000.0, 5000.0), 1);
    let mut sim = SimState::from_pods(track, vec![pod], MatchConfig::default());

    // Turn 0: target straight down (5000, 10000) -> 90 deg in Y-down coordinates.
    let cmd0 = PodCommand::new(5000, 10000, Action::Thrust(10));
    let res0 = sim.advance_turn(&[cmd0]);
    assert!(res0.events.collisions.is_empty());

    let p0 = &sim.pods()[0];
    assert!((p0.angle_deg - 90.0).abs() < 1e-9, "Turn 0 must rotate freely to 90 deg, got {}", p0.angle_deg);
    assert_eq!(p0.pos, Vec2::new(5000.0, 5010.0));
    // 10 * 0.85 = 8.5 -> trunc = 8.0 (not 9.0)
    assert_eq!(p0.vel, Vec2::new(0.0, 8.0));

    // Turn 1: target right (10000, 5010) -> 0 deg, clamped by -18 deg from 90 -> 72 deg.
    let cmd1 = PodCommand::new(10000, 5010, Action::Thrust(0));
    sim.advance_turn(&[cmd1]);

    let p1 = &sim.pods()[0];
    assert!((p1.angle_deg - 72.0).abs() < 1e-9, "Turn 1 must clamp rotation to -18 deg -> 72 deg, got {}", p1.angle_deg);
    assert_eq!(p1.pos, Vec2::new(5000.0, 5018.0));
    // 8 * 0.85 = 6.8 -> trunc = 6.0 (not 7.0)
    assert_eq!(p1.vel, Vec2::new(0.0, 6.0));
}

#[test]
fn continuous_sub_turn_elastic_collision() {
    let track = Track::new(
        vec![Vec2::new(1000.0, 1000.0), Vec2::new(14000.0, 1000.0), Vec2::new(14000.0, 8000.0)],
        3,
    );
    let mut pod0 = PodState::new(0, 0, Vec2::new(4500.0, 5000.0), 1);
    pod0.vel = Vec2::new(500.0, 0.0);
    pod0.has_oriented = true;
    let mut pod1 = PodState::new(1, 1, Vec2::new(5800.0, 5000.0), 1);
    pod1.vel = Vec2::new(-500.0, 0.0);
    pod1.angle_deg = 180.0;
    pod1.has_oriented = true;

    let mut sim = SimState::from_pods(track, vec![pod0, pod1], MatchConfig::default());
    let res = sim.advance_turn(&[
        PodCommand::new(10000, 5000, Action::Thrust(0)),
        PodCommand::new(0, 5000, Action::Thrust(0)),
    ]);

    assert_eq!(res.events.collisions.len(), 1);
    let col = &res.events.collisions[0];
    assert!((col.t - 0.5).abs() < 1e-9, "expected collision at t=0.5, got {}", col.t);
    assert!((col.relative_speed - 1000.0).abs() < 1e-9);

    assert_eq!(sim.pods()[0].pos, Vec2::new(4500.0, 5000.0));
    assert_eq!(sim.pods()[1].pos, Vec2::new(5800.0, 5000.0));
    assert_eq!(sim.pods()[0].vel, Vec2::new(-425.0, 0.0));
    assert_eq!(sim.pods()[1].vel, Vec2::new(425.0, 0.0));
}

#[test]
fn collision_applies_minimum_impulse_120() {
    let track = Track::new(
        vec![Vec2::new(1000.0, 1000.0), Vec2::new(14000.0, 1000.0), Vec2::new(14000.0, 8000.0)],
        3,
    );
    let mut pod0 = PodState::new(0, 0, Vec2::new(4500.0, 5000.0), 1);
    pod0.vel = Vec2::new(10.0, 0.0);
    pod0.has_oriented = true;
    let mut pod1 = PodState::new(1, 1, Vec2::new(5310.0, 5000.0), 1);
    pod1.vel = Vec2::new(-10.0, 0.0);
    pod1.angle_deg = 180.0;
    pod1.has_oriented = true;

    let mut sim = SimState::from_pods(track, vec![pod0, pod1], MatchConfig::default());
    let res = sim.advance_turn(&[
        PodCommand::new(10000, 5000, Action::Thrust(0)),
        PodCommand::new(0, 5000, Action::Thrust(0)),
    ]);

    assert_eq!(res.events.collisions.len(), 1);
    assert!((res.events.collisions[0].t - 0.5).abs() < 1e-9);
    // At t=0.5: pod0 at 4505, pod1 at 5305. Post-bounce v = +/-120, move 0.5 turns -> 4445 and 5365.
    assert_eq!(sim.pods()[0].pos, Vec2::new(4445.0, 5000.0));
    assert_eq!(sim.pods()[1].pos, Vec2::new(5365.0, 5000.0));
    // (+/-120 * 0.85).trunc() = +/-102
    assert_eq!(sim.pods()[0].vel, Vec2::new(-102.0, 0.0));
    assert_eq!(sim.pods()[1].vel, Vec2::new(102.0, 0.0));
}

#[test]
fn shield_zero_thrust_on_activation_and_exact_3_turn_lockout() {
    let track = Track::new(
        vec![Vec2::new(1000.0, 5000.0), Vec2::new(14000.0, 5000.0), Vec2::new(14000.0, 2000.0)],
        3,
    );
    let pod = PodState::new(0, 0, Vec2::new(1000.0, 5000.0), 1);
    let mut sim = SimState::from_pods(track, vec![pod], MatchConfig::default());

    // Activation turn (Turn 0): 0 thrust, cooldown becomes 3.
    sim.advance_turn(&[PodCommand::new(5000, 5000, Action::Shield)]);
    assert_eq!(sim.pods()[0].pos, Vec2::new(1000.0, 5000.0));
    assert_eq!(sim.pods()[0].vel, Vec2::ZERO);
    assert_eq!(sim.pods()[0].shield_cooldown, 3);

    // Lockout turn 1/3: Thrust(100) ignored.
    sim.advance_turn(&[PodCommand::new(5000, 5000, Action::Thrust(100))]);
    assert_eq!(sim.pods()[0].vel, Vec2::ZERO);
    assert_eq!(sim.pods()[0].shield_cooldown, 2);

    // Lockout turn 2/3: Boost ignored and NOT consumed.
    sim.advance_turn(&[PodCommand::new(5000, 5000, Action::Boost)]);
    assert_eq!(sim.pods()[0].vel, Vec2::ZERO);
    assert!(!sim.pods()[0].boost_used);
    assert_eq!(sim.pods()[0].shield_cooldown, 1);

    // Lockout turn 3/3: Thrust(100) ignored.
    sim.advance_turn(&[PodCommand::new(5000, 5000, Action::Thrust(100))]);
    assert_eq!(sim.pods()[0].vel, Vec2::ZERO);
    assert_eq!(sim.pods()[0].shield_cooldown, 0);

    // Turn 4: engine unlocked!
    sim.advance_turn(&[PodCommand::new(5000, 5000, Action::Thrust(100))]);
    assert_eq!(sim.pods()[0].pos, Vec2::new(1100.0, 5000.0));
    assert_eq!(sim.pods()[0].vel, Vec2::new(85.0, 0.0));
}

#[test]
fn shield_tenfold_collision_mass() {
    let track = Track::new(
        vec![Vec2::new(1000.0, 1000.0), Vec2::new(14000.0, 1000.0), Vec2::new(14000.0, 8000.0)],
        3,
    );
    let mut pod0 = PodState::new(0, 0, Vec2::new(4500.0, 5000.0), 1);
    pod0.vel = Vec2::new(500.0, 0.0);
    pod0.has_oriented = true;
    let mut pod1 = PodState::new(1, 1, Vec2::new(5800.0, 5000.0), 1);
    pod1.vel = Vec2::new(-500.0, 0.0);
    pod1.angle_deg = 180.0;
    pod1.has_oriented = true;

    let mut sim = SimState::from_pods(track, vec![pod0, pod1], MatchConfig::default());
    let res = sim.advance_turn(&[
        PodCommand::new(10000, 5000, Action::Shield),
        PodCommand::new(0, 5000, Action::Thrust(0)),
    ]);

    assert_eq!(res.events.collisions.len(), 1);
    assert_eq!(sim.pods()[0].pos, Vec2::new(4909.0, 5000.0));
    assert_eq!(sim.pods()[1].pos, Vec2::new(6209.0, 5000.0));
    assert_eq!(sim.pods()[0].vel, Vec2::new(270.0, 0.0));
    assert_eq!(sim.pods()[1].vel, Vec2::new(1120.0, 0.0));
}

#[test]
fn boost_single_use_650_impulse_and_exhaustion() {
    let track = Track::new(
        vec![Vec2::new(1000.0, 5000.0), Vec2::new(14000.0, 5000.0), Vec2::new(14000.0, 2000.0)],
        3,
    );
    let pod = PodState::new(0, 0, Vec2::new(1000.0, 5000.0), 1);
    let mut sim = SimState::from_pods(track, vec![pod], MatchConfig::default());

    // First Boost: 650 impulse.
    sim.advance_turn(&[PodCommand::new(14000, 5000, Action::Boost)]);
    assert!(sim.pods()[0].boost_used);
    assert_eq!(sim.pods()[0].pos, Vec2::new(1650.0, 5000.0));
    // (650 * 0.85).trunc() = 552.5 -> 552
    assert_eq!(sim.pods()[0].vel, Vec2::new(552.0, 0.0));

    // Second Boost: exhausted -> falls back to max normal thrust (100), NOT 650.
    sim.advance_turn(&[PodCommand::new(14000, 5000, Action::Boost)]);
    // 1650 + 552 + 100 = 2302
    assert_eq!(sim.pods()[0].pos, Vec2::new(2302.0, 5000.0));
    // (652 * 0.85).trunc() = 554.2 -> 554
    assert_eq!(sim.pods()[0].vel, Vec2::new(554.0, 0.0));
}

#[test]
fn checkpoint_sub_turn_entry_fraction_t() {
    let track = Track::new(
        vec![
            Vec2::new(5000.0, 5000.0),
            Vec2::new(5800.0, 5000.0),
            Vec2::new(12000.0, 2000.0),
        ],
        3,
    );
    let mut pod = PodState::new(0, 0, Vec2::new(5000.0, 5000.0), 1);
    pod.vel = Vec2::new(400.0, 0.0);
    pod.has_oriented = true;

    let mut sim = SimState::from_pods(track, vec![pod], MatchConfig::default());
    let res = sim.advance_turn(&[PodCommand::new(10000, 5000, Action::Thrust(0))]);

    assert_eq!(res.status, MatchStatus::Ongoing);
    assert_eq!(res.events.checkpoint_crossings.len(), 1);
    let crossing = &res.events.checkpoint_crossings[0];
    assert_eq!(crossing.checkpoint_id, 1);
    assert!((crossing.t - 0.5).abs() < 1e-9, "expected entry at t=0.5, got {}", crossing.t);
    assert_eq!(sim.pods()[0].passed_checkpoints, 1);
    assert_eq!(sim.pods()[0].next_checkpoint_id, 2);
}

#[test]
fn three_lap_victory_detection_and_final_fraction() {
    let track = Track::new(
        vec![
            Vec2::new(3000.0, 5000.0),
            Vec2::new(6000.0, 5000.0),
            Vec2::new(9000.0, 5000.0),
        ],
        3,
    );
    let mut sim = SimState::new_solo(track.clone(), MatchConfig::default());
    let mut final_res = None;

    for _ in 0..300 {
        let pod = &sim.pods()[0];
        let cp = track.checkpoints[pod.next_checkpoint_id];
        let res = sim.advance_turn(&[PodCommand::new(cp.x as i32, cp.y as i32, Action::Thrust(100))]);
        if let MatchStatus::Finished { .. } = res.status {
            final_res = Some(res);
            break;
        }
    }

    let res = final_res.expect("pod should complete 3 laps within 300 turns");
    assert_eq!(sim.pods()[0].passed_checkpoints, 9);
    match res.status {
        MatchStatus::Finished {
            winner,
            reason,
            finish_turn,
            finish_fraction,
        } => {
            assert_eq!(winner, Some(0));
            assert_eq!(reason, FinishReason::CompletedLaps);
            assert_eq!(finish_turn, res.turn);
            assert!((0.0..=1.0).contains(&finish_fraction));
        }
        MatchStatus::Ongoing => unreachable!(),
    }
}

#[test]
fn timeout_100_turns_without_checkpoint_defeat_and_reset() {
    let track = Track::new(
        vec![
            Vec2::new(2000.0, 5000.0),
            Vec2::new(3000.0, 5000.0),
            Vec2::new(12000.0, 5000.0),
        ],
        3,
    );
    let pod = PodState::new(0, 0, Vec2::new(2000.0, 5000.0), 1);
    let mut sim = SimState::from_pods(track, vec![pod], MatchConfig::default());

    for t in 0..99 {
        let res = sim.advance_turn(&[PodCommand::new(3000, 5000, Action::Thrust(0))]);
        assert_eq!(res.status, MatchStatus::Ongoing, "should not time out at turn {}", t);
    }

    let res100 = sim.advance_turn(&[PodCommand::new(3000, 5000, Action::Thrust(0))]);
    assert_eq!(
        res100.status,
        MatchStatus::Finished {
            winner: None,
            reason: FinishReason::Timeout,
            finish_turn: 99,
            finish_fraction: 1.0,
        }
    );

    // Now test timeout reset: 2v2 where team 0 crosses cp 1 once and team 1 stays idle -> team 0 wins on turn 99.
    let track2 = Track::new(
        vec![
            Vec2::new(2000.0, 5000.0),
            Vec2::new(3000.0, 5000.0),
            Vec2::new(12000.0, 5000.0),
        ],
        3,
    );
    let mut sim2 = SimState::new_2v2(track2.clone(), MatchConfig::default());
    let mut outcome = MatchStatus::Ongoing;
    for _ in 0..105 {
        let t0_thrust = if sim2.pods()[0].passed_checkpoints == 0 { 100 } else { 0 };
        let cmds = vec![
            PodCommand::new(3000, 5000, Action::Thrust(t0_thrust)),
            PodCommand::new(2000, 5000, Action::Thrust(0)),
            PodCommand::new(2000, 5000, Action::Thrust(0)),
            PodCommand::new(2000, 5000, Action::Thrust(0)),
        ];
        let res = sim2.advance_turn(&cmds);
        if matches!(res.status, MatchStatus::Finished { .. }) {
            outcome = res.status;
            break;
        }
    }
    assert_eq!(
        outcome,
        MatchStatus::Finished {
            winner: Some(0),
            reason: FinishReason::Timeout,
            finish_turn: 99,
            finish_fraction: 1.0,
        }
    );
}
