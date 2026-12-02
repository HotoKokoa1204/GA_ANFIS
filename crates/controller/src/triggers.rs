use core::cmp::Ordering;
use sim::{Action, PodCommand, PodState, SimState, Vec2, MAX_THRUST};

use crate::features::signed_angle_rad;
use crate::role::{compare_race_progress, Role};

/// Minimum relative impact speed to trigger `Shield` for a **Blocker** Pod.
pub const BLOCKER_SHIELD_REL_SPEED: f64 = 450.0;

/// Minimum relative impact speed to trigger `Shield` for a **Racer** Pod.
pub const RACER_SHIELD_REL_SPEED: f64 = 500.0;

/// Minimum distance to next Checkpoint required to trigger `Boost`.
pub const BOOST_MIN_DIST: f64 = 4500.0;

/// Maximum absolute angle error (degrees) allowed on Turn > 0 to trigger `Boost`.
pub const BOOST_MAX_ANGLE_DEG: f64 = 12.0;

const LOOKAHEAD_PROJ_DIST: f64 = 8000.0;

/// Applies the shared deterministic `Boost` / `Shield` trigger rules to a continuous-control
/// `base_cmd` using exact 1-step `sim` collision lookahead.
///
/// Assumes enemy Pods maintain their current heading with `thrust = 100` while allied Pods coast
/// with `thrust = 0`.
pub fn resolve_action(
    state: &SimState,
    pod_idx: usize,
    role: Role,
    base_cmd: PodCommand,
) -> PodCommand {
    let pods = state.pods();
    let my_pod = &pods[pod_idx];
    let my_team = my_pod.team;
    let checkpoints = &state.track().checkpoints;

    // 1-step lookahead simulation: our pod executes `base_cmd`, enemies hold heading at thrust 100,
    // and allied pods coast at thrust 0.
    let mut lookahead = state.clone();
    let mut cmds = Vec::with_capacity(pods.len());
    for (idx, pod) in pods.iter().enumerate() {
        if idx == pod_idx {
            cmds.push(base_cmd);
        } else {
            let thrust = if pod.team != my_team { MAX_THRUST } else { 0 };
            cmds.push(maintain_heading_command(pod, thrust));
        }
    }
    let turn_res = lookahead.advance_turn(&cmds);

    let mut max_enemy_rel_speed: Option<f64> = None;
    for col in &turn_res.events.collisions {
        let other_idx = if col.pod_a == pod_idx {
            col.pod_b
        } else if col.pod_b == pod_idx {
            col.pod_a
        } else {
            continue;
        };
        if pods[other_idx].team != my_team {
            max_enemy_rel_speed = Some(match max_enemy_rel_speed {
                Some(cur) => cur.max(col.relative_speed),
                None => col.relative_speed,
            });
        }
    }

    if let Some(rel_speed) = max_enemy_rel_speed {
        if my_pod.shield_cooldown == 0 {
            let should_shield = match role {
                Role::Blocker => rel_speed > BLOCKER_SHIELD_REL_SPEED,
                Role::Racer => {
                    rel_speed > RACER_SHIELD_REL_SPEED
                        && unshielded_collision_worsens_progress(
                            state,
                            my_pod,
                            &lookahead.pods()[pod_idx],
                            base_cmd,
                        )
                }
            };
            if should_shield {
                return PodCommand::new(base_cmd.target_x, base_cmd.target_y, Action::Shield);
            }
        }
        return base_cmd;
    }

    // No enemy collision predicted: check Boost trigger for Racer.
    if role == Role::Racer && !my_pod.boost_used && my_pod.shield_cooldown == 0 && !checkpoints.is_empty()
    {
        let cp1 = checkpoints[my_pod.next_checkpoint_id % checkpoints.len()];
        let to_cp1 = cp1 - my_pod.pos;
        let d_cp1 = to_cp1.norm();
        let heading = Vec2::from_angle_deg(my_pod.angle_deg);
        let theta_cp1_deg = signed_angle_rad(heading, to_cp1).to_degrees().abs();

        if d_cp1 > BOOST_MIN_DIST && (state.turn() == 0 || theta_cp1_deg < BOOST_MAX_ANGLE_DEG) {
            return PodCommand::new(base_cmd.target_x, base_cmd.target_y, Action::Boost);
        }
    }

    base_cmd
}

#[inline]
fn maintain_heading_command(pod: &PodState, thrust: i32) -> PodCommand {
    let target = pod.pos + Vec2::from_angle_deg(pod.angle_deg) * LOOKAHEAD_PROJ_DIST;
    PodCommand::new(
        target.x.round() as i32,
        target.y.round() as i32,
        Action::Thrust(thrust),
    )
}

fn unshielded_collision_worsens_progress(
    state: &SimState,
    my_pod: &PodState,
    after_collision_pod: &PodState,
    base_cmd: PodCommand,
) -> bool {
    let mut solo_sim = SimState::from_pods(
        state.track().clone(),
        vec![my_pod.clone()],
        state.config(),
    );
    solo_sim.advance_turn(&[base_cmd]);
    let no_collision_pod = &solo_sim.pods()[0];
    compare_race_progress(
        after_collision_pod,
        no_collision_pod,
        &state.track().checkpoints,
    ) == Ordering::Less
}
