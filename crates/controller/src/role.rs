use core::cmp::Ordering;
use sim::{PodState, Vec2};

/// Distance advantage (units) required for a trailing Pod to take over the Racer role
/// when `passed_checkpoints` are tied (ADR-0001).
pub const ROLE_HYSTERESIS_DIST: f64 = 250.0;

/// Dynamic tactical role assigned to each Pod on a team every Turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Role {
    Racer,
    Blocker,
}

/// Compares two Pods by Race Progress: higher `passed_checkpoints`, then smaller distance to
/// next Checkpoint.
pub fn compare_race_progress(a: &PodState, b: &PodState, checkpoints: &[Vec2]) -> Ordering {
    match a.passed_checkpoints.cmp(&b.passed_checkpoints) {
        Ordering::Equal => {
            let da = dist_to_next_checkpoint(a, checkpoints);
            let db = dist_to_next_checkpoint(b, checkpoints);
            // Smaller distance = greater Race Progress.
            db.total_cmp(&da)
        }
        ord => ord,
    }
}

/// Returns the Pod leading in Race Progress from `pods` (tie-breaking on `id == 0` / earliest).
pub fn leading_pod<'a>(pods: &[&'a PodState], checkpoints: &[Vec2]) -> Option<&'a PodState> {
    pods.iter().copied().max_by(|a, b| {
        compare_race_progress(a, b, checkpoints).then_with(|| b.id.cmp(&a.id))
    })
}

/// Stateful per-team dynamic role assigner enforcing Turn 0 `pod_id = 0` default and
/// `250`-unit tied-checkpoint hysteresis.
#[derive(Debug, Clone, Default)]
pub struct RoleAssigner {
    current_racer_id: Option<usize>,
}

impl RoleAssigner {
    pub const fn new() -> Self {
        Self {
            current_racer_id: None,
        }
    }

    pub fn reset(&mut self) {
        self.current_racer_id = None;
    }

    pub const fn current_racer_id(&self) -> Option<usize> {
        self.current_racer_id
    }

    /// Assigns `[Role; 2]` corresponding to `[team_pods[0], team_pods[1]]`.
    pub fn assign(
        &mut self,
        turn: usize,
        team_pods: [&PodState; 2],
        checkpoints: &[Vec2],
    ) -> [Role; 2] {
        let [p0, p1] = team_pods;

        if turn == 0 || self.current_racer_id.is_none() {
            let racer_idx = if turn == 0 {
                if p1.id == 0 && p0.id != 0 { 1 } else { 0 }
            } else if compare_race_progress(p1, p0, checkpoints) == Ordering::Greater {
                1
            } else {
                0
            };
            self.current_racer_id = Some(team_pods[racer_idx].id);
            return if racer_idx == 0 {
                [Role::Racer, Role::Blocker]
            } else {
                [Role::Blocker, Role::Racer]
            };
        }

        let cur_id = self.current_racer_id.unwrap();
        let (cur_idx, other_idx) = if p0.id == cur_id {
            (0, 1)
        } else if p1.id == cur_id {
            (1, 0)
        } else {
            let lead_idx = if compare_race_progress(p1, p0, checkpoints) == Ordering::Greater {
                1
            } else {
                0
            };
            self.current_racer_id = Some(team_pods[lead_idx].id);
            return if lead_idx == 0 {
                [Role::Racer, Role::Blocker]
            } else {
                [Role::Blocker, Role::Racer]
            };
        };

        let cur = team_pods[cur_idx];
        let other = team_pods[other_idx];

        let should_swap = if other.passed_checkpoints > cur.passed_checkpoints {
            true
        } else if other.passed_checkpoints < cur.passed_checkpoints {
            false
        } else {
            let d_cur = dist_to_next_checkpoint(cur, checkpoints);
            let d_other = dist_to_next_checkpoint(other, checkpoints);
            d_cur - d_other >= ROLE_HYSTERESIS_DIST
        };

        let racer_idx = if should_swap { other_idx } else { cur_idx };
        self.current_racer_id = Some(team_pods[racer_idx].id);
        if racer_idx == 0 {
            [Role::Racer, Role::Blocker]
        } else {
            [Role::Blocker, Role::Racer]
        }
    }
}

#[inline]
pub(crate) fn dist_to_next_checkpoint(pod: &PodState, checkpoints: &[Vec2]) -> f64 {
    if checkpoints.is_empty() {
        return 0.0;
    }
    let cp = checkpoints[pod.next_checkpoint_id % checkpoints.len()];
    pod.pos.dist(cp)
}
