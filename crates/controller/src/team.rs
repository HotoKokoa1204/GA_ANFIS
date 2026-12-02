use sim::{PodCommand, SimState};

use crate::controller::{Controller, PodObservation};
use crate::role::{Role, RoleAssigner};

/// Orchestrates dynamic per-Turn role assignment and command generation for a 1- or 2-Pod team.
#[derive(Debug, Clone)]
pub struct TeamController<R, B> {
    team: usize,
    racer: R,
    blocker: B,
    assigner: RoleAssigner,
}

impl<C: Controller + Clone> TeamController<C, C> {
    /// Creates a [`TeamController`] where the same controller handles both Racer and Blocker roles.
    pub fn uniform(team: usize, controller: C) -> Self {
        Self {
            team,
            racer: controller.clone(),
            blocker: controller,
            assigner: RoleAssigner::new(),
        }
    }
}

impl<R: Controller, B: Controller> TeamController<R, B> {
    /// Creates a [`TeamController`] with separate Racer and Blocker controllers (useful for mixed
    /// opponent pools such as Stage 1 Racer + rule-based Blocker).
    pub fn new(team: usize, racer: R, blocker: B) -> Self {
        Self {
            team,
            racer,
            blocker,
            assigner: RoleAssigner::new(),
        }
    }

    pub const fn team(&self) -> usize {
        self.team
    }

    pub const fn racer(&self) -> &R {
        &self.racer
    }

    pub const fn blocker(&self) -> &B {
        &self.blocker
    }

    pub const fn role_assigner(&self) -> &RoleAssigner {
        &self.assigner
    }

    pub fn reset(&mut self) {
        self.assigner.reset();
    }

    /// Assigns roles for this team's Pods and returns `(pod_idx, PodCommand)` for each Pod.
    pub fn decide_team(&mut self, state: &SimState) -> Vec<(usize, PodCommand)> {
        let pods = state.pods();
        let indices: Vec<usize> = pods
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p.team == self.team).then_some(i))
            .collect();

        match indices.as_slice() {
            [] => Vec::new(),
            &[idx] => {
                let obs = PodObservation::new(state, idx, Role::Racer);
                vec![(idx, self.racer.decide(&obs))]
            }
            &[i0, i1] => {
                let roles = self.assigner.assign(
                    state.turn(),
                    [&pods[i0], &pods[i1]],
                    &state.track().checkpoints,
                );
                let cmd0 = self.decide_for_role(state, i0, roles[0]);
                let cmd1 = self.decide_for_role(state, i1, roles[1]);
                vec![(i0, cmd0), (i1, cmd1)]
            }
            many => many
                .iter()
                .map(|&idx| {
                    let obs = PodObservation::new(state, idx, Role::Racer);
                    (idx, self.racer.decide(&obs))
                })
                .collect(),
        }
    }

    #[inline]
    fn decide_for_role(&self, state: &SimState, pod_idx: usize, role: Role) -> PodCommand {
        let obs = PodObservation::new(state, pod_idx, role);
        match role {
            Role::Racer => self.racer.decide(&obs),
            Role::Blocker => self.blocker.decide(&obs),
        }
    }
}
