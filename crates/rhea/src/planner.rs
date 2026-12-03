use std::time::Instant;

use controller::{Controller, PodObservation, Role, RoleAssigner};
use sim::{wrap_deg_360, Action, PodCommand, PodState, SimState, Track, Vec2, Xorshift64, MAX_TURN_DEG};

use crate::value::ValueAnfis;

/// Default lookahead horizon (turns).
pub const HORIZON: usize = 5;

/// Discrete special action slot searched directly inside RHEA candidate plans.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpecialAction {
    #[default]
    None,
    Boost,
    Shield,
}

/// Single-turn encoded control step for one Pod inside a RHEA horizon sequence.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepAction {
    pub delta_angle_deg: f64,
    pub thrust: i32,
    pub special: SpecialAction,
}

impl StepAction {
    pub const fn new(delta_angle_deg: f64, thrust: i32, special: SpecialAction) -> Self {
        Self {
            delta_angle_deg,
            thrust,
            special,
        }
    }

    pub fn from_pod_command(pod: &PodState, cmd: &PodCommand, max_thrust: i32) -> Self {
        let delta = Vec2::new(cmd.target_x as f64, cmd.target_y as f64) - pod.pos;
        let desired_angle = if delta.norm_sq() > 1e-12 {
            delta.angle_deg()
        } else {
            pod.angle_deg
        };
        let diff = sim::wrap_deg_signed(desired_angle - pod.angle_deg);
        let delta_angle_deg = if pod.has_oriented {
            diff.clamp(-MAX_TURN_DEG, MAX_TURN_DEG)
        } else {
            diff
        };
        let (thrust, special) = match cmd.action {
            Action::Thrust(t) => (t.clamp(0, max_thrust), SpecialAction::None),
            Action::Boost => (max_thrust, SpecialAction::Boost),
            Action::Shield => (0, SpecialAction::Shield),
        };
        Self {
            delta_angle_deg,
            thrust,
            special,
        }
    }

    pub fn to_pod_command(self, pod: &PodState, max_thrust: i32, team_boost_avail: bool) -> PodCommand {
        let target_ang = if pod.has_oriented {
            wrap_deg_360(pod.angle_deg + self.delta_angle_deg.clamp(-MAX_TURN_DEG, MAX_TURN_DEG))
        } else {
            wrap_deg_360(pod.angle_deg + self.delta_angle_deg)
        };
        let target = pod.pos + Vec2::from_angle_deg(target_ang) * 8_000.0;
        let action = if pod.shield_cooldown > 0 {
            Action::Thrust(0)
        } else {
            match self.special {
                SpecialAction::Boost if team_boost_avail && !pod.boost_used => Action::Boost,
                SpecialAction::Shield => Action::Shield,
                _ => Action::Thrust(self.thrust.clamp(0, max_thrust)),
            }
        };
        PodCommand::new(target.x.round() as i32, target.y.round() as i32, action)
    }
}

/// RHEA search termination budget: deterministic rollout count (offline proxy training)
/// or wall-clock millisecond cap (online 50 ms anytime mode).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SearchBudget {
    Rollouts(usize),
    TimeMillis(u64),
}

/// Configuration for [`RheaPlanner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RheaConfig {
    pub horizon: usize,
    pub population_size: usize,
    pub budget: SearchBudget,
    pub seed: u64,
    /// Must be `true` on 1v1 Lap 1 when only 1 checkpoint is known so RHEA disables 3-lap
    /// victory override and stops counting repeat crossings on that single checkpoint.
    pub blind_lap1_single_cp: bool,
}

impl Default for RheaConfig {
    fn default() -> Self {
        Self {
            horizon: HORIZON,
            population_size: 6,
            budget: SearchBudget::Rollouts(40),
            seed: 0x5248_4541_0001,
            blind_lap1_single_cp: false,
        }
    }
}

/// Pure-`std` Rolling Horizon Evolutionary Algorithm planner for 1v1 and 2v2 Pod racing.
#[derive(Debug, Clone)]
pub struct RheaPlanner<R, B, OR, OB> {
    my_racer: R,
    my_blocker: B,
    opp_racer: OR,
    opp_blocker: OB,
    value_fn: ValueAnfis,
    config: RheaConfig,
    prev_plan: Vec<Vec<StepAction>>,
    rng: Xorshift64,
}

impl<R, B, OR, OB> RheaPlanner<R, B, OR, OB>
where
    R: Controller,
    B: Controller,
    OR: Controller,
    OB: Controller,
{
    pub fn new(
        my_racer: R,
        my_blocker: B,
        opp_racer: OR,
        opp_blocker: OB,
        value_fn: ValueAnfis,
        config: RheaConfig,
    ) -> Self {
        assert!(config.horizon >= 1, "RHEA horizon must be >= 1");
        assert!(config.population_size >= 2, "RHEA population_size must be >= 2");
        let seed = config.seed;
        Self {
            my_racer,
            my_blocker,
            opp_racer,
            opp_blocker,
            value_fn,
            config,
            prev_plan: Vec::new(),
            rng: Xorshift64::new(seed),
        }
    }

    pub const fn config(&self) -> &RheaConfig {
        &self.config
    }

    pub fn set_blind_lap1_single_cp(&mut self, blind: bool) {
        self.config.blind_lap1_single_cp = blind;
    }

    pub fn reset_plan(&mut self) {
        self.prev_plan.clear();
    }

    /// Optimizes horizon-`H` action sequences for `team` (`1` Pod in 1v1, `2` Pods in 2v2)
    /// and returns step-0 `(pod_idx, PodCommand)` decisions.
    pub fn decide_team(&mut self, state: &SimState, team: usize) -> Vec<(usize, PodCommand)> {
        let my_indices: Vec<usize> = state
            .pods()
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p.team == team).then_some(i))
            .collect();
        if my_indices.is_empty() {
            return Vec::new();
        }
        let n_pods = my_indices.len();
        let h = self.config.horizon;
        let max_thrust = state.config().max_thrust;
        let opp_actions = self.predict_opponent_horizon(state, team, h, max_thrust);

        // Candidate 0: Reactive ANFIS rollout seed (scaled cleanly to max_thrust).
        let reactive_plan = self.build_reactive_plan(state, team, &my_indices, h, max_thrust);
        // Candidate 1: Shifted previous best plan + reactive tail step.
        let shifted_plan = if self.prev_plan.len() == n_pods && self.prev_plan[0].len() == h {
            let mut plan = Vec::with_capacity(n_pods);
            for p_slot in 0..n_pods {
                let mut seq = self.prev_plan[p_slot][1..h].to_vec();
                seq.push(reactive_plan[p_slot][h - 1]);
                plan.push(seq);
            }
            plan
        } else {
            reactive_plan.clone()
        };

        let mut pop: Vec<Vec<Vec<StepAction>>> = Vec::with_capacity(self.config.population_size);
        pop.push(shifted_plan);
        pop.push(reactive_plan.clone());
        // Seed 2~3 unbiased random legal trajectories (including single-pod factorized
        // perturbations in 2v2 so one pod exploring doesn't get discarded due to teammate noise).
        let num_random = self.config.population_size.saturating_sub(2).min(3);
        for r_idx in 0..num_random {
            let mut rnd = self.random_legal_plan(state, &my_indices, h, max_thrust);
            if n_pods >= 2 && r_idx > 0 {
                let keep_slot = (r_idx - 1) % n_pods;
                rnd[keep_slot] = reactive_plan[keep_slot].clone();
            }
            pop.push(rnd);
        }
        while pop.len() < self.config.population_size {
            let mut mutated = reactive_plan.clone();
            self.mutate_plan(&mut mutated, state, &my_indices, max_thrust, true);
            pop.push(mutated);
        }

        let start_time = Instant::now();
        let mut scores = Vec::with_capacity(pop.len());
        let mut rollouts = 0usize;
        for cand in &pop {
            let s = self.evaluate_plan(state, team, &my_indices, cand, &opp_actions);
            scores.push(s);
            rollouts += 1;
        }

        let mut best_idx = best_score_index(&scores);
        loop {
            if !self.within_budget(rollouts, start_time) {
                break;
            }
            let p1 = best_idx;
            let p2 = (best_idx + 1 + self.rng.gen_range_usize(0, pop.len() - 1)) % pop.len();
            let mut child = self.crossover_plans(&pop[p1], &pop[p2]);
            self.mutate_plan(&mut child, state, &my_indices, max_thrust, false);
            let child_score = self.evaluate_plan(state, team, &my_indices, &child, &opp_actions);
            rollouts += 1;

            let worst_idx = worst_score_index(&scores);
            if child_score > scores[worst_idx] {
                pop[worst_idx] = child;
                scores[worst_idx] = child_score;
                if child_score > scores[best_idx] {
                    best_idx = worst_idx;
                }
            }
        }

        let best_plan = pop[best_idx].clone();
        self.prev_plan = best_plan.clone();
        let mut team_boost_avail = team_has_boost(state, team);
        let shared = state.config().shared_team_boost;
        my_indices
            .iter()
            .enumerate()
            .map(|(slot, &pod_idx)| {
                let pod = &state.pods()[pod_idx];
                let cmd = best_plan[slot][0].to_pod_command(pod, max_thrust, team_boost_avail);
                if shared && matches!(cmd.action, Action::Boost) {
                    team_boost_avail = false;
                }
                (pod_idx, cmd)
            })
            .collect()
    }

    #[inline]
    fn within_budget(&self, rollouts: usize, start_time: Instant) -> bool {
        match self.config.budget {
            SearchBudget::Rollouts(max_r) => rollouts < max_r,
            SearchBudget::TimeMillis(ms) => {
                if rollouts.is_multiple_of(8) {
                    (start_time.elapsed().as_millis() as u64) < ms
                } else {
                    true
                }
            }
        }
    }

    fn build_reactive_plan(
        &self,
        state: &SimState,
        team: usize,
        my_indices: &[usize],
        horizon: usize,
        max_thrust: i32,
    ) -> Vec<Vec<StepAction>> {
        let mut sim = state.clone();
        let mut plan = vec![Vec::with_capacity(horizon); my_indices.len()];
        let mut assigner = RoleAssigner::new();
        let shared_boost = state.config().shared_team_boost;
        for _step in 0..horizon {
            let pods = sim.pods();
            let roles = assign_roles_for_team(&mut assigner, sim.turn(), pods, my_indices, &sim.track().checkpoints);
            let mut cmds = vec![PodCommand::new(0, 0, Action::Thrust(0)); pods.len()];
            let mut step_shared_boost_used = false;
            for (slot, &idx) in my_indices.iter().enumerate() {
                let obs = PodObservation::new(&sim, idx, roles[slot])
                    .with_blind_lap1(self.config.blind_lap1_single_cp);
                let mut cmd = match roles[slot] {
                    Role::Racer => self.my_racer.decide(&obs),
                    Role::Blocker => self.my_blocker.decide(&obs),
                };
                if max_thrust > 100 {
                    if let Action::Thrust(t) = cmd.action {
                        cmd.action = Action::Thrust((t * max_thrust) / 100);
                    }
                }
                if shared_boost && matches!(cmd.action, Action::Boost) {
                    if step_shared_boost_used {
                        cmd.action = Action::Thrust(max_thrust);
                    } else {
                        step_shared_boost_used = true;
                    }
                }
                plan[slot].push(StepAction::from_pod_command(&pods[idx], &cmd, max_thrust));
                cmds[idx] = cmd;
            }
            for (idx, pod) in pods.iter().enumerate() {
                if pod.team != team {
                    let obs = PodObservation::new(&sim, idx, Role::Racer);
                    cmds[idx] = self.opp_racer.decide(&obs);
                }
            }
            sim.advance_turn(&cmds);
        }
        plan
    }

    fn predict_opponent_horizon(
        &self,
        state: &SimState,
        my_team: usize,
        horizon: usize,
        max_thrust: i32,
    ) -> Vec<Vec<PodCommand>> {
        let mut sim = state.clone();
        let opp_indices: Vec<usize> = sim
            .pods()
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p.team != my_team).then_some(i))
            .collect();
        let mut out = Vec::with_capacity(horizon);
        if opp_indices.is_empty() {
            return vec![Vec::new(); horizon];
        }
        let mut opp_assigner = RoleAssigner::new();
        let mut my_assigner = RoleAssigner::new();
        let my_indices: Vec<usize> = sim
            .pods()
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p.team == my_team).then_some(i))
            .collect();
        for _step in 0..horizon {
            let pods = sim.pods();
            let opp_roles = assign_roles_for_team(
                &mut opp_assigner,
                sim.turn(),
                pods,
                &opp_indices,
                &sim.track().checkpoints,
            );
            let my_roles = assign_roles_for_team(
                &mut my_assigner,
                sim.turn(),
                pods,
                &my_indices,
                &sim.track().checkpoints,
            );
            let mut cmds = vec![PodCommand::new(0, 0, Action::Thrust(0)); pods.len()];
            let mut step_opp = Vec::with_capacity(opp_indices.len());
            for (slot, &idx) in opp_indices.iter().enumerate() {
                let obs = PodObservation::new(&sim, idx, opp_roles[slot])
                    .with_blind_lap1(self.config.blind_lap1_single_cp);
                let mut cmd = match opp_roles[slot] {
                    Role::Racer => self.opp_racer.decide(&obs),
                    Role::Blocker => self.opp_blocker.decide(&obs),
                };
                if max_thrust > 100 {
                    if let Action::Thrust(t) = cmd.action {
                        cmd.action = Action::Thrust((t * max_thrust) / 100);
                    }
                }
                cmds[idx] = cmd;
                step_opp.push(cmd);
            }
            for (slot, &idx) in my_indices.iter().enumerate() {
                let obs = PodObservation::new(&sim, idx, my_roles[slot])
                    .with_blind_lap1(self.config.blind_lap1_single_cp);
                let mut cmd = match my_roles[slot] {
                    Role::Racer => self.my_racer.decide(&obs),
                    Role::Blocker => self.my_blocker.decide(&obs),
                };
                if max_thrust > 100 {
                    if let Action::Thrust(t) = cmd.action {
                        cmd.action = Action::Thrust((t * max_thrust) / 100);
                    }
                }
                cmds[idx] = cmd;
            }
            out.push(step_opp);
            sim.advance_turn(&cmds);
        }
        out
    }

    fn crossover_plans(
        &mut self,
        p1: &[Vec<StepAction>],
        p2: &[Vec<StepAction>],
    ) -> Vec<Vec<StepAction>> {
        let n_pods = p1.len();
        let h = p1[0].len();
        let mut child = Vec::with_capacity(n_pods);
        for slot in 0..n_pods {
            let (first, second) = if self.rng.next_f64() < 0.5 {
                (&p1[slot], &p2[slot])
            } else {
                (&p2[slot], &p1[slot])
            };
            let cut = self.rng.gen_range_usize(0, h + 1);
            let mut seq = first.clone();
            seq[cut..h].copy_from_slice(&second[cut..h]);
            child.push(seq);
        }
        child
    }

    fn random_legal_plan(
        &mut self,
        state: &SimState,
        my_indices: &[usize],
        horizon: usize,
        max_thrust: i32,
    ) -> Vec<Vec<StepAction>> {
        let shared = state.config().shared_team_boost;
        let mut boost_used_team = !team_has_boost(state, state.pods()[my_indices[0]].team);
        let mut plan = Vec::with_capacity(my_indices.len());
        for &pod_idx in my_indices {
            let pod = &state.pods()[pod_idx];
            let mut pod_boost_used = pod.boost_used || (shared && boost_used_team);
            let mut cd = pod.shield_cooldown;
            let mut seq = Vec::with_capacity(horizon);
            for _ in 0..horizon {
                let delta_angle_deg = self.rng.gen_range_f64(-MAX_TURN_DEG, MAX_TURN_DEG);
                let thrust = if self.rng.next_f64() < 0.5 {
                    max_thrust
                } else {
                    self.rng.gen_range_usize(0, (max_thrust.max(0) as usize) + 1) as i32
                };
                let mut special = SpecialAction::None;
                if cd == 0 {
                    let r = self.rng.next_f64();
                    let can_boost = !pod_boost_used && !(shared && boost_used_team);
                    if can_boost && r < 0.08 {
                        special = SpecialAction::Boost;
                        pod_boost_used = true;
                        if shared {
                            boost_used_team = true;
                        }
                    } else if r < 0.14 {
                        special = SpecialAction::Shield;
                        cd = sim::SHIELD_LOCKOUT_TURNS;
                    }
                } else {
                    cd -= 1;
                }
                seq.push(StepAction::new(delta_angle_deg, thrust, special));
            }
            plan.push(seq);
        }
        plan
    }

    fn mutate_plan(
        &mut self,
        plan: &mut [Vec<StepAction>],
        state: &SimState,
        my_indices: &[usize],
        max_thrust: i32,
        heavy: bool,
    ) {
        let shared = state.config().shared_team_boost;
        let mut boost_used_team = !team_has_boost(state, state.pods()[my_indices[0]].team)
            || (shared && plan.iter().flatten().any(|a| a.special == SpecialAction::Boost));
        let h = plan[0].len();
        for (slot, &pod_idx) in my_indices.iter().enumerate() {
            let pod = &state.pods()[pod_idx];
            let mut pod_boost_used = pod.boost_used
                || (shared && boost_used_team)
                || plan[slot].iter().any(|a| a.special == SpecialAction::Boost);
            let mut cd = pod.shield_cooldown;
            let mutate_count = if heavy { h } else { 1 + self.rng.gen_range_usize(0, 2) };
            for _ in 0..mutate_count {
                let step = self.rng.gen_range_usize(0, h);
                let action = &mut plan[slot][step];
                if action.special == SpecialAction::Boost {
                    pod_boost_used = pod.boost_used;
                    if shared {
                        boost_used_team = !team_has_boost(state, pod.team);
                    }
                }
                let d_ang = self.rng.gen_range_f64(-14.0, 14.0);
                action.delta_angle_deg =
                    (action.delta_angle_deg + d_ang).clamp(-MAX_TURN_DEG, MAX_TURN_DEG);
                if self.rng.next_f64() < 0.25 {
                    action.thrust = if self.rng.next_f64() < 0.5 { 0 } else { max_thrust };
                } else {
                    let dt = (self.rng.gen_range_f64(-0.45, 0.45) * (max_thrust as f64)).round() as i32;
                    action.thrust = (action.thrust + dt).clamp(0, max_thrust);
                }

                // Only enforce physical Shield cooldown and Boost availability; no distance bias.
                let can_special = cd == 0;
                if can_special && self.rng.next_f64() < 0.12 {
                    let can_boost = !pod_boost_used && !(shared && boost_used_team);
                    if can_boost && self.rng.next_f64() < 0.5 {
                        action.special = SpecialAction::Boost;
                        pod_boost_used = true;
                        if shared {
                            boost_used_team = true;
                        }
                    } else {
                        action.special = SpecialAction::Shield;
                    }
                } else if self.rng.next_f64() < 0.35 || !can_special {
                    action.special = SpecialAction::None;
                }
            }
            // Enforce physical cooldown and single-use Boost legality along horizon steps.
            let mut seen_slot_boost = pod.boost_used;
            for step_act in &mut plan[slot] {
                if cd > 0 {
                    if step_act.special == SpecialAction::Boost || step_act.special == SpecialAction::Shield {
                        step_act.special = SpecialAction::None;
                    }
                    cd -= 1;
                } else if step_act.special == SpecialAction::Boost {
                    if seen_slot_boost {
                        step_act.special = SpecialAction::None;
                    } else {
                        seen_slot_boost = true;
                    }
                } else if step_act.special == SpecialAction::Shield {
                    cd = sim::SHIELD_LOCKOUT_TURNS;
                }
            }
        }
    }

    fn evaluate_plan(
        &self,
        state: &SimState,
        my_team: usize,
        my_indices: &[usize],
        plan: &[Vec<StepAction>],
        opp_actions: &[Vec<PodCommand>],
    ) -> f64 {
        let mut sim = if self.config.blind_lap1_single_cp && state.track().checkpoints.len() == 1 {
            // Q8.1 guard: use a virtual track with >3 laps so a single checkpoint cannot falsely
            // trigger 3-lap completion inside an H=5 rollout.
            let cp = state.track().checkpoints[0];
            let safe_track = Track::new(vec![cp], state.track().laps.max(10));
            let mut s = SimState::from_pods(safe_track, state.pods().to_vec(), state.config());
            s.set_turn(state.turn());
            s
        } else {
            state.clone()
        };

        let start_passed: Vec<usize> = sim.pods().iter().map(|p| p.passed_checkpoints).collect();
        let opp_indices: Vec<usize> = sim
            .pods()
            .iter()
            .enumerate()
            .filter_map(|(i, p)| (p.team != my_team).then_some(i))
            .collect();
        let max_thrust = sim.config().max_thrust;
        let shared_boost = sim.config().shared_team_boost;
        let mut my_locked_steps = 0usize;
        let mut opp_locked_steps = 0usize;

        for (step, opp_step) in opp_actions.iter().enumerate() {
            let mut team_boost_avail = team_has_boost(&sim, my_team);
            let mut cmds = vec![PodCommand::new(0, 0, Action::Thrust(0)); sim.pods().len()];
            for (slot, &idx) in my_indices.iter().enumerate() {
                let cmd = plan[slot][step].to_pod_command(&sim.pods()[idx], max_thrust, team_boost_avail);
                if shared_boost && matches!(cmd.action, Action::Boost) {
                    team_boost_avail = false;
                }
                cmds[idx] = cmd;
            }
            for (opp_slot, &idx) in opp_indices.iter().enumerate() {
                if let Some(&cmd) = opp_step.get(opp_slot) {
                    cmds[idx] = cmd;
                }
            }
            for (idx, pod) in sim.pods().iter().enumerate() {
                if pod.shield_cooldown > 0 || matches!(cmds[idx].action, Action::Shield) {
                    if pod.team == my_team {
                        my_locked_steps += 1;
                    } else {
                        opp_locked_steps += 1;
                    }
                }
            }
            sim.advance_turn(&cmds);

            if self.config.blind_lap1_single_cp {
                // Q8.1 guard: cap repeated crossings of the single known checkpoint at +1.
                for (i, &cap_base) in start_passed.iter().enumerate() {
                    sim.cap_pod_passed_checkpoints(i, cap_base + 1);
                }
            }
        }

        let allow_lap_override = !self.config.blind_lap1_single_cp;
        self.value_fn.score_state_with_lockout(
            &sim,
            my_team,
            allow_lap_override,
            opp_actions.len(),
            my_locked_steps,
            opp_locked_steps,
        )
    }
}

fn team_has_boost(state: &SimState, team: usize) -> bool {
    if state.config().shared_team_boost {
        state.pods().iter().filter(|p| p.team == team).all(|p| !p.boost_used)
    } else {
        state.pods().iter().filter(|p| p.team == team).any(|p| !p.boost_used)
    }
}

fn assign_roles_for_team(
    assigner: &mut RoleAssigner,
    turn: usize,
    pods: &[PodState],
    indices: &[usize],
    checkpoints: &[Vec2],
) -> Vec<Role> {
    match indices {
        &[i0, i1] => assigner.assign(turn, [&pods[i0], &pods[i1]], checkpoints).to_vec(),
        _ => vec![Role::Racer; indices.len()],
    }
}

fn best_score_index(scores: &[f64]) -> usize {
    let mut best = 0usize;
    for (i, &s) in scores.iter().enumerate().skip(1) {
        if s > scores[best] {
            best = i;
        }
    }
    best
}

fn worst_score_index(scores: &[f64]) -> usize {
    let mut worst = 0usize;
    for (i, &s) in scores.iter().enumerate().skip(1) {
        if s < scores[worst] {
            worst = i;
        }
    }
    worst
}
