use crate::track::Track;
use crate::vec2::{wrap_deg_360, wrap_deg_signed, Vec2};

pub const ARENA_WIDTH: f64 = 16000.0;
pub const ARENA_HEIGHT: f64 = 9000.0;
pub const POD_RADIUS: f64 = 400.0;
pub const CHECKPOINT_RADIUS: f64 = 600.0;
pub const MAX_THRUST: i32 = 100;
pub const BOOST_THRUST: f64 = 650.0;
pub const MAX_TURN_DEG: f64 = 18.0;
pub const FRICTION: f64 = 0.85;
pub const MIN_IMPULSE: f64 = 120.0;
pub const SHIELD_MASS: f64 = 10.0;
pub const SHIELD_LOCKOUT_TURNS: u8 = 3;
pub const TIMEOUT_TURNS: usize = 100;
pub const DEFAULT_LAPS: usize = 3;

/// Pod control action for a single turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    Thrust(i32),
    Boost,
    Shield,
}

/// CodinGame-compatible command issued by a pod controller each turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PodCommand {
    pub target_x: i32,
    pub target_y: i32,
    pub action: Action,
}

impl PodCommand {
    pub const fn new(target_x: i32, target_y: i32, action: Action) -> Self {
        Self {
            target_x,
            target_y,
            action,
        }
    }
}

/// Complete physical and race-progress state of a single Pod.
#[derive(Debug, Clone, PartialEq)]
pub struct PodState {
    pub id: usize,
    pub team: usize,
    pub pos: Vec2,
    pub vel: Vec2,
    pub angle_deg: f64,
    pub next_checkpoint_id: usize,
    pub passed_checkpoints: usize,
    pub boost_used: bool,
    pub shield_cooldown: u8,
    pub shield_active: bool,
    pub has_oriented: bool,
}

impl PodState {
    pub fn new(id: usize, team: usize, pos: Vec2, next_checkpoint_id: usize) -> Self {
        Self {
            id,
            team,
            pos,
            vel: Vec2::ZERO,
            angle_deg: 0.0,
            next_checkpoint_id,
            passed_checkpoints: 0,
            boost_used: false,
            shield_cooldown: 0,
            shield_active: false,
            has_oriented: false,
        }
    }

    pub fn mass(&self) -> f64 {
        if self.shield_active {
            SHIELD_MASS
        } else {
            1.0
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatchConfig {
    pub timeout_turns: usize,
    pub max_thrust: i32,
    pub shared_team_boost: bool,
}

impl Default for MatchConfig {
    fn default() -> Self {
        Self {
            timeout_turns: TIMEOUT_TURNS,
            max_thrust: MAX_THRUST,
            shared_team_boost: false,
        }
    }
}

impl MatchConfig {
    /// Returns the official CodinGame Gold / Legend 2v2 configuration (`max_thrust = 200`,
    /// single shared `Boost` per team).
    pub const fn legend_2v2() -> Self {
        Self {
            timeout_turns: TIMEOUT_TURNS,
            max_thrust: 200,
            shared_team_boost: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct CollisionEvent {
    pub pod_a: usize,
    pub pod_b: usize,
    pub t: f64,
    pub relative_speed: f64,
    pub normal_speed: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct CheckpointCrossing {
    pub pod_idx: usize,
    pub team: usize,
    pub checkpoint_id: usize,
    pub t: f64,
    pub passed_checkpoints: usize,
}

#[derive(Debug, Clone, Default, PartialEq)]
pub struct TurnEvents {
    pub collisions: Vec<CollisionEvent>,
    pub checkpoint_crossings: Vec<CheckpointCrossing>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    CompletedLaps,
    Timeout,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum MatchStatus {
    Ongoing,
    Finished {
        winner: Option<usize>,
        reason: FinishReason,
        finish_turn: usize,
        finish_fraction: f64,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct TurnResult {
    pub turn: usize,
    pub events: TurnEvents,
    pub status: MatchStatus,
}

/// Pure-`std` 1:1 CodinGame Mad Pod Racing simulation state.
#[derive(Debug, Clone)]
pub struct SimState {
    track: Track,
    pods: Vec<PodState>,
    config: MatchConfig,
    turn: usize,
    turns_without_checkpoint: Vec<usize>,
    status: MatchStatus,
}

impl SimState {
    pub fn from_pods(track: Track, pods: Vec<PodState>, config: MatchConfig) -> Self {
        let max_team = pods.iter().map(|p| p.team).max().unwrap_or(0);
        Self {
            track,
            pods,
            config,
            turn: 0,
            turns_without_checkpoint: vec![0; max_team + 1],
            status: MatchStatus::Ongoing,
        }
    }

    pub fn new_solo(track: Track, config: MatchConfig) -> Self {
        let next_cp = 1 % track.checkpoints.len();
        let spawn = track.checkpoints[0];
        let pod = PodState::new(0, 0, spawn, next_cp);
        Self::from_pods(track, vec![pod], config)
    }

    pub fn new_2v2(track: Track, config: MatchConfig) -> Self {
        Self::new_2v2_with_order(track, config, false)
    }

    pub fn new_2v2_swapped(track: Track, config: MatchConfig) -> Self {
        Self::new_2v2_with_order(track, config, true)
    }

    fn new_2v2_with_order(track: Track, config: MatchConfig, swapped: bool) -> Self {
        let cp0 = track.checkpoints[0];
        let next_cp = 1 % track.checkpoints.len();
        let cp1 = track.checkpoints[next_cp];
        let delta = cp1 - cp0;
        let len = delta.norm();
        let dir = if len > 1e-12 {
            delta * (1.0 / len)
        } else {
            Vec2::new(1.0, 0.0)
        };
        let perp = Vec2::new(-dir.y, dir.x);

        let slot = |offset: f64| -> Vec2 {
            let p = cp0 + perp * offset;
            Vec2::new(p.x.round(), p.y.round())
        };

        let (t0_a, t0_b, t1_a, t1_b) = if !swapped {
            (slot(-500.0), slot(1500.0), slot(500.0), slot(-1500.0))
        } else {
            (slot(500.0), slot(-1500.0), slot(-500.0), slot(1500.0))
        };

        let pods = vec![
            PodState::new(0, 0, t0_a, next_cp),
            PodState::new(1, 0, t0_b, next_cp),
            PodState::new(0, 1, t1_a, next_cp),
            PodState::new(1, 1, t1_b, next_cp),
        ];
        Self::from_pods(track, pods, config)
    }

    pub fn pods(&self) -> &[PodState] {
        &self.pods
    }

    pub fn track(&self) -> &Track {
        &self.track
    }

    pub fn set_turn(&mut self, turn: usize) {
        self.turn = turn;
    }

    pub fn cap_pod_passed_checkpoints(&mut self, pod_idx: usize, max_passed: usize) {
        if let Some(pod) = self.pods.get_mut(pod_idx) {
            pod.passed_checkpoints = pod.passed_checkpoints.min(max_passed);
        }
    }

    pub fn turn(&self) -> usize {
        self.turn
    }

    pub fn config(&self) -> MatchConfig {
        self.config
    }

    pub fn status(&self) -> MatchStatus {
        self.status
    }

    pub fn turns_without_checkpoint(&self, team: usize) -> usize {
        self.turns_without_checkpoint.get(team).copied().unwrap_or(0)
    }

    /// Advances the simulation by one full turn: rotation, thrust/Boost/Shield,
    /// continuous sub-turn collisions & checkpoint crossings, rounding/truncation, and termination.
    pub fn advance_turn(&mut self, commands: &[PodCommand]) -> TurnResult {
        assert_eq!(commands.len(), self.pods.len(), "one command required per pod");

        if matches!(self.status, MatchStatus::Finished { .. }) {
            return TurnResult {
                turn: self.turn,
                events: TurnEvents::default(),
                status: self.status,
            };
        }

        let mut team_used_boost = [false; 4];
        for (pod, cmd) in self.pods.iter_mut().zip(commands.iter()) {
            let had_boost = pod.boost_used;
            Self::rotate_and_thrust_with_max(pod, cmd, self.config.max_thrust);
            if self.config.shared_team_boost && !had_boost && pod.boost_used && pod.team < team_used_boost.len() {
                team_used_boost[pod.team] = true;
            }
        }
        if self.config.shared_team_boost {
            for pod in &mut self.pods {
                if pod.team < team_used_boost.len() && team_used_boost[pod.team] {
                    pod.boost_used = true;
                }
            }
        }

        let mut events = TurnEvents::default();
        self.resolve_continuous_movement(&mut events);

        for pod in &mut self.pods {
            pod.pos.x = pod.pos.x.round();
            pod.pos.y = pod.pos.y.round();
            pod.vel.x = (pod.vel.x * FRICTION).trunc();
            pod.vel.y = (pod.vel.y * FRICTION).trunc();
            pod.shield_active = false;
        }

        let turn = self.turn;
        self.status = self.evaluate_status(turn, &events);
        self.turn += 1;

        TurnResult {
            turn,
            events,
            status: self.status,
        }
    }

    pub fn rotate_and_thrust(pod: &mut PodState, cmd: &PodCommand) {
        Self::rotate_and_thrust_with_max(pod, cmd, MAX_THRUST);
    }

    pub fn rotate_and_thrust_with_max(pod: &mut PodState, cmd: &PodCommand, max_thrust: i32) {
        let target = Vec2::new(cmd.target_x as f64, cmd.target_y as f64);
        let delta = target - pod.pos;
        if delta.norm_sq() > 0.0 {
            let target_angle = delta.angle_deg();
            if !pod.has_oriented {
                pod.angle_deg = target_angle;
            } else {
                let diff = wrap_deg_signed(target_angle - pod.angle_deg);
                pod.angle_deg = wrap_deg_360(pod.angle_deg + diff.clamp(-MAX_TURN_DEG, MAX_TURN_DEG));
            }
        }
        pod.has_oriented = true;

        pod.shield_active = false;
        let max_t = max_thrust.max(0);
        let thrust = if pod.shield_cooldown > 0 {
            pod.shield_cooldown -= 1;
            0.0
        } else {
            match cmd.action {
                Action::Thrust(t) => t.clamp(0, max_t) as f64,
                Action::Boost => {
                    if !pod.boost_used {
                        pod.boost_used = true;
                        BOOST_THRUST
                    } else {
                        max_t as f64
                    }
                }
                Action::Shield => {
                    pod.shield_active = true;
                    pod.shield_cooldown = SHIELD_LOCKOUT_TURNS;
                    0.0
                }
            }
        };
        let dir = Vec2::from_angle_deg(pod.angle_deg);
        pod.vel += dir * thrust;
    }

    fn resolve_continuous_movement(&mut self, events: &mut TurnEvents) {
        const MAX_SUBTURNS: usize = 64;
        let mut t = 0.0;
        let mut subturns = 0;

        while t < 1.0 && subturns < MAX_SUBTURNS {
            subturns += 1;
            let remaining = 1.0 - t;
            let earliest = self.find_earliest_collision(remaining);
            let dt = earliest.map_or(remaining, |(col_dt, _, _)| col_dt);

            self.check_checkpoint_crossings(t, dt, events);

            for pod in &mut self.pods {
                pod.pos += pod.vel * dt;
            }
            t += dt;

            if let Some((_, i, j)) = earliest {
                let col_event = Self::bounce_pods(&mut self.pods, i, j, t);
                events.collisions.push(col_event);
            } else {
                break;
            }
        }
    }

    fn check_checkpoint_crossings(&mut self, t_start: f64, dt: f64, events: &mut TurnEvents) {
        let num_cps = self.track.checkpoints.len();
        for (idx, pod) in self.pods.iter_mut().enumerate() {
            let mut s_cur = 0.0;
            // Guard against degenerate infinite loops if checkpoint radius covers consecutive checkpoints.
            for _ in 0..num_cps {
                let cp = self.track.checkpoints[pod.next_checkpoint_id];
                let pos_at_s = pod.pos + pod.vel * s_cur;
                if let Some(ds) = time_to_enter_checkpoint(pos_at_s, pod.vel, cp, dt - s_cur) {
                    let s_hit = s_cur + ds;
                    let cp_id = pod.next_checkpoint_id;
                    pod.passed_checkpoints += 1;
                    pod.next_checkpoint_id = (cp_id + 1) % num_cps;
                    events.checkpoint_crossings.push(CheckpointCrossing {
                        pod_idx: idx,
                        team: pod.team,
                        checkpoint_id: cp_id,
                        t: (t_start + s_hit).clamp(0.0, 1.0),
                        passed_checkpoints: pod.passed_checkpoints,
                    });
                    s_cur = s_hit;
                } else {
                    break;
                }
            }
        }
    }

    fn evaluate_status(&mut self, turn: usize, events: &TurnEvents) -> MatchStatus {
        let target_cps = self.track.total_checkpoints();
        let mut earliest_finish: Option<(f64, usize)> = None;
        for crossing in &events.checkpoint_crossings {
            if crossing.passed_checkpoints >= target_cps
                && earliest_finish.is_none_or(|(best_t, _)| crossing.t < best_t)
            {
                earliest_finish = Some((crossing.t, crossing.team));
            }
        }
        if let Some((t, team)) = earliest_finish {
            return MatchStatus::Finished {
                winner: Some(team),
                reason: FinishReason::CompletedLaps,
                finish_turn: turn,
                finish_fraction: t,
            };
        }

        let num_teams = self.turns_without_checkpoint.len();
        let mut active_teams = vec![false; num_teams];
        for pod in &self.pods {
            active_teams[pod.team] = true;
        }
        let mut team_passed = vec![false; num_teams];
        for crossing in &events.checkpoint_crossings {
            team_passed[crossing.team] = true;
        }

        let mut timed_out_teams = Vec::new();
        for team in 0..num_teams {
            if !active_teams[team] {
                continue;
            }
            if team_passed[team] {
                self.turns_without_checkpoint[team] = 0;
            } else {
                self.turns_without_checkpoint[team] += 1;
                if self.turns_without_checkpoint[team] >= self.config.timeout_turns {
                    timed_out_teams.push(team);
                }
            }
        }

        if !timed_out_teams.is_empty() {
            let active_count = active_teams.iter().filter(|&&a| a).count();
            let winner = if active_count == 2 && timed_out_teams.len() == 1 {
                active_teams
                    .iter()
                    .enumerate()
                    .find(|&(t, &a)| a && t != timed_out_teams[0])
                    .map(|(t, _)| t)
            } else {
                None
            };
            return MatchStatus::Finished {
                winner,
                reason: FinishReason::Timeout,
                finish_turn: turn,
                finish_fraction: 1.0,
            };
        }

        MatchStatus::Ongoing
    }

    fn find_earliest_collision(&self, max_dt: f64) -> Option<(f64, usize, usize)> {
        let mut best: Option<(f64, usize, usize)> = None;
        let n = self.pods.len();
        for i in 0..n {
            for j in (i + 1)..n {
                if let Some(dt) = time_to_collision(&self.pods[i], &self.pods[j], max_dt) {
                    if best.is_none_or(|(best_dt, _, _)| dt < best_dt) {
                        best = Some((dt, i, j));
                    }
                }
            }
        }
        best
    }

    fn bounce_pods(pods: &mut [PodState], i: usize, j: usize, t: f64) -> CollisionEvent {
        let (left, right) = pods.split_at_mut(j);
        let a = &mut left[i];
        let b = &mut right[0];

        let m1 = a.mass();
        let m2 = b.mass();
        let mcoeff = (m1 + m2) / (m1 * m2);

        let n = a.pos - b.pos;
        let n_sq = n.norm_sq();
        let dv = a.vel - b.vel;
        let relative_speed = dv.norm();
        let product = n.dot(dv);
        let dist = n_sq.sqrt();
        let normal_speed = if dist > 1e-12 { -product / dist } else { 0.0 };

        if n_sq > 1e-12 {
            let mut f = n * (product / (n_sq * mcoeff));
            a.vel -= f * (1.0 / m1);
            b.vel += f * (1.0 / m2);

            let impulse = f.norm();
            if impulse < MIN_IMPULSE {
                if impulse > 1e-12 {
                    f = f * (MIN_IMPULSE / impulse);
                } else {
                    f = n * (-MIN_IMPULSE / dist);
                }
            }

            a.vel -= f * (1.0 / m1);
            b.vel += f * (1.0 / m2);
        }

        CollisionEvent {
            pod_a: i,
            pod_b: j,
            t,
            relative_speed,
            normal_speed,
        }
    }
}

fn solve_approach_quadratic(dp: Vec2, dv: Vec2, radius: f64, max_dt: f64) -> Option<f64> {
    let prod = dp.dot(dv);
    if prod >= 0.0 {
        return None;
    }
    let a_coeff = dv.norm_sq();
    if a_coeff <= 1e-12 {
        return None;
    }
    let c_coeff = dp.norm_sq() - radius * radius;
    if c_coeff <= 0.0 {
        return Some(0.0);
    }
    let disc = prod * prod - a_coeff * c_coeff;
    if disc < 0.0 {
        return None;
    }
    let dt = (-prod - disc.sqrt()) / a_coeff;
    if dt <= max_dt {
        Some(dt.max(0.0))
    } else {
        None
    }
}

fn time_to_collision(a: &PodState, b: &PodState, max_dt: f64) -> Option<f64> {
    solve_approach_quadratic(a.pos - b.pos, a.vel - b.vel, 2.0 * POD_RADIUS, max_dt)
}

fn time_to_enter_checkpoint(pos: Vec2, vel: Vec2, cp: Vec2, max_dt: f64) -> Option<f64> {
    let dp = pos - cp;
    if dp.norm_sq() <= CHECKPOINT_RADIUS * CHECKPOINT_RADIUS {
        return Some(0.0);
    }
    solve_approach_quadratic(dp, vel, CHECKPOINT_RADIUS, max_dt)
}
