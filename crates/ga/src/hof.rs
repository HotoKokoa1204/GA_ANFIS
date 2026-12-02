use std::collections::VecDeque;
use std::sync::RwLock;

use controller::Controller;
use sim::Track;

use crate::engine::Evaluator;
use crate::stage1::{evaluate_solo_track, Stage1Config};
use crate::stage2::{evaluate_2v2_match, OpponentEntry, Stage2Config};

/// Sliding-window Hall of Fame that preserves `1` early milestone champion plus up to
/// `capacity - 1` most recent champions (FIFO eviction on the recent window) so self-play
/// opponents keep evolving without forgetting how to beat earlier archetypes.
#[derive(Debug, Clone)]
pub struct HallOfFame {
    capacity: usize,
    milestone: Option<OpponentEntry>,
    recent: VecDeque<OpponentEntry>,
}

impl HallOfFame {
    pub fn new(capacity: usize) -> Self {
        assert!(capacity >= 1, "HallOfFame capacity must be at least 1");
        Self {
            capacity,
            milestone: None,
            recent: VecDeque::with_capacity(capacity),
        }
    }

    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        usize::from(self.milestone.is_some()) + self.recent.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn push(&mut self, entry: OpponentEntry) {
        if self.milestone.is_none() {
            self.milestone = Some(entry);
            return;
        }
        let max_recent = self.capacity.saturating_sub(1);
        if max_recent == 0 {
            return;
        }
        if self.recent.len() >= max_recent {
            self.recent.pop_front();
        }
        self.recent.push_back(entry);
    }

    pub fn entries(&self) -> Vec<OpponentEntry> {
        let mut out = Vec::with_capacity(self.len());
        if let Some(m) = &self.milestone {
            out.push(m.clone());
        }
        out.extend(self.recent.iter().cloned());
        out
    }
}

/// Thread-safe rotating Stage 1 evaluator supporting CRN track mini-batch swaps between generations.
pub struct DynamicStage1Evaluator<F> {
    tracks: RwLock<Vec<Track>>,
    config: Stage1Config,
    build_controller: F,
}

impl<F> DynamicStage1Evaluator<F> {
    pub fn new(tracks: Vec<Track>, config: Stage1Config, build_controller: F) -> Self {
        assert!(
            !tracks.is_empty(),
            "DynamicStage1Evaluator requires at least one track"
        );
        Self {
            tracks: RwLock::new(tracks),
            config,
            build_controller,
        }
    }

    pub fn set_tracks(&self, new_tracks: Vec<Track>) {
        assert!(
            !new_tracks.is_empty(),
            "DynamicStage1Evaluator cannot rotate to empty track set"
        );
        let mut guard = self.tracks.write().expect("stage1 tracks lock poisoned");
        *guard = new_tracks;
    }
}

impl<F, C, Err> Evaluator for DynamicStage1Evaluator<F>
where
    F: Fn(&[f64]) -> Result<C, Err> + Sync,
    C: Controller,
{
    fn evaluate(&self, genes: &[f64]) -> f64 {
        let Ok(controller) = (self.build_controller)(genes) else {
            return f64::INFINITY;
        };
        let tracks = self.tracks.read().expect("stage1 tracks lock poisoned");
        let mut total = 0.0;
        for track in tracks.iter() {
            total += evaluate_solo_track(track, &controller, &self.config).fitness;
        }
        total
    }
}

struct Stage2PoolState {
    tracks: Vec<Track>,
    opponents: Vec<OpponentEntry>,
}

/// Thread-safe adaptive Stage 2 evaluator supporting CRN track rotation and Hall-of-Fame opponent updates.
pub struct AdaptiveStage2Evaluator<R, F> {
    state: RwLock<Stage2PoolState>,
    frozen_racer: R,
    config: Stage2Config,
    build_blocker: F,
}

impl<R, F> AdaptiveStage2Evaluator<R, F> {
    pub fn new(
        tracks: Vec<Track>,
        frozen_racer: R,
        opponents: Vec<OpponentEntry>,
        config: Stage2Config,
        build_blocker: F,
    ) -> Self {
        assert!(
            !tracks.is_empty(),
            "AdaptiveStage2Evaluator requires at least one track"
        );
        assert!(
            !opponents.is_empty(),
            "AdaptiveStage2Evaluator requires at least one opponent"
        );
        Self {
            state: RwLock::new(Stage2PoolState { tracks, opponents }),
            frozen_racer,
            config,
            build_blocker,
        }
    }

    pub fn set_tracks(&self, new_tracks: Vec<Track>) {
        assert!(
            !new_tracks.is_empty(),
            "AdaptiveStage2Evaluator cannot rotate to empty track set"
        );
        let mut guard = self.state.write().expect("stage2 state lock poisoned");
        guard.tracks = new_tracks;
    }

    pub fn set_opponents(&self, new_opponents: Vec<OpponentEntry>) {
        assert!(
            !new_opponents.is_empty(),
            "AdaptiveStage2Evaluator requires at least one opponent"
        );
        let mut guard = self.state.write().expect("stage2 state lock poisoned");
        guard.opponents = new_opponents;
    }
}

impl<R, F, B, Err> Evaluator for AdaptiveStage2Evaluator<R, F>
where
    R: Controller + Sync,
    F: Fn(&[f64]) -> Result<B, Err> + Sync,
    B: Controller,
{
    fn evaluate(&self, genes: &[f64]) -> f64 {
        let Ok(blocker) = (self.build_blocker)(genes) else {
            return f64::INFINITY;
        };
        let guard = self.state.read().expect("stage2 state lock poisoned");
        let mut total = 0.0;
        for (track_index, track) in guard.tracks.iter().enumerate() {
            for opp in &guard.opponents {
                for swapped in [false, true] {
                    total += evaluate_2v2_match(
                        track,
                        swapped,
                        &self.frozen_racer,
                        &blocker,
                        opp.racer.as_ref(),
                        opp.blocker.as_ref(),
                        opp.kind,
                        track_index,
                        &self.config,
                    )
                    .fitness;
                }
            }
        }
        total
    }
}
