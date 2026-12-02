use crate::physics::{ARENA_HEIGHT, ARENA_WIDTH, DEFAULT_LAPS};
use crate::vec2::Vec2;

const TRAINING_TRACK_SEED: u64 = 0x5452_4149_4E5F_0001;
const UNSEEN_TRACK_SEED: u64 = 0x554E_5345_454E_0002;
const SAFE_MARGIN_X: f64 = 1600.0;
const SAFE_MARGIN_Y: f64 = 1600.0;
const MIN_CP_SPACING: f64 = 2200.0;

/// Pure-`std` deterministic 64-bit xorshift PRNG.
#[derive(Debug, Clone)]
pub struct Xorshift64 {
    state: u64,
}

impl Xorshift64 {
    /// Creates a new generator; seed `0` is mapped to a non-zero constant to avoid a zero lock.
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.state = x;
        x
    }

    /// Returns a uniform `f64` in `[0.0, 1.0)`.
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    pub fn gen_range_f64(&mut self, min: f64, max: f64) -> f64 {
        min + (max - min) * self.next_f64()
    }

    pub fn gen_range_usize(&mut self, min: usize, max_exclusive: usize) -> usize {
        assert!(min < max_exclusive);
        min + (self.next_u64() as usize) % (max_exclusive - min)
    }
}

/// A racing circuit defined by ordered checkpoints and lap count.
#[derive(Debug, Clone, PartialEq)]
pub struct Track {
    pub checkpoints: Vec<Vec2>,
    pub laps: usize,
}

impl Track {
    pub fn new(checkpoints: Vec<Vec2>, laps: usize) -> Self {
        assert!(!checkpoints.is_empty(), "track must have at least one checkpoint");
        assert!(laps >= 1, "track must have at least one lap");
        Self { checkpoints, laps }
    }

    pub fn total_checkpoints(&self) -> usize {
        self.checkpoints.len() * self.laps
    }
}

/// Generates a single deterministic track with `num_checkpoints` (>= 3) and `laps` (>= 1).
pub fn generate_track(seed: u64, num_checkpoints: usize, laps: usize) -> Track {
    assert!(num_checkpoints >= 3, "a track needs at least 3 checkpoints");
    let mut rng = Xorshift64::new(seed);
    generate_track_with_rng(&mut rng, num_checkpoints, laps, TrackArchetype::Scatter)
}

/// Generates the fixed 12-track diverse training benchmark shared across Stage 1, Stage 2, and baselines.
pub fn generate_training_tracks() -> Vec<Track> {
    let mut rng = Xorshift64::new(TRAINING_TRACK_SEED);
    let specs = [
        (3, TrackArchetype::AngularLoop),
        (4, TrackArchetype::AngularLoop),
        (5, TrackArchetype::AngularLoop),
        (6, TrackArchetype::AngularLoop),
        (4, TrackArchetype::FigureEight),
        (5, TrackArchetype::FigureEight),
        (6, TrackArchetype::FigureEight),
        (3, TrackArchetype::HairpinSprint),
        (4, TrackArchetype::HairpinSprint),
        (5, TrackArchetype::Scatter),
        (6, TrackArchetype::Scatter),
        (3, TrackArchetype::Scatter),
    ];

    specs
        .into_iter()
        .map(|(n, archetype)| generate_track_with_rng(&mut rng, n, DEFAULT_LAPS, archetype))
        .collect()
}

/// Generates `count` deterministic unseen evaluation tracks from a seed disjoint from training.
pub fn generate_unseen_tracks(count: usize) -> Vec<Track> {
    let mut rng = Xorshift64::new(UNSEEN_TRACK_SEED);
    (0..count)
        .map(|i| {
            let num_cps = 3 + (i % 4);
            let archetype = match i % 4 {
                0 => TrackArchetype::AngularLoop,
                1 => TrackArchetype::FigureEight,
                2 => TrackArchetype::HairpinSprint,
                _ => TrackArchetype::Scatter,
            };
            generate_track_with_rng(&mut rng, num_cps, DEFAULT_LAPS, archetype)
        })
        .collect()
}

#[derive(Debug, Clone, Copy)]
enum TrackArchetype {
    AngularLoop,
    FigureEight,
    HairpinSprint,
    Scatter,
}

fn generate_track_with_rng(
    rng: &mut Xorshift64,
    num_checkpoints: usize,
    laps: usize,
    archetype: TrackArchetype,
) -> Track {
    let min_x = SAFE_MARGIN_X;
    let max_x = ARENA_WIDTH - SAFE_MARGIN_X;
    let min_y = SAFE_MARGIN_Y;
    let max_y = ARENA_HEIGHT - SAFE_MARGIN_Y;
    let cx = ARENA_WIDTH * 0.5;
    let cy = ARENA_HEIGHT * 0.5;

    let mut cps: Vec<Vec2> = Vec::with_capacity(num_checkpoints);

    match archetype {
        TrackArchetype::AngularLoop => {
            let base_angle = rng.gen_range_f64(0.0, core::f64::consts::TAU);
            for i in 0..num_checkpoints {
                let frac = (i as f64) / (num_checkpoints as f64);
                let angle = base_angle
                    + frac * core::f64::consts::TAU
                    + rng.gen_range_f64(-0.22, 0.22);
                let rx = rng.gen_range_f64(3600.0, 6200.0);
                let ry = rng.gen_range_f64(1800.0, 2900.0);
                let cand = clamp_int_point(
                    cx + rx * angle.cos(),
                    cy + ry * angle.sin(),
                    min_x,
                    max_x,
                    min_y,
                    max_y,
                );
                push_valid_or_fallback(rng, &mut cps, cand, min_x, max_x, min_y, max_y);
            }
        }
        TrackArchetype::FigureEight => {
            let phase = rng.gen_range_f64(0.0, core::f64::consts::TAU);
            for i in 0..num_checkpoints {
                let t = phase + (i as f64) * core::f64::consts::TAU / (num_checkpoints as f64);
                let rx = rng.gen_range_f64(4800.0, 6000.0);
                let ry = rng.gen_range_f64(2200.0, 2800.0);
                let cand = clamp_int_point(
                    cx + rx * t.sin(),
                    cy + ry * (2.0 * t).sin(),
                    min_x,
                    max_x,
                    min_y,
                    max_y,
                );
                push_valid_or_fallback(rng, &mut cps, cand, min_x, max_x, min_y, max_y);
            }
        }
        TrackArchetype::HairpinSprint => {
            // Long diagonal span paired with tight return bends.
            let flip_x = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
            for i in 0..num_checkpoints {
                let side = if i % 2 == 0 { -1.0 } else { 1.0 };
                let x = cx + flip_x * side * rng.gen_range_f64(3200.0, 6000.0);
                let y = cy + rng.gen_range_f64(-2700.0, 2700.0);
                let cand = clamp_int_point(x, y, min_x, max_x, min_y, max_y);
                push_valid_or_fallback(rng, &mut cps, cand, min_x, max_x, min_y, max_y);
            }
        }
        TrackArchetype::Scatter => {
            for _ in 0..num_checkpoints {
                let cand = sample_point(rng, min_x, max_x, min_y, max_y);
                push_valid_or_fallback(rng, &mut cps, cand, min_x, max_x, min_y, max_y);
            }
        }
    }

    Track::new(cps, laps)
}

fn clamp_int_point(x: f64, y: f64, min_x: f64, max_x: f64, min_y: f64, max_y: f64) -> Vec2 {
    Vec2::new(
        x.clamp(min_x, max_x).round(),
        y.clamp(min_y, max_y).round(),
    )
}

fn sample_point(rng: &mut Xorshift64, min_x: f64, max_x: f64, min_y: f64, max_y: f64) -> Vec2 {
    Vec2::new(
        rng.gen_range_f64(min_x, max_x).round(),
        rng.gen_range_f64(min_y, max_y).round(),
    )
}

fn push_valid_or_fallback(
    rng: &mut Xorshift64,
    cps: &mut Vec<Vec2>,
    initial: Vec2,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
) {
    if is_far_enough(cps, initial, MIN_CP_SPACING) {
        cps.push(initial);
        return;
    }

    for _ in 0..256 {
        let cand = sample_point(rng, min_x, max_x, min_y, max_y);
        if is_far_enough(cps, cand, MIN_CP_SPACING) {
            cps.push(cand);
            return;
        }
    }

    // Deterministic grid fallback maximizing minimum distance to existing checkpoints.
    let mut best = initial;
    let mut best_min_dist = -1.0;
    for gx in 0..10 {
        for gy in 0..6 {
            let x = (min_x + (max_x - min_x) * (gx as f64) / 9.0).round();
            let y = (min_y + (max_y - min_y) * (gy as f64) / 5.0).round();
            let cand = Vec2::new(x, y);
            let min_d = cps
                .iter()
                .map(|p| p.dist(cand))
                .fold(f64::INFINITY, f64::min);
            if min_d > best_min_dist {
                best_min_dist = min_d;
                best = cand;
            }
        }
    }
    cps.push(best);
}

fn is_far_enough(cps: &[Vec2], cand: Vec2, min_dist: f64) -> bool {
    let min_sq = min_dist * min_dist;
    cps.iter().all(|p| p.dist_sq(cand) >= min_sq)
}
