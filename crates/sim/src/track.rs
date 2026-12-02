use crate::physics::{ARENA_HEIGHT, ARENA_WIDTH, DEFAULT_LAPS};
use crate::vec2::Vec2;

const TRAINING_TRACK_SEED: u64 = 0x5452_4149_4E5F_0001;
const UNSEEN_TRACK_SEED: u64 = 0x554E_5345_454E_0002;
const HAIRPIN_TRACK_SEED: u64 = 0x4841_4952_5049_0003;
const DYNAMIC_TRACK_SEED_BASE: u64 = 0x4459_4E41_4D49_0000;
const SAFE_MARGIN_X: f64 = 1600.0;
const SAFE_MARGIN_Y: f64 = 1600.0;
const MIN_CP_SPACING: f64 = 2200.0;
const TIGHT_HAIRPIN_MIN_SPACING: f64 = 1400.0;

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

/// Generates 4 deterministic close-range sharp-reversal hairpin tracks (spacing `1400..2000`
/// units, `140°..175°` bends) designed to harden cornering without altering the 12-track benchmark.
pub fn generate_tight_hairpin_tracks() -> Vec<Track> {
    let mut rng = Xorshift64::new(HAIRPIN_TRACK_SEED);
    let bounds = TrackBounds::arena_safe();
    let cx = ARENA_WIDTH * 0.5;
    let cy = ARENA_HEIGHT * 0.5;

    let mut tracks = Vec::with_capacity(4);
    for idx in 0..4usize {
        let mut cps = Vec::with_capacity(4);
        let base = bounds.clamp_int_point(
            cx + rng.gen_range_f64(-2200.0, 2200.0),
            cy + rng.gen_range_f64(-1200.0, 1200.0),
        );
        cps.push(base);

        // Build a close-range 140°..175° zig-zag reversal pair, then a fast exit and return.
        let mut heading = rng.gen_range_f64(0.0, core::f64::consts::TAU);
        let turn_sign = if idx.is_multiple_of(2) { 1.0 } else { -1.0 };
        let steps = [
            (rng.gen_range_f64(1480.0, 1920.0), 0.0),
            (
                rng.gen_range_f64(1500.0, 1980.0),
                turn_sign * rng.gen_range_f64(2.45, 3.00), // ~140°..172° reversal
            ),
            (
                rng.gen_range_f64(4200.0, 6200.0),
                -turn_sign * rng.gen_range_f64(2.35, 2.90),
            ),
        ];
        for (dist, delta_ang) in steps {
            heading += delta_ang;
            let raw_x = cps.last().unwrap().x + dist * heading.cos();
            let raw_y = cps.last().unwrap().y + dist * heading.sin();
            let cand = bounds.clamp_int_point(raw_x, raw_y);
            if is_far_enough(&cps, cand, TIGHT_HAIRPIN_MIN_SPACING) {
                cps.push(cand);
            } else {
                push_valid_or_fallback(&mut rng, &mut cps, cand, bounds);
            }
        }
        tracks.push(Track::new(cps, DEFAULT_LAPS));
    }
    tracks
}

/// Returns the 12 frozen benchmark training tracks plus the 4 tight-hairpin tracks (`16` total).
pub fn generate_augmented_training_tracks() -> Vec<Track> {
    let mut tracks = generate_training_tracks();
    tracks.extend(generate_tight_hairpin_tracks());
    tracks
}

#[inline]
const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

/// Generates a deterministic Common Random Numbers (`CRN`) dynamic training track mini-batch
/// for `(seed, batch_idx)` from a seed namespace strictly disjoint from `UNSEEN_TRACK_SEED`
/// and the frozen 12-track benchmark. Includes compact 3-checkpoint tight-reversal triangles
/// alongside tight hairpins, loops, figure-eights, sprints, and scatter tracks.
pub fn generate_dynamic_training_tracks(seed: u64, batch_idx: usize, count: usize) -> Vec<Track> {
    assert!(count > 0, "dynamic track batch requires count >= 1");
    let mixed = splitmix64(
        DYNAMIC_TRACK_SEED_BASE ^ splitmix64(seed) ^ splitmix64((batch_idx as u64).wrapping_add(1)),
    );
    let mut rng = Xorshift64::new(mixed);
    (0..count)
        .map(|i| match i % 6 {
            0 => generate_compact_triangle_hairpin(&mut rng),
            1 => generate_dynamic_tight_hairpin(&mut rng, i),
            2 => {
                let n = 3 + rng.gen_range_usize(0, 4);
                generate_track_with_rng(&mut rng, n, DEFAULT_LAPS, TrackArchetype::AngularLoop)
            }
            3 => {
                let n = 4 + rng.gen_range_usize(0, 3);
                generate_track_with_rng(&mut rng, n, DEFAULT_LAPS, TrackArchetype::FigureEight)
            }
            4 => {
                let n = 3 + rng.gen_range_usize(0, 3);
                generate_track_with_rng(&mut rng, n, DEFAULT_LAPS, TrackArchetype::HairpinSprint)
            }
            _ => {
                let n = 3 + rng.gen_range_usize(0, 4);
                generate_track_with_rng(&mut rng, n, DEFAULT_LAPS, TrackArchetype::Scatter)
            }
        })
        .collect()
}

fn generate_compact_triangle_hairpin(rng: &mut Xorshift64) -> Track {
    let bounds = TrackBounds::arena_safe();
    let cx = ARENA_WIDTH * 0.5 + rng.gen_range_f64(-1800.0, 1800.0);
    let cy = ARENA_HEIGHT * 0.5 + rng.gen_range_f64(-900.0, 900.0);
    let p0 = bounds.clamp_int_point(cx, cy);
    let heading = rng.gen_range_f64(0.0, core::f64::consts::TAU);
    let sign = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };

    // Long/medium opener into a tight 1500..2350 short leg with a sharp reversal back to p0.
    let d01 = rng.gen_range_f64(2600.0, 4800.0);
    let p1 = bounds.clamp_int_point(p0.x + d01 * heading.cos(), p0.y + d01 * heading.sin());
    let d12 = rng.gen_range_f64(1500.0, 2350.0);
    let ang12 = heading + sign * rng.gen_range_f64(2.15, 2.75);
    let p2 = bounds.clamp_int_point(p1.x + d12 * ang12.cos(), p1.y + d12 * ang12.sin());

    let mut cps = vec![p0];
    for cand in [p1, p2] {
        if is_far_enough(&cps, cand, TIGHT_HAIRPIN_MIN_SPACING) {
            cps.push(cand);
        } else {
            push_valid_or_fallback(rng, &mut cps, cand, bounds);
        }
    }
    Track::new(cps, DEFAULT_LAPS)
}

fn generate_dynamic_tight_hairpin(rng: &mut Xorshift64, idx: usize) -> Track {
    let bounds = TrackBounds::arena_safe();
    let cx = ARENA_WIDTH * 0.5;
    let cy = ARENA_HEIGHT * 0.5;
    let base = bounds.clamp_int_point(
        cx + rng.gen_range_f64(-2200.0, 2200.0),
        cy + rng.gen_range_f64(-1200.0, 1200.0),
    );
    let mut cps = vec![base];
    let mut heading = rng.gen_range_f64(0.0, core::f64::consts::TAU);
    let turn_sign = if idx.is_multiple_of(2) { 1.0 } else { -1.0 };
    let steps = [
        (rng.gen_range_f64(1480.0, 1950.0), 0.0),
        (
            rng.gen_range_f64(1480.0, 1980.0),
            turn_sign * rng.gen_range_f64(2.40, 3.00),
        ),
        (
            rng.gen_range_f64(4000.0, 6200.0),
            -turn_sign * rng.gen_range_f64(2.30, 2.90),
        ),
    ];
    for (dist, delta_ang) in steps {
        heading += delta_ang;
        let cand = bounds.clamp_int_point(
            cps.last().unwrap().x + dist * heading.cos(),
            cps.last().unwrap().y + dist * heading.sin(),
        );
        if is_far_enough(&cps, cand, TIGHT_HAIRPIN_MIN_SPACING) {
            cps.push(cand);
        } else {
            push_valid_or_fallback(rng, &mut cps, cand, bounds);
        }
    }
    Track::new(cps, DEFAULT_LAPS)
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

#[derive(Debug, Clone, Copy)]
struct TrackBounds {
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl TrackBounds {
    fn arena_safe() -> Self {
        Self {
            min_x: SAFE_MARGIN_X,
            max_x: ARENA_WIDTH - SAFE_MARGIN_X,
            min_y: SAFE_MARGIN_Y,
            max_y: ARENA_HEIGHT - SAFE_MARGIN_Y,
        }
    }

    fn clamp_int_point(self, x: f64, y: f64) -> Vec2 {
        Vec2::new(
            x.clamp(self.min_x, self.max_x).round(),
            y.clamp(self.min_y, self.max_y).round(),
        )
    }

    fn sample_point(self, rng: &mut Xorshift64) -> Vec2 {
        Vec2::new(
            rng.gen_range_f64(self.min_x, self.max_x).round(),
            rng.gen_range_f64(self.min_y, self.max_y).round(),
        )
    }
}

fn generate_track_with_rng(
    rng: &mut Xorshift64,
    num_checkpoints: usize,
    laps: usize,
    archetype: TrackArchetype,
) -> Track {
    let bounds = TrackBounds::arena_safe();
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
                let cand = bounds.clamp_int_point(cx + rx * angle.cos(), cy + ry * angle.sin());
                push_valid_or_fallback(rng, &mut cps, cand, bounds);
            }
        }
        TrackArchetype::FigureEight => {
            let phase = rng.gen_range_f64(0.0, core::f64::consts::TAU);
            for i in 0..num_checkpoints {
                let t = phase + (i as f64) * core::f64::consts::TAU / (num_checkpoints as f64);
                let rx = rng.gen_range_f64(4800.0, 6000.0);
                let ry = rng.gen_range_f64(2200.0, 2800.0);
                let cand = bounds.clamp_int_point(cx + rx * t.sin(), cy + ry * (2.0 * t).sin());
                push_valid_or_fallback(rng, &mut cps, cand, bounds);
            }
        }
        TrackArchetype::HairpinSprint => {
            // Long diagonal span paired with tight return bends.
            let flip_x = if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 };
            for i in 0..num_checkpoints {
                let side = if i % 2 == 0 { -1.0 } else { 1.0 };
                let x = cx + flip_x * side * rng.gen_range_f64(3200.0, 6000.0);
                let y = cy + rng.gen_range_f64(-2700.0, 2700.0);
                let cand = bounds.clamp_int_point(x, y);
                push_valid_or_fallback(rng, &mut cps, cand, bounds);
            }
        }
        TrackArchetype::Scatter => {
            for _ in 0..num_checkpoints {
                let cand = bounds.sample_point(rng);
                push_valid_or_fallback(rng, &mut cps, cand, bounds);
            }
        }
    }

    Track::new(cps, laps)
}

fn push_valid_or_fallback(
    rng: &mut Xorshift64,
    cps: &mut Vec<Vec2>,
    initial: Vec2,
    bounds: TrackBounds,
) {
    if is_far_enough(cps, initial, MIN_CP_SPACING) {
        cps.push(initial);
        return;
    }

    for _ in 0..256 {
        let cand = bounds.sample_point(rng);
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
            let x = (bounds.min_x + (bounds.max_x - bounds.min_x) * (gx as f64) / 9.0).round();
            let y = (bounds.min_y + (bounds.max_y - bounds.min_y) * (gy as f64) / 5.0).round();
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
