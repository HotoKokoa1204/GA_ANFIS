//! Pure-`std` 1:1 CodinGame Mad Pod Racing physics simulator and deterministic track generator.

pub mod physics;
pub mod track;
pub mod vec2;

pub use physics::{
    Action, CheckpointCrossing, CollisionEvent, FinishReason, MatchConfig, MatchStatus,
    PodCommand, PodState, SimState, TurnEvents, TurnResult, ARENA_HEIGHT, ARENA_WIDTH,
    BOOST_THRUST, CHECKPOINT_RADIUS, DEFAULT_LAPS, FRICTION, MAX_THRUST, MAX_TURN_DEG, MIN_IMPULSE,
    POD_RADIUS, SHIELD_LOCKOUT_TURNS, SHIELD_MASS, TIMEOUT_TURNS,
};
pub use track::{
    generate_augmented_training_tracks, generate_dynamic_training_tracks,
    generate_tight_hairpin_tracks, generate_track, generate_training_tracks,
    generate_unseen_tracks, Track, Xorshift64,
};
pub use vec2::{wrap_deg_360, wrap_deg_signed, Vec2};
