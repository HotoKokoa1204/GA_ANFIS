//! Single-file CodinGame Rust submission bundler and parity verification.

pub mod bundler;
pub mod checkpoint;
pub mod weights;

pub use bundler::{bundle_submission, write_submission};
pub use checkpoint::{load_checkpoint_json, parse_checkpoint_json};
pub use weights::{
    default_trained_weights, ExportError, TrainedWeights, MAX_CODINGAME_SOURCE_CHARS,
};
