//! Single-file CodinGame Rust submission bundler and parity verification.

pub mod bundler;
pub mod checkpoint;
pub mod weights;

pub use bundler::{
    bundle_submission, bundle_submission_with_options, write_submission,
    write_submission_with_options, BundleOptions,
};
pub use checkpoint::{
    load_checkpoint_json, load_value_checkpoint_json, parse_checkpoint_json,
    parse_value_checkpoint_json,
};
pub use weights::{
    default_trained_weights, ExportError, TrainedWeights, MAX_CODINGAME_SOURCE_CHARS,
};
