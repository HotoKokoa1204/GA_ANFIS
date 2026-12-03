//! Pure-`std` zero-order Sugeno ANFIS engine with Ruspini triangular MFs and symmetry compression.

mod engine;
mod error;
mod mf;
mod spec;

pub use engine::SugenoAnfis;
pub use error::AnfisError;
pub use mf::{MembershipFunction, MfKind, MIN_MF_SPACING, NON_NEGATIVE_3_C0_MAX};
pub use spec::{
    AnfisSpec, Symmetry, MAX_INPUTS, MAX_RULES, MAX_STEERING_CONSEQUENT_DEG,
    MAX_TERMINAL_RACE_VALUE, MAX_TERMINAL_SPACE_VALUE, MAX_TERMINAL_VALUE, MAX_THRUST,
};
