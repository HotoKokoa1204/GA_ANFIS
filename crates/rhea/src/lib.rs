//! Pure-`std` Rolling Horizon Evolutionary Algorithm (`RHEA`) planner and progress-anchored
//! 4D `ValueAnfis` terminal evaluator for 1v1 and 2v2 Mad Pod Racing.

pub mod planner;
pub mod value;

pub use planner::{RheaConfig, RheaPlanner, SearchBudget, SpecialAction, StepAction, HORIZON};
pub use value::{
    continuous_pod_progress, extract_value_features, extract_value_features_with_lockout,
    team_continuous_progress, ValueAnfis, PROGRESS_CHECKPOINT_WEIGHT, PROGRESS_DIST_SCALE,
    TERMINAL_TURN_BONUS, TERMINAL_WIN_SCORE,
};
