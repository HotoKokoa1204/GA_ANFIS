//! Pure-`std` unified Controller trait, dynamic role assignment, polar features, and Boost/Shield triggers.

pub mod anfis_controller;
pub mod controller;
pub mod features;
pub mod role;
pub mod team;
pub mod triggers;

pub use anfis_controller::{AnfisController, RoleAnfis};
pub use controller::{
    control_features_for_role, eval_role_turn0, project_pod_command, ContinuousControl, Controller,
    PodObservation, STEERING_PROJECTION_DIST,
};
pub use features::{
    blocker_intercept_point, extract_blocker_features, extract_racer_features, signed_angle_rad,
    unit_or_zero, BlockerFeatures, RacerFeatures, BLOCKER_LEAD_DIVISOR, BLOCKER_MAX_LEAD_TURNS,
    D_MAX, V_MAX, V_REL_MAX,
};
pub use role::{compare_race_progress, leading_pod, Role, RoleAssigner, ROLE_HYSTERESIS_DIST};
pub use team::TeamController;
pub use triggers::{
    resolve_action, BLOCKER_SHIELD_REL_SPEED, BOOST_MAX_ANGLE_DEG, BOOST_MIN_DIST,
    RACER_SHIELD_REL_SPEED,
};
