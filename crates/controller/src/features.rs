use core::f64::consts::PI;
use sim::{PodState, Vec2};

/// Distance normalization scale (units).
pub const D_MAX: f64 = 6000.0;

/// Speed normalization scale for Racer features (units/turn).
pub const V_MAX: f64 = 800.0;

/// Relative speed normalization scale for Blocker features (units/turn).
pub const V_REL_MAX: f64 = 1200.0;

/// Divisor converting Blocker-to-opponent distance into lead turns.
pub const BLOCKER_LEAD_DIVISOR: f64 = 600.0;

/// Maximum lookahead horizon (turns) for Blocker intercept prediction.
pub const BLOCKER_MAX_LEAD_TURNS: f64 = 4.0;

const EPS_SQ: f64 = 1e-24;

/// Deduplicated normalized polar features for the **Racer** role (`5` inputs).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct RacerFeatures {
    /// Signed angle to next Checkpoint normalized by `pi` in `[-1, 1]`.
    pub theta_cp1_norm: f64,
    /// Signed lateral velocity perpendicular to `pod -> cp1` normalized by `800` in `[-1, 1]`.
    pub v_perp_norm: f64,
    /// Signed corner turn angle `(pod -> cp1) -> (cp1 -> cp2)` normalized by `pi` in `[-1, 1]`.
    pub theta_next_norm: f64,
    /// Distance to next Checkpoint normalized by `6000` in `[0, 1]`.
    pub d_cp1_norm: f64,
    /// Pod speed normalized by `800` in `[0, 1]`.
    pub speed_norm: f64,
}

impl RacerFeatures {
    pub const NUM_FEATURES: usize = 5;

    #[inline]
    pub const fn as_array(&self) -> [f64; Self::NUM_FEATURES] {
        [
            self.theta_cp1_norm,
            self.v_perp_norm,
            self.theta_next_norm,
            self.d_cp1_norm,
            self.speed_norm,
        ]
    }

    #[inline]
    pub const fn from_array(a: [f64; Self::NUM_FEATURES]) -> Self {
        Self {
            theta_cp1_norm: a[0],
            v_perp_norm: a[1],
            theta_next_norm: a[2],
            d_cp1_norm: a[3],
            speed_norm: a[4],
        }
    }

    /// Returns the 4 inputs expected by `AnfisSpec::racer_steering()`.
    #[inline]
    pub const fn steering_inputs(&self) -> [f64; 4] {
        [
            self.theta_cp1_norm,
            self.v_perp_norm,
            self.theta_next_norm,
            self.d_cp1_norm,
        ]
    }

    /// Returns the 4 inputs expected by `AnfisSpec::racer_thrust()`.
    #[inline]
    pub fn thrust_inputs(&self) -> [f64; 4] {
        [
            self.theta_cp1_norm.abs(),
            self.d_cp1_norm,
            self.speed_norm,
            self.theta_next_norm.abs(),
        ]
    }

    /// Clamps every feature to its valid domain (`[-1, 1]` or `[0, 1]`), mapping `NaN` to `0.0`.
    #[inline]
    pub fn clamped(self) -> Self {
        Self {
            theta_cp1_norm: clamp_finite(self.theta_cp1_norm, -1.0, 1.0),
            v_perp_norm: clamp_finite(self.v_perp_norm, -1.0, 1.0),
            theta_next_norm: clamp_finite(self.theta_next_norm, -1.0, 1.0),
            d_cp1_norm: clamp_finite(self.d_cp1_norm, 0.0, 1.0),
            speed_norm: clamp_finite(self.speed_norm, 0.0, 1.0),
        }
    }
}

/// Deduplicated normalized polar features for the **Blocker** role (`5` inputs).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct BlockerFeatures {
    /// Signed angle to intercept point normalized by `pi` in `[-1, 1]`.
    pub theta_int_norm: f64,
    /// Signed lateral relative velocity `(blocker.vel - opp.vel)` perpendicular to `blocker -> intercept`
    /// normalized by `1200` in `[-1, 1]`.
    pub v_perp_rel_norm: f64,
    /// Signed angle of `(opp_pos -> opp_next_cp)` relative to `(blocker_pos -> opp_pos)`
    /// normalized by `pi` in `[-1, 1]`.
    pub theta_opp_cp_norm: f64,
    /// Distance to intercept point normalized by `6000` in `[0, 1]`.
    pub d_int_norm: f64,
    /// Signed parallel approach relative velocity `(blocker.vel - opp.vel)` along `blocker -> intercept`
    /// normalized by `1200` in `[-1, 1]`.
    pub v_parallel_rel_norm: f64,
}

impl BlockerFeatures {
    pub const NUM_FEATURES: usize = 5;

    #[inline]
    pub const fn as_array(&self) -> [f64; Self::NUM_FEATURES] {
        [
            self.theta_int_norm,
            self.v_perp_rel_norm,
            self.theta_opp_cp_norm,
            self.d_int_norm,
            self.v_parallel_rel_norm,
        ]
    }

    #[inline]
    pub const fn from_array(a: [f64; Self::NUM_FEATURES]) -> Self {
        Self {
            theta_int_norm: a[0],
            v_perp_rel_norm: a[1],
            theta_opp_cp_norm: a[2],
            d_int_norm: a[3],
            v_parallel_rel_norm: a[4],
        }
    }

    /// Returns the 4 inputs expected by `AnfisSpec::blocker_steering()`.
    #[inline]
    pub const fn steering_inputs(&self) -> [f64; 4] {
        [
            self.theta_int_norm,
            self.v_perp_rel_norm,
            self.theta_opp_cp_norm,
            self.d_int_norm,
        ]
    }

    /// Returns the 3 inputs expected by `AnfisSpec::blocker_thrust()`.
    #[inline]
    pub fn thrust_inputs(&self) -> [f64; 3] {
        [
            self.theta_int_norm.abs(),
            self.d_int_norm,
            self.v_parallel_rel_norm,
        ]
    }

    /// Clamps every feature to its valid domain (`[-1, 1]` or `[0, 1]`), mapping `NaN` to `0.0`.
    #[inline]
    pub fn clamped(self) -> Self {
        Self {
            theta_int_norm: clamp_finite(self.theta_int_norm, -1.0, 1.0),
            v_perp_rel_norm: clamp_finite(self.v_perp_rel_norm, -1.0, 1.0),
            theta_opp_cp_norm: clamp_finite(self.theta_opp_cp_norm, -1.0, 1.0),
            d_int_norm: clamp_finite(self.d_int_norm, 0.0, 1.0),
            v_parallel_rel_norm: clamp_finite(self.v_parallel_rel_norm, -1.0, 1.0),
        }
    }
}

/// Computes the signed angle in radians `[-pi, pi]` from `from` to `to` in Y-down coordinates.
///
/// Positive means `to` is clockwise from `from`. Returns `0.0` if either vector has near-zero length.
#[inline]
pub fn signed_angle_rad(from: Vec2, to: Vec2) -> f64 {
    if from.norm_sq() <= EPS_SQ || to.norm_sq() <= EPS_SQ {
        return 0.0;
    }
    let cross = from.cross(to);
    let clean_cross = if cross == 0.0 { 0.0 } else { cross };
    clean_cross.atan2(from.dot(to))
}

/// Returns the unit vector in the direction of `v`, or `Vec2::ZERO` if `v` has near-zero length.
#[inline]
pub fn unit_or_zero(v: Vec2) -> Vec2 {
    let norm_sq = v.norm_sq();
    if norm_sq <= EPS_SQ {
        Vec2::ZERO
    } else {
        v * (1.0 / norm_sq.sqrt())
    }
}

/// Computes the deterministic Blocker intercept point `opp.pos + lead_t * opp.vel`
/// with `lead_t = (dist / 600.0).clamp(0.0, 4.0)`.
#[inline]
pub fn blocker_intercept_point(blocker_pos: Vec2, opp: &PodState) -> Vec2 {
    let dist = blocker_pos.dist(opp.pos);
    let lead_t = (dist / BLOCKER_LEAD_DIVISOR).clamp(0.0, BLOCKER_MAX_LEAD_TURNS);
    opp.pos + opp.vel * lead_t
}

/// Extracts deduplicated normalized polar features for a **Racer** Pod in Y-down coordinates.
pub fn extract_racer_features(pod: &PodState, cp1: Vec2, cp2: Vec2) -> RacerFeatures {
    let heading = Vec2::from_angle_deg(pod.angle_deg);
    let to_cp1 = cp1 - pod.pos;
    let d_cp1 = to_cp1.norm();
    let dir_cp1 = unit_or_zero(to_cp1);

    let theta_cp1 = signed_angle_rad(heading, to_cp1);
    let v_perp = dir_cp1.cross(pod.vel);
    // Explicitly return 0.0 when cp2 == cp1 (e.g. Lap-1 blind mode) to avoid atan2(0, 0).
    let next_leg = cp2 - cp1;
    let theta_next = if next_leg.norm_sq() <= EPS_SQ {
        0.0
    } else {
        signed_angle_rad(to_cp1, next_leg)
    };
    let speed = pod.vel.norm();

    RacerFeatures {
        theta_cp1_norm: theta_cp1 / PI,
        v_perp_norm: v_perp / V_MAX,
        theta_next_norm: theta_next / PI,
        d_cp1_norm: d_cp1 / D_MAX,
        speed_norm: speed / V_MAX,
    }
    .clamped()
}

/// Extracts deduplicated normalized polar features for a **Blocker** Pod in Y-down coordinates.
pub fn extract_blocker_features(
    blocker: &PodState,
    opp_racer: &PodState,
    opp_next_cp: Vec2,
) -> BlockerFeatures {
    let intercept = blocker_intercept_point(blocker.pos, opp_racer);
    let heading = Vec2::from_angle_deg(blocker.angle_deg);
    let to_int = intercept - blocker.pos;
    let d_int = to_int.norm();
    let dir_int = unit_or_zero(to_int);

    let theta_int = signed_angle_rad(heading, to_int);
    let v_rel = blocker.vel - opp_racer.vel;
    let v_perp_rel = dir_int.cross(v_rel);
    let v_parallel_rel = dir_int.dot(v_rel);
    let theta_opp_cp = signed_angle_rad(opp_racer.pos - blocker.pos, opp_next_cp - opp_racer.pos);

    BlockerFeatures {
        theta_int_norm: theta_int / PI,
        v_perp_rel_norm: v_perp_rel / V_REL_MAX,
        theta_opp_cp_norm: theta_opp_cp / PI,
        d_int_norm: d_int / D_MAX,
        v_parallel_rel_norm: v_parallel_rel / V_REL_MAX,
    }
    .clamped()
}

#[inline]
fn clamp_finite(x: f64, lo: f64, hi: f64) -> f64 {
    if x.is_finite() {
        x.clamp(lo, hi)
    } else if x.is_nan() {
        0.0
    } else if x.is_sign_negative() {
        lo
    } else {
        hi
    }
}
