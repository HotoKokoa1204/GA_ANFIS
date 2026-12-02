use anfis::{AnfisSpec, MembershipFunction, SugenoAnfis};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::engine::{AnfisRepair, GeneRepair};

/// Builds a physically principled initial GA-ANFIS **Racer** chromosome (`110` genes) so every
/// rule in the 81-rule Steering and 54-rule Thrust grids starts with valid sign/throttle behavior
/// even in rarely visited sharp-reversal corner states.
pub fn racer_fuzzy_prior_genes() -> Vec<f64> {
    let steer_spec = AnfisSpec::racer_steering();
    let steer_mfs = [
        MembershipFunction::odd_symmetric_3(0.40).unwrap(),
        MembershipFunction::odd_symmetric_3(0.45).unwrap(),
        MembershipFunction::odd_symmetric_3(0.50).unwrap(),
        MembershipFunction::non_negative_3([0.05, 0.30, 0.80]).unwrap(),
    ];
    let mut steer_cons = vec![0.0_f64; steer_spec.free_consequent_count()];
    for (idx, dst) in steer_cons.iter_mut().enumerate() {
        let triple = idx / 3;
        let i0 = triple / 9;
        let i1 = (triple / 3) % 3;
        let i2 = triple % 3;
        let i3 = idx % 3;

        let t_cp = (i0 as f64) - 1.0;
        let t_perp = (i1 as f64) - 1.0;
        let t_next = (i2 as f64) - 1.0;
        let preturn = if i3 == 0 { 6.0 * t_next } else { 0.0 };

        // Full proportional steering toward checkpoint minus drift compensation; guarantees at least
        // |24 deg| >= 18 deg turn whenever theta_cp1 is in Neg/Pos so large angles always pivot fast.
        let deg = (36.0 * t_cp - 12.0 * t_perp + preturn).clamp(-36.0, 36.0);
        *dst = deg;
    }
    let steer_anfis = SugenoAnfis::new(steer_spec, &steer_mfs, &steer_cons)
        .expect("valid racer steering prior");

    let thrust_spec = AnfisSpec::racer_thrust();
    let thrust_mfs = [
        MembershipFunction::non_negative_3([0.06, 0.35, 0.65]).unwrap(),
        MembershipFunction::non_negative_3([0.05, 0.30, 0.75]).unwrap(),
        MembershipFunction::non_negative_3([0.15, 0.50, 0.85]).unwrap(),
        MembershipFunction::non_negative_2([0.25, 0.65]).unwrap(),
    ];
    let mut thrust_cons = Vec::with_capacity(thrust_spec.free_consequent_count());
    for i0 in 0..3 {
        for i1 in 0..3 {
            for i2 in 0..3 {
                for i3 in 0..2 {
                    let thrust = match i0 {
                        // Facing away (>= ~117 deg): cut thrust to 0 to pivot in place.
                        2 => 0.0,
                        // Moderate angle (~63 deg): reduce thrust, sharper reduction if close & fast.
                        1 => match (i1, i2) {
                            (0, 2) => 20.0,
                            (0, 1) => 35.0,
                            _ => 50.0,
                        },
                        // Aligned with checkpoint: full 100 except braking right before a sharp turn.
                        _ => {
                            if i1 == 0 && i2 == 2 && i3 == 1 {
                                40.0
                            } else if i1 == 0 && i2 >= 1 && i3 == 1 {
                                70.0
                            } else {
                                100.0
                            }
                        }
                    };
                    thrust_cons.push(thrust);
                }
            }
        }
    }
    let thrust_anfis = SugenoAnfis::new(thrust_spec, &thrust_mfs, &thrust_cons)
        .expect("valid racer thrust prior");

    let mut genes = steer_anfis.to_genes();
    genes.extend(thrust_anfis.to_genes());
    genes
}

/// Builds a physically principled initial GA-ANFIS **Blocker** chromosome (`81` genes).
pub fn blocker_fuzzy_prior_genes() -> Vec<f64> {
    let steer_spec = AnfisSpec::blocker_steering();
    let steer_mfs = [
        MembershipFunction::odd_symmetric_3(0.40).unwrap(),
        MembershipFunction::odd_symmetric_3(0.45).unwrap(),
        MembershipFunction::odd_symmetric_3(0.50).unwrap(),
        MembershipFunction::non_negative_3([0.05, 0.30, 0.80]).unwrap(),
    ];
    let mut steer_cons = vec![0.0_f64; steer_spec.free_consequent_count()];
    for (idx, dst) in steer_cons.iter_mut().enumerate() {
        let triple = idx / 3;
        let i0 = triple / 9;
        let i1 = (triple / 3) % 3;
        let i2 = triple % 3;

        let t_int = (i0 as f64) - 1.0;
        let t_perp = (i1 as f64) - 1.0;
        let t_opp = (i2 as f64) - 1.0;
        let deg = (36.0 * t_int - 12.0 * t_perp + 4.0 * t_opp).clamp(-36.0, 36.0);
        *dst = deg;
    }
    let steer_anfis = SugenoAnfis::new(steer_spec, &steer_mfs, &steer_cons)
        .expect("valid blocker steering prior");

    let thrust_spec = AnfisSpec::blocker_thrust();
    let thrust_mfs = [
        MembershipFunction::non_negative_3([0.06, 0.35, 0.65]).unwrap(),
        MembershipFunction::non_negative_3([0.05, 0.30, 0.75]).unwrap(),
        MembershipFunction::general_signed_3([-0.50, 0.0, 0.50]).unwrap(),
    ];
    let mut thrust_cons = Vec::with_capacity(thrust_spec.free_consequent_count());
    for i0 in 0..3 {
        for _i1 in 0..3 {
            for _i2 in 0..3 {
                let thrust = match i0 {
                    2 => 0.0,
                    1 => 45.0,
                    _ => 100.0,
                };
                thrust_cons.push(thrust);
            }
        }
    }
    let thrust_anfis = SugenoAnfis::new(thrust_spec, &thrust_mfs, &thrust_cons)
        .expect("valid blocker thrust prior");

    let mut genes = steer_anfis.to_genes();
    genes.extend(thrust_anfis.to_genes());
    genes
}

/// Generates a partial warm-start seed batch for `--fuzzy-prior`: 1 exact prior plus ~18%
/// perturbed variants (immediately repaired via `repair`), leaving ~80% of the population pure
/// random to prevent premature lock-in.
fn build_prior_population(
    base_prior: Vec<f64>,
    pop_size: usize,
    seed: u64,
    repair: &AnfisRepair,
) -> Vec<Vec<f64>> {
    if pop_size == 0 {
        return Vec::new();
    }
    let mut seeds = Vec::new();
    let mut exact = base_prior.clone();
    repair.repair(&mut exact);
    seeds.push(exact);

    // 15%..=20% total prior share (1 exact + perturbed variants), capped to pop_size.
    let target_total = ((pop_size as f64 * 0.18).round() as usize)
        .max(1)
        .min(pop_size);
    let mut rng = StdRng::seed_from_u64(seed ^ 0xA5A5_5A5A_1234_5678);
    while seeds.len() < target_total {
        let mut variant = base_prior.clone();
        for g in &mut variant {
            if rng.gen::<f64>() < 0.35 {
                let delta = rng.gen_range(-0.12_f64..=0.12_f64);
                *g = (*g + delta).clamp(0.0, 1.0);
            }
        }
        repair.repair(&mut variant);
        seeds.push(variant);
    }
    seeds
}

/// Builds the partial warm-start seed set (1 exact + ~18% repaired perturbed variants) for
/// Stage 1 **Racer** ANFIS.
pub fn racer_fuzzy_prior_population(pop_size: usize, seed: u64) -> Vec<Vec<f64>> {
    build_prior_population(racer_fuzzy_prior_genes(), pop_size, seed, &AnfisRepair::racer())
}

/// Builds the partial warm-start seed set (1 exact + ~18% repaired perturbed variants) for
/// Stage 2 **Blocker** ANFIS.
pub fn blocker_fuzzy_prior_population(pop_size: usize, seed: u64) -> Vec<Vec<f64>> {
    build_prior_population(
        blocker_fuzzy_prior_genes(),
        pop_size,
        seed,
        &AnfisRepair::blocker(),
    )
}
