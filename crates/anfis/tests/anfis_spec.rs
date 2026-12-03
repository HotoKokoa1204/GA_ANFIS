use anfis::{AnfisError, AnfisSpec, MembershipFunction, MfKind, SugenoAnfis, Symmetry};

#[test]
fn ruspini_partition_sums_to_one_across_domain_for_all_mf_kinds() {
    let mfs = [
        (MembershipFunction::odd_symmetric_3(0.4).unwrap(), -1.5_f64, 1.5_f64),
        (MembershipFunction::non_negative_3([0.1, 0.45, 0.85]).unwrap(), -0.2, 1.2),
        (MembershipFunction::non_negative_2([0.2, 0.7]).unwrap(), -0.2, 1.2),
        (MembershipFunction::general_signed_3([-0.6, 0.1, 0.8]).unwrap(), -1.5, 1.5),
    ];

    for (mf, lo, hi) in mfs {
        let steps = 200;
        for i in 0..=steps {
            let x = lo + (hi - lo) * (i as f64) / (steps as f64);
            let (mu, count) = mf.evaluate(x).unwrap();
            let sum: f64 = mu[..count].iter().sum();
            assert!(
                (sum - 1.0).abs() <= 1e-12,
                "sum(mu) != 1.0 for {mf:?} at x={x}: sum={sum}"
            );
            for &v in &mu[..count] {
                assert!((0.0..=1.0).contains(&v), "mu out of [0,1]: {v}");
            }
        }
    }

    // Check exact outer saturation and known triangular interpolation points.
    let odd = MembershipFunction::odd_symmetric_3(0.5).unwrap();
    assert_eq!(odd.evaluate(-0.5).unwrap(), ([1.0, 0.0, 0.0], 3));
    assert_eq!(odd.evaluate(-0.8).unwrap(), ([1.0, 0.0, 0.0], 3));
    assert_eq!(odd.evaluate(0.0).unwrap(), ([0.0, 1.0, 0.0], 3));
    assert_eq!(odd.evaluate(0.25).unwrap(), ([0.0, 0.5, 0.5], 3));
    assert_eq!(odd.evaluate(0.5).unwrap(), ([0.0, 0.0, 1.0], 3));
    assert_eq!(odd.evaluate(0.9).unwrap(), ([0.0, 0.0, 1.0], 3));

    let nn2 = MembershipFunction::non_negative_2([0.25, 0.75]).unwrap();
    assert_eq!(nn2.kind(), MfKind::NonNegative2);
    assert_eq!(nn2.evaluate(0.0).unwrap(), ([1.0, 0.0, 0.0], 2));
    assert_eq!(nn2.evaluate(0.5).unwrap(), ([0.5, 0.5, 0.0], 2));
    assert_eq!(nn2.evaluate(0.8).unwrap(), ([0.0, 1.0, 0.0], 2));

    // Invalid spacing or bounds must return Err.
    assert!(matches!(
        MembershipFunction::odd_symmetric_3(0.04),
        Err(AnfisError::InvalidMembershipFunction(_))
    ));
    assert!(matches!(
        MembershipFunction::non_negative_3([0.3, 0.5, 0.8]),
        Err(AnfisError::InvalidMembershipFunction(_))
    ));
    assert!(matches!(
        MembershipFunction::general_signed_3([-0.5, -0.48, 0.5]),
        Err(AnfisError::InvalidMembershipFunction(_))
    ));
}

#[test]
fn mf_gene_round_trip_and_ruspini_repair_enforce_monotonicity_and_spacing() {
    let valid_mfs = [
        MembershipFunction::odd_symmetric_3(0.35).unwrap(),
        MembershipFunction::non_negative_3([0.12, 0.45, 0.92]).unwrap(),
        MembershipFunction::non_negative_2([0.15, 0.85]).unwrap(),
        MembershipFunction::general_signed_3([-0.75, 0.05, 0.65]).unwrap(),
    ];

    for mf in valid_mfs {
        let mut buf = [0.0_f64; 3];
        let n = mf.write_genes(&mut buf);
        assert_eq!(n, mf.kind().gene_count());
        for &g in &buf[..n] {
            assert!((0.0..=1.0).contains(&g));
        }
        let decoded = MembershipFunction::from_genes(mf.kind(), &buf[..n]).unwrap();
        let (c_orig, k_orig) = mf.centers();
        let (c_dec, k_dec) = decoded.centers();
        assert_eq!(k_orig, k_dec);
        for i in 0..k_orig {
            assert!(
                (c_orig[i] - c_dec[i]).abs() <= 1e-12,
                "center mismatch for {:?}: {} vs {}",
                mf.kind(),
                c_orig[i],
                c_dec[i]
            );
        }
    }

    // Extreme / inverted / out-of-bounds mutated genes across all MF kinds.
    let cases: &[(MfKind, &[f64])] = &[
        (MfKind::OddSymmetric3, &[-0.4]),
        (MfKind::OddSymmetric3, &[1.7]),
        (MfKind::NonNegative3, &[0.0, 0.0, 0.0]),
        (MfKind::NonNegative3, &[1.0, 1.0, 1.0]),
        (MfKind::NonNegative3, &[0.9, 0.8, 0.1]),
        (MfKind::NonNegative3, &[1.3, -0.2, 0.27]),
        (MfKind::NonNegative2, &[0.98, 0.97]),
        (MfKind::NonNegative2, &[-0.5, 0.01]),
        (MfKind::GeneralSigned3, &[0.0, 0.0, 0.0]),
        (MfKind::GeneralSigned3, &[1.0, 1.0, 1.0]),
        (MfKind::GeneralSigned3, &[0.9, 0.2, 0.5]),
    ];

    for &(kind, raw) in cases {
        let mut genes = raw.to_vec();
        kind.repair_genes(&mut genes).unwrap();
        for &g in &genes {
            assert!((0.0..=1.0).contains(&g), "repaired gene out of [0,1]: {g}");
        }
        let mf = MembershipFunction::from_genes(kind, &genes).unwrap();
        let (centers, count) = mf.centers();
        for w in centers[..count].windows(2) {
            assert!(
                w[1] - w[0] >= 0.05,
                "spacing < 0.05 after repair for {kind:?}: {centers:?}"
            );
        }
        // Idempotent repair on valid genes.
        let mut again = genes.clone();
        kind.repair_genes(&mut again).unwrap();
        assert_eq!(genes, again);
    }
}

#[test]
fn anfis_specs_enforce_adr0002_bounds_and_expose_exact_compressed_gene_counts() {
    let rs = AnfisSpec::racer_steering();
    assert_eq!(rs.num_inputs(), 4);
    assert_eq!(rs.rule_count(), 81);
    assert_eq!(rs.free_consequent_count(), 39);
    assert_eq!(rs.gene_count(), 45);
    assert_eq!(rs.symmetry(), Symmetry::OddFirstThree);

    let rt = AnfisSpec::racer_thrust();
    assert_eq!(rt.num_inputs(), 4);
    assert_eq!(rt.rule_count(), 54);
    assert_eq!(rt.free_consequent_count(), 54);
    assert_eq!(rt.gene_count(), 65);
    assert_eq!(rt.symmetry(), Symmetry::None);

    let bs = AnfisSpec::blocker_steering();
    assert_eq!(bs.num_inputs(), 4);
    assert_eq!(bs.rule_count(), 81);
    assert_eq!(bs.free_consequent_count(), 39);
    assert_eq!(bs.gene_count(), 45);
    assert_eq!(bs.symmetry(), Symmetry::OddFirstThree);

    let bt = AnfisSpec::blocker_thrust();
    assert_eq!(bt.num_inputs(), 3);
    assert_eq!(bt.rule_count(), 27);
    assert_eq!(bt.free_consequent_count(), 27);
    assert_eq!(bt.gene_count(), 36);
    assert_eq!(bt.symmetry(), Symmetry::None);

    // Reject d = 0 or d > 4 per ADR-0002.
    assert!(matches!(
        AnfisSpec::new(&[], Symmetry::None, 0.0, 100.0),
        Err(AnfisError::InvalidSpec(_))
    ));
    assert!(matches!(
        AnfisSpec::new(
            &[
                MfKind::NonNegative3,
                MfKind::NonNegative3,
                MfKind::NonNegative3,
                MfKind::NonNegative3,
                MfKind::NonNegative2,
            ],
            Symmetry::None,
            0.0,
            100.0,
        ),
        Err(AnfisError::InvalidSpec(_))
    ));

    // Reject OddFirstThree on non-odd-symmetric axes or asymmetric consequent range.
    assert!(matches!(
        AnfisSpec::new(
            &[
                MfKind::OddSymmetric3,
                MfKind::NonNegative3,
                MfKind::OddSymmetric3,
            ],
            Symmetry::OddFirstThree,
            -36.0,
            36.0,
        ),
        Err(AnfisError::InvalidSpec(_))
    ));
    assert!(matches!(
        AnfisSpec::new(
            &[
                MfKind::OddSymmetric3,
                MfKind::OddSymmetric3,
                MfKind::OddSymmetric3,
            ],
            Symmetry::OddFirstThree,
            -18.0,
            36.0,
        ),
        Err(AnfisError::InvalidSpec(_))
    ));
}

#[test]
fn sugeno_anfis_evaluates_full_grid_weighted_average_for_thrust_architectures() {
    let spec = AnfisSpec::blocker_thrust();
    let mfs = [
        MembershipFunction::non_negative_3([0.0, 0.5, 1.0]).unwrap(),
        MembershipFunction::non_negative_3([0.0, 0.5, 1.0]).unwrap(),
        MembershipFunction::general_signed_3([-0.5, 0.0, 0.5]).unwrap(),
    ];
    let mut consequents = Vec::with_capacity(27);
    for i0 in 0..3 {
        for i1 in 0..3 {
            for i2 in 0..3 {
                consequents.push((i0 * 20 + i1 * 10 + i2 * 5) as f64);
            }
        }
    }
    let anfis = SugenoAnfis::new(spec, &mfs, &consequents).unwrap();
    assert_eq!(anfis.try_evaluate(&[0.5, 1.0, -0.5]).unwrap(), 40.0);
    assert!((anfis.try_evaluate(&[0.25, 0.75, 0.25]).unwrap() - 32.5).abs() <= 1e-12);
    // Outer saturation beyond [-0.5, 0.5] on GeneralSigned3 clamps to boundary term.
    assert_eq!(anfis.try_evaluate(&[0.0, 0.0, -1.0]).unwrap(), 0.0);
    assert_eq!(anfis.try_evaluate(&[1.0, 1.0, 1.0]).unwrap(), 70.0);

    // 4D Racer Thrust (3x3x3x2 = 54 rules).
    let rt_spec = AnfisSpec::racer_thrust();
    let rt_mfs = [
        MembershipFunction::non_negative_3([0.0, 0.5, 1.0]).unwrap(),
        MembershipFunction::non_negative_3([0.0, 0.5, 1.0]).unwrap(),
        MembershipFunction::non_negative_3([0.0, 0.5, 1.0]).unwrap(),
        MembershipFunction::non_negative_2([0.25, 0.75]).unwrap(),
    ];
    let mut rt_consequents = Vec::with_capacity(54);
    for i0 in 0..3 {
        for i1 in 0..3 {
            for i2 in 0..3 {
                for i3 in 0..2 {
                    rt_consequents.push((i0 * 16 + i1 * 12 + i2 * 8 + i3 * 20) as f64);
                }
            }
        }
    }
    let rt = SugenoAnfis::new(rt_spec, &rt_mfs, &rt_consequents).unwrap();
    // Midpoint on all 4 axes: E[i0]=0.5, E[i1]=1.5, E[i2]=0.5, E[i3]=0.5 => 8 + 18 + 4 + 10 = 40.
    assert!((rt.try_evaluate(&[0.25, 0.75, 0.25, 0.5]).unwrap() - 40.0).abs() <= 1e-12);

    // Error checks: input length mismatch and NaN.
    assert!(matches!(
        rt.try_evaluate(&[0.5, 0.5, 0.5]),
        Err(AnfisError::InputLengthMismatch { expected: 4, actual: 3 })
    ));
    assert!(matches!(
        rt.try_evaluate(&[0.5, f64::NAN, 0.5, 0.5]),
        Err(AnfisError::NonFiniteValue)
    ));
}

#[test]
fn steering_anfis_enforces_exact_odd_mirror_symmetry_and_zero_locked_center_rules() {
    let spec = AnfisSpec::racer_steering();
    let mfs = [
        MembershipFunction::odd_symmetric_3(0.4).unwrap(),
        MembershipFunction::odd_symmetric_3(0.6).unwrap(),
        MembershipFunction::odd_symmetric_3(0.8).unwrap(),
        MembershipFunction::non_negative_3([0.1, 0.4, 0.9]).unwrap(),
    ];
    // Deterministic varied consequents across [-36, +36].
    let free: Vec<f64> = (0..39)
        .map(|k| -36.0 + (k as f64) * 1.85)
        .collect();
    let steering = SugenoAnfis::new(spec, &mfs, &free).unwrap();

    // 1. Exact zero-lock when all 3 signed inputs are centered, across any distance d.
    for &d in &[0.0, 0.05, 0.1, 0.25, 0.4, 0.65, 0.9, 1.0, 1.5] {
        assert_eq!(steering.evaluate(&[0.0, 0.0, 0.0, d]), 0.0);
    }

    // 2. Exact odd mirror symmetry f(-x1, -x2, -x3, d) == -f(x1, x2, x3, d) across dense samples.
    let xs = [-1.0, -0.73, -0.4, -0.17, 0.0, 0.17, 0.4, 0.73, 1.0];
    let ds = [0.0, 0.25, 0.7, 1.0];
    for &x0 in &xs {
        for &x1 in &xs {
            for &x2 in &xs {
                for &d in &ds {
                    let pos = steering.evaluate(&[x0, x1, x2, d]);
                    let neg = steering.evaluate(&[-x0, -x1, -x2, d]);
                    assert_eq!(
                        neg, -pos,
                        "odd symmetry violated at ({x0}, {x1}, {x2}, {d}): pos={pos}, neg={neg}"
                    );
                    assert!((-36.0..=36.0).contains(&pos));
                }
            }
        }
    }

    // 3. Hand-checked single active primary rule vs its mirror rule.
    // Input (-0.4, -0.6, -0.8, 0.1) activates rule (0, 0, 0, 0) -> free[0] = -36.0.
    assert_eq!(steering.evaluate(&[-0.4, -0.6, -0.8, 0.1]), -36.0);
    // Mirrored input (0.4, 0.6, 0.8, 0.1) activates mirror rule (2, 2, 2, 0) -> +36.0.
    assert_eq!(steering.evaluate(&[0.4, 0.6, 0.8, 0.1]), 36.0);

    // 4. Expanded 81-rule table checks: 3 zero-locked center rules and 39 negated mirror pairs.
    let full = steering.full_rule_consequents();
    assert_eq!(full.len(), 81);
    for i0 in 0..3 {
        for i1 in 0..3 {
            for i2 in 0..3 {
                for i3 in 0..3 {
                    let idx = ((i0 * 3 + i1) * 3 + i2) * 3 + i3;
                    let mirror_idx = (((2 - i0) * 3 + (2 - i1)) * 3 + (2 - i2)) * 3 + i3;
                    if (i0, i1, i2) == (1, 1, 1) {
                        assert_eq!(full[idx], 0.0);
                    } else {
                        assert_eq!(full[idx], -full[mirror_idx]);
                    }
                }
            }
        }
    }
}

#[test]
fn chromosome_gene_round_trip_and_post_mutation_repair_work_across_all_architectures() {
    let specs = [
        AnfisSpec::racer_steering(),
        AnfisSpec::racer_thrust(),
        AnfisSpec::blocker_steering(),
        AnfisSpec::blocker_thrust(),
        AnfisSpec::terminal_race(),
        AnfisSpec::terminal_space(),
    ];

    for spec in specs {
        // Construct a mutated / adversarial chromosome with out-of-bounds and unsorted MF genes.
        let n = spec.gene_count();
        let mut mutated = Vec::with_capacity(n);
        for i in 0..n {
            // Mix negative, >1.0, and inverted values.
            mutated.push(match i % 5 {
                0 => 1.35,
                1 => -0.25,
                2 => 0.99,
                3 => 0.01,
                _ => 0.99,
            });
        }

        spec.repair_genes(&mut mutated).unwrap();
        assert_eq!(mutated.len(), spec.gene_count());
        for &g in &mutated {
            assert!((0.0..=1.0).contains(&g), "repaired gene out of [0,1]: {g}");
        }

        let anfis = SugenoAnfis::from_genes(spec, &mutated).unwrap();
        let reencoded = anfis.to_genes();
        assert_eq!(reencoded.len(), spec.gene_count());

        // Round-trip re-decoding preserves exact inference outputs.
        let decoded_again = SugenoAnfis::from_genes(spec, &reencoded).unwrap();
        let probe: Vec<f64> = (0..spec.num_inputs())
            .map(|k| if k < 3 && spec.symmetry() == Symmetry::OddFirstThree { 0.37 - 0.2 * (k as f64) } else { 0.42 })
            .collect();
        assert!(
            (anfis.evaluate(&probe) - decoded_again.evaluate(&probe)).abs() <= 1e-12
        );

        // Repaired steering ANFIS still satisfies exact odd symmetry & zero-lock.
        if spec.symmetry() == Symmetry::OddFirstThree {
            assert_eq!(anfis.evaluate(&[0.0, 0.0, 0.0, 0.6]), 0.0);
            assert_eq!(
                anfis.evaluate(&[-0.3, 0.5, -0.2, 0.4]),
                -anfis.evaluate(&[0.3, -0.5, 0.2, 0.4])
            );
        }

        // All MFs satisfy >= 0.05 spacing and Ruspini sum == 1.0.
        for (axis, mf) in anfis.membership_functions().iter().enumerate() {
            let (centers, count) = mf.centers();
            for w in centers[..count].windows(2) {
                assert!(w[1] - w[0] >= 0.05);
            }
            let (mu, m_count) = anfis.evaluate_mf(axis, 0.33).unwrap();
            let sum: f64 = mu[..m_count].iter().sum();
            assert!((sum - 1.0).abs() <= 1e-12);
        }
    }

    // Wrong gene length fails explicitly.
    assert!(matches!(
        SugenoAnfis::from_genes(AnfisSpec::racer_steering(), &[0.5; 44]),
        Err(AnfisError::GeneLengthMismatch { expected: 45, actual: 44 })
    ));
    assert!(matches!(
        AnfisSpec::blocker_thrust().repair_genes(&mut [0.5; 10]),
        Err(AnfisError::GeneLengthMismatch { expected: 36, actual: 10 })
    ));
}
