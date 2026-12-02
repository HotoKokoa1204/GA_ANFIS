use sim::{
    generate_augmented_training_tracks, generate_dynamic_training_tracks,
    generate_tight_hairpin_tracks, generate_track, generate_training_tracks,
    generate_unseen_tracks, ARENA_HEIGHT, ARENA_WIDTH, CHECKPOINT_RADIUS, DEFAULT_LAPS,
    MatchConfig, SimState, Xorshift64,
};

#[test]
fn xorshift64_is_deterministic_and_non_degenerate() {
    let mut rng1 = Xorshift64::new(42);
    let mut rng2 = Xorshift64::new(42);
    let seq1: Vec<u64> = (0..16).map(|_| rng1.next_u64()).collect();
    let seq2: Vec<u64> = (0..16).map(|_| rng2.next_u64()).collect();
    assert_eq!(seq1, seq2);
    assert!(seq1.iter().all(|&x| x != 0));

    // Seed 0 must not lock at all-zeros.
    let mut rng_zero = Xorshift64::new(0);
    assert_ne!(rng_zero.next_u64(), 0);
}

#[test]
fn training_tracks_are_12_reproducible_diverse_and_valid() {
    let tracks_a = generate_training_tracks();
    let tracks_b = generate_training_tracks();
    assert_eq!(tracks_a.len(), 12);
    assert_eq!(tracks_a, tracks_b);

    let mut cp_counts = Vec::new();
    for track in &tracks_a {
        assert_eq!(track.laps, DEFAULT_LAPS);
        assert!((3..=6).contains(&track.checkpoints.len()));
        cp_counts.push(track.checkpoints.len());
        assert_track_geometry_valid(track);
    }
    // Diverse checkpoint counts across the 12 tracks (at least 3, 4, 5, 6 represented).
    for expected_n in 3..=6 {
        assert!(
            cp_counts.contains(&expected_n),
            "training tracks should include {expected_n}-checkpoint tracks"
        );
    }
}

#[test]
fn unseen_tracks_are_reproducible_and_disjoint_from_training() {
    let train = generate_training_tracks();
    let unseen_a = generate_unseen_tracks(24);
    let unseen_b = generate_unseen_tracks(24);
    assert_eq!(unseen_a.len(), 24);
    assert_eq!(unseen_a, unseen_b);

    for track in &unseen_a {
        assert_eq!(track.laps, DEFAULT_LAPS);
        assert!((3..=6).contains(&track.checkpoints.len()));
        assert_track_geometry_valid(track);
        assert!(
            !train.contains(track),
            "unseen track must not duplicate a training track"
        );
    }

    let custom = generate_track(12345, 5, 3);
    assert_eq!(custom.checkpoints.len(), 5);
    assert_track_geometry_valid(&custom);
}

#[test]
fn swapped_2v2_start_swaps_team_spawn_positions() {
    let track = generate_training_tracks().into_iter().next().unwrap();
    let s1 = SimState::new_2v2(track.clone(), MatchConfig::default());
    let s2 = SimState::new_2v2_swapped(track, MatchConfig::default());

    assert_eq!(s1.pods().len(), 4);
    assert_eq!(s2.pods().len(), 4);

    // Team 0 in s1 == Team 1 in s2, and Team 1 in s1 == Team 0 in s2.
    assert_eq!(s1.pods()[0].pos, s2.pods()[2].pos);
    assert_eq!(s1.pods()[1].pos, s2.pods()[3].pos);
    assert_eq!(s1.pods()[2].pos, s2.pods()[0].pos);
    assert_eq!(s1.pods()[3].pos, s2.pods()[1].pos);
}

fn assert_track_geometry_valid(track: &sim::Track) {
    for (i, cp) in track.checkpoints.iter().enumerate() {
        assert!(
            cp.x >= 1500.0 && cp.x <= ARENA_WIDTH - 1500.0,
            "checkpoint {i} x={} out of safe arena bounds",
            cp.x
        );
        assert!(
            cp.y >= 1500.0 && cp.y <= ARENA_HEIGHT - 1500.0,
            "checkpoint {i} y={} out of safe arena bounds",
            cp.y
        );
        assert_eq!(cp.x, cp.x.round(), "checkpoint coords must be integer");
        assert_eq!(cp.y, cp.y.round(), "checkpoint coords must be integer");

        for (j, other) in track.checkpoints.iter().enumerate() {
            if i != j {
                let d = cp.dist(*other);
                assert!(
                    d >= 2.0 * CHECKPOINT_RADIUS + 800.0,
                    "checkpoints {i} and {j} too close: {d}"
                );
            }
        }
    }
}

#[test]
fn tight_hairpin_and_augmented_tracks_preserve_baseline_12_and_add_close_reversals() {
    let base = generate_training_tracks();
    let hairpins = generate_tight_hairpin_tracks();
    let augmented = generate_augmented_training_tracks();

    assert_eq!(hairpins.len(), 4);
    assert_eq!(augmented.len(), 16);
    assert_eq!(&augmented[..12], &base[..]);

    let mut min_pair_dist = f64::INFINITY;
    for track in &hairpins {
        assert_eq!(track.laps, DEFAULT_LAPS);
        assert_eq!(track.checkpoints.len(), 4);
        for (i, cp) in track.checkpoints.iter().enumerate() {
            assert!(cp.x >= 1500.0 && cp.x <= ARENA_WIDTH - 1500.0);
            assert!(cp.y >= 1500.0 && cp.y <= ARENA_HEIGHT - 1500.0);
            for (j, other) in track.checkpoints.iter().enumerate() {
                if i != j {
                    let d = cp.dist(*other);
                    assert!(d >= 1400.0, "tight hairpin checkpoints overlap/too close: {d}");
                    min_pair_dist = min_pair_dist.min(d);
                }
            }
        }
    }
    assert!(
        min_pair_dist < 2000.0,
        "tight hairpin tracks must include close-range < 2000 spacing, min={min_pair_dist}"
    );
}

#[test]
fn dynamic_crn_batches_are_deterministic_disjoint_from_unseen_and_include_compact_triangles() {
    let batch0_a = generate_dynamic_training_tracks(1, 0, 16);
    let batch0_b = generate_dynamic_training_tracks(1, 0, 16);
    let batch1 = generate_dynamic_training_tracks(1, 1, 16);
    let unseen = generate_unseen_tracks(24);
    let base = generate_training_tracks();

    assert_eq!(batch0_a.len(), 16);
    assert_eq!(batch0_a, batch0_b);
    assert_ne!(batch0_a, batch1);

    let mut has_compact_triangle = false;
    for track in batch0_a.iter().chain(batch1.iter()) {
        assert_eq!(track.laps, DEFAULT_LAPS);
        assert!((3..=6).contains(&track.checkpoints.len()));
        assert!(!unseen.contains(track), "dynamic track collided with unseen set");
        assert!(!base.contains(track), "dynamic track collided with frozen baseline");
        let mut min_d = f64::INFINITY;
        for (i, cp) in track.checkpoints.iter().enumerate() {
            assert!(cp.x >= 1500.0 && cp.x <= ARENA_WIDTH - 1500.0);
            assert!(cp.y >= 1500.0 && cp.y <= ARENA_HEIGHT - 1500.0);
            for (j, other) in track.checkpoints.iter().enumerate() {
                if i != j {
                    let d = cp.dist(*other);
                    assert!(d >= 1400.0, "dynamic checkpoints too close: {d}");
                    min_d = min_d.min(d);
                }
            }
        }
        if track.checkpoints.len() == 3 && min_d < 2400.0 {
            has_compact_triangle = true;
        }
    }
    assert!(
        has_compact_triangle,
        "dynamic CRN batches must include compact 3-CP tight-turn triangles"
    );
}
