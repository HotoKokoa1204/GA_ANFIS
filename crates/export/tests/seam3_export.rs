use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use controller::{AnfisController, TeamController};
use export::{
    bundle_submission, bundle_submission_with_options, default_trained_weights,
    load_checkpoint_json, parse_value_checkpoint_json, BundleOptions, MAX_CODINGAME_SOURCE_CHARS,
};
use sim::{
    generate_training_tracks, Action, MatchConfig, MatchStatus, PodCommand, PodState, SimState,
    Track, Vec2,
};

fn compile_submission(source: &str, tag: &str) -> (std::path::PathBuf, std::path::PathBuf) {
    let temp_dir = std::env::temp_dir().join(format!(
        "ga_anfis_export_{tag}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).expect("create temp dir");
    let src_path = temp_dir.join("submission.rs");
    let bin_name = if cfg!(windows) {
        "submission.exe"
    } else {
        "submission"
    };
    let bin_path = temp_dir.join(bin_name);
    fs::write(&src_path, source).expect("write submission.rs");

    let output = Command::new("rustc")
        .arg("-O")
        .arg("--edition")
        .arg("2021")
        .arg(&src_path)
        .arg("-o")
        .arg(&bin_path)
        .output()
        .expect("invoke rustc");

    assert!(
        output.status.success(),
        "standalone rustc failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    (temp_dir, bin_path)
}

fn parse_submission_line(line: &str) -> PodCommand {
    parse_submission_line_with_max(line, 100)
}

fn parse_submission_line_with_max(line: &str, max_thrust: i32) -> PodCommand {
    let parts: Vec<&str> = line.split_whitespace().collect();
    assert_eq!(
        parts.len(),
        3,
        "expected 'x y thrust|BOOST|SHIELD', got '{line}'"
    );
    let x = parts[0]
        .parse::<i32>()
        .unwrap_or_else(|e| panic!("invalid target_x '{}': {e}", parts[0]));
    let y = parts[1]
        .parse::<i32>()
        .unwrap_or_else(|e| panic!("invalid target_y '{}': {e}", parts[1]));
    let action = match parts[2] {
        "BOOST" => Action::Boost,
        "SHIELD" => Action::Shield,
        raw => {
            let t = raw
                .parse::<i32>()
                .unwrap_or_else(|e| panic!("invalid thrust/action '{raw}': {e}"));
            assert!(
                (0..=max_thrust).contains(&t),
                "thrust out of [0, {max_thrust}]: {t}"
            );
            Action::Thrust(t)
        }
    };
    PodCommand::new(x, y, action)
}

fn format_pod_stdin(pod: &PodState, turn: usize) -> String {
    let angle = if turn == 0 && !pod.has_oriented {
        -1
    } else {
        (pod.angle_deg.round() as i32).rem_euclid(360)
    };
    format!(
        "{} {} {} {} {} {}\n",
        pod.pos.x.round() as i32,
        pod.pos.y.round() as i32,
        pod.vel.x.round() as i32,
        pod.vel.y.round() as i32,
        angle,
        pod.next_checkpoint_id
    )
}

#[test]
fn bundled_submission_compiles_with_standalone_rustc_and_fits_100k_char_limit() {
    let weights = default_trained_weights();
    let source = bundle_submission(&weights).expect("bundling default weights must succeed");

    let char_count = source.chars().count();
    assert!(
        char_count < 80_000,
        "compacted non-RHEA exported source must leave generous RHEA headroom (< 80,000 chars), got {char_count}"
    );
    assert!(
        char_count < MAX_CODINGAME_SOURCE_CHARS,
        "exported source must be strictly < {MAX_CODINGAME_SOURCE_CHARS} chars, got {char_count}"
    );
    assert!(
        source.len() < MAX_CODINGAME_SOURCE_CHARS,
        "exported byte length must also be < {MAX_CODINGAME_SOURCE_CHARS}, got {}",
        source.len()
    );

    let (temp_dir, _) = compile_submission(&source, "slice1");
    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn compiled_binary_achieves_turn_for_turn_parity_including_boost_shield_role_swaps_and_latency() {
    let weights = default_trained_weights();
    let source = bundle_submission(&weights).expect("bundling default weights must succeed");
    let (temp_dir, bin_path) = compile_submission(&source, "slice2_parity");

    // Track 1: designed to exercise Turn 0, Boost (>4500 dist), head-on Blocker/Racer collision -> Shield,
    // role swap via checkpoint passing, and multi-lap crossing.
    let sprint_track = Track::new(
        vec![
            Vec2::new(2000.0, 4500.0),
            Vec2::new(9000.0, 4500.0),
            Vec2::new(14000.0, 2000.0),
            Vec2::new(14000.0, 7000.0),
        ],
        3,
    );

    // Scenario A: Forced collision trace where team 0 Pod 1 (Blocker) intercepts enemy Pod 2 at >500 rel speed
    // and team 0 Pod 0 (Racer) triggers Boost on Turn 0 (>4500 dist to cp1), plus role swap when Pod 1 passes cp1.
    let mut pod0 = PodState::new(0, 0, Vec2::new(2000.0, 4000.0), 1);
    let mut pod1 = PodState::new(1, 0, Vec2::new(2000.0, 5000.0), 1);
    let mut opp0 = PodState::new(0, 1, Vec2::new(5000.0, 5000.0), 1);
    let mut opp1 = PodState::new(1, 1, Vec2::new(2000.0, 6200.0), 1);
    // Start Turn 0 with pod0 & pod1 unoriented, then test collision in Scenario B as well.
    let _ = (&mut pod0, &mut pod1, &mut opp0, &mut opp1);

    let scenarios: Vec<(&str, SimState, usize)> = vec![
        (
            "sprint_2v2",
            SimState::new_2v2(sprint_track.clone(), MatchConfig::default()),
            120,
        ),
        (
            "training_track_0",
            SimState::new_2v2(generate_training_tracks()[0].clone(), MatchConfig::default()),
            150,
        ),
        (
            "high_speed_collision_shield_swap",
            {
                let mut p0 = PodState::new(0, 0, Vec2::new(3000.0, 4500.0), 1);
                p0.vel = Vec2::new(200.0, 0.0);
                // Pod 1 is trailing at Turn 0 (Blocker), aimed right into oncoming opponent racer.
                let mut p1 = PodState::new(1, 0, Vec2::new(6000.0, 4500.0), 1);
                p1.vel = Vec2::new(400.0, 0.0);
                let mut o0 = PodState::new(0, 1, Vec2::new(6650.0, 4500.0), 0);
                o0.vel = Vec2::new(-400.0, 0.0);
                o0.angle_deg = 180.0;
                let mut o1 = PodState::new(1, 1, Vec2::new(2500.0, 5800.0), 1);
                o1.vel = Vec2::new(100.0, 0.0);
                // Make sure p0 starts Turn 0 unoriented (angle=-1 in stdin), while p1 & o0 collide on Turn 0/1!
                SimState::from_pods(sprint_track, vec![p0, p1, o0, o1], MatchConfig::default())
            },
            40,
        ),
    ];

    let anfis = weights.to_controller().expect("valid controller");

    for (name, mut sim, max_turns) in scenarios {
        let mut ref_team0 = TeamController::uniform(0, anfis.clone());
        let opp_team1 = TeamController::uniform(1, anfis.clone());
        let mut opp_team1 = opp_team1;

        let mut child = Command::new(&bin_path)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()
            .expect("spawn compiled submission");

        let mut child_in = child.stdin.take().expect("stdin");
        let child_out = child.stdout.take().expect("stdout");
        let mut reader = BufReader::new(child_out);

        let track = sim.track().clone();
        writeln!(child_in, "{}", track.laps).unwrap();
        writeln!(child_in, "{}", track.checkpoints.len()).unwrap();
        for cp in &track.checkpoints {
            writeln!(child_in, "{} {}", cp.x.round() as i32, cp.y.round() as i32).unwrap();
        }
        child_in.flush().unwrap();

        let mut saw_boost = false;
        let mut saw_shield = false;
        let mut saw_role_swap = false;
        let mut prev_racer_id: Option<usize> = None;
        let mut max_turn_latency = Duration::ZERO;
        let mut total_latency = Duration::ZERO;
        let mut turns_run = 0usize;

        for turn in 0..max_turns {
            if matches!(sim.status(), MatchStatus::Finished { .. }) {
                break;
            }

            let mut turn_stdin = String::new();
            for pod in sim.pods() {
                turn_stdin.push_str(&format_pod_stdin(pod, turn));
            }

            let ref_cmds = ref_team0.decide_team(&sim);
            let cur_racer_id = ref_team0.role_assigner().current_racer_id();
            if let (Some(prev), Some(cur)) = (prev_racer_id, cur_racer_id) {
                if prev != cur {
                    saw_role_swap = true;
                }
            }
            prev_racer_id = cur_racer_id;

            let t0 = Instant::now();
            child_in.write_all(turn_stdin.as_bytes()).unwrap();
            child_in.flush().unwrap();

            let mut line0 = String::new();
            let mut line1 = String::new();
            reader.read_line(&mut line0).unwrap();
            reader.read_line(&mut line1).unwrap();
            let elapsed = t0.elapsed();

            if elapsed > max_turn_latency {
                max_turn_latency = elapsed;
            }
            total_latency += elapsed;
            turns_run += 1;

            let sub_cmd0 = parse_submission_line(line0.trim());
            let sub_cmd1 = parse_submission_line(line1.trim());

            assert_eq!(
                sub_cmd0, ref_cmds[0].1,
                "[{name}] Turn {turn} Pod 0 mismatch: submission={sub_cmd0:?} vs workspace={:?}",
                ref_cmds[0].1
            );
            assert_eq!(
                sub_cmd1, ref_cmds[1].1,
                "[{name}] Turn {turn} Pod 1 mismatch: submission={sub_cmd1:?} vs workspace={:?}",
                ref_cmds[1].1
            );

            if matches!(sub_cmd0.action, Action::Boost) || matches!(sub_cmd1.action, Action::Boost) {
                saw_boost = true;
            }
            if matches!(sub_cmd0.action, Action::Shield)
                || matches!(sub_cmd1.action, Action::Shield)
            {
                saw_shield = true;
            }

            let opp_cmds = opp_team1.decide_team(&sim);
            let all_cmds = [sub_cmd0, sub_cmd1, opp_cmds[0].1, opp_cmds[1].1];
            sim.advance_turn(&all_cmds);
        }

        drop(child_in);
        let status = child.wait().expect("wait submission");
        assert!(status.success(), "[{name}] submission exited with {status}");

        let mean_ms = total_latency.as_secs_f64() * 1000.0 / (turns_run.max(1) as f64);
        assert!(
            max_turn_latency < Duration::from_millis(75),
            "[{name}] max per-turn latency {:?} exceeded 75ms",
            max_turn_latency
        );
        assert!(
            mean_ms < 20.0,
            "[{name}] mean per-turn latency {mean_ms:.3}ms too high"
        );

        if name == "sprint_2v2" {
            assert!(saw_boost, "expected Boost in sprint_2v2 trace");
            assert!(
                sim.pods().iter().any(|p| p.team == 0 && p.passed_checkpoints >= 2),
                "expected team 0 pods to cross multiple checkpoints in sprint_2v2"
            );
        }
        if name == "high_speed_collision_shield_swap" {
            assert!(saw_shield, "expected Shield in high_speed_collision_shield_swap trace");
            assert!(
                saw_role_swap,
                "expected dynamic role swap in high_speed_collision_shield_swap trace"
            );
        }
    }

    let _ = fs::remove_dir_all(&temp_dir);
}

#[test]
fn cli_exports_checkpoint_weights_and_racer_only_checkpoint_with_exact_parity() {
    let temp_dir = std::env::temp_dir().join(format!(
        "ga_anfis_export_slice3_cli_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&temp_dir);
    fs::create_dir_all(&temp_dir).expect("create temp dir");

    // Distinct custom genes (different from default_trained_weights) to prove CLI bakes checkpoint weights.
    let mut custom_racer = vec![0.42_f64; 110];
    custom_racer[0] = 0.8;
    custom_racer[1] = 0.7;
    custom_racer[2] = 0.9;
    custom_racer[3] = 0.1;
    custom_racer[4] = 0.45;
    custom_racer[5] = 0.9;
    for i in 0..39 {
        custom_racer[6 + i] = if i / 27 == 0 { 0.15 } else { 0.55 };
    }
    for axis in 0..3 {
        custom_racer[45 + axis * 3] = 0.1;
        custom_racer[45 + axis * 3 + 1] = 0.5;
        custom_racer[45 + axis * 3 + 2] = 0.95;
    }
    custom_racer[54] = 0.0;
    custom_racer[55] = 1.0;

    let mut custom_blocker = vec![0.37_f64; 81];
    custom_blocker[0] = 0.75;
    custom_blocker[1] = 0.65;
    custom_blocker[2] = 0.85;
    custom_blocker[3] = 0.05;
    custom_blocker[4] = 0.5;
    custom_blocker[5] = 0.95;
    for i in 0..39 {
        custom_blocker[6 + i] = if i / 27 == 0 { 0.2 } else { 0.52 };
    }
    for axis in 0..2 {
        custom_blocker[45 + axis * 3] = 0.0;
        custom_blocker[45 + axis * 3 + 1] = 0.4;
        custom_blocker[45 + axis * 3 + 2] = 0.9;
    }
    custom_blocker[51] = 0.1;
    custom_blocker[52] = 0.5;
    custom_blocker[53] = 0.9;

    let format_arr = |vals: &[f64]| -> String {
        let items: Vec<String> = vals.iter().map(|v| format!("{v:?}")).collect();
        format!("[{}]", items.join(", "))
    };

    let ckpt_full_path = temp_dir.join("best_full.json");
    let ckpt_full_json = format!(
        "{{\n  \"model\": \"ga-anfis\",\n  \"stage\": \"stage2\",\n  \"seed\": 3,\n  \"generation\": 25,\n  \"evaluations\": 1600,\n  \"fitness\": -12.5,\n  \"racer_genes\": {},\n  \"blocker_genes\": {}\n}}\n",
        format_arr(&custom_racer),
        format_arr(&custom_blocker)
    );
    fs::write(&ckpt_full_path, &ckpt_full_json).expect("write full checkpoint");

    let loaded = load_checkpoint_json(&ckpt_full_path).expect("load_checkpoint_json full");
    assert_eq!(loaded.racer_genes, custom_racer);
    assert_eq!(loaded.blocker_genes.as_ref(), Some(&custom_blocker));

    let out_full_path = temp_dir.join("nested").join("submission_full.rs");
    let export_bin = env!("CARGO_BIN_EXE_export");
    let cli_out = Command::new(export_bin)
        .arg("--checkpoint")
        .arg(&ckpt_full_path)
        .arg("--out")
        .arg(&out_full_path)
        .output()
        .expect("run export CLI");
    assert!(
        cli_out.status.success(),
        "export CLI failed: {}",
        String::from_utf8_lossy(&cli_out.stderr)
    );

    let exported_src = fs::read_to_string(&out_full_path).expect("read exported submission");
    assert!(exported_src.chars().count() < MAX_CODINGAME_SOURCE_CHARS);
    let (comp_dir, compiled_bin) = compile_submission(&exported_src, "slice3_ckpt_full");

    // Verify exact turn-for-turn parity against workspace AnfisController::from_genes(&custom_racer, &custom_blocker).
    let track = generate_training_tracks()[1].clone();
    let mut sim = SimState::new_2v2(track.clone(), MatchConfig::default());
    let ref_ctrl = AnfisController::from_genes(&custom_racer, &custom_blocker).unwrap();
    let mut ref_team0 = TeamController::uniform(0, ref_ctrl.clone());
    let mut opp_team1 = TeamController::uniform(1, ref_ctrl);

    let mut child = Command::new(&compiled_bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn full ckpt binary");
    let mut child_in = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    writeln!(child_in, "{}", track.laps).unwrap();
    writeln!(child_in, "{}", track.checkpoints.len()).unwrap();
    for cp in &track.checkpoints {
        writeln!(child_in, "{} {}", cp.x.round() as i32, cp.y.round() as i32).unwrap();
    }
    child_in.flush().unwrap();

    for turn in 0..40 {
        let mut turn_stdin = String::new();
        for pod in sim.pods() {
            turn_stdin.push_str(&format_pod_stdin(pod, turn));
        }
        let ref_cmds = ref_team0.decide_team(&sim);
        child_in.write_all(turn_stdin.as_bytes()).unwrap();
        child_in.flush().unwrap();

        let mut l0 = String::new();
        let mut l1 = String::new();
        reader.read_line(&mut l0).unwrap();
        reader.read_line(&mut l1).unwrap();
        let sub0 = parse_submission_line(l0.trim());
        let sub1 = parse_submission_line(l1.trim());
        assert_eq!(sub0, ref_cmds[0].1, "checkpoint parity pod0 turn {turn}");
        assert_eq!(sub1, ref_cmds[1].1, "checkpoint parity pod1 turn {turn}");

        let opp_cmds = opp_team1.decide_team(&sim);
        sim.advance_turn(&[sub0, sub1, opp_cmds[0].1, opp_cmds[1].1]);
    }
    drop(child_in);
    assert!(child.wait().unwrap().success());
    let _ = fs::remove_dir_all(&comp_dir);

    // Also test racer-only checkpoint (`"blocker_genes": null`) and bad CLI/checkpoint rejection.
    let ckpt_racer_path = temp_dir.join("stage1_racer.json");
    let ckpt_racer_json = format!(
        "{{\n  \"model\": \"ga-anfis\",\n  \"stage\": \"stage1\",\n  \"seed\": 1,\n  \"generation\": 10,\n  \"evaluations\": 640,\n  \"fitness\": 180.5,\n  \"racer_genes\": {},\n  \"blocker_genes\": null\n}}\n",
        format_arr(&custom_racer)
    );
    fs::write(&ckpt_racer_path, &ckpt_racer_json).expect("write racer-only checkpoint");
    let out_racer_path = temp_dir.join("submission_racer.rs");
    let cli_racer = Command::new(export_bin)
        .arg("--checkpoint")
        .arg(&ckpt_racer_path)
        .arg("--out")
        .arg(&out_racer_path)
        .output()
        .expect("run export CLI racer-only");
    assert!(cli_racer.status.success());
    let racer_src = fs::read_to_string(&out_racer_path).unwrap();
    let (r_dir, _) = compile_submission(&racer_src, "slice3_racer_only");
    let _ = fs::remove_dir_all(&r_dir);

    let bad_cli = Command::new(export_bin)
        .arg("--unknown-flag")
        .output()
        .expect("run export CLI with unknown flag");
    assert!(!bad_cli.status.success());

    let _ = fs::remove_dir_all(&temp_dir);
}

fn format_1v1_turn_stdin(sim: &SimState) -> String {
    let me = &sim.pods()[0];
    let opp = &sim.pods()[1];
    let cp = sim.track().checkpoints[me.next_checkpoint_id % sim.track().checkpoints.len()];
    let dist = me.pos.dist(cp).round() as i32;
    let to_cp_deg = (cp.y - me.pos.y).atan2(cp.x - me.pos.x).to_degrees();
    let rel_angle = if sim.turn() == 0 && !me.has_oriented {
        0
    } else {
        sim::wrap_deg_signed(to_cp_deg - me.angle_deg).round() as i32
    };
    format!(
        "{} {} {} {} {} {}\n{} {}\n",
        me.pos.x.round() as i32,
        me.pos.y.round() as i32,
        cp.x.round() as i32,
        cp.y.round() as i32,
        dist,
        rel_angle,
        opp.pos.x.round() as i32,
        opp.pos.y.round() as i32
    )
}

#[test]
fn auto_detects_1v1_protocol_across_wood_bronze_and_optional_silver_shield() {
    let weights = default_trained_weights();

    // Default (Wood 3/2 safe): neither BOOST nor SHIELD is emitted in 1v1, < 100k chars.
    let wood_src = bundle_submission(&weights).expect("bundle default 1v1/2v2");
    assert!(wood_src.chars().count() < MAX_CODINGAME_SOURCE_CHARS);
    let (wood_dir, wood_bin) = compile_submission(&wood_src, "1v1_wood");

    // 1. Multi-lap 1v1 race verifying numeric-only commands under default safe options.
    let track = Track::new(
        vec![
            Vec2::new(3000.0, 4500.0),
            Vec2::new(11500.0, 4500.0),
            Vec2::new(7500.0, 7500.0),
        ],
        2,
    );
    let mut sim = SimState::from_pods(
        track.clone(),
        vec![
            PodState::new(0, 0, Vec2::new(3000.0, 4500.0), 1),
            PodState::new(0, 1, Vec2::new(3000.0, 5600.0), 1),
        ],
        MatchConfig::default(),
    );
    let opp_ctrl = AnfisController::from_racer_genes(&weights.racer_genes).unwrap();

    let mut child = Command::new(&wood_bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn 1v1 wood binary");
    let mut child_in = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    for turn in 0..80 {
        let stdin_str = format_1v1_turn_stdin(&sim);
        child_in.write_all(stdin_str.as_bytes()).unwrap();
        child_in.flush().unwrap();

        let mut line = String::new();
        reader.read_line(&mut line).unwrap();
        let cmd = parse_submission_line(line.trim());
        assert!(
            matches!(cmd.action, Action::Thrust(_)),
            "default 1v1 submission must emit numeric thrust at turn {turn}, got {:?}",
            cmd.action
        );
        let opp_obs = controller::PodObservation::new(&sim, 1, controller::Role::Racer);
        let opp_cmd = controller::Controller::decide(&opp_ctrl, &opp_obs);
        sim.advance_turn(&[cmd, opp_cmd]);
    }
    drop(child_in);
    assert!(child.wait().unwrap().success());
    let _ = fs::remove_dir_all(&wood_dir);

    // 2. Silver mode (`--1v1-boost --1v1-shield` via CLI): Turn 0 emits BOOST, head-on collision emits SHIELD.
    let silver_temp = std::env::temp_dir().join(format!("ga_anfis_1v1_silver_{}", std::process::id()));
    let _ = fs::remove_dir_all(&silver_temp);
    fs::create_dir_all(&silver_temp).unwrap();
    let silver_src_path = silver_temp.join("submission_silver.rs");
    let export_bin = env!("CARGO_BIN_EXE_export");
    let cli_out = Command::new(export_bin)
        .arg("--1v1-boost")
        .arg("--1v1-shield")
        .arg("--out")
        .arg(&silver_src_path)
        .output()
        .expect("run export CLI with --1v1-boost --1v1-shield");
    assert!(cli_out.status.success());

    let silver_src = fs::read_to_string(&silver_src_path).unwrap();
    let (silver_dir, silver_bin) = compile_submission(&silver_src, "1v1_silver");

    // Head-on collision on Turn 1: pod 0 moving right toward cp (9000, 4500), pod 1 rushing left.
    let collision_stdin = "\
3000 4500 9000 4500 6000 0
3800 4500
3400 4500 9000 4500 5600 0
3450 4500
";
    let mut silver_child = Command::new(&silver_bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn 1v1 silver binary");
    {
        let mut sin = silver_child.stdin.take().unwrap();
        sin.write_all(collision_stdin.as_bytes()).unwrap();
    }
    let silver_out = silver_child.wait_with_output().unwrap();
    assert!(silver_out.status.success());
    let out_lines: Vec<String> = String::from_utf8_lossy(&silver_out.stdout)
        .lines()
        .map(str::to_string)
        .collect();
    assert_eq!(out_lines.len(), 2);
    let t0_cmd = parse_submission_line(&out_lines[0]);
    let t1_cmd = parse_submission_line(&out_lines[1]);
    assert_eq!(t0_cmd.action, Action::Boost);
    assert_eq!(t1_cmd.action, Action::Shield);

    let _ = fs::remove_dir_all(&silver_dir);
    let _ = fs::remove_dir_all(&silver_temp);
}

#[test]
fn wood3_single_line_per_turn_responds_immediately_without_timeout() {
    let weights = default_trained_weights();
    let src = bundle_submission(&weights).expect("bundle default");
    let (dir, bin) = compile_submission(&src, "wood3_1line");

    let mut child = Command::new(&bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn wood3 binary");
    let mut child_in = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    // Send 1 line at a time (no opponent line!) and wait for immediate response each turn.
    // Tests both 4-integer Wood 3 tutorial/arena format and 6-integer 1-line format:
    // Wood 3 accepts only numeric thrust (never BOOST or SHIELD).
    let turns = [
        "3000 4500 9000 4500\n",
        "3200 4500 9000 4500\n",
        "3500 4500 9000 4500 5500 0\n",
        "4000 4500 9000 4500 5000 0\n",
    ];
    for line_in in turns {
        child_in.write_all(line_in.as_bytes()).unwrap();
        child_in.flush().unwrap();
        let mut line_out = String::new();
        reader.read_line(&mut line_out).unwrap();
        let cmd = parse_submission_line(line_out.trim());
        assert_ne!(cmd.action, Action::Boost);
        assert_ne!(cmd.action, Action::Shield);
    }
    drop(child_in);
    assert!(child.wait().unwrap().success());
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rhea_bundle_compiles_under_100k_uses_legend_200_thrust_and_meets_latency() {
    let sample_json = format!(
        "{{\"model\": \"rhea-value-anfis\", \"seed\": 1, \"evaluations\": 10, \"fitness\": -50.0, \"value_genes\": [{}]}}",
        vec!["0.0"; rhea::ValueAnfis::GENE_COUNT].join(", ")
    );
    let parsed_vg = parse_value_checkpoint_json(&sample_json).expect("parse value checkpoint");
    let weights = default_trained_weights()
        .with_value_genes(parsed_vg)
        .expect("attach 82 value genes");

    let src = bundle_submission_with_options(
        &weights,
        BundleOptions {
            allow_1v1_boost: true,
            allow_1v1_shield: true,
            use_rhea: true,
            rhea_budget_ms: 20,
        },
    )
    .expect("bundle RHEA submission");

    let chars = src.chars().count();
    assert!(
        chars < MAX_CODINGAME_SOURCE_CHARS,
        "RHEA submission {chars} chars exceeds {MAX_CODINGAME_SOURCE_CHARS}"
    );

    let (dir, bin) = compile_submission(&src, "rhea_legend");

    // 1. Test Legend 2v2 loop (thrust <= 200, shared team BOOST <= 1, latency < 75 ms).
    let mut child = Command::new(&bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn rhea binary");
    let mut child_in = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());

    child_in
        .write_all(b"3\n4\n10000 4500\n13000 7500\n5000 7000\n3000 2500\n")
        .unwrap();
    child_in.flush().unwrap();

    let mut total_boosts = 0usize;
    let mut saw_high_thrust = false;
    for turn in 0..5 {
        let mut sim_turn = String::new();
        let x0 = 3000 + turn * 300;
        let x1 = 3000 + turn * 250;
        sim_turn.push_str(&format!("{x0} 4200 300 0 0 0\n"));
        sim_turn.push_str(&format!("{x1} 4800 250 0 0 0\n"));
        sim_turn.push_str(&format!("{x0} 3600 200 0 0 0\n"));
        sim_turn.push_str(&format!("{x1} 5400 200 0 0 0\n"));

        let t0 = Instant::now();
        child_in.write_all(sim_turn.as_bytes()).unwrap();
        child_in.flush().unwrap();

        let mut l0 = String::new();
        let mut l1 = String::new();
        reader.read_line(&mut l0).unwrap();
        reader.read_line(&mut l1).unwrap();
        let elapsed = t0.elapsed();
        if turn > 0 {
            assert!(
                elapsed < Duration::from_millis(75),
                "RHEA turn {turn} latency {:?} exceeded 75ms budget",
                elapsed
            );
        }

        for cmd in [
            parse_submission_line_with_max(l0.trim(), 200),
            parse_submission_line_with_max(l1.trim(), 200),
        ] {
            match cmd.action {
                Action::Thrust(t) => {
                    assert!((0..=200).contains(&t), "invalid Legend thrust {t}");
                    if t > 100 {
                        saw_high_thrust = true;
                    }
                }
                Action::Boost => {
                    total_boosts += 1;
                }
                Action::Shield => {}
            }
        }
    }
    drop(child_in);
    assert!(child.wait().unwrap().success());
    assert!(
        total_boosts <= 1,
        "shared team BOOST violated in Legend RHEA: emitted {total_boosts} boosts"
    );
    assert!(
        saw_high_thrust || total_boosts == 1,
        "expected Legend 200 thrust or BOOST on open straight"
    );

    // 2. Test 1v1 blind Lap 1 mode (thrust never exceeds 100).
    let mut child_1v1 = Command::new(&bin)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .expect("spawn rhea 1v1 binary");
    {
        let mut sin = child_1v1.stdin.take().unwrap();
        sin.write_all(
            b"3000 4500 10000 4500 5000 0\n3000 5200\n\
              3500 4500 10000 4500 4500 0\n3400 5200\n",
        )
        .unwrap();
    }
    let out_1v1 = child_1v1.wait_with_output().unwrap();
    assert!(out_1v1.status.success());
    for line in String::from_utf8_lossy(&out_1v1.stdout).lines() {
        let cmd = parse_submission_line(line.trim());
        if let Action::Thrust(t) = cmd.action {
            assert!((0..=100).contains(&t), "1v1 thrust {t} exceeded 100");
        }
    }

    let _ = fs::remove_dir_all(&dir);
}
