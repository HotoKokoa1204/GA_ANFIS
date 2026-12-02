use core::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::weights::{ExportError, TrainedWeights, MAX_CODINGAME_SOURCE_CHARS};

const SIM_LIB: &str = include_str!("../../sim/src/lib.rs");
const SIM_PHYSICS: &str = include_str!("../../sim/src/physics.rs");
const SIM_TRACK: &str = include_str!("../../sim/src/track.rs");
const SIM_VEC2: &str = include_str!("../../sim/src/vec2.rs");

const ANFIS_LIB: &str = include_str!("../../anfis/src/lib.rs");
const ANFIS_ENGINE: &str = include_str!("../../anfis/src/engine.rs");
const ANFIS_ERROR: &str = include_str!("../../anfis/src/error.rs");
const ANFIS_MF: &str = include_str!("../../anfis/src/mf.rs");
const ANFIS_SPEC: &str = include_str!("../../anfis/src/spec.rs");

const CTRL_LIB: &str = include_str!("../../controller/src/lib.rs");
const CTRL_ANFIS: &str = include_str!("../../controller/src/anfis_controller.rs");
const CTRL_CONTROLLER: &str = include_str!("../../controller/src/controller.rs");
const CTRL_FEATURES: &str = include_str!("../../controller/src/features.rs");
const CTRL_ROLE: &str = include_str!("../../controller/src/role.rs");
const CTRL_TEAM: &str = include_str!("../../controller/src/team.rs");
const CTRL_TRIGGERS: &str = include_str!("../../controller/src/triggers.rs");

/// Bundles pure-`std` `sim`, `anfis`, `controller`, baked weights, and a CodinGame `stdin`/`stdout`
/// `main()` loop into a single zero-dependency Rust source file strictly `< 100,000` characters.
pub fn bundle_submission(weights: &TrainedWeights) -> Result<String, ExportError> {
    weights.validate()?;

    let sim_mod = stitch_sim()?;
    let anfis_mod = stitch_anfis()?;
    let controller_mod = stitch_controller()?;

    let mut out = String::with_capacity(80_000);
    out.push_str("#![allow(dead_code)]\n");
    out.push_str("pub mod sim {\n");
    out.push_str(&sim_mod);
    out.push_str("\n}\n");

    out.push_str("pub mod anfis {\n");
    out.push_str(&anfis_mod);
    out.push_str("\n}\n");

    out.push_str("pub mod controller {\n");
    out.push_str(&controller_mod);
    out.push_str("\n}\n");

    write_baked_weights(&mut out, weights);
    out.push_str(SUBMISSION_MAIN_RS);

    let char_count = out.chars().count();
    if char_count >= MAX_CODINGAME_SOURCE_CHARS {
        return Err(ExportError::SourceTooLarge {
            chars: char_count,
            limit: MAX_CODINGAME_SOURCE_CHARS,
        });
    }

    Ok(out)
}

/// Bundles a standalone single-file submission and writes it to `out_path`, returning the
/// generated character count.
pub fn write_submission(
    weights: &TrainedWeights,
    out_path: impl AsRef<Path>,
) -> Result<usize, ExportError> {
    let source = bundle_submission(weights)?;
    let chars = source.chars().count();
    let path = out_path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, source)?;
    Ok(chars)
}

fn stitch_sim() -> Result<String, ExportError> {
    let physics = inject_sim_set_turn(&rewrite_module(SIM_PHYSICS, "sim", false))?;
    let track = rewrite_module(SIM_TRACK, "sim", false);
    let vec2 = rewrite_module(SIM_VEC2, "sim", false);

    let mut lib = strip_comments_and_compact(SIM_LIB);
    lib = inline_mod(&lib, "pub mod physics;", &physics, true)?;
    lib = inline_mod(&lib, "pub mod track;", &track, true)?;
    lib = inline_mod(&lib, "pub mod vec2;", &vec2, true)?;
    Ok(lib)
}

fn stitch_anfis() -> Result<String, ExportError> {
    let engine = rewrite_module(ANFIS_ENGINE, "anfis", false);
    let error = rewrite_module(ANFIS_ERROR, "anfis", false);
    let mf = rewrite_module(ANFIS_MF, "anfis", false);
    let spec = rewrite_module(ANFIS_SPEC, "anfis", false);

    let mut lib = strip_comments_and_compact(ANFIS_LIB);
    lib = inline_mod(&lib, "mod engine;", &engine, false)?;
    lib = inline_mod(&lib, "mod error;", &error, false)?;
    lib = inline_mod(&lib, "mod mf;", &mf, false)?;
    lib = inline_mod(&lib, "mod spec;", &spec, false)?;
    Ok(lib)
}

fn stitch_controller() -> Result<String, ExportError> {
    let anfis_controller = rewrite_module(CTRL_ANFIS, "controller", true);
    let controller = rewrite_module(CTRL_CONTROLLER, "controller", true);
    let features = rewrite_module(CTRL_FEATURES, "controller", true);
    let role = rewrite_module(CTRL_ROLE, "controller", true);
    let team = rewrite_module(CTRL_TEAM, "controller", true);
    let triggers = rewrite_module(CTRL_TRIGGERS, "controller", true);

    let mut lib = strip_comments_and_compact(CTRL_LIB);
    lib = inline_mod(&lib, "pub mod anfis_controller;", &anfis_controller, true)?;
    lib = inline_mod(&lib, "pub mod controller;", &controller, true)?;
    lib = inline_mod(&lib, "pub mod features;", &features, true)?;
    lib = inline_mod(&lib, "pub mod role;", &role, true)?;
    lib = inline_mod(&lib, "pub mod team;", &team, true)?;
    lib = inline_mod(&lib, "pub mod triggers;", &triggers, true)?;
    Ok(lib)
}

fn rewrite_module(src: &str, crate_mod: &str, rewrite_core_deps: bool) -> String {
    let mut s = src.replace("crate::", &format!("crate::{crate_mod}::"));
    if rewrite_core_deps {
        s = s
            .replace("use sim::", "use crate::sim::")
            .replace("use anfis::", "use crate::anfis::");
    }
    strip_comments_and_compact(&s)
}

fn inject_sim_set_turn(physics_src: &str) -> Result<String, ExportError> {
    let anchor = "pub fn turn(&self) -> usize {";
    if !physics_src.contains(anchor) {
        return Err(ExportError::Bundler(
            "could not locate SimState::turn anchor in sim/src/physics.rs".to_string(),
        ));
    }
    Ok(physics_src.replacen(
        anchor,
        "pub fn set_turn(&mut self, turn: usize) { self.turn = turn; }\npub fn turn(&self) -> usize {",
        1,
    ))
}

fn inline_mod(lib_src: &str, decl: &str, body: &str, is_pub: bool) -> Result<String, ExportError> {
    if !lib_src.contains(decl) {
        return Err(ExportError::Bundler(format!(
            "missing module declaration '{decl}'"
        )));
    }
    let name = decl
        .trim_end_matches(';')
        .rsplit(' ')
        .next()
        .unwrap_or_default();
    let vis = if is_pub { "pub " } else { "" };
    let replacement = format!("{vis}mod {name} {{\n{body}\n}}");
    Ok(lib_src.replacen(decl, &replacement, 1))
}

/// Strips `//` line comments and `/* ... */` block comments outside string/char literals,
/// trims leading indentation, and drops empty lines to comfortably fit under 100,000 chars.
fn strip_comments_and_compact(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut no_comments = String::with_capacity(n);
    let mut i = 0usize;

    while i < n {
        if bytes[i] == b'"' {
            let start = i;
            i += 1;
            while i < n {
                if bytes[i] == b'\\' {
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    i += 1;
                }
            }
            no_comments.push_str(&src[start..i]);
        } else if bytes[i] == b'\'' {
            // Distinguish char literal ('x', '\n', '\'') from lifetime ('a, 'static).
            if let Some(end) = try_char_literal_end(bytes, i) {
                no_comments.push_str(&src[i..end]);
                i = end;
            } else {
                no_comments.push('\'');
                i += 1;
            }
        } else if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'/' {
            i += 2;
            while i < n && bytes[i] != b'\n' {
                i += 1;
            }
        } else if i + 1 < n && bytes[i] == b'/' && bytes[i + 1] == b'*' {
            i += 2;
            let mut depth = 1usize;
            while i + 1 < n && depth > 0 {
                if bytes[i] == b'/' && bytes[i + 1] == b'*' {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes[i + 1] == b'/' {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            if depth > 0 {
                i = n;
            }
        } else {
            let ch = src[i..].chars().next().unwrap();
            no_comments.push(ch);
            i += ch.len_utf8();
        }
    }

    let mut compact = String::with_capacity(no_comments.len());
    for line in no_comments.lines() {
        let trimmed = line.trim();
        if !trimmed.is_empty() {
            compact.push_str(trimmed);
            compact.push('\n');
        }
    }
    compact
}

fn try_char_literal_end(bytes: &[u8], start: usize) -> Option<usize> {
    let n = bytes.len();
    if start + 2 >= n || bytes[start] != b'\'' {
        return None;
    }
    if bytes[start + 1] == b'\\' {
        let mut j = start + 2;
        if j >= n {
            return None;
        }
        j += 1;
        while j < n && j <= start + 10 {
            if bytes[j] == b'\'' {
                return Some(j + 1);
            }
            if bytes[j] == b'\n' || bytes[j] == b';' {
                return None;
            }
            j += 1;
        }
        None
    } else {
        // Single UTF-8 char followed immediately by closing quote
        let s = core::str::from_utf8(&bytes[start + 1..]).ok()?;
        let ch = s.chars().next()?;
        let after = start + 1 + ch.len_utf8();
        if after < n && bytes[after] == b'\'' {
            Some(after + 1)
        } else {
            None
        }
    }
}

fn write_baked_weights(out: &mut String, weights: &TrainedWeights) {
    let _ = writeln!(
        out,
        "const RACER_GENES: [f64; {}] = [",
        weights.racer_genes.len()
    );
    for (i, &g) in weights.racer_genes.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{g:?}");
    }
    out.push_str("];\n");

    match &weights.blocker_genes {
        Some(bg) => {
            let _ = writeln!(out, "const BLOCKER_GENES: Option<&[f64]> = Some(&[");
            for (i, &g) in bg.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{g:?}");
            }
            out.push_str("]);\n");
        }
        None => {
            out.push_str("const BLOCKER_GENES: Option<&[f64]> = None;\n");
        }
    }
}

const SUBMISSION_MAIN_RS: &str = r#"
use std::io::{self, BufRead, BufWriter, Write};

fn read_non_empty_line<R: BufRead>(reader: &mut R, buf: &mut String) -> Option<String> {
    loop {
        buf.clear();
        let n = reader.read_line(buf).ok()?;
        if n == 0 {
            return None;
        }
        let trimmed = buf.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
}

fn parse_nums(line: &str) -> Vec<i32> {
    line.split_whitespace()
        .filter_map(|t| t.parse::<i32>().ok())
        .collect()
}

fn main() {
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    let mut line_buf = String::new();

    let Some(laps_line) = read_non_empty_line(&mut reader, &mut line_buf) else {
        return;
    };
    let laps = laps_line.parse::<usize>().unwrap_or(3).max(1);
    let cp_count = read_non_empty_line(&mut reader, &mut line_buf)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let mut checkpoints = Vec::with_capacity(cp_count);
    for _ in 0..cp_count {
        if let Some(line) = read_non_empty_line(&mut reader, &mut line_buf) {
            let nums = parse_nums(&line);
            if nums.len() >= 2 {
                checkpoints.push(sim::Vec2::new(nums[0] as f64, nums[1] as f64));
            }
        }
    }
    if checkpoints.is_empty() {
        return;
    }

    let track = sim::Track::new(checkpoints, laps);
    let anfis = match BLOCKER_GENES {
        Some(bg) => controller::AnfisController::from_genes(&RACER_GENES, bg),
        None => controller::AnfisController::from_racer_genes(&RACER_GENES),
    }
    .expect("valid baked GA-ANFIS genes");
    let mut team_ctrl = controller::TeamController::uniform(0, anfis);

    let mut passed_cps = [0usize; 4];
    let mut prev_next_cp: Option<[usize; 4]> = None;
    let mut boost_used = [false; 2];
    let mut shield_cooldown = [0u8; 2];
    let mut my_angle_deg = [0.0f64; 2];
    let mut turn = 0usize;

    loop {
        let mut pods = Vec::with_capacity(4);
        let mut next_cps = [0usize; 4];
        for idx in 0..4 {
            let Some(line) = read_non_empty_line(&mut reader, &mut line_buf) else {
                return;
            };
            let nums = parse_nums(&line);
            if nums.len() < 6 {
                return;
            }
            let x = nums[0] as f64;
            let y = nums[1] as f64;
            let vx = nums[2] as f64;
            let vy = nums[3] as f64;
            let angle = nums[4];
            let next_cp = (nums[5].max(0) as usize) % cp_count;
            next_cps[idx] = next_cp;

            if let Some(prev) = prev_next_cp {
                if next_cp != prev[idx] {
                    passed_cps[idx] += (next_cp + cp_count - prev[idx]) % cp_count;
                }
            }

            let team = if idx < 2 { 0 } else { 1 };
            let id = idx % 2;
            let has_oriented = turn > 0 && angle >= 0;
            let angle_deg = if idx < 2 && has_oriented {
                let pred = my_angle_deg[idx];
                if (pred.round() as i32).rem_euclid(360) == angle {
                    pred
                } else {
                    angle as f64
                }
            } else if angle < 0 {
                0.0
            } else {
                angle as f64
            };

            let mut pod = sim::PodState::new(id, team, sim::Vec2::new(x, y), next_cp);
            pod.vel = sim::Vec2::new(vx, vy);
            pod.angle_deg = angle_deg;
            pod.passed_checkpoints = passed_cps[idx];
            pod.has_oriented = has_oriented;
            if idx < 2 {
                pod.boost_used = boost_used[idx];
                pod.shield_cooldown = shield_cooldown[idx];
            }
            pods.push(pod);
        }
        prev_next_cp = Some(next_cps);

        let mut sim_state = sim::SimState::from_pods(track.clone(), pods, sim::MatchConfig::default());
        sim_state.set_turn(turn);
        let cmds = team_ctrl.decide_team(&sim_state);

        for (pod_idx, cmd) in cmds {
            if pod_idx < 2 {
                let pod = &sim_state.pods()[pod_idx];
                let target = sim::Vec2::new(cmd.target_x as f64, cmd.target_y as f64);
                let delta = target - pod.pos;
                if delta.norm_sq() > 0.0 {
                    let target_angle = delta.angle_deg();
                    if !pod.has_oriented {
                        my_angle_deg[pod_idx] = target_angle;
                    } else {
                        let diff = sim::wrap_deg_signed(target_angle - my_angle_deg[pod_idx]);
                        my_angle_deg[pod_idx] = sim::wrap_deg_360(
                            my_angle_deg[pod_idx] + diff.clamp(-sim::MAX_TURN_DEG, sim::MAX_TURN_DEG),
                        );
                    }
                }
                if shield_cooldown[pod_idx] > 0 {
                    shield_cooldown[pod_idx] -= 1;
                } else {
                    match cmd.action {
                        sim::Action::Thrust(_) => {}
                        sim::Action::Boost => {
                            if !boost_used[pod_idx] {
                                boost_used[pod_idx] = true;
                            }
                        }
                        sim::Action::Shield => {
                            shield_cooldown[pod_idx] = sim::SHIELD_LOCKOUT_TURNS;
                        }
                    }
                }
            }
            match cmd.action {
                sim::Action::Thrust(t) => {
                    let _ = writeln!(writer, "{} {} {}", cmd.target_x, cmd.target_y, t);
                }
                sim::Action::Boost => {
                    let _ = writeln!(writer, "{} {} BOOST", cmd.target_x, cmd.target_y);
                }
                sim::Action::Shield => {
                    let _ = writeln!(writer, "{} {} SHIELD", cmd.target_x, cmd.target_y);
                }
            }
        }
        let _ = writer.flush();
        turn += 1;
    }
}
"#;
