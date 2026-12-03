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

const RHEA_LIB: &str = include_str!("../../rhea/src/lib.rs");
const RHEA_VALUE: &str = include_str!("../../rhea/src/value.rs");
const RHEA_PLANNER: &str = include_str!("../../rhea/src/planner.rs");

/// Options controlling optional behavior in the bundled single-file CodinGame submission.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BundleOptions {
    /// Whether `BOOST` commands may be emitted when running in 1v1 mode (Wood 1 / Bronze / Silver).
    /// Disabled by default (`false`) so the same submission runs safely in Wood 3 and Wood 2
    /// where `BOOST` is not yet unlocked; Gold/Legend 2v2 always enables `BOOST`.
    pub allow_1v1_boost: bool,
    /// Whether `SHIELD` commands may be emitted when running in 1v1 mode (Silver league).
    /// Disabled by default (`false`) so the same submission runs safely in Wood 3 through Bronze
    /// where `SHIELD` is not yet unlocked; Gold/Legend 2v2 always enables `SHIELD`.
    pub allow_1v1_shield: bool,
    /// Enables Stage B online 5-step RHEA planner with 4D `ValueAnfis` and Legend (`max_thrust = 200`,
    /// shared team `BOOST`) physics in 2v2 mode.
    pub use_rhea: bool,
    /// Wall-clock anytime budget per turn in milliseconds when `use_rhea` is enabled (default `50`).
    pub rhea_budget_ms: u64,
}

impl Default for BundleOptions {
    fn default() -> Self {
        Self {
            allow_1v1_boost: false,
            allow_1v1_shield: false,
            use_rhea: false,
            rhea_budget_ms: 50,
        }
    }
}

/// Bundles pure-`std` `sim`, `anfis`, `controller`, baked weights, and a CodinGame `stdin`/`stdout`
/// `main()` loop (auto-detecting 1v1 Wood–Silver vs. 2v2 Gold/Legend) into a single zero-dependency
/// Rust source file strictly `< 100,000` characters.
pub fn bundle_submission(weights: &TrainedWeights) -> Result<String, ExportError> {
    bundle_submission_with_options(weights, BundleOptions::default())
}

/// Bundles a standalone single-file submission with explicit [`BundleOptions`].
pub fn bundle_submission_with_options(
    weights: &TrainedWeights,
    options: BundleOptions,
) -> Result<String, ExportError> {
    weights.validate()?;

    let sim_mod = stitch_sim()?;
    let anfis_mod = stitch_anfis()?;
    let controller_mod = stitch_controller()?;

    let mut out = String::with_capacity(if options.use_rhea { 98_000 } else { 75_000 });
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

    if options.use_rhea {
        let rhea_mod = stitch_rhea()?;
        out.push_str("pub mod rhea {\n");
        out.push_str(&rhea_mod);
        out.push_str("\n}\n");
    }

    write_baked_weights(&mut out, weights, options)?;
    out.push_str(&strip_comments_and_compact(if options.use_rhea {
        SUBMISSION_RHEA_RUNTIME_RS
    } else {
        SUBMISSION_REACTIVE_RUNTIME_RS
    }));
    out.push_str(&strip_comments_and_compact(SUBMISSION_MAIN_RS));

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
    write_submission_with_options(weights, out_path, BundleOptions::default())
}

/// Bundles a standalone single-file submission with explicit [`BundleOptions`] and writes it to
/// `out_path`.
pub fn write_submission_with_options(
    weights: &TrainedWeights,
    out_path: impl AsRef<Path>,
    options: BundleOptions,
) -> Result<usize, ExportError> {
    let source = bundle_submission_with_options(weights, options)?;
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
    let physics = rewrite_module(&inject_sim_set_turn(SIM_PHYSICS)?, "sim", false);
    let track_trimmed = strip_offline_track_generators(SIM_TRACK)?;
    let track = rewrite_module(&track_trimmed, "sim", false);
    let vec2 = rewrite_module(SIM_VEC2, "sim", false);

    let sim_lib_trimmed = strip_offline_sim_lib_exports(SIM_LIB)?;
    let mut lib = strip_comments_and_compact(&sim_lib_trimmed);
    lib = inline_mod(&lib, "pub mod physics;", &physics, true)?;
    lib = inline_mod(&lib, "pub mod track;", &track, true)?;
    lib = inline_mod(&lib, "pub mod vec2;", &vec2, true)?;
    Ok(lib)
}

fn strip_offline_track_generators(track_src: &str) -> Result<String, ExportError> {
    let cutoff = "pub fn generate_track(";
    let head = track_src
        .split_once(cutoff)
        .map(|(before, _)| before)
        .ok_or_else(|| ExportError::Bundler("missing generate_track cutoff in sim/src/track.rs".to_string()))?;
    let body_start = head
        .find("#[derive(Debug, Clone)]\n")
        .or_else(|| head.find("#[derive(Debug, Clone)]\r\n"))
        .ok_or_else(|| ExportError::Bundler("missing Xorshift64 derive in sim/src/track.rs".to_string()))?;
    Ok(format!("use crate::vec2::Vec2;\n{}", &head[body_start..]))
}

fn strip_offline_sim_lib_exports(lib_src: &str) -> Result<String, ExportError> {
    let start_anchor = "pub use track::{";
    let start = lib_src
        .find(start_anchor)
        .ok_or_else(|| ExportError::Bundler("missing pub use track in sim/src/lib.rs".to_string()))?;
    let end_rel = lib_src[start..]
        .find("};")
        .ok_or_else(|| ExportError::Bundler("missing track re-export end in sim/src/lib.rs".to_string()))?;
    Ok(format!(
        "{}pub use track::{{Track, Xorshift64}};{}",
        &lib_src[..start],
        &lib_src[start + end_rel + 2..]
    ))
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

fn stitch_rhea() -> Result<String, ExportError> {
    let planner = rewrite_module(RHEA_PLANNER, "rhea", true);
    let value = rewrite_module(RHEA_VALUE, "rhea", true);

    let mut lib = strip_comments_and_compact(RHEA_LIB);
    lib = inline_mod(&lib, "pub mod planner;", &planner, true)?;
    lib = inline_mod(&lib, "pub mod value;", &value, true)?;
    Ok(lib)
}

fn rewrite_module(src: &str, crate_mod: &str, rewrite_core_deps: bool) -> String {
    let mut s = src.replace("crate::", &format!("crate::{crate_mod}::"));
    if rewrite_core_deps {
        s = s
            .replace("use sim::", "use crate::sim::")
            .replace("use anfis::", "use crate::anfis::")
            .replace("use controller::", "use crate::controller::")
            .replace(" sim::", " crate::sim::");
    }
    strip_comments_and_compact(&s)
}

fn inject_sim_set_turn(physics_src: &str) -> Result<String, ExportError> {
    if physics_src.contains("pub fn set_turn(") {
        return Ok(physics_src.to_string());
    }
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

/// Strips comments and `#[cfg(test)]` items while preserving string, raw-string (`r#"..."#`),
/// and char literals, then compacts whitespace safely so the bundled submission keeps wide
/// headroom below 100,000 characters with zero semantic drift.
fn strip_comments_and_compact(src: &str) -> String {
    let no_comments = strip_comments_literal_safe(src);
    let no_tests = strip_cfg_test_items(&no_comments);
    compact_whitespace_literal_safe(&no_tests)
}

fn scan_raw_string_end(bytes: &[u8], start: usize) -> Option<usize> {
    let n = bytes.len();
    if start >= n || bytes[start] != b'r' {
        return None;
    }
    if start > 0 {
        let prev = bytes[start - 1];
        let is_byte_prefix = prev == b'b'
            && (start == 1 || !(bytes[start - 2].is_ascii_alphanumeric() || bytes[start - 2] == b'_'));
        if !is_byte_prefix && (prev.is_ascii_alphanumeric() || prev == b'_') {
            return None;
        }
    }
    let mut j = start + 1;
    let mut hashes = 0usize;
    while j < n && bytes[j] == b'#' {
        hashes += 1;
        j += 1;
    }
    if j >= n || bytes[j] != b'"' {
        return None;
    }
    j += 1;
    while j < n {
        if bytes[j] == b'"' {
            let mut k = j + 1;
            let mut matched = 0usize;
            while k < n && matched < hashes && bytes[k] == b'#' {
                matched += 1;
                k += 1;
            }
            if matched == hashes {
                return Some(k);
            }
        }
        j += 1;
    }
    Some(n)
}

fn scan_normal_string_end(bytes: &[u8], quote_idx: usize) -> usize {
    let n = bytes.len();
    let mut i = quote_idx + 1;
    while i < n {
        if bytes[i] == b'\\' {
            i = (i + 2).min(n);
        } else if bytes[i] == b'"' {
            return i + 1;
        } else {
            i += 1;
        }
    }
    n
}

fn strip_comments_literal_safe(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;

    while i < n {
        if let Some(end) = scan_raw_string_end(bytes, i) {
            out.push_str(&src[i..end]);
            i = end;
        } else if bytes[i] == b'"' {
            let end = scan_normal_string_end(bytes, i);
            out.push_str(&src[i..end]);
            i = end;
        } else if bytes[i] == b'\'' {
            if let Some(end) = try_char_literal_end(bytes, i) {
                out.push_str(&src[i..end]);
                i = end;
            } else {
                out.push('\'');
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
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

fn match_cfg_test_attr(bytes: &[u8], start: usize) -> Option<usize> {
    let n = bytes.len();
    if start >= n || bytes[start] != b'#' {
        return None;
    }
    let mut i = start + 1;
    while i < n && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= n || bytes[i] != b'[' {
        return None;
    }
    i += 1;
    let skip_ws = |idx: &mut usize| {
        while *idx < n && bytes[*idx].is_ascii_whitespace() {
            *idx += 1;
        }
    };
    skip_ws(&mut i);
    if !bytes.get(i..i + 3).is_some_and(|s| s == b"cfg") {
        return None;
    }
    i += 3;
    skip_ws(&mut i);
    if bytes.get(i) != Some(&b'(') {
        return None;
    }
    i += 1;
    skip_ws(&mut i);
    if !bytes.get(i..i + 4).is_some_and(|s| s == b"test") {
        return None;
    }
    i += 4;
    skip_ws(&mut i);
    if bytes.get(i) != Some(&b')') {
        return None;
    }
    i += 1;
    skip_ws(&mut i);
    if bytes.get(i) != Some(&b']') {
        return None;
    }
    Some(i + 1)
}

fn skip_literal_at(bytes: &[u8], i: usize) -> Option<usize> {
    if let Some(end) = scan_raw_string_end(bytes, i) {
        Some(end)
    } else if bytes[i] == b'"' {
        Some(scan_normal_string_end(bytes, i))
    } else if bytes[i] == b'\'' {
        try_char_literal_end(bytes, i)
    } else {
        None
    }
}

fn strip_cfg_test_items(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;

    while i < n {
        if let Some(end) = skip_literal_at(bytes, i) {
            out.push_str(&src[i..end]);
            i = end;
            continue;
        }
        if let Some(after_attr) = match_cfg_test_attr(bytes, i) {
            let mut j = after_attr;
            let mut depth = 0usize;
            let mut in_attr = false;
            while j < n {
                if let Some(end) = skip_literal_at(bytes, j) {
                    j = end;
                    continue;
                }
                if depth == 0 && !in_attr && bytes[j] == b'#' {
                    in_attr = true;
                    j += 1;
                    continue;
                }
                if in_attr {
                    if bytes[j] == b']' {
                        in_attr = false;
                    }
                    j += 1;
                    continue;
                }
                if bytes[j] == b'{' {
                    depth += 1;
                    j += 1;
                } else if bytes[j] == b'}' {
                    j += 1;
                    if depth <= 1 {
                        break;
                    }
                    depth -= 1;
                } else if depth == 0 && bytes[j] == b';' {
                    j += 1;
                    break;
                } else {
                    j += 1;
                }
            }
            i = j;
            continue;
        }
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn compact_whitespace_literal_safe(src: &str) -> String {
    let bytes = src.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;
    let mut pending_ws = false;

    let is_tight_left = |b: u8| matches!(b, b';' | b'{' | b'}' | b'(' | b'[' | b',' | b')' | b']');
    let is_tight_right = |b: u8| matches!(b, b';' | b'{' | b'}' | b')' | b']' | b',' | b'(' | b'[');

    while i < n {
        if let Some(end) = skip_literal_at(bytes, i) {
            if pending_ws && !out.is_empty() && !is_tight_left(*out.as_bytes().last().unwrap()) {
                out.push(' ');
            }
            pending_ws = false;
            out.push_str(&src[i..end]);
            i = end;
            continue;
        }
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            pending_ws = true;
            i += 1;
            continue;
        }
        if pending_ws && !out.is_empty() {
            let prev = *out.as_bytes().last().unwrap();
            if b == b'#' {
                out.push('\n');
            } else if !is_tight_left(prev) && !is_tight_right(b) {
                out.push(' ');
            }
        }
        pending_ws = false;
        let ch = src[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out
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

fn write_baked_weights(
    out: &mut String,
    weights: &TrainedWeights,
    options: BundleOptions,
) -> Result<(), ExportError> {
    let _ = writeln!(out, "const ALLOW_1V1_BOOST: bool = {};", options.allow_1v1_boost);
    let _ = writeln!(out, "const ALLOW_1V1_SHIELD: bool = {};", options.allow_1v1_shield);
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

    if options.use_rhea {
        let _ = writeln!(out, "const RHEA_BUDGET_MS: u64 = {};", options.rhea_budget_ms);
        let value_genes = weights
            .value_genes
            .clone()
            .unwrap_or_else(rhea::ValueAnfis::default_prior_genes);
        let _ = writeln!(out, "const VALUE_GENES: [f64; {}] = [", value_genes.len());
        for (i, &g) in value_genes.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{g:?}");
        }
        out.push_str("];\n");
    }
    Ok(())
}

const SUBMISSION_REACTIVE_RUNTIME_RS: &str = r#"
type PlannerState = ();
fn match_config_2v2() -> sim::MatchConfig {
    sim::MatchConfig::default()
}
fn init_planner() -> Option<PlannerState> {
    None
}
fn decide_2v2_turn(
    _planner: &mut Option<PlannerState>,
    team_ctrl: &mut controller::TeamController<
        controller::AnfisController,
        controller::AnfisController,
    >,
    state: &sim::SimState,
) -> Vec<(usize, sim::PodCommand)> {
    team_ctrl.decide_team(state)
}
fn decide_1v1_turn(
    _planner: &mut Option<PlannerState>,
    racer_ctrl: &controller::AnfisController,
    _state: &sim::SimState,
    obs: &controller::PodObservation<'_>,
    _lap_known: bool,
) -> sim::PodCommand {
    racer_ctrl.decide(obs)
}
"#;

const SUBMISSION_RHEA_RUNTIME_RS: &str = r#"
type PlannerState = rhea::RheaPlanner<
    controller::AnfisController,
    controller::AnfisController,
    controller::AnfisController,
    controller::AnfisController,
>;
fn match_config_2v2() -> sim::MatchConfig {
    sim::MatchConfig::legend_2v2()
}
fn init_planner() -> Option<PlannerState> {
    let ctrl = build_anfis_controller();
    let value_fn = rhea::ValueAnfis::from_genes(&VALUE_GENES).expect("valid VALUE_GENES");
    let cfg = rhea::RheaConfig {
        horizon: rhea::HORIZON,
        population_size: 8,
        budget: rhea::SearchBudget::TimeMillis(RHEA_BUDGET_MS),
        seed: 1,
        blind_lap1_single_cp: false,
    };
    Some(rhea::RheaPlanner::new(
        ctrl.clone(),
        ctrl.clone(),
        ctrl.clone(),
        ctrl,
        value_fn,
        cfg,
    ))
}
fn decide_2v2_turn(
    planner: &mut Option<PlannerState>,
    team_ctrl: &mut controller::TeamController<
        controller::AnfisController,
        controller::AnfisController,
    >,
    state: &sim::SimState,
) -> Vec<(usize, sim::PodCommand)> {
    if let Some(p) = planner.as_mut() {
        p.decide_team(state, 0)
    } else {
        team_ctrl.decide_team(state)
    }
}
fn decide_1v1_turn(
    planner: &mut Option<PlannerState>,
    racer_ctrl: &controller::AnfisController,
    state: &sim::SimState,
    obs: &controller::PodObservation<'_>,
    lap_known: bool,
) -> sim::PodCommand {
    if let Some(p) = planner.as_mut() {
        p.set_blind_lap1_single_cp(!lap_known);
        p.decide_team(state, 0)
            .into_iter()
            .next()
            .map(|(_, c)| c)
            .unwrap_or_else(|| racer_ctrl.decide(obs))
    } else {
        racer_ctrl.decide(obs)
    }
}
"#;

const SUBMISSION_MAIN_RS: &str = r#"
use std::io::{self, BufRead, BufWriter, Write};
use controller::Controller as _;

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

fn build_anfis_controller() -> controller::AnfisController {
    match BLOCKER_GENES {
        Some(bg) => controller::AnfisController::from_genes(&RACER_GENES, bg),
        None => controller::AnfisController::from_racer_genes(&RACER_GENES),
    }
    .expect("valid baked GA-ANFIS genes")
}

fn write_pod_command<W: Write>(writer: &mut W, cmd: &sim::PodCommand) {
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

fn run_2v2_loop<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    line_buf: &mut String,
    laps_raw: i32,
) {
    let laps = (laps_raw.max(1)) as usize;
    let cp_count = read_non_empty_line(reader, line_buf)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(0);
    let mut checkpoints = Vec::with_capacity(cp_count);
    for _ in 0..cp_count {
        if let Some(line) = read_non_empty_line(reader, line_buf) {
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
    let mut team_ctrl = controller::TeamController::uniform(0, build_anfis_controller());
    let match_cfg = match_config_2v2();
    let mut rhea_planner = init_planner();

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
            let Some(line) = read_non_empty_line(reader, line_buf) else {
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

        let mut sim_state = sim::SimState::from_pods(track.clone(), pods, match_cfg);
        sim_state.set_turn(turn);
        let cmds = decide_2v2_turn(&mut rhea_planner, &mut team_ctrl, &sim_state);

        let mut any_boost = false;
        for (pod_idx, cmd) in &cmds {
            if *pod_idx < 2 {
                let mut next_pod = sim_state.pods()[*pod_idx].clone();
                sim::SimState::rotate_and_thrust_with_max(&mut next_pod, cmd, match_cfg.max_thrust);
                my_angle_deg[*pod_idx] = next_pod.angle_deg;
                boost_used[*pod_idx] = next_pod.boost_used;
                shield_cooldown[*pod_idx] = next_pod.shield_cooldown;
                if matches!(cmd.action, sim::Action::Boost) {
                    any_boost = true;
                }
            }
            write_pod_command(writer, cmd);
        }
        if match_cfg.shared_team_boost && any_boost {
            boost_used = [true; 2];
        }
        let _ = writer.flush();
        turn += 1;
    }
}

fn run_1v1_loop<R: BufRead, W: Write>(
    reader: &mut R,
    writer: &mut W,
    line_buf: &mut String,
    first_line_nums: Vec<i32>,
) {
    let racer_ctrl = build_anfis_controller();
    let mut rhea_planner = init_planner();
    let mut discovered_cps: Vec<sim::Vec2> = Vec::new();
    let mut lap_known = false;
    let mut prev_cp_idx: Option<usize> = None;
    let mut passed_cps = 0usize;
    let mut prev_my_pos: Option<sim::Vec2> = None;
    let mut prev_opp_pos: Option<sim::Vec2> = None;
    let mut has_opp_line: Option<bool> = None;
    let mut boost_used = false;
    let mut shield_cooldown = 0u8;
    let mut my_angle_deg = 0.0f64;
    let mut turn = 0usize;
    let mut pending_first = Some(first_line_nums);

    loop {
        let mut p1_nums = match pending_first.take() {
            Some(nums) => nums,
            None => {
                let Some(line) = read_non_empty_line(reader, line_buf) else {
                    return;
                };
                parse_nums(&line)
            }
        };

        // On Turn 0 we do not block waiting for an opponent line because Wood 3 sends only 1 line
        // per turn. On Turn 1, if the next line has 2 integers (`opp_x opp_y`), that was Turn 0's
        // opponent line, confirming a 2-line protocol (Wood 2 / Bronze / Silver).
        let opp_pos_opt = if turn == 0 {
            None
        } else {
            match has_opp_line {
                None => {
                    if p1_nums.len() == 2 {
                        has_opp_line = Some(true);
                        prev_opp_pos = Some(sim::Vec2::new(p1_nums[0] as f64, p1_nums[1] as f64));
                        let Some(next_p1) = read_non_empty_line(reader, line_buf) else {
                            return;
                        };
                        p1_nums = parse_nums(&next_p1);
                        if p1_nums.len() < 4 {
                            return;
                        }
                        let Some(opp_line) = read_non_empty_line(reader, line_buf) else {
                            return;
                        };
                        let opp_nums = parse_nums(&opp_line);
                        if opp_nums.len() < 2 {
                            return;
                        }
                        Some(sim::Vec2::new(opp_nums[0] as f64, opp_nums[1] as f64))
                    } else {
                        has_opp_line = Some(false);
                        None
                    }
                }
                Some(true) => {
                    if p1_nums.len() < 4 {
                        return;
                    }
                    let Some(opp_line) = read_non_empty_line(reader, line_buf) else {
                        return;
                    };
                    let opp_nums = parse_nums(&opp_line);
                    if opp_nums.len() < 2 {
                        return;
                    }
                    Some(sim::Vec2::new(opp_nums[0] as f64, opp_nums[1] as f64))
                }
                Some(false) => None,
            }
        };

        if p1_nums.len() < 4 {
            return;
        }

        let my_pos = sim::Vec2::new(p1_nums[0] as f64, p1_nums[1] as f64);
        let cp_pos = sim::Vec2::new(p1_nums[2] as f64, p1_nums[3] as f64);
        let next_cp_angle = if p1_nums.len() >= 6 {
            Some(p1_nums[5] as f64)
        } else {
            None
        };

        let cp_idx = if let Some(idx) = discovered_cps
            .iter()
            .position(|c| (c.x - cp_pos.x).abs() < 0.5 && (c.y - cp_pos.y).abs() < 0.5)
        {
            idx
        } else {
            discovered_cps.push(cp_pos);
            discovered_cps.len() - 1
        };

        if let Some(prev) = prev_cp_idx {
            if prev != cp_idx {
                passed_cps += 1;
                if cp_idx == 0 && discovered_cps.len() > 1 {
                    lap_known = true;
                }
            }
        }
        prev_cp_idx = Some(cp_idx);

        let (track, next_cp_id) = if lap_known {
            (sim::Track::new(discovered_cps.clone(), 3), cp_idx)
        } else {
            (sim::Track::new(vec![cp_pos], 3), 0)
        };

        let my_vel = prev_my_pos.map_or(sim::Vec2::ZERO, |p| my_pos - p);
        prev_my_pos = Some(my_pos);

        let to_cp = cp_pos - my_pos;
        let to_cp_deg = to_cp.y.atan2(to_cp.x).to_degrees();
        let computed_angle = match next_cp_angle {
            Some(rel_deg) => sim::wrap_deg_360(to_cp_deg - rel_deg),
            None if turn == 0 => sim::wrap_deg_360(to_cp_deg),
            None => my_angle_deg,
        };
        let has_oriented = turn > 0;
        let angle_deg = if has_oriented {
            let pred = my_angle_deg;
            if sim::wrap_deg_signed(pred - computed_angle).abs() <= 1.0 {
                pred
            } else {
                computed_angle
            }
        } else {
            computed_angle
        };

        let mut my_pod = sim::PodState::new(0, 0, my_pos, next_cp_id);
        my_pod.vel = my_vel;
        my_pod.angle_deg = angle_deg;
        my_pod.passed_checkpoints = passed_cps;
        my_pod.has_oriented = has_oriented;
        my_pod.boost_used = boost_used;
        my_pod.shield_cooldown = shield_cooldown;

        let pods = if let Some(opp_pos) = opp_pos_opt {
            let opp_vel = prev_opp_pos.map_or(sim::Vec2::ZERO, |p| opp_pos - p);
            prev_opp_pos = Some(opp_pos);
            let opp_angle_deg = if opp_vel.norm_sq() > 1e-6 {
                sim::wrap_deg_360(opp_vel.y.atan2(opp_vel.x).to_degrees())
            } else {
                0.0
            };
            let mut opp_pod = sim::PodState::new(0, 1, opp_pos, next_cp_id);
            opp_pod.vel = opp_vel;
            opp_pod.angle_deg = opp_angle_deg;
            opp_pod.has_oriented = has_oriented;
            vec![my_pod, opp_pod]
        } else {
            vec![my_pod]
        };

        let mut sim_state = sim::SimState::from_pods(track, pods, sim::MatchConfig::default());
        sim_state.set_turn(turn);

        let obs = controller::PodObservation::new(&sim_state, 0, controller::Role::Racer);
        let mut cmd = decide_1v1_turn(&mut rhea_planner, &racer_ctrl, &sim_state, &obs, lap_known);
        // Gate 1v1 BOOST / SHIELD behind explicit flags so Wood 3/2/Bronze never reject commands.
        let is_wood3 = p1_nums.len() < 6 || has_opp_line == Some(false);
        if (is_wood3 || !ALLOW_1V1_BOOST) && matches!(cmd.action, sim::Action::Boost) {
            cmd.action = sim::Action::Thrust(100);
        }
        if (is_wood3 || !ALLOW_1V1_SHIELD) && matches!(cmd.action, sim::Action::Shield) {
            cmd.action = sim::Action::Thrust(0);
        }

        let mut next_pod = sim_state.pods()[0].clone();
        sim::SimState::rotate_and_thrust(&mut next_pod, &cmd);
        my_angle_deg = next_pod.angle_deg;
        boost_used = next_pod.boost_used;
        shield_cooldown = next_pod.shield_cooldown;

        write_pod_command(writer, &cmd);
        let _ = writer.flush();
        turn += 1;
    }
}

fn main() {
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let stdout = io::stdout();
    let mut writer = BufWriter::new(stdout.lock());
    let mut line_buf = String::new();

    let Some(first_line) = read_non_empty_line(&mut reader, &mut line_buf) else {
        return;
    };
    let first_nums = parse_nums(&first_line);
    if first_nums.len() == 1 {
        run_2v2_loop(&mut reader, &mut writer, &mut line_buf, first_nums[0]);
    } else if first_nums.len() >= 4 {
        run_1v1_loop(&mut reader, &mut writer, &mut line_buf, first_nums);
    }
}
"#;

#[cfg(test)]
mod tests {
    use super::strip_comments_and_compact;

    #[test]
    fn minifier_strips_cfg_test_and_preserves_raw_strings_and_char_literals() {
        let src = r####"
// top comment
pub fn keep_me<'a>(s: &'a str) -> &'a str {
    let raw = r#"/* not a comment */ #[cfg(test)] { "}" }"#;
    let c = '}';
    if s.is_empty() && c == '}' {
        return raw;
    }
    s
}

#[cfg(test)]
#[allow(dead_code)]
mod tests {
    #[test]
    fn dummy() {
        let trick = r#" } "#;
        assert!(!trick.is_empty());
    }
}

pub const AFTER: usize = 42;
"####;
        let out = strip_comments_and_compact(src);
        assert!(out.contains("pub fn keep_me<'a>"));
        assert!(out.contains(r##"r#"/* not a comment */ #[cfg(test)] { "}" }"#"##));
        assert!(out.contains("let c = '}';"));
        assert!(out.contains("pub const AFTER: usize = 42;"));
        assert!(!out.contains("mod tests"));
        assert!(!out.contains("fn dummy"));
        assert!(!out.contains("top comment"));
    }
}
