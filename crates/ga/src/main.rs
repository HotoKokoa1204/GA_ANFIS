use std::env;
use std::io::{self, IsTerminal, Write as _};
use std::path::PathBuf;
use std::process;
use std::time::Instant;

use ga::{
    evolve_bilevel_value_anfis_with_progress, run_training_suite_to_dir, save_value_genes_json,
    BilevelConfig, GaConfig, ModelSelection, MutationKind, OptimizerKind, Stage1Config,
    Stage2Config, StageProgress, TrainingConfig, WeightCheckpoint, DEFAULT_SEEDS,
};
use sim::{generate_augmented_training_tracks, generate_training_tracks, MatchConfig};

struct CliOptions {
    optimizer: OptimizerKind,
    max_evals: Option<usize>,
    pop: usize,
    gens: usize,
    stage1_pop: Option<usize>,
    stage1_gens: Option<usize>,
    stage2_pop: Option<usize>,
    stage2_gens: Option<usize>,
    seeds: Vec<u64>,
    tracks: Option<usize>,
    max_turns: usize,
    models: ModelSelection,
    models_explicit: bool,
    fuzzy_prior: bool,
    tight_hairpins: bool,
    blind_lap1: bool,
    dynamic_tracks: bool,
    rotate_every: usize,
    hof: bool,
    bilevel: bool,
    bilevel_rollouts: usize,
    bilevel_evals: usize,
    legend: bool,
    eta_start: f64,
    eta_end: f64,
    stagnation: usize,
    resume: Option<PathBuf>,
    out_dir: PathBuf,
    help: bool,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            optimizer: OptimizerKind::Ga,
            max_evals: None,
            pop: 64,
            gens: 50,
            stage1_pop: None,
            stage1_gens: None,
            stage2_pop: None,
            stage2_gens: None,
            seeds: DEFAULT_SEEDS.to_vec(),
            tracks: None,
            max_turns: 600,
            models: ModelSelection::Both,
            models_explicit: false,
            fuzzy_prior: false,
            tight_hairpins: false,
            blind_lap1: false,
            dynamic_tracks: false,
            rotate_every: 5,
            hof: false,
            bilevel: false,
            bilevel_rollouts: 40,
            bilevel_evals: 2200,
            legend: false,
            eta_start: 10.0,
            eta_end: 100.0,
            stagnation: 25,
            resume: None,
            out_dir: PathBuf::from("artifacts/weights"),
            help: false,
        }
    }
}

fn print_usage() {
    println!(
        "GA-ANFIS / GA-MLP Two-Stage Equal-Budget Trainer\n\
         \n\
         USAGE:\n\
         \tga [OPTIONS]\n\
         \n\
         OPTIONS:\n\
         \t--optimizer <MODE> Optimizer algorithm: ga | cmaes (default: ga)\n\
         \t--max-evals <N>    Explicit evaluation budget per stage (default: pop * (gens + 1))\n\
         \t--pop <N>          Population size for Stage 1 & Stage 2 (default: 64)\n\
         \t--gens <N>         Generations for Stage 1 & Stage 2 (default: 50)\n\
         \t--stage1-pop <N>   Override Stage 1 population size\n\
         \t--stage1-gens <N>  Override Stage 1 generations\n\
         \t--stage2-pop <N>   Override Stage 2 population size\n\
         \t--stage2-gens <N>  Override Stage 2 generations\n\
         \t--seeds <SPEC>     Seed count (e.g. 5 -> 1..=5) or comma-separated list (e.g. 1,2,3,4,5)\n\
         \t--tracks <N>       Number of training tracks (default: 12, or 16 with --tight-hairpins)\n\
         \t--max-turns <N>    Max turns per solo/2v2 match (default: 600)\n\
         \t--model <MODE>     Models to train: both | anfis | mlp (default: both)\n\
         \t--fuzzy-prior      Warm-start ~18% of Gen 0 with ANFIS fuzzy rule prior + variants\n\
         \t--tight-hairpins   Append 4 close-range hairpin tracks (16 total) to training set\n\
         \t--blind-lap1       Hide cp2 (theta_next = 0) on Lap 1 (Wood-Silver 1v1 training only)\n\
         \t--dynamic-tracks   Use CRN dynamic track mini-batches rotated every --rotate-every gens\n\
         \t--rotate-every <N> CRN track rotation period in generations (default: 5)\n\
         \t--hof              Enable sliding-window Hall-of-Fame opponents in Stage 2\n\
         \t--bilevel          Run Stage B bi-level RHEA + ValueAnfis evolution after Stage 2\n\
         \t--bilevel-rollouts <N> Proxy RHEA rollouts per turn during bi-level training (default: 40)\n\
         \t--bilevel-evals <N>    Max evaluations for bi-level ValueAnfis evolution (default: 2200)\n\
         \t--legend           Use Gold/Legend 2v2 rules (max_thrust=200, shared team Boost)\n\
         \t--eta-start <F>    Initial polynomial mutation eta for annealing (default: 10.0)\n\
         \t--eta-end <F>      Final polynomial mutation eta for annealing (default: 100.0)\n\
         \t--stagnation <N>   Generations before in-place stagnation recovery (0=off, default: 25)\n\
         \t--resume <PATH>    Warm-start Stage 1 & Stage 2 from a saved WeightCheckpoint JSON\n\
         \t--out-dir <DIR>    Output directory for checkpoints (default: artifacts/weights)\n\
         \t-h, --help         Show this help message"
    );
}

fn parse_usize_arg(flag: &str, val: Option<String>) -> Result<usize, String> {
    let raw = val.ok_or_else(|| format!("missing value for {flag}"))?;
    raw.parse::<usize>()
        .map_err(|e| format!("invalid integer for {flag} ('{raw}'): {e}"))
}

fn parse_f64_arg(flag: &str, val: Option<String>) -> Result<f64, String> {
    let raw = val.ok_or_else(|| format!("missing value for {flag}"))?;
    let v = raw
        .parse::<f64>()
        .map_err(|e| format!("invalid float for {flag} ('{raw}'): {e}"))?;
    if !v.is_finite() || v <= 0.0 {
        return Err(format!("{flag} must be finite and > 0, got '{raw}'"));
    }
    Ok(v)
}

fn parse_seeds_arg(raw: &str) -> Result<Vec<u64>, String> {
    if raw.contains(',') {
        let mut seeds = Vec::new();
        for part in raw.split(',') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                return Err(format!("empty seed in list '{raw}'"));
            }
            let s = trimmed
                .parse::<u64>()
                .map_err(|e| format!("invalid seed '{trimmed}': {e}"))?;
            seeds.push(s);
        }
        if seeds.is_empty() {
            return Err("seed list must not be empty".to_string());
        }
        Ok(seeds)
    } else {
        let count = raw
            .parse::<usize>()
            .map_err(|e| format!("invalid seed count '{raw}': {e}"))?;
        if count == 0 {
            return Err("--seeds count must be at least 1".to_string());
        }
        Ok((1..=(count as u64)).collect())
    }
}

fn parse_args<I>(args: I) -> Result<CliOptions, String>
where
    I: IntoIterator<Item = String>,
{
    let mut opts = CliOptions::default();
    let mut iter = args.into_iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                opts.help = true;
                return Ok(opts);
            }
            "--optimizer" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --optimizer".to_string())?;
                opts.optimizer = match raw.as_str() {
                    "ga" => OptimizerKind::Ga,
                    "cmaes" => OptimizerKind::CmaEs,
                    other => return Err(format!("invalid --optimizer '{other}' (expected ga|cmaes)")),
                };
            }
            "--max-evals" => opts.max_evals = Some(parse_usize_arg("--max-evals", iter.next())?),
            "--pop" => opts.pop = parse_usize_arg("--pop", iter.next())?,
            "--gens" => opts.gens = parse_usize_arg("--gens", iter.next())?,
            "--stage1-pop" => opts.stage1_pop = Some(parse_usize_arg("--stage1-pop", iter.next())?),
            "--stage1-gens" => {
                opts.stage1_gens = Some(parse_usize_arg("--stage1-gens", iter.next())?)
            }
            "--stage2-pop" => opts.stage2_pop = Some(parse_usize_arg("--stage2-pop", iter.next())?),
            "--stage2-gens" => {
                opts.stage2_gens = Some(parse_usize_arg("--stage2-gens", iter.next())?)
            }
            "--tracks" => opts.tracks = Some(parse_usize_arg("--tracks", iter.next())?),
            "--max-turns" => opts.max_turns = parse_usize_arg("--max-turns", iter.next())?,
            "--seeds" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --seeds".to_string())?;
                opts.seeds = parse_seeds_arg(&raw)?;
            }
            "--model" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --model".to_string())?;
                opts.models = match raw.as_str() {
                    "both" => ModelSelection::Both,
                    "anfis" => ModelSelection::AnfisOnly,
                    "mlp" => ModelSelection::MlpOnly,
                    other => return Err(format!("invalid --model '{other}' (expected both|anfis|mlp)")),
                };
                opts.models_explicit = true;
            }
            "--fuzzy-prior" => {
                opts.fuzzy_prior = true;
            }
            "--tight-hairpins" => {
                opts.tight_hairpins = true;
            }
            "--blind-lap1" => {
                opts.blind_lap1 = true;
            }
            "--dynamic-tracks" => {
                opts.dynamic_tracks = true;
            }
            "--rotate-every" => opts.rotate_every = parse_usize_arg("--rotate-every", iter.next())?,
            "--hof" => {
                opts.hof = true;
            }
            "--bilevel" => {
                opts.bilevel = true;
            }
            "--bilevel-rollouts" => {
                opts.bilevel_rollouts = parse_usize_arg("--bilevel-rollouts", iter.next())?;
            }
            "--bilevel-evals" => {
                opts.bilevel_evals = parse_usize_arg("--bilevel-evals", iter.next())?;
            }
            "--legend" => {
                opts.legend = true;
            }
            "--eta-start" => opts.eta_start = parse_f64_arg("--eta-start", iter.next())?,
            "--eta-end" => opts.eta_end = parse_f64_arg("--eta-end", iter.next())?,
            "--stagnation" => opts.stagnation = parse_usize_arg("--stagnation", iter.next())?,
            "--resume" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --resume".to_string())?;
                opts.resume = Some(PathBuf::from(raw));
            }
            "--out-dir" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --out-dir".to_string())?;
                opts.out_dir = PathBuf::from(raw);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }

    let s1_pop = opts.stage1_pop.unwrap_or(opts.pop);
    let s2_pop = opts.stage2_pop.unwrap_or(opts.pop);
    if s1_pop < 2 || s2_pop < 2 {
        return Err("population size must be at least 2".to_string());
    }
    let max_tracks = if opts.tight_hairpins { 16 } else { 12 };
    if let Some(t) = opts.tracks {
        if t == 0 || t > max_tracks {
            return Err(format!("--tracks must be between 1 and {max_tracks}"));
        }
    }
    if opts.max_turns == 0 {
        return Err("--max-turns must be at least 1".to_string());
    }
    if opts.rotate_every == 0 {
        return Err("--rotate-every must be at least 1".to_string());
    }
    if opts.max_evals == Some(0) {
        return Err("--max-evals must be at least 1".to_string());
    }
    if opts.bilevel_rollouts == 0 || opts.bilevel_evals == 0 {
        return Err("--bilevel-rollouts and --bilevel-evals must be >= 1".to_string());
    }
    Ok(opts)
}

fn run_cli() -> Result<(), String> {
    let opts = parse_args(env::args().skip(1))?;
    if opts.help {
        print_usage();
        return Ok(());
    }

    let s1_pop = opts.stage1_pop.unwrap_or(opts.pop);
    let s1_gens = opts.stage1_gens.unwrap_or(opts.gens);
    let s2_pop = opts.stage2_pop.unwrap_or(opts.pop);
    let s2_gens = opts.stage2_gens.unwrap_or(opts.gens);

    let (models, resume_anfis, resume_mlp) = match &opts.resume {
        Some(path) => {
            let ckpt = WeightCheckpoint::load_from_path(path)
                .map_err(|e| format!("failed to load --resume checkpoint '{}': {e}", path.display()))?;
            match ckpt.model.as_str() {
                "ga-anfis" => {
                    let m = if opts.models_explicit {
                        if opts.models == ModelSelection::MlpOnly {
                            return Err("--resume checkpoint is 'ga-anfis' which conflicts with --model mlp".to_string());
                        }
                        opts.models
                    } else {
                        ModelSelection::AnfisOnly
                    };
                    (m, Some(ckpt), None)
                }
                "ga-mlp" => {
                    let m = if opts.models_explicit {
                        if opts.models == ModelSelection::AnfisOnly {
                            return Err("--resume checkpoint is 'ga-mlp' which conflicts with --model anfis".to_string());
                        }
                        opts.models
                    } else {
                        ModelSelection::MlpOnly
                    };
                    (m, None, Some(ckpt))
                }
                other => {
                    return Err(format!("unsupported model '{other}' in --resume checkpoint"));
                }
            }
        }
        None => (opts.models, None, None),
    };

    let mutation = MutationKind::AnnealedPolynomial {
        eta_start: opts.eta_start,
        eta_end: opts.eta_end,
    };
    let match_config = if opts.legend {
        MatchConfig::legend_2v2()
    } else {
        MatchConfig::default()
    };
    let config = TrainingConfig {
        optimizer: opts.optimizer,
        max_evaluations: opts.max_evals,
        stage1_ga: GaConfig {
            population_size: s1_pop,
            generations: s1_gens,
            mutation,
            stagnation_generations: opts.stagnation,
            ..GaConfig::default()
        },
        stage2_ga: GaConfig {
            population_size: s2_pop,
            generations: s2_gens,
            mutation,
            stagnation_generations: opts.stagnation,
            ..GaConfig::default()
        },
        stage1: Stage1Config {
            max_turns_per_track: opts.max_turns,
            blind_lap1: opts.blind_lap1,
            match_config,
            ..Stage1Config::default()
        },
        stage2: Stage2Config {
            max_turns_per_match: opts.max_turns,
            match_config,
            ..Stage2Config::default()
        },
        seeds: opts.seeds,
        models,
        fuzzy_prior: opts.fuzzy_prior,
        dynamic_tracks: opts.dynamic_tracks,
        crn_rotate_every: opts.rotate_every,
        hof: opts.hof,
        resume_anfis,
        resume_mlp,
        ..TrainingConfig::default()
    };

    let all_tracks = if opts.tight_hairpins {
        generate_augmented_training_tracks()
    } else {
        generate_training_tracks()
    };
    let track_count = opts.tracks.unwrap_or(all_tracks.len());
    let tracks = &all_tracks[..track_count];

    println!(
        "Running equal-budget {:?} training: tracks={}, seeds={:?}, s1=({}x{}), s2=({}x{}), hairpins={}, blind_lap1={}, dyn={}, rot={}, hof={}, prior={}, bilevel={}, legend={}, eta=({}->{}), stag={}, out={}",
        config.optimizer,
        tracks.len(),
        config.seeds,
        s1_pop,
        s1_gens,
        s2_pop,
        s2_gens,
        opts.tight_hairpins,
        opts.blind_lap1,
        opts.dynamic_tracks,
        opts.rotate_every,
        opts.hof,
        opts.fuzzy_prior,
        opts.bilevel,
        opts.legend,
        opts.eta_start,
        opts.eta_end,
        opts.stagnation,
        opts.out_dir.display()
    );

    let is_tty = io::stdout().is_terminal();
    let mut active_stage: Option<(&'static str, u64, &'static str, Instant, usize)> = None;

    let bundle = run_training_suite_to_dir(tracks, &config, &opts.out_dir, |p: StageProgress<'_>| {
        let gen_now = p.stats.generation;
        let total = p.total_generations.max(1);
        let stage_changed = active_stage
            .as_ref()
            .is_none_or(|(m, s, st, _, _)| *m != p.model || *s != p.seed || *st != p.stage);
        if stage_changed {
            active_stage = Some((p.model, p.seed, p.stage, Instant::now(), 0));
        }

        let Some((_, _, _, start_time, last_pct_bucket)) = active_stage.as_mut() else {
            return;
        };

        let pct = if p.total_generations == 0 {
            100
        } else {
            (gen_now * 100) / total
        };
        let elapsed = start_time.elapsed().as_secs_f64();
        let eta_str = if gen_now > 0 && gen_now < p.total_generations {
            let rem = elapsed * ((p.total_generations - gen_now) as f64) / (gen_now as f64);
            format_duration(rem)
        } else {
            "0.0s".to_string()
        };

        let line = format_progress_line(&p, pct, elapsed, &eta_str);
        if is_tty {
            print!("\r{line}   ");
            if gen_now >= p.total_generations {
                println!();
            }
            let _ = io::stdout().flush();
        } else {
            let bucket = pct / 25;
            if gen_now == 0 || gen_now >= p.total_generations || bucket > *last_pct_bucket {
                *last_pct_bucket = bucket;
                println!("{line}");
            }
        }
    })
    .map_err(|e| format!("failed to run or save checkpoints: {e}"))?;

    for r in &bundle.anfis_runs {
        println!(
            "[ga-anfis seed={}] stage1_fit={:.4} ({} evals), stage2_fit={:.4} ({} evals)",
            r.seed, r.stage1_fitness, r.stage1_evaluations, r.stage2_fitness, r.stage2_evaluations
        );
    }
    for r in &bundle.mlp_runs {
        println!(
            "[ga-mlp   seed={}] stage1_fit={:.4} ({} evals), stage2_fit={:.4} ({} evals)",
            r.seed, r.stage1_fitness, r.stage1_evaluations, r.stage2_fitness, r.stage2_evaluations
        );
    }

    if opts.bilevel {
        if let Some(best) = bundle.best_anfis() {
            let blocker = best.checkpoint.blocker_genes.as_deref().ok_or_else(|| {
                "bi-level training requires Stage 2 blocker_genes on best ANFIS checkpoint"
                    .to_string()
            })?;
            let val_tracks = tracks.to_vec();
            let bi_batch = tracks.len().clamp(1, 8);
            let bi_cfg = BilevelConfig {
                rollout_budget: opts.bilevel_rollouts,
                max_turns_per_match: opts.max_turns.min(400),
                match_config,
                optimizer: opts.optimizer,
                max_evaluations: opts.bilevel_evals,
                seed: best.seed,
                dynamic_tracks: true,
                crn_rotate_every: opts.rotate_every.max(1),
                dynamic_batch_size: bi_batch,
                ..BilevelConfig::default()
            };
            let bi_res = evolve_bilevel_value_anfis_with_progress(
                val_tracks,
                &best.checkpoint.racer_genes,
                blocker,
                bundle.tuned_vector_params,
                bi_cfg,
                config.stage2.clone(),
                |stats, total| {
                    println!(
                        "[bilevel  seed={}] gen {}/{} best={:.2} avg={:.2} evals={}",
                        best.seed,
                        stats.generation,
                        total,
                        stats.best_fitness,
                        stats.mean_fitness,
                        stats.evaluations
                    );
                },
            )
            .map_err(|e| format!("bi-level evolution failed: {e}"))?;
            let val_path = opts.out_dir.join("ga-anfis").join("value_best.json");
            save_value_genes_json(
                &bi_res.best_genes,
                best.seed,
                bi_res.total_evaluations,
                bi_res.best_fitness,
                &val_path,
            )
            .map_err(|e| format!("failed to save ValueAnfis checkpoint: {e}"))?;
            println!(
                "[bilevel  seed={}] value_fit={:.4} ({} evals) -> {}",
                best.seed,
                bi_res.best_fitness,
                bi_res.total_evaluations,
                val_path.display()
            );
        }
    }
    println!("Saved checkpoints to {}", opts.out_dir.display());
    Ok(())
}

fn format_progress_line(
    p: &StageProgress<'_>,
    pct: usize,
    elapsed: f64,
    eta_str: &str,
) -> String {
    let bar_width = 20usize;
    let filled = (pct * bar_width) / 100;
    let bar: String = (0..bar_width)
        .map(|i| if i < filled { '#' } else { '-' })
        .collect();
    format!(
        "[{:<8} seed={} {:<6}] [{}] {:>3}/{:<3} ({:>3}%) best={:.2} avg={:.2} elapsed={} eta={}",
        p.model,
        p.seed,
        p.stage,
        bar,
        p.stats.generation,
        p.total_generations,
        pct,
        p.stats.best_fitness,
        p.stats.mean_fitness,
        format_duration(elapsed),
        eta_str
    )
}

fn format_duration(secs: f64) -> String {
    if secs >= 3600.0 {
        format!("{:.1}h", secs / 3600.0)
    } else if secs >= 60.0 {
        format!("{:.1}m", secs / 60.0)
    } else {
        format!("{secs:.1}s")
    }
}

fn main() {
    if let Err(err) = run_cli() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
