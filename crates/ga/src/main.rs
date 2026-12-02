use std::env;
use std::path::PathBuf;
use std::process;

use ga::{
    run_training_suite, GaConfig, ModelSelection, Stage1Config, Stage2Config, TrainingConfig,
    DEFAULT_SEEDS,
};
use sim::generate_training_tracks;

struct CliOptions {
    pop: usize,
    gens: usize,
    stage1_pop: Option<usize>,
    stage1_gens: Option<usize>,
    stage2_pop: Option<usize>,
    stage2_gens: Option<usize>,
    seeds: Vec<u64>,
    tracks: usize,
    max_turns: usize,
    models: ModelSelection,
    out_dir: PathBuf,
    help: bool,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            pop: 64,
            gens: 50,
            stage1_pop: None,
            stage1_gens: None,
            stage2_pop: None,
            stage2_gens: None,
            seeds: DEFAULT_SEEDS.to_vec(),
            tracks: 12,
            max_turns: 600,
            models: ModelSelection::Both,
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
         \t--pop <N>          Population size for Stage 1 & Stage 2 (default: 64)\n\
         \t--gens <N>         Generations for Stage 1 & Stage 2 (default: 50)\n\
         \t--stage1-pop <N>   Override Stage 1 population size\n\
         \t--stage1-gens <N>  Override Stage 1 generations\n\
         \t--stage2-pop <N>   Override Stage 2 population size\n\
         \t--stage2-gens <N>  Override Stage 2 generations\n\
         \t--seeds <SPEC>     Seed count (e.g. 5 -> 1..=5) or comma-separated list (e.g. 1,2,3,4,5)\n\
         \t--tracks <N>       Number of training tracks from 1..=12 (default: 12)\n\
         \t--max-turns <N>    Max turns per solo/2v2 match (default: 600)\n\
         \t--model <MODE>     Models to train: both | anfis | mlp (default: both)\n\
         \t--out-dir <DIR>    Output directory for checkpoints (default: artifacts/weights)\n\
         \t-h, --help         Show this help message"
    );
}

fn parse_usize_arg(flag: &str, val: Option<String>) -> Result<usize, String> {
    let raw = val.ok_or_else(|| format!("missing value for {flag}"))?;
    raw.parse::<usize>()
        .map_err(|e| format!("invalid integer for {flag} ('{raw}'): {e}"))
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
            "--tracks" => opts.tracks = parse_usize_arg("--tracks", iter.next())?,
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
    if opts.tracks == 0 || opts.tracks > 12 {
        return Err("--tracks must be between 1 and 12".to_string());
    }
    if opts.max_turns == 0 {
        return Err("--max-turns must be at least 1".to_string());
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

    let config = TrainingConfig {
        stage1_ga: GaConfig {
            population_size: s1_pop,
            generations: s1_gens,
            ..GaConfig::default()
        },
        stage2_ga: GaConfig {
            population_size: s2_pop,
            generations: s2_gens,
            ..GaConfig::default()
        },
        stage1: Stage1Config {
            max_turns_per_track: opts.max_turns,
            ..Stage1Config::default()
        },
        stage2: Stage2Config {
            max_turns_per_match: opts.max_turns,
            ..Stage2Config::default()
        },
        seeds: opts.seeds,
        models: opts.models,
    };

    let all_tracks = generate_training_tracks();
    let tracks = &all_tracks[..opts.tracks];

    println!(
        "Running equal-budget GA training: tracks={}, seeds={:?}, s1=({}x{}), s2=({}x{}), out={}",
        tracks.len(),
        config.seeds,
        s1_pop,
        s1_gens,
        s2_pop,
        s2_gens,
        opts.out_dir.display()
    );

    let bundle = run_training_suite(tracks, &config);
    bundle
        .save_to_dir(&opts.out_dir)
        .map_err(|e| format!("failed to save checkpoints: {e}"))?;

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
    println!("Saved checkpoints to {}", opts.out_dir.display());
    Ok(())
}

fn main() {
    if let Err(err) = run_cli() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
