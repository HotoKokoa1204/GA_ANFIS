use std::env;
use std::path::PathBuf;
use std::process;

use experiments::{
    run_experiment_suite, ExperimentSuiteConfig, ExperimentWeights, UnseenModelSummary,
    DEFAULT_MF_SAMPLE_POINTS, DEFAULT_NOISE_LEVELS, DEFAULT_NOISE_SEEDS,
    DEFAULT_SURFACE_GRID_STEPS, DEFAULT_UNSEEN_TRACK_COUNT,
};

struct CliOptions {
    weights_dir: PathBuf,
    anfis_checkpoint: Option<PathBuf>,
    mlp_checkpoints: Vec<PathBuf>,
    vector_params: Option<PathBuf>,
    unseen_tracks: usize,
    max_turns: usize,
    noise_seeds: Vec<u64>,
    grid_size: usize,
    mf_points: usize,
    out_dir: PathBuf,
    help: bool,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            weights_dir: PathBuf::from("artifacts/weights"),
            anfis_checkpoint: None,
            mlp_checkpoints: Vec::new(),
            vector_params: None,
            unseen_tracks: DEFAULT_UNSEEN_TRACK_COUNT,
            max_turns: 600,
            noise_seeds: DEFAULT_NOISE_SEEDS.to_vec(),
            grid_size: DEFAULT_SURFACE_GRID_STEPS,
            mf_points: DEFAULT_MF_SAMPLE_POINTS,
            out_dir: PathBuf::from("artifacts/experiments"),
            help: false,
        }
    }
}

fn print_usage() {
    println!(
        "GA-ANFIS Evaluation & Interpretability Suite\n\
         \n\
         USAGE:\n\
         \texperiments [OPTIONS]\n\
         \n\
         OPTIONS:\n\
         \t--weights-dir <DIR>        Training output directory (default: artifacts/weights)\n\
         \t--anfis-checkpoint <PATH>  Explicit GA-ANFIS WeightCheckpoint JSON path\n\
         \t--mlp-checkpoints <PATHS>  Comma-separated GA-MLP WeightCheckpoint JSON paths\n\
         \t--vector-params <PATH>     Explicit tuned vector_params.json path\n\
         \t--unseen-tracks <N>        Number of unseen tracks to evaluate (default: 24)\n\
         \t--max-turns <N>            Max turns per solo/2v2 match (default: 600)\n\
         \t--noise-seeds <SPEC>       Seed count (e.g. 5 -> 101..=105) or comma-separated list\n\
         \t--grid-size <N>            Grid steps per axis for 3D surface CSVs (default: 41)\n\
         \t--mf-points <N>            Sample points per axis for Ruspini MF CSV (default: 101)\n\
         \t--out-dir <DIR>            Output directory for CSV reports (default: artifacts/experiments)\n\
         \t-h, --help                 Show this help message"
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
            return Err("--noise-seeds count must be at least 1".to_string());
        }
        Ok((101..101 + count as u64).collect())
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
            "--weights-dir" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --weights-dir".to_string())?;
                opts.weights_dir = PathBuf::from(raw);
            }
            "--anfis-checkpoint" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --anfis-checkpoint".to_string())?;
                opts.anfis_checkpoint = Some(PathBuf::from(raw));
            }
            "--mlp-checkpoints" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --mlp-checkpoints".to_string())?;
                opts.mlp_checkpoints = raw
                    .split(',')
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(PathBuf::from)
                    .collect();
            }
            "--vector-params" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --vector-params".to_string())?;
                opts.vector_params = Some(PathBuf::from(raw));
            }
            "--unseen-tracks" => {
                opts.unseen_tracks = parse_usize_arg("--unseen-tracks", iter.next())?;
            }
            "--max-turns" => opts.max_turns = parse_usize_arg("--max-turns", iter.next())?,
            "--noise-seeds" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --noise-seeds".to_string())?;
                opts.noise_seeds = parse_seeds_arg(&raw)?;
            }
            "--grid-size" => opts.grid_size = parse_usize_arg("--grid-size", iter.next())?,
            "--mf-points" => opts.mf_points = parse_usize_arg("--mf-points", iter.next())?,
            "--out-dir" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --out-dir".to_string())?;
                opts.out_dir = PathBuf::from(raw);
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }

    if opts.unseen_tracks == 0 {
        return Err("--unseen-tracks must be at least 1".to_string());
    }
    if opts.max_turns == 0 {
        return Err("--max-turns must be at least 1".to_string());
    }
    if opts.grid_size < 2 {
        return Err("--grid-size must be at least 2".to_string());
    }
    if opts.mf_points < 2 {
        return Err("--mf-points must be at least 2".to_string());
    }
    Ok(opts)
}

fn load_weights(opts: &CliOptions) -> Result<ExperimentWeights, String> {
    if opts.anfis_checkpoint.is_some()
        || !opts.mlp_checkpoints.is_empty()
        || opts.vector_params.is_some()
    {
        let anfis_path = opts
            .anfis_checkpoint
            .clone()
            .unwrap_or_else(|| opts.weights_dir.join("ga-anfis").join("best.json"));
        let vector_path = opts
            .vector_params
            .clone()
            .unwrap_or_else(|| opts.weights_dir.join("vector_params.json"));
        ExperimentWeights::load_from_files(anfis_path, &opts.mlp_checkpoints, vector_path)
            .map_err(|e| e.to_string())
    } else {
        ExperimentWeights::load_from_dir(&opts.weights_dir).map_err(|e| e.to_string())
    }
}

fn print_unseen_row(s: &UnseenModelSummary) {
    let turns = s
        .completed_turns
        .map_or_else(|| "N/A".to_string(), |t| t.format_pm(2));
    println!(
        "  {:<20} completion={:>5.1}% ({}/{})  turns={}  fitness={}",
        s.model_name,
        s.completion_rate * 100.0,
        s.completed_tracks,
        s.tracks_total,
        turns,
        s.fitness_score.format_pm(2)
    );
}

fn run_cli() -> Result<(), String> {
    let opts = parse_args(env::args().skip(1))?;
    if opts.help {
        print_usage();
        return Ok(());
    }

    let weights = load_weights(&opts)?;
    let config = ExperimentSuiteConfig {
        unseen_tracks: opts.unseen_tracks,
        max_turns: opts.max_turns,
        noise_levels: DEFAULT_NOISE_LEVELS.to_vec(),
        noise_seeds: opts.noise_seeds,
        surface_grid_steps: opts.grid_size,
        mf_sample_points: opts.mf_points,
    };

    let report = run_experiment_suite(&weights, &config, &opts.out_dir).map_err(|e| e.to_string())?;

    println!("=== Unseen Tracks ({}) ===", report.unseen.tracks_total);
    print_unseen_row(&report.unseen.anfis);
    print_unseen_row(&report.unseen.vector_heuristic);
    for (_, s) in &report.unseen.mlp_per_seed {
        print_unseen_row(s);
    }

    println!("\n=== Gaussian Sensor Noise (mean ± std) ===");
    for row in &report.noise.results {
        let turns = row
            .completed_turns
            .map_or_else(|| "N/A".to_string(), |t| t.format_pm(2));
        println!(
            "  {:<18} noise={:>4.0}% (n={:<2})  completion={}  turns={}  fitness={}",
            row.model_name,
            row.noise_level * 100.0,
            row.seed_count,
            row.completion_rate.format_pm(3),
            turns,
            row.fitness_score.format_pm(2)
        );
    }

    println!("\n=== 2v2 Swapped-Start Family Win-Rate Matrix ===");
    for fam in report.matrix.family_summary() {
        println!(
            "  {:<18} vs {:<18} win_rate={}  points_rate={}",
            fam.row_family,
            fam.col_family,
            fam.win_rate.format_pm(3),
            fam.points_rate.format_pm(3)
        );
    }

    println!(
        "\nExported reports, {} surface CSV slices, and {} to {}",
        report.csv_manifest.surface_paths.len(),
        report.csv_manifest.membership_functions_path.display(),
        opts.out_dir.display()
    );
    Ok(())
}

fn main() {
    if let Err(err) = run_cli() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
