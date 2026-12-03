use std::env;
use std::path::PathBuf;
use std::process;

use export::{
    default_trained_weights, load_checkpoint_json, load_value_checkpoint_json,
    write_submission_with_options, BundleOptions,
};

struct CliOptions {
    checkpoint: Option<PathBuf>,
    value_checkpoint: Option<PathBuf>,
    out: PathBuf,
    allow_1v1_boost: bool,
    allow_1v1_shield: bool,
    use_rhea: bool,
    rhea_budget_ms: u64,
    help: bool,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            checkpoint: None,
            value_checkpoint: None,
            out: PathBuf::from("submission.rs"),
            allow_1v1_boost: false,
            allow_1v1_shield: false,
            use_rhea: false,
            rhea_budget_ms: 50,
            help: false,
        }
    }
}

fn print_usage() {
    println!(
        "GA-ANFIS Single-File CodinGame Submission Bundler\n\
         \n\
         USAGE:\n\
         \texport [OPTIONS]\n\
         \n\
         OPTIONS:\n\
         \t--checkpoint <PATH>        Load GA-ANFIS WeightCheckpoint JSON (defaults to built-in weights)\n\
         \t--value-checkpoint <PATH>  Load Stage B rhea-value-anfis JSON (defaults to built-in prior)\n\
         \t--out <PATH>               Output standalone .rs path (default: submission.rs)\n\
         \t--1v1-boost                Allow BOOST output in 1v1 mode (Wood 1 / Bronze / Silver)\n\
         \t--1v1-shield               Allow SHIELD output in 1v1 mode (Silver league)\n\
         \t--rhea                     Enable Stage B 5-step RHEA planner + Legend 2v2 physics (max_thrust=200)\n\
         \t--rhea-ms <N>              Anytime RHEA search budget per turn in ms (default: 50)\n\
         \t-h, --help                 Show this help message"
    );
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
            "--checkpoint" => {
                let path = iter
                    .next()
                    .ok_or_else(|| "missing value for --checkpoint".to_string())?;
                opts.checkpoint = Some(PathBuf::from(path));
            }
            "--value-checkpoint" => {
                let path = iter
                    .next()
                    .ok_or_else(|| "missing value for --value-checkpoint".to_string())?;
                opts.value_checkpoint = Some(PathBuf::from(path));
            }
            "--out" => {
                let path = iter
                    .next()
                    .ok_or_else(|| "missing value for --out".to_string())?;
                opts.out = PathBuf::from(path);
            }
            "--1v1-boost" => {
                opts.allow_1v1_boost = true;
            }
            "--1v1-shield" => {
                opts.allow_1v1_shield = true;
            }
            "--rhea" => {
                opts.use_rhea = true;
            }
            "--rhea-ms" => {
                let raw = iter
                    .next()
                    .ok_or_else(|| "missing value for --rhea-ms".to_string())?;
                opts.rhea_budget_ms = raw
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --rhea-ms '{raw}'"))?;
            }
            other => return Err(format!("unknown argument '{other}'")),
        }
    }
    Ok(opts)
}

fn run() -> Result<(), String> {
    let opts = parse_args(env::args().skip(1))?;
    if opts.help {
        print_usage();
        return Ok(());
    }

    let mut weights = match &opts.checkpoint {
        Some(path) => load_checkpoint_json(path).map_err(|e| e.to_string())?,
        None => default_trained_weights(),
    };
    if let Some(val_path) = &opts.value_checkpoint {
        let vg = load_value_checkpoint_json(val_path).map_err(|e| e.to_string())?;
        weights = weights.with_value_genes(vg).map_err(|e| e.to_string())?;
    }
    let chars = write_submission_with_options(
        &weights,
        &opts.out,
        BundleOptions {
            allow_1v1_boost: opts.allow_1v1_boost,
            allow_1v1_shield: opts.allow_1v1_shield,
            use_rhea: opts.use_rhea,
            rhea_budget_ms: opts.rhea_budget_ms,
        },
    )
    .map_err(|e| e.to_string())?;
    println!(
        "Wrote CodinGame submission ({chars} chars) to {}",
        opts.out.display()
    );
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
