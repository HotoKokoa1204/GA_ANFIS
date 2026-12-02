use std::env;
use std::path::PathBuf;
use std::process;

use export::{
    default_trained_weights, load_checkpoint_json, write_submission_with_options, BundleOptions,
};

struct CliOptions {
    checkpoint: Option<PathBuf>,
    out: PathBuf,
    allow_1v1_boost: bool,
    allow_1v1_shield: bool,
    help: bool,
}

impl Default for CliOptions {
    fn default() -> Self {
        Self {
            checkpoint: None,
            out: PathBuf::from("submission.rs"),
            allow_1v1_boost: false,
            allow_1v1_shield: false,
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
         \t--checkpoint <PATH>  Load GA-ANFIS WeightCheckpoint JSON (defaults to built-in weights)\n\
         \t--out <PATH>         Output standalone .rs path (default: submission.rs)\n\
         \t--1v1-boost          Allow BOOST output in 1v1 mode (Wood 1 / Bronze / Silver)\n\
         \t--1v1-shield         Allow SHIELD output in 1v1 mode (Silver league)\n\
         \t-h, --help           Show this help message"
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

    let weights = match &opts.checkpoint {
        Some(path) => load_checkpoint_json(path).map_err(|e| e.to_string())?,
        None => default_trained_weights(),
    };
    let chars = write_submission_with_options(
        &weights,
        &opts.out,
        BundleOptions {
            allow_1v1_boost: opts.allow_1v1_boost,
            allow_1v1_shield: opts.allow_1v1_shield,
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
