use std::fmt::Write as _;
use std::path::Path;

use controller::Controller;
use ga::{evaluate_2v2_match, OpponentKind, Stage2Config};
use sim::Track;

use crate::csv_export::write_csv_file;
use crate::loader::{ExperimentError, ExperimentWeights};
use crate::stats::MeanStd;

/// Contestant entry in a swapped-start 2v2 head-to-head tournament.
pub struct MatrixContestant<'a> {
    pub name: String,
    pub family: String,
    pub controller: &'a (dyn Controller + Sync),
}

/// Metadata identifying a contestant row/column in [`WinRateMatrix`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContestantMeta {
    pub name: String,
    pub family: String,
}

/// Pairwise 2v2 head-to-head statistics for `row_model` (Team 0) vs `col_model` (Team 1)
/// across both unswapped and swapped starting positions on every track.
#[derive(Debug, Clone, PartialEq)]
pub struct PairwiseRecord {
    pub row_model: String,
    pub col_model: String,
    pub matches: usize,
    pub wins: usize,
    pub draws: usize,
    pub losses: usize,
    pub win_rate: f64,
    pub points_rate: f64,
    pub mean_net_progress_lead: f64,
}

/// Aggregated family-level head-to-head summary (e.g. `ga-anfis` vs `ga-mlp` across seeds).
#[derive(Debug, Clone, PartialEq)]
pub struct FamilyPairwiseSummary {
    pub row_family: String,
    pub col_family: String,
    pub pair_count: usize,
    pub win_rate: MeanStd,
    pub points_rate: MeanStd,
}

/// Complete pairwise 2v2 head-to-head win-rate matrix across GA-ANFIS, tuned vector heuristic,
/// and multi-seed GA-MLP models.
#[derive(Debug, Clone, PartialEq)]
pub struct WinRateMatrix {
    pub contestants: Vec<ContestantMeta>,
    pub cells: Vec<Vec<Option<PairwiseRecord>>>,
}

impl WinRateMatrix {
    /// Aggregates pairwise records by model family (`ga-anfis`, `vector-heuristic`, `ga-mlp`),
    /// computing `mean ± std` across multi-seed entries.
    pub fn family_summary(&self) -> Vec<FamilyPairwiseSummary> {
        let mut families: Vec<String> = Vec::new();
        for c in &self.contestants {
            if !families.contains(&c.family) {
                families.push(c.family.clone());
            }
        }

        let mut out = Vec::new();
        for row_fam in &families {
            for col_fam in &families {
                if row_fam == col_fam {
                    continue;
                }
                let mut win_rates = Vec::new();
                let mut points_rates = Vec::new();
                for (i, ci) in self.contestants.iter().enumerate() {
                    if &ci.family != row_fam {
                        continue;
                    }
                    for (j, cj) in self.contestants.iter().enumerate() {
                        if &cj.family != col_fam {
                            continue;
                        }
                        if let Some(rec) = &self.cells[i][j] {
                            win_rates.push(rec.win_rate);
                            points_rates.push(rec.points_rate);
                        }
                    }
                }
                if let (Some(wr), Some(pr)) = (
                    MeanStd::from_samples(&win_rates),
                    MeanStd::from_samples(&points_rates),
                ) {
                    out.push(FamilyPairwiseSummary {
                        row_family: row_fam.clone(),
                        col_family: col_fam.clone(),
                        pair_count: win_rates.len(),
                        win_rate: wr,
                        points_rate: pr,
                    });
                }
            }
        }
        out
    }

    /// Serializes every off-diagonal pairwise matchup as a long-form CSV table.
    pub fn to_csv_string(&self) -> String {
        let mut out = String::with_capacity(1024);
        out.push_str(
            "row_model,col_model,matches,wins,draws,losses,win_rate,points_rate,mean_net_progress_lead\n",
        );
        for row in &self.cells {
            for rec in row.iter().flatten() {
                let _ = writeln!(
                    out,
                    "{},{},{},{},{},{},{:.6},{:.6},{:.6}",
                    rec.row_model,
                    rec.col_model,
                    rec.matches,
                    rec.wins,
                    rec.draws,
                    rec.losses,
                    rec.win_rate,
                    rec.points_rate,
                    rec.mean_net_progress_lead
                );
            }
        }
        out
    }

    /// Serializes the square win-rate matrix (`win_rate` in `[0, 1]`, `-` on diagonal) as CSV.
    pub fn to_square_csv_string(&self) -> String {
        let mut out = String::with_capacity(512);
        out.push_str("model");
        for c in &self.contestants {
            out.push(',');
            out.push_str(&c.name);
        }
        out.push('\n');
        for (i, c) in self.contestants.iter().enumerate() {
            out.push_str(&c.name);
            for cell in &self.cells[i] {
                out.push(',');
                match cell {
                    Some(rec) => {
                        let _ = write!(out, "{:.6}", rec.win_rate);
                    }
                    None => out.push('-'),
                }
            }
            out.push('\n');
        }
        out
    }

    pub fn write_csv(&self, path: impl AsRef<Path>) -> Result<(), ExperimentError> {
        write_csv_file(path, &self.to_csv_string())
    }

    pub fn write_square_csv(&self, path: impl AsRef<Path>) -> Result<(), ExperimentError> {
        write_csv_file(path, &self.to_square_csv_string())
    }
}

/// Runs a swapped-start 2v2 tournament across arbitrary [`MatrixContestant`] entries on `tracks`.
pub fn evaluate_pairwise_2v2_matrix(
    contestants: &[MatrixContestant<'_>],
    tracks: &[Track],
    config: &Stage2Config,
) -> WinRateMatrix {
    let metas: Vec<ContestantMeta> = contestants
        .iter()
        .map(|c| ContestantMeta {
            name: c.name.clone(),
            family: c.family.clone(),
        })
        .collect();

    let n = contestants.len();
    let mut cells = vec![vec![None; n]; n];

    for i in 0..n {
        for j in 0..n {
            if i == j {
                continue;
            }
            let row = &contestants[i];
            let col = &contestants[j];
            let mut wins = 0usize;
            let mut draws = 0usize;
            let mut losses = 0usize;
            let mut lead_sum = 0.0_f64;

            for (track_idx, track) in tracks.iter().enumerate() {
                for swapped in [false, true] {
                    let res = evaluate_2v2_match(
                        track,
                        swapped,
                        row.controller,
                        row.controller,
                        col.controller,
                        col.controller,
                        OpponentKind::TunedVectorBaseline,
                        track_idx,
                        config,
                    );
                    match res.winner {
                        Some(0) => wins += 1,
                        None => draws += 1,
                        Some(_) => losses += 1,
                    }
                    lead_sum += res.net_progress_lead;
                }
            }

            let matches = wins + draws + losses;
            let (win_rate, points_rate, mean_net_progress_lead) = if matches == 0 {
                (0.0, 0.0, 0.0)
            } else {
                let m = matches as f64;
                (
                    (wins as f64) / m,
                    ((wins as f64) + 0.5 * (draws as f64)) / m,
                    lead_sum / m,
                )
            };

            cells[i][j] = Some(PairwiseRecord {
                row_model: row.name.clone(),
                col_model: col.name.clone(),
                matches,
                wins,
                draws,
                losses,
                win_rate,
                points_rate,
                mean_net_progress_lead,
            });
        }
    }

    WinRateMatrix {
        contestants: metas,
        cells,
    }
}

/// Evaluates the swapped-start 2v2 head-to-head win-rate matrix across GA-ANFIS,
/// tuned vector heuristic, and all loaded GA-MLP seeds on `tracks`.
pub fn evaluate_win_rate_matrix(
    weights: &ExperimentWeights,
    tracks: &[Track],
    config: &Stage2Config,
) -> WinRateMatrix {
    let vector_ctrl = weights.vector_controller();
    let mut contestants = Vec::with_capacity(2 + weights.mlp_runs.len());
    contestants.push(MatrixContestant {
        name: "ga-anfis".to_string(),
        family: "ga-anfis".to_string(),
        controller: &weights.anfis,
    });
    contestants.push(MatrixContestant {
        name: "vector-heuristic".to_string(),
        family: "vector-heuristic".to_string(),
        controller: &vector_ctrl,
    });
    for run in &weights.mlp_runs {
        contestants.push(MatrixContestant {
            name: format!("ga-mlp-seed-{}", run.seed),
            family: "ga-mlp".to_string(),
            controller: &run.controller,
        });
    }

    evaluate_pairwise_2v2_matrix(&contestants, tracks, config)
}
