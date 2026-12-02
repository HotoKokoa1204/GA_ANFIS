use core::fmt::{self, Write as _};
use core::str::FromStr;
use std::fs;
use std::path::{Path, PathBuf};

use anfis::{MfKind, SugenoAnfis, MAX_INPUTS};
use controller::AnfisController;
use sim::{MAX_THRUST, MAX_TURN_DEG};

use crate::loader::ExperimentError;

/// Default grid resolution per axis for 2D control surface CSV slices (`41 x 41`).
pub const DEFAULT_SURFACE_GRID_STEPS: usize = 41;

/// Default sample count per axis for Ruspini membership function CSV curves.
pub const DEFAULT_MF_SAMPLE_POINTS: usize = 101;

/// Typed identifier for one of the four split low-dimensional Sugeno ANFIS modules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AnfisModuleKind {
    RacerSteering,
    RacerThrust,
    BlockerSteering,
    BlockerThrust,
}

impl AnfisModuleKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RacerSteering => "racer_steering",
            Self::RacerThrust => "racer_thrust",
            Self::BlockerSteering => "blocker_steering",
            Self::BlockerThrust => "blocker_thrust",
        }
    }

    pub const fn axis_names(self) -> &'static [&'static str] {
        match self {
            Self::RacerSteering => &[
                "theta_cp1_norm",
                "v_perp_norm",
                "theta_next_norm",
                "d_cp1_norm",
            ],
            Self::RacerThrust => &[
                "abs_theta_cp1_norm",
                "d_cp1_norm",
                "speed_norm",
                "abs_theta_next_norm",
            ],
            Self::BlockerSteering => &[
                "theta_int_norm",
                "v_perp_rel_norm",
                "theta_opp_cp_norm",
                "d_int_norm",
            ],
            Self::BlockerThrust => &["abs_theta_int_norm", "d_int_norm", "v_parallel_rel_norm"],
        }
    }

    pub fn resolve(self, anfis: &AnfisController) -> Result<&SugenoAnfis, ExperimentError> {
        match self {
            Self::RacerSteering => Ok(&anfis.racer.steering),
            Self::RacerThrust => Ok(&anfis.racer.thrust),
            Self::BlockerSteering => anfis
                .blocker
                .as_ref()
                .map(|b| &b.steering)
                .ok_or_else(|| ExperimentError::InvalidConfig("blocker ANFIS is missing".to_string())),
            Self::BlockerThrust => anfis
                .blocker
                .as_ref()
                .map(|b| &b.thrust)
                .ok_or_else(|| ExperimentError::InvalidConfig("blocker ANFIS is missing".to_string())),
        }
    }
}

impl fmt::Display for AnfisModuleKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AnfisModuleKind {
    type Err = ExperimentError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "racer_steering" | "racer-steering" => Ok(Self::RacerSteering),
            "racer_thrust" | "racer-thrust" => Ok(Self::RacerThrust),
            "blocker_steering" | "blocker-steering" => Ok(Self::BlockerSteering),
            "blocker_thrust" | "blocker-thrust" => Ok(Self::BlockerThrust),
            other => Err(ExperimentError::InvalidConfig(format!(
                "unknown ANFIS module '{other}'"
            ))),
        }
    }
}

/// Specification for sampling a 2D slice of a `<= 4`-input [`SugenoAnfis`] module.
#[derive(Debug, Clone, PartialEq)]
pub struct SurfaceSliceSpec {
    pub file_stem: String,
    pub module: AnfisModuleKind,
    pub axis_x: usize,
    pub axis_x_name: String,
    pub x_min: f64,
    pub x_max: f64,
    pub axis_y: usize,
    pub axis_y_name: String,
    pub y_min: f64,
    pub y_max: f64,
    pub fixed_inputs: Vec<f64>,
    pub output_min: f64,
    pub output_max: f64,
}

/// Paths of all CSV files produced by [`export_interpretability_csvs`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExportedCsvManifest {
    pub membership_functions_path: PathBuf,
    pub surface_paths: Vec<PathBuf>,
}

/// Renders a 2D grid slice of `anfis` as a headered CSV string (`grid_steps * grid_steps` rows).
pub fn render_surface_slice_csv(
    anfis: &SugenoAnfis,
    slice: &SurfaceSliceSpec,
    grid_steps: usize,
) -> Result<String, ExperimentError> {
    let d = anfis.spec().num_inputs();
    if grid_steps < 2 {
        return Err(ExperimentError::InvalidConfig(
            "surface grid_steps must be at least 2".to_string(),
        ));
    }
    if slice.axis_x >= d || slice.axis_y >= d || slice.axis_x == slice.axis_y {
        return Err(ExperimentError::InvalidConfig(format!(
            "invalid slice axes ({}, {}) for {}-input ANFIS",
            slice.axis_x, slice.axis_y, d
        )));
    }
    if slice.fixed_inputs.len() != d {
        return Err(ExperimentError::InvalidConfig(format!(
            "fixed_inputs length {} does not match ANFIS input count {d}",
            slice.fixed_inputs.len()
        )));
    }
    if !slice.x_min.is_finite()
        || !slice.x_max.is_finite()
        || !slice.y_min.is_finite()
        || !slice.y_max.is_finite()
        || slice.x_min > slice.x_max
        || slice.y_min > slice.y_max
    {
        return Err(ExperimentError::InvalidConfig(
            "surface slice bounds must be finite with min <= max".to_string(),
        ));
    }

    let mut out = String::with_capacity(grid_steps * grid_steps * 40 + 64);
    let _ = writeln!(
        out,
        "{},{},raw_output,clamped_output",
        slice.axis_x_name, slice.axis_y_name
    );

    let mut inputs = [0.0_f64; MAX_INPUTS];
    inputs[..d].copy_from_slice(&slice.fixed_inputs);
    let denom = (grid_steps - 1) as f64;

    for iy in 0..grid_steps {
        let fy = (iy as f64) / denom;
        let y = slice.y_min + (slice.y_max - slice.y_min) * fy;
        inputs[slice.axis_y] = y;
        for ix in 0..grid_steps {
            let fx = (ix as f64) / denom;
            let x = slice.x_min + (slice.x_max - slice.x_min) * fx;
            inputs[slice.axis_x] = x;

            let raw = anfis.try_evaluate(&inputs[..d])?;
            let clamped = raw.clamp(slice.output_min, slice.output_max);
            let _ = writeln!(out, "{x:.6},{y:.6},{raw:.6},{clamped:.6}");
        }
    }

    Ok(out)
}

/// Writes a single 2D ANFIS surface slice CSV file to `path`.
pub fn export_anfis_surface_slice_csv(
    anfis: &SugenoAnfis,
    slice: &SurfaceSliceSpec,
    grid_steps: usize,
    path: impl AsRef<Path>,
) -> Result<(), ExperimentError> {
    let csv = render_surface_slice_csv(anfis, slice, grid_steps)?;
    write_csv_file(path, &csv)
}

/// Renders all Ruspini membership function curves of a single [`SugenoAnfis`] module as CSV.
pub fn render_module_mfs_csv(
    module: AnfisModuleKind,
    axis_names: &[&str],
    anfis: &SugenoAnfis,
    mf_points: usize,
) -> Result<String, ExperimentError> {
    if mf_points < 2 {
        return Err(ExperimentError::InvalidConfig(
            "mf_points must be at least 2".to_string(),
        ));
    }
    let mut out = String::with_capacity(anfis.spec().num_inputs() * mf_points * 72 + 80);
    out.push_str("module,axis,axis_name,mf_kind,term_count,x,mu0,mu1,mu2,mu_sum\n");
    append_module_mf_rows(&mut out, module, axis_names, anfis, mf_points)?;
    Ok(out)
}

/// Renders all Ruspini membership function curves for every active module in [`AnfisController`].
pub fn render_anfis_mfs_csv(
    anfis: &AnfisController,
    mf_points: usize,
) -> Result<String, ExperimentError> {
    if mf_points < 2 {
        return Err(ExperimentError::InvalidConfig(
            "mf_points must be at least 2".to_string(),
        ));
    }
    let mut out = String::with_capacity(16 * mf_points * 72 + 80);
    out.push_str("module,axis,axis_name,mf_kind,term_count,x,mu0,mu1,mu2,mu_sum\n");

    let mut modules = vec![AnfisModuleKind::RacerSteering, AnfisModuleKind::RacerThrust];
    if anfis.blocker.is_some() {
        modules.push(AnfisModuleKind::BlockerSteering);
        modules.push(AnfisModuleKind::BlockerThrust);
    }

    for module_kind in modules {
        let module = module_kind.resolve(anfis)?;
        append_module_mf_rows(
            &mut out,
            module_kind,
            module_kind.axis_names(),
            module,
            mf_points,
        )?;
    }

    Ok(out)
}

/// Returns the standard 2D control surface slices covering Racer and (if present) Blocker modules.
pub fn standard_surface_slices(has_blocker: bool) -> Vec<SurfaceSliceSpec> {
    let steer_min = -MAX_TURN_DEG;
    let steer_max = MAX_TURN_DEG;
    let thrust_min = 0.0;
    let thrust_max = MAX_THRUST as f64;

    let mut slices = vec![
        SurfaceSliceSpec {
            file_stem: "racer_steering_theta_cp1_vs_v_perp".to_string(),
            module: AnfisModuleKind::RacerSteering,
            axis_x: 0,
            axis_x_name: "theta_cp1_norm".to_string(),
            x_min: -1.0,
            x_max: 1.0,
            axis_y: 1,
            axis_y_name: "v_perp_norm".to_string(),
            y_min: -1.0,
            y_max: 1.0,
            fixed_inputs: vec![0.0, 0.0, 0.0, 0.5],
            output_min: steer_min,
            output_max: steer_max,
        },
        SurfaceSliceSpec {
            file_stem: "racer_steering_theta_next_vs_d_cp1".to_string(),
            module: AnfisModuleKind::RacerSteering,
            axis_x: 2,
            axis_x_name: "theta_next_norm".to_string(),
            x_min: -1.0,
            x_max: 1.0,
            axis_y: 3,
            axis_y_name: "d_cp1_norm".to_string(),
            y_min: 0.0,
            y_max: 1.0,
            fixed_inputs: vec![0.0, 0.0, 0.0, 0.5],
            output_min: steer_min,
            output_max: steer_max,
        },
        SurfaceSliceSpec {
            file_stem: "racer_thrust_abs_theta_cp1_vs_d_cp1".to_string(),
            module: AnfisModuleKind::RacerThrust,
            axis_x: 0,
            axis_x_name: "abs_theta_cp1_norm".to_string(),
            x_min: 0.0,
            x_max: 1.0,
            axis_y: 1,
            axis_y_name: "d_cp1_norm".to_string(),
            y_min: 0.0,
            y_max: 1.0,
            fixed_inputs: vec![0.0, 0.5, 0.5, 0.0],
            output_min: thrust_min,
            output_max: thrust_max,
        },
        SurfaceSliceSpec {
            file_stem: "racer_thrust_d_cp1_vs_abs_theta_next".to_string(),
            module: AnfisModuleKind::RacerThrust,
            axis_x: 1,
            axis_x_name: "d_cp1_norm".to_string(),
            x_min: 0.0,
            x_max: 1.0,
            axis_y: 3,
            axis_y_name: "abs_theta_next_norm".to_string(),
            y_min: 0.0,
            y_max: 1.0,
            fixed_inputs: vec![0.0, 0.5, 0.75, 0.0],
            output_min: thrust_min,
            output_max: thrust_max,
        },
    ];

    if has_blocker {
        slices.extend([
            SurfaceSliceSpec {
                file_stem: "blocker_steering_theta_int_vs_v_perp_rel".to_string(),
                module: AnfisModuleKind::BlockerSteering,
                axis_x: 0,
                axis_x_name: "theta_int_norm".to_string(),
                x_min: -1.0,
                x_max: 1.0,
                axis_y: 1,
                axis_y_name: "v_perp_rel_norm".to_string(),
                y_min: -1.0,
                y_max: 1.0,
                fixed_inputs: vec![0.0, 0.0, 0.0, 0.5],
                output_min: steer_min,
                output_max: steer_max,
            },
            SurfaceSliceSpec {
                file_stem: "blocker_steering_theta_opp_cp_vs_d_int".to_string(),
                module: AnfisModuleKind::BlockerSteering,
                axis_x: 2,
                axis_x_name: "theta_opp_cp_norm".to_string(),
                x_min: -1.0,
                x_max: 1.0,
                axis_y: 3,
                axis_y_name: "d_int_norm".to_string(),
                y_min: 0.0,
                y_max: 1.0,
                fixed_inputs: vec![0.0, 0.0, 0.0, 0.5],
                output_min: steer_min,
                output_max: steer_max,
            },
            SurfaceSliceSpec {
                file_stem: "blocker_thrust_abs_theta_int_vs_d_int".to_string(),
                module: AnfisModuleKind::BlockerThrust,
                axis_x: 0,
                axis_x_name: "abs_theta_int_norm".to_string(),
                x_min: 0.0,
                x_max: 1.0,
                axis_y: 1,
                axis_y_name: "d_int_norm".to_string(),
                y_min: 0.0,
                y_max: 1.0,
                fixed_inputs: vec![0.0, 0.5, 0.0],
                output_min: thrust_min,
                output_max: thrust_max,
            },
            SurfaceSliceSpec {
                file_stem: "blocker_thrust_d_int_vs_v_parallel_rel".to_string(),
                module: AnfisModuleKind::BlockerThrust,
                axis_x: 1,
                axis_x_name: "d_int_norm".to_string(),
                x_min: 0.0,
                x_max: 1.0,
                axis_y: 2,
                axis_y_name: "v_parallel_rel_norm".to_string(),
                y_min: -1.0,
                y_max: 1.0,
                fixed_inputs: vec![0.0, 0.5, 0.0],
                output_min: thrust_min,
                output_max: thrust_max,
            },
        ]);
    }

    slices
}

/// Exports Ruspini membership functions (`membership_functions.csv`) and all standard 2D
/// control surface CSV slices (`surfaces/*.csv`) for `anfis` into `out_dir`.
pub fn export_interpretability_csvs(
    anfis: &AnfisController,
    out_dir: impl AsRef<Path>,
    grid_steps: usize,
    mf_points: usize,
) -> Result<ExportedCsvManifest, ExperimentError> {
    let out_dir = out_dir.as_ref();
    let mf_path = out_dir.join("membership_functions.csv");
    let mf_csv = render_anfis_mfs_csv(anfis, mf_points)?;
    write_csv_file(&mf_path, &mf_csv)?;

    let surfaces_dir = out_dir.join("surfaces");
    let slices = standard_surface_slices(anfis.blocker.is_some());
    let mut surface_paths = Vec::with_capacity(slices.len());

    for slice in &slices {
        let module = slice.module.resolve(anfis)?;
        let path = surfaces_dir.join(format!("{}.csv", slice.file_stem));
        export_anfis_surface_slice_csv(module, slice, grid_steps, &path)?;
        surface_paths.push(path);
    }

    Ok(ExportedCsvManifest {
        membership_functions_path: mf_path,
        surface_paths,
    })
}

fn append_module_mf_rows(
    out: &mut String,
    module: AnfisModuleKind,
    axis_names: &[&str],
    anfis: &SugenoAnfis,
    mf_points: usize,
) -> Result<(), ExperimentError> {
    let d = anfis.spec().num_inputs();
    if axis_names.len() != d {
        return Err(ExperimentError::InvalidConfig(format!(
            "axis_names length {} does not match ANFIS input count {d}",
            axis_names.len()
        )));
    }
    let module_name = module.as_str();
    let denom = (mf_points - 1) as f64;
    for (axis, (&mf, &axis_name)) in anfis
        .membership_functions()
        .iter()
        .zip(axis_names.iter())
        .enumerate()
    {
        let (kind_str, lo, hi) = match mf.kind() {
            MfKind::OddSymmetric3 => ("OddSymmetric3", -1.0, 1.0),
            MfKind::GeneralSigned3 => ("GeneralSigned3", -1.0, 1.0),
            MfKind::NonNegative3 => ("NonNegative3", 0.0, 1.0),
            MfKind::NonNegative2 => ("NonNegative2", 0.0, 1.0),
        };
        for i in 0..mf_points {
            let x = lo + (hi - lo) * (i as f64) / denom;
            let (mu, term_count) = anfis.evaluate_mf(axis, x)?;
            let mu_sum: f64 = mu[..term_count].iter().sum();
            let _ = writeln!(
                out,
                "{module_name},{axis},{axis_name},{kind_str},{term_count},{x:.6},{:.6},{:.6},{:.6},{mu_sum:.6}",
                mu[0], mu[1], mu[2]
            );
        }
    }
    Ok(())
}

pub(crate) fn write_csv_file(path: impl AsRef<Path>, content: &str) -> Result<(), ExperimentError> {
    let path = path.as_ref();
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    fs::write(path, content)?;
    Ok(())
}
