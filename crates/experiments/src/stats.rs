/// Summary statistics (`mean`, population `std`, `min`, `max`, `count`) across repeated samples.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MeanStd {
    pub mean: f64,
    pub std: f64,
    pub min: f64,
    pub max: f64,
    pub count: usize,
}

impl MeanStd {
    /// Computes mean and population standard deviation over `samples`, returning `None` if empty
    /// or if any sample is non-finite.
    pub fn from_samples(samples: &[f64]) -> Option<Self> {
        if samples.is_empty() || samples.iter().any(|x| !x.is_finite()) {
            return None;
        }
        let n = samples.len() as f64;
        let mean = samples.iter().sum::<f64>() / n;
        let var = samples
            .iter()
            .map(|&x| {
                let d = x - mean;
                d * d
            })
            .sum::<f64>()
            / n;
        let min = samples.iter().copied().fold(f64::INFINITY, f64::min);
        let max = samples.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        Some(Self {
            mean,
            std: var.sqrt(),
            min,
            max,
            count: samples.len(),
        })
    }

    /// Formats as `"mean ± std"` with the given decimal precision.
    pub fn format_pm(&self, decimals: usize) -> String {
        format!(
            "{:.prec$} ± {:.prec$}",
            self.mean,
            self.std,
            prec = decimals
        )
    }
}
