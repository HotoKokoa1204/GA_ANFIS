use core::fmt;

/// Errors returned by ANFIS construction, gene decoding, repair, or inference.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AnfisError {
    InvalidMembershipFunction(&'static str),
    InvalidSpec(&'static str),
    InvalidConsequent(&'static str),
    GeneLengthMismatch { expected: usize, actual: usize },
    InputLengthMismatch { expected: usize, actual: usize },
    AxisOutOfRange { axis: usize, num_inputs: usize },
    NonFiniteValue,
}

impl fmt::Display for AnfisError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidMembershipFunction(msg) => write!(f, "invalid membership function: {msg}"),
            Self::InvalidSpec(msg) => write!(f, "invalid ANFIS spec: {msg}"),
            Self::InvalidConsequent(msg) => write!(f, "invalid consequent: {msg}"),
            Self::GeneLengthMismatch { expected, actual } => {
                write!(f, "gene length mismatch: expected {expected}, got {actual}")
            }
            Self::InputLengthMismatch { expected, actual } => {
                write!(f, "input length mismatch: expected {expected}, got {actual}")
            }
            Self::AxisOutOfRange { axis, num_inputs } => {
                write!(f, "axis {axis} out of range for {num_inputs} inputs")
            }
            Self::NonFiniteValue => write!(f, "non-finite value encountered"),
        }
    }
}

impl std::error::Error for AnfisError {}
