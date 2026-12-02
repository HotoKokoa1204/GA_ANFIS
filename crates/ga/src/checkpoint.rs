use std::fmt::{self, Write as _};
use std::fs;
use std::path::Path;

/// Errors returned when validating, serializing, or loading [`WeightCheckpoint`] files.
#[derive(Debug)]
pub enum CheckpointError {
    Io(std::io::Error),
    Parse(String),
    Validation(String),
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "checkpoint I/O error: {err}"),
            Self::Parse(msg) => write!(f, "checkpoint parse error: {msg}"),
            Self::Validation(msg) => write!(f, "checkpoint validation error: {msg}"),
        }
    }
}

impl std::error::Error for CheckpointError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            Self::Parse(_) | Self::Validation(_) => None,
        }
    }
}

impl From<std::io::Error> for CheckpointError {
    fn from(err: std::io::Error) -> Self {
        Self::Io(err)
    }
}

/// Serializable training checkpoint holding evolved Racer (and optional Blocker) genes in JSON.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightCheckpoint {
    pub model: String,
    pub stage: String,
    pub seed: u64,
    pub generation: usize,
    pub evaluations: usize,
    pub fitness: f64,
    pub racer_genes: Vec<f64>,
    pub blocker_genes: Option<Vec<f64>>,
}

impl WeightCheckpoint {
    pub fn validate(&self) -> Result<(), CheckpointError> {
        if self.model.is_empty() {
            return Err(CheckpointError::Validation(
                "model identifier must not be empty".to_string(),
            ));
        }
        if self.stage.is_empty() {
            return Err(CheckpointError::Validation(
                "stage identifier must not be empty".to_string(),
            ));
        }
        if !self.fitness.is_finite() {
            return Err(CheckpointError::Validation(
                "fitness must be finite".to_string(),
            ));
        }
        if self.racer_genes.is_empty() {
            return Err(CheckpointError::Validation(
                "racer_genes must not be empty".to_string(),
            ));
        }
        if self.racer_genes.iter().any(|g| !g.is_finite()) {
            return Err(CheckpointError::Validation(
                "racer_genes contains non-finite value".to_string(),
            ));
        }
        if let Some(blocker) = &self.blocker_genes {
            if blocker.is_empty() {
                return Err(CheckpointError::Validation(
                    "blocker_genes must not be empty when present".to_string(),
                ));
            }
            if blocker.iter().any(|g| !g.is_finite()) {
                return Err(CheckpointError::Validation(
                    "blocker_genes contains non-finite value".to_string(),
                ));
            }
        }
        Ok(())
    }

    pub fn to_json_string(&self) -> Result<String, CheckpointError> {
        self.validate()?;
        let mut out = String::with_capacity(self.racer_genes.len() * 24 + 256);
        out.push_str("{\n");
        write_kv_str(&mut out, "model", &self.model, true);
        write_kv_str(&mut out, "stage", &self.stage, true);
        let _ = writeln!(out, "  \"seed\": {},", self.seed);
        let _ = writeln!(out, "  \"generation\": {},", self.generation);
        let _ = writeln!(out, "  \"evaluations\": {},", self.evaluations);
        let _ = writeln!(out, "  \"fitness\": {:?},", self.fitness);
        out.push_str("  \"racer_genes\": ");
        write_f64_array(&mut out, &self.racer_genes);
        out.push_str(",\n");
        out.push_str("  \"blocker_genes\": ");
        match &self.blocker_genes {
            Some(genes) => write_f64_array(&mut out, genes),
            None => out.push_str("null"),
        }
        out.push_str("\n}\n");
        Ok(out)
    }

    pub fn from_json_str(s: &str) -> Result<Self, CheckpointError> {
        let mut parser = JsonParser::new(s);
        let checkpoint = parser.parse_checkpoint()?;
        parser.skip_ws();
        if !parser.is_eof() {
            return Err(CheckpointError::Parse(
                "unexpected trailing tokens after JSON object".to_string(),
            ));
        }
        checkpoint.validate()?;
        Ok(checkpoint)
    }

    pub fn save_to_path(&self, path: impl AsRef<Path>) -> Result<(), CheckpointError> {
        let json = self.to_json_string()?;
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        fs::write(path, json)?;
        Ok(())
    }

    pub fn load_from_path(path: impl AsRef<Path>) -> Result<Self, CheckpointError> {
        let text = fs::read_to_string(path)?;
        Self::from_json_str(&text)
    }
}

fn write_kv_str(out: &mut String, key: &str, value: &str, comma: bool) {
    out.push_str("  \"");
    push_escaped(out, key);
    out.push_str("\": \"");
    push_escaped(out, value);
    out.push('"');
    if comma {
        out.push(',');
    }
    out.push('\n');
}

fn push_escaped(out: &mut String, s: &str) {
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c.is_control() => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
}

fn write_f64_array(out: &mut String, values: &[f64]) {
    out.push('[');
    for (i, &val) in values.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        let _ = write!(out, "{val:?}");
    }
    out.push(']');
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn skip_ws(&mut self) {
        while let Some(b) = self.peek() {
            if matches!(b, b' ' | b'\n' | b'\r' | b'\t') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn expect_byte(&mut self, expected: u8) -> Result<(), CheckpointError> {
        self.skip_ws();
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(b) => Err(CheckpointError::Parse(format!(
                "expected '{}' at byte {}, found '{}'",
                expected as char, self.pos, b as char
            ))),
            None => Err(CheckpointError::Parse(format!(
                "expected '{}', found EOF",
                expected as char
            ))),
        }
    }

    fn parse_string(&mut self) -> Result<String, CheckpointError> {
        self.expect_byte(b'"')?;
        let mut out = Vec::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            if b == b'"' {
                return String::from_utf8(out)
                    .map_err(|e| CheckpointError::Parse(format!("invalid UTF-8 string: {e}")));
            }
            if b == b'\\' {
                let esc = self.peek().ok_or_else(|| {
                    CheckpointError::Parse("unterminated escape sequence".to_string())
                })?;
                self.pos += 1;
                match esc {
                    b'"' => out.push(b'"'),
                    b'\\' => out.push(b'\\'),
                    b'/' => out.push(b'/'),
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    _ => {
                        return Err(CheckpointError::Parse(format!(
                            "unsupported escape '\\{}'",
                            esc as char
                        )))
                    }
                }
            } else {
                out.push(b);
            }
        }
        Err(CheckpointError::Parse("unterminated string".to_string()))
    }

    fn parse_number_slice(&mut self) -> Result<&'a str, CheckpointError> {
        self.skip_ws();
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(CheckpointError::Parse(format!(
                "expected number at byte {}",
                self.pos
            )));
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| CheckpointError::Parse(e.to_string()))
    }

    fn parse_u64(&mut self) -> Result<u64, CheckpointError> {
        let s = self.parse_number_slice()?;
        s.parse::<u64>()
            .map_err(|e| CheckpointError::Parse(format!("invalid u64 '{s}': {e}")))
    }

    fn parse_usize(&mut self) -> Result<usize, CheckpointError> {
        let s = self.parse_number_slice()?;
        s.parse::<usize>()
            .map_err(|e| CheckpointError::Parse(format!("invalid usize '{s}': {e}")))
    }

    fn parse_f64(&mut self) -> Result<f64, CheckpointError> {
        let s = self.parse_number_slice()?;
        s.parse::<f64>()
            .map_err(|e| CheckpointError::Parse(format!("invalid f64 '{s}': {e}")))
    }

    fn parse_f64_array(&mut self) -> Result<Vec<f64>, CheckpointError> {
        self.expect_byte(b'[')?;
        self.skip_ws();
        let mut out = Vec::new();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(out);
        }
        loop {
            out.push(self.parse_f64()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    return Err(CheckpointError::Parse(format!(
                        "expected ',' or ']' in array at byte {}",
                        self.pos
                    )))
                }
            }
        }
        Ok(out)
    }

    fn parse_opt_f64_array(&mut self) -> Result<Option<Vec<f64>>, CheckpointError> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(None)
        } else {
            Ok(Some(self.parse_f64_array()?))
        }
    }

    fn parse_checkpoint(&mut self) -> Result<WeightCheckpoint, CheckpointError> {
        self.expect_byte(b'{')?;
        let mut model = None;
        let mut stage = None;
        let mut seed = None;
        let mut generation = None;
        let mut evaluations = None;
        let mut fitness = None;
        let mut racer_genes = None;
        let mut blocker_genes: Option<Option<Vec<f64>>> = None;

        self.skip_ws();
        if self.peek() != Some(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect_byte(b':')?;
                match key.as_str() {
                    "model" => model = Some(self.parse_string()?),
                    "stage" => stage = Some(self.parse_string()?),
                    "seed" => seed = Some(self.parse_u64()?),
                    "generation" => generation = Some(self.parse_usize()?),
                    "evaluations" => evaluations = Some(self.parse_usize()?),
                    "fitness" => fitness = Some(self.parse_f64()?),
                    "racer_genes" => racer_genes = Some(self.parse_f64_array()?),
                    "blocker_genes" => blocker_genes = Some(self.parse_opt_f64_array()?),
                    other => {
                        return Err(CheckpointError::Parse(format!(
                            "unknown checkpoint field '{other}'"
                        )))
                    }
                }
                self.skip_ws();
                match self.peek() {
                    Some(b',') => self.pos += 1,
                    Some(b'}') => {
                        self.pos += 1;
                        break;
                    }
                    _ => {
                        return Err(CheckpointError::Parse(format!(
                            "expected ',' or '}}' at byte {}",
                            self.pos
                        )))
                    }
                }
            }
        } else {
            self.pos += 1;
        }

        Ok(WeightCheckpoint {
            model: model.ok_or_else(|| CheckpointError::Parse("missing 'model'".to_string()))?,
            stage: stage.ok_or_else(|| CheckpointError::Parse("missing 'stage'".to_string()))?,
            seed: seed.ok_or_else(|| CheckpointError::Parse("missing 'seed'".to_string()))?,
            generation: generation
                .ok_or_else(|| CheckpointError::Parse("missing 'generation'".to_string()))?,
            evaluations: evaluations
                .ok_or_else(|| CheckpointError::Parse("missing 'evaluations'".to_string()))?,
            fitness: fitness
                .ok_or_else(|| CheckpointError::Parse("missing 'fitness'".to_string()))?,
            racer_genes: racer_genes
                .ok_or_else(|| CheckpointError::Parse("missing 'racer_genes'".to_string()))?,
            blocker_genes: blocker_genes.unwrap_or(None),
        })
    }
}
