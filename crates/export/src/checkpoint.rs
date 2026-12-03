use std::fs;
use std::path::Path;

use rhea::ValueAnfis;

use crate::weights::{ExportError, TrainedWeights};

/// Loads a `WeightCheckpoint` JSON file (compatible with `ga::WeightCheckpoint`) and validates
/// its GA-ANFIS `racer_genes` (`110`) and optional `blocker_genes` (`81`).
pub fn load_checkpoint_json(path: impl AsRef<Path>) -> Result<TrainedWeights, ExportError> {
    let text = fs::read_to_string(path)?;
    parse_checkpoint_json(&text)
}

/// Loads a Stage B `ValueAnfis` checkpoint JSON file (`rhea-value-anfis`) and validates its 82 genes.
pub fn load_value_checkpoint_json(path: impl AsRef<Path>) -> Result<Vec<f64>, ExportError> {
    let text = fs::read_to_string(path)?;
    parse_value_checkpoint_json(&text)
}

/// Parses a Stage B `ValueAnfis` checkpoint JSON string and validates its 82 finite genes.
pub fn parse_value_checkpoint_json(input: &str) -> Result<Vec<f64>, ExportError> {
    let mut parser = JsonParser::new(input);
    let genes = parser.parse_value_checkpoint()?;
    parser.skip_ws();
    if !parser.is_eof() {
        return Err(ExportError::InvalidCheckpoint(
            "unexpected trailing tokens after JSON object".to_string(),
        ));
    }
    let _ = ValueAnfis::from_genes(&genes)?;
    Ok(genes)
}

/// Parses a `WeightCheckpoint` JSON string in pure `std` and validates its GA-ANFIS gene slices.
pub fn parse_checkpoint_json(input: &str) -> Result<TrainedWeights, ExportError> {
    let mut parser = JsonParser::new(input);
    let parsed = parser.parse_checkpoint()?;
    parser.skip_ws();
    if !parser.is_eof() {
        return Err(ExportError::InvalidCheckpoint(
            "unexpected trailing tokens after JSON object".to_string(),
        ));
    }
    if parsed.model.is_empty() {
        return Err(ExportError::InvalidCheckpoint(
            "checkpoint 'model' must not be empty".to_string(),
        ));
    }
    if parsed.model != "ga-anfis" {
        return Err(ExportError::InvalidCheckpoint(format!(
            "expected 'ga-anfis' checkpoint model, got '{}'",
            parsed.model
        )));
    }
    if parsed.stage.is_empty() {
        return Err(ExportError::InvalidCheckpoint(
            "checkpoint 'stage' must not be empty".to_string(),
        ));
    }
    TrainedWeights::new(parsed.racer_genes, parsed.blocker_genes)
}

struct ParsedCheckpoint {
    model: String,
    stage: String,
    racer_genes: Vec<f64>,
    blocker_genes: Option<Vec<f64>>,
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

    fn expect_byte(&mut self, expected: u8) -> Result<(), ExportError> {
        self.skip_ws();
        match self.peek() {
            Some(b) if b == expected => {
                self.pos += 1;
                Ok(())
            }
            Some(b) => Err(ExportError::InvalidCheckpoint(format!(
                "expected '{}' at byte {}, found '{}'",
                expected as char, self.pos, b as char
            ))),
            None => Err(ExportError::InvalidCheckpoint(format!(
                "expected '{}', found EOF",
                expected as char
            ))),
        }
    }

    fn parse_string(&mut self) -> Result<String, ExportError> {
        self.expect_byte(b'"')?;
        let mut out = Vec::new();
        while let Some(b) = self.peek() {
            self.pos += 1;
            if b == b'"' {
                return String::from_utf8(out).map_err(|e| {
                    ExportError::InvalidCheckpoint(format!("invalid UTF-8 string: {e}"))
                });
            }
            if b == b'\\' {
                let esc = self.peek().ok_or_else(|| {
                    ExportError::InvalidCheckpoint("unterminated escape sequence".to_string())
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
                        return Err(ExportError::InvalidCheckpoint(format!(
                            "unsupported escape '\\{}'",
                            esc as char
                        )))
                    }
                }
            } else {
                out.push(b);
            }
        }
        Err(ExportError::InvalidCheckpoint(
            "unterminated string".to_string(),
        ))
    }

    fn parse_number_slice(&mut self) -> Result<&'a str, ExportError> {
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
            return Err(ExportError::InvalidCheckpoint(format!(
                "expected number at byte {}",
                self.pos
            )));
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|e| ExportError::InvalidCheckpoint(e.to_string()))
    }

    fn parse_u64(&mut self) -> Result<u64, ExportError> {
        let s = self.parse_number_slice()?;
        s.parse::<u64>()
            .map_err(|e| ExportError::InvalidCheckpoint(format!("invalid u64 '{s}': {e}")))
    }

    fn parse_f64(&mut self) -> Result<f64, ExportError> {
        let s = self.parse_number_slice()?;
        let val = s
            .parse::<f64>()
            .map_err(|e| ExportError::InvalidCheckpoint(format!("invalid f64 '{s}': {e}")))?;
        if !val.is_finite() {
            return Err(ExportError::InvalidCheckpoint(format!(
                "non-finite number '{s}'"
            )));
        }
        Ok(val)
    }

    fn parse_f64_array(&mut self) -> Result<Vec<f64>, ExportError> {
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
                    return Err(ExportError::InvalidCheckpoint(format!(
                        "expected ',' or ']' in array at byte {}",
                        self.pos
                    )))
                }
            }
        }
        Ok(out)
    }

    fn parse_opt_f64_array(&mut self) -> Result<Option<Vec<f64>>, ExportError> {
        self.skip_ws();
        if self.bytes[self.pos..].starts_with(b"null") {
            self.pos += 4;
            Ok(None)
        } else {
            Ok(Some(self.parse_f64_array()?))
        }
    }

    fn parse_checkpoint(&mut self) -> Result<ParsedCheckpoint, ExportError> {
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
                    "generation" => generation = Some(self.parse_u64()?),
                    "evaluations" => evaluations = Some(self.parse_u64()?),
                    "fitness" => fitness = Some(self.parse_f64()?),
                    "racer_genes" => racer_genes = Some(self.parse_f64_array()?),
                    "blocker_genes" => blocker_genes = Some(self.parse_opt_f64_array()?),
                    other => {
                        return Err(ExportError::InvalidCheckpoint(format!(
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
                        return Err(ExportError::InvalidCheckpoint(format!(
                            "expected ',' or '}}' at byte {}",
                            self.pos
                        )))
                    }
                }
            }
        } else {
            self.pos += 1;
        }

        let _ = (
            seed.ok_or_else(|| ExportError::InvalidCheckpoint("missing 'seed'".to_string()))?,
            generation
                .ok_or_else(|| ExportError::InvalidCheckpoint("missing 'generation'".to_string()))?,
            evaluations.ok_or_else(|| {
                ExportError::InvalidCheckpoint("missing 'evaluations'".to_string())
            })?,
            fitness
                .ok_or_else(|| ExportError::InvalidCheckpoint("missing 'fitness'".to_string()))?,
        );

        Ok(ParsedCheckpoint {
            model: model
                .ok_or_else(|| ExportError::InvalidCheckpoint("missing 'model'".to_string()))?,
            stage: stage
                .ok_or_else(|| ExportError::InvalidCheckpoint("missing 'stage'".to_string()))?,
            racer_genes: racer_genes.ok_or_else(|| {
                ExportError::InvalidCheckpoint("missing 'racer_genes'".to_string())
            })?,
            blocker_genes: blocker_genes.unwrap_or(None),
        })
    }

    fn parse_value_checkpoint(&mut self) -> Result<Vec<f64>, ExportError> {
        self.expect_byte(b'{')?;
        let mut model = None;
        let mut value_genes = None;
        self.skip_ws();
        if self.peek() != Some(b'}') {
            loop {
                let key = self.parse_string()?;
                self.expect_byte(b':')?;
                match key.as_str() {
                    "model" => model = Some(self.parse_string()?),
                    "seed" | "evaluations" => {
                        let _ = self.parse_u64()?;
                    }
                    "fitness" => {
                        let _ = self.parse_f64()?;
                    }
                    "value_genes" => value_genes = Some(self.parse_f64_array()?),
                    other => {
                        return Err(ExportError::InvalidCheckpoint(format!(
                            "unknown value checkpoint field '{other}'"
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
                        return Err(ExportError::InvalidCheckpoint(format!(
                            "expected ',' or '}}' at byte {}",
                            self.pos
                        )))
                    }
                }
            }
        } else {
            self.pos += 1;
        }
        let model =
            model.ok_or_else(|| ExportError::InvalidCheckpoint("missing 'model'".to_string()))?;
        if model != "rhea-value-anfis" {
            return Err(ExportError::InvalidCheckpoint(format!(
                "expected 'rhea-value-anfis' checkpoint model, got '{model}'"
            )));
        }
        value_genes
            .ok_or_else(|| ExportError::InvalidCheckpoint("missing 'value_genes'".to_string()))
    }
}
