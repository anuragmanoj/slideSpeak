use crate::domain::{validate_cues, Cue, SlideSpeakError};
use crate::policy::Limits;

/// Parse a WebVTT timestamp (`MM:SS.mmm` or `HH:MM:SS.mmm`) into `u64` milliseconds.
pub fn parse_timestamp_ms(raw: &str) -> Result<u64, SlideSpeakError> {
    let trimmed = raw.trim();
    let (time_part, ms_part) = trimmed
        .split_once('.')
        .ok_or_else(|| SlideSpeakError::InvalidTranscript(format!("bad timestamp: '{raw}'")))?;
    if ms_part.len() != 3 || !ms_part.bytes().all(|b| b.is_ascii_digit()) {
        return Err(SlideSpeakError::InvalidTranscript(format!(
            "milliseconds must be 3 digits: '{raw}'"
        )));
    }
    let ms: u64 = ms_part
        .parse()
        .map_err(|_| SlideSpeakError::InvalidTranscript(format!("bad ms: '{raw}'")))?;

    let parts: Vec<&str> = time_part.split(':').collect();
    let (hours, minutes, seconds) = match parts.as_slice() {
        [mm, ss] => {
            let m = parse_two_digit_u64(mm, raw)?;
            let s = parse_two_digit_u64(ss, raw)?;
            if s >= 60 {
                return Err(SlideSpeakError::InvalidTranscript(format!(
                    "seconds out of range: '{raw}'"
                )));
            }
            (0u64, m, s)
        }
        [hh, mm, ss] => {
            if hh.len() < 2 || !hh.bytes().all(|b| b.is_ascii_digit()) {
                return Err(SlideSpeakError::InvalidTranscript(format!(
                    "bad hours: '{raw}'"
                )));
            }
            let h: u64 = hh
                .parse()
                .map_err(|_| SlideSpeakError::InvalidTranscript(format!("bad hours: '{raw}'")))?;
            let m = parse_two_digit_u64(mm, raw)?;
            let s = parse_two_digit_u64(ss, raw)?;
            if m >= 60 || s >= 60 {
                return Err(SlideSpeakError::InvalidTranscript(format!(
                    "minutes/seconds out of range: '{raw}'"
                )));
            }
            (h, m, s)
        }
        _ => {
            return Err(SlideSpeakError::InvalidTranscript(format!(
                "invalid timestamp format: '{raw}'"
            )))
        }
    };

    let total_secs = hours
        .checked_mul(3600)
        .and_then(|v| v.checked_add(minutes.checked_mul(60)?))
        .and_then(|v| v.checked_add(seconds))
        .ok_or(SlideSpeakError::ArithmeticOverflow("timestamp_seconds"))?;
    total_secs
        .checked_mul(1000)
        .and_then(|v| v.checked_add(ms))
        .ok_or(SlideSpeakError::ArithmeticOverflow("timestamp_ms"))
}

fn parse_two_digit_u64(part: &str, raw: &str) -> Result<u64, SlideSpeakError> {
    if part.len() != 2 || !part.bytes().all(|b| b.is_ascii_digit()) {
        return Err(SlideSpeakError::InvalidTranscript(format!(
            "expected two digits in timestamp: '{raw}'"
        )));
    }
    part.parse()
        .map_err(|_| SlideSpeakError::InvalidTranscript(format!("bad number: '{raw}'")))
}

/// Parse a WebVTT transcript while preserving raw cue text verbatim.
pub fn parse_webvtt(input: &str, limits: &Limits) -> Result<Vec<Cue>, SlideSpeakError> {
    limits.validate()?;
    if input.len() > limits.max_text_bytes {
        return Err(SlideSpeakError::LimitExceeded {
            kind: "transcript_bytes",
            limit: limits.max_text_bytes,
            actual: input.len(),
        });
    }
    let clean = input.strip_prefix('\u{FEFF}').unwrap_or(input);
    let normalized = clean.replace("\r\n", "\n").replace('\r', "\n");
    let mut blocks = normalized.split("\n\n");

    let header = blocks
        .next()
        .map(str::trim_start)
        .unwrap_or_default()
        .lines()
        .next()
        .unwrap_or_default();
    let valid_header =
        header == "WEBVTT" || header.starts_with("WEBVTT ") || header.starts_with("WEBVTT\t");
    if !valid_header {
        return Err(SlideSpeakError::InvalidTranscript(
            "missing WEBVTT header".to_string(),
        ));
    }

    let mut cues: Vec<Cue> = Vec::new();
    for raw_block in blocks {
        let lines: Vec<&str> = raw_block.lines().collect();
        if lines.iter().all(|l| l.trim().is_empty()) {
            continue;
        }
        let first_nonempty = lines.iter().position(|l| !l.trim().is_empty()).unwrap_or(0);
        let head = lines[first_nonempty].trim_start();
        if head.starts_with("NOTE") && (head.len() == 4 || head.as_bytes()[4].is_ascii_whitespace())
        {
            continue;
        }
        if head.starts_with("STYLE") || head.starts_with("REGION") {
            continue;
        }

        let timing_pos = if lines[first_nonempty].contains("-->") {
            first_nonempty
        } else if first_nonempty + 1 < lines.len() && lines[first_nonempty + 1].contains("-->") {
            first_nonempty + 1
        } else {
            return Err(SlideSpeakError::InvalidTranscript(format!(
                "block missing timing line: '{}'",
                lines[first_nonempty]
            )));
        };

        let (start_ms, end_ms) = parse_timing_line(lines[timing_pos])?;
        let text = lines[timing_pos + 1..].join("\n");
        if text.trim().is_empty() {
            return Err(SlideSpeakError::InvalidTranscript(format!(
                "empty cue text at {start_ms}..{end_ms}"
            )));
        }
        let index = cues.len();
        if index >= limits.max_cues {
            return Err(SlideSpeakError::LimitExceeded {
                kind: "cues",
                limit: limits.max_cues,
                actual: index + 1,
            });
        }
        cues.push(Cue {
            index,
            start_ms,
            end_ms,
            text,
            embedding: None,
        });
    }

    validate_cues(&cues, limits)?;
    Ok(cues)
}

fn parse_timing_line(line: &str) -> Result<(u64, u64), SlideSpeakError> {
    let (left, right) = line
        .split_once("-->")
        .ok_or_else(|| SlideSpeakError::InvalidTranscript(format!("bad timing line: '{line}'")))?;
    let start_ms = parse_timestamp_ms(left.trim())?;
    let end_tok = right
        .split_whitespace()
        .next()
        .ok_or_else(|| SlideSpeakError::InvalidTranscript(format!("missing end time: '{line}'")))?;
    let end_ms = parse_timestamp_ms(end_tok)?;
    Ok((start_ms, end_ms))
}

/// Parse plain-text transcript lines into sequential cues with fixed duration.
pub fn parse_plain_text(
    input: &str,
    default_duration_ms: u64,
    limits: &Limits,
) -> Result<Vec<Cue>, SlideSpeakError> {
    limits.validate()?;
    if default_duration_ms == 0 {
        return Err(SlideSpeakError::InvalidInput(
            "default_duration_ms must be positive".to_string(),
        ));
    }
    if input.len() > limits.max_text_bytes {
        return Err(SlideSpeakError::LimitExceeded {
            kind: "transcript_bytes",
            limit: limits.max_text_bytes,
            actual: input.len(),
        });
    }
    let clean = input.strip_prefix('\u{FEFF}').unwrap_or(input);
    let mut cues: Vec<Cue> = Vec::new();
    for line in clean.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let index = cues.len();
        if index >= limits.max_cues {
            return Err(SlideSpeakError::LimitExceeded {
                kind: "cues",
                limit: limits.max_cues,
                actual: index + 1,
            });
        }
        let start_ms = (index as u64)
            .checked_mul(default_duration_ms)
            .ok_or(SlideSpeakError::ArithmeticOverflow("plain_text_start_ms"))?;
        let end_ms = start_ms
            .checked_add(default_duration_ms)
            .ok_or(SlideSpeakError::ArithmeticOverflow("plain_text_end_ms"))?;
        cues.push(Cue {
            index,
            start_ms,
            end_ms,
            text: line.to_string(),
            embedding: None,
        });
    }
    validate_cues(&cues, limits)?;
    Ok(cues)
}
