use std::collections::BTreeMap;

use crate::annotation::count_annotation_overflow;
use crate::domain::{
    validate_cues, validate_deck, AlignmentResult, Cue, Embedding, Note, Rect, Slide,
    SlideSpeakError,
};
use crate::pdf::PdfInspection;
use crate::policy::{Limits, Policy};

/// Current wire schema version.
pub const SCHEMA_VERSION: u64 = 1;

/// Bounded RFC 8259 JSON value with deterministic object key ordering.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            Self::Object(map) => Some(map),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(arr) => Some(arr),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        let n = self.as_f64()?;
        // u64::MAX as f64 rounds up to 2^64, so use strict `<` to avoid saturation.
        if n.is_finite() && n >= 0.0 && n.fract() == 0.0 && n < (u64::MAX as f64) {
            Some(n as u64)
        } else {
            None
        }
    }

    pub fn as_usize(&self) -> Option<usize> {
        self.as_u64().and_then(|v| usize::try_from(v).ok())
    }
}

struct Parser<'a> {
    bytes: &'a [u8],
    pos: usize,
    max_depth: usize,
}

impl<'a> Parser<'a> {
    fn new(input: &'a str, max_depth: usize) -> Self {
        Self {
            bytes: input.as_bytes(),
            pos: 0,
            max_depth,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next_byte(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn parse_value(&mut self, depth: usize) -> Result<JsonValue, SlideSpeakError> {
        if depth > self.max_depth {
            return Err(SlideSpeakError::LimitExceeded {
                kind: "json_depth",
                limit: self.max_depth,
                actual: depth,
            });
        }
        self.skip_ws();
        match self.peek() {
            Some(b'n') => self.parse_literal(b"null", JsonValue::Null),
            Some(b't') => self.parse_literal(b"true", JsonValue::Bool(true)),
            Some(b'f') => self.parse_literal(b"false", JsonValue::Bool(false)),
            Some(b'"') => Ok(JsonValue::String(self.parse_string()?)),
            Some(b'[') => self.parse_array(depth + 1),
            Some(b'{') => self.parse_object(depth + 1),
            Some(b'-' | b'0'..=b'9') => Ok(JsonValue::Number(self.parse_number()?)),
            Some(b) => Err(SlideSpeakError::InvalidJson(format!(
                "unexpected byte 0x{b:02x} at offset {}",
                self.pos
            ))),
            None => Err(SlideSpeakError::InvalidJson("unexpected EOF".to_string())),
        }
    }

    fn parse_literal(
        &mut self,
        expected: &[u8],
        val: JsonValue,
    ) -> Result<JsonValue, SlideSpeakError> {
        if self.bytes[self.pos..].starts_with(expected) {
            self.pos += expected.len();
            Ok(val)
        } else {
            Err(SlideSpeakError::InvalidJson(format!(
                "invalid literal at offset {}",
                self.pos
            )))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, SlideSpeakError> {
        if self.pos + 4 > self.bytes.len() {
            return Err(SlideSpeakError::InvalidJson(
                "truncated unicode escape".to_string(),
            ));
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| SlideSpeakError::InvalidJson("bad unicode escape".to_string()))?;
        self.pos += 4;
        u16::from_str_radix(s, 16)
            .map_err(|_| SlideSpeakError::InvalidJson("invalid hex escape".to_string()))
    }

    fn parse_string(&mut self) -> Result<String, SlideSpeakError> {
        if self.next_byte() != Some(b'"') {
            return Err(SlideSpeakError::InvalidJson("expected '\"'".to_string()));
        }
        let mut out = String::new();
        let mut chunk_start = self.pos;
        while let Some(b) = self.next_byte() {
            if b < 0x20 {
                return Err(SlideSpeakError::InvalidJson(
                    "unescaped control character in string".to_string(),
                ));
            }
            if b == b'"' {
                let tail = std::str::from_utf8(&self.bytes[chunk_start..self.pos - 1])
                    .map_err(|_| SlideSpeakError::InvalidJson("invalid UTF-8".to_string()))?;
                out.push_str(tail);
                return Ok(out);
            }
            if b == b'\\' {
                let prefix = std::str::from_utf8(&self.bytes[chunk_start..self.pos - 1])
                    .map_err(|_| SlideSpeakError::InvalidJson("invalid UTF-8".to_string()))?;
                out.push_str(prefix);
                let esc = self
                    .next_byte()
                    .ok_or_else(|| SlideSpeakError::InvalidJson("truncated escape".to_string()))?;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        let ch = if (0xD800..=0xDBFF).contains(&code) {
                            if !self.bytes[self.pos..].starts_with(b"\\u") {
                                return Err(SlideSpeakError::InvalidJson(
                                    "missing low surrogate".to_string(),
                                ));
                            }
                            self.pos += 2;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err(SlideSpeakError::InvalidJson(
                                    "invalid low surrogate".to_string(),
                                ));
                            }
                            let scalar = 0x10000
                                + (((code as u32) - 0xD800) << 10)
                                + ((low as u32) - 0xDC00);
                            char::from_u32(scalar).ok_or_else(|| {
                                SlideSpeakError::InvalidJson("invalid surrogate scalar".to_string())
                            })?
                        } else if (0xDC00..=0xDFFF).contains(&code) {
                            return Err(SlideSpeakError::InvalidJson(
                                "unexpected low surrogate".to_string(),
                            ));
                        } else {
                            char::from_u32(code as u32).ok_or_else(|| {
                                SlideSpeakError::InvalidJson("invalid unicode scalar".to_string())
                            })?
                        };
                        out.push(ch);
                    }
                    _ => {
                        return Err(SlideSpeakError::InvalidJson(
                            "invalid escape sequence".to_string(),
                        ))
                    }
                }
                chunk_start = self.pos;
            }
        }
        Err(SlideSpeakError::InvalidJson(
            "unterminated string literal".to_string(),
        ))
    }

    fn parse_number(&mut self) -> Result<f64, SlideSpeakError> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(SlideSpeakError::InvalidJson("invalid number".to_string())),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err(SlideSpeakError::InvalidJson(
                    "missing fractional digits".to_string(),
                ));
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err(SlideSpeakError::InvalidJson(
                    "missing exponent digits".to_string(),
                ));
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| SlideSpeakError::InvalidJson("invalid UTF-8 in number".to_string()))?;
        let val: f64 = raw
            .parse()
            .map_err(|_| SlideSpeakError::InvalidJson(format!("bad number: '{raw}'")))?;
        if !val.is_finite() {
            return Err(SlideSpeakError::NonFiniteValue("json_number"));
        }
        Ok(val)
    }

    fn parse_array(&mut self, depth: usize) -> Result<JsonValue, SlideSpeakError> {
        self.pos += 1;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonValue::Array(items));
        }
        loop {
            items.push(self.parse_value(depth)?);
            self.skip_ws();
            match self.next_byte() {
                Some(b',') => continue,
                Some(b']') => return Ok(JsonValue::Array(items)),
                _ => {
                    return Err(SlideSpeakError::InvalidJson(
                        "expected ',' or ']' in array".to_string(),
                    ))
                }
            }
        }
    }

    fn parse_object(&mut self, depth: usize) -> Result<JsonValue, SlideSpeakError> {
        self.pos += 1;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonValue::Object(map));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.next_byte() != Some(b':') {
                return Err(SlideSpeakError::InvalidJson(
                    "expected ':' after object key".to_string(),
                ));
            }
            let val = self.parse_value(depth)?;
            map.insert(key, val);
            self.skip_ws();
            match self.next_byte() {
                Some(b',') => continue,
                Some(b'}') => return Ok(JsonValue::Object(map)),
                _ => {
                    return Err(SlideSpeakError::InvalidJson(
                        "expected ',' or '}' in object".to_string(),
                    ))
                }
            }
        }
    }
}

/// Parse bounded strict RFC 8259 JSON text.
pub fn parse_json(
    input: &str,
    max_bytes: usize,
    max_depth: usize,
) -> Result<JsonValue, SlideSpeakError> {
    if input.len() > max_bytes {
        return Err(SlideSpeakError::LimitExceeded {
            kind: "json_bytes",
            limit: max_bytes,
            actual: input.len(),
        });
    }
    let mut parser = Parser::new(input, max_depth);
    let value = parser.parse_value(0)?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(SlideSpeakError::InvalidJson(format!(
            "trailing content at offset {}",
            parser.pos
        )));
    }
    Ok(value)
}

fn write_escaped_string(s: &str, out: &mut String) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{0008}' => out.push_str("\\b"),
            '\u{000C}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

fn format_value(val: &JsonValue, out: &mut String) -> Result<(), SlideSpeakError> {
    match val {
        JsonValue::Null => out.push_str("null"),
        JsonValue::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        JsonValue::Number(n) => {
            if !n.is_finite() {
                return Err(SlideSpeakError::NonFiniteValue("json_output"));
            }
            if *n == 0.0 {
                out.push('0');
            } else {
                out.push_str(&format!("{n}"));
            }
        }
        JsonValue::String(s) => write_escaped_string(s, out),
        JsonValue::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                format_value(item, out)?;
            }
            out.push(']');
        }
        JsonValue::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_escaped_string(k, out);
                out.push(':');
                format_value(v, out)?;
            }
            out.push('}');
        }
    }
    Ok(())
}

/// Serialize a `JsonValue` deterministically to compact RFC 8259 JSON.
pub fn format_json(value: &JsonValue) -> Result<String, SlideSpeakError> {
    let mut out = String::new();
    format_value(value, &mut out)?;
    Ok(out)
}

/// Decoded request payload for alignment, annotation, and validation commands.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignRequest {
    pub slides: Vec<Slide>,
    pub cues: Vec<Cue>,
    pub policy: Policy,
}

fn decode_embedding(val: &JsonValue) -> Result<Embedding, SlideSpeakError> {
    let obj = val
        .as_object()
        .ok_or_else(|| SlideSpeakError::InvalidJson("embedding must be an object".to_string()))?;
    let model_id = obj
        .get("model_id")
        .and_then(JsonValue::as_str)
        .ok_or_else(|| SlideSpeakError::InvalidJson("embedding missing model_id".to_string()))?
        .to_string();
    let arr = obj
        .get("values")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| SlideSpeakError::InvalidJson("embedding missing values".to_string()))?;
    let mut values = Vec::with_capacity(arr.len());
    for item in arr {
        values.push(item.as_f64().ok_or_else(|| {
            SlideSpeakError::InvalidJson("embedding value must be number".to_string())
        })?);
    }
    Ok(Embedding { model_id, values })
}

fn decode_rect(val: &JsonValue) -> Result<Rect, SlideSpeakError> {
    let obj = val
        .as_object()
        .ok_or_else(|| SlideSpeakError::InvalidJson("crop_box must be an object".to_string()))?;
    let get = |k: &str| {
        obj.get(k)
            .and_then(JsonValue::as_f64)
            .ok_or_else(|| SlideSpeakError::InvalidJson(format!("crop_box missing {k}")))
    };
    Ok(Rect {
        x: get("x")?,
        y: get("y")?,
        width: get("width")?,
        height: get("height")?,
    })
}

/// Decode a slide array from JSON.
pub fn decode_slides(val: &JsonValue, limits: &Limits) -> Result<Vec<Slide>, SlideSpeakError> {
    let arr = val
        .as_array()
        .ok_or_else(|| SlideSpeakError::InvalidJson("slides must be an array".to_string()))?;
    if arr.len() > limits.max_slides {
        return Err(SlideSpeakError::LimitExceeded {
            kind: "slides",
            limit: limits.max_slides,
            actual: arr.len(),
        });
    }
    let mut slides = Vec::with_capacity(arr.len());
    for (idx, item) in arr.iter().enumerate() {
        let obj = item
            .as_object()
            .ok_or_else(|| SlideSpeakError::InvalidJson("slide must be an object".to_string()))?;
        let page = match obj.get("page") {
            Some(v) => v
                .as_usize()
                .ok_or_else(|| SlideSpeakError::InvalidJson("invalid slide page".to_string()))?,
            None => idx,
        };
        let text = obj
            .get("text")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| SlideSpeakError::InvalidJson("slide missing text".to_string()))?
            .to_string();
        let width_pt = obj
            .get("width_pt")
            .and_then(JsonValue::as_f64)
            .unwrap_or(720.0);
        let height_pt = obj
            .get("height_pt")
            .and_then(JsonValue::as_f64)
            .unwrap_or(405.0);
        let rotation_deg = match obj.get("rotation_deg") {
            Some(v) => {
                let raw = v.as_u64().ok_or_else(|| {
                    SlideSpeakError::InvalidJson("invalid rotation_deg".to_string())
                })?;
                u16::try_from(raw).map_err(|_| SlideSpeakError::InvalidRotation {
                    page,
                    rotation: u16::MAX,
                })?
            }
            None => 0,
        };
        let crop_box = match obj.get("crop_box") {
            Some(JsonValue::Null) | None => None,
            Some(cb) => Some(decode_rect(cb)?),
        };
        let embedding = match obj.get("embedding") {
            Some(JsonValue::Null) | None => None,
            Some(e) => Some(decode_embedding(e)?),
        };
        slides.push(Slide {
            page,
            text,
            width_pt,
            height_pt,
            rotation_deg,
            crop_box,
            embedding,
        });
    }
    validate_deck(&slides, limits)?;
    Ok(slides)
}

/// Decode a policy object from JSON, filling defaults for omitted fields.
pub fn decode_policy(val: &JsonValue, limits: Limits) -> Result<Policy, SlideSpeakError> {
    let obj = val
        .as_object()
        .ok_or_else(|| SlideSpeakError::InvalidJson("policy must be an object".to_string()))?;
    let mut policy = Policy {
        limits,
        ..Policy::default()
    };
    if let Some(v) = obj.get("lambda_stay") {
        policy.lambda_stay = v.as_f64().ok_or_else(|| {
            SlideSpeakError::InvalidJson("lambda_stay must be number".to_string())
        })?;
    }
    if let Some(v) = obj.get("lambda_skip") {
        policy.lambda_skip = v.as_f64().ok_or_else(|| {
            SlideSpeakError::InvalidJson("lambda_skip must be number".to_string())
        })?;
    }
    if let Some(v) = obj.get("alpha") {
        policy.alpha = v
            .as_f64()
            .ok_or_else(|| SlideSpeakError::InvalidJson("alpha must be number".to_string()))?;
    }
    if let Some(v) = obj.get("min_similarity") {
        policy.min_similarity = v.as_f64().ok_or_else(|| {
            SlideSpeakError::InvalidJson("min_similarity must be number".to_string())
        })?;
    }
    if let Some(v) = obj.get("band_width") {
        policy.band_width = match v {
            JsonValue::Null => None,
            _ => Some(
                v.as_usize()
                    .ok_or_else(|| SlideSpeakError::InvalidBandWidth)?,
            ),
        };
    }
    policy.validate()?;
    Ok(policy)
}

/// Decode a versioned alignment request JSON document.
pub fn decode_align_request(
    val: &JsonValue,
    limits: &Limits,
) -> Result<AlignRequest, SlideSpeakError> {
    let obj = val
        .as_object()
        .ok_or_else(|| SlideSpeakError::InvalidJson("root must be an object".to_string()))?;
    if let Some(v) = obj.get("schema_version") {
        let ver = v
            .as_u64()
            .ok_or_else(|| SlideSpeakError::InvalidJson("invalid schema_version".to_string()))?;
        if ver != SCHEMA_VERSION {
            return Err(SlideSpeakError::InvalidInput(format!(
                "unsupported schema_version {ver}, expected {SCHEMA_VERSION}"
            )));
        }
    }
    let policy = match obj.get("policy") {
        Some(p) => decode_policy(p, *limits)?,
        None => Policy {
            limits: *limits,
            ..Policy::default()
        },
    };
    let slides_val = obj
        .get("slides")
        .ok_or_else(|| SlideSpeakError::InvalidJson("missing slides".to_string()))?;
    let slides = decode_slides(slides_val, &policy.limits)?;

    let cues_arr = obj
        .get("cues")
        .and_then(JsonValue::as_array)
        .ok_or_else(|| SlideSpeakError::InvalidJson("missing cues array".to_string()))?;
    if cues_arr.len() > policy.limits.max_cues {
        return Err(SlideSpeakError::LimitExceeded {
            kind: "cues",
            limit: policy.limits.max_cues,
            actual: cues_arr.len(),
        });
    }
    let mut cues = Vec::with_capacity(cues_arr.len());
    for (idx, item) in cues_arr.iter().enumerate() {
        let cobj = item
            .as_object()
            .ok_or_else(|| SlideSpeakError::InvalidJson("cue must be an object".to_string()))?;
        let index = match cobj.get("index") {
            Some(v) => v
                .as_usize()
                .ok_or_else(|| SlideSpeakError::InvalidJson("invalid cue index".to_string()))?,
            None => idx,
        };
        let start_ms = cobj
            .get("start_ms")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| SlideSpeakError::InvalidJson("cue missing start_ms".to_string()))?;
        let end_ms = cobj
            .get("end_ms")
            .and_then(JsonValue::as_u64)
            .ok_or_else(|| SlideSpeakError::InvalidJson("cue missing end_ms".to_string()))?;
        let text = cobj
            .get("text")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| SlideSpeakError::InvalidJson("cue missing text".to_string()))?
            .to_string();
        let embedding = match cobj.get("embedding") {
            Some(JsonValue::Null) | None => None,
            Some(e) => Some(decode_embedding(e)?),
        };
        cues.push(Cue {
            index,
            start_ms,
            end_ms,
            text,
            embedding,
        });
    }
    validate_cues(&cues, &policy.limits)?;
    Ok(AlignRequest {
        slides,
        cues,
        policy,
    })
}

fn alignment_to_json(result: &AlignmentResult, slide_count: usize) -> JsonValue {
    let mut map = BTreeMap::new();
    map.insert(
        "schema_version".to_string(),
        JsonValue::Number(SCHEMA_VERSION as f64),
    );
    map.insert(
        "slide_count".to_string(),
        JsonValue::Number(slide_count as f64),
    );
    map.insert(
        "cue_count".to_string(),
        JsonValue::Number(result.assignments.len() as f64),
    );
    map.insert(
        "total_cost".to_string(),
        JsonValue::Number(result.total_cost),
    );
    map.insert(
        "used_unrestricted_fallback".to_string(),
        JsonValue::Bool(result.used_unrestricted_fallback),
    );
    map.insert(
        "backward_navigation".to_string(),
        JsonValue::Bool(result.backward_navigation),
    );
    map.insert(
        "backward_cues".to_string(),
        JsonValue::Array(
            result
                .backward_cues
                .iter()
                .map(|&i| JsonValue::Number(i as f64))
                .collect(),
        ),
    );
    let assignments = result
        .assignments
        .iter()
        .map(|a| {
            let mut m = BTreeMap::new();
            m.insert(
                "cue_index".to_string(),
                JsonValue::Number(a.cue_index as f64),
            );
            m.insert(
                "page_index".to_string(),
                JsonValue::Number(a.page_index as f64),
            );
            m.insert("similarity".to_string(), JsonValue::Number(a.similarity));
            m.insert("resolved".to_string(), JsonValue::Bool(a.resolved));
            JsonValue::Object(m)
        })
        .collect();
    map.insert("assignments".to_string(), JsonValue::Array(assignments));
    JsonValue::Object(map)
}

/// Encode an `AlignmentResult` as deterministic versioned JSON.
pub fn encode_alignment_result(
    result: &AlignmentResult,
    slide_count: usize,
) -> Result<String, SlideSpeakError> {
    format_json(&alignment_to_json(result, slide_count))
}

/// Encode an annotation sidecar document with alignment, notes, overflow count, and PDF flags.
pub fn encode_sidecar(
    result: &AlignmentResult,
    slide_count: usize,
    notes: &[Note],
    font_size_pt: f64,
    inspection: Option<&PdfInspection>,
) -> Result<String, SlideSpeakError> {
    let mut root = BTreeMap::new();
    root.insert(
        "schema_version".to_string(),
        JsonValue::Number(SCHEMA_VERSION as f64),
    );
    root.insert(
        "annotation_overflow".to_string(),
        JsonValue::Number(count_annotation_overflow(notes, font_size_pt) as f64),
    );
    root.insert(
        "alignment".to_string(),
        alignment_to_json(result, slide_count),
    );
    let notes_arr = notes
        .iter()
        .map(|n| {
            let mut m = BTreeMap::new();
            m.insert("page".to_string(), JsonValue::Number(n.page as f64));
            m.insert("start_ms".to_string(), JsonValue::Number(n.start_ms as f64));
            m.insert("end_ms".to_string(), JsonValue::Number(n.end_ms as f64));
            m.insert(
                "cue_indices".to_string(),
                JsonValue::Array(
                    n.cue_indices
                        .iter()
                        .map(|&i| JsonValue::Number(i as f64))
                        .collect(),
                ),
            );
            m.insert("text".to_string(), JsonValue::String(n.text.clone()));
            m.insert(
                "lines".to_string(),
                JsonValue::Array(n.lines.iter().cloned().map(JsonValue::String).collect()),
            );
            m.insert(
                "continuation_index".to_string(),
                JsonValue::Number(n.continuation_index as f64),
            );
            let mut rect = BTreeMap::new();
            rect.insert("x".to_string(), JsonValue::Number(n.rect.x));
            rect.insert("y".to_string(), JsonValue::Number(n.rect.y));
            rect.insert("width".to_string(), JsonValue::Number(n.rect.width));
            rect.insert("height".to_string(), JsonValue::Number(n.rect.height));
            m.insert("rect".to_string(), JsonValue::Object(rect));
            JsonValue::Object(m)
        })
        .collect();
    root.insert("notes".to_string(), JsonValue::Array(notes_arr));
    if let Some(insp) = inspection {
        let mut im = BTreeMap::new();
        im.insert(
            "byte_len".to_string(),
            JsonValue::Number(insp.byte_len as f64),
        );
        im.insert(
            "version".to_string(),
            JsonValue::String(insp.version.clone()),
        );
        im.insert(
            "page_count".to_string(),
            JsonValue::Number(insp.page_count as f64),
        );
        im.insert(
            "has_signature".to_string(),
            JsonValue::Bool(insp.has_signature),
        );
        im.insert(
            "has_external_actions".to_string(),
            JsonValue::Bool(insp.has_external_actions),
        );
        im.insert(
            "warnings".to_string(),
            JsonValue::Array(
                insp.warnings
                    .iter()
                    .cloned()
                    .map(JsonValue::String)
                    .collect(),
            ),
        );
        root.insert("pdf_inspection".to_string(), JsonValue::Object(im));
    } else {
        root.insert("pdf_inspection".to_string(), JsonValue::Null);
    }
    format_json(&JsonValue::Object(root))
}
