use std::fmt;

/// Geometric rectangle in PDF points (origin at lower-left).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

impl Rect {
    pub fn validate(&self, page: usize) -> Result<(), SlideSpeakError> {
        if !self.x.is_finite()
            || !self.y.is_finite()
            || !self.width.is_finite()
            || !self.height.is_finite()
            || self.width <= 0.0
            || self.height <= 0.0
            || !(self.x + self.width).is_finite()
            || !(self.y + self.height).is_finite()
        {
            return Err(SlideSpeakError::InvalidDimensions {
                page,
                width: self.width,
                height: self.height,
            });
        }
        Ok(())
    }
}

/// Optional locally supplied dense embedding vector tied to a model identifier.
#[derive(Debug, Clone, PartialEq)]
pub struct Embedding {
    pub model_id: String,
    pub values: Vec<f64>,
}

/// Validated presentation slide page.
#[derive(Debug, Clone, PartialEq)]
pub struct Slide {
    pub page: usize,
    pub text: String,
    pub width_pt: f64,
    pub height_pt: f64,
    pub rotation_deg: u16,
    pub crop_box: Option<Rect>,
    pub embedding: Option<Embedding>,
}

impl Slide {
    pub fn new(page: usize, text: impl Into<String>, width_pt: f64, height_pt: f64) -> Self {
        Self {
            page,
            text: text.into(),
            width_pt,
            height_pt,
            rotation_deg: 0,
            crop_box: None,
            embedding: None,
        }
    }

    pub fn effective_box(&self) -> Rect {
        self.crop_box.unwrap_or(Rect {
            x: 0.0,
            y: 0.0,
            width: self.width_pt,
            height: self.height_pt,
        })
    }
}

/// Validated transcript cue keeping original text verbatim.
#[derive(Debug, Clone, PartialEq)]
pub struct Cue {
    pub index: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub text: String,
    pub embedding: Option<Embedding>,
}

/// Sparse TF-IDF vector plus optional dense embedding.
#[derive(Debug, Clone, PartialEq)]
pub struct Features {
    pub sparse: Vec<(usize, f64)>,
    pub norm: f64,
    pub embedding: Option<Embedding>,
}

impl Features {
    pub fn empty(embedding: Option<Embedding>) -> Self {
        Self {
            sparse: Vec::new(),
            norm: 0.0,
            embedding,
        }
    }

    pub fn is_empty_sparse(&self) -> bool {
        self.sparse.is_empty() || self.norm == 0.0
    }
}

/// Alignment decision for one transcript cue.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Alignment {
    pub cue_index: usize,
    pub page_index: usize,
    pub similarity: f64,
    pub resolved: bool,
}

/// Full monotone alignment result with provenance flags.
#[derive(Debug, Clone, PartialEq)]
pub struct AlignmentResult {
    pub assignments: Vec<Alignment>,
    pub total_cost: f64,
    pub used_unrestricted_fallback: bool,
    pub backward_navigation: bool,
    pub backward_cues: Vec<usize>,
}

/// Grouped margin note attached to a slide page or overflow continuation page.
#[derive(Debug, Clone, PartialEq)]
pub struct Note {
    pub page: usize,
    pub start_ms: u64,
    pub end_ms: u64,
    pub cue_indices: Vec<usize>,
    pub text: String,
    pub rect: Rect,
    pub lines: Vec<String>,
    pub continuation_index: usize,
}

/// Structured error type covering domain invariants, parsing, limits, and I/O.
#[derive(Debug, Clone, PartialEq)]
pub enum SlideSpeakError {
    EmptyDeck,
    EmptyTranscript,
    InvalidSlideIndex {
        expected: usize,
        got: usize,
    },
    InvalidCueIndex {
        expected: usize,
        got: usize,
    },
    InvalidDimensions {
        page: usize,
        width: f64,
        height: f64,
    },
    InvalidCropBox {
        page: usize,
    },
    InvalidRotation {
        page: usize,
        rotation: u16,
    },
    InvalidTimestamp {
        cue: usize,
        start_ms: u64,
        end_ms: u64,
    },
    UnorderedCueStart {
        cue: usize,
        prev_start_ms: u64,
        start_ms: u64,
    },
    InvalidPenalty {
        field: &'static str,
        value: f64,
    },
    InvalidAlpha {
        value: f64,
    },
    InvalidThreshold {
        value: f64,
    },
    InvalidBandWidth,
    LimitExceeded {
        kind: &'static str,
        limit: usize,
        actual: usize,
    },
    ArithmeticOverflow(&'static str),
    NonFiniteValue(&'static str),
    EmbeddingDimensionMismatch {
        expected: usize,
        got: usize,
    },
    EmbeddingModelMismatch {
        expected: String,
        got: String,
    },
    InvalidTranscript(String),
    InvalidPdf(String),
    EncryptedPdf,
    SourceOverwrite {
        path: String,
    },
    InvalidJson(String),
    InvalidInput(String),
    Io(String),
}

impl fmt::Display for SlideSpeakError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyDeck => write!(f, "slide deck must contain at least one slide"),
            Self::EmptyTranscript => write!(f, "transcript must contain at least one cue"),
            Self::InvalidSlideIndex { expected, got } => {
                write!(f, "expected slide index {expected}, got {got}")
            }
            Self::InvalidCueIndex { expected, got } => {
                write!(f, "expected cue index {expected}, got {got}")
            }
            Self::InvalidDimensions {
                page,
                width,
                height,
            } => write!(f, "invalid dimensions on page {page}: {width}x{height}"),
            Self::InvalidCropBox { page } => write!(f, "crop box exceeds page bounds on {page}"),
            Self::InvalidRotation { page, rotation } => {
                write!(f, "invalid rotation {rotation} degrees on page {page}")
            }
            Self::InvalidTimestamp {
                cue,
                start_ms,
                end_ms,
            } => write!(f, "reversed timestamp on cue {cue}: {start_ms} > {end_ms}"),
            Self::UnorderedCueStart {
                cue,
                prev_start_ms,
                start_ms,
            } => write!(
                f,
                "unordered cue start at cue {cue}: {start_ms} < {prev_start_ms}"
            ),
            Self::InvalidPenalty { field, value } => {
                write!(f, "penalty {field} must be finite and >= 0, got {value}")
            }
            Self::InvalidAlpha { value } => {
                write!(f, "alpha must be finite in [0, 1], got {value}")
            }
            Self::InvalidThreshold { value } => {
                write!(f, "min_similarity must be finite in [0, 1], got {value}")
            }
            Self::InvalidBandWidth => write!(f, "band_width must be at least 1 when set"),
            Self::LimitExceeded {
                kind,
                limit,
                actual,
            } => write!(f, "{kind} limit exceeded: {actual} > {limit}"),
            Self::ArithmeticOverflow(ctx) => write!(f, "arithmetic overflow in {ctx}"),
            Self::NonFiniteValue(ctx) => write!(f, "non-finite value encountered in {ctx}"),
            Self::EmbeddingDimensionMismatch { expected, got } => {
                write!(
                    f,
                    "embedding dimension mismatch: expected {expected}, got {got}"
                )
            }
            Self::EmbeddingModelMismatch { expected, got } => {
                write!(
                    f,
                    "embedding model mismatch: expected '{expected}', got '{got}'"
                )
            }
            Self::InvalidTranscript(msg) => write!(f, "invalid transcript: {msg}"),
            Self::InvalidPdf(msg) => write!(f, "invalid PDF: {msg}"),
            Self::EncryptedPdf => write!(f, "encrypted PDFs are not supported"),
            Self::SourceOverwrite { path } => {
                write!(f, "refusing to overwrite source PDF: {path}")
            }
            Self::InvalidJson(msg) => write!(f, "invalid JSON: {msg}"),
            Self::InvalidInput(msg) => write!(f, "invalid input: {msg}"),
            Self::Io(msg) => write!(f, "I/O error: {msg}"),
        }
    }
}

impl std::error::Error for SlideSpeakError {}

/// Validate slide deck indices, dimensions, rotation, crop boxes, and optional embeddings.
pub fn validate_deck(
    slides: &[Slide],
    limits: &crate::policy::Limits,
) -> Result<(), SlideSpeakError> {
    if slides.is_empty() {
        return Err(SlideSpeakError::EmptyDeck);
    }
    if slides.len() > limits.max_slides {
        return Err(SlideSpeakError::LimitExceeded {
            kind: "slides",
            limit: limits.max_slides,
            actual: slides.len(),
        });
    }
    let mut emb_meta: Option<(&str, usize)> = None;
    for (idx, slide) in slides.iter().enumerate() {
        if slide.page != idx {
            return Err(SlideSpeakError::InvalidSlideIndex {
                expected: idx,
                got: slide.page,
            });
        }
        if slide.text.len() > limits.max_text_bytes {
            return Err(SlideSpeakError::LimitExceeded {
                kind: "slide_text_bytes",
                limit: limits.max_text_bytes,
                actual: slide.text.len(),
            });
        }
        if !slide.width_pt.is_finite()
            || !slide.height_pt.is_finite()
            || slide.width_pt <= 0.0
            || slide.height_pt <= 0.0
        {
            return Err(SlideSpeakError::InvalidDimensions {
                page: slide.page,
                width: slide.width_pt,
                height: slide.height_pt,
            });
        }
        if !matches!(slide.rotation_deg, 0 | 90 | 180 | 270) {
            return Err(SlideSpeakError::InvalidRotation {
                page: slide.page,
                rotation: slide.rotation_deg,
            });
        }
        if let Some(cb) = slide.crop_box {
            cb.validate(slide.page)?;
            if cb.x < 0.0
                || cb.y < 0.0
                || cb.x >= slide.width_pt
                || cb.y >= slide.height_pt
                || cb.x + cb.width > slide.width_pt + 1e-6
                || cb.y + cb.height > slide.height_pt + 1e-6
            {
                return Err(SlideSpeakError::InvalidCropBox { page: slide.page });
            }
        }
        if let Some(ref emb) = slide.embedding {
            emb_meta = Some(validate_embedding(emb, emb_meta, limits)?);
        }
    }
    Ok(())
}

/// Validate transcript cues for contiguous indices, non-reversed timestamps, and monotone starts.
pub fn validate_cues(cues: &[Cue], limits: &crate::policy::Limits) -> Result<(), SlideSpeakError> {
    if cues.is_empty() {
        return Err(SlideSpeakError::EmptyTranscript);
    }
    if cues.len() > limits.max_cues {
        return Err(SlideSpeakError::LimitExceeded {
            kind: "cues",
            limit: limits.max_cues,
            actual: cues.len(),
        });
    }
    let mut prev_start: Option<u64> = None;
    let mut emb_meta: Option<(&str, usize)> = None;
    for (idx, cue) in cues.iter().enumerate() {
        if cue.index != idx {
            return Err(SlideSpeakError::InvalidCueIndex {
                expected: idx,
                got: cue.index,
            });
        }
        if cue.end_ms < cue.start_ms {
            return Err(SlideSpeakError::InvalidTimestamp {
                cue: cue.index,
                start_ms: cue.start_ms,
                end_ms: cue.end_ms,
            });
        }
        if let Some(prev) = prev_start {
            if cue.start_ms < prev {
                return Err(SlideSpeakError::UnorderedCueStart {
                    cue: cue.index,
                    prev_start_ms: prev,
                    start_ms: cue.start_ms,
                });
            }
        }
        if cue.text.len() > limits.max_text_bytes {
            return Err(SlideSpeakError::LimitExceeded {
                kind: "cue_text_bytes",
                limit: limits.max_text_bytes,
                actual: cue.text.len(),
            });
        }
        prev_start = Some(cue.start_ms);
        if let Some(ref emb) = cue.embedding {
            emb_meta = Some(validate_embedding(emb, emb_meta, limits)?);
        }
    }
    Ok(())
}

/// Validate a dense embedding vector and verify consistency with an expected `(model_id, dim)`.
pub fn validate_embedding<'a>(
    emb: &'a Embedding,
    expected: Option<(&'a str, usize)>,
    limits: &crate::policy::Limits,
) -> Result<(&'a str, usize), SlideSpeakError> {
    if emb.model_id.trim().is_empty() {
        return Err(SlideSpeakError::InvalidInput(
            "embedding model_id must not be empty".to_string(),
        ));
    }
    if emb.values.is_empty() {
        return Err(SlideSpeakError::InvalidInput(
            "embedding vector must not be empty".to_string(),
        ));
    }
    if emb.values.len() > limits.max_embedding_dim {
        return Err(SlideSpeakError::LimitExceeded {
            kind: "embedding_dim",
            limit: limits.max_embedding_dim,
            actual: emb.values.len(),
        });
    }
    if emb.values.iter().any(|v| !v.is_finite()) {
        return Err(SlideSpeakError::NonFiniteValue("embedding"));
    }
    if let Some((exp_model, exp_dim)) = expected {
        if emb.model_id != exp_model {
            return Err(SlideSpeakError::EmbeddingModelMismatch {
                expected: exp_model.to_string(),
                got: emb.model_id.clone(),
            });
        }
        if emb.values.len() != exp_dim {
            return Err(SlideSpeakError::EmbeddingDimensionMismatch {
                expected: exp_dim,
                got: emb.values.len(),
            });
        }
    }
    Ok((emb.model_id.as_str(), emb.values.len()))
}
