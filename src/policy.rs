use crate::domain::SlideSpeakError;

/// Resource limits enforced before allocation and parsing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Limits {
    pub max_slides: usize,
    pub max_cues: usize,
    pub max_text_bytes: usize,
    pub max_tokens_per_item: usize,
    pub max_vocab_size: usize,
    pub max_dp_cells: usize,
    pub max_embedding_dim: usize,
    pub max_json_bytes: usize,
    pub max_json_depth: usize,
    pub max_pdf_bytes: usize,
    pub max_note_chars: usize,
}

impl Default for Limits {
    fn default() -> Self {
        Self {
            max_slides: 2_000,
            max_cues: 50_000,
            max_text_bytes: 16 * 1024 * 1024,
            max_tokens_per_item: 100_000,
            max_vocab_size: 200_000,
            max_dp_cells: 16_000_000,
            max_embedding_dim: 8_192,
            max_json_bytes: 32 * 1024 * 1024,
            max_json_depth: 64,
            max_pdf_bytes: 64 * 1024 * 1024,
            max_note_chars: 16_384,
        }
    }
}

impl Limits {
    pub fn validate(&self) -> Result<(), SlideSpeakError> {
        if self.max_slides == 0
            || self.max_cues == 0
            || self.max_text_bytes == 0
            || self.max_dp_cells == 0
            || self.max_json_depth == 0
        {
            return Err(SlideSpeakError::InvalidInput(
                "resource limits must be strictly positive".to_string(),
            ));
        }
        Ok(())
    }

    pub fn check_dp_dimensions(
        &self,
        cues: usize,
        slides: usize,
    ) -> Result<usize, SlideSpeakError> {
        if cues > self.max_cues {
            return Err(SlideSpeakError::LimitExceeded {
                kind: "cues",
                limit: self.max_cues,
                actual: cues,
            });
        }
        if slides > self.max_slides {
            return Err(SlideSpeakError::LimitExceeded {
                kind: "slides",
                limit: self.max_slides,
                actual: slides,
            });
        }
        let cells = cues
            .checked_mul(slides)
            .ok_or(SlideSpeakError::ArithmeticOverflow("dp_table_cells"))?;
        if cells > self.max_dp_cells {
            return Err(SlideSpeakError::LimitExceeded {
                kind: "dp_cells",
                limit: self.max_dp_cells,
                actual: cells,
            });
        }
        Ok(cells)
    }
}

/// Alignment penalties, similarity blending, banding, and resource budgets.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Policy {
    pub lambda_stay: f64,
    pub lambda_skip: f64,
    pub alpha: f64,
    pub min_similarity: f64,
    pub band_width: Option<usize>,
    pub limits: Limits,
}

impl Default for Policy {
    fn default() -> Self {
        Self {
            lambda_stay: 0.15,
            lambda_skip: 0.25,
            alpha: 0.5,
            min_similarity: 0.05,
            band_width: None,
            limits: Limits::default(),
        }
    }
}

impl Policy {
    pub fn validate(&self) -> Result<(), SlideSpeakError> {
        self.limits.validate()?;
        if !self.lambda_stay.is_finite() || self.lambda_stay < 0.0 {
            return Err(SlideSpeakError::InvalidPenalty {
                field: "lambda_stay",
                value: self.lambda_stay,
            });
        }
        if !self.lambda_skip.is_finite() || self.lambda_skip < 0.0 {
            return Err(SlideSpeakError::InvalidPenalty {
                field: "lambda_skip",
                value: self.lambda_skip,
            });
        }
        if !self.alpha.is_finite() || !(0.0..=1.0).contains(&self.alpha) {
            return Err(SlideSpeakError::InvalidAlpha { value: self.alpha });
        }
        if !self.min_similarity.is_finite() || !(0.0..=1.0).contains(&self.min_similarity) {
            return Err(SlideSpeakError::InvalidThreshold {
                value: self.min_similarity,
            });
        }
        if self.band_width == Some(0) {
            return Err(SlideSpeakError::InvalidBandWidth);
        }
        Ok(())
    }

    /// Compute inclusive slide range `[lo, hi]` for cue row `i` under diagonal banding.
    pub fn band_range(&self, cue_idx: usize, num_cues: usize, num_slides: usize) -> (usize, usize) {
        let Some(width) = self.band_width else {
            return (0, num_slides - 1);
        };
        if num_cues <= 1 || num_slides <= 1 {
            return (0, num_slides - 1);
        }
        let center = (cue_idx as f64) * ((num_slides - 1) as f64) / ((num_cues - 1) as f64);
        let center_idx = center.round() as usize;
        let lo = center_idx.saturating_sub(width);
        let hi = center_idx.saturating_add(width).min(num_slides - 1);
        (lo, hi)
    }
}
