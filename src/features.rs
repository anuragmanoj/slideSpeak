use std::collections::BTreeMap;

use crate::domain::{validate_deck, validate_embedding, Cue, Features, Slide, SlideSpeakError};
use crate::policy::Limits;

/// Default maximum UTF-8 byte length permitted for a single normalized token.
pub const DEFAULT_MAX_TOKEN_BYTES: usize = 16 * 1024;

/// Tokenize text by lowercasing Unicode characters and splitting on non-alphanumeric boundaries,
/// enforcing both token count and per-token byte limits before allocation.
pub fn tokenize_bounded(
    text: &str,
    max_tokens: usize,
    max_token_bytes: usize,
) -> Result<Vec<String>, SlideSpeakError> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    for ch in text.chars() {
        if ch.is_alphanumeric() {
            if current.is_empty() && tokens.len() >= max_tokens {
                return Err(SlideSpeakError::LimitExceeded {
                    kind: "tokens_per_item",
                    limit: max_tokens,
                    actual: tokens.len() + 1,
                });
            }
            for lower in ch.to_lowercase() {
                let next_len = current.len() + lower.len_utf8();
                if next_len > max_token_bytes {
                    return Err(SlideSpeakError::LimitExceeded {
                        kind: "token_bytes",
                        limit: max_token_bytes,
                        actual: next_len,
                    });
                }
                current.push(lower);
            }
        } else if !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        tokens.push(current);
    }
    Ok(tokens)
}

/// Tokenize text by lowercasing Unicode characters and splitting on non-alphanumeric boundaries.
pub fn tokenize(text: &str, max_tokens: usize) -> Result<Vec<String>, SlideSpeakError> {
    tokenize_bounded(text, max_tokens, DEFAULT_MAX_TOKEN_BYTES)
}

/// Deterministic slide-fitted TF-IDF index with sorted sparse vectors and posting lists.
#[derive(Debug, Clone, PartialEq)]
pub struct TfIdfIndex {
    vocab: BTreeMap<String, usize>,
    idf: Vec<f64>,
    slide_features: Vec<Features>,
    postings: Vec<Vec<(usize, f64)>>,
}

impl TfIdfIndex {
    /// Fit vocabulary and IDF weights on the slide deck and index slide vectors.
    pub fn fit(slides: &[Slide], limits: &Limits) -> Result<Self, SlideSpeakError> {
        limits.validate()?;
        validate_deck(slides, limits)?;

        let num_slides = slides.len();
        let mut slide_counts: Vec<BTreeMap<String, usize>> = Vec::with_capacity(num_slides);
        let mut doc_freq: BTreeMap<String, usize> = BTreeMap::new();

        for slide in slides {
            let tokens = tokenize(&slide.text, limits.max_tokens_per_item)?;
            let mut tf: BTreeMap<String, usize> = BTreeMap::new();
            for tok in tokens {
                *tf.entry(tok).or_insert(0) += 1;
            }
            for term in tf.keys() {
                if !doc_freq.contains_key(term) && doc_freq.len() >= limits.max_vocab_size {
                    return Err(SlideSpeakError::LimitExceeded {
                        kind: "vocab_size",
                        limit: limits.max_vocab_size,
                        actual: doc_freq.len() + 1,
                    });
                }
                *doc_freq.entry(term.clone()).or_insert(0) += 1;
            }
            slide_counts.push(tf);
        }

        let mut vocab = BTreeMap::new();
        let mut idf = Vec::with_capacity(doc_freq.len());
        let n_plus_one = (num_slides as f64) + 1.0;
        for (term_id, (term, df)) in doc_freq.into_iter().enumerate() {
            vocab.insert(term, term_id);
            idf.push(1.0 + (n_plus_one / ((df as f64) + 1.0)).ln());
        }

        let mut postings: Vec<Vec<(usize, f64)>> = vec![Vec::new(); idf.len()];
        let mut slide_features = Vec::with_capacity(num_slides);

        for (slide_idx, tf) in slide_counts.into_iter().enumerate() {
            let mut raw = BTreeMap::new();
            for (term, count) in tf {
                if let Some(&term_id) = vocab.get(&term) {
                    let weight = (1.0 + (count as f64).ln()) * idf[term_id];
                    raw.insert(term_id, weight);
                }
            }
            let features = normalize_sparse(raw, slides[slide_idx].embedding.clone());
            for &(term_id, weight) in &features.sparse {
                postings[term_id].push((slide_idx, weight));
            }
            slide_features.push(features);
        }

        Ok(Self {
            vocab,
            idf,
            slide_features,
            postings,
        })
    }

    pub fn num_slides(&self) -> usize {
        self.slide_features.len()
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn idf(&self) -> &[f64] {
        &self.idf
    }

    pub fn term_id(&self, term: &str) -> Option<usize> {
        self.vocab.get(term).copied()
    }

    pub fn slide_features(&self) -> &[Features] {
        &self.slide_features
    }

    pub fn postings(&self, term_id: usize) -> &[(usize, f64)] {
        self.postings.get(term_id).map(Vec::as_slice).unwrap_or(&[])
    }

    /// Transform a transcript cue into a normalized sparse vector using slide vocabulary/IDF.
    pub fn transform_cue(&self, cue: &Cue, limits: &Limits) -> Result<Features, SlideSpeakError> {
        if cue.text.len() > limits.max_text_bytes {
            return Err(SlideSpeakError::LimitExceeded {
                kind: "cue_text_bytes",
                limit: limits.max_text_bytes,
                actual: cue.text.len(),
            });
        }
        if let Some(ref emb) = cue.embedding {
            validate_embedding(emb, None, limits)?;
        }
        let tokens = tokenize(&cue.text, limits.max_tokens_per_item)?;
        let mut tf: BTreeMap<usize, usize> = BTreeMap::new();
        for tok in tokens {
            if let Some(&term_id) = self.vocab.get(&tok) {
                *tf.entry(term_id).or_insert(0) += 1;
            }
        }
        let raw: BTreeMap<usize, f64> = tf
            .into_iter()
            .map(|(term_id, count)| (term_id, (1.0 + (count as f64).ln()) * self.idf[term_id]))
            .collect();
        Ok(normalize_sparse(raw, cue.embedding.clone()))
    }
}

fn normalize_sparse(raw: BTreeMap<usize, f64>, embedding: Option<crate::Embedding>) -> Features {
    if raw.is_empty() {
        return Features::empty(embedding);
    }
    let norm_sq: f64 = raw.values().map(|w| w * w).sum();
    if norm_sq == 0.0 || !norm_sq.is_finite() {
        return Features::empty(embedding);
    }
    let norm = norm_sq.sqrt();
    let sparse = raw.into_iter().map(|(id, w)| (id, w / norm)).collect();
    Features {
        sparse,
        norm: 1.0,
        embedding,
    }
}
