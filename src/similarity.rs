use crate::domain::{Embedding, Features, SlideSpeakError};
use crate::features::TfIdfIndex;

/// Compute sparse cosine similarity between two sorted, L2-normalized feature vectors.
pub fn sparse_cosine(a: &Features, b: &Features) -> f64 {
    if a.is_empty_sparse() || b.is_empty_sparse() {
        return 0.0;
    }
    let (mut i, mut j) = (0usize, 0usize);
    let mut dot = 0.0;
    while i < a.sparse.len() && j < b.sparse.len() {
        let (ti, wi) = a.sparse[i];
        let (tj, wj) = b.sparse[j];
        match ti.cmp(&tj) {
            std::cmp::Ordering::Less => i += 1,
            std::cmp::Ordering::Greater => j += 1,
            std::cmp::Ordering::Equal => {
                dot += wi * wj;
                i += 1;
                j += 1;
            }
        }
    }
    (dot / (a.norm * b.norm)).clamp(0.0, 1.0)
}

/// Compute lexical similarity from one query vector to all slides via term posting lists.
pub fn lexical_similarity_postings(query: &Features, index: &TfIdfIndex) -> Vec<f64> {
    let mut scores = vec![0.0; index.num_slides()];
    if query.is_empty_sparse() {
        return scores;
    }
    for &(term_id, q_w) in &query.sparse {
        let scaled_q = q_w / query.norm;
        for &(slide_idx, s_w) in index.postings(term_id) {
            scores[slide_idx] += scaled_q * s_w;
        }
    }
    for score in &mut scores {
        *score = score.clamp(0.0, 1.0);
    }
    scores
}

/// Compute nonnegative dense cosine similarity `max(0, cos(a, b))`.
pub fn dense_cosine_nonneg(a: &Embedding, b: &Embedding) -> Result<f64, SlideSpeakError> {
    if a.model_id != b.model_id {
        return Err(SlideSpeakError::EmbeddingModelMismatch {
            expected: a.model_id.clone(),
            got: b.model_id.clone(),
        });
    }
    if a.values.len() != b.values.len() {
        return Err(SlideSpeakError::EmbeddingDimensionMismatch {
            expected: a.values.len(),
            got: b.values.len(),
        });
    }
    if a.values.iter().any(|v| !v.is_finite()) || b.values.iter().any(|v| !v.is_finite()) {
        return Err(SlideSpeakError::NonFiniteValue("embedding"));
    }

    let mut dot = 0.0;
    let mut norm_a_sq = 0.0;
    let mut norm_b_sq = 0.0;
    for (&x, &y) in a.values.iter().zip(b.values.iter()) {
        dot += x * y;
        norm_a_sq += x * x;
        norm_b_sq += y * y;
    }
    if norm_a_sq == 0.0 || norm_b_sq == 0.0 {
        return Ok(0.0);
    }
    let denom = norm_a_sq.sqrt() * norm_b_sq.sqrt();
    if !dot.is_finite() || !denom.is_finite() || denom == 0.0 {
        return Err(SlideSpeakError::NonFiniteValue("dense_cosine"));
    }
    Ok((dot / denom).clamp(0.0, 1.0))
}

/// Compute hybrid similarity row against all slides, falling back to lexical when embeddings lack.
pub fn hybrid_similarity_row(
    query: &Features,
    index: &TfIdfIndex,
    alpha: f64,
) -> Result<Vec<f64>, SlideSpeakError> {
    if !alpha.is_finite() || !(0.0..=1.0).contains(&alpha) {
        return Err(SlideSpeakError::InvalidAlpha { value: alpha });
    }
    let mut row = lexical_similarity_postings(query, index);
    if let Some(ref q_emb) = query.embedding {
        for (slide_idx, slide_feat) in index.slide_features().iter().enumerate() {
            if let Some(ref s_emb) = slide_feat.embedding {
                let dense = dense_cosine_nonneg(q_emb, s_emb)?;
                row[slide_idx] = (alpha * row[slide_idx] + (1.0 - alpha) * dense).clamp(0.0, 1.0);
            }
        }
    }
    Ok(row)
}
