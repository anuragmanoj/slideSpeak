use crate::domain::{validate_cues, Alignment, AlignmentResult, Cue, Slide, SlideSpeakError};
use crate::features::TfIdfIndex;
use crate::policy::Policy;
use crate::similarity::hybrid_similarity_row;

/// Marker indicating no valid predecessor in the DP table.
pub const PREDECESSOR_NONE: usize = usize::MAX;

/// Final-row costs and full traceback predecessors for asymmetric DTW.
#[derive(Debug, Clone, PartialEq)]
pub struct DpTable {
    pub cues: usize,
    pub slides: usize,
    pub final_row: Vec<f64>,
    pub backpointers: Vec<usize>,
}

/// Validate a cue-by-slide similarity matrix before running dynamic programming.
pub fn validate_similarity_matrix(
    sim_matrix: &[Vec<f64>],
    policy: &Policy,
) -> Result<(usize, usize), SlideSpeakError> {
    policy.validate()?;
    if sim_matrix.is_empty() {
        return Err(SlideSpeakError::EmptyTranscript);
    }
    let num_slides = sim_matrix[0].len();
    if num_slides == 0 {
        return Err(SlideSpeakError::EmptyDeck);
    }
    policy
        .limits
        .check_dp_dimensions(sim_matrix.len(), num_slides)?;
    for row in sim_matrix {
        if row.len() != num_slides {
            return Err(SlideSpeakError::InvalidInput(
                "similarity matrix rows must share the same length".to_string(),
            ));
        }
        if row.iter().any(|v| !v.is_finite()) {
            return Err(SlideSpeakError::NonFiniteValue("similarity_matrix"));
        }
    }
    Ok((sim_matrix.len(), num_slides))
}

/// Compute exact unrestricted asymmetric DTW costs and backpointers.
///
/// Tie-break order at `(i, j)` is `stay`, `advance`, `skip`, then lowest predecessor `k`.
pub fn compute_exact_dp_table(
    sim_matrix: &[Vec<f64>],
    policy: &Policy,
) -> Result<DpTable, SlideSpeakError> {
    let (num_cues, num_slides) = validate_similarity_matrix(sim_matrix, policy)?;
    let total_cells = num_cues
        .checked_mul(num_slides)
        .ok_or(SlideSpeakError::ArithmeticOverflow("dp_backpointers"))?;

    let mut backpointers = vec![PREDECESSOR_NONE; total_cells];
    let mut prev = vec![f64::INFINITY; num_slides];
    let mut curr = vec![f64::INFINITY; num_slides];

    for j in 0..num_slides {
        let local_cost = 1.0 - sim_matrix[0][j];
        let total = local_cost + (j as f64) * policy.lambda_skip;
        if !total.is_finite() {
            return Err(SlideSpeakError::ArithmeticOverflow("dp_cost"));
        }
        prev[j] = total;
    }

    for (i, sim_row) in sim_matrix.iter().enumerate().skip(1) {
        let row_offset = i * num_slides;
        curr.fill(f64::INFINITY);
        for (j, &sim) in sim_row.iter().enumerate() {
            let local_cost = 1.0 - sim;
            if !local_cost.is_finite() {
                return Err(SlideSpeakError::ArithmeticOverflow("dp_cost"));
            }
            let mut best_cost = f64::INFINITY;
            let mut best_pred = PREDECESSOR_NONE;

            // Stay: (i - 1, j) -> (i, j)
            if prev[j].is_finite() {
                let cand = prev[j] + policy.lambda_stay;
                if !cand.is_finite() {
                    return Err(SlideSpeakError::ArithmeticOverflow("dp_cost"));
                }
                best_cost = cand;
                best_pred = j;
            }
            // Advance: (i - 1, j - 1) -> (i, j)
            if j >= 1 && prev[j - 1].is_finite() {
                let cand = prev[j - 1];
                if cand < best_cost {
                    best_cost = cand;
                    best_pred = j - 1;
                }
            }
            // Skip: (i - 1, k) -> (i, j) for k < j - 1
            if j >= 2 {
                for (k, &prev_k) in prev.iter().enumerate().take(j - 1) {
                    if !prev_k.is_finite() {
                        continue;
                    }
                    let cand = prev_k + ((j - k - 1) as f64) * policy.lambda_skip;
                    if !cand.is_finite() {
                        return Err(SlideSpeakError::ArithmeticOverflow("dp_cost"));
                    }
                    if cand < best_cost {
                        best_cost = cand;
                        best_pred = k;
                    }
                }
            }

            if best_pred != PREDECESSOR_NONE {
                let total = local_cost + best_cost;
                if !total.is_finite() {
                    return Err(SlideSpeakError::ArithmeticOverflow("dp_cost"));
                }
                curr[j] = total;
                backpointers[row_offset + j] = best_pred;
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    Ok(DpTable {
        cues: num_cues,
        slides: num_slides,
        final_row: prev,
        backpointers,
    })
}

/// Trace back the optimal monotone slide path from the final DP row.
pub fn traceback(table: &DpTable) -> Result<(Vec<usize>, f64), SlideSpeakError> {
    if table.cues == 0 || table.slides == 0 || table.final_row.len() != table.slides {
        return Err(SlideSpeakError::InvalidInput("empty DP table".to_string()));
    }
    let expected = table
        .cues
        .checked_mul(table.slides)
        .ok_or(SlideSpeakError::ArithmeticOverflow("dp_backpointers"))?;
    if table.backpointers.len() != expected {
        return Err(SlideSpeakError::InvalidInput(
            "backpointer length does not match DP table dimensions".to_string(),
        ));
    }
    let mut best_end = PREDECESSOR_NONE;
    let mut best_cost = f64::INFINITY;
    for (j, &cost) in table.final_row.iter().enumerate() {
        if cost.is_finite() && cost < best_cost {
            best_cost = cost;
            best_end = j;
        }
    }
    if best_end == PREDECESSOR_NONE {
        return Err(SlideSpeakError::InvalidInput(
            "unreachable alignment endpoint".to_string(),
        ));
    }

    let mut path = vec![0usize; table.cues];
    let mut col = best_end;
    path[table.cues - 1] = col;
    for i in (1..table.cues).rev() {
        let pred = table.backpointers[i * table.slides + col];
        if pred == PREDECESSOR_NONE || pred > col {
            return Err(SlideSpeakError::InvalidInput(
                "corrupt DP backpointer chain".to_string(),
            ));
        }
        col = pred;
        path[i - 1] = col;
    }
    Ok((path, best_cost))
}

/// Detect cues whose greedy highest-similarity slide moves backward relative to prior cues.
pub fn detect_backward_cues(sim_matrix: &[Vec<f64>], min_similarity: f64) -> Vec<usize> {
    let mut backward = Vec::new();
    let mut prev_peak: Option<usize> = None;
    for (i, row) in sim_matrix.iter().enumerate() {
        let mut best_j = 0usize;
        let mut best_sim = f64::NEG_INFINITY;
        for (j, &sim) in row.iter().enumerate() {
            if sim > best_sim {
                best_sim = sim;
                best_j = j;
            }
        }
        if best_sim >= min_similarity {
            if let Some(prev) = prev_peak {
                if best_j < prev {
                    backward.push(i);
                }
            }
            prev_peak = Some(best_j);
        }
    }
    backward
}

/// Compute exact unrestricted asymmetric DTW costs and backpointers using prefix minima.
///
/// Tie-break order at `(i, j)` is `stay`, `advance`, `skip`, then lowest predecessor `k`.
pub fn compute_prefix_dp_table(
    sim_matrix: &[Vec<f64>],
    policy: &Policy,
    banded: bool,
) -> Result<DpTable, SlideSpeakError> {
    let (num_cues, num_slides) = validate_similarity_matrix(sim_matrix, policy)?;
    let total_cells = num_cues
        .checked_mul(num_slides)
        .ok_or(SlideSpeakError::ArithmeticOverflow("dp_backpointers"))?;

    let mut backpointers = vec![PREDECESSOR_NONE; total_cells];
    let mut prev = vec![f64::INFINITY; num_slides];
    let mut curr = vec![f64::INFINITY; num_slides];

    let (row0_lo, row0_hi) = if banded {
        policy.band_range(0, num_cues, num_slides)
    } else {
        (0, num_slides - 1)
    };
    for (j, &sim) in sim_matrix[0]
        .iter()
        .enumerate()
        .take(row0_hi + 1)
        .skip(row0_lo)
    {
        let local_cost = 1.0 - sim;
        let total = local_cost + (j as f64) * policy.lambda_skip;
        if !total.is_finite() {
            return Err(SlideSpeakError::ArithmeticOverflow("dp_cost"));
        }
        prev[j] = total;
    }

    for (i, sim_row) in sim_matrix.iter().enumerate().skip(1) {
        let row_offset = i * num_slides;
        let (lo, hi) = if banded {
            policy.band_range(i, num_cues, num_slides)
        } else {
            (0, num_slides - 1)
        };
        curr.fill(f64::INFINITY);

        let mut best_prefix_val = f64::INFINITY;
        let mut ambiguous_ks: Vec<usize> = Vec::new();

        for (j, &sim) in sim_row.iter().enumerate().take(hi + 1) {
            // Advance prefix minimum over k <= j - 2 using g(k) = F(i-1, k) - k * lambda_skip.
            // Keep near-tied candidates so subtraction drift cannot reorder equal skip costs.
            if j >= 2 {
                let k = j - 2;
                if prev[k].is_finite() {
                    let g_k = prev[k] - (k as f64) * policy.lambda_skip;
                    if !g_k.is_finite() {
                        return Err(SlideSpeakError::ArithmeticOverflow("dp_cost"));
                    }
                    let base_scale = if best_prefix_val.is_finite() {
                        best_prefix_val.abs()
                    } else {
                        0.0
                    };
                    let scale = 1.0
                        + prev[k]
                            .abs()
                            .max(((k as f64) * policy.lambda_skip).abs())
                            .max(base_scale);
                    let tol = 64.0 * f64::EPSILON * scale;
                    if ambiguous_ks.is_empty() || g_k < best_prefix_val - tol {
                        best_prefix_val = g_k;
                        ambiguous_ks.clear();
                        ambiguous_ks.push(k);
                    } else if g_k <= best_prefix_val + tol {
                        if g_k < best_prefix_val {
                            best_prefix_val = g_k;
                        }
                        ambiguous_ks.push(k);
                    }
                }
            }

            if j < lo {
                continue;
            }
            let local_cost = 1.0 - sim;
            if !local_cost.is_finite() {
                return Err(SlideSpeakError::ArithmeticOverflow("dp_cost"));
            }

            let mut best_cost = f64::INFINITY;
            let mut best_pred = PREDECESSOR_NONE;

            // Stay: (i - 1, j) -> (i, j)
            if prev[j].is_finite() {
                let cand = prev[j] + policy.lambda_stay;
                if !cand.is_finite() {
                    return Err(SlideSpeakError::ArithmeticOverflow("dp_cost"));
                }
                best_cost = cand;
                best_pred = j;
            }
            // Advance: (i - 1, j - 1) -> (i, j)
            if j >= 1 && prev[j - 1].is_finite() {
                let cand = prev[j - 1];
                if cand < best_cost {
                    best_cost = cand;
                    best_pred = j - 1;
                }
            }
            // Skip: re-evaluate near-tied prefix minima directly to preserve lowest predecessor k.
            if j >= 2 {
                for &k in &ambiguous_ks {
                    let cand = prev[k] + ((j - k - 1) as f64) * policy.lambda_skip;
                    if !cand.is_finite() {
                        return Err(SlideSpeakError::ArithmeticOverflow("dp_cost"));
                    }
                    if cand < best_cost {
                        best_cost = cand;
                        best_pred = k;
                    }
                }
            }

            if best_pred != PREDECESSOR_NONE {
                let total = local_cost + best_cost;
                if !total.is_finite() {
                    return Err(SlideSpeakError::ArithmeticOverflow("dp_cost"));
                }
                curr[j] = total;
                backpointers[row_offset + j] = best_pred;
            }
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    Ok(DpTable {
        cues: num_cues,
        slides: num_slides,
        final_row: prev,
        backpointers,
    })
}

/// Align a validated similarity matrix using prefix-minima DTW with banded fallback.
pub fn align_matrix(
    sim_matrix: &[Vec<f64>],
    policy: &Policy,
) -> Result<AlignmentResult, SlideSpeakError> {
    let use_band = policy.band_width.is_some();
    let (path, total_cost, used_unrestricted_fallback) = if use_band {
        let banded_table = compute_prefix_dp_table(sim_matrix, policy, true)?;
        match traceback(&banded_table) {
            Ok((p, c)) => (p, c, false),
            Err(_) => {
                let full_table = compute_prefix_dp_table(sim_matrix, policy, false)?;
                let (p, c) = traceback(&full_table)?;
                (p, c, true)
            }
        }
    } else {
        let full_table = compute_prefix_dp_table(sim_matrix, policy, false)?;
        let (p, c) = traceback(&full_table)?;
        (p, c, false)
    };
    let backward_cues = detect_backward_cues(sim_matrix, policy.min_similarity);
    let assignments = path
        .into_iter()
        .enumerate()
        .map(|(cue_index, page_index)| {
            let similarity = sim_matrix[cue_index][page_index];
            Alignment {
                cue_index,
                page_index,
                similarity,
                resolved: similarity >= policy.min_similarity,
            }
        })
        .collect();
    Ok(AlignmentResult {
        assignments,
        total_cost,
        used_unrestricted_fallback,
        backward_navigation: !backward_cues.is_empty(),
        backward_cues,
    })
}

/// Build the full similarity matrix from slides and cues.
pub fn build_similarity_matrix(
    slides: &[Slide],
    cues: &[Cue],
    policy: &Policy,
) -> Result<Vec<Vec<f64>>, SlideSpeakError> {
    policy.validate()?;
    validate_cues(cues, &policy.limits)?;
    let index = TfIdfIndex::fit(slides, &policy.limits)?;
    policy
        .limits
        .check_dp_dimensions(cues.len(), index.num_slides())?;

    // Reject embedding mismatches across slides and cues up front.
    let mut emb_meta: Option<(&str, usize)> = slides.iter().find_map(|s| {
        s.embedding
            .as_ref()
            .map(|e| (e.model_id.as_str(), e.values.len()))
    });
    for cue in cues {
        if let Some(ref emb) = cue.embedding {
            emb_meta = Some(crate::domain::validate_embedding(
                emb,
                emb_meta,
                &policy.limits,
            )?);
        }
    }

    let mut matrix = Vec::with_capacity(cues.len());
    for cue in cues {
        let feat = index.transform_cue(cue, &policy.limits)?;
        matrix.push(hybrid_similarity_row(&feat, &index, policy.alpha)?);
    }
    Ok(matrix)
}

/// End-to-end alignment of slides and transcript cues under `policy`.
pub fn align_deck(
    slides: &[Slide],
    cues: &[Cue],
    policy: &Policy,
) -> Result<AlignmentResult, SlideSpeakError> {
    let sim_matrix = build_similarity_matrix(slides, cues, policy)?;
    align_matrix(&sim_matrix, policy)
}
