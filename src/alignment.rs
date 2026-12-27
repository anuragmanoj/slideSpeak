use crate::domain::SlideSpeakError;
use crate::policy::Policy;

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
        prev[j] = local_cost + (j as f64) * policy.lambda_skip;
    }

    for (i, sim_row) in sim_matrix.iter().enumerate().skip(1) {
        let row_offset = i * num_slides;
        curr.fill(f64::INFINITY);
        for (j, &sim) in sim_row.iter().enumerate() {
            let mut best_cost = f64::INFINITY;
            let mut best_pred = PREDECESSOR_NONE;

            // Stay: (i - 1, j) -> (i, j)
            if prev[j].is_finite() {
                best_cost = prev[j] + policy.lambda_stay;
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
                    if cand < best_cost {
                        best_cost = cand;
                        best_pred = k;
                    }
                }
            }

            if best_cost.is_finite() {
                curr[j] = (1.0 - sim) + best_cost;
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
