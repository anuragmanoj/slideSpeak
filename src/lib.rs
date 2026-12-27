pub mod alignment;
pub mod annotation;
pub mod domain;
pub mod features;
pub mod policy;
pub mod similarity;
pub mod transcript;

pub use alignment::{
    align_deck, align_matrix, build_similarity_matrix, compute_exact_dp_table,
    compute_prefix_dp_table, detect_backward_cues, traceback, validate_similarity_matrix, DpTable,
    PREDECESSOR_NONE,
};
pub use annotation::{
    build_notes, compute_page_layout, count_annotation_overflow, format_timestamp_ms,
    helvetica_char_width_em, measure_text_pt, wrap_text_lines, PageLayout,
};
pub use domain::{
    validate_cues, validate_deck, validate_embedding, Alignment, AlignmentResult, Cue, Embedding,
    Features, Note, Rect, Slide, SlideSpeakError,
};
pub use features::{tokenize, TfIdfIndex};
pub use policy::{Limits, Policy};
pub use similarity::{
    dense_cosine_nonneg, hybrid_similarity_row, lexical_similarity_postings, sparse_cosine,
};
pub use transcript::{parse_plain_text, parse_timestamp_ms, parse_webvtt};
