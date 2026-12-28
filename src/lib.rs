pub mod alignment;
pub mod annotation;
pub mod domain;
pub mod features;
pub mod pdf;
pub mod policy;
pub mod similarity;
pub mod transcript;
pub mod wire;

pub use alignment::{
    align_deck, align_matrix, build_similarity_matrix, compute_exact_dp_table,
    compute_prefix_dp_table, detect_backward_cues, traceback, validate_similarity_matrix, DpTable,
    PREDECESSOR_NONE,
};
pub use annotation::{
    build_notes, compute_page_layout, count_annotation_overflow, format_timestamp_ms,
    helvetica_char_width_em, measure_text_pt, wrap_text_lines, wrap_text_lines_bounded, PageLayout,
    DEFAULT_MAX_WRAP_BYTES, DEFAULT_MAX_WRAP_LINES,
};
pub use domain::{
    validate_cues, validate_deck, validate_embedding, Alignment, AlignmentResult, Cue, Embedding,
    Features, Note, Rect, Slide, SlideSpeakError,
};
pub use features::{tokenize, tokenize_bounded, TfIdfIndex, DEFAULT_MAX_TOKEN_BYTES};
pub use pdf::{
    atomic_write_bytes, ensure_distinct_output, inspect_pdf_bytes, render_annotated_pdf,
    PdfInspection,
};
pub use policy::{Limits, Policy};
pub use similarity::{
    dense_cosine_nonneg, hybrid_similarity_row, lexical_similarity_postings, sparse_cosine,
};
pub use transcript::{parse_plain_text, parse_timestamp_ms, parse_webvtt};
pub use wire::{
    decode_align_request, decode_policy, decode_slides, encode_alignment_result, encode_sidecar,
    format_json, parse_json, AlignRequest, JsonValue, SCHEMA_VERSION,
};
