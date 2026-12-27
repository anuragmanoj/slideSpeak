pub mod domain;
pub mod features;
pub mod policy;
pub mod transcript;

pub use domain::{
    validate_cues, validate_deck, validate_embedding, Alignment, AlignmentResult, Cue, Embedding,
    Features, Note, Rect, Slide, SlideSpeakError,
};
pub use features::{tokenize, TfIdfIndex};
pub use policy::{Limits, Policy};
pub use transcript::{parse_plain_text, parse_timestamp_ms, parse_webvtt};
