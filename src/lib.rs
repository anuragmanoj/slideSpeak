pub mod domain;
pub mod policy;

pub use domain::{
    validate_cues, validate_deck, validate_embedding, Alignment, AlignmentResult, Cue, Embedding,
    Features, Note, Rect, Slide, SlideSpeakError,
};
pub use policy::{Limits, Policy};
