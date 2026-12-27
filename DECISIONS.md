# Architecture Decisions

## ADR-001: Zero-dependency pure `std` Rust core and custom JSON codec
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Keep `[dependencies]` empty in `Cargo.toml` and implement a strict, bounded RFC 8259 JSON parser/serializer in `src/wire.rs`.
- **Rationale:** Offline deterministic builds with zero supply-chain drift, fast clean compilation, and predictable memory/recursion bounds on untrusted inputs.
- **Alternatives considered:** Adding `serde` / `serde_json` or external CLI parsers; rejected to preserve a zero-dependency crate footprint.

## ADR-002: Clean offline extended-margin PDF writer and JSON sidecar
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Never overwrite source PDFs; inspect minimal PDF markers defensively (rejecting encrypted/malformed inputs and flagging digital signatures), emit an extended-margin PDF (`%PDF-1.4`) containing wrapped cue notes plus continuation pages, and always emit a structured JSON sidecar via atomic temp-file write and rename.
- **Rationale:** Avoids implementing an unrestricted arbitrary-PDF object rewriter while ensuring zero annotation overflow, safe untrusted-input handling, and reproducible verification.
- **Alternatives considered:** Embedding a large PDF parsing crate or modifying input PDFs in place; rejected to honor offline safety and zero-dependency guarantees.

## ADR-003: Asymmetric DTW with prefix minima and tie-break order
- **Status:** Accepted
- **Date:** 2026-12-27
- **Summary:** Align `M` cues to `N` slides with `C(i, j) = 1 - S(i, j)`, nonnegative `lambda_stay` / `lambda_skip`, prefix-minima skip transitions, deterministic tie-breaking (`stay`, `advance`, `skip`, lowest predecessor index), optional diagonal banding with automatic unrestricted fallback, and unresolved marking below `min_similarity`.
- **Rationale:** Exact `O(MN)` dynamic programming yields monotone slide assignments with trailing unused slides allowed and exact equivalence against an exhaustive predecessor oracle.
- **Alternatives considered:** Greedy per-cue argmax (violates monotonicity and flickers on repeated slides) and classic symmetric DTW (forces matching every slide).
