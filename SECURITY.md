# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| 0.2.x | Yes |
| < 0.2 | No |

## Threat Model & Hardening Invariants

SlideSpeak processes untrusted JSON requests, WebVTT/plain-text transcripts, and PDF byte streams offline without executing scripts or fetching remote resources.

The following invariants are enforced across parsing, indexing, alignment, and rendering:

- **Bounded Parsing & Allocation**: JSON inputs are bounded by `max_json_bytes` and `max_json_depth` before traversal. Transcript inputs and slide texts are bounded by `max_text_bytes`.
- **Linear-Time Text Wrapping**: `wrap_text_lines` and `wrap_text_lines_bounded` track cumulative glyph widths incrementally in linear time and enforce `DEFAULT_MAX_WRAP_BYTES` and `DEFAULT_MAX_WRAP_LINES` before allocation and line pushes.
- **Pre-Allocation Token Budgets**: `tokenize` and `tokenize_bounded` check `max_tokens` before starting a new token and enforce `DEFAULT_MAX_TOKEN_BYTES` during Unicode lowercase expansion.
- **Finite Geometry & Non-Overflow**: `Rect::validate` rejects non-finite coordinates, non-positive dimensions, and overflowing right/top edges (`x + width`, `y + height`). Layout and PDF rendering reject non-finite canvas dimensions and non-positive font sizes.
- **Read-Only Source PDF & Atomic Output**: Source PDFs are inspected read-only (rejecting `/Encrypt` documents and flagging `/JavaScript`, `/URI`, `/Launch`, `/OpenAction`, and `/Sig`). Outputs refuse to overwrite input paths and are written atomically via sibling temp files.
- **Strict CLI Flag Parsing**: `parse_flags` rejects unknown flags, duplicate flags, recognized flag names in value positions, and empty `--key=` values.

## Reporting a Vulnerability

Please report security issues privately through GitHub Security Advisories for `anuragmanoj/slideSpeak` rather than opening a public issue. Include a minimal reproduction input and the expected vs. observed behavior.
