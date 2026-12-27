# slideSpeak

Offline, deterministic slide-to-transcript alignment and extended-margin PDF annotation written in zero-dependency Rust 2021.

```text
PDF + WebVTT -> Extract -> Vectorize -> Align -> Annotate -> PDF + JSON
```

## Design Highlights
- **Zero dependencies:** Pure `std` Rust (`[dependencies]` empty), custom bounded RFC 8259 JSON codec (`src/wire.rs`).
- **Deterministic alignment:** Sparse TF-IDF with postings, optional hybrid dense cosine, and asymmetric DTW with prefix minima and fixed tie-breaking (`stay`, `advance`, `skip`, lowest predecessor).
- **Safe offline PDF output:** Extended-margin PDF writer with deterministic wrapping, continuation pages, JSON sidecar, atomic temp-file write + rename, and source-file protection.

## Verification
```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
python3 benchmarks/bench.py --seed 42 --verify
```

Status: bootstrapping milestones `#1` through `#6`.
