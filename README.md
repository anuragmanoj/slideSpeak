# slideSpeak

Offline, deterministic slide-to-transcript alignment and extended-margin PDF annotation written in zero-dependency Rust 2021.

```text
PDF + WebVTT -> Extract -> Vectorize -> Align -> Annotate -> PDF + JSON
```

## Design Highlights
- **Zero dependencies:** Pure `std` Rust (`[dependencies]` empty) with a bounded RFC 8259 JSON codec (`src/wire.rs`).
- **Deterministic alignment:** Slide-fitted TF-IDF with sorted postings, optional hybrid dense cosine, and asymmetric DTW using prefix minima (near-tie direct re-evaluation), fixed tie-breaking (`stay`, `advance`, `skip`, lowest predecessor), and banded fallback.
- **Safe offline PDF output:** Read-only defensive inspection (rejects `/Encrypt` and malformed inputs, flags `/Sig` and inert scripts/URIs), minimal extended-margin `%PDF-1.4` writer with AFM-bounded wrapping and continuation pages, JSON sidecar, and atomic temp-file write + rename that refuses overwriting any active input path.

## CLI Usage
```bash
cargo build --release --locked

# Validate input JSON (and optional source PDF)
./target/release/slidespeak validate --input tests/fixtures/lecture_basic.json

# Align slides and cues to deterministic JSON
./target/release/slidespeak align --input tests/fixtures/lecture_basic.json --output out.json

# Annotate with extended margins and emit JSON sidecar (never overwrites source PDF)
./target/release/slidespeak annotate \
  --input tests/fixtures/lecture_basic.json \
  --output-pdf annotated.pdf \
  --output-json sidecar.json
```

## Python Wrapper
```python
from pathlib import Path
from python.slidespeak import SlideSpeakClient
import json

client = SlideSpeakClient("./target/release/slidespeak")
payload = json.loads(Path("tests/fixtures/lecture_basic.json").read_text(encoding="utf-8"))
result = client.align_payload(payload)
print(result["total_cost"], len(result["assignments"]))
```

## Verified Benchmark (`seed 42`, Apple M4 Max, `rustc 1.96.0`, Python `3.12.7`)
3 warmups + 15 measured subprocess invocations per workload, including startup and JSON serialization. Clean core library build (`cargo build --lib --no-default-features --locked`): `523.25 ms`.

| Workload | Slides x Cues | Python med (ms) | Rust med (ms) | Speedup | Accuracy | Max score diff |
|---|---:|---:|---:|---:|---:|---:|
| small | 24x63 | 26.392 | 3.635 | 7.26x | 0.9286 | 3.55e-15 |
| medium | 60x196 | 45.461 | 4.159 | 10.93x | 0.9634 | 2.13e-14 |
| large | 120x515 | 207.021 | 5.588 | 37.04x | 0.9613 | 5.68e-14 |

Full evidence: `benchmarks/results/bench_seed42.json` and `benchmarks/results/bench_seed42.md`.

## Verification
```bash
cargo fmt --all -- --check
cargo clippy --locked --all-targets --all-features -- -D warnings
cargo test --locked --all-features
cargo build --release --locked
python3 benchmarks/bench.py --seed 42 --verify
```
