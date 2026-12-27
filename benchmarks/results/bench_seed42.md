# Benchmark results (seed 42)

- CPU: `Apple M4 Max`
- OS: `Darwin 27.2.0 arm64`
- Compiler: `rustc 1.96.0 (ac68faa20 2026-05-25) (Homebrew)`
- Python: `3.12.7`
- Protocol: `3` warmups, `15` measured subprocess runs per workload
- Fixture SHA-256: `01d2a83200e0d90ac4fba431d0bdecbb6f1569547dc82744493702f9e0881dfe`
- Core lib build (`cargo build --lib --no-default-features --locked`): `523.25 ms`

| Workload | Slides × Cues | Python med (ms) | Rust med (ms) | Speedup | Accuracy | Max Δscore |
|---|---:|---:|---:|---:|---:|---:|
| small | 24×63 | 26.392 | 3.635 | 7.26× | 0.9286 | 3.55e-15 |
| medium | 60×196 | 45.461 | 4.159 | 10.93× | 0.9634 | 2.13e-14 |
| large | 120×515 | 207.021 | 5.588 | 37.04× | 0.9613 | 5.68e-14 |
