"""Seeded benchmark and equivalence verifier comparing pure-Python vs Rust CLI."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_SCRIPT = Path(__file__).resolve().parent / "baseline.py"
RUST_BIN = REPO_ROOT / "target" / "release" / "slidespeak"
RESULTS_DIR = Path(__file__).resolve().parent / "results"


def _make_lecture(
    seed: int,
    num_slides: int,
    cues_per_slide: int,
    skip_stride: int,
    noise_rate: float,
    repeat_stride: int,
) -> tuple[dict[str, Any], list[int | None]]:
    rng = random.Random(seed)
    shared_terms = [f"system_{k}" for k in range(12)]
    noise_terms = [f"aside_{k}" for k in range(25)]

    slides: list[dict[str, Any]] = []
    slide_topic_words: list[list[str]] = []
    for p in range(num_slides):
        if repeat_stride > 0 and p > 0 and p % repeat_stride == 0:
            # Repeated slide phrasing tests monotone tie stability.
            words = list(slide_topic_words[p - 1]) + [f"part_{p}"]
        else:
            unique = [f"topic_{p}_term_{k}" for k in range(10)]
            shared = rng.sample(shared_terms, 3)
            words = unique + shared
        slide_topic_words.append(words)
        slides.append(
            {
                "page": p,
                "text": " ".join(words),
                "width_pt": 720.0,
                "height_pt": 405.0,
                "rotation_deg": 0,
            }
        )

    cues: list[dict[str, Any]] = []
    labels: list[int | None] = []
    t_ms = 0
    for p in range(num_slides):
        if skip_stride > 0 and p % skip_stride == skip_stride - 1 and p + 1 < num_slides:
            continue
        for c_idx in range(cues_per_slide):
            if rng.random() < noise_rate:
                text = " ".join(rng.sample(noise_terms, 5))
                label: int | None = None
            else:
                picked = rng.sample(slide_topic_words[p], min(6, len(slide_topic_words[p])))
                extra = rng.sample(noise_terms, 1)
                text = " ".join(picked + extra)
                label = p
            cues.append(
                {
                    "index": len(cues),
                    "start_ms": t_ms,
                    "end_ms": t_ms + 3000,
                    "text": text,
                }
            )
            labels.append(label)
            t_ms += 3000

    # Leave trailing slides unused on purpose.
    payload = {
        "schema_version": 1,
        "slides": slides,
        "cues": cues,
        "policy": {
            "lambda_stay": 0.125,
            "lambda_skip": 0.2,
            "alpha": 0.5,
            "min_similarity": 0.08,
        },
    }
    return payload, labels


def _run_subprocess_timed(cmd: list[str]) -> tuple[float, int, str]:
    with (
        tempfile.TemporaryFile(mode="w+", encoding="utf-8") as out_f,
        tempfile.TemporaryFile(mode="w+", encoding="utf-8") as err_f,
    ):
        t0 = time.perf_counter_ns()
        proc = subprocess.Popen(cmd, stdout=out_f, stderr=err_f)
        _, status, rusage = os.wait4(proc.pid, 0)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        out_f.seek(0)
        err_f.seek(0)
        stdout = out_f.read()
        stderr = err_f.read()
    if os.WIFEXITED(status) and os.WEXITSTATUS(status) != 0:
        raise RuntimeError(f"command failed ({cmd}): {stderr.strip()}")
    if not os.WIFEXITED(status):
        raise RuntimeError(f"command terminated abnormally ({cmd})")
    # On macOS ru_maxrss is bytes; on Linux it is kilobytes.
    rss_bytes = int(rusage.ru_maxrss) if sys.platform == "darwin" else int(rusage.ru_maxrss) * 1024
    return elapsed_ms, rss_bytes, stdout


def _percentile(samples: list[float], pct: float) -> float:
    ordered = sorted(samples)
    if not ordered:
        return 0.0
    pos = (len(ordered) - 1) * pct
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return ordered[lo]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo)


def _accuracy(assignments: list[dict[str, Any]], labels: list[int | None]) -> float:
    total = 0
    correct = 0
    for a, label in zip(assignments, labels):
        if label is None:
            continue
        total += 1
        if a["resolved"] and a["page_index"] == label:
            correct += 1
    return (correct / total) if total else 1.0


def _measure_core_build_ms() -> float:
    with tempfile.TemporaryDirectory(prefix="slidespeak-corebuild-") as target_tmp:
        t0 = time.perf_counter_ns()
        res = subprocess.run(
            [
                "cargo",
                "build",
                "--lib",
                "--no-default-features",
                "--locked",
                "--target-dir",
                target_tmp,
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"core lib build failed: {res.stderr.strip()}")
        return (time.perf_counter_ns() - t0) / 1_000_000.0


def _cpu_model() -> str:
    if sys.platform == "darwin":
        res = subprocess.run(
            ["sysctl", "-n", "machdep.cpu.brand_string"],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    return platform.processor() or "unknown"


def _tool_version(cmd: list[str]) -> str:
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return (res.stdout or res.stderr).strip().splitlines()[0] if res.returncode == 0 else "unknown"


def run_benchmark(seed: int, warmups: int, reps: int, write_results: bool) -> dict[str, Any]:
    if not RUST_BIN.is_file():
        raise FileNotFoundError(f"release binary missing at {RUST_BIN}; run `cargo build --release --locked`")

    workloads = [
        ("small", 24, 3, 6, 0.10, 7),
        ("medium", 60, 4, 5, 0.12, 9),
        ("large", 120, 5, 7, 0.10, 11),
    ]
    digest = hashlib.sha256()
    results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="slidespeak-bench-") as tmp:
        for idx, (name, n_slides, cues_per, skip_s, noise_r, repeat_s) in enumerate(workloads):
            payload, labels = _make_lecture(
                seed + idx, n_slides, cues_per, skip_s, noise_r, repeat_s
            )
            raw_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            digest.update(raw_json.encode("utf-8"))
            req_path = Path(tmp) / f"{name}.json"
            req_path.write_text(raw_json, encoding="utf-8")

            py_cmd = [sys.executable, str(BASELINE_SCRIPT), str(req_path)]
            rs_cmd = [str(RUST_BIN), "align", "--input", str(req_path)]

            # Verify exact path and score agreement before accepting timing samples.
            _, _, py_out = _run_subprocess_timed(py_cmd)
            _, _, rs_out = _run_subprocess_timed(rs_cmd)
            py_res = json.loads(py_out)
            rs_res = json.loads(rs_out)
            py_path = [a["page_index"] for a in py_res["assignments"]]
            rs_path = [a["page_index"] for a in rs_res["assignments"]]
            score_diff = abs(float(py_res["total_cost"]) - float(rs_res["total_cost"]))
            if py_path != rs_path:
                raise AssertionError(f"{name}: path mismatch (py={py_path[:10]} rs={rs_path[:10]})")
            if score_diff > 1e-9:
                raise AssertionError(f"{name}: score diff {score_diff} > 1e-9")
            for pa, ra in zip(py_res["assignments"], rs_res["assignments"]):
                if abs(pa["similarity"] - ra["similarity"]) > 1e-9:
                    raise AssertionError(f"{name}: cue similarity drift > 1e-9")

            # Warmups
            for _ in range(warmups):
                _run_subprocess_timed(py_cmd)
                _run_subprocess_timed(rs_cmd)

            py_times: list[float] = []
            rs_times: list[float] = []
            py_rss: list[int] = []
            rs_rss: list[int] = []
            for _ in range(reps):
                pt, pr, _ = _run_subprocess_timed(py_cmd)
                rt, rr, _ = _run_subprocess_timed(rs_cmd)
                py_times.append(pt)
                py_rss.append(pr)
                rs_times.append(rt)
                rs_rss.append(rr)

            py_med = _percentile(py_times, 0.5)
            rs_med = _percentile(rs_times, 0.5)
            speedup = py_med / rs_med if rs_med > 0 else 0.0
            results.append(
                {
                    "workload": name,
                    "slides": n_slides,
                    "cues": len(payload["cues"]),
                    "exact_path_match": True,
                    "max_score_diff": score_diff,
                    "accuracy": round(_accuracy(rs_res["assignments"], labels), 4),
                    "python_median_ms": round(py_med, 3),
                    "python_p95_ms": round(_percentile(py_times, 0.95), 3),
                    "python_peak_rss_kib": round(max(py_rss) / 1024.0, 1),
                    "rust_median_ms": round(rs_med, 3),
                    "rust_p95_ms": round(_percentile(rs_times, 0.95), 3),
                    "rust_peak_rss_kib": round(max(rs_rss) / 1024.0, 1),
                    "speedup": round(speedup, 2),
                }
            )

    core_build_ms = round(_measure_core_build_ms(), 2)
    report = {
        "seed": seed,
        "warmups": warmups,
        "measured_reps": reps,
        "build_profile": "release",
        "fixture_sha256": digest.hexdigest(),
        "environment": {
            "cpu": _cpu_model(),
            "os": f"{platform.system()} {platform.release()} {platform.machine()}",
            "rustc": _tool_version(["rustc", "--version"]),
            "python": platform.python_version(),
        },
        "core_lib_build_ms": core_build_ms,
        "workloads": results,
    }

    if write_results:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / f"bench_seed{seed}.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        lines = [
            f"# Benchmark results (seed {seed})",
            "",
            f"- CPU: `{report['environment']['cpu']}`",
            f"- OS: `{report['environment']['os']}`",
            f"- Compiler: `{report['environment']['rustc']}`",
            f"- Python: `{report['environment']['python']}`",
            f"- Protocol: `{warmups}` warmups, `{reps}` measured subprocess runs per workload",
            f"- Fixture SHA-256: `{report['fixture_sha256']}`",
            f"- Core lib build (`cargo build --lib --no-default-features --locked`): `{core_build_ms} ms`",
            "",
            "| Workload | Slides × Cues | Python med (ms) | Rust med (ms) | Speedup | Accuracy | Max Δscore |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for w in results:
            lines.append(
                f"| {w['workload']} | {w['slides']}×{w['cues']} | "
                f"{w['python_median_ms']:.3f} | {w['rust_median_ms']:.3f} | "
                f"{w['speedup']:.2f}× | {w['accuracy']:.4f} | {w['max_score_diff']:.2e} |"
            )
        (RESULTS_DIR / f"bench_seed{seed}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--warmups", type=int, default=3)
    parser.add_argument("--reps", type=int, default=15)
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--write-results", action="store_true")
    args = parser.parse_args()

    report = run_benchmark(args.seed, args.warmups, args.reps, args.write_results)
    if args.verify:
        for w in report["workloads"]:
            assert w["exact_path_match"] is True
            assert w["max_score_diff"] <= 1e-9
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
