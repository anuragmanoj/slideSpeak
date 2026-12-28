use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use slidespeak::{
    compute_page_layout, inspect_pdf_bytes, measure_text_pt, parse_json, parse_timestamp_ms,
    parse_webvtt, render_annotated_pdf, tokenize, tokenize_bounded, wrap_text_lines,
    wrap_text_lines_bounded, Limits, Rect, Slide, SlideSpeakError, DEFAULT_MAX_TOKEN_BYTES,
    DEFAULT_MAX_WRAP_LINES,
};

fn temp_dir(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "slidespeak-adv-{tag}-{}-{stamp}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_slidespeak")
}

#[test]
fn wrap_long_token_linear() {
    let token = "a".repeat(1_000_000);
    let max_width = 500_000.0;
    let font_size = 1.0;

    let started = Instant::now();
    let lines = wrap_text_lines(&token, max_width, font_size).expect("linear wrap");
    assert!(
        started.elapsed().as_secs() < 5,
        "wrap_text_lines took too long: {:?}",
        started.elapsed()
    );
    assert!(lines.len() >= 2);
    assert_eq!(lines.concat(), token);
    for line in &lines {
        assert!(
            measure_text_pt(line, font_size) <= max_width + 1e-6,
            "line width exceeded max_width"
        );
    }

    // Narrow hard-split across many lines also preserves exact content and width bounds.
    let narrow_token = "W".repeat(20_000);
    let narrow_lines = wrap_text_lines(&narrow_token, 40.0, 9.0).expect("narrow wrap");
    assert_eq!(narrow_lines.concat(), narrow_token);
    for line in &narrow_lines {
        assert!(measure_text_pt(line, 9.0) <= 40.0 + 1e-6);
    }
}

#[test]
fn token_zero_budget() {
    let huge = "a".repeat(2_000_000);
    let err = tokenize(&huge, 0).expect_err("zero budget must reject immediately");
    assert_eq!(
        err,
        SlideSpeakError::LimitExceeded {
            kind: "tokens_per_item",
            limit: 0,
            actual: 1,
        }
    );

    // Oversized single token exceeds default per-token byte budget.
    let oversized = "x".repeat(DEFAULT_MAX_TOKEN_BYTES + 1);
    assert!(matches!(
        tokenize(&oversized, 10),
        Err(SlideSpeakError::LimitExceeded {
            kind: "token_bytes",
            ..
        })
    ));

    // Unicode lowercase expansion ('İ' U+0130 -> "i\u{0307}", 3 UTF-8 bytes) respects byte cap.
    let expanding = "\u{0130}".repeat(5);
    assert!(matches!(
        tokenize_bounded(&expanding, 10, 8),
        Err(SlideSpeakError::LimitExceeded {
            kind: "token_bytes",
            limit: 8,
            ..
        })
    ));
}

#[test]
fn wrap_newline_flood() {
    let flood = "\n".repeat(DEFAULT_MAX_WRAP_LINES + 1);
    let err = wrap_text_lines(&flood, 100.0, 9.0).expect_err("newline flood must fail");
    assert_eq!(
        err,
        SlideSpeakError::LimitExceeded {
            kind: "wrap_lines",
            limit: DEFAULT_MAX_WRAP_LINES,
            actual: DEFAULT_MAX_WRAP_LINES + 1,
        }
    );

    let big_input = "a ".repeat(256);
    assert!(matches!(
        wrap_text_lines_bounded(&big_input, 100.0, 9.0, 64, 100),
        Err(SlideSpeakError::LimitExceeded {
            kind: "wrap_input_bytes",
            limit: 64,
            ..
        })
    ));

    // Exhausted max_lines rejects before allocating subsequent lines.
    assert_eq!(
        wrap_text_lines_bounded("hello", 100.0, 9.0, 1024, 0),
        Err(SlideSpeakError::LimitExceeded {
            kind: "wrap_lines",
            limit: 0,
            actual: 1,
        })
    );
    let oversized_second = format!("ok\n{}", "a".repeat(200_000));
    assert_eq!(
        wrap_text_lines_bounded(&oversized_second, 100.0, 9.0, 300_000, 1),
        Err(SlideSpeakError::LimitExceeded {
            kind: "wrap_lines",
            limit: 1,
            actual: 2,
        })
    );
}

#[test]
fn rect_edge_overflow() {
    let horiz = Rect {
        x: f64::MAX,
        y: 0.0,
        width: f64::MAX,
        height: 1.0,
    };
    assert!(matches!(
        horiz.validate(0),
        Err(SlideSpeakError::InvalidDimensions { page: 0, .. })
    ));

    let vert = Rect {
        x: 0.0,
        y: f64::MAX,
        width: 1.0,
        height: f64::MAX,
    };
    assert!(matches!(
        vert.validate(1),
        Err(SlideSpeakError::InvalidDimensions { page: 1, .. })
    ));

    let huge_slide = Slide::new(0, "overflow", f64::MAX, 405.0);
    assert!(matches!(
        compute_page_layout(&huge_slide, f64::MAX, 10.0),
        Err(SlideSpeakError::InvalidDimensions { page: 0, .. })
    ));

    let normal_slide = Slide::new(0, "ok", 720.0, 405.0);
    assert!(matches!(
        render_annotated_pdf(std::slice::from_ref(&normal_slide), &[], 120.0, 10.0, 0.0),
        Err(SlideSpeakError::InvalidInput(_))
    ));
    assert!(matches!(
        render_annotated_pdf(&[normal_slide], &[], 120.0, 10.0, f64::NAN),
        Err(SlideSpeakError::InvalidInput(_))
    ));
}

#[test]
fn cli_missing_flag_value() {
    let out = Command::new(bin_path())
        .args(["align", "--input", "--output"])
        .output()
        .expect("run cli");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("missing value for flag --input"),
        "unexpected stderr: {stderr}"
    );

    let empty_eq = Command::new(bin_path())
        .args(["align", "--input="])
        .output()
        .expect("run cli");
    assert!(!empty_eq.status.success());
    let empty_stderr = String::from_utf8_lossy(&empty_eq.stderr);
    assert!(
        empty_stderr.contains("missing value for flag --input"),
        "unexpected stderr: {empty_stderr}"
    );

    // Explicit --key=value syntax works for valid invocations.
    let dir = temp_dir("eq-flag");
    let req = dir.join("req.json");
    fs::write(
        &req,
        r#"{"schema_version":1,"slides":[{"page":0,"text":"alpha"}],"cues":[{"start_ms":0,"end_ms":1000,"text":"alpha"}]}"#,
    )
    .expect("write req");
    let ok = Command::new(bin_path())
        .args(["validate", &format!("--input={}", req.display())])
        .output()
        .expect("validate --input=...");
    assert!(
        ok.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&ok.stderr)
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn malformed_wire_transcript_and_pdf_never_panic() {
    let hostile_json = [
        "",
        "{\"a\":\x01}",
        "\"\\uD800\\u0041\"",
        "\"\\uDC00\"",
        "[1,2,",
        &"[".repeat(128),
        "1e999999",
    ];
    for sample in hostile_json {
        assert!(parse_json(sample, 4096, 16).is_err());
    }

    let limits = Limits::default();
    let hostile_vtt = [
        "",
        "WEBVTT\n\n99999999999999999999:00:00.000 --> 99999999999999999999:00:01.000\nhi\n",
        "WEBVTT\n\n00:05.000 --> 00:01.000\nreversed\n",
        "WEBVTT\n\n00:00.000 --> 00:01.000\n\n",
    ];
    for sample in hostile_vtt {
        assert!(parse_webvtt(sample, &limits).is_err());
    }
    assert!(parse_timestamp_ms("99999999999999999999:00:00.000").is_err());

    let hostile_pdfs: &[&[u8]] = &[
        b"",
        b"%PDF-1.4",
        b"%PDF-0.9\n%%EOF\n",
        b"%PDF-1.4\n/Encrypt 1 0 R\n%%EOF\n",
    ];
    for sample in hostile_pdfs {
        assert!(inspect_pdf_bytes(sample, 4096).is_err());
    }
}
