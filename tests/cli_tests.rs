use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::{SystemTime, UNIX_EPOCH};

use slidespeak::{parse_json, Limits};

fn temp_dir(tag: &str) -> PathBuf {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "slidespeak-cli-{tag}-{}-{stamp}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("mkdir");
    dir
}

fn bin_path() -> &'static str {
    env!("CARGO_BIN_EXE_slidespeak")
}

#[test]
fn cli_align_validate_and_annotate_preserve_source_pdf() {
    let dir = temp_dir("flow");
    let req = dir.join("req.json");
    let src_pdf = dir.join("source.pdf");
    let out_pdf = dir.join("annotated.pdf");
    let out_json = dir.join("sidecar.json");

    let payload = r#"{
        "schema_version": 1,
        "slides": [
            {"page": 0, "text": "intro architecture overview", "width_pt": 720, "height_pt": 405},
            {"page": 1, "text": "alignment prefix minima dp", "width_pt": 720, "height_pt": 405}
        ],
        "cues": [
            {"start_ms": 0, "end_ms": 2000, "text": "architecture overview"},
            {"start_ms": 2000, "end_ms": 4000, "text": "prefix minima alignment"}
        ],
        "policy": {"lambda_stay": 0.1, "lambda_skip": 0.2, "min_similarity": 0.1}
    }"#;
    fs::write(&req, payload).expect("write req");
    let original_pdf = b"%PDF-1.4\n1 0 obj << /Type /Page >> endobj\n%%EOF\n";
    fs::write(&src_pdf, original_pdf).expect("write src pdf");

    let validate = Command::new(bin_path())
        .args([
            "validate",
            "--input",
            req.to_str().unwrap(),
            "--source-pdf",
            src_pdf.to_str().unwrap(),
        ])
        .output()
        .expect("validate");
    assert!(validate.status.success());

    let align = Command::new(bin_path())
        .args(["align", "--input", req.to_str().unwrap()])
        .output()
        .expect("align");
    assert!(align.status.success());
    let parsed = parse_json(
        std::str::from_utf8(&align.stdout).unwrap().trim(),
        1024 * 1024,
        16,
    )
    .expect("json");
    assert_eq!(
        parsed.as_object().unwrap()["schema_version"].as_u64(),
        Some(1)
    );

    let annotate = Command::new(bin_path())
        .args([
            "annotate",
            "--input",
            req.to_str().unwrap(),
            "--source-pdf",
            src_pdf.to_str().unwrap(),
            "--output-pdf",
            out_pdf.to_str().unwrap(),
            "--output-json",
            out_json.to_str().unwrap(),
        ])
        .output()
        .expect("annotate");
    assert!(annotate.status.success());
    assert_eq!(fs::read(&src_pdf).unwrap(), original_pdf);
    let sidecar_txt = fs::read_to_string(&out_json).unwrap();
    let sidecar = parse_json(&sidecar_txt, Limits::default().max_json_bytes, 32).unwrap();
    assert_eq!(
        sidecar.as_object().unwrap()["annotation_overflow"].as_u64(),
        Some(0)
    );
    assert!(fs::read(&out_pdf).unwrap().starts_with(b"%PDF-1.4"));

    // Refuse overwriting source PDF.
    let overwrite = Command::new(bin_path())
        .args([
            "annotate",
            "--input",
            req.to_str().unwrap(),
            "--source-pdf",
            src_pdf.to_str().unwrap(),
            "--output-pdf",
            src_pdf.to_str().unwrap(),
            "--output-json",
            out_json.to_str().unwrap(),
        ])
        .output()
        .expect("overwrite");
    assert!(!overwrite.status.success());
    assert_eq!(fs::read(&src_pdf).unwrap(), original_pdf);

    // Refuse overwriting request input via align --output.
    let req_clobber = Command::new(bin_path())
        .args([
            "align",
            "--input",
            req.to_str().unwrap(),
            "--output",
            req.to_str().unwrap(),
        ])
        .output()
        .expect("req clobber");
    assert!(!req_clobber.status.success());
    assert_eq!(fs::read_to_string(&req).unwrap(), payload);

    // Reject duplicate and unknown CLI flags.
    let dup_flag = Command::new(bin_path())
        .args([
            "validate",
            "--input",
            req.to_str().unwrap(),
            "--input",
            req.to_str().unwrap(),
        ])
        .output()
        .expect("dup flag");
    assert!(!dup_flag.status.success());

    let unknown_flag = Command::new(bin_path())
        .args(["validate", "--input", req.to_str().unwrap(), "--bogus", "1"])
        .output()
        .expect("unknown flag");
    assert!(!unknown_flag.status.success());

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn wire_parser_enforces_depth_surrogates_and_nonfinite_numbers() {
    assert!(parse_json("{\"a\":\"\\uD83D\\uDE00\"}", 1024, 8).is_ok());
    assert!(parse_json("{\"a\":\"\\uD83D\"}", 1024, 8).is_err());
    assert!(parse_json("1e500", 1024, 8).is_err());
    assert!(parse_json("[[[[[]]]]]", 1024, 2).is_err());
    assert!(parse_json("{\"a\":1,}", 1024, 8).is_err());
}
