use std::collections::BTreeMap;
use std::env;
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use slidespeak::{
    align_deck, atomic_write_bytes, build_notes, decode_align_request, decode_policy,
    decode_slides, encode_alignment_result, encode_sidecar, ensure_distinct_output, format_json,
    inspect_pdf_bytes, parse_json, parse_plain_text, parse_webvtt, render_annotated_pdf,
    AlignRequest, JsonValue, Limits, PdfInspection, Policy, SlideSpeakError, SCHEMA_VERSION,
};

fn read_bounded(
    path: &Path,
    max_bytes: usize,
    kind: &'static str,
) -> Result<Vec<u8>, SlideSpeakError> {
    let file = File::open(path).map_err(|e| SlideSpeakError::Io(e.to_string()))?;
    let cap = (max_bytes as u64).saturating_add(1);
    let mut bytes = Vec::new();
    file.take(cap)
        .read_to_end(&mut bytes)
        .map_err(|e| SlideSpeakError::Io(e.to_string()))?;
    if bytes.len() > max_bytes {
        return Err(SlideSpeakError::LimitExceeded {
            kind,
            limit: max_bytes,
            actual: bytes.len(),
        });
    }
    Ok(bytes)
}

fn read_utf8_bounded(
    path: &Path,
    max_bytes: usize,
    kind: &'static str,
) -> Result<String, SlideSpeakError> {
    let bytes = read_bounded(path, max_bytes, kind)?;
    String::from_utf8(bytes)
        .map_err(|_| SlideSpeakError::InvalidInput("file is not valid UTF-8".to_string()))
}

fn parse_flags(
    args: &[String],
    allowed: &[&str],
) -> Result<BTreeMap<String, String>, SlideSpeakError> {
    let mut map = BTreeMap::new();
    let mut i = 0usize;
    while i < args.len() {
        let arg = &args[i];
        if !arg.starts_with("--") {
            return Err(SlideSpeakError::InvalidInput(format!(
                "unexpected positional argument: {arg}"
            )));
        }
        if let Some((key, val)) = arg.split_once('=') {
            if !allowed.contains(&key) {
                return Err(SlideSpeakError::InvalidInput(format!(
                    "unknown flag for subcommand: {key}"
                )));
            }
            if map.contains_key(key) {
                return Err(SlideSpeakError::InvalidInput(format!(
                    "duplicate flag: {key}"
                )));
            }
            if val.is_empty() {
                return Err(SlideSpeakError::InvalidInput(format!(
                    "missing value for flag {key}"
                )));
            }
            map.insert(key.to_string(), val.to_string());
            i += 1;
            continue;
        }
        let key = arg;
        if !allowed.contains(&key.as_str()) {
            return Err(SlideSpeakError::InvalidInput(format!(
                "unknown flag for subcommand: {key}"
            )));
        }
        if map.contains_key(key) {
            return Err(SlideSpeakError::InvalidInput(format!(
                "duplicate flag: {key}"
            )));
        }
        let val = args.get(i + 1).ok_or_else(|| {
            SlideSpeakError::InvalidInput(format!("missing value for flag {key}"))
        })?;
        if allowed.contains(&val.as_str()) {
            return Err(SlideSpeakError::InvalidInput(format!(
                "missing value for flag {key}"
            )));
        }
        map.insert(key.clone(), val.clone());
        i += 2;
    }
    Ok(map)
}

fn collect_input_paths(flags: &BTreeMap<String, String>) -> Vec<PathBuf> {
    [
        "--input",
        "--slides",
        "--transcript",
        "--policy",
        "--source-pdf",
    ]
    .iter()
    .filter_map(|k| flags.get(*k).map(PathBuf::from))
    .collect()
}

fn ensure_distinct_from_inputs(inputs: &[PathBuf], output: &Path) -> Result<(), SlideSpeakError> {
    for inp in inputs {
        ensure_distinct_output(Some(inp.as_path()), output)?;
    }
    Ok(())
}

fn load_request(
    flags: &BTreeMap<String, String>,
    limits: &Limits,
) -> Result<AlignRequest, SlideSpeakError> {
    if let Some(input_path) = flags.get("--input") {
        let text = read_utf8_bounded(Path::new(input_path), limits.max_json_bytes, "json_bytes")?;
        let val = parse_json(&text, limits.max_json_bytes, limits.max_json_depth)?;
        return decode_align_request(&val, limits);
    }
    let slides_path = flags.get("--slides").ok_or_else(|| {
        SlideSpeakError::InvalidInput(
            "provide --input or both --slides and --transcript".to_string(),
        )
    })?;
    let transcript_path = flags.get("--transcript").ok_or_else(|| {
        SlideSpeakError::InvalidInput("provide --transcript with --slides".to_string())
    })?;
    let slides_txt =
        read_utf8_bounded(Path::new(slides_path), limits.max_json_bytes, "json_bytes")?;
    let slides_val = parse_json(&slides_txt, limits.max_json_bytes, limits.max_json_depth)?;
    let slides = decode_slides(&slides_val, limits)?;

    let tr_txt = read_utf8_bounded(
        Path::new(transcript_path),
        limits.max_text_bytes,
        "transcript_bytes",
    )?;
    let cues = if tr_txt
        .trim_start_matches('\u{FEFF}')
        .trim_start()
        .starts_with("WEBVTT")
        || transcript_path.to_lowercase().ends_with(".vtt")
    {
        parse_webvtt(&tr_txt, limits)?
    } else {
        parse_plain_text(&tr_txt, 5_000, limits)?
    };

    let policy = match flags.get("--policy") {
        Some(p_path) => {
            let p_txt = read_utf8_bounded(Path::new(p_path), limits.max_json_bytes, "json_bytes")?;
            let p_val = parse_json(&p_txt, limits.max_json_bytes, limits.max_json_depth)?;
            decode_policy(&p_val, *limits)?
        }
        None => Policy {
            limits: *limits,
            ..Policy::default()
        },
    };
    Ok(AlignRequest {
        slides,
        cues,
        policy,
    })
}

fn inspect_optional_pdf(
    flags: &BTreeMap<String, String>,
    limits: &Limits,
) -> Result<(Option<PathBuf>, Option<PdfInspection>), SlideSpeakError> {
    let Some(raw) = flags.get("--source-pdf") else {
        return Ok((None, None));
    };
    let path = PathBuf::from(raw);
    let bytes = read_bounded(&path, limits.max_pdf_bytes, "pdf_bytes")?;
    let insp = inspect_pdf_bytes(&bytes, limits.max_pdf_bytes)?;
    Ok((Some(path), Some(insp)))
}

fn parse_f64_flag(
    flags: &BTreeMap<String, String>,
    key: &str,
    default: f64,
) -> Result<f64, SlideSpeakError> {
    match flags.get(key) {
        None => Ok(default),
        Some(raw) => {
            let v: f64 = raw.parse().map_err(|_| {
                SlideSpeakError::InvalidInput(format!("invalid float for {key}: {raw}"))
            })?;
            if !v.is_finite() {
                return Err(SlideSpeakError::NonFiniteValue("cli_flag"));
            }
            Ok(v)
        }
    }
}

fn run_cli(args: &[String]) -> Result<(), SlideSpeakError> {
    let Some(cmd) = args.first() else {
        print_help();
        return Ok(());
    };
    if cmd == "--help" || cmd == "-h" {
        print_help();
        return Ok(());
    }
    let limits = Limits::default();

    match cmd.as_str() {
        "align" => {
            let flags = parse_flags(
                &args[1..],
                &[
                    "--input",
                    "--slides",
                    "--transcript",
                    "--policy",
                    "--output",
                ],
            )?;
            let inputs = collect_input_paths(&flags);
            let req = load_request(&flags, &limits)?;
            let result = align_deck(&req.slides, &req.cues, &req.policy)?;
            let json = encode_alignment_result(&result, req.slides.len())?;
            if let Some(out) = flags.get("--output") {
                let out_path = Path::new(out);
                ensure_distinct_from_inputs(&inputs, out_path)?;
                atomic_write_bytes(out_path, json.as_bytes())?;
            } else {
                println!("{json}");
            }
            Ok(())
        }
        "annotate" => {
            let flags = parse_flags(
                &args[1..],
                &[
                    "--input",
                    "--slides",
                    "--transcript",
                    "--policy",
                    "--source-pdf",
                    "--output-pdf",
                    "--output-json",
                    "--margin-pt",
                    "--padding-pt",
                    "--font-size-pt",
                ],
            )?;
            let inputs = collect_input_paths(&flags);
            let req = load_request(&flags, &limits)?;
            let (_src_pdf, insp) = inspect_optional_pdf(&flags, &limits)?;
            let out_pdf = flags
                .get("--output-pdf")
                .ok_or_else(|| SlideSpeakError::InvalidInput("missing --output-pdf".to_string()))?;
            let out_json = flags.get("--output-json").ok_or_else(|| {
                SlideSpeakError::InvalidInput("missing --output-json".to_string())
            })?;
            let out_pdf_path = Path::new(out_pdf);
            let out_json_path = Path::new(out_json);
            ensure_distinct_from_inputs(&inputs, out_pdf_path)?;
            ensure_distinct_from_inputs(&inputs, out_json_path)?;
            ensure_distinct_output(Some(out_pdf_path), out_json_path)?;

            let margin_pt = parse_f64_flag(&flags, "--margin-pt", 220.0)?;
            let padding_pt = parse_f64_flag(&flags, "--padding-pt", 12.0)?;
            let font_size_pt = parse_f64_flag(&flags, "--font-size-pt", 9.0)?;

            let result = align_deck(&req.slides, &req.cues, &req.policy)?;
            let notes = build_notes(
                &req.slides,
                &req.cues,
                &result,
                margin_pt,
                padding_pt,
                font_size_pt,
                req.policy.limits.max_note_chars,
            )?;
            let pdf_bytes =
                render_annotated_pdf(&req.slides, &notes, margin_pt, padding_pt, font_size_pt)?;
            let sidecar = encode_sidecar(
                &result,
                req.slides.len(),
                &notes,
                font_size_pt,
                insp.as_ref(),
            )?;
            atomic_write_bytes(out_pdf_path, &pdf_bytes)?;
            atomic_write_bytes(out_json_path, sidecar.as_bytes())?;
            Ok(())
        }
        "validate" => {
            let flags = parse_flags(
                &args[1..],
                &[
                    "--input",
                    "--slides",
                    "--transcript",
                    "--policy",
                    "--source-pdf",
                ],
            )?;
            let req = load_request(&flags, &limits)?;
            let (_src_pdf, insp) = inspect_optional_pdf(&flags, &limits)?;
            let mut report = BTreeMap::new();
            report.insert(
                "schema_version".to_string(),
                JsonValue::Number(SCHEMA_VERSION as f64),
            );
            report.insert("valid".to_string(), JsonValue::Bool(true));
            report.insert(
                "slide_count".to_string(),
                JsonValue::Number(req.slides.len() as f64),
            );
            report.insert(
                "cue_count".to_string(),
                JsonValue::Number(req.cues.len() as f64),
            );
            if let Some(i) = insp {
                report.insert(
                    "pdf_page_count".to_string(),
                    JsonValue::Number(i.page_count as f64),
                );
                report.insert(
                    "pdf_has_signature".to_string(),
                    JsonValue::Bool(i.has_signature),
                );
                report.insert(
                    "pdf_has_external_actions".to_string(),
                    JsonValue::Bool(i.has_external_actions),
                );
            }
            println!("{}", format_json(&JsonValue::Object(report))?);
            Ok(())
        }
        other => Err(SlideSpeakError::InvalidInput(format!(
            "unknown subcommand '{other}' (expected align, annotate, or validate)"
        ))),
    }
}

fn print_help() {
    println!(
        "slidespeak {}\n\nUsage:\n  \
         slidespeak align (--input FILE | --slides FILE --transcript FILE [--policy FILE]) [--output FILE]\n  \
         slidespeak annotate (--input FILE | --slides FILE --transcript FILE [--policy FILE]) [--source-pdf FILE] --output-pdf FILE --output-json FILE [--margin-pt N] [--padding-pt N] [--font-size-pt N]\n  \
         slidespeak validate (--input FILE | --slides FILE --transcript FILE [--policy FILE]) [--source-pdf FILE]",
        env!("CARGO_PKG_VERSION")
    );
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();
    match run_cli(&args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("error: {err}");
            ExitCode::FAILURE
        }
    }
}
