use slidespeak::{
    align_matrix, build_notes, compute_exact_dp_table, compute_page_layout,
    compute_prefix_dp_table, count_annotation_overflow, inspect_pdf_bytes, render_annotated_pdf,
    traceback, wrap_text_lines, Cue, Policy, Rect, Slide, SlideSpeakError,
};

#[test]
fn prefix_minima_matches_exact_dp_table_and_path() {
    let sim = vec![
        vec![0.9, 0.2, 0.1, 0.0, 0.0],
        vec![0.1, 0.1, 0.8, 0.2, 0.0],
        vec![0.0, 0.0, 0.7, 0.1, 0.1],
        vec![0.0, 0.0, 0.0, 0.1, 0.9],
    ];
    let policy = Policy {
        lambda_stay: 0.125,
        lambda_skip: 0.25,
        min_similarity: 0.1,
        ..Policy::default()
    };
    let exact = compute_exact_dp_table(&sim, &policy).expect("exact");
    let prefix = compute_prefix_dp_table(&sim, &policy, false).expect("prefix");
    let (p_exact, c_exact) = traceback(&exact).expect("tb exact");
    let (p_prefix, c_prefix) = traceback(&prefix).expect("tb prefix");
    assert_eq!(p_exact, p_prefix);
    assert!((c_exact - c_prefix).abs() <= 1e-12);
}

#[test]
fn banded_dp_runs_and_falls_back_when_unreachable() {
    let sim = vec![
        vec![0.9, 0.1, 0.0, 0.0, 0.0],
        vec![0.1, 0.8, 0.1, 0.0, 0.0],
        vec![0.0, 0.1, 0.8, 0.1, 0.0],
        vec![0.0, 0.0, 0.1, 0.8, 0.1],
    ];
    let policy = Policy {
        lambda_stay: 0.1,
        lambda_skip: 0.2,
        band_width: Some(1),
        ..Policy::default()
    };
    let res = align_matrix(&sim, &policy).expect("banded align");
    assert!(!res.used_unrestricted_fallback);
    assert_eq!(
        res.assignments
            .iter()
            .map(|a| a.page_index)
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );
}

#[test]
fn wrapping_rotation_and_continuation_pages_have_zero_overflow() {
    let mut slide = Slide::new(0, "Overview", 400.0, 120.0);
    slide.rotation_deg = 90;
    slide.crop_box = Some(Rect {
        x: 10.0,
        y: 10.0,
        width: 360.0,
        height: 100.0,
    });
    let layout = compute_page_layout(&slide, 120.0, 10.0).expect("layout");
    assert!((layout.canvas_height_pt - 220.0).abs() < 1e-9);
    assert!(layout.note_rect.y >= 100.0);

    let cues: Vec<Cue> = (0..12)
        .map(|i| Cue {
            index: i,
            start_ms: (i as u64) * 1_000,
            end_ms: (i as u64 + 1) * 1_000,
            text:
                "Long explanatory transcript sentence with supercalifragilisticexpialidocious token"
                    .to_string(),
            embedding: None,
        })
        .collect();
    let sim = vec![vec![0.9]; cues.len()];
    let alignment = align_matrix(&sim, &Policy::default()).expect("align");
    let notes = build_notes(
        &[slide.clone()],
        &cues,
        &alignment,
        120.0,
        10.0,
        9.0,
        16_384,
    )
    .expect("notes");
    assert!(notes.len() > 1);
    assert_eq!(count_annotation_overflow(&notes, 9.0), 0);

    let pdf_bytes = render_annotated_pdf(&[slide], &notes, 120.0, 10.0, 9.0).expect("pdf");
    let insp = inspect_pdf_bytes(&pdf_bytes, 1_000_000).expect("inspect");
    assert_eq!(insp.page_count, notes.len());

    let wrapped = wrap_text_lines("abcdefghijklmno", 25.0, 10.0).expect("wrap");
    assert!(wrapped.len() >= 2);
}

#[test]
fn pdf_inspector_rejects_encrypted_and_flags_signature() {
    let enc = b"%PDF-1.4\n1 0 obj << /Encrypt 2 0 R >> endobj\n%%EOF\n";
    assert_eq!(
        inspect_pdf_bytes(enc, 1024),
        Err(SlideSpeakError::EncryptedPdf)
    );
    let signed = b"%PDF-1.7\n1 0 obj << /Type /Page /Sig 2 0 R /URI (https://example.invalid) >> endobj\n%%EOF\n";
    let insp = inspect_pdf_bytes(signed, 1024).expect("signed");
    assert!(insp.has_signature);
    assert!(insp.has_external_actions);
    assert_eq!(insp.page_count, 1);
}

#[test]
fn review_guards_skip_tie_cancellation_and_wide_glyphs() {
    use slidespeak::measure_text_pt;

    // Classic f64 cancellation case where k=0 and k=1 yield identical direct skip costs.
    let sim = vec![vec![0.5, 0.5, 0.0, 0.0, 0.0], vec![0.0, 0.0, 0.0, 0.0, 1.0]];
    let policy = Policy {
        lambda_stay: 5.0,
        lambda_skip: 0.2,
        min_similarity: 0.0,
        ..Policy::default()
    };
    let exact = compute_exact_dp_table(&sim, &policy).expect("exact");
    let prefix = compute_prefix_dp_table(&sim, &policy, false).expect("prefix");
    assert_eq!(exact.backpointers, prefix.backpointers);
    let (p_exact, c_exact) = traceback(&exact).expect("tb exact");
    let (p_prefix, c_prefix) = traceback(&prefix).expect("tb prefix");
    assert_eq!(p_exact, p_prefix);
    assert_eq!(p_prefix, vec![0, 4]);
    assert!((c_exact - c_prefix).abs() <= 1e-12);

    assert!(matches!(
        wrap_text_lines("W", 1.0, 12.0),
        Err(SlideSpeakError::InvalidInput(_))
    ));
    assert!((measure_text_pt("WWWW", 10.0) - 37.76).abs() < 1e-9);
    assert!((measure_text_pt("@@@@", 10.0) - 40.60).abs() < 1e-9);
}
