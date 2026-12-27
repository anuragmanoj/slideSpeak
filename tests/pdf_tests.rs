use slidespeak::{
    align_deck, build_notes, compute_page_layout, count_annotation_overflow, inspect_pdf_bytes,
    render_annotated_pdf, Cue, Policy, Rect, Slide, SlideSpeakError,
};

#[test]
fn pdf_inspector_rejects_malformed_oversized_and_encrypted_inputs() {
    assert!(matches!(
        inspect_pdf_bytes(b"NOT_A_PDF", 1024),
        Err(SlideSpeakError::InvalidPdf(_))
    ));
    assert!(matches!(
        inspect_pdf_bytes(b"%PDF-1.4\n1 0 obj << >> endobj\n", 1024),
        Err(SlideSpeakError::InvalidPdf(_))
    ));
    assert!(matches!(
        inspect_pdf_bytes(b"%PDF-9.9\n%%EOF\n", 1024),
        Err(SlideSpeakError::InvalidPdf(_))
    ));
    assert!(matches!(
        inspect_pdf_bytes(b"%PDF-1.4\n<< /Encrypt 1 0 R >>\n%%EOF\n", 1024),
        Err(SlideSpeakError::EncryptedPdf)
    ));
    assert!(matches!(
        inspect_pdf_bytes(b"%PDF-1.4\n%%EOF\n", 4),
        Err(SlideSpeakError::LimitExceeded {
            kind: "pdf_bytes",
            ..
        })
    ));
}

#[test]
fn pdf_inspector_flags_signatures_and_external_scripts() {
    let bytes = b"%PDF-1.6\n\
        1 0 obj << /Type /Pages /Kids [2 0 R] /Count 1 >> endobj\n\
        2 0 obj << /Type /Page /AA << /O << /S /JavaScript /JS (alert) >> >> >> endobj\n\
        3 0 obj << /Type /Sig /ByteRange [0 10 20 30] >> endobj\n\
        %%EOF\n";
    let insp = inspect_pdf_bytes(bytes, 4096).expect("inspect");
    assert_eq!(insp.page_count, 1);
    assert!(insp.has_signature);
    assert!(insp.has_external_actions);
    assert_eq!(insp.warnings.len(), 2);
}

#[test]
fn all_rotations_and_crop_boxes_render_without_overflow() {
    let cues = vec![
        Cue {
            index: 0,
            start_ms: 0,
            end_ms: 2_000,
            text: "Margin note with parentheses (a\\b) and non-ASCII naïve text".to_string(),
            embedding: None,
        },
        Cue {
            index: 1,
            start_ms: 2_000,
            end_ms: 5_000,
            text: "Repeated wide glyphs WWWW @@@@ MMMM for exact AFM fit check.".to_string(),
            embedding: None,
        },
    ];
    for rot in [0u16, 90, 180, 270] {
        let mut slide = Slide::new(0, "parentheses naive wide glyphs", 500.0, 300.0);
        slide.rotation_deg = rot;
        slide.crop_box = Some(Rect {
            x: 20.0,
            y: 10.0,
            width: 460.0,
            height: 280.0,
        });
        let layout = compute_page_layout(&slide, 140.0, 10.0).expect("layout");
        assert!(layout.note_rect.x >= 0.0 && layout.note_rect.y >= 0.0);
        assert!(layout.note_rect.x + layout.note_rect.width <= layout.canvas_width_pt + 1e-6);
        assert!(layout.note_rect.y + layout.note_rect.height <= layout.canvas_height_pt + 1e-6);

        let alignment = align_deck(&[slide.clone()], &cues, &Policy::default()).expect("align");
        let notes = build_notes(
            &[slide.clone()],
            &cues,
            &alignment,
            140.0,
            10.0,
            9.0,
            16_384,
        )
        .expect("notes");
        assert_eq!(count_annotation_overflow(&notes, 9.0), 0);

        let pdf = render_annotated_pdf(&[slide], &notes, 140.0, 10.0, 9.0).expect("pdf");
        let insp = inspect_pdf_bytes(&pdf, 1_000_000).expect("inspect generated");
        assert!(insp.page_count >= 1);
        assert!(!insp.has_external_actions);
    }
}
