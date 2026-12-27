use slidespeak::{
    parse_plain_text, parse_timestamp_ms, parse_webvtt, validate_cues, validate_deck, Cue,
    Embedding, Limits, Policy, Rect, Slide, SlideSpeakError,
};

#[test]
fn validates_deck_and_rejects_bad_geometry() {
    let limits = Limits::default();
    assert_eq!(validate_deck(&[], &limits), Err(SlideSpeakError::EmptyDeck));

    let mut slide = Slide::new(0, "Intro", 720.0, 405.0);
    assert!(validate_deck(&[slide.clone()], &limits).is_ok());

    slide.width_pt = 0.0;
    assert!(matches!(
        validate_deck(&[slide.clone()], &limits),
        Err(SlideSpeakError::InvalidDimensions { .. })
    ));

    slide.width_pt = 720.0;
    slide.rotation_deg = 45;
    assert!(matches!(
        validate_deck(&[slide.clone()], &limits),
        Err(SlideSpeakError::InvalidRotation { rotation: 45, .. })
    ));

    slide.rotation_deg = 90;
    slide.crop_box = Some(Rect {
        x: 10.0,
        y: 10.0,
        width: 720.0,
        height: 400.0,
    });
    assert!(matches!(
        validate_deck(&[slide.clone()], &limits),
        Err(SlideSpeakError::InvalidCropBox { page: 0 })
    ));

    // Reject tiny crop boxes starting at or beyond either page boundary.
    slide.crop_box = Some(Rect {
        x: 720.0,
        y: 0.0,
        width: 5e-7,
        height: 10.0,
    });
    assert!(matches!(
        validate_deck(&[slide.clone()], &limits),
        Err(SlideSpeakError::InvalidCropBox { page: 0 })
    ));
    slide.crop_box = Some(Rect {
        x: 0.0,
        y: 405.0,
        width: 10.0,
        height: 5e-7,
    });
    assert!(matches!(
        validate_deck(&[slide], &limits),
        Err(SlideSpeakError::InvalidCropBox { page: 0 })
    ));
}

#[test]
fn validates_cues_overlapping_allowed_and_errors_rejected() {
    let limits = Limits::default();
    let overlapping = vec![
        Cue {
            index: 0,
            start_ms: 0,
            end_ms: 5_000,
            text: "First".to_string(),
            embedding: None,
        },
        Cue {
            index: 1,
            start_ms: 3_000,
            end_ms: 7_000,
            text: "Overlap".to_string(),
            embedding: None,
        },
    ];
    assert!(validate_cues(&overlapping, &limits).is_ok());

    let reversed = vec![Cue {
        index: 0,
        start_ms: 5_000,
        end_ms: 4_000,
        text: "Bad".to_string(),
        embedding: None,
    }];
    assert!(matches!(
        validate_cues(&reversed, &limits),
        Err(SlideSpeakError::InvalidTimestamp { .. })
    ));

    let unordered = vec![
        Cue {
            index: 0,
            start_ms: 4_000,
            end_ms: 5_000,
            text: "First".to_string(),
            embedding: None,
        },
        Cue {
            index: 1,
            start_ms: 3_000,
            end_ms: 6_000,
            text: "Earlier".to_string(),
            embedding: None,
        },
    ];
    assert!(matches!(
        validate_cues(&unordered, &limits),
        Err(SlideSpeakError::UnorderedCueStart { .. })
    ));
}

#[test]
fn parses_webvtt_preserving_raw_text_and_skipping_notes() {
    let vtt = "\u{FEFF}WEBVTT - Sample Lecture\n\n\
        NOTE\nignore this comment --> 00:01.000\n\n\
        STYLE\n::cue { color: white; }\n\n\
        cue-1\n00:00.500 --> 00:03.250 align:start\nHello <v Speaker>World</v>!\nLine two.\n\n\
        01:02:03.004 --> 01:02:05.000\nSecond cue\n";
    let cues = parse_webvtt(vtt, &Limits::default()).expect("valid vtt");
    assert_eq!(cues.len(), 2);
    assert_eq!(cues[0].start_ms, 500);
    assert_eq!(cues[0].end_ms, 3_250);
    assert_eq!(cues[0].text, "Hello <v Speaker>World</v>!\nLine two.");
    assert_eq!(cues[1].start_ms, 3_723_004);
    assert_eq!(cues[1].end_ms, 3_725_000);
}

#[test]
fn rejects_bad_timestamps_policy_and_limits() {
    assert!(parse_timestamp_ms("00:60.000").is_err());
    assert!(parse_timestamp_ms("00:01.12").is_err());
    assert!(parse_webvtt(
        "NOTVTT\n\n00:00.000 --> 00:01.000\nhi\n",
        &Limits::default()
    )
    .is_err());

    let mut policy = Policy {
        lambda_stay: -0.1,
        ..Policy::default()
    };
    assert!(matches!(
        policy.validate(),
        Err(SlideSpeakError::InvalidPenalty {
            field: "lambda_stay",
            ..
        })
    ));

    policy.lambda_stay = 0.1;
    policy.alpha = f64::NAN;
    assert!(matches!(
        policy.validate(),
        Err(SlideSpeakError::InvalidAlpha { .. })
    ));

    let limits = Limits {
        max_dp_cells: 100,
        ..Limits::default()
    };
    assert!(matches!(
        limits.check_dp_dimensions(20, 10),
        Err(SlideSpeakError::LimitExceeded {
            kind: "dp_cells",
            ..
        })
    ));
    let wide_limits = Limits {
        max_cues: usize::MAX,
        max_slides: usize::MAX,
        max_dp_cells: usize::MAX,
        ..Limits::default()
    };
    assert!(matches!(
        wide_limits.check_dp_dimensions(usize::MAX, 2),
        Err(SlideSpeakError::ArithmeticOverflow("dp_table_cells"))
    ));
}

#[test]
fn parses_plain_text_and_checks_embeddings() {
    let cues = parse_plain_text("First line\n\nSecond line\n", 4_000, &Limits::default())
        .expect("plain text");
    assert_eq!(cues.len(), 2);
    assert_eq!(cues[1].start_ms, 4_000);
    assert_eq!(cues[1].end_ms, 8_000);

    let mut s0 = Slide::new(0, "A", 100.0, 100.0);
    s0.embedding = Some(Embedding {
        model_id: "m1".to_string(),
        values: vec![1.0, 0.0],
    });
    let mut s1 = Slide::new(1, "B", 100.0, 100.0);
    s1.embedding = Some(Embedding {
        model_id: "m2".to_string(),
        values: vec![0.0, 1.0],
    });
    assert!(matches!(
        validate_deck(&[s0, s1], &Limits::default()),
        Err(SlideSpeakError::EmbeddingModelMismatch { .. })
    ));
}
