use slidespeak::{
    align_deck, decode_align_request, encode_alignment_result, parse_json, parse_webvtt, Limits,
};

#[test]
fn lecture_fixture_produces_byte_identical_json_across_runs() {
    let raw = include_str!("fixtures/lecture_basic.json");
    let val = parse_json(raw, Limits::default().max_json_bytes, 32).expect("parse fixture");
    let req = decode_align_request(&val, &Limits::default()).expect("decode fixture");

    let first = align_deck(&req.slides, &req.cues, &req.policy).expect("align 1");
    let first_json = encode_alignment_result(&first, req.slides.len()).expect("encode 1");

    for _ in 0..5 {
        let again = align_deck(&req.slides, &req.cues, &req.policy).expect("align repeat");
        let again_json = encode_alignment_result(&again, req.slides.len()).expect("encode repeat");
        assert_eq!(first_json, again_json);
    }

    // Verify length, monotonicity, and unresolved noise cue exclusion.
    assert_eq!(first.assignments.len(), req.cues.len());
    for w in first.assignments.windows(2) {
        assert!(w[1].page_index >= w[0].page_index);
    }
    assert!(!first.assignments[3].resolved);
    assert!(first.assignments.last().unwrap().page_index < 4);
}

#[test]
fn vtt_fixture_parses_overlapping_cues_deterministically() {
    let vtt = include_str!("fixtures/lecture_basic.vtt");
    let a = parse_webvtt(vtt, &Limits::default()).expect("vtt 1");
    let b = parse_webvtt(vtt, &Limits::default()).expect("vtt 2");
    assert_eq!(a, b);
    assert_eq!(a.len(), 6);
    assert!(a[2].start_ms < a[1].end_ms);
}
