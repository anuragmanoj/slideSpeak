use slidespeak::{
    align_deck, align_matrix, dense_cosine_nonneg, hybrid_similarity_row,
    lexical_similarity_postings, sparse_cosine, tokenize, Cue, Embedding, Limits, Policy, Slide,
    SlideSpeakError, TfIdfIndex,
};

#[test]
fn tokenizer_preserves_unicode_and_technical_terms() {
    let toks = tokenize("HTTP2/UTF-8, C++ & Naïve-Bayes L2!", 100).expect("tokenize");
    assert_eq!(toks, vec!["http2", "utf", "8", "c", "naïve", "bayes", "l2"]);
}

#[test]
fn postings_match_pairwise_sparse_cosine() {
    let limits = Limits::default();
    let slides = vec![
        Slide::new(
            0,
            "Dynamic programming asymmetric DTW alignment",
            720.0,
            405.0,
        ),
        Slide::new(1, "Sparse TF-IDF vector postings cosine", 720.0, 405.0),
        Slide::new(2, "", 720.0, 405.0),
    ];
    let index = TfIdfIndex::fit(&slides, &limits).expect("index");
    let cue = Cue {
        index: 0,
        start_ms: 0,
        end_ms: 1_000,
        text: "DTW cosine postings alignment".to_string(),
        embedding: None,
    };
    let q = index.transform_cue(&cue, &limits).expect("query");
    let via_postings = lexical_similarity_postings(&q, &index);
    for (j, s_feat) in index.slide_features().iter().enumerate() {
        let direct = sparse_cosine(&q, s_feat);
        assert!((via_postings[j] - direct).abs() < 1e-12);
    }
    assert_eq!(via_postings[2], 0.0);
}

#[test]
fn hybrid_similarity_blends_and_handles_zero_norm_embeddings() {
    let limits = Limits::default();
    let mut s0 = Slide::new(0, "alpha beta", 720.0, 405.0);
    s0.embedding = Some(Embedding {
        model_id: "local-v1".to_string(),
        values: vec![1.0, 0.0],
    });
    let mut s1 = Slide::new(1, "gamma", 720.0, 405.0);
    s1.embedding = Some(Embedding {
        model_id: "local-v1".to_string(),
        values: vec![0.0, 0.0],
    });
    let index = TfIdfIndex::fit(&[s0, s1], &limits).expect("index");
    let cue = Cue {
        index: 0,
        start_ms: 0,
        end_ms: 1_000,
        text: "gamma".to_string(),
        embedding: Some(Embedding {
            model_id: "local-v1".to_string(),
            values: vec![1.0, 0.0],
        }),
    };
    let q = index.transform_cue(&cue, &limits).expect("q");
    let row = hybrid_similarity_row(&q, &index, 0.4).expect("hybrid");
    // Slide 0: lex=0, dense=1 -> 0.6; Slide 1: lex=1, dense=0 -> 0.4
    assert!((row[0] - 0.6).abs() < 1e-12);
    assert!((row[1] - 0.4).abs() < 1e-12);

    let bad = Embedding {
        model_id: "local-v1".to_string(),
        values: vec![f64::NAN, 0.0],
    };
    assert!(matches!(
        dense_cosine_nonneg(&bad, cue.embedding.as_ref().unwrap()),
        Err(SlideSpeakError::NonFiniteValue("embedding"))
    ));
}

#[test]
fn dtw_tie_breaks_stay_before_advance_before_skip() {
    let sim = vec![
        vec![0.5, 0.5, 0.5],
        vec![0.5, 0.5, 0.5],
        vec![0.5, 0.5, 0.5],
    ];
    let policy = Policy {
        lambda_stay: 0.0,
        lambda_skip: 0.0,
        min_similarity: 0.1,
        ..Policy::default()
    };
    let res = align_matrix(&sim, &policy).expect("align");
    let pages: Vec<usize> = res.assignments.iter().map(|a| a.page_index).collect();
    assert_eq!(pages, vec![0, 0, 0]);
    assert!((res.total_cost - 1.5).abs() < 1e-12);
}

#[test]
fn aligns_monotone_allows_trailing_unused_and_flags_backward_jump() {
    let slides = vec![
        Slide::new(0, "introduction goals overview", 720.0, 405.0),
        Slide::new(1, "methods gradient optimization", 720.0, 405.0),
        Slide::new(2, "evaluation benchmark latency", 720.0, 405.0),
        Slide::new(3, "appendix unused references", 720.0, 405.0),
    ];
    let cues = vec![
        Cue {
            index: 0,
            start_ms: 0,
            end_ms: 1_000,
            text: "introduction overview".to_string(),
            embedding: None,
        },
        Cue {
            index: 1,
            start_ms: 1_000,
            end_ms: 2_000,
            text: "evaluation benchmark".to_string(),
            embedding: None,
        },
        Cue {
            index: 2,
            start_ms: 2_000,
            end_ms: 3_000,
            text: "unrelated noise zebra".to_string(),
            embedding: None,
        },
        Cue {
            index: 3,
            start_ms: 3_000,
            end_ms: 4_000,
            text: "introduction goals".to_string(),
            embedding: None,
        },
    ];
    let policy = Policy {
        lambda_stay: 0.0,
        lambda_skip: 0.2,
        min_similarity: 0.1,
        ..Policy::default()
    };
    let res = align_deck(&slides, &cues, &policy).expect("align");
    assert!(res.backward_navigation);
    assert_eq!(res.backward_cues, vec![3]);
    assert!(!res.assignments[2].resolved);
    for w in res.assignments.windows(2) {
        assert!(w[1].page_index >= w[0].page_index);
    }
    // With stay=0 and no match on appendix slide 3, trailing unused slide stays unused.
    assert_eq!(res.assignments.last().unwrap().page_index, 0);
    assert!(res.assignments.last().unwrap().page_index < 3);
}

#[test]
fn positive_stay_penalty_prefers_free_advance_when_similarities_tie() {
    let sim = vec![vec![1.0, 0.0], vec![0.0, 0.0]];
    let policy = Policy {
        lambda_stay: 0.1,
        lambda_skip: 0.2,
        min_similarity: 0.1,
        ..Policy::default()
    };
    let res = align_matrix(&sim, &policy).expect("align");
    assert_eq!(res.assignments[0].page_index, 0);
    assert_eq!(res.assignments[1].page_index, 1);
}

#[test]
fn review_guards_traceback_overflow_and_vocab_limit() {
    use slidespeak::{traceback, DpTable};

    let truncated = DpTable {
        cues: 2,
        slides: 2,
        final_row: vec![0.1, 0.2],
        backpointers: vec![0; 2],
    };
    assert!(matches!(
        traceback(&truncated),
        Err(SlideSpeakError::InvalidInput(_))
    ));

    let overflowing_table = DpTable {
        cues: usize::MAX,
        slides: 2,
        final_row: vec![0.1, 0.2],
        backpointers: Vec::new(),
    };
    assert!(matches!(
        traceback(&overflowing_table),
        Err(SlideSpeakError::ArithmeticOverflow("dp_backpointers"))
    ));

    let extreme_sim = vec![vec![f64::MAX], vec![f64::MAX]];
    assert!(matches!(
        align_matrix(&extreme_sim, &Policy::default()),
        Err(SlideSpeakError::ArithmeticOverflow("dp_cost"))
    ));
    let extreme_neg = vec![vec![-f64::MAX], vec![-f64::MAX]];
    assert!(matches!(
        align_matrix(&extreme_neg, &Policy::default()),
        Err(SlideSpeakError::ArithmeticOverflow("dp_cost"))
    ));

    let tiny_vocab = Limits {
        max_vocab_size: 2,
        ..Limits::default()
    };
    let slides = vec![
        Slide::new(0, "alpha beta", 720.0, 405.0),
        Slide::new(1, "gamma", 720.0, 405.0),
    ];
    assert!(matches!(
        TfIdfIndex::fit(&slides, &tiny_vocab),
        Err(SlideSpeakError::LimitExceeded {
            kind: "vocab_size",
            limit: 2,
            actual: 3,
        })
    ));
}
