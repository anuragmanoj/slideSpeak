use slidespeak::{
    compute_exact_dp_table, compute_prefix_dp_table, parse_json, traceback, Limits, Policy,
};

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn next_unit(&mut self) -> f64 {
        // Quantized to 1/16 steps in half of runs to trigger frequent exact ties.
        (self.next_u64() as f64) / (u64::MAX as f64)
    }
}

fn oracle_dtw(sim: &[Vec<f64>], lambda_stay: f64, lambda_skip: f64) -> (Vec<usize>, f64) {
    let m = sim.len();
    let n = sim[0].len();
    let mut dp = vec![vec![f64::INFINITY; n]; m];
    let mut pred = vec![vec![usize::MAX; n]; m];

    for j in 0..n {
        dp[0][j] = (1.0 - sim[0][j]) + (j as f64) * lambda_skip;
    }
    for i in 1..m {
        for j in 0..n {
            let mut best = dp[i - 1][j] + lambda_stay;
            let mut best_k = j;
            if j >= 1 {
                let adv = dp[i - 1][j - 1];
                if adv < best {
                    best = adv;
                    best_k = j - 1;
                }
            }
            if j >= 2 {
                for (k, &prev_k) in dp[i - 1].iter().enumerate().take(j - 1) {
                    let skip = prev_k + ((j - k - 1) as f64) * lambda_skip;
                    if skip < best {
                        best = skip;
                        best_k = k;
                    }
                }
            }
            dp[i][j] = (1.0 - sim[i][j]) + best;
            pred[i][j] = best_k;
        }
    }

    let mut end_j = 0usize;
    let mut best_cost = dp[m - 1][0];
    for (j, &cost) in dp[m - 1].iter().enumerate().take(n).skip(1) {
        if cost < best_cost {
            best_cost = cost;
            end_j = j;
        }
    }
    let mut path = vec![0usize; m];
    let mut col = end_j;
    path[m - 1] = col;
    for i in (1..m).rev() {
        col = pred[i][col];
        path[i - 1] = col;
    }
    (path, best_cost)
}

#[test]
fn prefix_minima_matches_exhaustive_oracle_on_seeded_matrices() {
    let mut rng = XorShift64(0x51ad_e59e_a400_0042);
    for trial in 0..120 {
        let m = 1 + (rng.next_u64() as usize % 12);
        let n = 1 + (rng.next_u64() as usize % 15);
        let quantize = trial % 2 == 0;
        let sim: Vec<Vec<f64>> = (0..m)
            .map(|_| {
                (0..n)
                    .map(|_| {
                        let u = rng.next_unit();
                        if quantize {
                            (u * 8.0).round() / 8.0
                        } else {
                            u
                        }
                    })
                    .collect()
            })
            .collect();
        let lambda_stay = if quantize {
            ((rng.next_u64() % 5) as f64) * 0.125
        } else {
            rng.next_unit() * 0.5
        };
        let lambda_skip = if quantize {
            ((rng.next_u64() % 5) as f64) * 0.125
        } else {
            rng.next_unit() * 0.5
        };
        let policy = Policy {
            lambda_stay,
            lambda_skip,
            min_similarity: 0.0,
            ..Policy::default()
        };

        let (o_path, o_cost) = oracle_dtw(&sim, lambda_stay, lambda_skip);
        let exact = compute_exact_dp_table(&sim, &policy).expect("exact");
        let (e_path, e_cost) = traceback(&exact).expect("tb exact");
        let prefix = compute_prefix_dp_table(&sim, &policy, false).expect("prefix");
        let (p_path, p_cost) = traceback(&prefix).expect("tb prefix");

        assert_eq!(e_path, o_path, "exact mismatch on trial {trial}");
        assert_eq!(p_path, o_path, "prefix mismatch on trial {trial}");
        assert!((e_cost - o_cost).abs() <= 1e-12);
        assert!((p_cost - o_cost).abs() <= 1e-12);
    }
}

#[test]
fn vector_ties_fixture_matches_oracle_and_prefix() {
    let raw = include_str!("fixtures/vector_ties.json");
    let parsed = parse_json(raw, Limits::default().max_json_bytes, 16).expect("fixture");
    let cases = parsed.as_object().unwrap()["cases"].as_array().unwrap();
    for case in cases {
        let obj = case.as_object().unwrap();
        let matrix: Vec<Vec<f64>> = obj["matrix"]
            .as_array()
            .unwrap()
            .iter()
            .map(|r| {
                r.as_array()
                    .unwrap()
                    .iter()
                    .map(|v| v.as_f64().unwrap())
                    .collect()
            })
            .collect();
        let expected: Vec<usize> = obj["expected_path"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_usize().unwrap())
            .collect();
        let policy = Policy {
            lambda_stay: obj["lambda_stay"].as_f64().unwrap(),
            lambda_skip: obj["lambda_skip"].as_f64().unwrap(),
            min_similarity: 0.0,
            ..Policy::default()
        };
        let (o_path, o_cost) = oracle_dtw(&matrix, policy.lambda_stay, policy.lambda_skip);
        let prefix = compute_prefix_dp_table(&matrix, &policy, false).expect("prefix");
        let (p_path, p_cost) = traceback(&prefix).expect("tb");
        assert_eq!(o_path, expected);
        assert_eq!(p_path, expected);
        assert!((p_cost - o_cost).abs() <= 1e-12);
    }
}
