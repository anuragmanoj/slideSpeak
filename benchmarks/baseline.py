"""Independent pure-Python TF-IDF, cosine, and exhaustive predecessor DTW baseline."""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any


def tokenize(text: str) -> list[str]:
    """Lowercase Unicode text and split on non-alphanumeric boundaries."""
    tokens: list[str] = []
    buf: list[str] = []
    for ch in text:
        if ch.isalnum():
            buf.append(ch.lower())
        elif buf:
            tokens.append("".join(buf))
            buf = []
    if buf:
        tokens.append("".join(buf))
    return tokens


def _normalize(weights: dict[str, float]) -> dict[str, float]:
    norm_sq = sum(w * w for w in weights.values())
    if norm_sq == 0.0:
        return {}
    norm = math.sqrt(norm_sq)
    return {k: v / norm for k, v in weights.items()}


def _dense_cosine_nonneg(a: dict[str, Any], b: dict[str, Any]) -> float:
    va = a["values"]
    vb = b["values"]
    if a["model_id"] != b["model_id"] or len(va) != len(vb):
        raise ValueError("embedding mismatch")
    if not va or any(not math.isfinite(x) for x in va) or any(not math.isfinite(y) for y in vb):
        raise ValueError("embedding values must be nonempty and finite")
    scale_a = max(abs(x) for x in va)
    scale_b = max(abs(y) for y in vb)
    if scale_a == 0.0 or scale_b == 0.0:
        return 0.0
    sa = [x / scale_a for x in va]
    sb = [y / scale_b for y in vb]
    dot = sum(x * y for x, y in zip(sa, sb))
    na = math.sqrt(sum(x * x for x in sa))
    nb = math.sqrt(sum(y * y for y in sb))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return max(0.0, min(1.0, dot / (na * nb)))


def build_similarity_matrix(
    slides: list[dict[str, Any]], cues: list[dict[str, Any]], alpha: float
) -> list[list[float]]:
    n = len(slides)
    slide_tfs: list[dict[str, int]] = []
    df: dict[str, int] = {}
    for slide in slides:
        tf: dict[str, int] = {}
        for tok in tokenize(slide["text"]):
            tf[tok] = tf.get(tok, 0) + 1
        for tok in tf:
            df[tok] = df.get(tok, 0) + 1
        slide_tfs.append(tf)

    idf = {tok: 1.0 + math.log((n + 1.0) / (count + 1.0)) for tok, count in df.items()}
    slide_vecs = [
        _normalize({tok: (1.0 + math.log(c)) * idf[tok] for tok, c in tf.items()})
        for tf in slide_tfs
    ]

    matrix: list[list[float]] = []
    for cue in cues:
        ctf: dict[str, int] = {}
        for tok in tokenize(cue["text"]):
            if tok in idf:
                ctf[tok] = ctf.get(tok, 0) + 1
        qvec = _normalize({tok: (1.0 + math.log(c)) * idf[tok] for tok, c in ctf.items()})
        row: list[float] = []
        q_emb = cue.get("embedding")
        for j, svec in enumerate(slide_vecs):
            lex = sum(qvec[t] * svec[t] for t in qvec if t in svec)
            lex = max(0.0, min(1.0, lex))
            s_emb = slides[j].get("embedding")
            if q_emb is not None and s_emb is not None:
                dense = _dense_cosine_nonneg(q_emb, s_emb)
                sim = max(0.0, min(1.0, alpha * lex + (1.0 - alpha) * dense))
            else:
                sim = lex
            row.append(sim)
        matrix.append(row)
    return matrix


def exhaustive_dtw(
    sim_matrix: list[list[float]], lambda_stay: float, lambda_skip: float
) -> tuple[list[int], float]:
    if not sim_matrix or not sim_matrix[0]:
        raise ValueError("similarity matrix must have non-empty cues and slides")
    m = len(sim_matrix)
    n = len(sim_matrix[0])
    dp = [[math.inf] * n for _ in range(m)]
    pred = [[-1] * n for _ in range(m)]

    for j in range(n):
        dp[0][j] = (1.0 - sim_matrix[0][j]) + j * lambda_skip

    for i in range(1, m):
        for j in range(n):
            best = dp[i - 1][j] + lambda_stay
            best_k = j
            if j >= 1 and dp[i - 1][j - 1] < best:
                best = dp[i - 1][j - 1]
                best_k = j - 1
            if j >= 2:
                for k in range(j - 1):
                    cand = dp[i - 1][k] + (j - k - 1) * lambda_skip
                    if cand < best:
                        best = cand
                        best_k = k
            dp[i][j] = (1.0 - sim_matrix[i][j]) + best
            pred[i][j] = best_k

    end_j = 0
    best_cost = dp[m - 1][0]
    for j in range(1, n):
        if dp[m - 1][j] < best_cost:
            best_cost = dp[m - 1][j]
            end_j = j

    path = [0] * m
    col = end_j
    path[m - 1] = col
    for i in range(m - 1, 0, -1):
        col = pred[i][col]
        path[i - 1] = col
    return path, best_cost


def align_request(payload: dict[str, Any]) -> dict[str, Any]:
    slides = payload["slides"]
    cues = payload["cues"]
    policy = payload.get("policy", {})
    if policy.get("band_width") is not None:
        raise ValueError("unrestricted exact baseline does not support band_width")
    lambda_stay = float(policy.get("lambda_stay", 0.15))
    lambda_skip = float(policy.get("lambda_skip", 0.25))
    alpha = float(policy.get("alpha", 0.5))
    min_sim = float(policy.get("min_similarity", 0.05))

    sim_matrix = build_similarity_matrix(slides, cues, alpha)
    path, total_cost = exhaustive_dtw(sim_matrix, lambda_stay, lambda_skip)

    backward_cues: list[int] = []
    prev_peak: int | None = None
    for i, row in enumerate(sim_matrix):
        peak_j = 0
        peak_sim = -math.inf
        for j, sim in enumerate(row):
            if sim > peak_sim:
                peak_sim = sim
                peak_j = j
        if peak_sim >= min_sim:
            if prev_peak is not None and peak_j < prev_peak:
                backward_cues.append(i)
            prev_peak = peak_j

    assignments = [
        {
            "cue_index": i,
            "page_index": page,
            "similarity": sim_matrix[i][page],
            "resolved": sim_matrix[i][page] >= min_sim,
        }
        for i, page in enumerate(path)
    ]
    return {
        "schema_version": 1,
        "slide_count": len(slides),
        "cue_count": len(cues),
        "total_cost": total_cost,
        "used_unrestricted_fallback": False,
        "backward_navigation": bool(backward_cues),
        "backward_cues": backward_cues,
        "assignments": assignments,
    }


def main() -> int:
    if len(sys.argv) != 2:
        sys.stderr.write("usage: baseline.py <request.json>\n")
        return 2
    payload = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(align_request(payload), sort_keys=True, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
