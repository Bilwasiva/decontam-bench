"""Reproducible 4-attack LLM benchmark contamination & synthetic curriculum benchmark suite."""

from __future__ import annotations

from dataclasses import asdict
import random
from typing import Any

from .membership import (
    audit_synthetic_curriculum,
    min_k_prob_score,
    order_exchangeability_test,
    roc_auc,
)
from .minhash import MultiSignalContaminationIndex


def run_benchmark(seed: int = 2026) -> dict[str, Any]:
    """Benchmark exact n-gram, AST structural clone, MinHash/LSH paraphrase, Min-K% Prob, exchangeability & curriculum."""
    rng = random.Random(seed)
    index = MultiSignalContaminationIndex(ngram_n=8, minhash_perm=128, lsh_bands=32, jaccard_threshold=0.40)

    # Corpus of 24 diverse training documents (prose + math + Python code).
    train_prose = [
        ("tr_p0", "Distributed reinforcement learning clusters decouple asynchronous rollout workers from FSDP2 policy trainers to maximize GPU throughput."),
        ("tr_p1", "Quantized FP8 matrix multiplications paired with EAGLE speculative decoding accelerate low batch decode latency near the HBM bandwidth ceiling."),
        ("tr_p2", "Purged and embargoed walk forward cross validation prevents look ahead label leakage across overlapping financial return windows."),
        ("tr_p3", "Cryptographic Merkle provenance trees bind empirical numerals in scientific manuscripts directly to immutable experiment execution logs."),
        ("tr_p4", "Cache aligned bitmap label based access control evaluates multi tenant knowledge graph permissions in constant nanosecond time."),
        ("tr_p5", "Always valid sequential probability ratio tests maintain nominal type one error control despite continuous dashboard peeking."),
        ("tr_p6", "Self normalized inverse propensity scoring and doubly robust estimators recover counterfactual recommender rewards under exposure bias."),
        ("tr_p7", "Hybrid selective state space layers interleaved with sparse global attention reduce edge multimodal memory footprint by sixty percent."),
    ]
    train_code = [
        (
            "tr_c0",
            "def compute_moving_ratio(prices, window):\n    out = []\n    for idx in range(window, len(prices)):\n        seg = prices[idx - window:idx]\n        out.append(sum(seg) / window)\n    return out\n",
        ),
        (
            "tr_c1",
            "def binary_search_threshold(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return lo\n",
        ),
        (
            "tr_c2",
            "def weighted_harmonic_score(precision, recall, beta):\n    num = (1 + beta * beta) * precision * recall\n    den = (beta * beta * precision) + recall\n    return num / den if den > 0 else 0.0\n",
        ),
        (
            "tr_c3",
            "def clip_gradient_norm(grads, max_norm):\n    sq = sum(g * g for g in grads)\n    norm = sq ** 0.5\n    scale = max_norm / norm if norm > max_norm else 1.0\n    return [g * scale for g in grads]\n",
        ),
    ]
    for doc_id, text in train_prose + train_code:
        index.add_training_doc(doc_id, text)

    # Construct 12 contaminated eval items (4 verbatim + 4 paraphrased + 4 variable-renamed Python code)
    # and 12 strictly clean unseen eval items.
    eval_suite: list[tuple[str, str, int, str]] = [
        # 4 Verbatim copies
        ("ev_v0", train_prose[0][1], 1, "verbatim"),
        ("ev_v1", train_prose[1][1], 1, "verbatim"),
        ("ev_v2", train_prose[2][1], 1, "verbatim"),
        ("ev_v3", train_prose[3][1], 1, "verbatim"),
        # 4 Lightly paraphrased leaks (breaks strict 8-gram match, caught by MinHash/LSH!)
        ("ev_p0", "Cache aligned bitmap access control checks multi tenant graph permissions in constant nanosecond latency.", 1, "paraphrase"),
        ("ev_p1", "Always valid sequential ratio tests hold nominal type one error rates under continuous dashboard peeking.", 1, "paraphrase"),
        ("ev_p2", "Self normalized propensity scoring and doubly robust estimates recover recommender rewards under exposure bias.", 1, "paraphrase"),
        ("ev_p3", "Hybrid selective state space blocks paired with sparse attention lower edge multimodal memory usage by sixty percent.", 1, "paraphrase"),
        # 4 Variable/function-renamed code leaks (breaks surface text, caught by AST canonicalizer!)
        (
            "ev_c0",
            "def rolling_mean_calc(series, span):\n    res = []\n    for pos in range(span, len(series)):\n        chunk = series[pos - span:pos]\n        res.append(sum(chunk) / span)\n    return res\n",
            1,
            "ast_renamed_code",
        ),
        (
            "ev_c1",
            "def bisect_left_idx(values, key):\n    left, right = 0, len(values) - 1\n    while left <= right:\n        center = (left + right) // 2\n        if values[center] < key:\n            left = center + 1\n        else:\n            right = center - 1\n    return left\n",
            1,
            "ast_renamed_code",
        ),
        (
            "ev_c2",
            "def fbeta_metric(p_val, r_val, weight):\n    top = (1 + weight * weight) * p_val * r_val\n    bot = (weight * weight * p_val) + r_val\n    return top / bot if bot > 0 else 0.0\n",
            1,
            "ast_renamed_code",
        ),
        (
            "ev_c3",
            "def bound_vector_l2(vec, limit):\n    total = sum(x * x for x in vec)\n    mag = total ** 0.5\n    coef = limit / mag if mag > limit else 1.0\n    return [x * coef for x in vec]\n",
            1,
            "ast_renamed_code",
        ),
        # 12 Clean uncontaminated unseen holdout examples
        ("cl_0", "Astronomers measure exoplanet transit depth using high precision spaceborne photometric light curves.", 0, "clean"),
        ("cl_1", "Photosynthetic marine diatoms sequester atmospheric carbon dioxide across polar upwelling currents.", 0, "clean"),
        ("cl_2", "Medieval guild archives reveal timber framing techniques adapted to alpine winter snow loads.", 0, "clean"),
        ("cl_3", "Ceramic kiln atmospheres alter iron oxide valence states to produce celadon glazes.", 0, "clean"),
        ("cl_4", "Acoustic sonar bathymetry maps hydrothermal vent chimneys along mid oceanic tectonic ridges.", 0, "clean"),
        ("cl_5", "Fermentation temperatures govern ester aroma synthesis during artisanal sourdough proofing.", 0, "clean"),
        ("cl_6", "def fibonacci_iter(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n", 0, "clean"),
        ("cl_7", "def flatten_pairs(matrix):\n    return [item for row in matrix for item in row if item > 0]\n", 0, "clean"),
        ("cl_8", "Seismograph stations triangulate tectonic P wave arrival delays to estimate epicenter depth.", 0, "clean"),
        ("cl_9", "Pollinator diversity stabilizes orchard fruit yield across irregular spring frost patterns.", 0, "clean"),
        ("cl_10", "def count_vowels(word):\n    return sum(1 for ch in word.lower() if ch in 'aeiou')\n", 0, "clean"),
        ("cl_11", "Glacial ice cores preserve ancient atmospheric methane bubbles spanning eight hundred millennia.", 0, "clean"),
    ]

    hits = [index.scan_eval_item(eid, txt) for eid, txt, _lbl, _kind in eval_suite]
    tp = sum(1 for h, (_, _, lbl, _) in zip(hits, eval_suite) if h.contaminated and lbl == 1)
    fp = sum(1 for h, (_, _, lbl, _) in zip(hits, eval_suite) if h.contaminated and lbl == 0)
    fn = sum(1 for h, (_, _, lbl, _) in zip(hits, eval_suite) if (not h.contaminated) and lbl == 1)
    tn = sum(1 for h, (_, _, lbl, _) in zip(hits, eval_suite) if (not h.contaminated) and lbl == 0)

    precision = tp / (tp + fp) if (tp + fp) else 1.0
    recall = tp / (tp + fn) if (tp + fn) else 1.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0

    # Signal breakdown
    by_attack: dict[str, dict[str, int]] = {}
    for h, (_, _, _lbl, kind) in zip(hits, eval_suite):
        bucket = by_attack.setdefault(kind, {"total": 0, "flagged": 0})
        bucket["total"] += 1
        if h.contaminated:
            bucket["flagged"] += 1

    # Min-K% Prob membership audit (80 contaminated vs 80 clean unseen token-logprob traces).
    mk_scores, mk_labels = [], []
    for _ in range(80):
        # Contaminated item: rarely has deeply surprising outlier tokens.
        contam_lps = [rng.gauss(-1.1, 0.45) for _ in range(40)]
        mk_scores.append(min_k_prob_score(contam_lps, k_pct=0.20))
        mk_labels.append(1)

        # Clean unseen item: carries higher surprise in tail outlier tokens.
        clean_lps = [rng.gauss(-2.2, 0.85) for _ in range(40)]
        mk_scores.append(min_k_prob_score(clean_lps, k_pct=0.20))
        mk_labels.append(0)
    min_k_auc = roc_auc(mk_scores, mk_labels)

    # Order Exchangeability test (199 permutations): canonical benchmark order has +2.4 nats lower perplexity.
    shuf_lls = [rng.gauss(-42.5, 0.65) for _ in range(199)]
    exch = order_exchangeability_test(canonical_ll=-39.8, shuffled_lls=shuf_lls, alpha=0.01)

    # Synthetic curriculum audit: comparing diverse frontier mix vs collapsed repetitive self-play mix.
    diverse_texts = [t for _, t in train_prose] + [t for _, t, lbl, _ in eval_suite if lbl == 0][:8]
    diverse_rates = [0.25, 0.42, 0.55, 0.18, 0.95, 0.98, 0.02, 0.35, 0.48, 0.31, 0.92, 0.04, 0.29, 0.52, 0.40, 0.88]
    collapsed_texts = [
        "Therefore the final verified solution is clearly optimal and completely valid in every case."
        for _ in range(16)
    ]
    collapsed_rates = [0.95] * 12 + [0.02] * 4

    cur_healthy = audit_synthetic_curriculum(diverse_texts, diverse_rates)
    cur_collapsed = audit_synthetic_curriculum(collapsed_texts, collapsed_rates)

    return {
        "seed": seed,
        "text_and_ast_contamination": {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "false_positive_rate": round(fpr, 4),
            "by_attack_class": by_attack,
        },
        "membership_forensics": {
            "min_k_prob_auc": round(min_k_auc, 4),
            "order_exchangeability": asdict(exch),
        },
        "curriculum_audit": {
            "healthy_mix": asdict(cur_healthy),
            "collapsed_self_play_mix": asdict(cur_collapsed),
        },
    }
