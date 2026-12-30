"""Statistical memorization forensics (Min-K% Prob, Zlib ratio, Order Exchangeability) & curriculum auditing."""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Sequence
import zlib

from .normalize import normalize_tokens


def min_k_prob_score(token_log_probs: Sequence[float], k_pct: float = 0.20) -> float:
    """Shi et al. (ICLR 2024) Min-K% Prob score: mean of the lowest k% token log-probabilities.

    Higher (less negative) values indicate lower surprise on outlier tokens, signaling training memorization.
    """
    if not token_log_probs:
        raise ValueError("token_log_probs must be non-empty.")
    if not (0.0 < k_pct <= 1.0):
        raise ValueError("k_pct must lie in (0, 1].")
    sorted_lp = sorted(token_log_probs)
    k = max(1, int(math.ceil(len(sorted_lp) * k_pct)))
    return sum(sorted_lp[:k]) / k


def zlib_perplexity_ratio(text: str, token_log_probs: Sequence[float]) -> float:
    """Ratio of negative log-likelihood to compressed zlib bit length (Carlini et al. memorization probe)."""
    if not token_log_probs:
        raise ValueError("token_log_probs must be non-empty.")
    nll = -sum(token_log_probs) / len(token_log_probs)
    comp_bytes = max(1, len(zlib.compress(text.encode("utf-8"), level=9)))
    return nll / comp_bytes


def roc_auc(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Exact Mann-Whitney U ROC-AUC in pure Python (1 = contaminated/member, 0 = clean holdout)."""
    pos = [s for s, y in zip(scores, labels) if y == 1]
    neg = [s for s, y in zip(scores, labels) if y == 0]
    if not pos or not neg:
        raise ValueError("Both positive and negative classes are required to compute ROC-AUC.")
    wins = 0.0
    for sp in pos:
        for sn in neg:
            if sp > sn:
                wins += 1.0
            elif sp == sn:
                wins += 0.5
    return wins / (len(pos) * len(neg))


@dataclass(frozen=True)
class ExchangeabilityResult:
    """Oren et al. (ICLR 2024) order-exchangeability permutation test for canonical benchmark memorization."""

    canonical_log_likelihood: float
    shuffled_mean_ll: float
    advantage_nats: float
    num_permutations: int
    p_value: float
    order_memorization_detected: bool


def order_exchangeability_test(
    canonical_ll: float,
    shuffled_lls: Sequence[float],
    alpha: float = 0.01,
) -> ExchangeabilityResult:
    """Exact Monte Carlo permutation p-value testing whether canonical dataset order has anomalously high likelihood."""
    if not shuffled_lls:
        raise ValueError("shuffled_lls must be non-empty.")
    r = len(shuffled_lls)
    ge_count = sum(1 for s in shuffled_lls if s >= canonical_ll)
    # Phipson & Smyth (2010) exact permutation p-value (never returns 0).
    p_val = (ge_count + 1) / (r + 1)
    mean_shuf = sum(shuffled_lls) / r
    return ExchangeabilityResult(
        canonical_log_likelihood=round(canonical_ll, 4),
        shuffled_mean_ll=round(mean_shuf, 4),
        advantage_nats=round(canonical_ll - mean_shuf, 4),
        num_permutations=r,
        p_value=round(p_val, 6),
        order_memorization_detected=p_val < alpha,
    )


@dataclass(frozen=True)
class CurriculumAuditReport:
    """Difficulty-stratified synthetic curriculum & model-collapse diversity diagnostic."""

    total_items: int
    trivial_count: int
    learnable_frontier_count: int
    impossible_count: int
    wasted_compute_pct: float
    distinct_2_ratio: float
    bigram_entropy_bits: float
    collapse_risk_flagged: bool


def audit_synthetic_curriculum(
    texts: Sequence[str],
    pass_rates: Sequence[float],
    *,
    frontier_low: float = 0.10,
    frontier_high: float = 0.60,
    min_distinct_2: float = 0.35,
) -> CurriculumAuditReport:
    """Bucket synthetic RL/SFT items into trivial / learnable-frontier / impossible and detect lexical mode collapse."""
    if len(texts) != len(pass_rates) or not texts:
        raise ValueError("texts and pass_rates must be non-empty and identical length.")

    trivial = sum(1 for p in pass_rates if p > frontier_high)
    frontier = sum(1 for p in pass_rates if frontier_low <= p <= frontier_high)
    impossible = sum(1 for p in pass_rates if p < frontier_low)
    total = len(pass_rates)
    wasted_pct = 100.0 * (trivial + impossible) / total

    bigram_counts: dict[tuple[str, str], int] = {}
    total_bigrams = 0
    for txt in texts:
        toks = normalize_tokens(txt)
        for i in range(len(toks) - 1):
            bg = (toks[i], toks[i + 1])
            bigram_counts[bg] = bigram_counts.get(bg, 0) + 1
            total_bigrams += 1

    distinct_2 = (len(bigram_counts) / total_bigrams) if total_bigrams > 0 else 0.0
    entropy = 0.0
    if total_bigrams > 0:
        for cnt in bigram_counts.values():
            p = cnt / total_bigrams
            entropy -= p * math.log2(p)

    return CurriculumAuditReport(
        total_items=total,
        trivial_count=trivial,
        learnable_frontier_count=frontier,
        impossible_count=impossible,
        wasted_compute_pct=round(wasted_pct, 2),
        distinct_2_ratio=round(distinct_2, 4),
        bigram_entropy_bits=round(entropy, 3),
        collapse_risk_flagged=distinct_2 < min_distinct_2,
    )
