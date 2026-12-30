"""DecontamBench: Zero-dependency multi-signal LLM benchmark contamination & curriculum auditor."""

from .benchmark import run_benchmark
from .membership import (
    CurriculumAuditReport,
    ExchangeabilityResult,
    audit_synthetic_curriculum,
    min_k_prob_score,
    order_exchangeability_test,
    roc_auc,
    zlib_perplexity_ratio,
)
from .minhash import ContaminationHit, MultiSignalContaminationIndex
from .normalize import canonicalize_python_ast, char_shingles, normalize_tokens, word_ngrams

__version__ = "1.0.0"

__all__ = [
    "__version__",
    "ContaminationHit",
    "CurriculumAuditReport",
    "ExchangeabilityResult",
    "MultiSignalContaminationIndex",
    "audit_synthetic_curriculum",
    "canonicalize_python_ast",
    "char_shingles",
    "min_k_prob_score",
    "normalize_tokens",
    "order_exchangeability_test",
    "roc_auc",
    "run_benchmark",
    "word_ngrams",
    "zlib_perplexity_ratio",
]
