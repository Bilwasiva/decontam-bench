"""Exact N-gram & AST-structural inverted index plus deterministic 128-perm MinHash/LSH near-duplicate engine."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
from typing import Iterable, Sequence

from .normalize import canonicalize_python_ast, char_shingles, normalize_tokens, word_ngrams

_MERSENNE_61 = (1 << 61) - 1


def _hash64(item: str) -> int:
    digest = hashlib.blake2b(item.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & _MERSENNE_61


def _make_permutations(num_perm: int) -> tuple[tuple[int, int], ...]:
    """Deterministic pairwise-independent hash coefficients (a, b) mod (2^61 - 1)."""
    perms: list[tuple[int, int]] = []
    state = 0x2026_DECA_FBAD_BEEF
    for _ in range(num_perm):
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        a = (state & _MERSENNE_61) | 1
        state = (state * 6364136223846793005 + 1442695040888963407) & ((1 << 64) - 1)
        b = state & _MERSENNE_61
        perms.append((a, b))
    return tuple(perms)


@dataclass(frozen=True)
class ContaminationHit:
    eval_id: str
    contaminated: bool
    signal: str
    matched_doc_id: str | None
    score: float


class MultiSignalContaminationIndex:
    """Combines exact N-gram overlap, AST structural equivalence, and 128-perm MinHash/LSH paraphrase detection."""

    def __init__(
        self,
        *,
        ngram_n: int = 8,
        minhash_perm: int = 128,
        lsh_bands: int = 32,
        jaccard_threshold: float = 0.42,
    ) -> None:
        if minhash_perm % lsh_bands != 0:
            raise ValueError("minhash_perm must be divisible by lsh_bands.")
        self.ngram_n = ngram_n
        self.minhash_perm = minhash_perm
        self.lsh_bands = lsh_bands
        self.band_rows = minhash_perm // lsh_bands
        self.jaccard_threshold = jaccard_threshold
        self._perms = _make_permutations(minhash_perm)

        self._ngram_inv: dict[tuple[str, ...], list[str]] = defaultdict(list)
        self._ast_inv: dict[str, str] = {}
        self._lsh_buckets: list[dict[tuple[int, ...], list[str]]] = [defaultdict(list) for _ in range(lsh_bands)]
        self._doc_shingles: dict[str, set[str]] = {}
        self._doc_sigs: dict[str, tuple[int, ...]] = {}

    def minhash_signature(self, shingles: Iterable[str]) -> tuple[int, ...]:
        hashed = [_hash64(s) for s in shingles]
        if not hashed:
            return tuple(_MERSENNE_61 for _ in range(self.minhash_perm))
        sig: list[int] = []
        p = _MERSENNE_61
        for a, b in self._perms:
            m = p
            for h in hashed:
                v = (a * h + b) % p
                if v < m:
                    m = v
            sig.append(m)
        return tuple(sig)

    def add_training_doc(self, doc_id: str, text: str) -> None:
        # 1. Exact word N-gram inverted index.
        toks = normalize_tokens(text)
        for ng in word_ngrams(toks, self.ngram_n):
            self._ngram_inv[ng].append(doc_id)

        # 2. Structural AST fingerprint for Python code snippets.
        ast_sig = canonicalize_python_ast(text)
        if ast_sig is not None and len(ast_sig) >= 40:
            self._ast_inv[ast_sig] = doc_id

        # 3. 128-permutation MinHash + LSH banding over word 3-grams + char 5-shingles.
        shingles = char_shingles(text, k=5)
        sig = self.minhash_signature(shingles)
        self._doc_shingles[doc_id] = shingles
        self._doc_sigs[doc_id] = sig
        r = self.band_rows
        for band_idx in range(self.lsh_bands):
            key = sig[band_idx * r : (band_idx + 1) * r]
            self._lsh_buckets[band_idx][key].append(doc_id)

    def scan_eval_item(self, eval_id: str, text: str) -> ContaminationHit:
        # Signal 1: Exact N-gram substring match.
        toks = normalize_tokens(text)
        eval_ngrams = word_ngrams(toks, self.ngram_n)
        if eval_ngrams:
            hit_counts: dict[str, int] = defaultdict(int)
            for ng in eval_ngrams:
                for doc_id in self._ngram_inv.get(ng, ()):
                    hit_counts[doc_id] += 1
            if hit_counts:
                best_doc, best_cnt = max(hit_counts.items(), key=lambda kv: kv[1])
                overlap = best_cnt / len(eval_ngrams)
                if overlap >= 0.25 or best_cnt >= 2:
                    return ContaminationHit(
                        eval_id=eval_id,
                        contaminated=True,
                        signal="EXACT_NGRAM",
                        matched_doc_id=best_doc,
                        score=round(overlap, 4),
                    )

        # Signal 2: Identifier-invariant AST structural clone detection (catches variable-renamed code leaks).
        ast_sig = canonicalize_python_ast(text)
        if ast_sig is not None and ast_sig in self._ast_inv:
            return ContaminationHit(
                eval_id=eval_id,
                contaminated=True,
                signal="AST_STRUCTURAL_CLONE",
                matched_doc_id=self._ast_inv[ast_sig],
                score=1.0,
            )

        # Signal 3: LSH candidate retrieval + exact Jaccard verification (catches paraphrased contamination).
        shingles = char_shingles(text, k=5)
        sig = self.minhash_signature(shingles)
        candidates: set[str] = set()
        r = self.band_rows
        for band_idx in range(self.lsh_bands):
            key = sig[band_idx * r : (band_idx + 1) * r]
            for doc_id in self._lsh_buckets[band_idx].get(key, ()):
                candidates.add(doc_id)

        best_jaccard = 0.0
        best_cand: str | None = None
        for cand_id in candidates:
            other = self._doc_shingles[cand_id]
            union_sz = len(shingles | other)
            if union_sz > 0:
                j = len(shingles & other) / union_sz
                if j > best_jaccard:
                    best_jaccard = j
                    best_cand = cand_id

        if best_cand is not None and best_jaccard >= self.jaccard_threshold:
            return ContaminationHit(
                eval_id=eval_id,
                contaminated=True,
                signal="MINHASH_LSH_PARAPHRASE",
                matched_doc_id=best_cand,
                score=round(best_jaccard, 4),
            )

        return ContaminationHit(
            eval_id=eval_id,
            contaminated=False,
            signal="CLEAN",
            matched_doc_id=best_cand,
            score=round(best_jaccard, 4),
        )
