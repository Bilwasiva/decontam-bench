# DecontamBench Architecture

DecontamBench enforces **multi-signal benchmark decontamination and synthetic curriculum quality** before training or publishing LLM evaluation claims.

```text
Training Corpus Shards + Evaluation Benchmark Items + Optional Log-Prob Traces
        │
        ├──► [Signal 1] Exact Word N-Gram Inverted Index (`normalize.py`, `minhash.py`)
        │       └── Catches verbatim & NFKC-obfuscated benchmark copies
        │
        ├──► [Signal 2] Identifier-Canonicalized Python AST Fingerprinting (`normalize.py`)
        │       └── Renames functions & local variables (v0, v1, ...) to catch refactored code leaks
        │
        ├──► [Signal 3] 128-Permutation MinHash + 16-Band LSH (`minhash.py`)
        │       └── Sublinear candidate lookup + exact character-shingle Jaccard for paraphrased leaks
        │
        ├──► [Signal 4] Black-Box Membership & Order Forensics (`membership.py`)
        │       └── Min-K% Prob (Shi et al.), Zlib perplexity ratio, and Oren et al. order-exchangeability
        │           permutation test detecting canonical dataset ordering memorization
        │
        └──► [Signal 5] Synthetic Curriculum & Collapse Auditor (`membership.py`)
                └── Buckets samples into trivial / learnable frontier (10-60%) / impossible and flags
                    recursive self-play mode collapse via distinct-2 and bigram entropy
```
