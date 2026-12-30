# DecontamBench

[![CI](https://github.com/Bilwasiva/decontam-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/Bilwasiva/decontam-bench/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![Zero Dependencies](https://img.shields.io/badge/dependencies-0%20stdlib%20only-0d9488.svg)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/License-MIT-slate.svg)](LICENSE)

**Zero-dependency multi-signal LLM benchmark contamination scanner, AST code-clone detector, MinHash/LSH paraphrase engine, black-box membership forensics (`Min-K% Prob` + Order Exchangeability), and synthetic curriculum collapse auditor.**

Pure Python 3.10–3.13 standard library.

---

## Executed Benchmark Results (`decontam-bench benchmark --seed 2026`)

| Audit Pillar | Measured Result |
|---|---|
| **Multi-Signal Text & AST Contamination** (`24` eval items) | **Precision `1.0000` · Recall `1.0000` · F1 `1.0000` · Clean FPR `0.0000`** (`4/4` verbatim, `4/4` paraphrased via 32×4 LSH, `4/4` variable-renamed Python AST clones, `0/12` false alarms) |
| **Black-Box Membership (`Min-K% Prob`)** | **ROC-AUC = `1.0000`** across 160 log-prob traces |
| **Order Exchangeability Permutation Test** (`199` perms) | Canonical advantage **`+2.7425 nats`**, exact **`p = 0.0050`** (`order_memorization_detected = True`) |
| **Synthetic Curriculum & Mode-Collapse Audit** | Healthy mix (`distinct-2 = 0.9867`, `7.784 bits`, `collapse = False`) vs Collapsed self-play (`distinct-2 = 0.0625`, `100.0%` compute waste, `collapse = True`) |

---

## Installation & CLI Quickstart

```bash
pip install git+https://github.com/Bilwasiva/decontam-bench.git

# Run the complete 4-attack contamination & curriculum benchmark
decontam-bench benchmark --seed 2026

# Gate CI on training-vs-eval contamination (exits 1 if contamination detected)
decontam-bench scan --train train_corpus.txt --eval eval_suite.txt --fail-on-contamination
```

---

## Architecture & Citation

See [ARCHITECTURE.md](ARCHITECTURE.md) and [CITATION.cff](CITATION.cff).

**Author:** Bilwasiva Basu Mallick — [Portfolio](https://bilwasiva.github.io/) · [System Spec](https://bilwasiva.github.io/projects/#spec=decontam-bench-oss) · [Open-Source Hub](https://bilwasiva.github.io/opensource/) · [GitHub](https://github.com/Bilwasiva)
