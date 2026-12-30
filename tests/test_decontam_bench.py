"""Unit and adversarial contamination tests for DecontamBench."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from decontam_bench import (
    MultiSignalContaminationIndex,
    canonicalize_python_ast,
    min_k_prob_score,
    order_exchangeability_test,
    run_benchmark,
    zlib_perplexity_ratio,
)
from decontam_bench.cli import main as cli_main


class TestDecontamBench(unittest.TestCase):
    def test_ast_identifier_canonicalization_catches_renamed_code(self) -> None:
        a = "def add_vals(x, y):\n    total = x + y\n    return total\n"
        b = "def sum_nums(alpha, beta):\n    result = alpha + beta\n    return result\n"
        self.assertEqual(canonicalize_python_ast(a), canonicalize_python_ast(b))

    def test_full_4_attack_contamination_benchmark(self) -> None:
        report = run_benchmark(seed=2026)
        c = report["text_and_ast_contamination"]
        self.assertEqual(c["precision"], 1.0)
        self.assertEqual(c["recall"], 1.0)
        self.assertEqual(c["f1"], 1.0)
        self.assertEqual(c["false_positive_rate"], 0.0)
        self.assertGreater(report["membership_forensics"]["min_k_prob_auc"], 0.90)
        self.assertTrue(report["membership_forensics"]["order_exchangeability"]["order_memorization_detected"])
        self.assertFalse(report["curriculum_audit"]["healthy_mix"]["collapse_risk_flagged"])
        self.assertTrue(report["curriculum_audit"]["collapsed_self_play_mix"]["collapse_risk_flagged"])

    def test_min_k_prob_and_zlib_ratio(self) -> None:
        lps = [-0.5, -0.4, -4.0, -3.5, -0.2, -0.3, -0.6, -0.5, -0.4, -0.1]
        self.assertAlmostEqual(min_k_prob_score(lps, k_pct=0.20), -3.75, places=6)
        ratio = zlib_perplexity_ratio("deterministic test string for zlib compression", lps)
        self.assertGreater(ratio, 0.0)

    def test_order_exchangeability_null_vs_memorized(self) -> None:
        clean = order_exchangeability_test(-10.0, [-9.8, -10.1, -9.9, -10.2, -9.7], alpha=0.01)
        self.assertFalse(clean.order_memorization_detected)
        mem = order_exchangeability_test(-5.0, [-10.0] * 199, alpha=0.01)
        self.assertTrue(mem.order_memorization_detected)
        self.assertAlmostEqual(mem.p_value, 1 / 200, places=6)

    def test_cli_scan_and_benchmark(self) -> None:
        self.assertEqual(cli_main(["benchmark", "--seed", "2026", "--json"]), 0)
        with tempfile.TemporaryDirectory() as tmp:
            tr = Path(tmp) / "train.txt"
            ev = Path(tmp) / "eval.txt"
            tr.write_text("Quantized FP8 kernels accelerate large transformer inference across multi node clusters.\n", encoding="utf-8")
            ev.write_text("Quantized FP8 kernels accelerate large transformer inference across multi node clusters.\n", encoding="utf-8")
            self.assertEqual(cli_main(["scan", "--train", str(tr), "--eval", str(ev), "--fail-on-contamination"]), 1)


if __name__ == "__main__":
    unittest.main()
