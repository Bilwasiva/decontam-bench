"""Command-line interface for DecontamBench."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

from .benchmark import run_benchmark
from .minhash import MultiSignalContaminationIndex


def _cmd_benchmark(args: argparse.Namespace) -> int:
    report = run_benchmark(seed=args.seed)
    if args.json:
        print(json.dumps(report, indent=2))
        return 0

    c = report["text_and_ast_contamination"]
    m = report["membership_forensics"]
    ex = m["order_exchangeability"]
    ch = report["curriculum_audit"]["healthy_mix"]
    cc = report["curriculum_audit"]["collapsed_self_play_mix"]

    print(f"DecontamBench v1.0.0 — LLM Contamination & Curriculum Integrity Benchmark (seed={args.seed})")
    print("=" * 78)
    print(
        f"[Multi-Signal] Precision={c['precision']:.4f} | Recall={c['recall']:.4f} | F1={c['f1']:.4f} | "
        f"Clean Holdout FPR={c['false_positive_rate']:.4f} (TP={c['tp']}, FP={c['fp']}, FN={c['fn']}, TN={c['tn']})"
    )
    for cls_name, counts in c["by_attack_class"].items():
        print(f"   - {cls_name:18s}: {counts['flagged']}/{counts['total']} flagged")
    print(
        f"[Membership]   Min-K% Prob ROC-AUC={m['min_k_prob_auc']:.4f} | "
        f"Order Exchangeability p={ex['p_value']:.4f} (+{ex['advantage_nats']} nats, detected={ex['order_memorization_detected']})"
    )
    print(
        f"[Curriculum]   Healthy mix: distinct-2={ch['distinct_2_ratio']:.4f}, waste={ch['wasted_compute_pct']:.1f}%, collapse={ch['collapse_risk_flagged']} | "
        f"Collapsed mix: distinct-2={cc['distinct_2_ratio']:.4f}, waste={cc['wasted_compute_pct']:.1f}%, collapse={cc['collapse_risk_flagged']}"
    )
    return 0


def _cmd_scan(args: argparse.Namespace) -> int:
    idx = MultiSignalContaminationIndex(ngram_n=args.ngram, jaccard_threshold=args.jaccard)
    train_lines = [line.strip() for line in Path(args.train).read_text(encoding="utf-8").splitlines() if line.strip()]
    eval_lines = [line.strip() for line in Path(args.eval).read_text(encoding="utf-8").splitlines() if line.strip()]
    for i, line in enumerate(train_lines):
        idx.add_training_doc(f"train_{i}", line)
    hits = [idx.scan_eval_item(f"eval_{i}", line) for i, line in enumerate(eval_lines)]
    flagged = [h for h in hits if h.contaminated]
    payload = {
        "train_docs": len(train_lines),
        "eval_items": len(eval_lines),
        "contaminated_count": len(flagged),
        "contamination_rate_pct": round(100.0 * len(flagged) / max(1, len(eval_lines)), 2),
        "hits": [asdict(h) for h in flagged],
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(
            f"[SCAN] {payload['contaminated_count']}/{payload['eval_items']} eval items contaminated "
            f"({payload['contamination_rate_pct']:.2f}%)"
        )
    return 1 if flagged and args.fail_on_contamination else 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="decontam-bench",
        description="Multi-signal LLM benchmark contamination scanner & synthetic curriculum auditor.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bench = sub.add_parser("benchmark", help="Run the 4-attack contamination & curriculum benchmark suite.")
    p_bench.add_argument("--seed", type=int, default=2026)
    p_bench.add_argument("--json", action="store_true")
    p_bench.set_defaults(func=_cmd_benchmark)

    p_scan = sub.add_parser("scan", help="Scan a line-delimited eval file against a training corpus file.")
    p_scan.add_argument("--train", required=True, help="Path to line-delimited training corpus file.")
    p_scan.add_argument("--eval", required=True, help="Path to line-delimited evaluation set file.")
    p_scan.add_argument("--ngram", type=int, default=8)
    p_scan.add_argument("--jaccard", type=float, default=0.42)
    p_scan.add_argument("--fail-on-contamination", action="store_true")
    p_scan.add_argument("--json", action="store_true")
    p_scan.set_defaults(func=_cmd_scan)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
