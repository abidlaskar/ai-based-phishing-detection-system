"""End-to-end leak-free preprocessing, training, calibration, and evaluation pipeline."""

from __future__ import annotations

import argparse
import json
import sys

from phishing_detector.config import load_config
from phishing_detector.evaluation import evaluate_all_models
from phishing_detector.models.baselines import train_baseline_models
from phishing_detector.preprocessing import prepare_datasets


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="Run leak-free phishing detection pipeline")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--skip-bert",
        action="store_true",
        help="Skip BERT evaluation (evaluates fast TF-IDF/URL baselines only)",
    )
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    print("[1/3] Deduplicating corpora, building leak-free splits, and running leakage audit...")
    audit = prepare_datasets(cfg)
    print(json.dumps(audit["email"]["deduplication"], indent=2))
    print("Email leakage audit passed:", audit["email"]["leakage_audit"]["passed"])

    print("\n[2/3] Fitting TF-IDF strictly on train split and training baseline models...")
    train_baseline_models(cfg)

    print("\n[3/3] Calibrating thresholds on val split and evaluating on held-out test split...")
    results_df = evaluate_all_models(cfg, include_bert=not args.skip_bert)
    cols = [
        "Domain",
        "Model",
        "Accuracy",
        "Precision",
        "Recall",
        "FPR_at_0.5",
        "Recall_at_1pct_FPR",
        "Test_Recall_at_Cal_1pct_FPR",
        "Test_FPR_at_Cal_1pct_FPR",
        "ROC_AUC",
    ]
    print("\n=== LEAK-FREE EVALUATION SUMMARY ===")
    print(results_df[cols].to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
