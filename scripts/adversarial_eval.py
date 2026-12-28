"""Run deterministic adversarial obfuscation benchmark on phishing email detectors."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishing_detector.adversarial import EVASION_TACTICS, split_url_segments
from phishing_detector.config import load_config
from phishing_detector.models.onnx_bert import INT8_ONNX_FILENAME, OnnxBertPhishingDetector

REQUIRED_THRESHOLD_KEYS: list[str] = [
    "BERT Transformer (ONNX INT8)",
    "Logistic Regression",
    "Random Forest",
]

BENIGN_NOISE_TACTICS: tuple[str, ...] = ("character_swaps", "leetspeak")


def load_required_thresholds(
    thresholds_path: Path,
    required_keys: list[str],
) -> dict[str, float]:
    """Load calibrated thresholds strictly; fail loudly if the file or any key is missing."""
    if not thresholds_path.exists():
        raise FileNotFoundError(
            f"Calibrated thresholds file not found at '{thresholds_path}'."
        )

    with thresholds_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError(
            f"Expected JSON object in '{thresholds_path}', got {type(data).__name__}."
        )

    resolved: dict[str, float] = {}
    for key in required_keys:
        if key not in data:
            raise KeyError(
                f"Missing required calibrated threshold '{key}' in '{thresholds_path}'."
            )
        raw_val = data[key]
        if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
            raise ValueError(
                f"Threshold '{key}' in '{thresholds_path}' must be numeric, got {raw_val!r}."
            )
        val = float(raw_val)
        if not math.isfinite(val):
            raise ValueError(
                f"Threshold '{key}' in '{thresholds_path}' must be finite, got {raw_val!r}."
            )
        resolved[key] = val

    return resolved


def _truncate_snippet(text: str, max_chars: int = 320, center_pos: int | None = None) -> str:
    """Keep snippet readable, optionally centering the window around a diff offset."""
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    if center_pos is None or center_pos < max_chars // 2:
        return compact[: max_chars - 3].rstrip() + "..."
    start = max(0, center_pos - max_chars // 3)
    end = min(len(compact), start + max_chars - 6)
    if end == len(compact):
        start = max(0, end - (max_chars - 3))
        return "..." + compact[start:end].lstrip()
    return "..." + compact[start:end].strip() + "..."


def _first_diff_pos(left: str, right: str) -> int | None:
    """Return the index of the first differing character between two normalized snippets."""
    for idx, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return idx
    if len(left) != len(right):
        return min(len(left), len(right))
    return None


def _pick_examples(
    clean_texts: list[str],
    attacked_texts: list[str],
    sample_indices: list[int],
    max_examples: int = 2,
) -> list[dict[str, Any]]:
    """Select up to ``max_examples`` changed snippets, preferring those containing URLs."""
    changed_with_url: list[int] = []
    changed_plain: list[int] = []
    for pos, (clean, attacked) in enumerate(zip(clean_texts, attacked_texts)):
        if clean == attacked:
            continue
        has_url = any(is_url for is_url, _ in split_url_segments(clean))
        if has_url:
            changed_with_url.append(pos)
        else:
            changed_plain.append(pos)

    chosen = (changed_with_url + changed_plain)[:max_examples]
    if not chosen:
        chosen = list(range(min(max_examples, len(clean_texts))))

    snippets: list[dict[str, Any]] = []
    for pos in chosen:
        clean_compact = " ".join(clean_texts[pos].split())
        attacked_compact = " ".join(attacked_texts[pos].split())
        diff_pos = _first_diff_pos(clean_compact, attacked_compact)
        snippets.append(
            {
                "sample_index": int(sample_indices[pos]),
                "clean": _truncate_snippet(clean_texts[pos], center_pos=diff_pos),
                "attacked": _truncate_snippet(attacked_texts[pos], center_pos=diff_pos),
            }
        )
    return snippets


def _score_models(
    texts: list[str],
    bert_onnx: OnnxBertPhishingDetector,
    email_pipe: Any,
    lr_email: Any,
    rf_email: Any,
    batch_size: int,
    max_length: int,
) -> dict[str, np.ndarray]:
    """Compute phishing probabilities for all three email models on the same text batch."""
    X_email = email_pipe.transform(texts)
    return {
        "BERT Transformer (ONNX INT8)": bert_onnx.predict_proba(
            texts,
            batch_size=batch_size,
            max_length=max_length,
        ),
        "Logistic Regression": lr_email.predict_proba(X_email)[:, 1].astype(np.float64),
        "Random Forest": rf_email.predict_proba(X_email)[:, 1].astype(np.float64),
    }


def _format_markdown_table(rows: list[dict[str, Any]]) -> str:
    """Render evaluation results as a clean Markdown table."""
    lines = [
        "| Model | Tactic | Threshold | Clean Recall (%) | Attacked Recall (%) | Drop (pp) | Clean Mean Prob | Attacked Mean Prob | Mean Prob Drop |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | `{r['tactic']}` | {r['threshold']:.4f} | "
            f"{r['clean_recall']:.2f} | {r['attacked_recall']:.2f} | "
            f"{r['recall_drop_pp']:.2f} | {r['clean_mean_prob']:.4f} | "
            f"{r['attacked_mean_prob']:.4f} | {r['mean_prob_drop']:.4f} |"
        )
    return "\n".join(lines)


def _format_benign_fpr_table(rows: list[dict[str, Any]]) -> str:
    """Render benign-email noise FPR results as a compact Markdown table."""
    lines = [
        "| Model | Tactic | Threshold | Clean FPR (%) | Attacked FPR (%) | FPR Increase (pp) | Clean Mean Prob | Attacked Mean Prob | Mean Prob Increase |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | `{r['tactic']}` | {r['threshold']:.4f} | "
            f"{r['clean_fpr']:.2f} | {r['attacked_fpr']:.2f} | "
            f"{r['fpr_increase_pp']:.2f} | {r['clean_mean_prob']:.4f} | "
            f"{r['attacked_mean_prob']:.4f} | {r['mean_prob_increase']:.4f} |"
        )
    return "\n".join(lines)


def run_benchmark(
    config_path: str | Path = "configs/default.yaml",
    max_samples: int = 500,
    seed: int = 42,
    batch_size: int = 32,
    max_length: int = 256,
) -> dict[str, Any]:
    """Run the full adversarial robustness benchmark and persist JSON/CSV reports."""
    start_time = time.perf_counter()
    cfg = load_config(config_path)

    processed_dir = Path(cfg.paths.processed_dir)
    artifacts_dir = Path(cfg.paths.artifacts_dir)
    reports_dir = Path(cfg.paths.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    thresholds_path = artifacts_dir / "calibrated_thresholds.json"
    thresholds = load_required_thresholds(thresholds_path, REQUIRED_THRESHOLD_KEYS)

    test_csv = processed_dir / "email_test.csv"
    df_test = pd.read_csv(test_csv)
    phishing_df = df_test[df_test["label"] == 1].copy()
    total_phishing = len(phishing_df)
    if total_phishing == 0:
        raise ValueError(f"No phishing rows (label == 1) found in '{test_csv}'.")

    if max_samples > 0 and total_phishing > max_samples:
        sample_df = phishing_df.sample(n=max_samples, random_state=seed)
    else:
        sample_df = phishing_df

    sample_indices = [int(i) for i in sample_df.index.tolist()]
    clean_texts = sample_df["text"].fillna("").astype(str).tolist()
    num_samples = len(clean_texts)

    bert_onnx = OnnxBertPhishingDetector(
        onnx_dir=cfg.paths.bert_onnx_dir,
        model_filename=INT8_ONNX_FILENAME,
        use_quantized=True,
        threshold=thresholds["BERT Transformer (ONNX INT8)"],
    )
    email_pipe = joblib.load(artifacts_dir / "email_feature_pipeline.joblib")
    lr_email = joblib.load(artifacts_dir / "lr_email.joblib")
    rf_email = joblib.load(artifacts_dir / "rf_email.joblib")

    print(
        f"Evaluating {len(REQUIRED_THRESHOLD_KEYS)} models on {num_samples} clean phishing emails "
        f"(seed={seed}, total phishing in test={total_phishing})..."
    )
    clean_scores = _score_models(
        texts=clean_texts,
        bert_onnx=bert_onnx,
        email_pipe=email_pipe,
        lr_email=lr_email,
        rf_email=rf_email,
        batch_size=batch_size,
        max_length=max_length,
    )

    clean_baseline: dict[str, dict[str, float]] = {}
    for model_name in REQUIRED_THRESHOLD_KEYS:
        tau = thresholds[model_name]
        probs = clean_scores[model_name]
        clean_baseline[model_name] = {
            "threshold": tau,
            "clean_recall": float((probs >= tau).mean() * 100.0),
            "clean_mean_prob": float(probs.mean()),
        }

    results: list[dict[str, Any]] = []
    examples: dict[str, list[dict[str, Any]]] = {}

    for tactic_name, mutator in EVASION_TACTICS.items():
        print(f"Running tactic '{tactic_name}' on {num_samples} emails...")
        attacked_texts = [mutator(text, seed) for text in clean_texts]
        examples[tactic_name] = _pick_examples(
            clean_texts=clean_texts,
            attacked_texts=attacked_texts,
            sample_indices=sample_indices,
            max_examples=2,
        )

        attacked_scores = _score_models(
            texts=attacked_texts,
            bert_onnx=bert_onnx,
            email_pipe=email_pipe,
            lr_email=lr_email,
            rf_email=rf_email,
            batch_size=batch_size,
            max_length=max_length,
        )

        for model_name in REQUIRED_THRESHOLD_KEYS:
            tau = thresholds[model_name]
            c_probs = clean_scores[model_name]
            a_probs = attacked_scores[model_name]
            c_recall = float((c_probs >= tau).mean() * 100.0)
            a_recall = float((a_probs >= tau).mean() * 100.0)

            results.append(
                {
                    "model": model_name,
                    "tactic": tactic_name,
                    "num_samples": num_samples,
                    "threshold": tau,
                    "clean_recall": c_recall,
                    "attacked_recall": a_recall,
                    "recall_drop_pp": c_recall - a_recall,
                    "clean_mean_prob": float(c_probs.mean()),
                    "attacked_mean_prob": float(a_probs.mean()),
                    "mean_prob_drop": float((c_probs - a_probs).mean()),
                }
            )

    # --- Benign Email Noise Check (False Positive Rate) ---
    legit_df = df_test[df_test["label"] == 0].copy()
    total_legit = len(legit_df)
    if total_legit == 0:
        raise ValueError(f"No legitimate rows (label == 0) found in '{test_csv}'.")

    if max_samples > 0 and total_legit > max_samples:
        benign_sample_df = legit_df.sample(n=max_samples, random_state=seed)
    else:
        benign_sample_df = legit_df

    benign_clean_texts = benign_sample_df["text"].fillna("").astype(str).tolist()
    benign_num_samples = len(benign_clean_texts)

    print(
        f"Evaluating {len(REQUIRED_THRESHOLD_KEYS)} models on {benign_num_samples} clean legitimate emails "
        f"(seed={seed}, total legit in test={total_legit})..."
    )
    benign_clean_scores = _score_models(
        texts=benign_clean_texts,
        bert_onnx=bert_onnx,
        email_pipe=email_pipe,
        lr_email=lr_email,
        rf_email=rf_email,
        batch_size=batch_size,
        max_length=max_length,
    )

    benign_clean_baseline: dict[str, dict[str, float]] = {}
    for model_name in REQUIRED_THRESHOLD_KEYS:
        tau = thresholds[model_name]
        probs = benign_clean_scores[model_name]
        benign_clean_baseline[model_name] = {
            "threshold": tau,
            "clean_fpr": float((probs >= tau).mean() * 100.0),
            "clean_mean_prob": float(probs.mean()),
        }

    benign_results: list[dict[str, Any]] = []
    for tactic_name in BENIGN_NOISE_TACTICS:
        mutator = EVASION_TACTICS[tactic_name]
        print(f"Running benign noise tactic '{tactic_name}' on {benign_num_samples} emails...")
        benign_attacked_texts = [mutator(text, seed) for text in benign_clean_texts]
        benign_attacked_scores = _score_models(
            texts=benign_attacked_texts,
            bert_onnx=bert_onnx,
            email_pipe=email_pipe,
            lr_email=lr_email,
            rf_email=rf_email,
            batch_size=batch_size,
            max_length=max_length,
        )

        for model_name in REQUIRED_THRESHOLD_KEYS:
            tau = thresholds[model_name]
            c_probs = benign_clean_scores[model_name]
            a_probs = benign_attacked_scores[model_name]
            c_fpr = float((c_probs >= tau).mean() * 100.0)
            a_fpr = float((a_probs >= tau).mean() * 100.0)

            benign_results.append(
                {
                    "model": model_name,
                    "tactic": tactic_name,
                    "num_samples": benign_num_samples,
                    "threshold": tau,
                    "clean_fpr": c_fpr,
                    "attacked_fpr": a_fpr,
                    "fpr_increase_pp": a_fpr - c_fpr,
                    "clean_mean_prob": float(c_probs.mean()),
                    "attacked_mean_prob": float(a_probs.mean()),
                    "mean_prob_increase": float((a_probs - c_probs).mean()),
                }
            )

    elapsed = time.perf_counter() - start_time
    report: dict[str, Any] = {
        "metadata": {
            "dataset": str(test_csv).replace("\\", "/"),
            "filter": "label == 1",
            "seed": seed,
            "max_samples": max_samples,
            "num_samples": num_samples,
            "total_phishing_in_test": total_phishing,
            "total_legit_in_test": total_legit,
            "benign_num_samples": benign_num_samples,
            "bert_backend": bert_onnx.backend,
            "bert_model_path": str(bert_onnx.model_path).replace("\\", "/"),
            "thresholds_path": str(thresholds_path).replace("\\", "/"),
            "bert_batch_size": batch_size,
            "bert_max_length": max_length,
            "elapsed_seconds": round(elapsed, 2),
        },
        "thresholds": thresholds,
        "clean_baseline": clean_baseline,
        "results": results,
        "benign_noise_fpr": {
            "filter": "label == 0",
            "seed": seed,
            "num_samples": benign_num_samples,
            "total_legit_in_test": total_legit,
            "tactics": list(BENIGN_NOISE_TACTICS),
            "clean_baseline": benign_clean_baseline,
            "results": benign_results,
        },
        "examples": examples,
    }

    csv_path = reports_dir / "adversarial_eval.csv"
    json_path = reports_dir / "adversarial_eval.json"

    pd.DataFrame(results).to_csv(csv_path, index=False)
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print()
    print(_format_markdown_table(results))
    print()
    print("Benign Email Noise Check (FPR):")
    print(_format_benign_fpr_table(benign_results))
    print()
    print(f"Saved JSON report: {json_path}")
    print(f"Saved CSV report:  {csv_path}")
    print(f"Total elapsed:     {elapsed:.2f}s")
    return report


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate email phishing detectors against deterministic evasion tactics"
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--max-samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-length", type=int, default=256)
    args = parser.parse_args()

    run_benchmark(
        config_path=args.config,
        max_samples=args.max_samples,
        seed=args.seed,
        batch_size=args.batch_size,
        max_length=args.max_length,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
