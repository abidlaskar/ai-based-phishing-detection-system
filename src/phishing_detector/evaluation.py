"""Security-focused evaluation: Recall at fixed FPR and validation-calibrated thresholds."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from phishing_detector.config import PipelineConfig


def compute_fpr(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Compute False Positive Rate = FP / (FP + TN)."""
    tn, fp, _, _ = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    denom = fp + tn
    return float(fp / denom) if denom > 0 else 0.0


def recall_at_fixed_fpr(
    y_true: np.ndarray,
    y_score: np.ndarray,
    target_fpr: float,
) -> tuple[float, float, float]:
    """Return (max_recall, actual_fpr, threshold) among ROC operating points with FPR <= target_fpr."""
    fpr, tpr, thresholds = roc_curve(y_true, y_score)
    valid_mask = fpr <= target_fpr + 1e-12
    if not np.any(valid_mask):
        return 0.0, 0.0, 1.0

    best_idx = int(np.where(valid_mask)[0][-1])
    return float(tpr[best_idx]), float(fpr[best_idx]), float(thresholds[best_idx])


def select_threshold_for_fpr(
    y_val: np.ndarray,
    val_scores: np.ndarray,
    target_fpr: float = 0.01,
) -> tuple[float, float, float]:
    """Select the lowest probability threshold on validation set satisfying FPR <= target_fpr."""
    _, _, threshold = recall_at_fixed_fpr(y_val, val_scores, target_fpr)
    # Handle +inf threshold from roc_curve when target_fpr allows 0 FPs
    if not np.isfinite(threshold):
        threshold = float(np.max(val_scores) + 1e-6)
    val_preds = (val_scores >= threshold).astype(int)
    val_fpr = compute_fpr(y_val, val_preds)
    val_recall = float(recall_score(y_val, val_preds, zero_division=0))
    return float(threshold), val_fpr, val_recall


def evaluate_scores(
    name: str,
    architecture: str,
    domain: str,
    y_val: np.ndarray,
    val_scores: np.ndarray,
    y_test: np.ndarray,
    test_scores: np.ndarray,
    target_fprs: list[float],
    calibration_target_fpr: float = 0.01,
) -> dict[str, Any]:
    """Evaluate predictions at default 0.50 threshold, fixed-FPR ROC points, and val-calibrated threshold."""
    default_preds = (test_scores >= 0.50).astype(int)
    default_fpr = compute_fpr(y_test, default_preds)

    cal_threshold, val_fpr_at_cal, val_recall_at_cal = select_threshold_for_fpr(
        y_val, val_scores, target_fpr=calibration_target_fpr
    )
    cal_test_preds = (test_scores >= cal_threshold).astype(int)
    cal_test_fpr = compute_fpr(y_test, cal_test_preds)
    cal_test_recall = float(recall_score(y_test, cal_test_preds, zero_division=0))
    cal_test_prec = float(precision_score(y_test, cal_test_preds, zero_division=0))

    metrics: dict[str, Any] = {
        "Domain": domain,
        "Model": name,
        "Architecture": architecture,
        "Test_Samples": int(len(y_test)),
        "Accuracy": float(accuracy_score(y_test, default_preds)),
        "Precision": float(precision_score(y_test, default_preds, zero_division=0)),
        "Recall": float(recall_score(y_test, default_preds, zero_division=0)),
        "FPR_at_0.5": default_fpr,
        "F1_Score": float(f1_score(y_test, default_preds, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_test, test_scores)),
        "PR_AUC": float(average_precision_score(y_test, test_scores)),
        "Cal_Threshold_1pct_FPR": cal_threshold,
        "Val_FPR_at_Cal": val_fpr_at_cal,
        "Val_Recall_at_Cal": val_recall_at_cal,
        "Test_Recall_at_Cal_1pct_FPR": cal_test_recall,
        "Test_FPR_at_Cal_1pct_FPR": cal_test_fpr,
        "Test_Precision_at_Cal_1pct_FPR": cal_test_prec,
    }

    for fpr_target in target_fprs:
        rec_at_fpr, actual_fpr, _ = recall_at_fixed_fpr(y_test, test_scores, fpr_target)
        pct_label = f"{fpr_target * 100:g}pct"
        metrics[f"Recall_at_{pct_label}_FPR"] = rec_at_fpr
        metrics[f"Actual_FPR_at_{pct_label}"] = actual_fpr

    return metrics


def _get_model_scores(model, X) -> np.ndarray:
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        raw = model.decision_function(X)
        return 1.0 / (1.0 + np.exp(-raw))
    return model.predict(X).astype(float)


def _plot_low_fpr_roc(
    roc_entries: list[tuple[str, np.ndarray, np.ndarray]],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5.5))
    for label, y_true, scores in roc_entries:
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc_val = roc_auc_score(y_true, scores)
        ax.plot(fpr * 100.0, tpr * 100.0, linewidth=2, label=f"{label} (AUC={auc_val:.4f})")

    ax.axvline(1.0, color="#DC2626", linestyle="--", linewidth=1.5, label="1.0% FPR Target")
    ax.axvline(0.5, color="#F59E0B", linestyle=":", linewidth=1.3, label="0.5% FPR Target")
    ax.set_xlim(0.0, 5.0)
    ax.set_ylim(0.0, 102.0)
    ax.set_xlabel("False Positive Rate (%)")
    ax.set_ylabel("Phishing Recall / True Positive Rate (%)")
    ax.set_title("Low-FPR Operating Region (0% - 5% FPR) on Leak-Free Test Split")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(loc="lower right", fontsize=9)
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close(fig)


def evaluate_all_models(
    cfg: PipelineConfig,
    include_bert: bool = True,
) -> pd.DataFrame:
    """Evaluate trained email and URL models on leak-free val/test splits and save reports."""
    processed_dir = Path(cfg.paths.processed_dir)
    artifacts_dir = Path(cfg.paths.artifacts_dir)
    reports_dir = Path(cfg.paths.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)

    email_val = pd.read_csv(processed_dir / "email_val.csv")
    email_test = pd.read_csv(processed_dir / "email_test.csv")
    url_val = pd.read_csv(processed_dir / "url_val.csv")
    url_test = pd.read_csv(processed_dir / "url_test.csv")

    email_pipe = joblib.load(artifacts_dir / "email_feature_pipeline.joblib")
    nb_email = joblib.load(artifacts_dir / "nb_email.joblib")
    lr_email = joblib.load(artifacts_dir / "lr_email.joblib")
    rf_email = joblib.load(artifacts_dir / "rf_email.joblib")
    url_pipe = joblib.load(artifacts_dir / "url_feature_pipeline.joblib")
    xgb_url = joblib.load(artifacts_dir / "xgb_url.joblib")
    rf_url = joblib.load(artifacts_dir / "rf_url.joblib")
    lr_url = joblib.load(artifacts_dir / "lr_url.joblib")

    X_val_e = email_pipe.transform(email_val["text"].fillna(""), email_val["clean_text"].fillna(""))
    y_val_e = email_val["label"].to_numpy()
    X_test_e = email_pipe.transform(email_test["text"].fillna(""), email_test["clean_text"].fillna(""))
    y_test_e = email_test["label"].to_numpy()

    X_val_u = url_pipe.transform(url_val["url"].fillna(""))
    y_val_u = url_val["label"].to_numpy()
    X_test_u = url_pipe.transform(url_test["url"].fillna(""))
    y_test_u = url_test["label"].to_numpy()

    records: list[dict[str, Any]] = []
    roc_entries: list[tuple[str, np.ndarray, np.ndarray]] = []
    calibrated_thresholds: dict[str, float] = {}

    email_models = [
        ("Naive Bayes", "TF-IDF + Bayes", nb_email),
        ("Logistic Regression", "TF-IDF + Linear", lr_email),
        ("Random Forest", "TF-IDF + Ensembles", rf_email),
    ]

    for name, arch, model in email_models:
        val_scores = _get_model_scores(model, X_val_e)
        test_scores = _get_model_scores(model, X_test_e)
        row = evaluate_scores(
            name=name,
            architecture=arch,
            domain="Email",
            y_val=y_val_e,
            val_scores=val_scores,
            y_test=y_test_e,
            test_scores=test_scores,
            target_fprs=cfg.evaluation.target_fprs,
            calibration_target_fpr=cfg.evaluation.calibration_target_fpr,
        )
        records.append(row)
        roc_entries.append((f"Email: {name}", y_test_e, test_scores))
        calibrated_thresholds[name] = row["Cal_Threshold_1pct_FPR"]

    if include_bert:
        val_texts = email_val["text"].fillna("").astype(str).tolist()
        test_texts = email_test["text"].fillna("").astype(str).tolist()
        y_val_b = y_val_e
        y_test_b = y_test_e

        max_n = cfg.evaluation.bert_eval_max_samples
        if max_n and max_n > 0:
            val_texts = val_texts[:max_n]
            y_val_b = y_val_b[:max_n]
            test_texts = test_texts[:max_n]
            y_test_b = y_test_b[:max_n]

        from phishing_detector.models.bert_classifier import BertPhishingDetector

        bert = BertPhishingDetector(
            model_path_or_name=None,
            local_dir=cfg.paths.bert_local_dir,
        )
        val_scores_b = bert.predict_proba(
            val_texts,
            batch_size=cfg.evaluation.bert_batch_size,
            max_length=cfg.evaluation.bert_max_length,
        )
        test_scores_b = bert.predict_proba(
            test_texts,
            batch_size=cfg.evaluation.bert_batch_size,
            max_length=cfg.evaluation.bert_max_length,
        )
        row = evaluate_scores(
            name="BERT Transformer",
            architecture=f"Transformer ({Path(bert.model_name).name})",
            domain="Email",
            y_val=y_val_b,
            val_scores=val_scores_b,
            y_test=y_test_b,
            test_scores=test_scores_b,
            target_fprs=cfg.evaluation.target_fprs,
            calibration_target_fpr=cfg.evaluation.calibration_target_fpr,
        )
        records.append(row)
        roc_entries.append(("Email: BERT Transformer (PyTorch)", y_test_b, test_scores_b))
        calibrated_thresholds["BERT Transformer (PyTorch)"] = row["Cal_Threshold_1pct_FPR"]

        onnx_dir = Path(cfg.paths.bert_onnx_dir)
        from phishing_detector.models.onnx_bert import (
            FP32_ONNX_FILENAME,
            INT8_ONNX_FILENAME,
            OnnxBertPhishingDetector,
        )

        for onnx_filename, use_quantized, display_name in (
            (FP32_ONNX_FILENAME, False, "BERT Transformer (ONNX FP32)"),
            (INT8_ONNX_FILENAME, True, "BERT Transformer (ONNX INT8)"),
        ):
            if not (onnx_dir / onnx_filename).exists():
                continue
            onnx_detector = OnnxBertPhishingDetector(
                onnx_dir=onnx_dir,
                model_filename=onnx_filename,
                use_quantized=use_quantized,
            )
            val_scores_o = onnx_detector.predict_proba(
                val_texts,
                batch_size=cfg.evaluation.bert_batch_size,
                max_length=cfg.evaluation.bert_max_length,
            )
            tau_o, _, _ = select_threshold_for_fpr(
                y_val_b,
                val_scores_o,
                target_fpr=cfg.evaluation.calibration_target_fpr,
            )
            calibrated_thresholds[display_name] = float(tau_o)

    url_models = [
        ("URL Logistic Regression", "Char TF-IDF + Lexical + Linear", lr_url),
        ("URL Random Forest", "Char TF-IDF + Lexical + Calibrated RF", rf_url),
        ("URL XGBoost", "Char TF-IDF + Lexical + XGBoost", xgb_url),
    ]
    for name, arch, model in url_models:
        val_scores = _get_model_scores(model, X_val_u)
        test_scores = _get_model_scores(model, X_test_u)
        row = evaluate_scores(
            name=name,
            architecture=arch,
            domain="URL",
            y_val=y_val_u,
            val_scores=val_scores,
            y_test=y_test_u,
            test_scores=test_scores,
            target_fprs=cfg.evaluation.target_fprs,
            calibration_target_fpr=cfg.evaluation.calibration_target_fpr,
        )
        records.append(row)
        roc_entries.append((name, y_test_u, test_scores))
        calibrated_thresholds[name] = row["Cal_Threshold_1pct_FPR"]

    results_df = pd.DataFrame(records)
    results_df.to_csv(reports_dir / "evaluation_results.csv", index=False)
    with (reports_dir / "evaluation_results.json").open("w", encoding="utf-8") as f:
        json.dump(records, f, indent=2)
    with (artifacts_dir / "calibrated_thresholds.json").open("w", encoding="utf-8") as f:
        json.dump(calibrated_thresholds, f, indent=2)

    _plot_low_fpr_roc(roc_entries, reports_dir / "roc_fpr_comparison.png")
    return results_df
