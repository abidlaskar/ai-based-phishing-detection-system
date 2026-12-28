"""Benchmark PyTorch BERT vs ONNX FP32 vs ONNX INT8 latency, throughput, RAM, and accuracy."""

from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from phishing_detector.config import load_config


def _measure_rss_mb() -> float:
    return psutil.Process().memory_info().rss / (1024 * 1024)


def _load_test_emails(test_path: Path, min_requests: int) -> tuple[list[str], np.ndarray]:
    if test_path.exists():
        csv.field_size_limit(min(sys.maxsize, 10_000_000))
        texts: list[str] = []
        labels: list[int] = []
        with test_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                text = (row.get("text") or "").strip()
                label = row.get("label")
                if text and label not in (None, ""):
                    texts.append(text)
                    labels.append(int(float(label)))
        if texts:
            return texts, np.asarray(labels, dtype=int)

    texts = [
        "Urgent: verify your bank account password immediately at http://evil.example/login",
        "Hi team, please find attached the Q3 architecture review slides for tomorrow.",
    ] * max(1, min_requests // 2)
    labels_arr = np.array([1, 0] * max(1, min_requests // 2), dtype=int)
    return texts, labels_arr


def _run_worker(
    backend: str,
    config_path: str,
    num_requests: int,
    warmup: int,
    max_length: int,
    eval_samples: int,
) -> dict[str, Any]:
    cfg = load_config(config_path)
    all_texts, all_labels = _load_test_emails(
        Path(cfg.paths.processed_dir) / "email_test.csv", num_requests
    )
    sample_texts = [all_texts[i % len(all_texts)] for i in range(num_requests)]

    rss_before_load = _measure_rss_mb()
    t_load_start = time.perf_counter()

    if backend == "pytorch":
        from phishing_detector.models.bert_classifier import BertPhishingDetector

        detector: Any = BertPhishingDetector(
            model_path_or_name=None,
            local_dir=cfg.paths.bert_local_dir,
            device="cpu",
        )
        label = "PyTorch (FP32)"
        model_size_mb = None
    elif backend in {"onnx_fp32", "onnx_int8"}:
        from phishing_detector.models.onnx_bert import (
            FP32_ONNX_FILENAME,
            INT8_ONNX_FILENAME,
            OnnxBertPhishingDetector,
        )

        onnx_dir = Path(cfg.paths.bert_onnx_dir)
        is_int8 = backend == "onnx_int8"
        filename = INT8_ONNX_FILENAME if is_int8 else FP32_ONNX_FILENAME
        detector = OnnxBertPhishingDetector(
            onnx_dir=onnx_dir,
            model_filename=filename,
            use_quantized=is_int8,
        )
        label = "ONNX Runtime (INT8)" if is_int8 else "ONNX Runtime (FP32)"
        model_size_mb = round((onnx_dir / filename).stat().st_size / (1024 * 1024), 2)
    else:
        raise ValueError(f"Unknown backend: {backend}")

    load_time_s = time.perf_counter() - t_load_start
    rss_after_load = _measure_rss_mb()

    for i in range(warmup):
        detector.predict(sample_texts[i % len(sample_texts)], max_length=max_length)

    latencies_ms: list[float] = []
    peak_rss_mb = max(rss_after_load, _measure_rss_mb())
    t_bench_start = time.perf_counter()
    for text in sample_texts:
        t0 = time.perf_counter()
        detector.predict(text, max_length=max_length)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    total_bench_s = time.perf_counter() - t_bench_start
    peak_rss_mb = max(peak_rss_mb, _measure_rss_mb())

    # Import evaluation helpers only after measuring pure serving RAM
    from sklearn.metrics import accuracy_score, roc_auc_score

    from phishing_detector.evaluation import recall_at_fixed_fpr

    n_eval = len(all_texts) if eval_samples <= 0 else min(eval_samples, len(all_texts))
    eval_texts = all_texts[:n_eval]
    eval_labels = all_labels[:n_eval]
    eval_probs = detector.predict_proba(
        eval_texts, batch_size=cfg.evaluation.bert_batch_size, max_length=max_length
    )
    eval_acc = float(accuracy_score(eval_labels, (eval_probs >= 0.50).astype(int)))
    eval_auc = (
        float(roc_auc_score(eval_labels, eval_probs))
        if len(np.unique(eval_labels)) > 1
        else 1.0
    )
    rec_1pct, _, _ = (
        recall_at_fixed_fpr(eval_labels, eval_probs, 0.01)
        if len(np.unique(eval_labels)) > 1
        else (1.0, 0.0, 0.5)
    )

    arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "backend": backend,
        "label": label,
        "num_requests": num_requests,
        "max_length": max_length,
        "model_size_mb": model_size_mb,
        "load_time_s": round(load_time_s, 3),
        "p50_latency_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_latency_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_latency_ms": round(float(np.mean(arr)), 2),
        "throughput_req_per_sec": round(float(num_requests / total_bench_s), 2),
        "rss_before_load_mb": round(rss_before_load, 1),
        "rss_after_load_mb": round(rss_after_load, 1),
        "peak_rss_mb": round(peak_rss_mb, 1),
        "eval_samples": int(n_eval),
        "eval_accuracy_at_0.5": round(eval_acc, 4),
        "eval_roc_auc": round(eval_auc, 6),
        "eval_recall_at_1pct_fpr": round(float(rec_1pct), 4),
    }


def run_benchmark_suite(
    config_path: str = "configs/default.yaml",
    num_requests: int = 100,
    warmup: int = 10,
    max_length: int = 256,
    eval_samples: int = 500,
) -> dict[str, Any]:
    """Run isolated subprocess benchmarks for PyTorch FP32, ONNX FP32, and ONNX INT8."""
    import pandas as pd

    cfg = load_config(config_path)
    backends = ["pytorch", "onnx_fp32", "onnx_int8"]
    results: list[dict[str, Any]] = []

    src_root = str(Path(__file__).resolve().parents[2])
    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing_pp}" if existing_pp else src_root

    for backend in backends:
        cmd = [
            sys.executable,
            "-m",
            "phishing_detector.models.benchmark",
            "--worker",
            "--backend",
            backend,
            "--config",
            config_path,
            "--num-requests",
            str(num_requests),
            "--warmup",
            str(warmup),
            "--max-length",
            str(max_length),
            "--eval-samples",
            str(eval_samples),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
        if proc.returncode != 0:
            raise RuntimeError(
                f"Benchmark worker '{backend}' failed (exit {proc.returncode}):\n{proc.stderr}"
            )
        payload_line = proc.stdout.strip().splitlines()[-1]
        results.append(json.loads(payload_line))

    pytorch_row = results[0]
    int8_row = results[-1]
    speedup_p50 = round(pytorch_row["p50_latency_ms"] / max(int8_row["p50_latency_ms"], 1e-6), 2)
    speedup_throughput = round(
        int8_row["throughput_req_per_sec"] / max(pytorch_row["throughput_req_per_sec"], 1e-6),
        2,
    )
    ram_reduction_pct = round(
        (1.0 - (int8_row["peak_rss_mb"] / max(pytorch_row["peak_rss_mb"], 1e-6))) * 100.0,
        1,
    )

    report = {
        "config": {
            "num_requests": num_requests,
            "warmup": warmup,
            "max_length": max_length,
            "eval_samples": eval_samples,
            "onnx_dir": str(cfg.paths.bert_onnx_dir),
        },
        "summary": {
            "p50_speedup_x": speedup_p50,
            "throughput_speedup_x": speedup_throughput,
            "ram_reduction_pct": ram_reduction_pct,
        },
        "backends": results,
    }

    reports_dir = Path(cfg.paths.reports_dir)
    reports_dir.mkdir(parents=True, exist_ok=True)
    with (reports_dir / "bert_onnx_benchmark.json").open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    pd.DataFrame(results).to_csv(reports_dir / "bert_onnx_benchmark.csv", index=False)

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark PyTorch vs ONNX FP32 vs ONNX INT8 BERT")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--num-requests", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--eval-samples", type=int, default=500)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--backend", type=str, default="pytorch", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.worker:
        row = _run_worker(
            backend=args.backend,
            config_path=args.config,
            num_requests=args.num_requests,
            warmup=args.warmup,
            max_length=args.max_length,
            eval_samples=args.eval_samples,
        )
        print(json.dumps(row))
        return 0

    report = run_benchmark_suite(
        config_path=args.config,
        num_requests=args.num_requests,
        warmup=args.warmup,
        max_length=args.max_length,
        eval_samples=args.eval_samples,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
