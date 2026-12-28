"""Model loading and synchronous inference service decoupled from HTTP and UI layers."""

from __future__ import annotations

import ipaddress
import json
import re
import time
from pathlib import Path
from typing import Any

import joblib

from phishing_detector import __version__
from phishing_detector.config import PipelineConfig, load_config
from phishing_detector.features import _safe_urlparse, extract_url_feature_matrix
from phishing_detector.models.common import (
    build_email_prediction_result,
    classify_risk_level,
    extract_phishing_cues,
)
from phishing_detector.models.onnx_bert import (
    FP32_ONNX_FILENAME,
    INT8_ONNX_FILENAME,
    OnnxBertPhishingDetector,
)
from phishing_detector.schemas import EmailModelType, UrlModelType

BERT_THRESHOLD_KEYS: dict[str, str] = {
    "onnx_int8": "BERT Transformer (ONNX INT8)",
    "onnx_fp32": "BERT Transformer (ONNX FP32)",
    "pytorch": "BERT Transformer (PyTorch)",
}

_URL_PATTERN = re.compile(r"https?://\S+|www\.\S+", flags=re.IGNORECASE)
_TRAILING_URL_PUNCT = ".,);:!?]>\"'"


def extract_unique_urls(text: str, max_urls: int = 10) -> list[str]:
    """Extract unique URLs from text in order, stripping trailing punctuation and capping count."""
    if not text or max_urls <= 0:
        return []

    seen: set[str] = set()
    urls: list[str] = []
    for match in _URL_PATTERN.finditer(text):
        cleaned = match.group(0).rstrip(_TRAILING_URL_PUNCT)
        if not cleaned or cleaned.lower() in {"http://", "https://", "www."}:
            continue
        if cleaned in seen:
            continue
        seen.add(cleaned)
        urls.append(cleaned)
        if len(urls) >= max_urls:
            break
    return urls


def check_url_heuristics(url: str) -> list[str]:
    """Run lightweight lexical and homoglyph checks on a URL."""
    flags: list[str] = []
    url_str = str(url).strip()
    lower_url = url_str.lower()
    parsed = _safe_urlparse(url_str)

    host = parsed.hostname
    if not host and parsed.netloc:
        host = parsed.netloc.rsplit("@", 1)[-1].split(":")[0].strip("[]").lower()
    host = (host or "").rstrip(".").lower()

    if "xn--" in host or "xn--" in lower_url:
        flags.append("punycode_homoglyph")

    is_raw_ip = False
    if host:
        try:
            ipaddress.ip_address(host)
            is_raw_ip = True
        except ValueError:
            is_raw_ip = False
    if is_raw_ip:
        flags.append("raw_ip_host")
    elif host:
        labels = [label for label in host.split(".") if label]
        if len(labels) >= 4:
            flags.append("excessive_subdomains")

    if len(url_str) > 100:
        flags.append("suspicious_length")

    return flags


class ModelNotLoadedError(RuntimeError):
    """Raised when a requested model artifact is unavailable."""


class ThresholdNotCalibratedError(ModelNotLoadedError):
    """Raised when the active BERT backend lacks its own calibrated threshold."""


class InferenceService:
    """Loads ONNX/PyTorch transformer and sklearn baselines and executes predictions."""

    def __init__(
        self,
        cfg: PipelineConfig | None = None,
        load_bert_on_init: bool = True,
        prefer_onnx: bool = True,
    ) -> None:
        self.cfg = cfg or load_config()
        self.artifacts_dir = Path(self.cfg.paths.artifacts_dir)
        self.reports_dir = Path(self.cfg.paths.reports_dir)
        self.prefer_onnx = prefer_onnx

        self.thresholds: dict[str, float] = self._load_thresholds()
        self.email_pipe: Any = self._load_joblib("email_feature_pipeline.joblib")
        self.email_models: dict[str, Any] = {
            "random_forest": self._load_joblib("rf_email.joblib"),
            "logistic_regression": self._load_joblib("lr_email.joblib"),
            "naive_bayes": self._load_joblib("nb_email.joblib"),
        }
        self.url_pipe: Any = self._load_joblib("url_feature_pipeline.joblib")
        self.url_models: dict[str, Any] = {
            "xgboost": self._load_joblib("xgb_url.joblib"),
            "random_forest": self._load_joblib("rf_url.joblib"),
            "logistic_regression": self._load_joblib("lr_url.joblib"),
        }

        self.onnx_detector: OnnxBertPhishingDetector | None = None
        self.pytorch_detector: Any = None

        if load_bert_on_init:
            self._init_bert_detectors()

    def _load_thresholds(self) -> dict[str, float]:
        path = self.artifacts_dir / "calibrated_thresholds.json"
        if path.exists():
            with path.open("r", encoding="utf-8") as f:
                return {str(k): float(v) for k, v in json.load(f).items()}
        return {}

    def _load_joblib(self, filename: str) -> Any | None:
        path = self.artifacts_dir / filename
        if path.exists():
            return joblib.load(path)
        return None

    def _init_bert_detectors(self) -> None:
        onnx_dir = Path(self.cfg.paths.bert_onnx_dir)
        has_onnx = (onnx_dir / INT8_ONNX_FILENAME).exists() or (
            onnx_dir / FP32_ONNX_FILENAME
        ).exists()
        if self.prefer_onnx and has_onnx:
            try:
                self.onnx_detector = OnnxBertPhishingDetector(onnx_dir=onnx_dir, use_quantized=True)
            except Exception:
                self.onnx_detector = None

        if self.onnx_detector is None or not self.prefer_onnx:
            try:
                from phishing_detector.models.bert_classifier import BertPhishingDetector

                self.pytorch_detector = BertPhishingDetector(
                    model_path_or_name=None,
                    local_dir=self.cfg.paths.bert_local_dir,
                )
            except Exception:
                self.pytorch_detector = None

    def _get_onnx_detector(self) -> OnnxBertPhishingDetector:
        if self.onnx_detector is None:
            onnx_dir = Path(self.cfg.paths.bert_onnx_dir)
            if not (
                (onnx_dir / INT8_ONNX_FILENAME).exists()
                or (onnx_dir / FP32_ONNX_FILENAME).exists()
            ):
                raise ModelNotLoadedError(
                    f"ONNX BERT model not found in '{onnx_dir}'. Run `python scripts/export_onnx.py`."
                )
            self.onnx_detector = OnnxBertPhishingDetector(onnx_dir=onnx_dir, use_quantized=True)
        return self.onnx_detector

    def _get_pytorch_detector(self) -> Any:
        if self.pytorch_detector is None:
            from phishing_detector.models.bert_classifier import BertPhishingDetector

            self.pytorch_detector = BertPhishingDetector(
                model_path_or_name=None,
                local_dir=self.cfg.paths.bert_local_dir,
            )
        return self.pytorch_detector

    def _resolve_threshold(
        self,
        threshold_key: str,
        use_calibrated: bool,
        explicit_threshold: float | None,
    ) -> float:
        if explicit_threshold is not None:
            return float(explicit_threshold)
        if use_calibrated and threshold_key in self.thresholds:
            return float(self.thresholds[threshold_key])
        return 0.50

    def _resolve_bert_threshold(
        self,
        backend: str,
        use_calibrated: bool,
        explicit_threshold: float | None,
    ) -> float:
        if explicit_threshold is not None:
            return float(explicit_threshold)
        if not use_calibrated:
            return 0.50

        key = BERT_THRESHOLD_KEYS.get(backend)
        if key is None:
            raise ThresholdNotCalibratedError(
                f"Unknown BERT backend '{backend}'; cannot resolve calibrated threshold."
            )
        if key in self.thresholds:
            return float(self.thresholds[key])
        if backend == "pytorch" and "BERT Transformer" in self.thresholds:
            return float(self.thresholds["BERT Transformer"])
        raise ThresholdNotCalibratedError(
            f"No calibrated threshold found for active BERT backend '{backend}' "
            f"(expected key '{key}' in calibrated_thresholds.json). "
            "Run evaluation/calibration for this backend or pass an explicit threshold."
        )

    def predict_email(
        self,
        text: str,
        model: EmailModelType = "bert",
        use_calibrated_threshold: bool = True,
        threshold: float | None = None,
        max_length: int = 256,
    ) -> dict[str, Any]:
        """Classify an email using ONNX/PyTorch BERT or a TF-IDF baseline model."""
        t0 = time.perf_counter()

        if model in {"bert", "bert_onnx", "bert_pytorch"}:
            if model == "bert_onnx":
                detector = self._get_onnx_detector()
            elif model == "bert_pytorch":
                detector = self._get_pytorch_detector()
            else:
                detector = (
                    self.onnx_detector
                    if self.onnx_detector is not None
                    else self._get_pytorch_detector()
                )

            backend = str(getattr(detector, "backend", "pytorch"))
            tau = self._resolve_bert_threshold(backend, use_calibrated_threshold, threshold)
            res = detector.predict(text, max_length=max_length, threshold=tau)
            res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
            return res

        baseline_key_map = {
            "random_forest": ("Random Forest", "sklearn_rf"),
            "logistic_regression": ("Logistic Regression", "sklearn_lr"),
            "naive_bayes": ("Naive Bayes", "sklearn_nb"),
        }
        threshold_name, backend_tag = baseline_key_map[model]
        clf = self.email_models.get(model)
        if self.email_pipe is None or clf is None:
            raise ModelNotLoadedError(
                f"Email baseline '{model}' artifacts are not loaded. Run `python scripts/run_pipeline.py`."
            )

        tau = self._resolve_threshold(threshold_name, use_calibrated_threshold, threshold)
        features = self.email_pipe.transform([text])
        phishing_prob = float(clf.predict_proba(features)[0][1])

        res = build_email_prediction_result(
            text_str=text,
            phishing_prob=phishing_prob,
            eff_threshold=tau,
            model_name=threshold_name,
            backend=backend_tag,
        )
        res["cues"] = extract_phishing_cues(text)
        res["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return res

    def predict_url(
        self,
        url: str,
        model: UrlModelType = "xgboost",
        use_calibrated_threshold: bool = True,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Classify a URL using char n-grams + lexical features and the requested model."""
        t0 = time.perf_counter()
        url_key_map = {
            "xgboost": ("URL XGBoost", "xgboost"),
            "random_forest": ("URL Random Forest", "sklearn_rf"),
            "logistic_regression": ("URL Logistic Regression", "sklearn_lr"),
        }
        threshold_name, backend_tag = url_key_map[model]
        clf = self.url_models.get(model)
        if self.url_pipe is None or clf is None:
            raise ModelNotLoadedError(
                f"URL model '{model}' artifacts are not loaded. Run `python scripts/run_pipeline.py`."
            )

        tau = self._resolve_threshold(threshold_name, use_calibrated_threshold, threshold)
        feat_df = extract_url_feature_matrix([url])
        url_features = self.url_pipe.transform([url])
        phishing_prob = float(clf.predict_proba(url_features)[0][1])
        legit_prob = 1.0 - phishing_prob
        is_phishing = phishing_prob >= tau
        prediction = "PHISHING" if is_phishing else "LEGITIMATE"
        confidence = phishing_prob if is_phishing else legit_prob

        return {
            "url": url,
            "prediction": prediction,
            "is_phishing": is_phishing,
            "phishing_prob": float(phishing_prob),
            "legit_prob": float(legit_prob),
            "confidence": float(confidence),
            "threshold": float(tau),
            "risk_level": classify_risk_level(phishing_prob, tau),
            "features": {k: int(v) for k, v in feat_df.iloc[0].to_dict().items()},
            "model_name": threshold_name,
            "backend": backend_tag,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def predict_unified(
        self,
        email_text: str,
        model: EmailModelType = "bert",
        url_model: UrlModelType = "xgboost",
        max_length: int = 256,
        use_calibrated_threshold: bool = True,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Score email content and up to 10 extracted URLs using weighted risk fusion."""
        t0 = time.perf_counter()
        email_res = self.predict_email(
            text=email_text,
            model=model,
            use_calibrated_threshold=use_calibrated_threshold,
            threshold=threshold,
            max_length=max_length,
        )
        urls = extract_unique_urls(email_text, max_urls=10)
        email_prob = float(email_res["phishing_prob"])
        email_threshold = float(email_res["threshold"])
        email_is_phishing = bool(email_res["is_phishing"])

        extracted_urls: list[dict[str, Any]] = []
        reasons: list[str] = []

        if not urls:
            fusion_mode = "email_only"
            fused_prob = email_prob
            is_phishing = email_is_phishing
            eff_threshold = email_threshold
            if email_is_phishing:
                reasons.append(
                    f"Email classifier ({email_res['model_name']}) flagged message as phishing "
                    f"({email_prob:.4f} >= threshold {email_threshold:.4f})."
                )
            else:
                reasons.append(
                    f"No URLs detected; email classifier ({email_res['model_name']}) scored "
                    f"{email_prob:.4f} (< threshold {email_threshold:.4f})."
                )
        else:
            fusion_mode = "email_plus_url"
            flagged_urls: list[str] = []
            heuristic_notes: list[str] = []

            for url in urls:
                url_res = self.predict_url(
                    url,
                    model=url_model,
                    use_calibrated_threshold=use_calibrated_threshold,
                )
                flags = check_url_heuristics(url)
                extracted_urls.append(
                    {
                        "url": url,
                        "prediction": url_res["prediction"],
                        "is_phishing": bool(url_res["is_phishing"]),
                        "phishing_prob": float(url_res["phishing_prob"]),
                        "threshold": float(url_res["threshold"]),
                        "risk_level": url_res["risk_level"],
                        "model_name": url_res["model_name"],
                        "backend": url_res["backend"],
                        "flags": flags,
                    }
                )
                if url_res["is_phishing"]:
                    flagged_urls.append(
                        f"{url} ({url_res['phishing_prob']:.4f} >= {url_res['threshold']:.4f})"
                    )
                if flags:
                    heuristic_notes.append(f"{url}: {', '.join(flags)}")

            max_url_prob = max(item["phishing_prob"] for item in extracted_urls)
            any_url_is_phishing = any(item["is_phishing"] for item in extracted_urls)
            fused_prob = min(max(0.65 * email_prob + 0.35 * max_url_prob, 0.0), 1.0)
            is_phishing = bool(email_is_phishing or any_url_is_phishing or fused_prob >= 0.50)
            eff_threshold = 0.50

            if email_is_phishing:
                reasons.append(
                    f"Email classifier ({email_res['model_name']}) flagged message as phishing "
                    f"({email_prob:.4f} >= threshold {email_threshold:.4f})."
                )
            if flagged_urls:
                reasons.append(
                    f"URL classifier ({extracted_urls[0]['model_name']}) flagged "
                    f"{len(flagged_urls)} URL(s): {'; '.join(flagged_urls)}."
                )
            if fused_prob >= 0.50:
                reasons.append(
                    f"Fused email+URL probability ({fused_prob:.4f}) meets or exceeds 0.50 cutoff."
                )
            if heuristic_notes:
                reasons.append(f"URL heuristic flags detected — {'; '.join(heuristic_notes)}.")
            if not reasons:
                reasons.append(
                    f"Neither email ({email_prob:.4f} < {email_threshold:.4f}) nor extracted "
                    f"URL(s) (max {max_url_prob:.4f}) crossed phishing thresholds."
                )

        risk_level = classify_risk_level(fused_prob, eff_threshold)
        if is_phishing and risk_level not in {
            "CRITICAL PHISHING RISK",
            "SUSPICIOUS / POTENTIAL PHISHING",
        }:
            risk_level = "SUSPICIOUS / POTENTIAL PHISHING"

        return {
            "is_phishing": is_phishing,
            "fused_probability": float(fused_prob),
            "risk_level": risk_level,
            "fusion_mode": fusion_mode,
            "email_result": email_res,
            "extracted_urls": extracted_urls,
            "reasons": reasons,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }

    def health_status(self) -> dict[str, Any]:
        """Return health status and loaded model inventory."""
        active_bert = self.onnx_detector or self.pytorch_detector
        loaded = {
            "bert_onnx": self.onnx_detector is not None,
            "bert_pytorch": self.pytorch_detector is not None,
            "email_feature_pipeline": self.email_pipe is not None,
            "email_random_forest": self.email_models["random_forest"] is not None,
            "email_logistic_regression": self.email_models["logistic_regression"] is not None,
            "email_naive_bayes": self.email_models["naive_bayes"] is not None,
            "url_feature_pipeline": self.url_pipe is not None,
            "url_xgboost": self.url_models["xgboost"] is not None,
            "url_random_forest": self.url_models["random_forest"] is not None,
            "url_logistic_regression": self.url_models["logistic_regression"] is not None,
        }
        any_email = (
            loaded["bert_onnx"]
            or loaded["bert_pytorch"]
            or (loaded["email_feature_pipeline"] and loaded["email_random_forest"])
        )
        any_url = loaded["url_feature_pipeline"] and (
            loaded["url_xgboost"]
            or loaded["url_random_forest"]
            or loaded["url_logistic_regression"]
        )
        status = "ok" if (any_email or any_url) else "degraded"

        active_backend = (
            str(getattr(active_bert, "backend", "pytorch"))
            if active_bert is not None
            else None
        )
        bert_threshold_key = (
            BERT_THRESHOLD_KEYS.get(active_backend) if active_backend is not None else None
        )
        bert_active_threshold: float | None = None
        if active_backend is not None:
            try:
                bert_active_threshold = self._resolve_bert_threshold(
                    active_backend, use_calibrated=True, explicit_threshold=None
                )
            except ThresholdNotCalibratedError:
                bert_active_threshold = None

        return {
            "status": status,
            "version": __version__,
            "bert_backend": active_backend,
            "bert_model_name": getattr(active_bert, "model_name", None),
            "bert_threshold_key": bert_threshold_key,
            "bert_active_threshold": bert_active_threshold,
            "loaded_models": loaded,
            "calibrated_thresholds": self.thresholds,
        }

    def load_reports(self) -> dict[str, Any]:
        """Load JSON benchmark and leakage audit reports if available."""
        eval_results: list[dict[str, Any]] = []
        leakage_audit: dict[str, Any] = {}
        bert_benchmark: dict[str, Any] = {}

        eval_path = self.reports_dir / "evaluation_results.json"
        if eval_path.exists():
            with eval_path.open("r", encoding="utf-8") as f:
                eval_results = json.load(f)

        audit_path = self.reports_dir / "leakage_audit.json"
        if audit_path.exists():
            with audit_path.open("r", encoding="utf-8") as f:
                leakage_audit = json.load(f)

        bench_path = self.reports_dir / "bert_onnx_benchmark.json"
        if bench_path.exists():
            with bench_path.open("r", encoding="utf-8") as f:
                bert_benchmark = json.load(f)

        return {
            "evaluation_results": eval_results,
            "leakage_audit": leakage_audit,
            "bert_benchmark": bert_benchmark,
        }
