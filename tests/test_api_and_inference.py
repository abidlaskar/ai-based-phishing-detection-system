"""Unit tests for FastAPI schema validation, mock inference, and ONNX wrapper logic."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fastapi.testclient import TestClient

from phishing_detector.api import create_app
from phishing_detector.inference import (
    InferenceService,
    ModelNotLoadedError,
    ThresholdNotCalibratedError,
    check_url_heuristics,
    extract_unique_urls,
)
from phishing_detector.models.onnx_bert import OnnxBertPhishingDetector


class _StubInferenceService:
    """In-memory mock InferenceService for deterministic API contract testing."""

    def __init__(self, fail_missing: bool = False) -> None:
        self.fail_missing = fail_missing

    def health_status(self) -> dict:
        return {
            "status": "ok",
            "version": "0.2.0",
            "bert_backend": "onnx_int8",
            "bert_model_name": "artifacts/bert_onnx/model_quantized.onnx",
            "loaded_models": {
                "bert_onnx": True,
                "bert_pytorch": False,
                "email_feature_pipeline": True,
                "email_random_forest": True,
                "email_logistic_regression": True,
                "email_naive_bayes": True,
                "url_feature_pipeline": True,
                "url_xgboost": True,
                "url_random_forest": True,
                "url_logistic_regression": True,
            },
            "calibrated_thresholds": {
                "BERT Transformer": 0.368,
                "Random Forest": 0.63,
                "URL XGBoost": 0.818,
                "URL Random Forest": 0.982,
            },
        }

    def predict_email(
        self,
        text: str,
        model: str = "bert",
        use_calibrated_threshold: bool = True,
        threshold: float | None = None,
        max_length: int = 256,
    ) -> dict:
        if self.fail_missing:
            raise ModelNotLoadedError("Mock missing email artifact")

        tau = (
            threshold
            if threshold is not None
            else (0.368 if (use_calibrated_threshold and model.startswith("bert")) else 0.50)
        )
        is_phish = "verify" in text.lower() or "password" in text.lower()
        prob = 0.96 if is_phish else 0.04
        pred_phish = prob >= tau
        return {
            "prediction": "PHISHING" if pred_phish else "LEGITIMATE",
            "is_phishing": pred_phish,
            "phishing_prob": prob,
            "legit_prob": 1.0 - prob,
            "confidence": prob if pred_phish else 1.0 - prob,
            "threshold": tau,
            "risk_level": "CRITICAL PHISHING RISK" if pred_phish else "SAFE (LEGITIMATE)",
            "cues": ["Credential harvesting indicator: 'verify your password'"] if is_phish else [],
            "model_name": "mock-distilbert-onnx" if model.startswith("bert") else model,
            "backend": "onnx_int8" if model.startswith("bert") else "sklearn_rf",
            "latency_ms": 4.2,
        }

    def predict_url(
        self,
        url: str,
        model: str = "xgboost",
        use_calibrated_threshold: bool = True,
        threshold: float | None = None,
    ) -> dict:
        if self.fail_missing:
            raise ModelNotLoadedError("Mock missing URL artifact")

        default_tau = 0.818 if model == "xgboost" else 0.982
        tau = threshold if threshold is not None else (default_tau if use_calibrated_threshold else 0.50)
        prob = 0.99 if "login" in url.lower() else 0.05
        pred_phish = prob >= tau
        backend_map = {
            "xgboost": "xgboost",
            "random_forest": "sklearn_rf",
            "logistic_regression": "sklearn_lr",
        }
        name_map = {
            "xgboost": "URL XGBoost",
            "random_forest": "URL Random Forest",
            "logistic_regression": "URL Logistic Regression",
        }
        return {
            "url": url,
            "prediction": "PHISHING" if pred_phish else "LEGITIMATE",
            "is_phishing": pred_phish,
            "phishing_prob": prob,
            "legit_prob": 1.0 - prob,
            "confidence": prob if pred_phish else 1.0 - prob,
            "threshold": tau,
            "risk_level": "CRITICAL PHISHING RISK" if pred_phish else "SAFE (LEGITIMATE)",
            "features": {"url_length": len(url), "has_https": int(url.startswith("https"))},
            "model_name": name_map[model],
            "backend": backend_map[model],
            "latency_ms": 1.1,
        }

    def predict_unified(
        self,
        email_text: str,
        model: str = "bert",
        url_model: str = "xgboost",
        max_length: int = 256,
        use_calibrated_threshold: bool = True,
        threshold: float | None = None,
    ) -> dict:
        if self.fail_missing:
            raise ModelNotLoadedError("Mock missing unified artifact")

        email_res = self.predict_email(
            text=email_text,
            model=model,
            use_calibrated_threshold=use_calibrated_threshold,
            threshold=threshold,
            max_length=max_length,
        )
        urls = extract_unique_urls(email_text, max_urls=10)
        if not urls:
            return {
                "is_phishing": email_res["is_phishing"],
                "fused_probability": email_res["phishing_prob"],
                "risk_level": email_res["risk_level"],
                "fusion_mode": "email_only",
                "email_result": email_res,
                "extracted_urls": [],
                "reasons": ["Email scored in email_only mode (no URLs extracted)."],
                "latency_ms": email_res["latency_ms"],
            }

        extracted: list[dict] = []
        for u in urls:
            url_res = self.predict_url(
                url=u,
                model=url_model,
                use_calibrated_threshold=use_calibrated_threshold,
            )
            extracted.append(
                {
                    "url": url_res["url"],
                    "prediction": url_res["prediction"],
                    "is_phishing": url_res["is_phishing"],
                    "phishing_prob": url_res["phishing_prob"],
                    "threshold": url_res["threshold"],
                    "risk_level": url_res["risk_level"],
                    "model_name": url_res["model_name"],
                    "backend": url_res["backend"],
                    "flags": check_url_heuristics(u),
                }
            )
        max_url_prob = max(item["phishing_prob"] for item in extracted)
        any_url_phish = any(item["is_phishing"] for item in extracted)
        fused_prob = 0.65 * email_res["phishing_prob"] + 0.35 * max_url_prob
        is_phish = bool(email_res["is_phishing"] or any_url_phish or fused_prob >= 0.50)
        reasons = []
        if email_res["is_phishing"]:
            reasons.append("Email model exceeded threshold.")
        if any_url_phish:
            reasons.append("One or more extracted URLs flagged as phishing.")
        if fused_prob >= 0.50:
            reasons.append("Fused probability >= 0.50.")
        if not reasons:
            reasons.append("Neither email nor extracted URLs exceeded phishing thresholds.")
        return {
            "is_phishing": is_phish,
            "fused_probability": fused_prob,
            "risk_level": "SUSPICIOUS / POTENTIAL PHISHING" if is_phish else "SAFE (LEGITIMATE)",
            "fusion_mode": "email_plus_url",
            "email_result": email_res,
            "extracted_urls": extracted,
            "reasons": reasons,
            "latency_ms": email_res["latency_ms"] + sum(1.1 for _ in extracted),
        }

    def load_reports(self) -> dict:
        return {
            "evaluation_results": [{"Model": "BERT Transformer", "ROC_AUC": 0.9997}],
            "leakage_audit": {"email": {"leakage_audit": {"passed": True}}},
            "bert_benchmark": {"backends": []},
        }


def test_health_and_reports_endpoints():
    app = create_app(inference_service=_StubInferenceService())
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["bert_backend"] == "onnx_int8"
        assert body["loaded_models"]["bert_onnx"] is True

        rep = client.get("/v1/reports")
        assert rep.status_code == 200
        assert rep.json()["leakage_audit"]["email"]["leakage_audit"]["passed"] is True


def test_predict_email_valid_and_validation_errors():
    app = create_app(inference_service=_StubInferenceService())
    with TestClient(app) as client:
        ok_resp = client.post(
            "/v1/predict/email",
            json={
                "text": "Urgent: please verify your password now.",
                "model": "bert",
                "use_calibrated_threshold": True,
            },
        )
        assert ok_resp.status_code == 200
        data = ok_resp.json()
        assert data["prediction"] == "PHISHING"
        assert data["is_phishing"] is True
        assert data["backend"] == "onnx_int8"
        assert pytest.approx(data["threshold"]) == 0.368

        # Blank/whitespace text -> 422 Pydantic validation error
        blank_resp = client.post("/v1/predict/email", json={"text": "   \n\t  "})
        assert blank_resp.status_code == 422

        # Invalid model enum -> 422
        bad_model = client.post("/v1/predict/email", json={"text": "Hello", "model": "gpt-99"})
        assert bad_model.status_code == 422

        # Out-of-bounds threshold & max_length -> 422
        bad_thresh = client.post("/v1/predict/email", json={"text": "Hello", "threshold": 1.5})
        assert bad_thresh.status_code == 422
        bad_len = client.post("/v1/predict/email", json={"text": "Hello", "max_length": 4})
        assert bad_len.status_code == 422


def test_predict_url_valid_and_validation_errors():
    app = create_app(inference_service=_StubInferenceService())
    with TestClient(app) as client:
        xgb_resp = client.post(
            "/v1/predict/url",
            json={"url": "  https://evil.example.com/login  "},
        )
        assert xgb_resp.status_code == 200
        xgb_data = xgb_resp.json()
        assert xgb_data["url"] == "https://evil.example.com/login"
        assert xgb_data["prediction"] == "PHISHING"
        assert xgb_data["backend"] == "xgboost"
        assert xgb_data["model_name"] == "URL XGBoost"
        assert "url_length" in xgb_data["features"]

        ok_resp = client.post(
            "/v1/predict/url",
            json={"url": "  https://evil.example.com/login  ", "model": "random_forest"},
        )
        assert ok_resp.status_code == 200
        data = ok_resp.json()
        assert data["backend"] == "sklearn_rf"

        # Invalid URL model enum -> 422
        bad_model = client.post(
            "/v1/predict/url", json={"url": "https://example.com", "model": "unknown"}
        )
        assert bad_model.status_code == 422

        # Internal whitespace in URL -> 422
        ws_resp = client.post("/v1/predict/url", json={"url": "https://evil.com/bad path"})
        assert ws_resp.status_code == 422

        # Empty URL -> 422
        empty_resp = client.post("/v1/predict/url", json={"url": "   "})
        assert empty_resp.status_code == 422


def test_missing_model_returns_503():
    app = create_app(inference_service=_StubInferenceService(fail_missing=True))
    with TestClient(app) as client:
        r_email = client.post("/v1/predict/email", json={"text": "hello world"})
        assert r_email.status_code == 503
        r_url = client.post("/v1/predict/url", json={"url": "https://example.com"})
        assert r_url.status_code == 503
        r_unified = client.post("/v1/predict/unified", json={"email_text": "hello world"})
        assert r_unified.status_code == 503


def test_onnx_bert_detector_with_mocked_session():
    class _FakeSession:
        def get_inputs(self):
            return [SimpleNamespace(name="input_ids"), SimpleNamespace(name="attention_mask")]

        def get_outputs(self):
            return [SimpleNamespace(name="logits")]

        def run(self, output_names, feeds):
            assert "input_ids" in feeds
            assert "attention_mask" in feeds
            batch_size = feeds["input_ids"].shape[0]
            # Logits strongly favoring class 1 (phishing): softmax([-2.0, 3.0]) ~= 0.9933
            return [np.tile(np.array([[-2.0, 3.0]], dtype=np.float32), (batch_size, 1))]

    class _FakeTokenizer:
        def __call__(self, texts, return_tensors="np", truncation=True, padding=True, max_length=256):
            n = len(texts)
            return {
                "input_ids": np.ones((n, 8), dtype=np.int64),
                "attention_mask": np.ones((n, 8), dtype=np.int64),
            }

    detector = OnnxBertPhishingDetector(
        onnx_dir="artifacts/bert_onnx",
        use_quantized=True,
        threshold=0.50,
        session=_FakeSession(),
        tokenizer=_FakeTokenizer(),
    )
    res = detector.predict("Urgent! Verify your password at http://192.168.1.5/login")
    assert res["prediction"] == "PHISHING"
    assert res["is_phishing"] is True
    assert res["backend"] == "onnx_int8"
    assert res["phishing_prob"] > 0.99
    assert len(res["cues"]) >= 2

    preds, probs = detector.predict_batch(["email one", "email two"], batch_size=1)
    assert preds.tolist() == [1, 1]
    assert probs.shape == (2,)


def test_inference_service_baseline_mock_and_thin_streamlit():
    class _DummyPipe:
        def transform(self, texts):
            return np.ones((len(texts), 3))

    class _DummyClf:
        def predict_proba(self, X):
            return np.tile(np.array([[0.15, 0.85]]), (len(X), 1))

    svc = InferenceService(load_bert_on_init=False)
    svc.email_pipe = _DummyPipe()
    svc.email_models["random_forest"] = _DummyClf()
    svc.url_pipe = _DummyPipe()
    svc.url_models["xgboost"] = _DummyClf()
    svc.url_models["random_forest"] = _DummyClf()
    svc.thresholds = {
        "Random Forest": 0.63,
        "URL XGBoost": 0.80,
        "URL Random Forest": 0.982,
    }

    email_out = svc.predict_email("Verify your account", model="random_forest")
    assert email_out["prediction"] == "PHISHING"
    assert email_out["backend"] == "sklearn_rf"

    xgb_url_out = svc.predict_url("https://example.com/login", model="xgboost")
    assert xgb_url_out["prediction"] == "PHISHING"
    assert xgb_url_out["backend"] == "xgboost"
    assert pytest.approx(xgb_url_out["threshold"]) == 0.80

    url_out = svc.predict_url("https://example.com/login", model="random_forest")
    # 0.85 < calibrated 0.982 -> LEGITIMATE under calibrated threshold
    assert url_out["prediction"] == "LEGITIMATE"
    assert pytest.approx(url_out["threshold"]) == 0.982

    svc.url_pipe = None
    with pytest.raises(ModelNotLoadedError):
        svc.predict_url("https://example.com/login", model="xgboost")

    # Ensure Streamlit app.py stays purely a thin HTTP client without model imports
    app_source = Path("src/phishing_detector/app.py").read_text(encoding="utf-8")
    for forbidden in ("import torch", "import joblib", "import xgboost", "onnxruntime", "BertPhishingDetector"):
        assert forbidden not in app_source


def test_inference_service_strictly_matches_bert_backend_threshold():
    class _FakeBert:
        def __init__(self, backend: str, prob: float) -> None:
            self.backend = backend
            self.model_name = f"mock-{backend}"
            self.prob = prob

        def predict(self, text: str, max_length: int = 256, threshold: float | None = None) -> dict:
            tau = 0.50 if threshold is None else float(threshold)
            is_phish = self.prob >= tau
            return {
                "prediction": "PHISHING" if is_phish else "LEGITIMATE",
                "is_phishing": is_phish,
                "phishing_prob": self.prob,
                "legit_prob": 1.0 - self.prob,
                "confidence": self.prob if is_phish else 1.0 - self.prob,
                "threshold": tau,
                "risk_level": "SUSPICIOUS / POTENTIAL PHISHING" if is_phish else "SAFE (LEGITIMATE)",
                "cues": [],
                "model_name": self.model_name,
                "backend": self.backend,
            }

    svc = InferenceService(load_bert_on_init=False)
    svc.onnx_detector = _FakeBert("onnx_int8", prob=0.40)  # type: ignore[assignment]
    svc.pytorch_detector = _FakeBert("pytorch", prob=0.40)  # type: ignore[assignment]
    svc.thresholds = {
        "BERT Transformer": 0.3325,  # legacy PyTorch key must NOT leak into onnx_int8
        "BERT Transformer (PyTorch)": 0.3325,
        "BERT Transformer (ONNX FP32)": 0.3400,
        "BERT Transformer (ONNX INT8)": 0.4645,
    }

    # Default 'bert' selects onnx_int8 -> uses 0.4645 -> prob 0.40 is LEGITIMATE
    int8_res = svc.predict_email("borderline email", model="bert")
    assert int8_res["backend"] == "onnx_int8"
    assert pytest.approx(int8_res["threshold"]) == 0.4645
    assert int8_res["prediction"] == "LEGITIMATE"

    # Explicit 'bert_pytorch' selects pytorch -> uses 0.3325 -> prob 0.40 is PHISHING
    pt_res = svc.predict_email("borderline email", model="bert_pytorch")
    assert pt_res["backend"] == "pytorch"
    assert pytest.approx(pt_res["threshold"]) == 0.3325
    assert pt_res["prediction"] == "PHISHING"

    # Fallback ONNX FP32 detector uses its own FP32 threshold
    svc.onnx_detector = _FakeBert("onnx_fp32", prob=0.40)  # type: ignore[assignment]
    fp32_res = svc.predict_email("borderline email", model="bert_onnx")
    assert fp32_res["backend"] == "onnx_fp32"
    assert pytest.approx(fp32_res["threshold"]) == 0.3400

    # Health reflects active backend and exact matching threshold
    health = svc.health_status()
    assert health["bert_backend"] == "onnx_fp32"
    assert health["bert_threshold_key"] == "BERT Transformer (ONNX FP32)"
    assert pytest.approx(health["bert_active_threshold"]) == 0.3400

    # Missing ONNX INT8 threshold must fail loudly (never silently reuse PyTorch/legacy key)
    svc.onnx_detector = _FakeBert("onnx_int8", prob=0.40)  # type: ignore[assignment]
    svc.thresholds = {
        "BERT Transformer": 0.3325,
        "BERT Transformer (PyTorch)": 0.3325,
    }
    health_missing = svc.health_status()
    assert health_missing["bert_backend"] == "onnx_int8"
    assert health_missing["bert_threshold_key"] == "BERT Transformer (ONNX INT8)"
    assert health_missing["bert_active_threshold"] is None

    with pytest.raises(ThresholdNotCalibratedError, match="onnx_int8"):
        svc.predict_email("borderline email", model="bert")

    app = create_app(inference_service=svc)
    with TestClient(app) as client:
        resp = client.post("/v1/predict/email", json={"text": "borderline email", "model": "bert"})
        assert resp.status_code == 503
        assert "onnx_int8" in resp.json()["detail"]

    # Explicit threshold override or uncalibrated mode still works
    override_res = svc.predict_email("borderline email", model="bert", threshold=0.70)
    assert pytest.approx(override_res["threshold"]) == 0.70
    uncal_res = svc.predict_email("borderline email", model="bert", use_calibrated_threshold=False)
    assert pytest.approx(uncal_res["threshold"]) == 0.50


def test_extract_unique_urls_dedup_punctuation_and_cap():
    assert extract_unique_urls("") == []
    assert extract_unique_urls("Plain text with no links at all.") == []

    text = (
        "Check (https://example.com/a), and https://example.com/a. "
        "Also visit www.example.org/b; then https://example.com/a! "
        "Quoted 'https://example.net/c'."
    )
    assert extract_unique_urls(text) == [
        "https://example.com/a",
        "www.example.org/b",
        "https://example.net/c",
    ]

    many_urls = " ".join(f"https://host{i}.example.com/page" for i in range(15))
    capped = extract_unique_urls(many_urls)
    assert len(capped) == 10
    assert capped == [f"https://host{i}.example.com/page" for i in range(10)]


def test_check_url_heuristics_flags():
    assert "punycode_homoglyph" in check_url_heuristics("https://xn--pple-43d.com/login")
    assert "raw_ip_host" in check_url_heuristics("http://192.168.1.10/auth")
    assert "raw_ip_host" in check_url_heuristics("http://[2001:db8::1]/auth")
    assert "excessive_subdomains" in check_url_heuristics("https://a.b.example.com/path")
    assert "suspicious_length" in check_url_heuristics("https://example.com/" + "x" * 90)
    assert check_url_heuristics("https://example.com/about") == []


def test_predict_unified_email_only_and_validation_errors():
    class _FakeEmailModel:
        backend = "onnx_int8"
        model_name = "mock-onnx"

        def predict(self, text: str, max_length: int = 256, threshold: float | None = None) -> dict:
            tau = 0.4645 if threshold is None else float(threshold)
            return {
                "prediction": "LEGITIMATE",
                "is_phishing": False,
                "phishing_prob": 0.12,
                "legit_prob": 0.88,
                "confidence": 0.88,
                "threshold": tau,
                "risk_level": "SAFE (LEGITIMATE)",
                "cues": [],
                "model_name": self.model_name,
                "backend": self.backend,
            }

    svc = InferenceService(load_bert_on_init=False)
    svc.onnx_detector = _FakeEmailModel()  # type: ignore[assignment]
    svc.thresholds = {"BERT Transformer (ONNX INT8)": 0.4645}

    app = create_app(inference_service=svc)
    with TestClient(app) as client:
        resp = client.post(
            "/v1/predict/unified",
            json={"email_text": "Hi team, meeting notes from Tuesday are attached."},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["fusion_mode"] == "email_only"
        assert data["extracted_urls"] == []
        assert pytest.approx(data["fused_probability"]) == pytest.approx(
            data["email_result"]["phishing_prob"]
        )
        assert data["is_phishing"] is False

        # Blank / whitespace-only email_text -> 422
        assert client.post("/v1/predict/unified", json={"email_text": ""}).status_code == 422
        assert client.post("/v1/predict/unified", json={"email_text": "   \n\t  "}).status_code == 422

        # Invalid enums and out-of-range fields -> 422
        assert (
            client.post("/v1/predict/unified", json={"email_text": "ok", "model": "bad"}).status_code
            == 422
        )
        assert (
            client.post(
                "/v1/predict/unified", json={"email_text": "ok", "url_model": "bad"}
            ).status_code
            == 422
        )


def test_predict_unified_email_plus_url_fusion_escalation():
    class _FakeEmailModel:
        backend = "onnx_int8"
        model_name = "mock-onnx"

        def predict(self, text: str, max_length: int = 256, threshold: float | None = None) -> dict:
            tau = 0.4645 if threshold is None else float(threshold)
            prob = 0.10
            return {
                "prediction": "LEGITIMATE",
                "is_phishing": prob >= tau,
                "phishing_prob": prob,
                "legit_prob": 1.0 - prob,
                "confidence": 1.0 - prob,
                "threshold": tau,
                "risk_level": "SAFE (LEGITIMATE)",
                "cues": [],
                "model_name": self.model_name,
                "backend": self.backend,
            }

    class _DummyPipe:
        def transform(self, texts):
            return np.ones((len(texts), 3))

    class _MaliciousUrlClf:
        def predict_proba(self, X):
            return np.tile(np.array([[0.05, 0.95]]), (len(X), 1))

    svc = InferenceService(load_bert_on_init=False)
    svc.onnx_detector = _FakeEmailModel()  # type: ignore[assignment]
    svc.url_pipe = _DummyPipe()
    svc.url_models["xgboost"] = _MaliciousUrlClf()
    svc.thresholds = {
        "BERT Transformer (ONNX INT8)": 0.4645,
        "URL XGBoost": 0.7660,
    }

    app = create_app(inference_service=svc)
    with TestClient(app) as client:
        email_body = (
            "Hi! Here is the document link we discussed (see https://xn--pple-43d.com/login), "
            "thanks!"
        )
        resp = client.post(
            "/v1/predict/unified",
            json={"email_text": email_body, "model": "bert", "url_model": "xgboost"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["fusion_mode"] == "email_plus_url"
        assert data["email_result"]["is_phishing"] is False
        assert len(data["extracted_urls"]) == 1

        url_entry = data["extracted_urls"][0]
        assert url_entry["url"] == "https://xn--pple-43d.com/login"
        assert url_entry["is_phishing"] is True
        assert "punycode_homoglyph" in url_entry["flags"]

        expected_fused = 0.65 * 0.10 + 0.35 * 0.95
        assert pytest.approx(data["fused_probability"]) == expected_fused
        # Escalated to phishing even though email alone was benign and fused_prob < 0.50
        assert data["fused_probability"] < 0.50
        assert data["is_phishing"] is True
        assert data["risk_level"] != "SAFE (LEGITIMATE)"
        assert data["reasons"]


def test_structured_json_logging_privacy_safe(caplog: pytest.LogCaptureFixture):
    email_sentinel = "SECRET_EMAIL_SENTINEL_99887766"
    url_sentinel = "https://private-secret-token-445566.example.com/reset?code=DO_NOT_LOG_123"
    required_keys = {
        "timestamp_utc",
        "endpoint",
        "model_name",
        "backend",
        "latency_ms",
        "predicted_probability",
        "threshold",
        "is_phishing",
        "input_char_len",
        "extracted_url_count",
    }

    app = create_app(inference_service=_StubInferenceService())
    with caplog.at_level(logging.INFO, logger="phishing_detector.predictions"):
        with TestClient(app) as client:
            r1 = client.post(
                "/v1/predict/email",
                json={"text": f"Hello {email_sentinel}, please review."},
            )
            assert r1.status_code == 200

            r2 = client.post(
                "/v1/predict/url",
                json={"url": url_sentinel},
            )
            assert r2.status_code == 200

            unified_body = f"Note {email_sentinel}, visit {url_sentinel} now."
            r3 = client.post(
                "/v1/predict/unified",
                json={"email_text": unified_body},
            )
            assert r3.status_code == 200

    pred_records = [r for r in caplog.records if r.name == "phishing_detector.predictions"]
    assert len(pred_records) == 3

    parsed_events = []
    for rec in pred_records:
        raw_msg = rec.getMessage()
        assert "\n" not in raw_msg
        event = json.loads(raw_msg)
        assert required_keys.issubset(event.keys())
        parsed_events.append(event)

    assert [e["endpoint"] for e in parsed_events] == [
        "/v1/predict/email",
        "/v1/predict/url",
        "/v1/predict/unified",
    ]
    assert parsed_events[2]["extracted_url_count"] == 1
    assert parsed_events[2]["input_char_len"] == len(unified_body)

    # Privacy guarantee: no raw email text or raw URL may ever appear in logs
    for secret in (email_sentinel, url_sentinel, "private-secret-token-445566", "DO_NOT_LOG_123"):
        assert secret not in caplog.text
