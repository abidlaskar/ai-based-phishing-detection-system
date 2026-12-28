"""Pydantic v2 request and response schemas for the Phishing Detection FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

EmailModelType = Literal[
    "bert",
    "bert_onnx",
    "bert_pytorch",
    "random_forest",
    "logistic_regression",
    "naive_bayes",
]
UrlModelType = Literal["xgboost", "random_forest", "logistic_regression"]


class EmailPredictRequest(BaseModel):
    """Payload for email phishing prediction."""

    text: str = Field(
        ...,
        min_length=1,
        max_length=100_000,
        description="Raw email subject and/or body text to classify.",
    )
    model: EmailModelType = Field(
        default="bert",
        description="Inference model engine. 'bert' prefers ONNX INT8 if exported, else PyTorch.",
    )
    use_calibrated_threshold: bool = Field(
        default=True,
        description="Use validation-calibrated 1% FPR threshold when explicit threshold is omitted.",
    )
    threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional explicit probability cutoff overriding calibrated/default thresholds.",
    )
    max_length: int = Field(
        default=256,
        ge=16,
        le=512,
        description="Maximum token sequence length for transformer inference.",
    )

    @field_validator("text")
    @classmethod
    def text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Email text must not be empty or whitespace-only.")
        return value


class EmailPredictResponse(BaseModel):
    """Prediction result for an analyzed email."""

    prediction: Literal["PHISHING", "LEGITIMATE"]
    is_phishing: bool
    phishing_prob: float = Field(..., ge=0.0, le=1.0)
    legit_prob: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(..., ge=0.0, le=1.0)
    risk_level: str
    cues: list[str]
    model_name: str
    backend: str
    latency_ms: float = Field(..., ge=0.0)


class UrlPredictRequest(BaseModel):
    """Payload for URL phishing prediction."""

    url: str = Field(
        ...,
        min_length=1,
        max_length=4096,
        description="URL string to analyze.",
    )
    model: UrlModelType = Field(
        default="xgboost",
        description="URL classifier engine.",
    )
    use_calibrated_threshold: bool = Field(
        default=True,
        description="Use validation-calibrated 1% FPR threshold when explicit threshold is omitted.",
    )
    threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional explicit probability cutoff overriding calibrated/default thresholds.",
    )

    @field_validator("url")
    @classmethod
    def url_must_be_valid_string(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("URL must not be empty or whitespace-only.")
        if any(ch.isspace() for ch in stripped):
            raise ValueError("URL must not contain internal whitespace.")
        return stripped


class UrlPredictResponse(BaseModel):
    """Prediction result for an analyzed URL."""

    url: str
    prediction: Literal["PHISHING", "LEGITIMATE"]
    is_phishing: bool
    phishing_prob: float = Field(..., ge=0.0, le=1.0)
    legit_prob: float = Field(..., ge=0.0, le=1.0)
    confidence: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(..., ge=0.0, le=1.0)
    risk_level: str
    features: dict[str, int]
    model_name: str
    backend: str
    latency_ms: float = Field(..., ge=0.0)


class UnifiedPredictRequest(BaseModel):
    """Payload for unified email + extracted URL phishing fusion prediction."""

    email_text: str = Field(
        ...,
        min_length=1,
        max_length=100_000,
        description="Raw email subject and/or body text to analyze with embedded URLs.",
    )
    model: EmailModelType = Field(
        default="bert",
        description="Email inference model engine. 'bert' prefers ONNX INT8 if exported.",
    )
    url_model: UrlModelType = Field(
        default="xgboost",
        description="URL classifier engine used for extracted links.",
    )
    max_length: int = Field(
        default=256,
        ge=16,
        le=512,
        description="Maximum token sequence length for transformer inference.",
    )
    use_calibrated_threshold: bool = Field(
        default=True,
        description="Use validation-calibrated 1% FPR thresholds when explicit threshold is omitted.",
    )
    threshold: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description="Optional explicit email probability cutoff overriding calibrated/default thresholds.",
    )

    @field_validator("email_text")
    @classmethod
    def email_text_must_not_be_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Email text must not be empty or whitespace-only.")
        return value


class ExtractedUrlResult(BaseModel):
    """Prediction and lexical/homoglyph heuristic flags for a single extracted URL."""

    url: str
    prediction: Literal["PHISHING", "LEGITIMATE"]
    is_phishing: bool
    phishing_prob: float = Field(..., ge=0.0, le=1.0)
    threshold: float = Field(..., ge=0.0, le=1.0)
    risk_level: str
    model_name: str
    backend: str
    flags: list[str] = Field(default_factory=list)


class UnifiedPredictResponse(BaseModel):
    """Combined email + extracted URL fusion prediction result."""

    is_phishing: bool
    fused_probability: float = Field(..., ge=0.0, le=1.0)
    risk_level: str
    fusion_mode: Literal["email_only", "email_plus_url"]
    email_result: EmailPredictResponse
    extracted_urls: list[ExtractedUrlResult]
    reasons: list[str]
    latency_ms: float = Field(..., ge=0.0)


class HealthResponse(BaseModel):
    """Service health and loaded artifact summary."""

    status: Literal["ok", "degraded"]
    version: str
    bert_backend: str | None = None
    bert_model_name: str | None = None
    bert_threshold_key: str | None = None
    bert_active_threshold: float | None = Field(default=None, ge=0.0, le=1.0)
    loaded_models: dict[str, bool]
    calibrated_thresholds: dict[str, float]


class ReportsResponse(BaseModel):
    """Evaluation metrics, leakage audit, and ONNX benchmark reports."""

    evaluation_results: list[dict[str, Any]] = Field(default_factory=list)
    leakage_audit: dict[str, Any] = Field(default_factory=dict)
    bert_benchmark: dict[str, Any] = Field(default_factory=dict)
