"""FastAPI production serving layer for leak-free, FPR-calibrated phishing detection."""

from __future__ import annotations

import os
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request, status

from phishing_detector import __version__
from phishing_detector.inference import InferenceService, ModelNotLoadedError
from phishing_detector.logging_utils import log_prediction_event
from phishing_detector.schemas import (
    EmailPredictRequest,
    EmailPredictResponse,
    HealthResponse,
    ReportsResponse,
    UnifiedPredictRequest,
    UnifiedPredictResponse,
    UrlPredictRequest,
    UrlPredictResponse,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize model artifacts once on startup unless pre-injected (e.g. in tests)."""
    if not hasattr(app.state, "inference_service") or app.state.inference_service is None:
        config_path = os.environ.get("PHISHING_CONFIG_PATH")
        prefer_onnx = os.environ.get("PREFER_ONNX", "true").lower() in {"1", "true", "yes"}
        load_bert = os.environ.get("LOAD_BERT_ON_STARTUP", "true").lower() in {"1", "true", "yes"}

        from phishing_detector.config import load_config

        cfg = load_config(config_path) if config_path else load_config()
        app.state.inference_service = InferenceService(
            cfg=cfg,
            load_bert_on_init=load_bert,
            prefer_onnx=prefer_onnx,
        )
    yield


def create_app(inference_service: InferenceService | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    application = FastAPI(
        title="AI Phishing Detection API",
        description=(
            "Production inference service for leak-free, FPR-calibrated email and URL "
            "phishing detection powered by INT8 ONNX Runtime Transformer and lexical baselines."
        ),
        version=__version__,
        lifespan=lifespan,
    )
    if inference_service is not None:
        application.state.inference_service = inference_service

    def get_service(request: Request) -> InferenceService:
        svc = getattr(request.app.state, "inference_service", None)
        if svc is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Inference service is not initialized.",
            )
        return svc

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health(svc: InferenceService = Depends(get_service)) -> HealthResponse:
        return HealthResponse(**svc.health_status())

    @application.post(
        "/v1/predict/email",
        response_model=EmailPredictResponse,
        tags=["Inference"],
    )
    def predict_email(
        payload: EmailPredictRequest,
        svc: InferenceService = Depends(get_service),
    ) -> EmailPredictResponse:
        try:
            result = svc.predict_email(
                text=payload.text,
                model=payload.model,
                use_calibrated_threshold=payload.use_calibrated_threshold,
                threshold=payload.threshold,
                max_length=payload.max_length,
            )
            response = EmailPredictResponse(**result)
            log_prediction_event(
                endpoint="/v1/predict/email",
                model_name=response.model_name,
                backend=response.backend,
                latency_ms=response.latency_ms,
                predicted_probability=response.phishing_prob,
                threshold=response.threshold,
                is_phishing=response.is_phishing,
                input_char_len=len(payload.text),
                extracted_url_count=None,
            )
            return response
        except ModelNotLoadedError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    @application.post(
        "/v1/predict/url",
        response_model=UrlPredictResponse,
        tags=["Inference"],
    )
    def predict_url(
        payload: UrlPredictRequest,
        svc: InferenceService = Depends(get_service),
    ) -> UrlPredictResponse:
        try:
            result = svc.predict_url(
                url=payload.url,
                model=payload.model,
                use_calibrated_threshold=payload.use_calibrated_threshold,
                threshold=payload.threshold,
            )
            response = UrlPredictResponse(**result)
            log_prediction_event(
                endpoint="/v1/predict/url",
                model_name=response.model_name,
                backend=response.backend,
                latency_ms=response.latency_ms,
                predicted_probability=response.phishing_prob,
                threshold=response.threshold,
                is_phishing=response.is_phishing,
                input_char_len=len(payload.url),
                extracted_url_count=None,
            )
            return response
        except ModelNotLoadedError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    @application.post(
        "/v1/predict/unified",
        response_model=UnifiedPredictResponse,
        tags=["Inference"],
    )
    def predict_unified(
        payload: UnifiedPredictRequest,
        svc: InferenceService = Depends(get_service),
    ) -> UnifiedPredictResponse:
        try:
            result = svc.predict_unified(
                email_text=payload.email_text,
                model=payload.model,
                url_model=payload.url_model,
                max_length=payload.max_length,
                use_calibrated_threshold=payload.use_calibrated_threshold,
                threshold=payload.threshold,
            )
            response = UnifiedPredictResponse(**result)
            email_res = response.email_result
            extracted_urls = response.extracted_urls
            if extracted_urls:
                logged_model_name = f"{email_res.model_name}+{payload.url_model}"
                logged_backend = f"{email_res.backend}+{extracted_urls[0].backend}"
            else:
                logged_model_name = email_res.model_name
                logged_backend = email_res.backend
            log_prediction_event(
                endpoint="/v1/predict/unified",
                model_name=logged_model_name,
                backend=logged_backend,
                latency_ms=response.latency_ms,
                predicted_probability=response.fused_probability,
                threshold=email_res.threshold,
                is_phishing=response.is_phishing,
                input_char_len=len(payload.email_text),
                extracted_url_count=len(extracted_urls),
            )
            return response
        except ModelNotLoadedError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail=str(exc),
            ) from exc

    @application.get("/v1/reports", response_model=ReportsResponse, tags=["Reports"])
    def reports(svc: InferenceService = Depends(get_service)) -> ReportsResponse:
        return ReportsResponse(**svc.load_reports())

    return application


app = create_app()
