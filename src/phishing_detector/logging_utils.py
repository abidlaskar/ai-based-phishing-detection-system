"""Privacy-safe structured JSON logging for prediction events."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone

PREDICTION_LOGGER_NAME = "phishing_detector.predictions"
_STDOUT_HANDLER_NAME = "phishing_detector_predictions_stdout"


class _MessageOnlyFormatter(logging.Formatter):
    """Emit pre-serialized single-line JSON payloads verbatim."""

    def format(self, record: logging.LogRecord) -> str:
        return record.getMessage()


def get_prediction_logger() -> logging.Logger:
    """Return the dedicated prediction logger configured for single-line JSON stdout."""
    logger = logging.getLogger(PREDICTION_LOGGER_NAME)
    logger.setLevel(logging.INFO)
    logger.propagate = True

    has_stdout_handler = any(
        handler.get_name() == _STDOUT_HANDLER_NAME for handler in logger.handlers
    )
    if not has_stdout_handler:
        handler = logging.StreamHandler(sys.stdout)
        handler.set_name(_STDOUT_HANDLER_NAME)
        handler.setLevel(logging.INFO)
        handler.setFormatter(_MessageOnlyFormatter())
        logger.addHandler(handler)

    return logger


def log_prediction_event(
    *,
    endpoint: str,
    model_name: str,
    backend: str,
    latency_ms: float,
    predicted_probability: float,
    threshold: float,
    is_phishing: bool,
    input_char_len: int,
    extracted_url_count: int | None = None,
) -> None:
    """Emit a single-line privacy-safe JSON prediction event without raw content or PII."""
    event = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "endpoint": str(endpoint),
        "model_name": str(model_name),
        "backend": str(backend),
        "latency_ms": round(float(latency_ms), 3),
        "predicted_probability": float(predicted_probability),
        "threshold": float(threshold),
        "is_phishing": bool(is_phishing),
        "input_char_len": int(input_char_len),
        "extracted_url_count": (
            None if extracted_url_count is None else int(extracted_url_count)
        ),
    }
    get_prediction_logger().info(json.dumps(event, separators=(",", ":")))
