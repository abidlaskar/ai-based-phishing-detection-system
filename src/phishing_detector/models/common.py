"""Shared torch-free helpers for phishing cue extraction and prediction formatting."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_PRETRAINED_MODEL = "cybersectony/phishing-email-detection-distilbert_v2.4.1"
DEFAULT_LOCAL_BERT_DIR = Path("artifacts/bert_phishing")


def extract_phishing_cues(text: str) -> list[str]:
    """Extract explainable phishing indicators from raw email text."""
    cues: list[str] = []
    lower = text.lower()

    urgency_patterns = [
        "immediately",
        "within 24 hours",
        "urgent",
        "act now",
        "suspended",
        "terminate",
        "final notice",
        "deadline",
        "lock your account",
    ]
    credential_patterns = [
        "verify your password",
        "confirm your identity",
        "security update",
        "enter your credentials",
        "reset your password",
        "login credentials",
        "billing update",
    ]
    financial_patterns = [
        "wire transfer",
        "crypto",
        "bitcoin",
        "invoice attached",
        "refund payment",
        "unclaimed funds",
        "lottery winner",
        "million dollar",
    ]

    for pat in urgency_patterns:
        if pat in lower:
            cues.append(f"Urgency / Threat phrase: '{pat}'")
            break

    for pat in credential_patterns:
        if pat in lower:
            cues.append(f"Credential harvesting indicator: '{pat}'")
            break

    for pat in financial_patterns:
        if pat in lower:
            cues.append(f"Financial / Prize bait indicator: '{pat}'")
            break

    ip_patterns = re.findall(r"https?://\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}", text)
    url_patterns = re.findall(r"https?://\S+|www\.\S+", text)
    if ip_patterns:
        cues.append(f"Direct IP URL detected: '{ip_patterns[0]}'")
    elif url_patterns:
        cues.append(f"Embedded link detected: '{url_patterns[0][:40]}...'")

    if text.count("!") >= 3:
        cues.append("Excessive exclamation marks (psychological pressure)")

    return cues


def probs_to_phishing_score(probs: np.ndarray) -> float:
    """Convert 2-class or 4-class softmax probabilities into a single phishing score."""
    num_classes = len(probs)
    if num_classes == 2:
        return float(probs[1])
    if num_classes == 4:
        legit_prob = float(probs[0] + probs[2])
        phish_prob = float(probs[1] + probs[3])
        return phish_prob / (legit_prob + phish_prob + 1e-12)
    return float(probs[-1])


def softmax_np(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over the last axis."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def classify_risk_level(phishing_prob: float, eff_threshold: float) -> str:
    """Map phishing probability and decision threshold to a human-readable risk tier."""
    is_phishing = phishing_prob >= eff_threshold
    if phishing_prob >= max(0.85, eff_threshold):
        return "CRITICAL PHISHING RISK"
    if is_phishing:
        return "SUSPICIOUS / POTENTIAL PHISHING"
    if phishing_prob >= 0.20:
        return "LOW RISK (CHECK SENDER)"
    return "SAFE (LEGITIMATE)"


def build_email_prediction_result(
    text_str: str,
    phishing_prob: float,
    eff_threshold: float,
    model_name: str,
    backend: str = "pytorch",
) -> dict[str, Any]:
    """Build standardized email prediction response dictionary."""
    legit_prob = 1.0 - phishing_prob
    is_phishing = phishing_prob >= eff_threshold
    prediction = "PHISHING" if is_phishing else "LEGITIMATE"
    confidence = phishing_prob if is_phishing else legit_prob

    return {
        "prediction": prediction,
        "is_phishing": is_phishing,
        "confidence": float(confidence),
        "phishing_prob": float(phishing_prob),
        "legit_prob": float(legit_prob),
        "threshold": float(eff_threshold),
        "risk_level": classify_risk_level(phishing_prob, eff_threshold),
        "cues": extract_phishing_cues(text_str),
        "model_name": model_name,
        "backend": backend,
    }


def empty_email_prediction_result(
    eff_threshold: float,
    model_name: str,
    backend: str = "pytorch",
) -> dict[str, Any]:
    """Return standardized safe result for empty email input."""
    return {
        "prediction": "LEGITIMATE",
        "is_phishing": False,
        "confidence": 1.0,
        "phishing_prob": 0.0,
        "legit_prob": 1.0,
        "threshold": float(eff_threshold),
        "risk_level": "SAFE (LEGITIMATE)",
        "cues": ["Empty content"],
        "model_name": model_name,
        "backend": backend,
    }
