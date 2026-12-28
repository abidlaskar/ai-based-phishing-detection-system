"""Transformer-based phishing email classifier with cue extraction."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from phishing_detector.models.common import (
    DEFAULT_LOCAL_BERT_DIR,
    DEFAULT_PRETRAINED_MODEL,
    build_email_prediction_result,
    classify_risk_level,
    empty_email_prediction_result,
    extract_phishing_cues,
    probs_to_phishing_score,
    softmax_np,
)

__all__ = [
    "BertPhishingDetector",
    "DEFAULT_LOCAL_BERT_DIR",
    "DEFAULT_PRETRAINED_MODEL",
    "build_email_prediction_result",
    "classify_risk_level",
    "empty_email_prediction_result",
    "extract_phishing_cues",
    "get_bert_detector",
    "softmax_np",
]


class BertPhishingDetector:
    """Wrapper around HuggingFace sequence classification models for phishing detection."""

    def __init__(
        self,
        model_path_or_name: str | None = None,
        local_dir: str | Path = DEFAULT_LOCAL_BERT_DIR,
        device: str | None = None,
        threshold: float = 0.50,
    ) -> None:
        self.device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        self.threshold = float(threshold)

        local_path = Path(local_dir)
        if model_path_or_name is not None:
            self.model_name = model_path_or_name
        elif (local_path / "config.json").exists():
            self.model_name = str(local_path)
        else:
            self.model_name = DEFAULT_PRETRAINED_MODEL

        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str, max_length: int = 512, threshold: float | None = None) -> dict:
        """Predict phishing probability and risk metadata for a single email."""
        eff_threshold = self.threshold if threshold is None else float(threshold)
        if not text or not str(text).strip():
            return empty_email_prediction_result(eff_threshold, self.model_name, backend="pytorch")

        text_str = str(text)
        inputs = self.tokenizer(
            text_str,
            return_tensors="pt",
            truncation=True,
            max_length=max_length,
            padding=True,
        ).to(self.device)

        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)[0].cpu().numpy()

        phishing_prob = probs_to_phishing_score(probs)
        return build_email_prediction_result(
            text_str=text_str,
            phishing_prob=phishing_prob,
            eff_threshold=eff_threshold,
            model_name=self.model_name,
            backend="pytorch",
        )

    def predict_proba(
        self,
        texts: Iterable[str],
        batch_size: int = 32,
        max_length: int = 256,
    ) -> np.ndarray:
        """Return array of phishing probabilities for a sequence of email texts."""
        text_list = ["" if t is None else str(t) for t in texts]
        all_probs: list[float] = []

        for i in range(0, len(text_list), batch_size):
            batch_texts = text_list[i : i + batch_size]
            inputs = self.tokenizer(
                batch_texts,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=max_length,
            ).to(self.device)

            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = torch.nn.functional.softmax(outputs.logits, dim=-1).cpu().numpy()

            for row in probs:
                all_probs.append(probs_to_phishing_score(row))

        return np.asarray(all_probs, dtype=np.float64)

    def predict_batch(
        self,
        texts: Iterable[str],
        batch_size: int = 32,
        max_length: int = 256,
        threshold: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return binary predictions and phishing probabilities for a batch of emails."""
        eff_threshold = self.threshold if threshold is None else float(threshold)
        probs = self.predict_proba(texts, batch_size=batch_size, max_length=max_length)
        preds = (probs >= eff_threshold).astype(int)
        return preds, probs


_detector_instance: BertPhishingDetector | None = None


def get_bert_detector(
    model_path_or_name: str | None = None,
    local_dir: str | Path = DEFAULT_LOCAL_BERT_DIR,
) -> BertPhishingDetector:
    """Return cached singleton BertPhishingDetector instance."""
    global _detector_instance
    if _detector_instance is None:
        _detector_instance = BertPhishingDetector(
            model_path_or_name=model_path_or_name,
            local_dir=local_dir,
        )
    return _detector_instance
