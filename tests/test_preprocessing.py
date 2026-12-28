"""Unit tests for text/label preprocessing, splitting edge cases, and feature extraction."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from phishing_detector.features import (
    EmailFeaturePipeline,
    extract_email_metadata,
    extract_url_feature_matrix,
    extract_url_features,
)
from phishing_detector.preprocessing import (
    clean_text_tfidf,
    detect_timestamp_column,
    map_email_label,
    map_url_label,
    split_dataset,
)


def test_clean_text_tfidf_strips_urls_emails_and_punctuation():
    raw = "URGENT!! Visit https://evil.example.com/login or email admin@corp.org NOW (123)!"
    cleaned = clean_text_tfidf(raw)
    assert "http" not in cleaned
    assert "admin" not in cleaned
    assert "123" not in cleaned
    assert cleaned == "urgent visit or email now"


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Phishing Email", 1),
        ("phishing", 1),
        ("1", 1),
        ("bad", 1),
        ("Safe Email", 0),
        ("legitimate", 0),
        ("0", 0),
    ],
)
def test_map_email_label(raw: str, expected: int):
    assert map_email_label(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("bad", 1),
        ("phishing", 1),
        ("1", 1),
        ("good", 0),
        ("safe", 0),
        ("0", 0),
    ],
)
def test_map_url_label(raw: str, expected: int):
    assert map_url_label(raw) == expected


def test_detect_timestamp_column_and_invalid_ratios():
    df = pd.DataFrame(
        {
            "bad_date": ["not-a-date", "invalid", "2026-01-01", "nope"],
            "sent_at": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
            "label": [0, 1, 0, 1],
        }
    )
    assert detect_timestamp_column(df, ["bad_date", "sent_at"]) == "sent_at"
    assert detect_timestamp_column(df, ["bad_date"]) is None

    with pytest.raises(ValueError, match="sum to 1.0"):
        split_dataset(df, train_ratio=0.6, val_ratio=0.2, test_ratio=0.1)


def test_extract_email_metadata_and_pipeline_shape():
    texts = [
        "URGENT verify your password at https://evil.com/login !!!",
        "Hi team, attached are the meeting notes.",
    ]
    meta = extract_email_metadata(texts)
    assert meta.shape == (2, 7)
    assert np.all(meta >= 0.0)
    assert meta[0, 2] == 1.0  # contains "http"
    assert meta[0, 4] == 3.0  # three exclamation marks
    assert meta[0, 6] == 1.0  # urgent keyword present
    assert meta[1, 2] == 0.0
    assert meta[1, 6] == 0.0

    pipe = EmailFeaturePipeline(max_features=50, ngram_range=(1, 1), stop_words=None)
    X_train = pipe.fit_transform(texts)
    X_test = pipe.transform(["verify account now"])
    assert X_train.shape[0] == 2
    assert X_test.shape[0] == 1
    assert X_train.shape[1] == X_test.shape[1]


def test_extract_url_feature_matrix_columns():
    urls = [
        "https://bit.ly/3xyz",
        "http://sub.login.bank-verify.com/auth?user=1&token=abc",
    ]
    df = extract_url_feature_matrix(urls)
    assert len(df) == 2
    assert list(df.columns) == list(extract_url_features(urls[0]).keys())
    assert df.loc[0, "shortening_service"] == 1
    assert df.loc[0, "has_https"] == 1
    assert df.loc[1, "subdomain_count"] >= 1
    assert df.loc[1, "has_suspicious_words"] == 1
    assert df.loc[1, "num_params"] == 2
