"""Tests for leak-free TF-IDF feature fitting and Recall @ fixed FPR evaluation."""

import numpy as np

from phishing_detector.evaluation import (
    evaluate_scores,
    recall_at_fixed_fpr,
    select_threshold_for_fpr,
)
from phishing_detector.features import (
    EmailFeaturePipeline,
    UrlFeaturePipeline,
    extract_url_features,
)
from phishing_detector.models import baselines


def test_tfidf_fits_only_on_train_split():
    pipe = EmailFeaturePipeline(max_features=100, ngram_range=(1, 1), stop_words=None)
    train_texts = ["invoice payment attached", "quarterly report review"]
    test_texts = ["xyzsecretleakagetoken payment"]

    X_train = pipe.fit_transform(train_texts)
    X_test = pipe.transform(test_texts)

    vocab = pipe.vectorizer.vocabulary_
    assert "invoice" in vocab
    assert "xyzsecretleakagetoken" not in vocab
    assert X_train.shape[1] == X_test.shape[1]


def test_recall_at_fixed_fpr_and_calibration():
    # 100 negatives, 100 positives
    rng = np.random.default_rng(42)
    y_val = np.array([0] * 100 + [1] * 100)
    val_scores = np.concatenate([rng.uniform(0.0, 0.6, 100), rng.uniform(0.4, 1.0, 100)])
    # Ensure at most 1% FPR (<= 1 FP out of 100 negatives)
    val_scores[0] = 0.72  # 1 high-scoring negative

    tau, val_fpr, _ = select_threshold_for_fpr(y_val, val_scores, target_fpr=0.01)
    assert val_fpr <= 0.01

    y_test = np.array([0] * 100 + [1] * 100)
    test_scores = np.concatenate([rng.uniform(0.0, 0.6, 100), rng.uniform(0.4, 1.0, 100)])
    rec_1pct, actual_fpr, _ = recall_at_fixed_fpr(y_test, test_scores, target_fpr=0.01)
    assert actual_fpr <= 0.01
    assert 0.0 <= rec_1pct <= 1.0

    metrics = evaluate_scores(
        name="Dummy",
        architecture="Test",
        domain="Email",
        y_val=y_val,
        val_scores=val_scores,
        y_test=y_test,
        test_scores=test_scores,
        target_fprs=[0.01, 0.005],
        calibration_target_fpr=0.01,
    )
    assert "Recall_at_1pct_FPR" in metrics
    assert "Recall_at_0.5pct_FPR" in metrics
    assert "FPR_at_0.5" in metrics
    assert metrics["Cal_Threshold_1pct_FPR"] == tau


def test_url_feature_pipeline_fits_only_on_train_split():
    pipe = UrlFeaturePipeline(max_features=200, ngram_range=(3, 5), analyzer="char_wb", min_df=1)
    train_urls = [
        "https://example.com/account/login",
        "http://portal.company.org/statement",
    ]
    test_urls = ["https://qz9xvk.example.net/secret"]

    X_train = pipe.fit_transform(train_urls)
    X_test = pipe.transform(test_urls)

    vocab = pipe.vectorizer.vocabulary_
    assert "xam" in vocab
    assert "qz9" not in vocab
    assert "9xv" not in vocab
    assert X_train.shape[0] == 2
    assert X_test.shape[0] == 1
    assert X_train.shape[1] == X_test.shape[1]
    assert X_train.has_sorted_indices
    assert X_test.has_sorted_indices
    # 17 base lexical + 9 extended stats = 26 lexical columns + char n-gram columns
    assert X_train.shape[1] == len(vocab) + 26

    # Scheme normalization ensures https:// and scheme-less URLs produce identical model features
    X_with_scheme = pipe.transform(["https://example.com/account/login"])
    X_without_scheme = pipe.transform(["example.com/account/login"])
    assert (X_with_scheme - X_without_scheme).nnz == 0


def test_extract_url_features_structure():
    feats = extract_url_features("http://192.168.1.10/paypal/login?id=1&mode=verify")
    assert feats["has_ip"] == 1
    assert feats["has_https"] == 0
    assert feats["has_suspicious_words"] == 1
    assert feats["num_params"] == 2

    schemeless = extract_url_features("www.evil-bank.com/login?id=1")
    assert schemeless["domain_length"] == len("www.evil-bank.com")
    assert schemeless["subdomain_count"] == 1
    assert schemeless["has_https"] == 0
    assert schemeless["has_suspicious_words"] == 1
    assert schemeless["num_params"] == 1

    malformed = extract_url_features("example.com/path[bad]bracket")
    assert malformed["url_length"] == len("example.com/path[bad]bracket")


def test_resolve_xgb_device_falls_back_to_cpu(monkeypatch):
    assert baselines._resolve_xgb_device() in {"cuda", "cpu"}

    class _FailingXGB:
        def __init__(self, **kwargs):
            pass

        def fit(self, X, y):
            raise RuntimeError("No CUDA device")

    monkeypatch.setattr(baselines, "XGBClassifier", _FailingXGB)
    assert baselines._resolve_xgb_device() == "cpu"
