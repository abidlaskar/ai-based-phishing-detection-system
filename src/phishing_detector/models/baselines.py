"""Train baseline scikit-learn email and URL classifiers strictly on train splits."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MaxAbsScaler
from xgboost import XGBClassifier

from phishing_detector.config import PipelineConfig
from phishing_detector.features import EmailFeaturePipeline, UrlFeaturePipeline


def _resolve_xgb_device() -> str:
    """Use CUDA for XGBoost when a GPU is available, falling back cleanly to CPU."""
    try:
        probe = XGBClassifier(
            n_estimators=1,
            max_depth=2,
            tree_method="hist",
            device="cuda",
            eval_metric="logloss",
        )
        X_probe = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.8, 0.2]], dtype=np.float32)
        y_probe = np.array([0, 1, 0, 1], dtype=np.int32)
        probe.fit(X_probe, y_probe)
        return "cuda"
    except Exception:
        return "cpu"


def train_baseline_models(cfg: PipelineConfig) -> dict[str, Path]:
    """Fit email TF-IDF + baseline models and URL models strictly on train splits."""
    processed_dir = Path(cfg.paths.processed_dir)
    artifacts_dir = Path(cfg.paths.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    email_train = pd.read_csv(processed_dir / "email_train.csv")
    url_train = pd.read_csv(processed_dir / "url_train.csv")

    # Fit email feature pipeline strictly on training emails
    email_pipe = EmailFeaturePipeline(
        max_features=cfg.features.tfidf_max_features,
        ngram_range=(cfg.features.tfidf_ngram_min, cfg.features.tfidf_ngram_max),
        stop_words=cfg.features.tfidf_stop_words,
    )
    X_train_e = email_pipe.fit_transform(
        email_train["text"].fillna(""),
        email_train["clean_text"].fillna(""),
    )
    y_train_e = email_train["label"].to_numpy()

    nb_email = MultinomialNB()
    nb_email.fit(X_train_e, y_train_e)

    lr_email = make_pipeline(
        MaxAbsScaler(),
        LogisticRegression(max_iter=2000, random_state=cfg.split.random_state),
    )
    lr_email.fit(X_train_e, y_train_e)

    rf_email = RandomForestClassifier(
        n_estimators=100,
        random_state=cfg.split.random_state,
        n_jobs=-1,
    )
    rf_email.fit(X_train_e, y_train_e)

    # Fit URL char n-gram + lexical feature pipeline strictly on training URLs
    url_pipe = UrlFeaturePipeline(
        max_features=5000,
        ngram_range=(3, 5),
        analyzer="char_wb",
        min_df=3,
        sublinear_tf=True,
    )
    X_train_u = url_pipe.fit_transform(url_train["url"].fillna(""))
    y_train_u = url_train["label"].to_numpy()

    xgb_device = _resolve_xgb_device()
    xgb_url = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.3,
        tree_method="hist",
        device=xgb_device,
        eval_metric="logloss",
        random_state=cfg.split.random_state,
        n_jobs=4,
    )
    xgb_url.fit(X_train_u, y_train_u)
    if xgb_device == "cuda":
        # Normalize inference device to CPU so saved artifact loads in CPU-only containers/CI.
        xgb_url.set_params(device="cpu")
        xgb_url.get_booster().set_param({"device": "cpu"})

    rf_url = CalibratedClassifierCV(
        RandomForestClassifier(
            n_estimators=120,
            max_depth=45,
            min_samples_leaf=2,
            random_state=cfg.split.random_state,
            n_jobs=4,
        ),
        method="sigmoid",
        cv=3,
    )
    rf_url.fit(X_train_u, y_train_u)

    lr_url = make_pipeline(
        MaxAbsScaler(),
        LogisticRegression(max_iter=2000, C=2.0, random_state=cfg.split.random_state),
    )
    lr_url.fit(X_train_u, y_train_u)

    saved_paths = {
        "email_feature_pipeline": artifacts_dir / "email_feature_pipeline.joblib",
        "nb_email": artifacts_dir / "nb_email.joblib",
        "lr_email": artifacts_dir / "lr_email.joblib",
        "rf_email": artifacts_dir / "rf_email.joblib",
        "url_feature_pipeline": artifacts_dir / "url_feature_pipeline.joblib",
        "xgb_url": artifacts_dir / "xgb_url.joblib",
        "rf_url": artifacts_dir / "rf_url.joblib",
        "lr_url": artifacts_dir / "lr_url.joblib",
    }

    joblib.dump(email_pipe, saved_paths["email_feature_pipeline"])
    joblib.dump(nb_email, saved_paths["nb_email"])
    joblib.dump(lr_email, saved_paths["lr_email"])
    joblib.dump(rf_email, saved_paths["rf_email"])
    joblib.dump(url_pipe, saved_paths["url_feature_pipeline"])
    joblib.dump(xgb_url, saved_paths["xgb_url"])
    joblib.dump(rf_url, saved_paths["rf_url"])
    joblib.dump(lr_url, saved_paths["lr_url"])

    return saved_paths
