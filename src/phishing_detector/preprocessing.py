"""Data loading, cleaning, deduplication, and leak-free train/val/test splitting."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from phishing_detector.config import PipelineConfig
from phishing_detector.deduplication import (
    audit_split_leakage,
    deduplicate_emails,
    deduplicate_urls,
)


def clean_text_tfidf(text: str) -> str:
    """Clean email body for TF-IDF bag-of-words features while preserving raw text for BERT."""
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"\S+@\S+", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def map_email_label(val: object) -> int:
    """Standardize email labels: 1 = Phishing, 0 = Legitimate."""
    val_str = str(val).strip().lower()
    if "phish" in val_str or val_str in {"1", "bad", "phishing"}:
        return 1
    return 0


def map_url_label(val: object) -> int:
    """Standardize URL labels: 1 = Phishing/Malicious, 0 = Safe/Legitimate."""
    val_str = str(val).strip().lower()
    if "bad" in val_str or "phish" in val_str or val_str == "1":
        return 1
    return 0


def detect_timestamp_column(df: pd.DataFrame, candidates: list[str]) -> str | None:
    """Return the first candidate column containing >=90% valid parseable timestamps."""
    for col in candidates:
        if col not in df.columns:
            continue
        parsed = pd.to_datetime(df[col], errors="coerce")
        if len(parsed) > 0 and parsed.notna().mean() >= 0.90:
            return col
    return None


def split_dataset(
    df: pd.DataFrame,
    label_col: str = "label",
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_state: int = 42,
    prefer_time_based: bool = True,
    timestamp_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Split a deduplicated dataset into train/val/test using time-based or stratified splitting."""
    if not abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-6:
        raise ValueError("train_ratio + val_ratio + test_ratio must sum to 1.0")

    ts_col = (
        detect_timestamp_column(df, timestamp_columns or [])
        if prefer_time_based
        else None
    )

    if ts_col is not None:
        ordered = df.copy()
        ordered["_parsed_ts"] = pd.to_datetime(ordered[ts_col], errors="coerce")
        ordered = ordered.sort_values("_parsed_ts", kind="mergesort").drop(columns=["_parsed_ts"])
        ordered = ordered.reset_index(drop=True)

        n = len(ordered)
        n_train = int(round(n * train_ratio))
        n_val = int(round(n * val_ratio))
        train_df = ordered.iloc[:n_train].reset_index(drop=True)
        val_df = ordered.iloc[n_train : n_train + n_val].reset_index(drop=True)
        test_df = ordered.iloc[n_train + n_val :].reset_index(drop=True)
        strategy = "time_based"
    else:
        holdout_ratio = val_ratio + test_ratio
        train_df, temp_df = train_test_split(
            df,
            test_size=holdout_ratio,
            random_state=random_state,
            stratify=df[label_col],
        )
        rel_test_ratio = test_ratio / holdout_ratio
        val_df, test_df = train_test_split(
            temp_df,
            test_size=rel_test_ratio,
            random_state=random_state,
            stratify=temp_df[label_col],
        )
        train_df = train_df.reset_index(drop=True)
        val_df = val_df.reset_index(drop=True)
        test_df = test_df.reset_index(drop=True)
        strategy = "stratified"

    meta = {
        "split_strategy": strategy,
        "timestamp_column": ts_col,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "counts": {
            "train": len(train_df),
            "val": len(val_df),
            "test": len(test_df),
        },
        "phishing_rates": {
            "train": float(train_df[label_col].mean()) if len(train_df) else 0.0,
            "val": float(val_df[label_col].mean()) if len(val_df) else 0.0,
            "test": float(test_df[label_col].mean()) if len(test_df) else 0.0,
        },
    }
    return train_df, val_df, test_df, meta


def load_raw_email_dataframe(raw_email_csv: Path) -> pd.DataFrame:
    """Load and standardize column names/labels for raw email dataset."""
    df = pd.read_csv(raw_email_csv)
    if "Email Text" in df.columns:
        df = df.rename(columns={"Email Text": "text", "Email Type": "label"})
    elif "text" not in df.columns and len(df.columns) == 3:
        df.columns = ["id", "text", "label"]

    df = df.dropna(subset=["text", "label"]).copy()
    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].apply(map_email_label)
    return df


def load_raw_url_dataframe(raw_url_csv: Path) -> pd.DataFrame:
    """Load and standardize column names/labels for raw URL dataset."""
    df = pd.read_csv(raw_url_csv)
    if "URL" in df.columns:
        df = df.rename(columns={"URL": "url", "Label": "label"})

    df = df.dropna(subset=["url", "label"]).copy()
    df["url"] = df["url"].astype(str)
    df["label"] = df["label"].apply(map_url_label)
    return df


def prepare_datasets(cfg: PipelineConfig) -> dict:
    """Run deduplication, splitting, and leakage auditing on email and URL corpora."""
    processed_dir = Path(cfg.paths.processed_dir)
    reports_dir = Path(cfg.paths.reports_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    # 1. Emails
    raw_email_df = load_raw_email_dataframe(Path(cfg.paths.raw_email_csv))
    dedup_email_df, email_dedup_stats = deduplicate_emails(
        raw_email_df,
        text_col="text",
        label_col="label",
        min_chars=cfg.data.min_email_chars,
        enable_exact=cfg.deduplication.enable_exact,
        enable_fuzzy=cfg.deduplication.enable_fuzzy_minhash,
        word_k=cfg.deduplication.shingle_word_k,
        char_k=cfg.deduplication.shingle_char_k,
        num_perm=cfg.deduplication.num_perm,
        lsh_bands=cfg.deduplication.lsh_bands,
        lsh_rows=cfg.deduplication.lsh_rows,
        jaccard_threshold=cfg.deduplication.jaccard_threshold,
        drop_conflicting_labels=cfg.deduplication.drop_conflicting_labels,
        seed=cfg.split.random_state,
    )
    dedup_email_df["clean_text"] = dedup_email_df["text"].apply(clean_text_tfidf)

    e_train, e_val, e_test, e_split_meta = split_dataset(
        dedup_email_df,
        label_col="label",
        train_ratio=cfg.split.train_ratio,
        val_ratio=cfg.split.val_ratio,
        test_ratio=cfg.split.test_ratio,
        random_state=cfg.split.random_state,
        prefer_time_based=cfg.split.prefer_time_based,
        timestamp_columns=cfg.data.timestamp_columns,
    )

    email_leakage_audit = audit_split_leakage(
        e_train,
        e_val,
        e_test,
        text_col="text",
        jaccard_threshold=cfg.deduplication.jaccard_threshold,
        word_k=cfg.deduplication.shingle_word_k,
        char_k=cfg.deduplication.shingle_char_k,
        num_perm=cfg.deduplication.num_perm,
        lsh_bands=cfg.deduplication.lsh_bands,
        lsh_rows=cfg.deduplication.lsh_rows,
        seed=cfg.split.random_state,
    )
    if not email_leakage_audit["passed"]:
        raise RuntimeError(f"Email split failed leakage audit: {email_leakage_audit}")

    e_train.to_csv(processed_dir / "email_train.csv", index=False)
    e_val.to_csv(processed_dir / "email_val.csv", index=False)
    e_test.to_csv(processed_dir / "email_test.csv", index=False)

    # 2. URLs
    raw_url_df = load_raw_url_dataframe(Path(cfg.paths.raw_url_csv))
    dedup_url_df, url_dedup_stats = deduplicate_urls(
        raw_url_df,
        url_col="url",
        label_col="label",
        drop_conflicting_labels=cfg.deduplication.drop_conflicting_labels,
    )
    if cfg.data.url_max_samples and len(dedup_url_df) > cfg.data.url_max_samples:
        half = cfg.data.url_max_samples // 2
        good_u = dedup_url_df[dedup_url_df["label"] == 0]
        bad_u = dedup_url_df[dedup_url_df["label"] == 1]
        good_sample = good_u.sample(n=min(half, len(good_u)), random_state=cfg.split.random_state)
        bad_sample = bad_u.sample(n=min(half, len(bad_u)), random_state=cfg.split.random_state)
        dedup_url_df = (
            pd.concat([good_sample, bad_sample])
            .sample(frac=1.0, random_state=cfg.split.random_state)
            .reset_index(drop=True)
        )

    u_train, u_val, u_test, u_split_meta = split_dataset(
        dedup_url_df,
        label_col="label",
        train_ratio=cfg.split.train_ratio,
        val_ratio=cfg.split.val_ratio,
        test_ratio=cfg.split.test_ratio,
        random_state=cfg.split.random_state,
        prefer_time_based=cfg.split.prefer_time_based,
        timestamp_columns=cfg.data.timestamp_columns,
    )

    url_overlap = {
        "train_val": len(set(u_train["norm_url"]) & set(u_val["norm_url"])),
        "train_test": len(set(u_train["norm_url"]) & set(u_test["norm_url"])),
        "val_test": len(set(u_val["norm_url"]) & set(u_test["norm_url"])),
    }

    u_train.to_csv(processed_dir / "url_train.csv", index=False)
    u_val.to_csv(processed_dir / "url_val.csv", index=False)
    u_test.to_csv(processed_dir / "url_test.csv", index=False)

    audit_report = {
        "email": {
            "raw_columns": raw_email_df.columns.tolist(),
            "deduplication": email_dedup_stats,
            "split": e_split_meta,
            "leakage_audit": email_leakage_audit,
        },
        "url": {
            "raw_columns": raw_url_df.columns.tolist(),
            "deduplication": url_dedup_stats,
            "sampled_rows_after_dedup": len(dedup_url_df),
            "split": u_split_meta,
            "exact_overlap": url_overlap,
        },
    }

    with (reports_dir / "leakage_audit.json").open("w", encoding="utf-8") as f:
        json.dump(audit_report, f, indent=2)

    return audit_report
