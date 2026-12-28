"""Tests for exact + MinHash deduplication, split strategy, and leakage auditing."""

import pandas as pd

from phishing_detector.deduplication import (
    audit_split_leakage,
    deduplicate_emails,
    deduplicate_urls,
)
from phishing_detector.preprocessing import split_dataset


def test_exact_and_fuzzy_minhash_deduplication():
    rows = [
        {"text": "Urgent verify your bank account password immediately at http://evil.com/login", "label": 1},
        # Exact normalized duplicate (whitespace/case)
        {"text": "  URGENT  verify your bank account password immediately at http://evil.com/login ", "label": 1},
        # Near-duplicate (one extra trailing word -> high Jaccard >= 0.80)
        {"text": "Urgent verify your bank account password immediately at http://evil.com/login today", "label": 1},
        # Conflicting-label exact duplicate -> dropped
        {"text": "Quarterly budget spreadsheet attached for review before Friday afternoon", "label": 0},
        {"text": "Quarterly budget spreadsheet attached for review before Friday afternoon", "label": 1},
        # Legitimate unique emails
        {"text": "Hi Sarah, here are the notes from yesterday's architecture sync meeting.", "label": 0},
        {"text": "Reminder: please submit your timesheet before 5pm on Friday.", "label": 0},
    ]
    df = pd.DataFrame(rows)
    dedup, stats = deduplicate_emails(df, jaccard_threshold=0.75)

    assert stats["exact_label_conflicts_dropped"] == 2
    assert stats["exact_duplicates_removed"] == 1
    assert stats["fuzzy_duplicates_removed"] == 1
    assert len(dedup) == 3
    assert set(dedup["label"].tolist()) == {0, 1}


def test_audit_split_leakage_catches_overlap_and_passes_clean():
    train = pd.DataFrame(
        [
            {"text": "Dear team, attached is the Q3 roadmap review deck for tomorrow.", "label": 0},
            {"text": "Your payroll account requires immediate password verification now.", "label": 1},
        ]
    )
    val = pd.DataFrame(
        [{"text": "Let us meet at 3pm in room 4B to discuss the release checklist.", "label": 0}]
    )
    clean_test = pd.DataFrame(
        [{"text": "Urgent wire transfer confirmation required before market close today.", "label": 1}]
    )
    clean_audit = audit_split_leakage(train, val, clean_test, jaccard_threshold=0.80)
    assert clean_audit["passed"] is True

    leaked_test = pd.DataFrame(
        [{"text": "Your payroll account requires immediate password verification now please", "label": 1}]
    )
    # 8 words -> 6 vs 7 shingles -> Jaccard = 6/7 = 0.857 >= 0.80
    leaked_audit = audit_split_leakage(train, val, leaked_test, jaccard_threshold=0.80)
    assert leaked_audit["passed"] is False
    assert leaked_audit["near_duplicate_overlap"]["train_test"] >= 1


def test_time_based_vs_stratified_split():
    # Without timestamp -> stratified
    no_ts = pd.DataFrame(
        {
            "text": [f"Sample email body number {i} with distinct content" for i in range(40)],
            "label": [0] * 24 + [1] * 16,
        }
    )
    tr, va, te, meta = split_dataset(
        no_ts, prefer_time_based=True, timestamp_columns=["timestamp", "date"]
    )
    assert meta["split_strategy"] == "stratified"
    assert meta["timestamp_column"] is None
    assert len(tr) + len(va) + len(te) == 40

    # With timestamp -> chronological time_based
    with_ts = pd.DataFrame(
        {
            "text": [f"Email {i}" for i in range(20)],
            "label": [i % 2 for i in range(20)],
            "timestamp": pd.date_range("2026-01-01", periods=20, freq="D").astype(str),
        }
    )
    # Shuffle input order to verify split sorts chronologically
    with_ts = with_ts.sample(frac=1.0, random_state=7).reset_index(drop=True)
    tr_t, va_t, te_t, meta_t = split_dataset(
        with_ts, prefer_time_based=True, timestamp_columns=["timestamp"]
    )
    assert meta_t["split_strategy"] == "time_based"
    assert meta_t["timestamp_column"] == "timestamp"
    assert pd.to_datetime(tr_t["timestamp"]).max() <= pd.to_datetime(va_t["timestamp"]).min()
    assert pd.to_datetime(va_t["timestamp"]).max() <= pd.to_datetime(te_t["timestamp"]).min()


def test_url_deduplication():
    df = pd.DataFrame(
        [
            {"url": "https://Example.com/login", "label": 1},
            {"url": "https://example.com/login", "label": 1},
            {"url": "https://conflict.org/path", "label": 0},
            {"url": "https://conflict.org/path", "label": 1},
            {"url": "https://safe.org/home", "label": 0},
        ]
    )
    dedup, stats = deduplicate_urls(df)
    assert stats["exact_duplicates_removed"] == 1
    assert stats["label_conflicts_dropped"] == 2
    assert len(dedup) == 2
