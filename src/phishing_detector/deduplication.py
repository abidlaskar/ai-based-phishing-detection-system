"""Exact and fuzzy (MinHash LSH) deduplication plus split leakage auditing."""

from __future__ import annotations

import hashlib
import re
import zlib
from collections import defaultdict
from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
import pandas as pd

_MERSENNE_LIKE_PRIME = 4294967311  # Smallest prime > 2^32


def normalize_text(text: str) -> str:
    """Lowercase and collapse whitespace for deterministic duplicate matching."""
    return re.sub(r"\s+", " ", str(text).lower()).strip()


def exact_text_hash(text: str) -> str:
    """Return SHA-256 hex digest of whitespace-normalized lowercased text."""
    return hashlib.sha256(normalize_text(text).encode("utf-8", errors="replace")).hexdigest()


def shingle_text(norm_text: str, word_k: int = 3, char_k: int = 5) -> set[int]:
    """Build CRC32-hashed word k-shingles (with char k-shingle fallback for short texts)."""
    cleaned = re.sub(r"[^\w\s]", " ", norm_text)
    words = cleaned.split()
    if len(words) >= word_k:
        return {
            zlib.crc32(" ".join(words[i : i + word_k]).encode("utf-8"))
            for i in range(len(words) - word_k + 1)
        }
    compact = " ".join(words) if words else norm_text
    if len(compact) >= char_k:
        return {
            zlib.crc32(compact[i : i + char_k].encode("utf-8"))
            for i in range(len(compact) - char_k + 1)
        }
    return {zlib.crc32(compact.encode("utf-8"))}


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1


def compute_minhash_signatures(
    shingle_sets: list[set[int]],
    num_perm: int = 64,
    seed: int = 42,
) -> np.ndarray:
    """Compute MinHash signatures for a list of integer shingle sets."""
    rng = np.random.default_rng(seed)
    a_coeffs = rng.integers(1, _MERSENNE_LIKE_PRIME, size=num_perm, dtype=np.uint64)
    b_coeffs = rng.integers(0, _MERSENNE_LIKE_PRIME, size=num_perm, dtype=np.uint64)

    signatures = np.full((len(shingle_sets), num_perm), _MERSENNE_LIKE_PRIME, dtype=np.uint64)
    for idx, sh in enumerate(shingle_sets):
        if not sh:
            continue
        arr = np.fromiter(sh, dtype=np.uint64, count=len(sh))
        hashes = (a_coeffs[:, None] * arr[None, :] + b_coeffs[:, None]) % _MERSENNE_LIKE_PRIME
        signatures[idx] = hashes.min(axis=1)
    return signatures


def find_near_duplicate_pairs(
    texts: Iterable[str],
    word_k: int = 3,
    char_k: int = 5,
    num_perm: int = 64,
    lsh_bands: int = 16,
    lsh_rows: int = 4,
    jaccard_threshold: float = 0.80,
    seed: int = 42,
) -> tuple[list[tuple[int, int, float]], list[set[int]]]:
    """Identify near-duplicate pairs using MinHash + LSH banding verified by exact Jaccard."""
    if lsh_bands * lsh_rows > num_perm:
        raise ValueError(
            f"lsh_bands * lsh_rows ({lsh_bands * lsh_rows}) exceeds num_perm ({num_perm})."
        )

    norm_texts = [normalize_text(t) for t in texts]
    shingle_sets = [shingle_text(t, word_k=word_k, char_k=char_k) for t in norm_texts]
    signatures = compute_minhash_signatures(shingle_sets, num_perm=num_perm, seed=seed)

    buckets: dict[tuple[int, bytes], list[int]] = defaultdict(list)
    for idx in range(len(norm_texts)):
        sig = signatures[idx]
        for band in range(lsh_bands):
            band_slice = sig[band * lsh_rows : (band + 1) * lsh_rows]
            buckets[(band, band_slice.tobytes())].append(idx)

    candidate_pairs: set[tuple[int, int]] = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        for i in range(len(members)):
            mi = members[i]
            for j in range(i + 1, len(members)):
                mj = members[j]
                pair = (mi, mj) if mi < mj else (mj, mi)
                candidate_pairs.add(pair)

    verified_pairs: list[tuple[int, int, float]] = []
    for i, j in sorted(candidate_pairs):
        si, sj = shingle_sets[i], shingle_sets[j]
        union_len = len(si | sj)
        if union_len == 0:
            continue
        jacc = len(si & sj) / union_len
        if jacc >= jaccard_threshold:
            verified_pairs.append((i, j, float(jacc)))

    return verified_pairs, shingle_sets


@dataclass
class DedupStats:
    initial_rows: int
    dropped_short_or_empty: int
    exact_duplicates_removed: int
    exact_label_conflicts_dropped: int
    fuzzy_clusters_merged: int
    fuzzy_duplicates_removed: int
    fuzzy_label_conflicts_dropped: int
    final_rows: int


def deduplicate_emails(
    df: pd.DataFrame,
    text_col: str = "text",
    label_col: str = "label",
    min_chars: int = 10,
    enable_exact: bool = True,
    enable_fuzzy: bool = True,
    word_k: int = 3,
    char_k: int = 5,
    num_perm: int = 64,
    lsh_bands: int = 16,
    lsh_rows: int = 4,
    jaccard_threshold: float = 0.80,
    drop_conflicting_labels: bool = True,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict]:
    """Deduplicate email corpus by exact normalized hash and MinHash LSH fuzzy clustering."""
    work = df.copy()
    initial_rows = len(work)

    work = work.dropna(subset=[text_col, label_col]).copy()
    work[text_col] = work[text_col].astype(str)
    work["norm_text"] = work[text_col].apply(normalize_text)
    work = work[work["norm_text"].str.len() >= min_chars].reset_index(drop=True)
    dropped_short_or_empty = initial_rows - len(work)

    exact_conflicts_dropped = 0
    exact_dups_removed = 0
    if enable_exact and len(work) > 0:
        work["text_hash"] = work["norm_text"].apply(
            lambda s: hashlib.sha256(s.encode("utf-8", errors="replace")).hexdigest()
        )
        label_nunique = work.groupby("text_hash")[label_col].nunique()
        conflicting_hashes = set(label_nunique[label_nunique > 1].index)
        if conflicting_hashes and drop_conflicting_labels:
            before = len(work)
            work = work[~work["text_hash"].isin(conflicting_hashes)].copy()
            exact_conflicts_dropped = before - len(work)

        before = len(work)
        work = work.drop_duplicates(subset=["text_hash"], keep="first").reset_index(drop=True)
        exact_dups_removed = before - len(work)

    fuzzy_clusters_merged = 0
    fuzzy_dups_removed = 0
    fuzzy_conflicts_dropped = 0
    if enable_fuzzy and len(work) > 1:
        verified_pairs, _ = find_near_duplicate_pairs(
            work["norm_text"].tolist(),
            word_k=word_k,
            char_k=char_k,
            num_perm=num_perm,
            lsh_bands=lsh_bands,
            lsh_rows=lsh_rows,
            jaccard_threshold=jaccard_threshold,
            seed=seed,
        )
        uf = _UnionFind(len(work))
        for i, j, _ in verified_pairs:
            uf.union(i, j)

        clusters: dict[int, list[int]] = defaultdict(list)
        for idx in range(len(work)):
            clusters[uf.find(idx)].append(idx)

        keep_indices: list[int] = []
        labels_arr = work[label_col].to_numpy()
        lengths_arr = work["norm_text"].str.len().to_numpy()

        for members in clusters.values():
            if len(members) == 1:
                keep_indices.append(members[0])
                continue

            fuzzy_clusters_merged += 1
            cluster_labels = set(labels_arr[members].tolist())
            if len(cluster_labels) > 1 and drop_conflicting_labels:
                fuzzy_conflicts_dropped += len(members)
                continue

            # Keep longest canonical representative (tie-break by lowest index)
            rep = max(members, key=lambda idx: (int(lengths_arr[idx]), -idx))
            keep_indices.append(rep)
            fuzzy_dups_removed += len(members) - 1

        keep_indices.sort()
        work = work.iloc[keep_indices].reset_index(drop=True)

    work["cluster_id"] = np.arange(len(work))
    stats = DedupStats(
        initial_rows=initial_rows,
        dropped_short_or_empty=dropped_short_or_empty,
        exact_duplicates_removed=exact_dups_removed,
        exact_label_conflicts_dropped=exact_conflicts_dropped,
        fuzzy_clusters_merged=fuzzy_clusters_merged,
        fuzzy_duplicates_removed=fuzzy_dups_removed,
        fuzzy_label_conflicts_dropped=fuzzy_conflicts_dropped,
        final_rows=len(work),
    )
    return work, asdict(stats)


def deduplicate_urls(
    df: pd.DataFrame,
    url_col: str = "url",
    label_col: str = "label",
    drop_conflicting_labels: bool = True,
) -> tuple[pd.DataFrame, dict]:
    """Deduplicate URL records using case-normalized URL strings and drop conflicting labels."""
    work = df.dropna(subset=[url_col, label_col]).copy()
    initial_rows = len(df)
    dropped_na = initial_rows - len(work)

    work[url_col] = work[url_col].astype(str).str.strip()
    work["norm_url"] = work[url_col].str.lower()
    work = work[work["norm_url"].str.len() > 0].reset_index(drop=True)

    conflicts_dropped = 0
    label_nunique = work.groupby("norm_url")[label_col].nunique()
    conflicting = set(label_nunique[label_nunique > 1].index)
    if conflicting and drop_conflicting_labels:
        before = len(work)
        work = work[~work["norm_url"].isin(conflicting)].copy()
        conflicts_dropped = before - len(work)

    before = len(work)
    work = work.drop_duplicates(subset=["norm_url"], keep="first").reset_index(drop=True)
    exact_dups_removed = before - len(work)

    stats = {
        "initial_rows": initial_rows,
        "dropped_na_or_empty": dropped_na,
        "label_conflicts_dropped": conflicts_dropped,
        "exact_duplicates_removed": exact_dups_removed,
        "final_rows": len(work),
    }
    return work, stats


def audit_split_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    text_col: str = "text",
    jaccard_threshold: float = 0.80,
    word_k: int = 3,
    char_k: int = 5,
    num_perm: int = 64,
    lsh_bands: int = 16,
    lsh_rows: int = 4,
    seed: int = 42,
) -> dict:
    """Verify zero exact and near-duplicate leakage across train, val, and test splits."""
    splits = {"train": train_df, "val": val_df, "test": test_df}
    norm_sets = {
        name: set(df[text_col].astype(str).apply(normalize_text))
        for name, df in splits.items()
    }

    exact_overlap = {
        "train_val": len(norm_sets["train"] & norm_sets["val"]),
        "train_test": len(norm_sets["train"] & norm_sets["test"]),
        "val_test": len(norm_sets["val"] & norm_sets["test"]),
    }

    combined_texts: list[str] = []
    combined_split: list[str] = []
    for name, df in splits.items():
        texts = df[text_col].astype(str).tolist()
        combined_texts.extend(texts)
        combined_split.extend([name] * len(texts))

    near_pairs, _ = find_near_duplicate_pairs(
        combined_texts,
        word_k=word_k,
        char_k=char_k,
        num_perm=num_perm,
        lsh_bands=lsh_bands,
        lsh_rows=lsh_rows,
        jaccard_threshold=jaccard_threshold,
        seed=seed,
    )

    cross_split_near = {"train_val": 0, "train_test": 0, "val_test": 0}
    for i, j, _ in near_pairs:
        si, sj = combined_split[i], combined_split[j]
        if si == sj:
            continue
        pair_key = "_".join(sorted([si, sj]))
        if pair_key == "train_val":
            cross_split_near["train_val"] += 1
        elif pair_key == "test_train":
            cross_split_near["train_test"] += 1
        elif pair_key == "test_val":
            cross_split_near["val_test"] += 1

    passed = (
        sum(exact_overlap.values()) == 0
        and sum(cross_split_near.values()) == 0
    )

    return {
        "passed": passed,
        "split_sizes": {k: len(v) for k, v in splits.items()},
        "exact_overlap": exact_overlap,
        "near_duplicate_overlap": cross_split_near,
        "jaccard_threshold": jaccard_threshold,
    }
