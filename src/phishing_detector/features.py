"""Canonical email and URL feature extraction (fit strictly on training split)."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer

from phishing_detector.preprocessing import clean_text_tfidf

URGENT_WORDS = (
    "urgent",
    "verify",
    "account",
    "suspend",
    "click",
    "password",
    "login",
    "security",
    "alert",
    "bank",
)

URL_SUSPICIOUS_WORDS = (
    "login",
    "verify",
    "bank",
    "secure",
    "account",
    "update",
    "confirm",
    "paypal",
)

URL_SHORTENERS = ("bit.ly", "tinyurl", "t.co", "goo.gl")


def extract_email_metadata(raw_texts: Iterable[str]) -> np.ndarray:
    """Extract non-negative structural and urgency features from raw email text."""
    rows: list[list[float]] = []
    for text in raw_texts:
        raw = str(text) if text is not None else ""
        lower = raw.lower()
        rows.append(
            [
                float(len(raw.split())),
                float(len(raw)),
                1.0 if "http" in lower else 0.0,
                float(len(re.findall(r"http\S+", raw))),
                float(raw.count("!")),
                float(sum(1 for c in raw if c.isupper()) / (len(raw) + 1)),
                1.0 if any(w in lower for w in URGENT_WORDS) else 0.0,
            ]
        )
    return np.asarray(rows, dtype=np.float64)


class EmailFeaturePipeline:
    """Fit TF-IDF strictly on training texts and combine with structural metadata."""

    def __init__(
        self,
        max_features: int = 5000,
        ngram_range: tuple[int, int] = (1, 2),
        stop_words: str | None = "english",
    ) -> None:
        self.vectorizer = TfidfVectorizer(
            max_features=max_features,
            stop_words=stop_words,
            ngram_range=ngram_range,
        )

    def fit_transform(self, raw_texts: Iterable[str], clean_texts: Iterable[str] | None = None):
        """Fit TF-IDF on training texts only and return combined sparse feature matrix."""
        raw_list = ["" if t is None else str(t) for t in raw_texts]
        clean_list = (
            ["" if t is None else str(t) for t in clean_texts]
            if clean_texts is not None
            else [clean_text_tfidf(t) for t in raw_list]
        )
        X_tfidf = self.vectorizer.fit_transform(clean_list)
        X_meta = csr_matrix(extract_email_metadata(raw_list))
        return hstack([X_tfidf, X_meta]).tocsr()

    def transform(self, raw_texts: Iterable[str], clean_texts: Iterable[str] | None = None):
        """Transform validation/test/inference texts using the train-fit TF-IDF vocabulary."""
        raw_list = ["" if t is None else str(t) for t in raw_texts]
        clean_list = (
            ["" if t is None else str(t) for t in clean_texts]
            if clean_texts is not None
            else [clean_text_tfidf(t) for t in raw_list]
        )
        X_tfidf = self.vectorizer.transform(clean_list)
        X_meta = csr_matrix(extract_email_metadata(raw_list))
        return hstack([X_tfidf, X_meta]).tocsr()


def _shannon_entropy(text: str) -> float:
    """Compute character-level Shannon entropy of a string."""
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _safe_urlparse(url_str: str):
    """Parse URL with http:// fallback for scheme-less strings, guarding malformed brackets."""
    candidate = url_str if "://" in url_str else f"http://{url_str}"
    try:
        return urlparse(candidate)
    except ValueError:
        try:
            return urlparse(url_str)
        except ValueError:
            return urlparse("")


def extract_url_features(url: str) -> dict[str, int]:
    """Extract lexical and structural features from a single URL."""
    url_str = str(url).strip()
    parsed = _safe_urlparse(url_str)
    lower = url_str.lower()
    host = parsed.netloc.split(":")[0]
    return {
        "url_length": len(url_str),
        "domain_length": len(parsed.netloc),
        "path_length": len(parsed.path),
        "num_dots": url_str.count("."),
        "num_hyphens": url_str.count("-"),
        "num_underscores": url_str.count("_"),
        "num_slashes": url_str.count("/"),
        "num_at": url_str.count("@"),
        "num_question": url_str.count("?"),
        "num_equals": url_str.count("="),
        "num_digits": sum(c.isdigit() for c in url_str),
        "num_params": len(parsed.query.split("&")) if parsed.query else 0,
        "has_https": 1 if lower.startswith("https://") else 0,
        "has_ip": 1 if re.match(r"^\d+\.\d+\.\d+\.\d+$", host) else 0,
        "has_suspicious_words": 1 if any(w in lower for w in URL_SUSPICIOUS_WORDS) else 0,
        "subdomain_count": max(0, len(host.split(".")) - 2) if host else 0,
        "shortening_service": 1 if any(s in lower for s in URL_SHORTENERS) else 0,
    }


def extract_url_feature_matrix(urls: Iterable[str]) -> pd.DataFrame:
    """Extract lexical URL features as a DataFrame."""
    return pd.DataFrame([extract_url_features(u) for u in urls])


def _extract_url_extended_stats(urls: Iterable[str]) -> np.ndarray:
    """Extract continuous structural ratios and entropy signals from URLs."""
    rows: list[list[float]] = []
    for url in urls:
        url_str = "" if url is None else str(url).strip()
        length = max(len(url_str), 1)
        parsed = _safe_urlparse(url_str)
        host = parsed.netloc.split(":")[0]
        digits = sum(c.isdigit() for c in url_str)
        letters = sum(c.isalpha() for c in url_str)
        specials = length - digits - letters
        longest_digit_run = max((len(m.group(0)) for m in re.finditer(r"\d+", url_str)), default=0)
        path_depth = len([seg for seg in parsed.path.split("/") if seg])
        rows.append(
            [
                _shannon_entropy(url_str),
                _shannon_entropy(host),
                float(digits) / length,
                float(letters) / length,
                float(specials) / length,
                float(longest_digit_run),
                float(path_depth),
                1.0 if ":" in parsed.netloc else 0.0,
                1.0 if "%" in url_str else 0.0,
            ]
        )
    return np.asarray(rows, dtype=np.float64)


class UrlFeaturePipeline:
    """Fit character n-gram TF-IDF strictly on training URLs and combine with lexical features."""

    def __init__(
        self,
        max_features: int = 5000,
        ngram_range: tuple[int, int] = (3, 5),
        analyzer: str = "char_wb",
        min_df: int = 1,
        sublinear_tf: bool = True,
    ) -> None:
        self.vectorizer = TfidfVectorizer(
            analyzer=analyzer,
            ngram_range=ngram_range,
            max_features=max_features,
            min_df=min_df,
            sublinear_tf=sublinear_tf,
        )

    @staticmethod
    def _normalize_for_model(urls: Iterable[str]) -> list[str]:
        """Strip leading http(s):// so dataset scheme artifacts do not bias predictions."""
        return [
            re.sub(r"^https?://", "", "" if u is None else str(u).strip(), flags=re.IGNORECASE)
            for u in urls
        ]

    def _build_lexical_block(self, url_list: list[str]) -> csr_matrix:
        lex_df = extract_url_feature_matrix(url_list)
        ext_arr = _extract_url_extended_stats(url_list)
        combined = np.hstack([lex_df.to_numpy(dtype=np.float64), ext_arr])
        return csr_matrix(combined)

    def fit_transform(self, urls: Iterable[str]) -> csr_matrix:
        """Fit char n-gram TF-IDF on training URLs only and return combined sparse matrix."""
        url_list = self._normalize_for_model(urls)
        X_tfidf = self.vectorizer.fit_transform(url_list)
        X_lex = self._build_lexical_block(url_list)
        mat = hstack([X_tfidf, X_lex]).tocsr()
        mat.sort_indices()
        return mat

    def transform(self, urls: Iterable[str]) -> csr_matrix:
        """Transform validation/test/inference URLs using the train-fit char n-gram vocabulary."""
        url_list = self._normalize_for_model(urls)
        X_tfidf = self.vectorizer.transform(url_list)
        X_lex = self._build_lexical_block(url_list)
        mat = hstack([X_tfidf, X_lex]).tocsr()
        mat.sort_indices()
        return mat
