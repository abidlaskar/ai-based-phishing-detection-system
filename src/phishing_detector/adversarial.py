"""Deterministic, URL-preserving adversarial text obfuscation tactics for phishing eval."""

from __future__ import annotations

import random
import re
from collections.abc import Callable

_URL_PATTERN = re.compile(r"(https?://\S+|www\.\S+)", flags=re.IGNORECASE)
_WORD_PATTERN = re.compile(r"[A-Za-z]+")

ZERO_WIDTH_SPACE = "\u200b"

LEETSPEAK_MAP: dict[str, str] = {
    "a": "@",
    "e": "3",
    "i": "1",
    "o": "0",
    "s": "$",
}

PHISHING_SYNONYMS: dict[str, str] = {
    "password": "credentials",
    "verify": "confirm",
    "urgent": "time-sensitive",
    "immediately": "promptly",
    "account": "profile",
    "suspended": "restricted",
    "click": "visit",
    "login": "sign-in",
    "bank": "institution",
    "security": "protection",
    "update": "refresh",
    "expire": "lapse",
    "confirm": "validate",
    "locked": "paused",
    "unauthorized": "unrecognized",
    "billing": "invoicing",
    "invoice": "statement",
    "wire": "transfer",
    "prize": "reward",
    "winner": "recipient",
}


def split_url_segments(text: str) -> list[tuple[bool, str]]:
    """Split text into ``(is_url, segment)`` tuples so mutators preserve URLs verbatim."""
    if not text:
        return []
    parts = _URL_PATTERN.split(text)
    segments: list[tuple[bool, str]] = []
    for idx, part in enumerate(parts):
        if part:
            segments.append((idx % 2 == 1, part))
    return segments


def _apply_outside_urls(text: str, transform: Callable[[str], str]) -> str:
    """Apply ``transform`` strictly to non-URL segments, leaving URLs untouched."""
    if not text:
        return text
    return "".join(
        segment if is_url else transform(segment)
        for is_url, segment in split_url_segments(text)
    )


def _match_case(source: str, replacement: str) -> str:
    """Preserve basic UPPER / Title / lower casing when substituting a word."""
    if source.isupper():
        return replacement.upper()
    if source.islower():
        return replacement.lower()
    if source[:1].isupper() and source[1:].islower():
        return replacement[:1].upper() + replacement[1:]
    if source[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement


def swap_adjacent_chars(text: str, prob: float = 0.20, seed: int = 42) -> str:
    """Swap two adjacent interior characters in ``prob`` of alphabetic words (len >= 5)."""
    if not text or prob <= 0.0:
        return text
    rng = random.Random(seed)

    def _mutate_word(match: re.Match[str]) -> str:
        word = match.group(0)
        if len(word) < 5 or rng.random() >= prob:
            return word
        diff_pairs = [i for i in range(1, len(word) - 2) if word[i] != word[i + 1]]
        if not diff_pairs:
            return word
        idx = rng.choice(diff_pairs)
        chars = list(word)
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        return "".join(chars)

    return _apply_outside_urls(text, lambda seg: _WORD_PATTERN.sub(_mutate_word, seg))


def substitute_leetspeak(
    text: str,
    prob: float = 0.25,
    max_subs: int = 2,
    seed: int = 42,
) -> str:
    """Replace up to ``max_subs`` characters with leetspeak in ``prob`` of words (len >= 4)."""
    if not text or prob <= 0.0 or max_subs <= 0:
        return text
    rng = random.Random(seed)

    def _mutate_word(match: re.Match[str]) -> str:
        word = match.group(0)
        if len(word) < 4 or rng.random() >= prob:
            return word
        eligible = [i for i, ch in enumerate(word) if ch.lower() in LEETSPEAK_MAP]
        if not eligible:
            return word
        num_subs = min(max_subs, len(eligible))
        chosen = set(rng.sample(eligible, k=num_subs))
        return "".join(
            LEETSPEAK_MAP[ch.lower()] if i in chosen else ch for i, ch in enumerate(word)
        )

    return _apply_outside_urls(text, lambda seg: _WORD_PATTERN.sub(_mutate_word, seg))


def inject_zero_width(text: str, prob: float = 0.25, seed: int = 42) -> str:
    """Insert ``\\u200b`` at the midpoint of ``prob`` of alphabetic words (len >= 4)."""
    if not text or prob <= 0.0:
        return text
    rng = random.Random(seed)

    def _mutate_word(match: re.Match[str]) -> str:
        word = match.group(0)
        if len(word) < 4 or rng.random() >= prob:
            return word
        mid = len(word) // 2
        return f"{word[:mid]}{ZERO_WIDTH_SPACE}{word[mid:]}"

    return _apply_outside_urls(text, lambda seg: _WORD_PATTERN.sub(_mutate_word, seg))


def substitute_phishing_synonyms(
    text: str,
    seed: int = 42,
    synonyms: dict[str, str] | None = None,
) -> str:
    """Single-pass case-insensitive word-boundary synonym replacement outside URLs."""
    del seed  # Signature kept uniform with stochastic mutators for tactic dispatch.
    if not text:
        return text
    syn_map = PHISHING_SYNONYMS if synonyms is None else synonyms
    if not syn_map:
        return text

    lookup = {k.lower(): v for k, v in syn_map.items()}
    ordered_keys = sorted(lookup.keys(), key=len, reverse=True)
    pattern = re.compile(
        r"\b(?:" + "|".join(re.escape(k) for k in ordered_keys) + r")\b",
        flags=re.IGNORECASE,
    )

    def _replace(match: re.Match[str]) -> str:
        word = match.group(0)
        return _match_case(word, lookup[word.lower()])

    return _apply_outside_urls(text, lambda seg: pattern.sub(_replace, seg))


def combined_evasion(text: str, seed: int = 42) -> str:
    """Apply synonym substitution followed by mild char swaps and leetspeak."""
    if not text:
        return text
    mutated = substitute_phishing_synonyms(text, seed=seed)
    mutated = swap_adjacent_chars(mutated, prob=0.10, seed=seed + 1)
    mutated = substitute_leetspeak(mutated, prob=0.10, seed=seed + 2)
    return mutated


EVASION_TACTICS: dict[str, Callable[[str, int], str]] = {
    "character_swaps": lambda text, seed=42: swap_adjacent_chars(text, seed=seed),
    "leetspeak": lambda text, seed=42: substitute_leetspeak(text, seed=seed),
    "zero_width_unicode": lambda text, seed=42: inject_zero_width(text, seed=seed),
    "synonym_substitution": lambda text, seed=42: substitute_phishing_synonyms(
        text, seed=seed
    ),
    "combined_evasion": lambda text, seed=42: combined_evasion(text, seed=seed),
}
