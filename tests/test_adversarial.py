"""Unit tests for deterministic adversarial evasion mutators and strict threshold loading."""

from __future__ import annotations

import importlib.util
import json
import random
from collections import Counter
from pathlib import Path
from types import ModuleType

import pytest

from phishing_detector.adversarial import (
    EVASION_TACTICS,
    PHISHING_SYNONYMS,
    combined_evasion,
    inject_zero_width,
    substitute_leetspeak,
    substitute_phishing_synonyms,
    swap_adjacent_chars,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
ADVERSARIAL_EVAL_SCRIPT = REPO_ROOT / "scripts" / "adversarial_eval.py"

EXPECTED_TACTIC_KEYS = {
    "character_swaps",
    "leetspeak",
    "zero_width_unicode",
    "synonym_substitution",
    "combined_evasion",
}

EXPECTED_SYNONYM_TRIGGERS = {
    "password",
    "verify",
    "urgent",
    "immediately",
    "account",
    "suspended",
    "click",
    "login",
    "bank",
    "security",
    "update",
    "expire",
    "confirm",
    "locked",
    "unauthorized",
    "billing",
    "invoice",
    "wire",
    "prize",
    "winner",
}

LEET_MAP = {"a": "@", "e": "3", "i": "1", "o": "0", "s": "$"}

SAMPLE_PHISHING = (
    "URGENT Security Alert: Your bank account has been temporarily suspended due to "
    "unauthorized login activity. Please verify your password and confirm your billing "
    "invoice immediately so your profile does not expire. Click the link to update your "
    "security details before your account is locked and any wire transfer is reversed."
)

EMBEDDED_URLS = (
    "http://bank-verify.example.com/login?reset=password&urgent=1",
    "https://secure.account-security.example.org/confirm/suspended?click=now",
    "www.login-password-bank.example.net/verify/account",
)

SAMPLE_PHISHING_WITH_URLS = (
    "URGENT bank notice: Your account was suspended after unauthorized login attempts. "
    f"Verify your password immediately at {EMBEDDED_URLS[0]} or review security details at "
    f"{EMBEDDED_URLS[1]} before we lock billing. Backup portal: {EMBEDDED_URLS[2]}. "
    "Click now to confirm and update your account security."
)


def _load_adversarial_eval_module() -> ModuleType:
    """Dynamically load scripts/adversarial_eval.py without mutating sys.path."""
    spec = importlib.util.spec_from_file_location("adversarial_eval", ADVERSARIAL_EVAL_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_phishing_synonyms_registry_size_and_triggers():
    assert isinstance(PHISHING_SYNONYMS, dict)
    assert len(PHISHING_SYNONYMS) >= 20
    lower_keys = {k.lower() for k in PHISHING_SYNONYMS}
    assert EXPECTED_SYNONYM_TRIGGERS.issubset(lower_keys)
    for key, value in PHISHING_SYNONYMS.items():
        assert isinstance(key, str) and key.strip()
        assert isinstance(value, str) and value.strip()


def test_evasion_tactics_registry_keys_and_callables():
    assert set(EVASION_TACTICS.keys()) == EXPECTED_TACTIC_KEYS
    for tactic_name, tactic_fn in EVASION_TACTICS.items():
        assert callable(tactic_fn), f"Tactic {tactic_name!r} is not callable"
        mutated = tactic_fn(SAMPLE_PHISHING, 42)
        assert isinstance(mutated, str)
        assert mutated.strip()
        assert mutated != SAMPLE_PHISHING


@pytest.mark.parametrize(
    "mutator",
    [
        swap_adjacent_chars,
        substitute_leetspeak,
        inject_zero_width,
        substitute_phishing_synonyms,
        combined_evasion,
    ],
)
def test_mutators_are_deterministic_and_do_not_mutate_global_rng(mutator):
    saved_state = random.getstate()
    first = mutator(SAMPLE_PHISHING, seed=42)
    second = mutator(SAMPLE_PHISHING, seed=42)
    assert first == second
    assert random.getstate() == saved_state


@pytest.mark.parametrize(
    "mutator",
    [
        swap_adjacent_chars,
        substitute_leetspeak,
        inject_zero_width,
        combined_evasion,
    ],
)
def test_stochastic_mutators_differ_across_seeds(mutator):
    out_a = mutator(SAMPLE_PHISHING, seed=42)
    out_b = mutator(SAMPLE_PHISHING, seed=99)
    assert out_a != out_b


@pytest.mark.parametrize(
    "mutator",
    [
        swap_adjacent_chars,
        substitute_leetspeak,
        inject_zero_width,
        substitute_phishing_synonyms,
        combined_evasion,
    ],
)
def test_mutators_modify_phishing_sample_and_handle_empty_whitespace(mutator):
    mutated = mutator(SAMPLE_PHISHING, seed=42)
    assert isinstance(mutated, str)
    assert mutated.strip()
    assert mutated != SAMPLE_PHISHING

    for blank in ("", "   ", "\n\t  "):
        assert mutator(blank, seed=42) == blank


def test_swap_adjacent_chars_rules():
    short_text = "a to the bank your code pin key"
    assert swap_adjacent_chars(short_text, prob=1.0, seed=42) == short_text

    text = "password security account verify suspended baaaab"
    assert swap_adjacent_chars(text, prob=0.0, seed=42) == text

    mutated = swap_adjacent_chars(text, prob=1.0, seed=42)
    orig_words = text.split()
    mut_words = mutated.split()
    assert len(orig_words) == len(mut_words)

    for orig, mut in zip(orig_words, mut_words):
        assert len(mut) == len(orig)
        assert mut[0] == orig[0]
        assert mut[-1] == orig[-1]
        assert Counter(mut) == Counter(orig)
        diffs = [i for i in range(len(orig)) if orig[i] != mut[i]]
        if orig == "baaaab":
            assert diffs == []
        else:
            assert len(diffs) == 2
            assert diffs[1] == diffs[0] + 1
            assert 1 <= diffs[0] and diffs[1] <= len(orig) - 2


def test_substitute_leetspeak_rules():
    short_text = "a is has see one bad car"
    assert substitute_leetspeak(short_text, prob=1.0, max_subs=2, seed=42) == short_text

    text = "associate passwords emissions security account"
    assert substitute_leetspeak(text, prob=0.0, max_subs=2, seed=42) == text

    mutated = substitute_leetspeak(text, prob=1.0, max_subs=2, seed=42)
    orig_words = text.split()
    mut_words = mutated.split()
    assert len(orig_words) == len(mut_words)

    for orig, mut in zip(orig_words, mut_words):
        assert len(mut) == len(orig)
        changed = [(o, m) for o, m in zip(orig, mut) if o != m]
        assert 1 <= len(changed) <= 2
        for orig_ch, mut_ch in changed:
            assert orig_ch.lower() in LEET_MAP
            assert mut_ch == LEET_MAP[orig_ch.lower()]

    mutated_one = substitute_leetspeak(text, prob=1.0, max_subs=1, seed=42)
    for orig, mut in zip(orig_words, mutated_one.split()):
        changed = [1 for o, m in zip(orig, mut) if o != m]
        assert len(changed) <= 1


def test_inject_zero_width_rules():
    short_text = "a to the api id url"
    assert inject_zero_width(short_text, prob=1.0, seed=42) == short_text

    text = "bank login password verify account"
    assert inject_zero_width(text, prob=0.0, seed=42) == text

    mutated = inject_zero_width(text, prob=1.0, seed=42)
    orig_words = text.split()
    mut_words = mutated.split()
    assert len(orig_words) == len(mut_words)

    for orig, mut in zip(orig_words, mut_words):
        mid = len(orig) // 2
        assert mut == f"{orig[:mid]}\u200b{orig[mid:]}"


def test_substitute_phishing_synonyms_single_pass_casing_and_boundaries():
    text = "verify Verify VERIFY confirm Confirm CONFIRM"
    result = substitute_phishing_synonyms(text, seed=42)
    # Single-pass: "verify" -> "confirm" must NOT be double-replaced into "validate".
    assert result == "confirm Confirm CONFIRM validate Validate VALIDATE"

    # Word-boundary protection: inflected or embedded words must remain untouched.
    boundary_text = "verification unverified accounts banking clicked passwords relogin"
    assert substitute_phishing_synonyms(boundary_text, seed=42) == boundary_text

    # Custom synonym dictionary also runs in a single pass with case preservation.
    custom = {"hello": "greetings", "greetings": "salutations"}
    assert (
        substitute_phishing_synonyms("hello Hello HELLO greetings", seed=42, synonyms=custom)
        == "greetings Greetings GREETINGS salutations"
    )


def test_combined_evasion_layers_multiple_perturbations():
    synonym_only = substitute_phishing_synonyms(SAMPLE_PHISHING, seed=42)
    combined = combined_evasion(SAMPLE_PHISHING, seed=42)
    assert combined != SAMPLE_PHISHING
    assert combined != synonym_only
    assert combined.strip()


@pytest.mark.parametrize(
    "tactic_name,mutator",
    [
        ("character_swaps", lambda text: swap_adjacent_chars(text, prob=1.0, seed=42)),
        ("leetspeak", lambda text: substitute_leetspeak(text, prob=1.0, max_subs=2, seed=42)),
        ("zero_width_unicode", lambda text: inject_zero_width(text, prob=1.0, seed=42)),
        ("synonym_substitution", lambda text: substitute_phishing_synonyms(text, seed=42)),
        ("combined_evasion", lambda text: combined_evasion(text, seed=42)),
    ],
)
def test_all_mutators_preserve_embedded_urls_verbatim(tactic_name: str, mutator):
    mutated = mutator(SAMPLE_PHISHING_WITH_URLS)
    # Ensure non-URL phishing text was actually perturbed.
    assert mutated != SAMPLE_PHISHING_WITH_URLS

    for url in EMBEDDED_URLS:
        assert mutated.count(url) == 1, f"URL altered by {tactic_name}: {url}"


@pytest.mark.parametrize("tactic_name", sorted(EXPECTED_TACTIC_KEYS))
def test_evasion_tactics_registry_preserves_embedded_urls(tactic_name: str):
    mutated = EVASION_TACTICS[tactic_name](SAMPLE_PHISHING_WITH_URLS, 42)
    assert mutated != SAMPLE_PHISHING_WITH_URLS
    for url in EMBEDDED_URLS:
        assert mutated.count(url) == 1, f"URL altered by registry tactic {tactic_name}: {url}"


def test_load_required_thresholds_strict_contract(tmp_path: Path):
    mod = _load_adversarial_eval_module()
    load_required_thresholds = mod.load_required_thresholds

    required = [
        "BERT Transformer (ONNX INT8)",
        "Logistic Regression",
        "Random Forest",
    ]

    # Missing file must fail loudly (no 0.50 fallback).
    missing_path = tmp_path / "does_not_exist.json"
    with pytest.raises(FileNotFoundError):
        load_required_thresholds(missing_path, required)

    # Missing required key must fail loudly (no 0.50 fallback).
    partial_path = tmp_path / "partial_thresholds.json"
    partial_path.write_text(
        json.dumps({"BERT Transformer (ONNX INT8)": 0.4645, "Logistic Regression": 0.72}),
        encoding="utf-8",
    )
    with pytest.raises(KeyError):
        load_required_thresholds(partial_path, required)

    # Invalid non-numeric threshold value must fail loudly.
    bad_val_path = tmp_path / "bad_thresholds.json"
    bad_val_path.write_text(
        json.dumps(
            {
                "BERT Transformer (ONNX INT8)": "not-a-float",
                "Logistic Regression": 0.72,
                "Random Forest": 0.63,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError):
        load_required_thresholds(bad_val_path, required)

    # Complete valid file succeeds and returns exact float values.
    valid_path = tmp_path / "calibrated_thresholds.json"
    valid_path.write_text(
        json.dumps(
            {
                "BERT Transformer (ONNX INT8)": 0.4645,
                "Logistic Regression": 0.72,
                "Random Forest": 0.63,
                "URL XGBoost": 0.766,
            }
        ),
        encoding="utf-8",
    )
    loaded = load_required_thresholds(valid_path, required)
    assert loaded["BERT Transformer (ONNX INT8)"] == pytest.approx(0.4645)
    assert loaded["Logistic Regression"] == pytest.approx(0.72)
    assert loaded["Random Forest"] == pytest.approx(0.63)
    for key in required:
        assert isinstance(loaded[key], float)
