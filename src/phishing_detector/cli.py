"""Interactive CLI for phishing email and URL detection."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib

from phishing_detector.config import load_config
from phishing_detector.models.bert_classifier import get_bert_detector


def _load_thresholds(artifacts_dir: Path) -> dict[str, float]:
    path = artifacts_dir / "calibrated_thresholds.json"
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    cfg = load_config()
    artifacts_dir = Path(cfg.paths.artifacts_dir)
    thresholds = _load_thresholds(artifacts_dir)

    email_pipe = joblib.load(artifacts_dir / "email_feature_pipeline.joblib")
    rf_email = joblib.load(artifacts_dir / "rf_email.joblib")
    url_pipe = joblib.load(artifacts_dir / "url_feature_pipeline.joblib")
    xgb_url = joblib.load(artifacts_dir / "xgb_url.joblib")

    while True:
        print("\n" + "=" * 58)
        print("  AI PHISHING DETECTION SYSTEM (Leak-Free + Calibrated)")
        print("=" * 58)
        print("1. Check Email with BERT Transformer")
        print("2. Check Email with Random Forest (TF-IDF + Metadata)")
        print("3. Compare Both Models on Email")
        print("4. Check a URL")
        print("5. Exit")

        choice = input("\nEnter choice (1-5): ").strip()
        if choice == "5":
            return 0
        if choice in {"1", "2", "3"}:
            print("\nPaste email content (press Enter on an empty line when done):")
            lines = []
            while True:
                line = input()
                if line == "":
                    break
                lines.append(line)
            email_text = "\n".join(lines).strip()
            if not email_text:
                print("Empty input.")
                continue

            if choice in {"1", "3"}:
                bert = get_bert_detector(local_dir=cfg.paths.bert_local_dir)
                tau = thresholds.get(
                    "BERT Transformer (PyTorch)",
                    thresholds.get("BERT Transformer", 0.50),
                )
                res = bert.predict(email_text, threshold=tau)
                print(
                    f"[BERT] {res['prediction']} | Phishing Prob: {res['phishing_prob']:.2%} "
                    f"| Threshold: {tau:.4f} | Risk: {res['risk_level']}"
                )
                for cue in res["cues"]:
                    print(f"  - {cue}")

            if choice in {"2", "3"}:
                feat = email_pipe.transform([email_text])
                prob = float(rf_email.predict_proba(feat)[0][1])
                tau = thresholds.get("Random Forest", 0.50)
                verdict = "PHISHING" if prob >= tau else "LEGITIMATE"
                print(f"[RF]   {verdict} | Phishing Prob: {prob:.2%} | Threshold: {tau:.4f}")

        elif choice == "4":
            url = input("\nEnter URL: ").strip()
            if not url:
                print("Empty URL.")
                continue
            feat = url_pipe.transform([url])
            prob = float(xgb_url.predict_proba(feat)[0][1])
            tau = thresholds.get("URL XGBoost", 0.50)
            verdict = "PHISHING" if prob >= tau else "SAFE"
            print(f"[URL XGB] {verdict} | Phishing Prob: {prob:.2%} | Threshold: {tau:.4f}")
        else:
            print("Invalid selection. Please choose 1-5.")
