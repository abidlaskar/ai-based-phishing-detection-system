"""Startup entrypoint for Render (free 512 MB Docker tier): fetch prod artifacts, launch FastAPI."""

from __future__ import annotations

import os
import sys
from pathlib import Path

REQUIRED_ARTIFACTS = (
    Path("artifacts/calibrated_thresholds.json"),
    Path("artifacts/bert_onnx/model_quantized.onnx"),
    Path("artifacts/url_feature_pipeline.joblib"),
    Path("artifacts/xgb_url.joblib"),
)


def _ensure_artifacts() -> None:
    if all(path.exists() for path in REQUIRED_ARTIFACTS):
        print("[render-api] All required artifacts present locally.", flush=True)
        return

    repo_id = os.environ.get("HF_ARTIFACTS_REPO_ID", "").strip()
    if not repo_id:
        missing = [str(p) for p in REQUIRED_ARTIFACTS if not p.exists()]
        print(
            f"[render-api] Warning: missing {missing} and HF_ARTIFACTS_REPO_ID is not set.",
            flush=True,
        )
        return

    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN") or None
    local_dir = Path("artifacts")
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[render-api] Downloading prod artifacts from '{repo_id}'...", flush=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=str(local_dir),
        token=token,
        ignore_patterns=["bert_phishing/**", "bert_onnx/model.onnx"],
    )
    print("[render-api] Artifact download complete.", flush=True)


def main() -> int:
    _ensure_artifacts()
    port = os.environ.get("PORT", "8000")
    cmd = [
        sys.executable,
        "-m",
        "uvicorn",
        "phishing_detector.api:app",
        "--app-dir",
        "src",
        "--host",
        "0.0.0.0",
        "--port",
        str(port),
    ]
    os.execv(sys.executable, cmd)


if __name__ == "__main__":
    raise SystemExit(main())
