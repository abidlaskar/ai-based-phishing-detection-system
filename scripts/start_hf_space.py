"""Single-container launcher for Hugging Face Spaces (FastAPI loopback + Streamlit on 7860).

Downloads model artifacts from Hugging Face Hub on cold start when
``HF_ARTIFACTS_REPO_ID`` is configured and local artifacts are missing.
"""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REQUIRED_LOCAL_ARTIFACTS = (
    Path("artifacts/calibrated_thresholds.json"),
    Path("artifacts/bert_onnx/model_quantized.onnx"),
    Path("artifacts/url_feature_pipeline.joblib"),
    Path("artifacts/xgb_url.joblib"),
)


def _ensure_artifacts() -> None:
    repo_id = os.environ.get("HF_ARTIFACTS_REPO_ID", "").strip()
    if all(path.exists() for path in REQUIRED_LOCAL_ARTIFACTS):
        print("[hf-start] All required artifacts present locally.", flush=True)
        return
    if not repo_id:
        missing = [str(p) for p in REQUIRED_LOCAL_ARTIFACTS if not p.exists()]
        print(
            f"[hf-start] Warning: missing local artifacts {missing} and HF_ARTIFACTS_REPO_ID "
            "is not set. Starting anyway (predictions requiring missing models will return 503).",
            flush=True,
        )
        return

    from huggingface_hub import snapshot_download

    token = os.environ.get("HF_TOKEN") or None
    local_dir = Path("artifacts")
    local_dir.mkdir(parents=True, exist_ok=True)
    print(f"[hf-start] Downloading artifacts from '{repo_id}' -> '{local_dir}'...", flush=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        local_dir=str(local_dir),
        token=token,
    )
    print("[hf-start] Artifact download complete.", flush=True)


def _wait_for_api(url: str, api_proc: subprocess.Popen[bytes], timeout_s: float = 90.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if api_proc.poll() is not None:
            raise RuntimeError(
                f"FastAPI process exited unexpectedly with code {api_proc.returncode}."
            )
        try:
            with urllib.request.urlopen(url, timeout=2) as resp:
                if resp.status == 200:
                    print(f"[hf-start] FastAPI healthy at {url}.", flush=True)
                    return
        except (urllib.error.URLError, TimeoutError, OSError):
            time.sleep(0.5)
    raise TimeoutError(f"FastAPI did not become healthy at {url} within {timeout_s:.0f}s.")


def _terminate_proc(proc: subprocess.Popen[bytes] | None) -> None:
    if proc is None or proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)


def main() -> int:
    _ensure_artifacts()

    api_port = os.environ.get("INTERNAL_API_PORT", "8000")
    ui_port = os.environ.get("PORT", os.environ.get("HF_SPACE_PORT", "7860"))
    api_base_url = f"http://127.0.0.1:{api_port}"

    child_env = os.environ.copy()
    child_env.setdefault("PYTHONUNBUFFERED", "1")
    child_env["API_BASE_URL"] = api_base_url

    api_proc: subprocess.Popen[bytes] | None = None
    ui_proc: subprocess.Popen[bytes] | None = None
    stopping = False

    def _handle_signal(signum: int, _frame: object) -> None:
        nonlocal stopping
        stopping = True
        print(f"[hf-start] Received signal {signum}; shutting down...", flush=True)
        _terminate_proc(ui_proc)
        _terminate_proc(api_proc)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    try:
        api_cmd = [
            sys.executable,
            "-m",
            "uvicorn",
            "phishing_detector.api:app",
            "--app-dir",
            "src",
            "--host",
            "127.0.0.1",
            "--port",
            str(api_port),
        ]
        print(f"[hf-start] Starting FastAPI on 127.0.0.1:{api_port}...", flush=True)
        api_proc = subprocess.Popen(api_cmd, env=child_env)
        _wait_for_api(f"{api_base_url}/health", api_proc)

        ui_cmd = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "src/phishing_detector/app.py",
            "--server.address=0.0.0.0",
            f"--server.port={ui_port}",
            "--server.headless=true",
            "--server.enableCORS=false",
            "--server.enableXsrfProtection=false",
        ]
        print(f"[hf-start] Starting Streamlit UI on 0.0.0.0:{ui_port}...", flush=True)
        ui_proc = subprocess.Popen(ui_cmd, env=child_env)

        while not stopping:
            if api_proc.poll() is not None:
                print(
                    f"[hf-start] FastAPI exited with code {api_proc.returncode}; stopping UI.",
                    flush=True,
                )
                return api_proc.returncode or 1
            if ui_proc.poll() is not None:
                print(
                    f"[hf-start] Streamlit exited with code {ui_proc.returncode}; stopping API.",
                    flush=True,
                )
                return ui_proc.returncode or 1
            time.sleep(1.0)
        return 0
    finally:
        _terminate_proc(ui_proc)
        _terminate_proc(api_proc)


if __name__ == "__main__":
    raise SystemExit(main())
