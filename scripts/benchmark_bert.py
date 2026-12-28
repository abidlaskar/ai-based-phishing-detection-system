"""Run isolated latency, throughput, RAM, and accuracy benchmark for PyTorch vs ONNX INT8."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishing_detector.models.benchmark import main

if __name__ == "__main__":
    raise SystemExit(main())
