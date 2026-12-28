"""Export fine-tuned/pretrained BERT model to ONNX FP32 and INT8 dynamic quantization."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishing_detector.config import load_config
from phishing_detector.models.onnx_bert import export_bert_to_onnx


def main() -> int:
    parser = argparse.ArgumentParser(description="Export BERT phishing model to ONNX + INT8")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--no-quantize", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = args.output_dir or str(cfg.paths.bert_onnx_dir)
    info = export_bert_to_onnx(
        model_path_or_name=args.model_name,
        local_dir=cfg.paths.bert_local_dir,
        output_dir=output_dir,
        max_length=args.max_length,
        quantize_int8=not args.no_quantize,
    )
    print(json.dumps(info, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
