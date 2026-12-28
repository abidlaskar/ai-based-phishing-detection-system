"""Fine-tune BERT on the leak-free deduplicated train/val email splits."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from phishing_detector.models.train_bert import build_arg_parser, train_bert

if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    train_bert(args)
