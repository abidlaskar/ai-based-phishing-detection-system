"""Configuration loader for phishing_detector."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_CONFIG_PATH = Path("configs/default.yaml")


@dataclass
class PathsConfig:
    raw_email_csv: Path = Path("Phishing_Email.csv")
    raw_url_csv: Path = Path("phishing_site_urls.csv")
    processed_dir: Path = Path("data/processed")
    artifacts_dir: Path = Path("artifacts")
    reports_dir: Path = Path("reports")
    bert_local_dir: Path = Path("artifacts/bert_phishing")
    bert_onnx_dir: Path = Path("artifacts/bert_onnx")


@dataclass
class DataConfig:
    min_email_chars: int = 10
    url_max_samples: int = 50000
    timestamp_columns: list[str] = field(
        default_factory=lambda: ["timestamp", "date", "sent_at", "created_at", "Date"]
    )


@dataclass
class DedupConfig:
    enable_exact: bool = True
    enable_fuzzy_minhash: bool = True
    shingle_word_k: int = 3
    shingle_char_k: int = 5
    num_perm: int = 64
    lsh_bands: int = 16
    lsh_rows: int = 4
    jaccard_threshold: float = 0.80
    drop_conflicting_labels: bool = True


@dataclass
class SplitConfig:
    train_ratio: float = 0.70
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    random_state: int = 42
    prefer_time_based: bool = True


@dataclass
class FeaturesConfig:
    tfidf_max_features: int = 5000
    tfidf_ngram_min: int = 1
    tfidf_ngram_max: int = 2
    tfidf_stop_words: str | None = "english"


@dataclass
class EvaluationConfig:
    target_fprs: list[float] = field(default_factory=lambda: [0.01, 0.005, 0.001])
    calibration_target_fpr: float = 0.01
    bert_model_name: str = "cybersectony/phishing-email-detection-distilbert_v2.4.1"
    bert_eval_max_samples: int = 0
    bert_batch_size: int = 32
    bert_max_length: int = 256


@dataclass
class PipelineConfig:
    paths: PathsConfig = field(default_factory=PathsConfig)
    data: DataConfig = field(default_factory=DataConfig)
    deduplication: DedupConfig = field(default_factory=DedupConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    features: FeaturesConfig = field(default_factory=FeaturesConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)


def _merge_dataclass(cls: type, data: dict[str, Any] | None):
    if not data:
        return cls()
    kwargs = {}
    for field_name, field_obj in cls.__dataclass_fields__.items():
        if field_name in data:
            val = data[field_name]
            if field_obj.type == "Path" or (isinstance(field_obj.default, Path)):
                val = Path(val)
            kwargs[field_name] = val
    return cls(**kwargs)


def load_config(config_path: str | Path | None = None) -> PipelineConfig:
    """Load YAML configuration into typed dataclasses."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    if not path.exists():
        return PipelineConfig()

    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}

    return PipelineConfig(
        paths=_merge_dataclass(PathsConfig, raw.get("paths")),
        data=_merge_dataclass(DataConfig, raw.get("data")),
        deduplication=_merge_dataclass(DedupConfig, raw.get("deduplication")),
        split=_merge_dataclass(SplitConfig, raw.get("split")),
        features=_merge_dataclass(FeaturesConfig, raw.get("features")),
        evaluation=_merge_dataclass(EvaluationConfig, raw.get("evaluation")),
    )
