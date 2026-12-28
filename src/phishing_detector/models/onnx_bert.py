"""ONNX Runtime export, INT8 dynamic quantization, and inference for BERT phishing classifier."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from phishing_detector.models.common import (
    DEFAULT_LOCAL_BERT_DIR,
    DEFAULT_PRETRAINED_MODEL,
    build_email_prediction_result,
    empty_email_prediction_result,
    probs_to_phishing_score,
    softmax_np,
)

DEFAULT_ONNX_BERT_DIR = Path("artifacts/bert_onnx")
FP32_ONNX_FILENAME = "model.onnx"
INT8_ONNX_FILENAME = "model_quantized.onnx"


def resolve_source_model(
    model_path_or_name: str | None = None,
    local_dir: str | Path = DEFAULT_LOCAL_BERT_DIR,
) -> str:
    """Resolve the HuggingFace model ID or local fine-tuned checkpoint directory."""
    if model_path_or_name is not None:
        return model_path_or_name
    local_path = Path(local_dir)
    if (local_path / "config.json").exists():
        return str(local_path)
    return DEFAULT_PRETRAINED_MODEL


def export_bert_to_onnx(
    model_path_or_name: str | None = None,
    local_dir: str | Path = DEFAULT_LOCAL_BERT_DIR,
    output_dir: str | Path = DEFAULT_ONNX_BERT_DIR,
    max_length: int = 256,
    opset_version: int | None = None,
    quantize_int8: bool = True,
) -> dict[str, Any]:
    """Export a HuggingFace sequence classification model to ONNX FP32 and optional INT8."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    source = resolve_source_model(model_path_or_name=model_path_or_name, local_dir=local_dir)
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(source)
    model = AutoModelForSequenceClassification.from_pretrained(source)
    model.eval()
    model.cpu()

    tokenizer.save_pretrained(out_path)
    model.config.save_pretrained(out_path)

    dummy = tokenizer(
        "Sample email verification request for ONNX export.",
        return_tensors="pt",
        truncation=True,
        max_length=min(max_length, 64),
        padding="max_length",
    )

    forward_params = getattr(model.forward.__code__, "co_varnames", ())
    export_inputs: dict[str, torch.Tensor] = {
        "input_ids": dummy["input_ids"],
        "attention_mask": dummy["attention_mask"],
    }
    if "token_type_ids" in dummy and "token_type_ids" in forward_params:
        export_inputs["token_type_ids"] = dummy["token_type_ids"]

    input_names = list(export_inputs.keys())
    batch_dim = torch.export.Dim("batch_size", min=1, max=256)
    seq_dim = torch.export.Dim("sequence", min=2, max=512)
    dynamic_shapes = {name: {0: batch_dim, 1: seq_dim} for name in input_names}

    fp32_path = out_path / FP32_ONNX_FILENAME
    export_kwargs: dict[str, Any] = {
        "f": str(fp32_path),
        "input_names": input_names,
        "output_names": ["logits"],
        "dynamic_shapes": dynamic_shapes,
        "dynamo": True,
    }
    if opset_version is not None:
        export_kwargs["opset_version"] = opset_version

    torch.onnx.export(model, args=(), kwargs=export_inputs, **export_kwargs)

    # Inline external weights if PyTorch saved a companion .data file so quantize_dynamic works cleanly.
    data_sidecar = Path(f"{fp32_path}.data")
    if data_sidecar.exists():
        import onnx

        proto = onnx.load(str(fp32_path), load_external_data=True)
        onnx.save_model(proto, str(fp32_path), save_as_external_data=False)
        data_sidecar.unlink(missing_ok=True)

    result: dict[str, Any] = {
        "source_model": source,
        "output_dir": str(out_path),
        "fp32_path": str(fp32_path),
        "fp32_size_mb": round(fp32_path.stat().st_size / (1024 * 1024), 2),
        "int8_path": None,
        "int8_size_mb": None,
    }

    if quantize_int8:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        int8_path = out_path / INT8_ONNX_FILENAME
        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(int8_path),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )
        result["int8_path"] = str(int8_path)
        result["int8_size_mb"] = round(int8_path.stat().st_size / (1024 * 1024), 2)

    return result


class _FastTokenizerAdapter:
    """Torch-free wrapper around HuggingFace `tokenizers.Tokenizer` matching AutoTokenizer output."""

    def __init__(self, tokenizer_json: Path, config_json: Path | None = None) -> None:
        from tokenizers import Tokenizer

        self._tok = Tokenizer.from_file(str(tokenizer_json))
        pad_id = 0
        pad_token = "[PAD]"
        if config_json is not None and config_json.exists():
            with config_json.open("r", encoding="utf-8") as f:
                cfg = json.load(f)
            if isinstance(cfg.get("pad_token_id"), int):
                pad_id = cfg["pad_token_id"]
        id_to_tok = self._tok.id_to_token(pad_id)
        if id_to_tok:
            pad_token = id_to_tok
        self._pad_id = pad_id
        self._pad_token = pad_token

    def __call__(
        self,
        texts: list[str],
        return_tensors: str = "np",
        truncation: bool = True,
        padding: bool = True,
        max_length: int = 256,
    ) -> dict[str, np.ndarray]:
        if truncation:
            self._tok.enable_truncation(max_length=max_length)
        else:
            self._tok.no_truncation()
        if padding:
            self._tok.enable_padding(pad_id=self._pad_id, pad_token=self._pad_token)
        else:
            self._tok.no_padding()

        encodings = self._tok.encode_batch(texts)
        result: dict[str, np.ndarray] = {
            "input_ids": np.asarray([e.ids for e in encodings], dtype=np.int64),
            "attention_mask": np.asarray([e.attention_mask for e in encodings], dtype=np.int64),
        }
        if encodings and encodings[0].type_ids:
            result["token_type_ids"] = np.asarray(
                [e.type_ids for e in encodings], dtype=np.int64
            )
        return result


class OnnxBertPhishingDetector:
    """ONNX Runtime inference wrapper for FP32 or INT8-quantized BERT phishing models."""

    def __init__(
        self,
        onnx_dir: str | Path = DEFAULT_ONNX_BERT_DIR,
        model_filename: str | None = None,
        use_quantized: bool = True,
        threshold: float = 0.50,
        num_threads: int | None = None,
        session: Any = None,
        tokenizer: Any = None,
    ) -> None:
        self.onnx_dir = Path(onnx_dir)
        self.threshold = float(threshold)

        if session is not None and tokenizer is not None:
            self.session = session
            self.tokenizer = tokenizer
            self.model_path = self.onnx_dir / (model_filename or INT8_ONNX_FILENAME)
            self.backend = "onnx_int8" if use_quantized else "onnx_fp32"
            self.model_name = str(self.model_path)
        else:
            import onnxruntime as ort

            model_path = self._resolve_onnx_model_path(model_filename, use_quantized)
            self.model_path = model_path
            self.backend = (
                "onnx_int8" if "quantized" in model_path.name else "onnx_fp32"
            )
            self.model_name = str(model_path)

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if num_threads is not None and num_threads > 0:
                opts.intra_op_num_threads = num_threads
                opts.inter_op_num_threads = 1

            self.session = ort.InferenceSession(
                str(model_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )
            tok_json = self.onnx_dir / "tokenizer.json"
            if tok_json.exists():
                self.tokenizer = _FastTokenizerAdapter(
                    tok_json, config_json=self.onnx_dir / "config.json"
                )
            else:
                from transformers import AutoTokenizer

                self.tokenizer = AutoTokenizer.from_pretrained(str(self.onnx_dir))

        self.input_names = [inp.name for inp in self.session.get_inputs()]
        self.output_names = [out.name for out in self.session.get_outputs()]

    def _resolve_onnx_model_path(
        self, model_filename: str | None, use_quantized: bool
    ) -> Path:
        if model_filename is not None:
            candidate = self.onnx_dir / model_filename
            if not candidate.exists():
                raise FileNotFoundError(f"ONNX model not found at '{candidate}'.")
            return candidate

        int8_candidate = self.onnx_dir / INT8_ONNX_FILENAME
        fp32_candidate = self.onnx_dir / FP32_ONNX_FILENAME
        if use_quantized and int8_candidate.exists():
            return int8_candidate
        if fp32_candidate.exists():
            return fp32_candidate
        raise FileNotFoundError(
            f"No ONNX model found in '{self.onnx_dir}'. Run `python scripts/export_onnx.py` first."
        )

    def _prepare_feeds(
        self, texts: list[str], max_length: int
    ) -> dict[str, np.ndarray]:
        encoded = self.tokenizer(
            texts,
            return_tensors="np",
            truncation=True,
            padding=True,
            max_length=max_length,
        )
        feeds: dict[str, np.ndarray] = {}
        for name in self.input_names:
            if name in encoded:
                feeds[name] = encoded[name].astype(np.int64, copy=False)
        return feeds

    def predict(
        self,
        text: str,
        max_length: int = 256,
        threshold: float | None = None,
    ) -> dict[str, Any]:
        """Predict phishing probability and risk metadata for a single email via ONNX Runtime."""
        eff_threshold = self.threshold if threshold is None else float(threshold)
        if not text or not str(text).strip():
            return empty_email_prediction_result(
                eff_threshold, self.model_name, backend=self.backend
            )

        text_str = str(text)
        feeds = self._prepare_feeds([text_str], max_length=max_length)
        logits = self.session.run(self.output_names, feeds)[0]
        probs = softmax_np(np.asarray(logits, dtype=np.float64))[0]
        phishing_prob = probs_to_phishing_score(probs)

        return build_email_prediction_result(
            text_str=text_str,
            phishing_prob=phishing_prob,
            eff_threshold=eff_threshold,
            model_name=self.model_name,
            backend=self.backend,
        )

    def predict_proba(
        self,
        texts: Iterable[str],
        batch_size: int = 32,
        max_length: int = 256,
    ) -> np.ndarray:
        """Return array of phishing probabilities for a sequence of email texts."""
        text_list = ["" if t is None else str(t) for t in texts]
        all_probs: list[float] = []

        for i in range(0, len(text_list), batch_size):
            batch_texts = text_list[i : i + batch_size]
            feeds = self._prepare_feeds(batch_texts, max_length=max_length)
            logits = self.session.run(self.output_names, feeds)[0]
            probs_batch = softmax_np(np.asarray(logits, dtype=np.float64))
            for row in probs_batch:
                all_probs.append(probs_to_phishing_score(row))

        return np.asarray(all_probs, dtype=np.float64)

    def predict_batch(
        self,
        texts: Iterable[str],
        batch_size: int = 32,
        max_length: int = 256,
        threshold: float | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return binary predictions and phishing probabilities for a batch of emails."""
        eff_threshold = self.threshold if threshold is None else float(threshold)
        probs = self.predict_proba(texts, batch_size=batch_size, max_length=max_length)
        preds = (probs >= eff_threshold).astype(int)
        return preds, probs
