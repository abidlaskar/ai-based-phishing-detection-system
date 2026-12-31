# AI-Based Phishing Detection System

A modular, leak-free Python package and production FastAPI microservice for phishing email and URL detection using TF-IDF/lexical baselines, XGBoost, and ONNX INT8-quantized DistilBERT inference, evaluated with production-grade **Recall @ Fixed False Positive Rate (FPR)** metrics.

---

## Live Demo (100% Free Cloud Stack)

| Component | Platform | Live Link |
|---|---|---|
| **Web Dashboard (Thin UI)** | Streamlit Community Cloud | [abid-phishing-shield.streamlit.app](https://abid-phishing-shield.streamlit.app) *(or default [app link](https://ai-based-phishing-detection-system-p3dhqdeqkurgpybhugkcmd.streamlit.app/))* |
| **Inference API (FastAPI)** | Render Free Docker | [phishing-shield-api-0yfd.onrender.com](https://phishing-shield-api-0yfd.onrender.com) · [Swagger `/docs`](https://phishing-shield-api-0yfd.onrender.com/docs) · [`/health`](https://phishing-shield-api-0yfd.onrender.com/health) |
| **Model Artifacts (ONNX INT8 + XGBoost)** | Hugging Face Hub | [abidlaskar/phishing-detector-artifacts](https://huggingface.co/abidlaskar/phishing-detector-artifacts) |

> *Note: Render's free tier spins down after 15 minutes of inactivity, so the first request after idle takes ~50–60 seconds to wake up.*

---

## Architecture Overview

- **Production Inference API (`src/phishing_detector/api.py` + `inference.py` + `schemas.py` + `logging_utils.py`):**
  FastAPI service with strict Pydantic v2 schema validation, backend-strict calibrated thresholds, and privacy-safe structured JSON prediction logging to `stdout` (zero raw email text, URLs, or PII):
  - `GET /health` — service status, active BERT backend (`onnx_int8`, `onnx_fp32`, or `pytorch`), active calibrated threshold (`bert_threshold_key` / `bert_active_threshold`), loaded models, and calibrated thresholds
  - `POST /v1/predict/email` — email phishing classification across INT8 ONNX Transformer (`bert`), PyTorch (`bert_pytorch`), or TF-IDF baselines (`random_forest`, `logistic_regression`, `naive_bayes`)
  - `POST /v1/predict/url` — char n-gram TF-IDF + lexical URL phishing classification (`xgboost` default, `random_forest`, `logistic_regression`)
  - `POST /v1/predict/unified` — unified Email + URL fusion endpoint (extracts up to 10 unique URLs, strips trailing punctuation, runs punycode/IP/subdomain/length checks, and fuses `0.65 * email_prob + 0.35 * max_url_prob` with escalation if either signal flags phishing)
  - `GET /v1/reports` — evaluation metrics, leakage audit, and ONNX benchmark results
- **Thin Streamlit Dashboard (`src/phishing_detector/app.py`):**
  Pure HTTP client calling the FastAPI service (`API_BASE_URL` via env or `st.secrets`) with a frosted light glassmorphism UI, custom favicon (`src/phishing_detector/assets/logo.png`), and zero direct model or ML library imports.
- **ONNX Runtime + INT8 Quantization (`src/phishing_detector/models/onnx_bert.py`):**
  Exports the Transformer classifier to ONNX FP32 and applies INT8 dynamic quantization (`MatMul`/`Gemm`), serving tokenization through Rust-backed `tokenizers` without loading PyTorch into the API worker process.
- **Deployment, Containerization & CI/CD (`Dockerfile`, `Dockerfile.render`, `render.yaml`, `docker-compose.yml`, `.github/workflows/ci.yml`):**
  Multi-stage slim Docker builds (`appuser`), two-service local Docker Compose stack (`api` + `ui` with health checks), free cloud split deployment (`docs/FREE_DEPLOY.md`), and GitHub Actions running `ruff` linting and `pytest` on every push.

---

## BERT Optimization: PyTorch FP32 vs. ONNX Runtime INT8

To eliminate the latency and memory overhead of synchronous PyTorch serving on CPU gateways, a clean `distilbert-base-uncased` classifier was trained from scratch on our leak-free `email_train.csv` / `email_val.csv` splits (`artifacts/bert_phishing/`, CUDA AMP on NVIDIA GeForce RTX 2050: 3 epochs, `max_length=256`, `batch_size=16`, best Epoch 2 Val Acc `98.70%`, Val F1 `0.9811`, Val ROC-AUC `0.9987`, Val Recall @ 1% FPR `98.23%`), then exported to ONNX and dynamically quantized to INT8 (`scripts/export_onnx.py` + `scripts/benchmark_bert.py`).

### Benchmark Methodology
- **Hardware / Mode:** Synchronous single-request CPU inference (`batch_size=1`, `max_length=256`) over `100` real held-out test emails from `data/processed/email_test.csv` after `10` warmup requests.
- **Memory Isolation:** Each backend was measured in a fresh isolated subprocess (`psutil.Process().memory_info().rss`) so PyTorch runtime libraries do not inflate ONNX Runtime memory measurements.
- **Quality Verification:** Accuracy, ROC-AUC, and Recall @ 1% FPR evaluated on `500` held-out test emails from `data/processed/email_test.csv`.

### Before vs. After Quantization Results

| Backend | Model Size | Cold Load Time | p50 Latency | p95 Latency | Throughput | Peak RSS RAM | Eval Acc (@0.5) | ROC-AUC | Recall @ 1% FPR |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| PyTorch (FP32) | Local checkpoint (~255 MB) | 15.921 s | 56.03 ms | 92.12 ms | 16.76 req/sec | 1002.2 MB | 98.80% | 0.999018 | 98.86% |
| ONNX Runtime (FP32) | 256.12 MB | 0.832 s | 50.57 ms | 88.46 ms | 18.41 req/sec | 377.0 MB | 98.80% | 0.999018 | 98.86% |
| **ONNX Runtime (INT8)** | **132.85 MB** | **0.634 s** | **27.91 ms** | **56.42 ms** | **30.58 req/sec** | **255.2 MB** | **98.80%** | **0.998983** | **98.30%** |

**Key Gains (PyTorch FP32 -> ONNX Runtime INT8):**
- **2.01x faster** p50 latency (`56.03 ms` -> `27.91 ms`) and **1.63x faster** p95 latency (`92.12 ms` -> `56.42 ms`)
- **1.82x higher** single-request throughput (`16.76` -> `30.58 req/sec`)
- **74.5% lower** peak RAM (`1002.2 MB` -> `255.2 MB`) and **25.1x faster** model cold start (`15.921 s` -> `0.634 s`)
- **48.1% smaller** ONNX artifact (`256.12 MB` -> `132.85 MB`) with **identical Eval Accuracy (`98.80%`)**

Reproduce locally:
```bash
python scripts/export_onnx.py
python scripts/benchmark_bert.py --num-requests 100 --warmup 10 --max-length 256 --eval-samples 500
```

---

## Leakage Audit & Split Rebuild Summary

An audit of the original pipeline revealed four sources of evaluation leakage:
1. **Exact & Near-Duplicate Emails Across Splits:** `Phishing_Email.csv` (18,634 non-null rows) contained 541 empty/short (`<10` chars) entries, 585 exact normalized duplicates, and 1,157 near-duplicates across 679 fuzzy clusters (MinHash LSH + Jaccard $\ge 0.80$). Under the original naive split, **7.73%** (288 / 3,727) of test emails were exact normalized duplicates of training emails.
2. **Corpus-Wide TF-IDF Fitting:** The original `feature.py` fit `TfidfVectorizer` on the entire dataset before `train_test_split`.
3. **URL Duplicates & Label Conflicts:** `phishing_site_urls.csv` (549,346 rows) contained 42,236 normalized duplicates and 3 conflicting-label URLs.
4. **Subset-Only BERT Evaluation & Threshold Blindness:** BERT was previously evaluated on 500 samples at a fixed `0.50` threshold without reporting FPR or calibrating for production false-positive budgets.

### Rebuild Methodology
- **Deduplication (`src/phishing_detector/deduplication.py`):** Drops `<10`-char emails, removes exact normalized duplicates (dropping conflicting labels), and merges near-duplicate clusters via MinHash LSH (`64` permutations, `16x4` bands, verified Jaccard $\ge 0.80$) keeping one canonical representative per cluster (`18,634 -> 16,351` unique emails).
- **Split Strategy (`src/phishing_detector/preprocessing.py`):** Automatically uses chronological time-based splitting if a timestamp column is present; `Phishing_Email.csv` and `phishing_site_urls.csv` have no timestamp columns, so a stratified `70% / 15% / 15%` (`train / val / test`) split is applied after deduplication.
- **Zero-Leakage Verification (`reports/leakage_audit.json`):** Post-split audit confirms `0` exact and `0` near-duplicate overlaps across `train`, `val`, and `test`.
- **Train-Only Feature Fitting (`src/phishing_detector/features.py`):** `EmailFeaturePipeline` fits `TfidfVectorizer` strictly on `email_train.csv`; `UrlFeaturePipeline` fits char n-gram TF-IDF (`char_wb`, `(3, 5)`) + 26 lexical/structural features strictly on `url_train.csv`.
- **FPR-Calibrated Evaluation (`src/phishing_detector/evaluation.py`):** Thresholds targeting `<= 1.0%` FPR are calibrated on `val` and evaluated out-of-sample on `test`, alongside ROC-curve `Recall @ 1% / 0.5% / 0.1% FPR`.

---

## Leak-Free Benchmark Results

Evaluated on the full held-out leak-free test splits (`2,453` deduplicated emails; `7,500` deduplicated URLs):

| Domain | Model | Accuracy | Precision | Recall (@0.5) | FPR (@0.5) | Recall @ 1% FPR | Recall @ 0.5% FPR | Recall @ 0.1% FPR | Val-Calibrated Test Recall (Test FPR) | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| Email | Naive Bayes | 78.84% | 63.64% | 90.19% | 27.13% | 51.30% | 33.57% | 2.01% | 37.23% (0.68% FPR) | 0.9097 |
| Email | Logistic Regression | 97.47% | 97.00% | 95.63% | 1.56% | 93.62% | 83.45% | 42.32% | 93.26% (0.93% FPR) | 0.9957 |
| Email | Random Forest | 97.11% | 96.30% | 95.27% | 1.93% | 89.24% | 84.99% | 58.75% | 88.53% (0.93% FPR) | 0.9951 |
| Email | **DistilBERT PyTorch (Clean)** | **98.78%** | **98.46%** | **97.99%** | **0.81%** | **98.46%** | **96.10%** | **80.14%** | **97.99% (0.81% FPR)** | **0.9991** |
| Email | DistilBERT ONNX INT8 (Clean) | 98.65% | 98.68% | 97.40% | 0.68% | 98.35% | 96.34% | 75.06% | 97.52% (0.75% FPR) | 0.9989 |
| URL | URL Logistic Regression | 93.96% | 94.69% | 93.15% | 5.23% | 82.56% | 77.23% | 59.95% | 79.04% (0.64% FPR) | 0.9848 |
| URL | URL Random Forest (Calibrated) | 92.79% | 93.78% | 91.65% | 6.08% | 76.19% | 70.11% | 53.92% | 75.33% (0.93% FPR) | 0.9805 |
| URL | **URL XGBoost (Default)** | **95.16%** | **96.16%** | **94.08%** | **3.76%** | **87.47%** | **80.99%** | **65.60%** | **85.76% (0.75% FPR)** | **0.9892** |

> All models above are trained strictly on our deduplicated, zero-leakage `train` splits: `DistilBERT` (`distilbert-base-uncased`) is fine-tuned cleanly from scratch via `scripts/train_bert.py` (with `ONNX INT8` served by default in production), and the URL classifiers use `UrlFeaturePipeline` (char 3–5 TF-IDF + 26 lexical/structural features) with CUDA-accelerated `XGBoost` (`device="cpu"` portable export) and sigmoid-calibrated `Random Forest` to eliminate discrete tree-vote collapse at low FPRs.

---

## Adversarial Obfuscation Benchmark

To test how well our email phishing detectors resist simple text-level evasion, `src/phishing_detector/adversarial.py` implements five deterministic, URL-preserving mutators (`https?://\S+|www\.\S+` segments remain verbatim, local `random.Random(seed)` per call):

- `character_swaps` — swaps two adjacent interior characters (`prob=0.20`) in alphabetic words of length `>= 5` (first/last characters kept intact)
- `leetspeak` — substitutes up to `2` characters (`a->@`, `e->3`, `i->1`, `o->0`, `s->$`, `prob=0.25`) in alphabetic words of length `>= 4`
- `zero_width_unicode` — inserts `\u200b` at the midpoint (`prob=0.25`) of alphabetic words of length `>= 4`
- `synonym_substitution` — single-pass case-insensitive word-boundary replacement across 20 phishing trigger terms (e.g., `password -> credentials`, `verify -> confirm`, `urgent -> time-sensitive`, `click -> visit`) without double-replacing chained entries
- `combined_evasion` — layers `synonym_substitution`, `character_swaps` (`prob=0.10`), and `leetspeak` (`prob=0.10`)

Evaluated via `scripts/adversarial_eval.py` on `500` deterministically sampled phishing emails (`label == 1`, `random_state=42`, out of `846` phishing rows in `data/processed/email_test.csv`) using the strict calibrated thresholds from `artifacts/calibrated_thresholds.json` (no `0.50` fallback; missing file or keys fail loudly). Reports are saved to `reports/adversarial_eval.csv` and `reports/adversarial_eval.json` (including 2 before/after diff-centered snippets per tactic).

| Model | Tactic | Threshold | Clean Recall (%) | Attacked Recall (%) | Recall Drop (pp) | Mean Prob Drop |
|---|---|---:|---:|---:|---:|---:|
| BERT Transformer (ONNX INT8) | `character_swaps` | 0.4645 | 98.00 | 99.20 | -1.20 | -0.0158 |
| BERT Transformer (ONNX INT8) | `leetspeak` | 0.4645 | 98.00 | 99.00 | -1.00 | -0.0136 |
| BERT Transformer (ONNX INT8) | `zero_width_unicode` | 0.4645 | 98.00 | 98.00 | 0.00 | 0.0000 |
| BERT Transformer (ONNX INT8) | `synonym_substitution` | 0.4645 | 98.00 | 97.40 | 0.60 | 0.0041 |
| BERT Transformer (ONNX INT8) | `combined_evasion` | 0.4645 | 98.00 | 99.00 | -1.00 | -0.0137 |
| Logistic Regression | `character_swaps` | 0.5951 | 93.40 | 91.40 | 2.00 | 0.0147 |
| Logistic Regression | `leetspeak` | 0.5951 | 93.40 | 90.40 | 3.00 | 0.0274 |
| Logistic Regression | `zero_width_unicode` | 0.5951 | 93.40 | 93.00 | 0.40 | 0.0002 |
| Logistic Regression | `synonym_substitution` | 0.5951 | 93.40 | 92.20 | 1.20 | 0.0113 |
| Logistic Regression | `combined_evasion` | 0.5951 | 93.40 | 89.60 | 3.80 | 0.0344 |
| Random Forest | `character_swaps` | 0.6300 | 89.80 | 89.20 | 0.60 | 0.0166 |
| Random Forest | `leetspeak` | 0.6300 | 89.80 | 88.60 | 1.20 | 0.0240 |
| Random Forest | `zero_width_unicode` | 0.6300 | 89.80 | 89.60 | 0.20 | 0.0020 |
| Random Forest | `synonym_substitution` | 0.6300 | 89.80 | 87.00 | 2.80 | 0.0218 |
| Random Forest | `combined_evasion` | 0.6300 | 89.80 | 83.40 | 6.40 | 0.0435 |

### Benign Email Noise Check (FPR)

To verify whether DistilBERT's apparent recall gains under character corruption were genuine robustness or a bias toward noisy/fragmented subwords, the same three models were evaluated at their exact same calibrated thresholds on `500` deterministically sampled legitimate emails (`label == 0`, `random_state=42`, out of `1,607` legitimate rows in `data/processed/email_test.csv`) saved under `benign_noise_fpr` in `reports/adversarial_eval.json`:

| Model | Tactic | Threshold | Clean FPR (%) | Attacked FPR (%) | FPR Increase (pp) |
|---|---|---:|---:|---:|---:|
| BERT Transformer (ONNX INT8) | `character_swaps` | 0.4645 | 0.40 | 2.20 | 1.80 |
| BERT Transformer (ONNX INT8) | `leetspeak` | 0.4645 | 0.40 | 5.20 | 4.80 |
| Logistic Regression | `character_swaps` | 0.5951 | 1.20 | 1.60 | 0.40 |
| Logistic Regression | `leetspeak` | 0.5951 | 1.20 | 1.40 | 0.20 |
| Random Forest | `character_swaps` | 0.6300 | 0.60 | 2.20 | 1.60 |
| Random Forest | `leetspeak` | 0.6300 | 0.60 | 1.60 | 1.00 |

### Interpretation & Caveats
- **Where DistilBERT degrades on phishing recall:** `synonym_substitution` is the **only** tactic that lowers DistilBERT ONNX INT8 recall (`98.00% -> 97.40%`, `+0.60 pp`, mean probability drop `+0.0041`) because synonym replacements remain natural English words rather than spelling/encoding anomalies. Even on that tactic, DistilBERT still leads both TF-IDF baselines in absolute recall (`97.40%` vs `92.20%` LR and `87.00%` RF).
- **TF-IDF baselines degrade consistently:** Word-level TF-IDF models break when tokens are perturbed: Logistic Regression drops `3.00 pp` on `leetspeak` and `3.80 pp` on `combined_evasion`, while Random Forest drops `2.80 pp` on `synonym_substitution` and `6.40 pp` on `combined_evasion` (`89.80% -> 83.40%`).
- **Why `zero_width_unicode` has almost no effect:** `artifacts/bert_onnx/tokenizer.json` uses `BertNormalizer` with `"clean_text": true`, which strips `\u200b` before WordPiece tokenization (`0.00 pp` / `0.0000` drop). `clean_text_tfidf` similarly strips `\u200b` via `[^a-z\s]`, so the tiny LR/RF shifts (`0.0002` / `0.0020`) come from raw-text metadata features (`len(raw)` and uppercase ratio).
- **Confirmed FPR inflation under noise (why BERT recall *rose*):** The negative recall drops on `character_swaps` (`-1.20 pp`), `leetspeak` (`-1.00 pp`), and `combined_evasion` (`-1.00 pp`) are explained by WordPiece subword fragmentation acting as an anomaly trigger that pushes **all** noisy emails toward phishing. On legitimate emails, DistilBERT ONNX INT8 FPR jumps **5.5x** on `character_swaps` (`0.40% -> 2.20%`, `+1.80 pp`) and **13x** on `leetspeak` (`0.40% -> 5.20%`, `+4.80 pp`), far exceeding Logistic Regression's mild shifts (`+0.40 pp` / `+0.20 pp`) and Random Forest's (`+1.60 pp` / `+1.00 pp`).

### Known Limitations
- **Benign-noise FPR inflation mitigation:** Fixing DistilBERT's elevated false-positive rate on noisy legitimate emails requires noise-augmented fine-tuning on legitimate emails (injecting typos and symbol noise into `label == 0` training samples) or a pre-tokenization normalization layer.

Reproduce locally:
```bash
python scripts/adversarial_eval.py
```

---

## Package Structure

```text
├── .github/workflows/
│   └── ci.yml                            # GitHub Actions CI (ruff + pytest on every push)
├── .streamlit/
│   └── config.toml                       # Light frosted glassmorphism Streamlit theme
├── configs/
│   └── default.yaml                      # Pipeline, MinHash, split, ONNX, and evaluation config
├── docs/
│   ├── FREE_DEPLOY.md                    # 100% free Render + Streamlit Cloud + HF Hub guide
│   └── HUGGINGFACE_DEPLOY.md             # Optional single-container HF Docker Space guide
├── scripts/
│   ├── run_pipeline.py                   # End-to-end dedup, train, calibrate, evaluate
│   ├── train_bert.py                     # Fine-tune BERT on leak-free train/val splits
│   ├── export_onnx.py                    # Export BERT to ONNX FP32 & INT8 dynamic quantization
│   ├── benchmark_bert.py                 # Isolated PyTorch vs ONNX FP32 vs INT8 benchmark
│   ├── adversarial_eval.py               # Deterministic adversarial obfuscation benchmark
│   ├── start_render_api.py               # Render startup: fetch prod artifacts & run FastAPI
│   ├── start_hf_space.py                 # Single-container HF Space launcher
│   ├── predict_cli.py                    # Interactive CLI using calibrated thresholds
│   └── hub_sync.py                       # Upload/download artifacts via HF Hub (--prod-only, IPv4)
├── src/phishing_detector/
│   ├── api.py                            # FastAPI serving layer (/health, /v1/predict/*, /v1/reports)
│   ├── schemas.py                        # Pydantic v2 request/response validation schemas
│   ├── inference.py                      # Decoupled InferenceService managing ONNX, fusion & baselines
│   ├── logging_utils.py                  # Privacy-safe structured JSON prediction logger
│   ├── app.py                            # Thin Streamlit UI client calling FastAPI over HTTP
│   ├── requirements.txt                  # Slim UI-only deps for Streamlit Community Cloud
│   ├── assets/logo.png                   # Custom Phishing Shield browser favicon
│   ├── config.py                         # Typed YAML config loader
│   ├── deduplication.py                  # Exact + MinHash LSH dedup & leakage audit
│   ├── preprocessing.py                  # Cleaning, time-based/stratified split builder
│   ├── features.py                       # Train-only TF-IDF + email/URL lexical features
│   ├── evaluation.py                     # Recall @ fixed FPR & val-calibrated thresholds
│   ├── adversarial.py                    # Deterministic URL-preserving text evasion tactics
│   ├── pipeline.py                       # CLI pipeline entrypoint
│   ├── cli.py                            # Interactive prediction CLI
│   └── models/
│       ├── baselines.py                  # NB, scaled LR, calibrated RF, and CUDA-enabled XGBoost training
│       ├── common.py                     # Torch-free cue extraction & response formatting
│       ├── bert_classifier.py            # PyTorch Transformer inference wrapper
│       ├── onnx_bert.py                  # ONNX FP32/INT8 export & torch-free inference wrapper
│       ├── benchmark.py                  # Isolated subprocess latency/RAM/accuracy benchmark
│       └── train_bert.py                 # Transformer fine-tuning loop
├── tests/
│   ├── test_adversarial.py               # Adversarial mutator, URL preservation & threshold tests
│   ├── test_api_and_inference.py         # FastAPI schema validation, mock inference, ONNX tests
│   ├── test_preprocessing.py             # Preprocessing, label mapping, metadata/URL feature tests
│   ├── test_deduplication_and_splits.py  # Dedup, leakage audit, time/stratified tests
│   └── test_features_and_evaluation.py   # Train-only TF-IDF & Recall@FPR tests
├── reports/                              # Generated audit JSON, benchmark CSV/JSON & ROC plot
├── Dockerfile                            # Multi-stage slim non-root Docker build
├── Dockerfile.render                     # Ultra-slim API-only image for Render free tier (512 MB)
├── render.yaml                           # Render Blueprint configuration
├── docker-compose.yml                    # Production API + thin Streamlit UI stack
├── .dockerignore                         # Excludes raw CSVs, data/, and caches from image context
├── pyproject.toml                        # Pinned dependencies, ruff, and pytest configuration
├── requirements-api.txt                  # API-only dependencies (no torch/transformers/streamlit)
└── requirements.txt                      # Full training + serving pinned dependencies
```

---

## How to Run

### 1. Install Dependencies & Package
```bash
pip install -r requirements.txt
pip install -e . --no-deps --no-build-isolation
```

### 2. Run the Leak-Free Training Pipeline & Export ONNX INT8
```bash
python scripts/run_pipeline.py
python scripts/export_onnx.py
```

### 3. Run FastAPI Service + Thin Streamlit Client Locally
```bash
# Terminal 1: Production FastAPI inference server
uvicorn phishing_detector.api:app --app-dir src --host 0.0.0.0 --port 8000

# Terminal 2: Thin Streamlit UI client
API_BASE_URL=http://localhost:8000 streamlit run src/phishing_detector/app.py
```

### 4. Run with Docker Compose (API + UI)
```bash
docker compose up --build -d
# FastAPI docs: http://localhost:8000/docs
# Streamlit UI: http://localhost:8501

# Tear down when finished
docker compose down
```

### 5. Run Linter & Unit Tests
```bash
ruff check src tests scripts
python -m pytest -v
```

### 6. Sync Model Binaries Without Committing Raw `.pkl` / `.onnx` Files to Git
Model binaries are saved to `artifacts/` (gitignored). Use **Git LFS** (`.gitattributes` preconfigured), **DVC**, or **Hugging Face Hub**:
```bash
# Upload production serving artifacts only (~203 MB, skips unused FP32 checkpoints)
python scripts/hub_sync.py upload --repo-id abidlaskar/phishing-detector-artifacts --prod-only
python scripts/hub_sync.py download --repo-id abidlaskar/phishing-detector-artifacts
```

See [docs/FREE_DEPLOY.md](docs/FREE_DEPLOY.md) for the full Render + Streamlit Community Cloud deployment walkthrough.
