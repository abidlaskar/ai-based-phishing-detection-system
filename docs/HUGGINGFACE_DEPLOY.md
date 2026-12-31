# Deploy to Hugging Face Spaces (Docker SDK)

This repository keeps FastAPI and Streamlit strictly decoupled even inside a single free Hugging Face Docker Space (`2 vCPU / 16 GB RAM`):
- `scripts/start_hf_space.py` downloads model artifacts from Hugging Face Hub on startup (when `HF_ARTIFACTS_REPO_ID` is set), launches FastAPI on `127.0.0.1:8000`, waits for `/health`, and starts the thin Streamlit UI on `0.0.0.0:7860`.
- `docker-compose.yml` is unaffected because both Compose services override `command:` explicitly.

---

## Step 1: Log in to Hugging Face

Create a **Write** access token at https://huggingface.co/settings/tokens and run:

```powershell
hf auth login
```

*(or `huggingface-cli login`).*

---

## Step 2: Upload Model Artifacts to a Hugging Face Model Repo

Upload `artifacts/` (keeps binaries out of Git while serving them at Space startup):

```powershell
python scripts/hub_sync.py upload --repo-id <your-hf-username>/phishing-detector-artifacts
```

*(If you want a **private** model repo, keep your token ready for Step 4.)*

---

## Step 3: Create a Docker Space

1. Go to https://huggingface.co/new-space
2. Choose:
   - **Name:** `phishing-shield` (or your choice)
   - **SDK:** **Docker** → **Blank**
   - **Hardware:** **CPU basic · 2 vCPU · 16 GB** (free)
   - **Visibility:** Public (shareable link!)

---

## Step 4: Configure Space Variables & Push Code

In your Space's **Settings → Variables and secrets**:
- Add **Variable**: `HF_ARTIFACTS_REPO_ID` = `<your-hf-username>/phishing-detector-artifacts`
- Add **Variable**: `PREFER_ONNX` = `true`
- Add **Variable**: `LOAD_BERT_ON_STARTUP` = `true`
- *(Only if your model repo is private)* Add **Secret**: `HF_TOKEN` = `<your-hf-read-token>`

Then push this repo to the Space remote (replace `<your-hf-username>` and `<space-name>`):

```powershell
git remote add hf https://huggingface.co/spaces/<your-hf-username>/<space-name>
git push hf main
```

In your Space's `README.md`, prepend this YAML frontmatter so Hugging Face routes traffic to port `7860`:

```yaml
---
title: Phishing Shield
emoji: "🛡️"
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
---
```

Once the Space builds (~5–10 minutes on first build), your permanent shareable URL will be:

```text
https://<your-hf-username>-<space-name>.hf.space
```
