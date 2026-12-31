# 100% Free Deployment Guide (Render + Streamlit Community Cloud)

Because Hugging Face Spaces now requires a paid PRO plan for Docker compute, this repo is pre-configured for a **100% free** split deployment (matching its decoupled FastAPI + thin UI architecture):

- **Model Storage (Free):** Hugging Face **Model** repo (`abidlaskar/phishing-detector-artifacts`)
- **FastAPI Backend (Free, 512 MB RAM):** Render (`Dockerfile.render` + `render.yaml`, excludes `torch`/`transformers`/`streamlit` so ONNX INT8 stays well under 512 MB)
- **Streamlit UI (Free):** Streamlit Community Cloud (`src/phishing_detector/app.py` + slim `src/phishing_detector/requirements.txt`)

---

## Step 1: Upload Production Artifacts (~203 MB, Free)

```powershell
hf auth login
python scripts/hub_sync.py upload --repo-id abidlaskar/phishing-detector-artifacts --prod-only
```

---

## Step 2: Push Deployment Files to GitHub

```powershell
git add Dockerfile Dockerfile.render render.yaml requirements-api.txt src/phishing_detector/requirements.txt scripts/hub_sync.py scripts/start_render_api.py scripts/start_hf_space.py docs/
git commit -m "Add 100% free Render API + Streamlit Cloud deployment configs"
git push origin main
```

---

## Step 3: Deploy FastAPI on Render (Free)

1. Go to https://dashboard.render.com → **New** → **Blueprint** (or **Web Service**).
2. Connect your GitHub repo (`abidlaskar/ai-based-phishing-detection-system`).
3. Render automatically reads `render.yaml`:
   - Uses `Dockerfile.render` (slim ONNX INT8 + XGBoost CPU, no PyTorch).
   - Sets `HF_ARTIFACTS_REPO_ID=abidlaskar/phishing-detector-artifacts`, `PREFER_ONNX=true`, `LOAD_BERT_ON_STARTUP=true`.
   - *(Only if your HF model repo is private)* Paste your HF read token into `HF_TOKEN`.
4. Deploy and copy your live API URL, e.g. `https://phishing-shield-api.onrender.com`.
5. Verify: open `https://phishing-shield-api.onrender.com/health` (first wake after 15 min idle takes ~50–60s).

---

## Step 4: Deploy Streamlit UI on Streamlit Community Cloud (Free)

1. Go to https://share.streamlit.io → **Create app** → **Yup, I have an app**.
2. Choose:
   - **Repository:** `abidlaskar/ai-based-phishing-detection-system`
   - **Branch:** `main`
   - **Main file path:** `src/phishing_detector/app.py`
   *(Streamlit Cloud automatically uses `src/phishing_detector/requirements.txt` — only `streamlit`, `httpx`, and `pandas` — and picks up `.streamlit/config.toml` from the repo root for your frosted light glass theme.)*
3. Click **Advanced settings** → **Secrets** (or Environment variables) and add:
   ```toml
   API_BASE_URL = "https://phishing-shield-api.onrender.com"
   API_TIMEOUT_SECONDS = "60"
   ```
   *(Notice `60` seconds gives Render's free tier enough time to wake from sleep!)*
4. Click **Deploy!** — you'll get a permanent shareable `https://<your-app>.streamlit.app` link!
