"""Thin Streamlit SOC dashboard client calling the FastAPI phishing detection service."""

from __future__ import annotations

import html
import os
import sys
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import streamlit as st

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

def _get_setting(name: str, default: str) -> str:
    """Read config from env vars first, then Streamlit secrets (for Community Cloud)."""
    env_val = os.environ.get(name)
    if env_val:
        return env_val
    try:
        secret_val = st.secrets.get(name)
        if secret_val is not None:
            return str(secret_val)
    except Exception:
        pass
    return default


API_BASE_URL = _get_setting("API_BASE_URL", "http://localhost:8000").rstrip("/")
REQUEST_TIMEOUT = float(_get_setting("API_TIMEOUT_SECONDS", "30.0"))

LOGO_PATH = Path(__file__).resolve().parent / "assets" / "logo.png"
LOGO_URL = (
    "https://raw.githubusercontent.com/abidlaskar/"
    "ai-based-phishing-detection-system/main/src/phishing_detector/assets/logo.png"
)

st.set_page_config(
    page_title="Phishing Shield | Threat Detection",
    page_icon=LOGO_URL,
    layout="wide",
    initial_sidebar_state="expanded",
)

EMAIL_ENGINE_MAP = {
    "DistilBERT (ONNX INT8)": "bert",
    "Random Forest (TF-IDF)": "random_forest",
    "Logistic Regression": "logistic_regression",
}
URL_ENGINE_MAP = {
    "XGBoost (Char TF-IDF)": "xgboost",
    "Random Forest (Calibrated)": "random_forest",
    "Logistic Regression": "logistic_regression",
}

SAMPLE_PHISHING_EMAIL = (
    "Urgent Security Alert: Your corporate SSO account will be suspended within 24 hours "
    "due to unusual sign-in activity. Verify your password immediately at "
    "https://secure-login-verify.example.com/auth/reset to retain access."
)
SAMPLE_BENIGN_EMAIL = (
    "Hi team, thanks for joining Tuesday's sprint planning. I have updated the Q4 roadmap "
    "notes in Confluence and pushed the release checklist. Let me know before Friday if "
    "any dependencies need adjustment."
)
SAMPLE_PUNYCODE_EMAIL = (
    "Hello, your invoice #88412 is ready for review. Please confirm your billing details "
    "here before end of day: https://xn--pple-43d.com/billing/login"
)
SAMPLE_BORDERLINE_EMAIL = (
    "Dear team member, your password will expire in 6 hours due to IT policy. "
    "Update it immediately via the internal portal."
)
SAMPLE_PHISHING_URL = "http://192.168.1.45/account/verify/login?session=expire"
SAMPLE_BENIGN_URL = "https://docs.python.org/3/library/html.html"
SAMPLE_PUNYCODE_URL = "https://xn--pple-43d.com/login"

SOC_CSS = """
<style>
#MainMenu {visibility: hidden !important;}
footer {visibility: hidden !important;}
[data-testid="stDeployButton"],
[data-testid="stAppDeployButton"],
.stAppDeployButton,
[data-testid="stToolbarActions"],
[data-testid="stStatusWidget"] {
    display: none !important;
    visibility: hidden !important;
}
header[data-testid="stHeader"] {
    background: transparent !important;
    backdrop-filter: none !important;
    height: 2.8rem !important;
}
.stApp {
    background:
        radial-gradient(circle at 8% 18%, rgba(212, 214, 255, 0.55), transparent 42%),
        radial-gradient(circle at 92% 16%, rgba(186, 242, 255, 0.58), transparent 42%),
        radial-gradient(circle at 82% 88%, rgba(196, 245, 255, 0.45), transparent 44%),
        linear-gradient(125deg, #F4F5FF 0%, #F3F6FF 26%, #F0F8FF 52%, #EEFAFF 78%, #EDFCFF 100%) !important;
    color: #0F172A;
}
section[data-testid="stSidebar"] {
    background: rgba(255, 255, 255, 0.56) !important;
    backdrop-filter: blur(22px) saturate(160%);
    -webkit-backdrop-filter: blur(22px) saturate(160%);
    border-right: 1px solid rgba(148, 163, 184, 0.22);
    box-shadow: 4px 0 24px rgba(15, 23, 42, 0.04);
}
.block-container {
    padding-top: 3.4rem !important;
    padding-bottom: 2.5rem !important;
    padding-left: 2.2rem !important;
    padding-right: 2.2rem !important;
    max-width: 1420px;
}
.soc-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
    padding: 1.05rem 1.35rem;
    margin: 0 0 1.05rem 0;
    background: rgba(255, 255, 255, 0.64);
    backdrop-filter: blur(20px) saturate(160%);
    -webkit-backdrop-filter: blur(20px) saturate(160%);
    border: 1px solid rgba(255, 255, 255, 0.88);
    border-radius: 14px;
    box-shadow: 0 10px 30px rgba(15, 23, 42, 0.05), 0 0 0 1px rgba(148, 163, 184, 0.16), inset 0 1px 0 rgba(255, 255, 255, 0.95);
    overflow: visible;
}
.soc-title {
    font-size: 1.55rem;
    font-weight: 700;
    line-height: 1.25;
    color: #0F172A;
    letter-spacing: -0.02em;
    margin: 0;
    white-space: normal;
}
.soc-subtitle {
    font-size: 0.87rem;
    line-height: 1.4;
    color: #475569;
    margin: 0.25rem 0 0 0;
}
.soc-card {
    background: rgba(255, 255, 255, 0.62);
    backdrop-filter: blur(20px) saturate(160%);
    -webkit-backdrop-filter: blur(20px) saturate(160%);
    border: 1px solid rgba(255, 255, 255, 0.88);
    border-radius: 14px;
    padding: 1.2rem 1.3rem;
    margin-bottom: 0.8rem;
    box-shadow: 0 12px 32px rgba(15, 23, 42, 0.06), 0 0 0 1px rgba(148, 163, 184, 0.16), inset 0 1px 0 rgba(255, 255, 255, 0.95);
}
.soc-card-compact {
    background: rgba(255, 255, 255, 0.66);
    backdrop-filter: blur(18px) saturate(155%);
    -webkit-backdrop-filter: blur(18px) saturate(155%);
    border: 1px solid rgba(255, 255, 255, 0.9);
    border-radius: 12px;
    padding: 0.9rem 1rem;
    margin-bottom: 0.8rem;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05), 0 0 0 1px rgba(148, 163, 184, 0.15), inset 0 1px 0 rgba(255, 255, 255, 0.95);
}
.soc-card-empty {
    background: rgba(255, 255, 255, 0.44);
    backdrop-filter: blur(16px) saturate(150%);
    -webkit-backdrop-filter: blur(16px) saturate(150%);
    border: 1px dashed rgba(100, 116, 139, 0.34);
    border-radius: 14px;
    padding: 2.35rem 1.5rem;
    text-align: center;
    margin-top: 0.15rem;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, 0.8);
}
.soc-empty-title {
    font-size: 0.98rem;
    font-weight: 600;
    color: #1E293B;
    margin: 0 0 0.4rem 0;
}
.soc-empty-desc {
    font-size: 0.84rem;
    color: #475569;
    line-height: 1.5;
    margin: 0;
}
.soc-card-eyebrow {
    font-size: 0.7rem;
    font-weight: 600;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #64748B;
    margin: 0 0 0.55rem 0;
}
.soc-top-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 0.5rem;
}
.soc-pill {
    display: inline-block;
    padding: 0.22rem 0.65rem;
    border-radius: 999px;
    font-size: 0.71rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    line-height: 1.3;
    white-space: nowrap;
}
.soc-pill-critical {
    background: rgba(239, 68, 68, 0.11);
    border: 1px solid rgba(220, 38, 38, 0.34);
    color: #B91C1C;
}
.soc-pill-suspicious {
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(217, 119, 6, 0.36);
    color: #B45309;
}
.soc-pill-safe {
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(5, 150, 105, 0.34);
    color: #047857;
}
.soc-pill-neutral {
    background: rgba(100, 116, 139, 0.12);
    border: 1px solid rgba(100, 116, 139, 0.3);
    color: #334155;
}
.soc-risk-label {
    font-size: 0.78rem;
    color: #475569;
    font-weight: 500;
}
.soc-prob-row {
    display: flex;
    align-items: baseline;
    justify-content: space-between;
    gap: 0.75rem;
    margin-top: 0.75rem;
}
.soc-prob-value {
    font-size: 2.2rem;
    font-weight: 700;
    line-height: 1.05;
    font-variant-numeric: tabular-nums;
    letter-spacing: -0.02em;
}
.soc-prob-caption {
    font-size: 0.78rem;
    color: #475569;
}
.soc-risk-track {
    width: 100%;
    height: 8px;
    background: rgba(148, 163, 184, 0.22);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 999px;
    overflow: hidden;
    margin: 0.55rem 0 0.75rem 0;
}
.soc-risk-fill {
    height: 100%;
    border-radius: 999px;
}
.soc-meta {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.75rem;
    color: #475569;
    line-height: 1.55;
    word-break: break-word;
}
.soc-divider {
    border: none;
    border-top: 1px solid rgba(148, 163, 184, 0.25);
    margin: 0.85rem 0;
}
.soc-section-label {
    font-size: 0.73rem;
    font-weight: 600;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #64748B;
    margin: 0 0 0.45rem 0;
}
.soc-list {
    margin: 0;
    padding-left: 1.15rem;
    color: #1E293B;
    font-size: 0.85rem;
    line-height: 1.5;
}
.soc-list li {
    margin-bottom: 0.25rem;
}
.soc-subbox {
    background: rgba(248, 250, 252, 0.72);
    backdrop-filter: blur(10px);
    -webkit-backdrop-filter: blur(10px);
    border: 1px solid rgba(148, 163, 184, 0.24);
    border-radius: 10px;
    padding: 0.75rem 0.9rem;
    margin-bottom: 0.55rem;
}
.soc-url-text {
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.78rem;
    color: #0F172A;
    word-break: break-all;
    margin: 0 0 0.35rem 0;
}
.soc-badge {
    display: inline-block;
    padding: 0.15rem 0.52rem;
    margin: 0.22rem 0.28rem 0 0;
    border-radius: 999px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.7rem;
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(217, 119, 6, 0.36);
    color: #B45309;
}
.soc-badge-clean {
    display: inline-block;
    padding: 0.15rem 0.52rem;
    margin: 0.22rem 0.28rem 0 0;
    border-radius: 999px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.7rem;
    background: rgba(16, 185, 129, 0.12);
    border: 1px solid rgba(5, 150, 105, 0.32);
    color: #047857;
}
.soc-chip-row {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-top: 0.55rem;
}
.soc-chip {
    display: inline-block;
    padding: 0.2rem 0.58rem;
    border-radius: 7px;
    background: rgba(248, 250, 252, 0.85);
    border: 1px solid rgba(148, 163, 184, 0.28);
    font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
    font-size: 0.73rem;
    color: #334155;
}
.soc-kpi-label {
    font-size: 0.72rem;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #64748B;
    margin-bottom: 0.25rem;
}
.soc-kpi-val {
    font-size: 1.45rem;
    font-weight: 700;
    color: #0F172A;
    font-variant-numeric: tabular-nums;
    line-height: 1.15;
}
.soc-kpi-sub {
    font-size: 0.76rem;
    color: #475569;
    margin-top: 0.2rem;
}
.soc-sidebar-brand {
    font-size: 1.3rem;
    font-weight: 700;
    color: #0F172A;
    letter-spacing: -0.02em;
    line-height: 1.2;
    margin: 0;
}
.soc-sidebar-sub {
    font-size: 0.79rem;
    color: #475569;
    margin: 0.18rem 0 0.9rem 0;
}
div[data-testid="stTabs"] [data-baseweb="tab-list"] {
    gap: 1.25rem;
    border-bottom: 1px solid rgba(148, 163, 184, 0.28);
}
div[data-testid="stTabs"] button[role="tab"] {
    font-weight: 600;
    font-size: 0.9rem;
    padding: 0.6rem 0.2rem;
    white-space: nowrap;
    color: #475569;
}
div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
    color: #2563EB;
}
.stTextArea textarea,
.stTextInput input,
div[data-baseweb="select"] > div {
    background: rgba(255, 255, 255, 0.72) !important;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(148, 163, 184, 0.34) !important;
    border-radius: 10px !important;
    color: #0F172A !important;
}
.stTextArea textarea:focus,
.stTextInput input:focus,
div[data-baseweb="select"] > div:focus-within {
    border-color: rgba(37, 99, 235, 0.65) !important;
    box-shadow: 0 0 0 2px rgba(37, 99, 235, 0.16) !important;
}
div[data-testid="stExpander"] {
    background: rgba(255, 255, 255, 0.58) !important;
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(148, 163, 184, 0.24) !important;
    border-radius: 12px !important;
}
.stButton button[kind="secondary"] {
    background: rgba(255, 255, 255, 0.68) !important;
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid rgba(148, 163, 184, 0.32) !important;
    border-radius: 10px !important;
    color: #1E293B !important;
    white-space: nowrap !important;
    font-size: 0.84rem !important;
    font-weight: 500 !important;
    min-height: 2.35rem !important;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    transition: border-color 0.16s ease, background 0.16s ease;
}
.stButton button[kind="secondary"]:hover {
    border-color: rgba(37, 99, 235, 0.48) !important;
    background: rgba(239, 246, 255, 0.92) !important;
    color: #1D4ED8 !important;
}
.stButton button[kind="primary"] {
    background: linear-gradient(135deg, #2563EB 0%, #3B82F6 55%, #0EA5E9 100%) !important;
    border: 1px solid rgba(255, 255, 255, 0.4) !important;
    border-radius: 10px !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    letter-spacing: 0.01em;
    box-shadow: 0 8px 20px rgba(37, 99, 235, 0.26), inset 0 1px 0 rgba(255, 255, 255, 0.3);
    transition: box-shadow 0.16s ease, transform 0.12s ease;
}
.stButton button[kind="primary"]:hover {
    box-shadow: 0 10px 26px rgba(37, 99, 235, 0.36), inset 0 1px 0 rgba(255, 255, 255, 0.35);
}
</style>
"""

st.markdown(SOC_CSS, unsafe_allow_html=True)


def _esc(value: Any) -> str:
    """Escape any untrusted text before injecting into HTML."""
    return html.escape("" if value is None else str(value), quote=True)


def _set_input_value(key: str, value: str) -> None:
    """Callback to replace a widget's session_state text safely."""
    st.session_state[key] = value


def _clamp_pct(prob: float) -> float:
    return max(0.0, min(100.0, float(prob) * 100.0))


def _verdict_style(is_phishing: bool, risk_level: str, prob: float) -> tuple[str, str, str]:
    """Return (verdict_label, pill_tier, hex_color)."""
    risk_upper = (risk_level or "").upper()
    if is_phishing and ("CRITICAL" in risk_upper or "HIGH" in risk_upper or prob >= 0.75):
        return "PHISHING DETECTED", "critical", "#DC2626"
    if is_phishing or "SUSPICIOUS" in risk_upper or "MODERATE" in risk_upper:
        return "SUSPICIOUS", "suspicious", "#D97706"
    return "LEGITIMATE", "safe", "#059669"


def _render_html(parts: list[str]) -> None:
    """Join HTML fragments without leading indentation so Markdown never treats them as code."""
    st.markdown("".join(line.strip() for line in parts), unsafe_allow_html=True)


def _build_empty_card(title: str, description: str, eyebrow: str = "Threat Assessment") -> str:
    return (
        '<div class="soc-card-empty">'
        f'<div class="soc-card-eyebrow">{_esc(eyebrow)}</div>'
        f'<div class="soc-empty-title">{_esc(title)}</div>'
        f'<p class="soc-empty-desc">{_esc(description)}</p>'
        "</div>"
    )


def _build_list_html(title: str, items: list[str]) -> str:
    if not items:
        return ""
    lis = "".join(f"<li>{_esc(item)}</li>" for item in items)
    return (
        '<hr class="soc-divider">'
        f'<div class="soc-section-label">{_esc(title)}</div>'
        f'<ul class="soc-list">{lis}</ul>'
    )


def _build_flag_badges(flags: list[str]) -> str:
    if not flags:
        return '<span class="soc-badge-clean">no_flags</span>'
    return "".join(f'<span class="soc-badge">{_esc(flag)}</span>' for flag in flags)


def _build_risk_bar(prob: float, color: str) -> str:
    pct = _clamp_pct(prob)
    return (
        '<div class="soc-risk-track">'
        f'<div class="soc-risk-fill" style="width:{pct:.1f}%;background:{color};"></div>'
        "</div>"
    )


def _build_email_card_html(
    res: dict[str, Any],
    eyebrow: str = "Email Threat Assessment",
    compact_chips: bool = False,
) -> str:
    prob = float(res.get("phishing_prob", 0.0))
    threshold = float(res.get("threshold", 0.5))
    latency_ms = float(res.get("latency_ms", 0.0))
    risk_level = str(res.get("risk_level", ""))
    backend = str(res.get("backend", "unknown"))
    model_name = str(res.get("model_name", "unknown"))
    verdict, tier, color = _verdict_style(bool(res.get("is_phishing")), risk_level, prob)

    if compact_chips:
        meta_block = (
            '<div class="soc-chip-row">'
            f'<span class="soc-chip">Threshold: {threshold:.4f}</span>'
            f'<span class="soc-chip">Latency: {latency_ms:.1f} ms</span>'
            f'<span class="soc-chip">Backend: {_esc(backend)}</span>'
            "</div>"
        )
    else:
        meta_block = (
            '<div class="soc-meta">'
            f"Threshold: {threshold:.4f} &nbsp;&bull;&nbsp; "
            f"Latency: {latency_ms:.1f} ms &nbsp;&bull;&nbsp; "
            f"Backend: {_esc(backend)} &nbsp;&bull;&nbsp; "
            f"Model: {_esc(model_name)}"
            "</div>"
        )

    cues_html = _build_list_html("Detected Signals", res.get("cues") or [])
    return (
        '<div class="soc-card">'
        f'<div class="soc-card-eyebrow">{_esc(eyebrow)}</div>'
        '<div class="soc-top-row">'
        f'<span class="soc-pill soc-pill-{tier}">{_esc(verdict)}</span>'
        f'<span class="soc-risk-label">{_esc(risk_level)}</span>'
        "</div>"
        '<div class="soc-prob-row">'
        f'<span class="soc-prob-value" style="color:{color};">{prob:.2%}</span>'
        '<span class="soc-prob-caption">phishing probability</span>'
        "</div>"
        f"{_build_risk_bar(prob, color)}"
        f"{meta_block}"
        f"{cues_html}"
        "</div>"
    )


def _build_url_card_html(res: dict[str, Any]) -> str:
    prob = float(res.get("phishing_prob", 0.0))
    threshold = float(res.get("threshold", 0.5))
    latency_ms = float(res.get("latency_ms", 0.0))
    risk_level = str(res.get("risk_level", ""))
    backend = str(res.get("backend", "unknown"))
    model_name = str(res.get("model_name", "unknown"))
    target_url = str(res.get("url", ""))
    verdict, tier, color = _verdict_style(bool(res.get("is_phishing")), risk_level, prob)

    return (
        '<div class="soc-card">'
        '<div class="soc-card-eyebrow">URL Threat Assessment</div>'
        '<div class="soc-top-row">'
        f'<span class="soc-pill soc-pill-{tier}">{_esc(verdict)}</span>'
        f'<span class="soc-risk-label">{_esc(risk_level)}</span>'
        "</div>"
        '<div class="soc-prob-row">'
        f'<span class="soc-prob-value" style="color:{color};">{prob:.2%}</span>'
        '<span class="soc-prob-caption">phishing probability</span>'
        "</div>"
        f"{_build_risk_bar(prob, color)}"
        '<div class="soc-meta">'
        f"Threshold: {threshold:.4f} &nbsp;&bull;&nbsp; "
        f"Latency: {latency_ms:.1f} ms &nbsp;&bull;&nbsp; "
        f"Backend: {_esc(backend)} &nbsp;&bull;&nbsp; "
        f"Model: {_esc(model_name)}"
        "</div>"
        '<hr class="soc-divider">'
        '<div class="soc-section-label">Analyzed URL</div>'
        f'<div class="soc-url-text">{_esc(target_url)}</div>'
        "</div>"
    )


def _build_unified_card_html(res: dict[str, Any]) -> str:
    fused_prob = float(res.get("fused_probability", 0.0))
    latency_ms = float(res.get("latency_ms", 0.0))
    risk_level = str(res.get("risk_level", ""))
    fusion_mode = str(res.get("fusion_mode", "email_only"))
    email_res = res.get("email_result") or {}
    extracted_urls = res.get("extracted_urls") or []
    email_threshold = float(email_res.get("threshold", 0.5))
    email_backend = str(email_res.get("backend", "unknown"))
    verdict, tier, color = _verdict_style(bool(res.get("is_phishing")), risk_level, fused_prob)

    reasons_html = _build_list_html("Decision Reasons", res.get("reasons") or [])

    email_section = ""
    if email_res:
        e_prob = float(email_res.get("phishing_prob", 0.0))
        e_tau = float(email_res.get("threshold", 0.5))
        e_lat = float(email_res.get("latency_ms", 0.0))
        e_verdict, e_tier, e_color = _verdict_style(
            bool(email_res.get("is_phishing")),
            str(email_res.get("risk_level", "")),
            e_prob,
        )
        e_cues = email_res.get("cues") or []
        e_cues_html = (
            '<ul class="soc-list" style="margin-top:0.45rem;">'
            + "".join(f"<li>{_esc(cue)}</li>" for cue in e_cues)
            + "</ul>"
            if e_cues
            else ""
        )
        email_section = (
            '<hr class="soc-divider">'
            '<div class="soc-section-label">Email Breakdown</div>'
            '<div class="soc-subbox">'
            '<div class="soc-top-row">'
            f'<span class="soc-pill soc-pill-{e_tier}">{_esc(e_verdict)}</span>'
            f'<span class="soc-meta" style="color:{e_color};font-weight:700;">{e_prob:.2%}</span>'
            "</div>"
            f"{_build_risk_bar(e_prob, e_color)}"
            '<div class="soc-meta">'
            f"Threshold: {e_tau:.4f} &nbsp;&bull;&nbsp; "
            f"Latency: {e_lat:.1f} ms &nbsp;&bull;&nbsp; "
            f"Engine: {_esc(email_res.get('model_name', 'unknown'))} "
            f"({_esc(email_res.get('backend', 'unknown'))})"
            "</div>"
            f"{e_cues_html}"
            "</div>"
        )

    if extracted_urls:
        url_cards = []
        for item in extracted_urls:
            u_prob = float(item.get("phishing_prob", 0.0))
            u_tau = float(item.get("threshold", 0.5))
            u_verdict, u_tier, u_color = _verdict_style(
                bool(item.get("is_phishing")),
                str(item.get("risk_level", "")),
                u_prob,
            )
            url_cards.append(
                '<div class="soc-subbox">'
                f'<div class="soc-url-text">{_esc(item.get("url", ""))}</div>'
                '<div class="soc-top-row">'
                f'<span class="soc-pill soc-pill-{u_tier}">{_esc(u_verdict)}</span>'
                f'<span class="soc-meta" style="color:{u_color};font-weight:700;">{u_prob:.2%}</span>'
                "</div>"
                f"{_build_risk_bar(u_prob, u_color)}"
                '<div class="soc-meta">'
                f"Threshold: {u_tau:.4f} &nbsp;&bull;&nbsp; "
                f"Model: {_esc(item.get('model_name', 'unknown'))} "
                f"({_esc(item.get('backend', 'unknown'))})"
                "</div>"
                f'<div style="margin-top:0.2rem;">{_build_flag_badges(item.get("flags") or [])}</div>'
                "</div>"
            )
        urls_section = (
            '<hr class="soc-divider">'
            f'<div class="soc-section-label">Extracted URLs ({len(extracted_urls)})</div>'
            + "".join(url_cards)
        )
    else:
        urls_section = (
            '<hr class="soc-divider">'
            '<div class="soc-section-label">Extracted URLs (0)</div>'
            '<div class="soc-meta">No URLs found in the message body; scored in email_only mode.</div>'
        )

    return (
        '<div class="soc-card">'
        '<div class="soc-card-eyebrow">Unified Threat Assessment</div>'
        '<div class="soc-top-row">'
        f'<span class="soc-pill soc-pill-{tier}">{_esc(verdict)}</span>'
        f'<span class="soc-risk-label">{_esc(risk_level)}</span>'
        "</div>"
        '<div class="soc-prob-row">'
        f'<span class="soc-prob-value" style="color:{color};">{fused_prob:.2%}</span>'
        '<span class="soc-prob-caption">fused phishing probability</span>'
        "</div>"
        f"{_build_risk_bar(fused_prob, color)}"
        '<div class="soc-meta">'
        f"Threshold: {email_threshold:.4f} &nbsp;&bull;&nbsp; "
        f"Latency: {latency_ms:.1f} ms &nbsp;&bull;&nbsp; "
        f"Backend: {_esc(email_backend)} &nbsp;&bull;&nbsp; "
        f"Mode: {_esc(fusion_mode)}"
        "</div>"
        f"{reasons_html}"
        f"{email_section}"
        f"{urls_section}"
        "</div>"
    )


def api_get(path: str) -> dict[str, Any]:
    """Perform a GET request against the FastAPI backend."""
    with httpx.Client(base_url=API_BASE_URL, timeout=REQUEST_TIMEOUT) as client:
        response = client.get(path)
        response.raise_for_status()
        return response.json()


def api_post(path: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Perform a POST request against the FastAPI backend."""
    with httpx.Client(base_url=API_BASE_URL, timeout=REQUEST_TIMEOUT) as client:
        response = client.post(path, json=payload)
        response.raise_for_status()
        return response.json()


def fetch_health() -> dict[str, Any] | None:
    try:
        return api_get("/health")
    except httpx.HTTPError:
        return None


def _render_api_error(exc: Exception) -> None:
    if isinstance(exc, httpx.HTTPStatusError):
        st.error(f"API error ({exc.response.status_code}): {exc.response.text}")
    else:
        st.error(f"Could not reach API at `{API_BASE_URL}`: {exc}")


# Initialize widget and result defaults safely
st.session_state.setdefault("unified_email_text", "")
st.session_state.setdefault("email_analyzer_text", "")
st.session_state.setdefault("comp_email_text", SAMPLE_BORDERLINE_EMAIL)
st.session_state.setdefault("url_analyzer_input", "")
st.session_state.setdefault("last_unified_result", None)
st.session_state.setdefault("last_email_result", None)
st.session_state.setdefault("last_compare_result", None)
st.session_state.setdefault("last_url_result", None)

health_data = fetch_health()
thresholds = (health_data or {}).get("calibrated_thresholds", {})

with st.sidebar:
    _render_html(
        [
            '<div class="soc-sidebar-brand">Phishing Shield</div>',
            '<div class="soc-sidebar-sub">FastAPI + ONNX INT8</div>',
        ]
    )

    if health_data is None:
        status_pill = '<span class="soc-pill soc-pill-critical">API Offline</span>'
        backend_label = "unreachable"
        tau_label = "n/a"
    elif health_data.get("status") == "ok":
        status_pill = '<span class="soc-pill soc-pill-safe">API Online</span>'
        backend_label = str(health_data.get("bert_backend") or "unavailable")
        active_tau = health_data.get("bert_active_threshold")
        tau_label = f"{active_tau:.4f}" if isinstance(active_tau, (int, float)) else "n/a"
    else:
        status_pill = '<span class="soc-pill soc-pill-suspicious">API Degraded</span>'
        backend_label = str(health_data.get("bert_backend") or "unavailable")
        active_tau = health_data.get("bert_active_threshold")
        tau_label = f"{active_tau:.4f}" if isinstance(active_tau, (int, float)) else "n/a"

    _render_html(
        [
            '<div class="soc-card-compact">',
            '<div class="soc-top-row">',
            status_pill,
            f'<span class="soc-meta">&tau; = {_esc(tau_label)}</span>',
            "</div>",
            '<div class="soc-meta" style="margin-top:0.55rem;">'
            f"Backend: {_esc(backend_label)}<br>"
            f"Endpoint: {_esc(API_BASE_URL)}"
            "</div>",
            "</div>",
        ]
    )

    use_calibrated = st.toggle(
        "1% FPR Calibration",
        value=bool(thresholds),
        help="Applies validation-calibrated thresholds targeting <= 1% false positive rate.",
    )

    with st.expander("Calibrated Thresholds", expanded=False):
        if thresholds:
            rows = ["| Model | Threshold |", "| --- | ---: |"]
            for model_label, value in thresholds.items():
                formatted = f"{value:.4f}" if isinstance(value, (int, float)) else str(value)
                rows.append(f"| {model_label} | `{formatted}` |")
            st.markdown("\n".join(rows))
        else:
            st.caption("No calibrated thresholds returned by the API.")

_render_html(
    [
        '<div class="soc-header">',
        "<div>",
        '<div class="soc-title">Phishing Shield Threat Operations</div>',
        '<div class="soc-subtitle">'
        "Real-time email and URL triage backed by FastAPI, ONNX INT8 Transformer, and calibrated lexical models."
        "</div>",
        "</div>",
        "</div>",
    ]
)

tab_unified, tab_email, tab_compare, tab_url, tab_metrics = st.tabs(
    [
        "Unified Scanner",
        "Email Analyzer",
        "Model Comparison",
        "URL Analyzer",
        "Benchmarks & Audit",
    ]
)

with tab_unified:
    u_left, u_right = st.columns([1.15, 1], gap="large")
    with u_left:
        p1, p2, p3 = st.columns([1, 1, 1.15])
        p1.button(
            "Phishing",
            key="preset_unified_phish",
            use_container_width=True,
            on_click=_set_input_value,
            args=("unified_email_text", SAMPLE_PHISHING_EMAIL),
        )
        p2.button(
            "Benign",
            key="preset_unified_benign",
            use_container_width=True,
            on_click=_set_input_value,
            args=("unified_email_text", SAMPLE_BENIGN_EMAIL),
        )
        p3.button(
            "Punycode URL",
            key="preset_unified_punycode",
            use_container_width=True,
            on_click=_set_input_value,
            args=("unified_email_text", SAMPLE_PUNYCODE_EMAIL),
        )

        unified_email_text = st.text_area(
            "Email body (embedded URLs are automatically extracted and scored):",
            height=220,
            placeholder="Paste full email content including any links...",
            key="unified_email_text",
        )
        e_col1, e_col2 = st.columns(2)
        with e_col1:
            unified_email_engine_label = st.selectbox(
                "Email Engine",
                list(EMAIL_ENGINE_MAP.keys()),
                key="unified_email_engine",
            )
        with e_col2:
            unified_url_engine_label = st.selectbox(
                "URL Engine",
                list(URL_ENGINE_MAP.keys()),
                key="unified_url_engine",
            )

        if st.button("Run Unified Scan", type="primary", use_container_width=True, key="run_unified_scan"):
            if not unified_email_text.strip():
                st.warning("Please paste an email text to scan.")
            else:
                try:
                    st.session_state["last_unified_result"] = api_post(
                        "/v1/predict/unified",
                        {
                            "email_text": unified_email_text,
                            "model": EMAIL_ENGINE_MAP[unified_email_engine_label],
                            "url_model": URL_ENGINE_MAP[unified_url_engine_label],
                            "use_calibrated_threshold": use_calibrated,
                        },
                    )
                except Exception as exc:
                    _render_api_error(exc)

    with u_right:
        unified_res = st.session_state.get("last_unified_result")
        if unified_res:
            _render_html([_build_unified_card_html(unified_res)])
        else:
            _render_html(
                [
                    _build_empty_card(
                        "Awaiting Unified Scan",
                        "Paste an email or load a preset sample, then click Run Unified Scan to view fused risk scoring and extracted URL telemetry.",
                        eyebrow="Unified Threat Assessment",
                    )
                ]
            )

with tab_email:
    em_left, em_right = st.columns([1.15, 1], gap="large")
    with em_left:
        ep1, ep2, ep3 = st.columns([1, 1, 1.15])
        ep1.button(
            "Phishing",
            key="preset_email_phish",
            use_container_width=True,
            on_click=_set_input_value,
            args=("email_analyzer_text", SAMPLE_PHISHING_EMAIL),
        )
        ep2.button(
            "Benign",
            key="preset_email_benign",
            use_container_width=True,
            on_click=_set_input_value,
            args=("email_analyzer_text", SAMPLE_BENIGN_EMAIL),
        )
        ep3.button(
            "Punycode URL",
            key="preset_email_punycode",
            use_container_width=True,
            on_click=_set_input_value,
            args=("email_analyzer_text", SAMPLE_PUNYCODE_EMAIL),
        )

        email_text = st.text_area(
            "Email body or subject line:",
            height=220,
            placeholder="Dear customer, your account requires immediate verification...",
            key="email_analyzer_text",
        )
        email_engine_label = st.selectbox(
            "Detection Engine",
            list(EMAIL_ENGINE_MAP.keys()),
            key="email_analyzer_engine",
        )

        if st.button("Analyze Email", type="primary", use_container_width=True, key="run_email_scan"):
            if not email_text.strip():
                st.warning("Please paste an email text to analyze.")
            else:
                try:
                    st.session_state["last_email_result"] = api_post(
                        "/v1/predict/email",
                        {
                            "text": email_text,
                            "model": EMAIL_ENGINE_MAP[email_engine_label],
                            "use_calibrated_threshold": use_calibrated,
                        },
                    )
                except Exception as exc:
                    _render_api_error(exc)

    with em_right:
        email_res = st.session_state.get("last_email_result")
        if email_res:
            _render_html([_build_email_card_html(email_res)])
        else:
            _render_html(
                [
                    _build_empty_card(
                        "Awaiting Email Analysis",
                        "Provide an email body or choose a sample preset, then click Analyze Email to inspect probability, threshold, and triggered signals.",
                        eyebrow="Email Threat Assessment",
                    )
                ]
            )

with tab_compare:
    cp1, cp2, cp3, _ = st.columns([1, 1, 1.15, 2.2])
    cp1.button(
        "Phishing",
        key="preset_comp_phish",
        use_container_width=True,
        on_click=_set_input_value,
        args=("comp_email_text", SAMPLE_PHISHING_EMAIL),
    )
    cp2.button(
        "Benign",
        key="preset_comp_benign",
        use_container_width=True,
        on_click=_set_input_value,
        args=("comp_email_text", SAMPLE_BENIGN_EMAIL),
    )
    cp3.button(
        "Borderline",
        key="preset_comp_borderline",
        use_container_width=True,
        on_click=_set_input_value,
        args=("comp_email_text", SAMPLE_BORDERLINE_EMAIL),
    )

    comp_text = st.text_area(
        "Email text for side-by-side comparison:",
        height=145,
        key="comp_email_text",
    )

    if st.button("Compare Models", type="primary", key="run_compare_models"):
        if not comp_text.strip():
            st.warning("Please enter email text to compare.")
        else:
            comp_results: dict[str, dict[str, Any] | str] = {}
            for model_key in ("bert", "random_forest"):
                try:
                    comp_results[model_key] = api_post(
                        "/v1/predict/email",
                        {
                            "text": comp_text,
                            "model": model_key,
                            "use_calibrated_threshold": use_calibrated,
                        },
                    )
                except Exception as exc:
                    comp_results[model_key] = f"error:{exc}"
                    _render_api_error(exc)
            st.session_state["last_compare_result"] = comp_results

    c_left, c_right = st.columns(2, gap="large")
    stored_compare = st.session_state.get("last_compare_result")

    with c_left:
        bert_item = (stored_compare or {}).get("bert")
        if isinstance(bert_item, dict):
            _render_html(
                [
                    _build_email_card_html(
                        bert_item,
                        eyebrow="BERT Transformer",
                        compact_chips=True,
                    )
                ]
            )
        else:
            _render_html(
                [
                    _build_empty_card(
                        "BERT Transformer",
                        "Click Compare Models to evaluate with the transformer backend.",
                        eyebrow="Transformer Engine",
                    )
                ]
            )

    with c_right:
        rf_item = (stored_compare or {}).get("random_forest")
        if isinstance(rf_item, dict):
            _render_html(
                [
                    _build_email_card_html(
                        rf_item,
                        eyebrow="Random Forest",
                        compact_chips=True,
                    )
                ]
            )
        else:
            _render_html(
                [
                    _build_empty_card(
                        "Random Forest",
                        "Click Compare Models to evaluate with the TF-IDF + metadata baseline.",
                        eyebrow="Baseline Engine",
                    )
                ]
            )

with tab_url:
    ur_left, ur_right = st.columns([1.15, 1], gap="large")
    with ur_left:
        up1, up2, up3 = st.columns([1, 1, 1.15])
        up1.button(
            "Phishing",
            key="preset_url_phish",
            use_container_width=True,
            on_click=_set_input_value,
            args=("url_analyzer_input", SAMPLE_PHISHING_URL),
        )
        up2.button(
            "Benign",
            key="preset_url_benign",
            use_container_width=True,
            on_click=_set_input_value,
            args=("url_analyzer_input", SAMPLE_BENIGN_URL),
        )
        up3.button(
            "Punycode URL",
            key="preset_url_punycode",
            use_container_width=True,
            on_click=_set_input_value,
            args=("url_analyzer_input", SAMPLE_PUNYCODE_URL),
        )

        url_input = st.text_input(
            "URL to analyze:",
            placeholder="https://example.com/login",
            key="url_analyzer_input",
        )
        url_engine_label = st.selectbox(
            "URL Engine",
            list(URL_ENGINE_MAP.keys()),
            key="url_analyzer_engine",
        )

        if st.button("Analyze URL", type="primary", use_container_width=True, key="run_url_scan"):
            if not url_input.strip():
                st.warning("Please enter a URL.")
            else:
                try:
                    st.session_state["last_url_result"] = api_post(
                        "/v1/predict/url",
                        {
                            "url": url_input.strip(),
                            "model": URL_ENGINE_MAP[url_engine_label],
                            "use_calibrated_threshold": use_calibrated,
                        },
                    )
                except Exception as exc:
                    _render_api_error(exc)

    with ur_right:
        url_res = st.session_state.get("last_url_result")
        if url_res:
            _render_html([_build_url_card_html(url_res)])
            features = url_res.get("features") or {}
            if features:
                with st.expander("Lexical Feature Vector", expanded=False):
                    feat_df = pd.DataFrame(
                        [{"Feature": k, "Value": v} for k, v in features.items()]
                    )
                    st.dataframe(feat_df, use_container_width=True, hide_index=True)
        else:
            _render_html(
                [
                    _build_empty_card(
                        "Awaiting URL Analysis",
                        "Enter a URL or select a preset sample, then click Analyze URL to inspect risk score, threshold, and lexical features.",
                        eyebrow="URL Threat Assessment",
                    )
                ]
            )

with tab_metrics:
    try:
        reports_data = api_get("/v1/reports")
    except Exception as exc:
        reports_data = {}
        _render_api_error(exc)

    eval_records = reports_data.get("evaluation_results", [])
    st.subheader("Leak-Free Test Evaluation")
    if eval_records:
        eval_df = pd.DataFrame(eval_records)
        st.dataframe(eval_df, use_container_width=True, hide_index=True)
    else:
        st.info("No evaluation results available. Run `python scripts/run_pipeline.py` to generate metrics.")

    bert_bench = reports_data.get("bert_benchmark", {})
    if bert_bench and bert_bench.get("backends"):
        st.subheader("BERT Inference Benchmark (PyTorch vs ONNX)")
        summary = bert_bench.get("summary") or {}
        if summary:
            k1, k2, k3 = st.columns(3)
            kpi_specs = [
                (k1, "P50 Speedup", f"{summary.get('p50_speedup_x', 'n/a')}x", "ONNX INT8 vs PyTorch"),
                (
                    k2,
                    "Throughput Gain",
                    f"{summary.get('throughput_speedup_x', 'n/a')}x",
                    "Requests / sec",
                ),
                (
                    k3,
                    "Peak RAM Reduction",
                    f"{summary.get('ram_reduction_pct', 'n/a')}%",
                    "Process RSS savings",
                ),
            ]
            for col, label, val, sub in kpi_specs:
                with col:
                    _render_html(
                        [
                            '<div class="soc-card-compact">',
                            f'<div class="soc-kpi-label">{_esc(label)}</div>',
                            f'<div class="soc-kpi-val">{_esc(val)}</div>',
                            f'<div class="soc-kpi-sub">{_esc(sub)}</div>',
                            "</div>",
                        ]
                    )
        st.dataframe(pd.DataFrame(bert_bench["backends"]), use_container_width=True, hide_index=True)

    adv_data = reports_data.get("adversarial_eval") or reports_data.get("adversarial_results")
    if adv_data:
        st.subheader("Adversarial Obfuscation Robustness")
        if isinstance(adv_data, list):
            st.dataframe(pd.DataFrame(adv_data), use_container_width=True, hide_index=True)
        elif isinstance(adv_data, dict):
            if adv_data.get("results"):
                st.dataframe(pd.DataFrame(adv_data["results"]), use_container_width=True, hide_index=True)
            benign_section = adv_data.get("benign_fpr") or adv_data.get("benign_results")
            if isinstance(benign_section, dict) and benign_section.get("results"):
                st.caption("Benign False Positive Rate Under Perturbation")
                st.dataframe(
                    pd.DataFrame(benign_section["results"]),
                    use_container_width=True,
                    hide_index=True,
                )
            elif isinstance(benign_section, list):
                st.caption("Benign False Positive Rate Under Perturbation")
                st.dataframe(pd.DataFrame(benign_section), use_container_width=True, hide_index=True)

    benign_fpr_top = reports_data.get("benign_fpr")
    if benign_fpr_top:
        st.subheader("Benign False Positive Rate")
        if isinstance(benign_fpr_top, list):
            st.dataframe(pd.DataFrame(benign_fpr_top), use_container_width=True, hide_index=True)
        elif isinstance(benign_fpr_top, dict) and benign_fpr_top.get("results"):
            st.dataframe(pd.DataFrame(benign_fpr_top["results"]), use_container_width=True, hide_index=True)

    audit_data = reports_data.get("leakage_audit", {})
    if audit_data:
        st.subheader("Deduplication & Leakage Audit")
        email_audit = (audit_data.get("email") or {}).get("leakage_audit") or {}
        url_overlap = (audit_data.get("url") or {}).get("exact_overlap") or {}
        if email_audit or url_overlap:
            a1, a2 = st.columns(2)
            with a1:
                passed = email_audit.get("passed")
                badge_html = (
                    '<span class="soc-pill soc-pill-safe">PASSED</span>'
                    if passed is True
                    else (
                        '<span class="soc-pill soc-pill-critical">FAILED</span>'
                        if passed is False
                        else '<span class="soc-pill soc-pill-neutral">UNKNOWN</span>'
                    )
                )
                exact_ov = email_audit.get("exact_overlap") or {}
                fuzzy_ov = email_audit.get("near_duplicate_overlap") or {}
                _render_html(
                    [
                        '<div class="soc-card-compact">',
                        '<div class="soc-top-row">',
                        '<div class="soc-card-eyebrow" style="margin:0;">Email Split Integrity</div>',
                        badge_html,
                        "</div>",
                        '<div class="soc-meta" style="margin-top:0.55rem;">'
                        f"Exact overlap — T/V: {_esc(exact_ov.get('train_val', 0))}, "
                        f"T/Te: {_esc(exact_ov.get('train_test', 0))}, "
                        f"V/Te: {_esc(exact_ov.get('val_test', 0))}<br>"
                        f"Near-dup overlap — T/V: {_esc(fuzzy_ov.get('train_val', 0))}, "
                        f"T/Te: {_esc(fuzzy_ov.get('train_test', 0))}, "
                        f"V/Te: {_esc(fuzzy_ov.get('val_test', 0))}"
                        "</div>",
                        "</div>",
                    ]
                )
            with a2:
                url_clean = bool(url_overlap) and all(v == 0 for v in url_overlap.values())
                u_badge = (
                    '<span class="soc-pill soc-pill-safe">ZERO OVERLAP</span>'
                    if url_clean
                    else '<span class="soc-pill soc-pill-neutral">INSPECT</span>'
                )
                _render_html(
                    [
                        '<div class="soc-card-compact">',
                        '<div class="soc-top-row">',
                        '<div class="soc-card-eyebrow" style="margin:0;">URL Split Integrity</div>',
                        u_badge,
                        "</div>",
                        '<div class="soc-meta" style="margin-top:0.55rem;">'
                        f"Exact overlap — T/V: {_esc(url_overlap.get('train_val', 0))}, "
                        f"T/Te: {_esc(url_overlap.get('train_test', 0))}, "
                        f"V/Te: {_esc(url_overlap.get('val_test', 0))}"
                        "</div>",
                        "</div>",
                    ]
                )
        with st.expander("View Full Leakage Audit JSON", expanded=False):
            st.json(audit_data)
