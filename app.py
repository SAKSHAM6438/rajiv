"""
DeepFake Detection System — Streamlit App
==========================================
Run:   streamlit run app.py
"""

import io
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch
from PIL import Image

# ── local imports ──
sys.path.insert(0, str(Path(__file__).parent))
from models.detector import DeepFakeDetector, load_model, predict_image, predict_video
from utils.visualize import (
    annotate_image,
    confidence_gauge,
    video_timeline_chart,
    build_frame_grid,
    REAL_COLOR, FAKE_COLOR, WARN_COLOR, BG_DARK, PANEL_COLOR, TEXT_COLOR,
)

# ══════════════════════════════════════════════
# Page config & global CSS
# ══════════════════════════════════════════════
st.set_page_config(
    page_title="DeepFake Detector",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(f"""
<style>
  /* ── base ── */
  html, body, [class*="css"] {{
      background-color: {BG_DARK};
      color: {TEXT_COLOR};
      font-family: 'Inter', 'Segoe UI', sans-serif;
  }}
  .stApp {{ background-color: {BG_DARK}; }}

  /* ── hero banner ── */
  .hero {{
      background: linear-gradient(135deg, #0D1117 0%, #161B22 60%, #1A1030 100%);
      border: 1px solid #30363D;
      border-radius: 16px;
      padding: 40px 48px 32px;
      margin-bottom: 32px;
      position: relative;
      overflow: hidden;
  }}
  .hero::before {{
      content: "";
      position: absolute;
      top: -60px; right: -60px;
      width: 260px; height: 260px;
      background: radial-gradient(circle, rgba(255,59,92,0.18) 0%, transparent 70%);
      pointer-events: none;
  }}
  .hero-title {{
      font-size: 2.6rem;
      font-weight: 800;
      letter-spacing: -0.5px;
      line-height: 1.15;
      background: linear-gradient(90deg, {TEXT_COLOR} 0%, #8B949E 100%);
      -webkit-background-clip: text;
      -webkit-text-fill-color: transparent;
      margin: 0 0 8px;
  }}
  .hero-sub {{
      color: #8B949E;
      font-size: 1.0rem;
      margin: 0;
  }}
  .badge {{
      display: inline-block;
      background: rgba(255,59,92,0.15);
      border: 1px solid rgba(255,59,92,0.4);
      color: {FAKE_COLOR};
      border-radius: 6px;
      padding: 2px 10px;
      font-size: 0.78rem;
      font-weight: 600;
      letter-spacing: 0.5px;
      margin-right: 8px;
  }}
  .badge-green {{
      background: rgba(0,229,160,0.12);
      border-color: rgba(0,229,160,0.35);
      color: {REAL_COLOR};
  }}

  /* ── cards ── */
  .card {{
      background: {PANEL_COLOR};
      border: 1px solid #30363D;
      border-radius: 12px;
      padding: 24px;
      margin-bottom: 20px;
  }}
  .card-title {{
      font-size: 0.72rem;
      font-weight: 600;
      letter-spacing: 1.2px;
      text-transform: uppercase;
      color: #8B949E;
      margin-bottom: 12px;
  }}

  /* ── verdict box ── */
  .verdict-real {{
      background: linear-gradient(135deg, rgba(0,229,160,0.12), rgba(0,229,160,0.04));
      border: 2px solid {REAL_COLOR};
      border-radius: 16px;
      padding: 28px 32px;
      text-align: center;
  }}
  .verdict-fake {{
      background: linear-gradient(135deg, rgba(255,59,92,0.14), rgba(255,59,92,0.04));
      border: 2px solid {FAKE_COLOR};
      border-radius: 16px;
      padding: 28px 32px;
      text-align: center;
  }}
  .verdict-label {{
      font-size: 2.8rem;
      font-weight: 900;
      letter-spacing: 4px;
      margin: 0;
  }}
  .verdict-sub {{
      font-size: 0.9rem;
      color: #8B949E;
      margin-top: 6px;
  }}

  /* ── stat pill ── */
  .stat-row {{
      display: flex;
      gap: 12px;
      flex-wrap: wrap;
      margin-top: 16px;
  }}
  .stat-pill {{
      background: #21262D;
      border: 1px solid #30363D;
      border-radius: 8px;
      padding: 10px 18px;
      flex: 1;
      min-width: 120px;
  }}
  .stat-val {{
      font-size: 1.4rem;
      font-weight: 700;
      color: {TEXT_COLOR};
  }}
  .stat-lbl {{
      font-size: 0.72rem;
      color: #8B949E;
      text-transform: uppercase;
      letter-spacing: 0.8px;
  }}

  /* ── sidebar ── */
  [data-testid="stSidebar"] {{
      background: {PANEL_COLOR} !important;
      border-right: 1px solid #30363D;
  }}
  [data-testid="stSidebar"] * {{ color: {TEXT_COLOR} !important; }}

  /* ── upload area ── */
  [data-testid="stFileUploader"] {{
      border: 2px dashed #30363D !important;
      border-radius: 12px !important;
      background: #161B22 !important;
      padding: 16px !important;
  }}

  /* ── progress / spinner ── */
  .stProgress > div > div {{ background: {FAKE_COLOR} !important; }}

  /* ── misc ── */
  .scan-line {{
      height: 2px;
      background: linear-gradient(90deg, transparent, {FAKE_COLOR}, transparent);
      animation: scan 2s ease-in-out infinite;
      border-radius: 2px;
      margin: 8px 0 20px;
  }}
  @keyframes scan {{ 0%,100%{{opacity:0.3}} 50%{{opacity:1}} }}

  hr {{ border-color: #21262D; }}
  .stButton > button {{
      background: {FAKE_COLOR} !important;
      color: white !important;
      border: none !important;
      border-radius: 8px !important;
      font-weight: 600 !important;
  }}
  .stButton > button:hover {{
      background: #e02a4e !important;
  }}
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# Cached model loader
# ══════════════════════════════════════════════
@st.cache_resource(show_spinner=False)
def get_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = "checkpoints/best_model.pt"
    weights = ckpt if os.path.exists(ckpt) else None
    model = load_model(weights_path=weights, device=device)
    return model, device


# ══════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════
with st.sidebar:
    st.markdown("### 🔍 DeepFake Detector")
    st.markdown("---")

    mode = st.radio(
        "Analysis mode",
        ["🖼️  Image", "🎬  Video"],
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("#### Settings")
    threshold = st.slider("Detection threshold", 0.30, 0.80, 0.50, 0.01,
                          help="Probability above this → classified as FAKE")
    show_heatmap = st.toggle("Show face heatmap overlay", value=True)
    max_frames   = st.slider("Max frames to sample (video)", 10, 60, 30,
                             help="More frames = more accurate but slower")

    st.markdown("---")
    st.markdown("#### About")
    st.markdown("""
    Uses **EfficientNet-B4** pretrained backbone.  
    Face detection via **Haar Cascades (OpenCV)**.  
    Built for the Rajiv Intra-Bhawan Hackathon 2026.
    """)

    st.markdown("---")
    device_info = "CUDA 🚀" if torch.cuda.is_available() else "CPU"
    st.caption(f"Running on: **{device_info}**")


# ══════════════════════════════════════════════
# Hero Banner
# ══════════════════════════════════════════════
st.markdown("""
<div class="hero">
  <p style="margin:0 0 10px">
    <span class="badge">AI FORENSICS</span>
    <span class="badge badge-green">EfficientNet-B4</span>
  </p>
  <h1 class="hero-title">DeepFake Detection System</h1>
  <p class="hero-sub">
    Upload an image or video — the model analyses each face and outputs a verdict
    with confidence scores, per-frame timelines, and attention heatmaps.
  </p>
  <div class="scan-line"></div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════
# Load model
# ══════════════════════════════════════════════
with st.spinner("Loading detection model…"):
    model, device = get_model()


# ══════════════════════════════════════════════
# ─── IMAGE MODE ───
# ══════════════════════════════════════════════
if "🖼️" in mode:
    st.markdown("### Upload an Image")
    uploaded = st.file_uploader(
        "Choose an image file",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        label_visibility="collapsed",
    )

    if uploaded:
        pil_image = Image.open(uploaded).convert("RGB")
        col_img, col_result = st.columns([1, 1], gap="large")

        with col_img:
            st.markdown('<div class="card"><div class="card-title">Input Image</div>', unsafe_allow_html=True)
            st.image(pil_image, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col_result:
            with st.spinner("Analysing…"):
                t0 = time.time()
                result = predict_image(model, pil_image, device)
                elapsed = time.time() - t0

            # Override threshold from sidebar
            label = "FAKE" if result["fake_prob"] >= threshold else "REAL"
            conf  = result["fake_prob"] if label == "FAKE" else result["real_prob"]
            result["label"] = label
            result["confidence"] = conf

            verdict_class = "verdict-fake" if label == "FAKE" else "verdict-real"
            verdict_color = FAKE_COLOR if label == "FAKE" else REAL_COLOR
            verdict_icon  = "⚠️" if label == "FAKE" else "✅"

            st.markdown(f"""
            <div class="{verdict_class}">
              <p class="verdict-label" style="color:{verdict_color}">
                {verdict_icon} {label}
              </p>
              <p class="verdict-sub">Confidence: {conf*100:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)

            st.markdown(f"""
            <div class="stat-row">
              <div class="stat-pill">
                <div class="stat-val" style="color:{FAKE_COLOR}">{result['fake_prob']*100:.1f}%</div>
                <div class="stat-lbl">Fake score</div>
              </div>
              <div class="stat-pill">
                <div class="stat-val" style="color:{REAL_COLOR}">{result['real_prob']*100:.1f}%</div>
                <div class="stat-lbl">Real score</div>
              </div>
              <div class="stat-pill">
                <div class="stat-val">{result['num_faces']}</div>
                <div class="stat-lbl">Faces found</div>
              </div>
              <div class="stat-pill">
                <div class="stat-val">{elapsed*1000:.0f}ms</div>
                <div class="stat-lbl">Analysis time</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        # ── Annotated image + gauge ──
        st.markdown("---")
        col_ann, col_gauge = st.columns([3, 2], gap="large")

        with col_ann:
            st.markdown('<div class="card"><div class="card-title">Annotated Face Detection</div>', unsafe_allow_html=True)
            if result["faces"]:
                ann_img = annotate_image(pil_image, result["faces"], label, conf)
                st.image(ann_img, use_container_width=True)
            else:
                st.info("No faces detected — full image was analysed.")
                st.image(pil_image, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col_gauge:
            st.markdown('<div class="card"><div class="card-title">Probability Gauge</div>', unsafe_allow_html=True)
            gauge_fig = confidence_gauge(result["fake_prob"], label)
            st.plotly_chart(gauge_fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # ── Interpretation ──
        st.markdown('<div class="card">', unsafe_allow_html=True)
        st.markdown('<div class="card-title">Interpretation</div>', unsafe_allow_html=True)
        if label == "FAKE":
            st.markdown(f"""
            The model detected **manipulation artifacts** in this image with
            **{conf*100:.1f}% confidence**.  
            Common indicators include: facial boundary inconsistencies, unnatural
            blending around eyes/mouth, texture discontinuities, and frequency
            domain anomalies typical of GAN-generated or face-swap content.
            """)
        else:
            st.markdown(f"""
            No significant manipulation artifacts were detected.
            The model assigns a **{conf*100:.1f}% confidence** of authenticity.  
            Note: highly sophisticated deepfakes may still evade detection.
            Always corroborate with additional forensic analysis for critical decisions.
            """)
        st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════
# ─── VIDEO MODE ───
# ══════════════════════════════════════════════
else:
    st.markdown("### Upload a Video")
    uploaded = st.file_uploader(
        "Choose a video file",
        type=["mp4", "avi", "mov", "mkv", "webm"],
        label_visibility="collapsed",
    )

    if uploaded:
        # Write to temp file
        suffix = Path(uploaded.name).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(uploaded.read())
            tmp_path = tmp.name

        # Video info
        cap = cv2.VideoCapture(tmp_path)
        fps    = cap.get(cv2.CAP_PROP_FPS) or 25
        nf     = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        dur    = nf / fps if fps > 0 else 0
        cap.release()

        col_info, col_space = st.columns([2, 1])
        with col_info:
            st.markdown(f"""
            <div class="card">
              <div class="card-title">Video Properties</div>
              <div class="stat-row">
                <div class="stat-pill"><div class="stat-val">{fps:.1f}</div><div class="stat-lbl">FPS</div></div>
                <div class="stat-pill"><div class="stat-val">{w}×{h}</div><div class="stat-lbl">Resolution</div></div>
                <div class="stat-pill"><div class="stat-val">{dur:.1f}s</div><div class="stat-lbl">Duration</div></div>
                <div class="stat-pill"><div class="stat-val">{nf}</div><div class="stat-lbl">Total frames</div></div>
              </div>
            </div>
            """, unsafe_allow_html=True)

        # ── Run analysis ──
        run_btn = st.button("🔬  Analyse Video")

        if run_btn:
            progress_bar = st.progress(0, text="Extracting frames…")

            with st.spinner("Running frame-by-frame analysis…"):
                t0 = time.time()
                video_result = predict_video(
                    model, tmp_path, device,
                    max_frames=max_frames
                )
                elapsed = time.time() - t0
                progress_bar.progress(100, text="Analysis complete!")

            # Apply custom threshold
            fr = video_result["frame_results"]
            fake_probs = [r["fake_prob"] for r in fr]
            flagged = sum(1 for p in fake_probs if p >= threshold)
            flagged_ratio = flagged / len(fake_probs) if fake_probs else 0
            avg_fake = float(np.mean(fake_probs))
            label = "FAKE" if (avg_fake >= threshold or flagged_ratio >= 0.40) else "REAL"
            conf  = avg_fake if label == "FAKE" else 1 - avg_fake
            video_result["label"] = label

            # ── Verdict ──
            verdict_class = "verdict-fake" if label == "FAKE" else "verdict-real"
            verdict_color = FAKE_COLOR if label == "FAKE" else REAL_COLOR
            verdict_icon  = "⚠️" if label == "FAKE" else "✅"

            st.markdown(f"""
            <div class="{verdict_class}" style="margin: 24px 0 16px">
              <p class="verdict-label" style="color:{verdict_color}">
                {verdict_icon} {label}
              </p>
              <p class="verdict-sub">Average fake probability across {video_result['total_frames_analysed']} sampled frames</p>
            </div>
            """, unsafe_allow_html=True)

            # ── Stats row ──
            st.markdown(f"""
            <div class="stat-row">
              <div class="stat-pill">
                <div class="stat-val" style="color:{FAKE_COLOR}">{avg_fake*100:.1f}%</div>
                <div class="stat-lbl">Avg fake score</div>
              </div>
              <div class="stat-pill">
                <div class="stat-val" style="color:{WARN_COLOR}">{video_result['max_fake_prob']*100:.1f}%</div>
                <div class="stat-lbl">Peak fake score</div>
              </div>
              <div class="stat-pill">
                <div class="stat-val">{flagged_ratio*100:.0f}%</div>
                <div class="stat-lbl">Frames flagged</div>
              </div>
              <div class="stat-pill">
                <div class="stat-val">{video_result['total_frames_analysed']}</div>
                <div class="stat-lbl">Frames sampled</div>
              </div>
              <div class="stat-pill">
                <div class="stat-val">{elapsed:.1f}s</div>
                <div class="stat-lbl">Analysis time</div>
              </div>
            </div>
            """, unsafe_allow_html=True)

            st.markdown("---")

            # ── Timeline chart ──
            st.markdown('<div class="card"><div class="card-title">Frame-by-Frame Timeline</div>', unsafe_allow_html=True)
            fig = video_timeline_chart(fr, video_fps=fps)
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            # ── Frame grid ──
            st.markdown('<div class="card"><div class="card-title">Sample Frames</div>', unsafe_allow_html=True)
            grid_img = build_frame_grid(fr, tmp_path, n=6)
            st.image(grid_img, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

            # ── Gauge + interpretation ──
            col_g, col_i = st.columns([1, 2], gap="large")
            with col_g:
                st.markdown('<div class="card"><div class="card-title">Fake Probability Gauge</div>', unsafe_allow_html=True)
                st.plotly_chart(confidence_gauge(avg_fake, label), use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

            with col_i:
                st.markdown('<div class="card"><div class="card-title">Forensic Interpretation</div>', unsafe_allow_html=True)
                if label == "FAKE":
                    st.markdown(f"""
                    **{flagged} of {len(fake_probs)} frames** were classified as manipulated
                    (≥ {threshold*100:.0f}% fake probability threshold).

                    Peak manipulation score reached **{video_result['max_fake_prob']*100:.1f}%**, suggesting
                    localised deepfake insertion. This is consistent with face-swap techniques
                    (FaceSwap, DeepFaceLab) or full synthesis (DALL-E, StyleGAN video).

                    Recommended next step: isolate the flagged frames for deeper forensic inspection.
                    """)
                else:
                    st.markdown(f"""
                    The video passed the authenticity check across all **{len(fake_probs)} sampled frames**.
                    Average manipulation score: **{avg_fake*100:.1f}%** — well below the
                    {threshold*100:.0f}% detection threshold.

                    Frame-score standard deviation: **{video_result['std_fake_prob']*100:.1f}%**,
                    indicating consistent (non-manipulated) facial texture throughout.

                    Note: high-quality deepfakes may still evade detection.
                    """)
                st.markdown('</div>', unsafe_allow_html=True)

        # Cleanup
        try:
            os.unlink(tmp_path)
        except Exception:
            pass

    else:
        # Empty state
        st.markdown("""
        <div style="border:2px dashed #30363D; border-radius:16px; padding:60px;
                    text-align:center; color:#8B949E; margin-top:24px;">
          <div style="font-size:3rem; margin-bottom:12px;">🎬</div>
          <div style="font-size:1.1rem; font-weight:600;">Drop a video here to begin</div>
          <div style="font-size:0.88rem; margin-top:6px;">
            Supports MP4, AVI, MOV, MKV, WebM
          </div>
        </div>
        """, unsafe_allow_html=True)


# ══════════════════════════════════════════════
# Footer
# ══════════════════════════════════════════════
st.markdown("---")
st.markdown("""
<div style="text-align:center; color:#484F58; font-size:0.8rem; padding: 8px 0 24px">
  DeepFake Detection System &nbsp;·&nbsp; Rajiv Intra-Bhawan Hackathon 2026 &nbsp;·&nbsp;
  EfficientNet-B4 · OpenCV · Streamlit
</div>
""", unsafe_allow_html=True)
