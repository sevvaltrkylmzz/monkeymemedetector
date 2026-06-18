"""
app.py — Monkey Meme Recognizer
================================
Side-by-side layout: YOU on the left, the matching monkey on the right.
Make a gesture → the monkey doing the same thing appears next to you.

Run with:  streamlit run app.py
"""

import cv2
import streamlit as st
import numpy as np
from PIL import Image
import time, sys, os

from src.detector import detect_all
from src.meme_matcher import MemeMatcher
from src.utils import frame_to_rgb, draw_overlay, confidence_bar_html, get_label_emoji, get_label_display_name, get_gesture_hint

# ── Page config ─────────────────────────────────────────
st.set_page_config(
    page_title="Monkey Mirror 🐒",
    page_icon="🐒",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS ─────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700;900&display=swap');

.stApp {
    background: #0e0e16;
    font-family: 'Inter', sans-serif;
}
#MainMenu, footer, header { visibility: hidden; }

.title-row {
    text-align: center;
    margin-bottom: 4px;
}
.app-title {
    font-size: 2.6rem;
    font-weight: 900;
    background: linear-gradient(90deg, #f97316, #eab308, #f97316);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    letter-spacing: -1px;
}
.app-sub {
    color: #64748b;
    font-size: 0.95rem;
    margin-bottom: 20px;
    text-align: center;
}

/* The two video panels */
.panel-label {
    text-align: center;
    font-weight: 700;
    font-size: 1rem;
    color: #94a3b8;
    margin-bottom: 6px;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}

/* VS divider */
.vs-box {
    display: flex;
    align-items: center;
    justify-content: center;
    height: 100%;
    min-height: 300px;
}
.vs-text {
    font-size: 2.5rem;
    font-weight: 900;
    color: #f97316;
    text-shadow: 0 0 24px #f9731688;
    animation: pulse-vs 1.8s infinite;
}
@keyframes pulse-vs {
    0%,100% { opacity:1; transform:scale(1); }
    50%      { opacity:0.6; transform:scale(0.92); }
}

/* Detection badge */
.detection-badge {
    text-align: center;
    background: linear-gradient(135deg, #1e1e2e, #2a2a3e);
    border: 1px solid rgba(249,115,22,0.3);
    border-radius: 16px;
    padding: 12px 20px;
    margin-top: 12px;
}
.detection-label {
    font-size: 1.4rem;
    font-weight: 800;
    color: #f97316;
}
.detection-hint {
    color: #64748b;
    font-size: 0.82rem;
    margin-top: 4px;
}

/* Status dot */
.live-dot {
    display:inline-block;
    width:9px; height:9px;
    background:#22c55e;
    border-radius:50%;
    animation: blink 1.2s infinite;
    margin-right:6px;
}
@keyframes blink {
    0%,100%{opacity:1} 60%{opacity:0.2}
}

/* Image frame */
.img-frame {
    border-radius: 16px;
    overflow: hidden;
    border: 2px solid rgba(249,115,22,0.25);
}
</style>
""", unsafe_allow_html=True)

# ── Session state ────────────────────────────────────────
for key, default in [
    ("running", False),
    ("label", "neutral"),
    ("conf", 0.0),
    ("meme_path", None),
    ("frames", 0),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Meme matcher (cached) ────────────────────────────────
@st.cache_resource
def load_matcher():
    return MemeMatcher()

matcher = load_matcher()

# ── Sidebar ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 🐒 Monkey Mirror")
    st.markdown("---")

    start = st.button("▶  Start", use_container_width=True, type="primary")
    stop  = st.button("⏹  Stop",  use_container_width=True)
    if start: st.session_state.running = True
    if stop:  st.session_state.running = False

    st.markdown("---")
    st.markdown("### 🎭 Gesture Guide")

    gestures = [
        ("☝️", "Pointing Up",      "monkey_pointing.jpg",  "Point one index finger up"),
        ("✌️", "Peace Sign",       "monkey_peace.jpg",     "Flash a peace sign ✌️"),
        ("😲", "Surprised",        "monkey_surprised.jpg", "Open mouth + wide eyes"),
        ("😐", "Neutral Stare",    "monkey_neutral.jpg",   "Just stare blankly"),
        ("😏", "Flirty Wink",      "monkey_suspicious.jpg","Squint / wink one eye"),
        ("🤔", "Thinking Pose",    "monkey_thinking.jpg",  "Finger to chin, look up"),
    ]
    for emoji, name, img, tip in gestures:
        st.markdown(
            f"<div style='display:flex;align-items:center;gap:10px;padding:7px 10px;"
            f"background:rgba(255,255,255,0.04);border-radius:10px;margin-bottom:5px;'>"
            f"<span style='font-size:1.4rem;'>{emoji}</span>"
            f"<div><div style='font-weight:600;font-size:0.85rem;color:#e2e8f0;'>{name}</div>"
            f"<div style='font-size:0.75rem;color:#475569;'>{tip}</div></div></div>",
            unsafe_allow_html=True
        )

    st.markdown("---")
    interval  = st.slider("Detection every N frames", 1, 8, 3)
    min_conf  = st.slider("Min confidence", 0.1, 0.9, 0.35, 0.05)
    st.caption("💡 Add your own monkey pics to `memes/` and update `config/meme_map.json`!")

# ── Header ───────────────────────────────────────────────
st.markdown('<div class="title-row"><div class="app-title">🐒 Monkey Mirror</div></div>', unsafe_allow_html=True)
st.markdown('<div class="app-sub">Make a gesture — see which monkey you are!</div>', unsafe_allow_html=True)

# ── Status bar ───────────────────────────────────────────
s1, s2 = st.columns([1, 1])
with s1:
    if st.session_state.running:
        st.markdown('<span class="live-dot"></span><span style="color:#22c55e;font-weight:600;font-size:0.85rem;">LIVE</span>', unsafe_allow_html=True)
    else:
        st.markdown('<span style="color:#475569;font-size:0.85rem;">⏸ Stopped — press Start</span>', unsafe_allow_html=True)
with s2:
    st.markdown(f'<div style="text-align:right;color:#334155;font-size:0.8rem;">Frames: <strong style="color:#f97316">{st.session_state.frames}</strong></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Main 3-column layout: YOU | VS | MONKEY ─────────────
col_you, col_vs, col_monkey = st.columns([5, 1, 5], gap="small")

with col_you:
    st.markdown('<div class="panel-label">📷 You</div>', unsafe_allow_html=True)
    cam_slot = st.empty()

with col_vs:
    st.markdown('<div class="vs-box"><div class="vs-text">VS</div></div>', unsafe_allow_html=True)

with col_monkey:
    st.markdown('<div class="panel-label">🐒 The Monkey</div>', unsafe_allow_html=True)
    monkey_slot = st.empty()

# ── Detection info bar ───────────────────────────────────
info_slot = st.empty()
conf_slot = st.empty()

# ── Helper: render monkey panel ─────────────────────────
def render_monkey(label, conf, path):
    emoji = get_label_emoji(label)
    name  = get_label_display_name(label)
    hint  = get_gesture_hint(label)

    if path and os.path.exists(path):
        img = Image.open(path)
        monkey_slot.image(img, use_container_width=True)
    else:
        monkey_slot.markdown(
            '<div style="background:#1a1a2a;border-radius:16px;height:340px;'
            'display:flex;align-items:center;justify-content:center;'
            'border:2px dashed rgba(249,115,22,0.2);color:#334155;font-size:3rem;">🐒</div>',
            unsafe_allow_html=True
        )

    info_slot.markdown(
        f'<div class="detection-badge">'
        f'<div class="detection-label">{emoji} {name}</div>'
        f'<div class="detection-hint">💡 {hint}</div>'
        f'</div>',
        unsafe_allow_html=True
    )
    conf_slot.markdown(confidence_bar_html(conf, label), unsafe_allow_html=True)

# ── Initial render (no camera yet) ───────────────────────
cam_slot.markdown(
    '<div style="background:#12121e;border-radius:16px;height:340px;'
    'display:flex;align-items:center;justify-content:center;'
    'border:2px dashed rgba(249,115,22,0.2);color:#334155;font-size:1rem;">'
    '📷 Press <strong style="color:#f97316;margin:0 6px;">▶ Start</strong> to begin</div>',
    unsafe_allow_html=True
)
render_monkey(st.session_state.label, st.session_state.conf, st.session_state.meme_path)

# ── Webcam loop ──────────────────────────────────────────
if st.session_state.running:
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("❌ Cannot open webcam. Check camera permissions in System Settings → Privacy → Camera.")
        st.session_state.running = False
    else:
        idx = 0
        try:
            while st.session_state.running:
                ret, frame = cap.read()
                if not ret:
                    break

                idx += 1
                st.session_state.frames += 1

                # ── Run detection every N frames ─────────────────
                if idx % interval == 0:
                    rgb   = frame_to_rgb(frame)
                    label, conf = detect_all(rgb)

                    if conf >= min_conf:
                        if label != st.session_state.label or st.session_state.meme_path is None:
                            st.session_state.meme_path = matcher.get_meme(label)
                        st.session_state.label = label
                        st.session_state.conf  = conf

                # ── Draw overlay on webcam frame and display ─────
                frame_disp = draw_overlay(frame.copy(), st.session_state.label, st.session_state.conf)
                frame_rgb  = cv2.cvtColor(frame_disp, cv2.COLOR_BGR2RGB)
                cam_slot.image(frame_rgb, channels="RGB", use_container_width=True)

                # ── Update monkey panel ──────────────────────────
                render_monkey(st.session_state.label, st.session_state.conf, st.session_state.meme_path)

                time.sleep(0.03)   # ~30 FPS
        finally:
            cap.release()
