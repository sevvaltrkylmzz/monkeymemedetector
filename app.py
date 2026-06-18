"""
app.py — Monkey Mirror 🐒
==========================
Side-by-side: YOU on the left, monkey on the right.
Monkey only appears when a gesture is held STABLY for several frames.

Run with:  streamlit run app.py
"""

import cv2
import streamlit as st
import numpy as np
from PIL import Image
import time, os

from src.detector import detect_all
from src.meme_matcher import MemeMatcher
from src.utils import frame_to_rgb

# ── Page config ─────────────────────────────────────────
st.set_page_config(
    page_title="Monkey Mirror 🐒",
    page_icon="🐒",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# How many consecutive frames the SAME label must be
# detected before the monkey image is shown.
STABILITY_THRESHOLD = 6

# ── CSS ─────────────────────────────────────────────────
st.markdown("""
<style>
.stApp {
    background: #0e0e16;
}
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Session state ────────────────────────────────────────
for key, default in [
    ("running", False),
    ("label", "neutral"),
    ("conf", 0.0),
    ("meme_path", None),
    ("stable_label", None),
    ("stable_count", 0),
    ("locked_path", None),
]:
    if key not in st.session_state:
        st.session_state[key] = default

# ── Meme matcher (cached) ────────────────────────────────
@st.cache_resource
def load_matcher():
    return MemeMatcher()

matcher = load_matcher()

# ── Start / Stop buttons ────────────────────────────────
b1, b2, b3 = st.columns([3, 2, 3])
with b2:
    c1, c2 = st.columns(2)
    with c1:
        if st.button("▶  Start", type="primary"):
            st.session_state.running = True
    with c2:
        if st.button("⏹  Stop"):
            st.session_state.running = False

# ── Main 2-column layout ────────────────────────────────
col_you, col_monkey = st.columns([1, 1], gap="small")

with col_you:
    cam_slot = st.empty()

with col_monkey:
    monkey_slot = st.empty()


# ── Helper: render monkey panel ─────────────────────────
def render_monkey(path):
    """Show monkey image if path is valid, otherwise show placeholder."""
    if path and os.path.exists(path):
        img = Image.open(path)
        monkey_slot.image(img, width="stretch")
    else:
        monkey_slot.markdown(
            '<div style="background:#1a1a2a;border-radius:16px;height:340px;'
            'display:flex;align-items:center;justify-content:center;'
            'border:2px dashed rgba(249,115,22,0.2);color:#334155;font-size:3rem;">🐒</div>',
            unsafe_allow_html=True
        )


# ── Initial render (no camera yet) ───────────────────────
if not st.session_state.running:
    cam_slot.markdown(
        '<div style="background:#12121e;border-radius:16px;height:340px;'
        'display:flex;align-items:center;justify-content:center;'
        'border:2px dashed rgba(249,115,22,0.2);color:#334155;font-size:1rem;">'
        '📷 Press <strong style="color:#f97316;margin:0 6px;">▶ Start</strong></div>',
        unsafe_allow_html=True
    )
    render_monkey(st.session_state.locked_path)

# ── Webcam loop ──────────────────────────────────────────
if st.session_state.running:
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        st.error("❌ Cannot open webcam.")
        st.session_state.running = False
    else:
        try:
            while st.session_state.running:
                ret, frame = cap.read()
                if not ret:
                    break

                # ── Mirror the frame (selfie view) ────────────
                frame = cv2.flip(frame, 1)

                rgb = frame_to_rgb(frame)

                # ── Run detection ─────────────────────────────
                label, conf = detect_all(rgb)

                # ── Stability logic ───────────────────────────
                if conf >= 0.40:
                    if label == st.session_state.stable_label:
                        st.session_state.stable_count += 1
                    else:
                        st.session_state.stable_label = label
                        st.session_state.stable_count = 1

                    if st.session_state.stable_count >= STABILITY_THRESHOLD:
                        meme_path = matcher.get_meme(label)
                        if meme_path:
                            st.session_state.locked_path = meme_path
                else:
                    st.session_state.stable_count = 0
                    st.session_state.stable_label = None

                # ── Display ───────────────────────────────────
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                cam_slot.image(frame_rgb, channels="RGB", width="stretch")

                render_monkey(st.session_state.locked_path)

                time.sleep(0.03)
        finally:
            cap.release()
