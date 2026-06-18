"""
utils.py — Shared helpers for display and drawing.
"""

import cv2
import numpy as np

LABEL_EMOJIS = {
    "thumbs_up":    "☝️",
    "smile":        "✌️",
    "surprised":    "😲",
    "neutral":      "😐",
    "flirty":        "😏",
    "thinking":     "🤔",
    "hands_raised": "🙌",
}

LABEL_NAMES = {
    "thumbs_up":    "Pointing Up",
    "smile":        "Peace Sign",
    "surprised":    "Surprised",
    "neutral":      "Neutral Stare",
    "flirty":        "Flirty Wink",
    "thinking":     "Thinking Pose",
    "hands_raised": "Hands Raised",
}

GESTURE_HINTS = {
    "thumbs_up":    "Point one index finger up!",
    "smile":        "Flash a ✌️ peace sign!",
    "surprised":    "Open your mouth wide + big eyes!",
    "neutral":      "Just stare blankly at the camera.",
    "flirty":        "Wink or squint one eye flirtatiously 😏",
    "thinking":     "Put finger to chin, look up.",
    "hands_raised": "Raise both hands above shoulders!",
}


def frame_to_rgb(bgr_frame: np.ndarray) -> np.ndarray:
    """BGR (OpenCV) → RGB (MediaPipe)."""
    return cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)


def draw_overlay(frame: np.ndarray, label: str, confidence: float) -> np.ndarray:
    """Draw a status bar at the top of the webcam frame."""
    h, w = frame.shape[:2]

    # Semi-transparent dark bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 56), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    # Confidence fill bar
    color = (0, 230, 118)  # green
    bar_w = int(w * confidence)
    cv2.rectangle(frame, (0, 50), (bar_w, 56), color, -1)

    # Label text
    name  = LABEL_NAMES.get(label, label)
    emoji = LABEL_EMOJIS.get(label, "")
    pct   = int(confidence * 100)
    cv2.putText(frame, f"{name}  {pct}%", (12, 36),
                cv2.FONT_HERSHEY_DUPLEX, 0.9, color, 2, cv2.LINE_AA)
    return frame


def get_label_emoji(label: str) -> str:
    return LABEL_EMOJIS.get(label, "🤔")


def get_label_display_name(label: str) -> str:
    return LABEL_NAMES.get(label, label.replace("_", " ").title())


def get_gesture_hint(label: str) -> str:
    return GESTURE_HINTS.get(label, "")


def confidence_bar_html(confidence: float, label: str) -> str:
    """Colored confidence bar for Streamlit."""
    pct = int(confidence * 100)
    color = "#00e676" if pct >= 65 else "#ffab00" if pct >= 35 else "#ff5252"
    emoji = get_label_emoji(label)
    name  = get_label_display_name(label)
    hint  = get_gesture_hint(label)
    return f"""
    <div style="margin:8px 0 4px;">
      <div style="display:flex;justify-content:space-between;margin-bottom:4px;">
        <span style="font-weight:700;font-size:1.05rem;">{emoji} {name}</span>
        <span style="color:{color};font-weight:700;">{pct}%</span>
      </div>
      <div style="background:#1e1e2e;border-radius:8px;height:10px;overflow:hidden;">
        <div style="width:{pct}%;background:linear-gradient(90deg,{color}88,{color});height:100%;border-radius:8px;"></div>
      </div>
      <div style="color:#475569;font-size:0.78rem;margin-top:4px;">💡 {hint}</div>
    </div>
    """
