"""
detector.py — Gesture & Expression Detection using MediaPipe

Detects 6 monkey-matching states:
  thumbs_up   → monkey pointing finger up (☝️ laughing)
  smile       → monkey peace sign (✌️ smiling)
  surprised   → monkey shocked open mouth (😲 hands clasped)
  neutral     → monkey deadpan stare (😐)
  flirty      → monkey flirty wink (😏 finger at lip)
  thinking    → monkey looking up + finger to chin (🤔)
"""

import mediapipe as mp
import math

# ── MediaPipe solution objects ──────────────────────────
mp_hands = mp.solutions.hands
mp_face  = mp.solutions.face_mesh
mp_pose  = mp.solutions.pose

hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5,
)

face_detector = mp_face.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5,
)

pose_detector = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.6,
    min_tracking_confidence=0.5,
)


def _dist(a, b):
    """Euclidean distance between two normalized landmarks."""
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)


def _finger_extended(lm, tip, pip):
    """True if a finger is extended (tip above PIP joint)."""
    return lm[tip].y < lm[pip].y


# ── Hand gesture detection ──────────────────────────────
def detect_hand_gesture(frame_rgb):
    """
    Returns (label, confidence) for the best hand gesture found.

    Landmark indices used:
      0=wrist, 4=thumb tip, 8=index tip, 12=middle tip,
      16=ring tip, 20=pinky tip
      5=index MCP, 6=index PIP, 9=middle MCP, 10=middle PIP
      13=ring MCP, 14=ring PIP, 17=pinky MCP, 18=pinky PIP
    """
    results = hands_detector.process(frame_rgb)
    if not results.multi_hand_landmarks:
        return None, 0.0

    lm = results.multi_hand_landmarks[0].landmark

    # ── Precompute which fingers are extended ────────────────
    index_up  = _finger_extended(lm, 8, 6)
    middle_up = _finger_extended(lm, 12, 10)
    ring_up   = _finger_extended(lm, 16, 14)
    pinky_up  = _finger_extended(lm, 20, 18)
    thumb_up  = lm[4].y < lm[3].y   # thumb tip above IP

    # ── ✌️ Peace / Smile: index + middle up, ring + pinky down ──
    if index_up and middle_up and not ring_up and not pinky_up:
        # How far apart are index and middle tips? (V shape)
        spread = _dist(lm[8], lm[12])
        conf   = min(1.0, 0.5 + spread * 4)
        return "smile", round(conf, 2)

    # ── ☝️ Thumbs up / Pointing: ONLY index finger up ───────────
    if index_up and not middle_up and not ring_up and not pinky_up:
        conf = min(1.0, abs(lm[8].y - lm[6].y) * 8)
        return "thumbs_up", round(conf, 2)

    # ── 🤔 Thinking: finger near mouth/chin area ─────────────────
    # Index finger extended and wrist is near center-lower face area
    wrist = lm[0]
    index_tip = lm[8]
    if index_up and not middle_up and 0.2 < wrist.x < 0.8 and 0.4 < wrist.y < 0.85:
        # Finger tip is in face region
        if 0.2 < index_tip.x < 0.8 and 0.1 < index_tip.y < 0.6:
            conf = 0.75
            return "thinking", round(conf, 2)

    # ── 🙌 Both hands raised: all fingers up ────────────────────
    if index_up and middle_up and ring_up and pinky_up:
        conf = min(1.0, (lm[5].y - lm[8].y) / (abs(lm[0].y - lm[8].y) + 1e-6))
        return "hands_raised", round(conf, 2)

    return None, 0.0


# ── Face expression detection ───────────────────────────
def detect_face_expression(frame_rgb):
    """
    Returns (label, confidence) for the best facial expression found.

    Key FaceMesh landmarks:
      13 = upper lip center, 14 = lower lip center
      61 = left mouth corner, 291 = right mouth corner
      159 = left eye top, 145 = left eye bottom
      386 = right eye top, 374 = right eye bottom
      133 = left eye outer, 362 = right eye outer
    """
    results = face_detector.process(frame_rgb)
    if not results.multi_face_landmarks:
        return None, 0.0

    lm = results.multi_face_landmarks[0].landmark

    # Mouth openness (vertical gap / width ratio)
    mouth_h     = abs(lm[13].y - lm[14].y)
    mouth_w     = abs(lm[61].x - lm[291].x) + 1e-6
    mouth_ratio = mouth_h / mouth_w

    # Eye openness
    left_eye_h  = abs(lm[159].y - lm[145].y)
    right_eye_h = abs(lm[386].y - lm[374].y)
    eye_w       = abs(lm[133].x - lm[362].x) + 1e-6
    eye_ratio   = (left_eye_h + right_eye_h) / (2 * eye_w)

    # Smile score: mouth corners pulled up relative to mouth center
    mouth_center_y = (lm[13].y + lm[14].y) / 2
    corner_avg_y   = (lm[61].y + lm[291].y) / 2
    smile_score    = mouth_center_y - corner_avg_y   # positive = corners higher = smile

    # ── 😲 Surprised: mouth open wide + eyes wide ───────────────
    if mouth_ratio > 0.40 and eye_ratio > 0.10:
        conf = min(1.0, mouth_ratio * 1.5 + eye_ratio * 2)
        return "surprised", round(min(conf, 1.0), 2)

    # ── 😄 Smile: corners pulled up, mouth not wide open ─────────
    if smile_score > 0.012 and mouth_ratio < 0.30:
        conf = min(1.0, smile_score * 40)
        return "smile", round(conf, 2)

    # ── 😏 Flirty: squinting / wink (low eye ratio) ─────────────
    if eye_ratio < 0.06 and mouth_ratio < 0.15:
        conf = min(1.0, 0.5 + (0.06 - eye_ratio) * 10)
        return "flirty", round(conf, 2)

    # ── 😐 Neutral fallback ───────────────────────────────────────
    conf = max(0.4, 1.0 - mouth_ratio * 3 - abs(smile_score) * 20)
    return "neutral", round(max(0.0, min(1.0, conf)), 2)


# ── Pose detection ──────────────────────────────────────
def detect_pose(frame_rgb):
    """
    Returns (label, confidence) for body pose cues.

    Used for: thinking (head tilted up) and hands_raised.
    """
    results = pose_detector.process(frame_rgb)
    if not results.pose_landmarks:
        return None, 0.0

    lm = results.pose_landmarks.landmark

    left_shoulder  = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
    right_shoulder = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
    left_wrist     = lm[mp_pose.PoseLandmark.LEFT_WRIST]
    right_wrist    = lm[mp_pose.PoseLandmark.RIGHT_WRIST]
    nose           = lm[mp_pose.PoseLandmark.NOSE]
    left_hip       = lm[mp_pose.PoseLandmark.LEFT_HIP]

    # ── 🙌 Hands raised: both wrists above shoulders ─────────────
    if left_wrist.y < left_shoulder.y and right_wrist.y < right_shoulder.y:
        lift = ((left_shoulder.y - left_wrist.y) + (right_shoulder.y - right_wrist.y)) / 2
        return "hands_raised", round(min(1.0, lift * 5), 2)

    # ── 🤔 Thinking pose: one wrist near chin/face level ─────────
    chin_y = nose.y + 0.05   # approximate chin y
    left_near_face  = abs(left_wrist.y - chin_y) < 0.12 and 0.2 < left_wrist.x < 0.8
    right_near_face = abs(right_wrist.y - chin_y) < 0.12 and 0.2 < right_wrist.x < 0.8
    if left_near_face or right_near_face:
        return "thinking", 0.70

    # ── 🤨 Confused: notable shoulder tilt ───────────────────────
    tilt = abs(left_shoulder.y - right_shoulder.y)
    if tilt > 0.06:
        return "flirty", round(min(1.0, tilt * 8), 2)

    return None, 0.0


# ── Master detector ─────────────────────────────────────
def detect_all(frame_rgb):
    """
    Run all detectors. Returns (label, confidence).
    Priority: hand > face > pose. Falls back to neutral.
    """
    candidates = []

    hand_label, hand_conf = detect_hand_gesture(frame_rgb)
    if hand_label:
        candidates.append((hand_conf, hand_label))

    face_label, face_conf = detect_face_expression(frame_rgb)
    if face_label:
        candidates.append((face_conf, face_label))

    pose_label, pose_conf = detect_pose(frame_rgb)
    if pose_label:
        candidates.append((pose_conf, pose_label))

    if not candidates:
        return "neutral", 0.5

    # Hand gestures take priority — boost their score slightly
    boosted = []
    for conf, label in candidates:
        boost = 0.15 if label in ("thumbs_up", "smile", "thinking", "hands_raised") and candidates[0][1] == label else 0
        boosted.append((conf + boost, label))

    boosted.sort(reverse=True)
    return boosted[0][1], round(min(boosted[0][0], 1.0), 2)
