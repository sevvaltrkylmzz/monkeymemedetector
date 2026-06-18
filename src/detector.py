"""
detector.py — Gesture & Expression Detection using MediaPipe

Detects 6 monkey-matching states:
  thumbs_up   → monkey pointing finger up (☝️)
  smile       → monkey peace sign (✌️)
  surprised   → monkey shocked open mouth (😲)
  neutral     → monkey deadpan stare (😐)
  flirty      → monkey flirty wink (😏) — ONE eye closed
  thinking    → monkey finger to chin (🤔)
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
    min_detection_confidence=0.4,
    min_tracking_confidence=0.3,
)

face_detector = mp_face.FaceMesh(
    static_image_mode=False,
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.4,
)

pose_detector = mp_pose.Pose(
    static_image_mode=False,
    min_detection_confidence=0.4,
    min_tracking_confidence=0.3,
)


def _dist(a, b):
    return math.sqrt((a.x - b.x) ** 2 + (a.y - b.y) ** 2)


def _finger_extended(lm, tip, pip):
    return lm[tip].y < lm[pip].y


# ── Hand: is the hand near the face? ────────────────────
def _hand_near_face(hand_lm):
    """Check if the hand's wrist is in the upper portion of frame (near face)."""
    wrist = hand_lm[0]
    index_tip = hand_lm[8]
    # Wrist or fingertip in upper 65% of frame = near face
    return wrist.y < 0.65 or index_tip.y < 0.55


# ── Hand gesture detection ──────────────────────────────
def detect_hand_gesture(frame_rgb, face_landmarks=None):
    results = hands_detector.process(frame_rgb)
    if not results.multi_hand_landmarks:
        return None, 0.0, False

    lm = results.multi_hand_landmarks[0].landmark
    
    near_face = False
    if face_landmarks:
        # Relative landmark distance check
        face_width = _dist(face_landmarks[234], face_landmarks[454])
        if face_width < 1e-5:
            face_width = 0.2
        # Check distance from key hand landmarks (wrist, finger tips, hand center) to face landmarks (nose, mouth, chin, cheeks)
        hand_indices = [0, 4, 8, 9, 12, 16, 20]
        face_indices = [4, 13, 152, 234, 454]
        min_d = 999.0
        for h_idx in hand_indices:
            for f_idx in face_indices:
                d = _dist(lm[h_idx], face_landmarks[f_idx])
                if d < min_d:
                    min_d = d
        if min_d < 0.85 * face_width:
            near_face = True
    else:
        near_face = _hand_near_face(lm)

    index_up  = _finger_extended(lm, 8, 6)
    middle_up = _finger_extended(lm, 12, 10)
    ring_up   = _finger_extended(lm, 16, 14)
    pinky_up  = _finger_extended(lm, 20, 18)

    # ── ✌️ Peace / Smile: index + middle up, ring + pinky down ──
    if index_up and middle_up and not ring_up and not pinky_up:
        spread = _dist(lm[8], lm[12])
        conf   = min(1.0, 0.5 + spread * 4)
        return "smile", round(conf, 2), near_face

    # ── ☝️ Pointing: ONLY index finger up AND hand far from face ─
    if index_up and not middle_up and not ring_up and not pinky_up:
        if not near_face:
            conf = min(1.0, abs(lm[8].y - lm[6].y) * 8)
            return "thumbs_up", round(conf, 2), False
        # Hand is near face → DON'T call it pointing
        # Return that hand is detected near face (for thinking/flirty combo)
        return None, 0.0, True

    # ── 🙌 Both hands raised: all fingers up ────────────────────
    if index_up and middle_up and ring_up and pinky_up:
        conf = min(1.0, (lm[5].y - lm[8].y) / (abs(lm[0].y - lm[8].y) + 1e-6))
        return "hands_raised", round(conf, 2), near_face

    return None, 0.0, near_face


# ── Face expression detection ───────────────────────────
def detect_face_expression(frame_rgb):
    results = face_detector.process(frame_rgb)
    if not results.multi_face_landmarks:
        return None, 0.0, None

    lm = results.multi_face_landmarks[0].landmark

    # Mouth openness
    mouth_h     = abs(lm[13].y - lm[14].y)
    mouth_w     = abs(lm[61].x - lm[291].x) + 1e-6
    mouth_ratio = mouth_h / mouth_w

    # Eye openness (per eye separately)
    left_eye_h  = abs(lm[159].y - lm[145].y)
    right_eye_h = abs(lm[386].y - lm[374].y)
    eye_w       = abs(lm[133].x - lm[362].x) + 1e-6
    eye_ratio   = (left_eye_h + right_eye_h) / (2 * eye_w)

    # Normalize each eye by width for ratio-based checking
    left_ratio  = left_eye_h / eye_w
    right_ratio = right_eye_h / eye_w

    # Asymmetry
    max_ratio = max(left_ratio, right_ratio) + 1e-6
    min_ratio = min(left_ratio, right_ratio)
    eye_asymmetry = (max_ratio - min_ratio) / max_ratio

    # Detect wink (flirty)
    is_wink = False
    if eye_asymmetry > 0.22 and min_ratio < max_ratio * 0.75:
        is_wink = True
    elif min_ratio < 0.11 and max_ratio > 0.14:
        is_wink = True

    # Smile score
    mouth_center_y = (lm[13].y + lm[14].y) / 2
    corner_avg_y   = (lm[61].y + lm[291].y) / 2
    smile_score    = mouth_center_y - corner_avg_y

    # ── 😲 Surprised: mouth VERY wide open + eyes wide ──────────
    if mouth_ratio > 0.60 and eye_ratio > 0.12:
        conf = min(1.0, mouth_ratio * 1.2 + eye_ratio * 2)
        return "surprised", round(min(conf, 1.0), 2), lm

    # ── 😏 Flirty: ONE eye closed (either eye) ─────────────────
    if is_wink:
        conf = min(1.0, 0.60 + eye_asymmetry)
        return "flirty", round(conf, 2), lm

    # ── 😄 Smile ────────────────────────────────────────────────
    if smile_score > 0.012 and mouth_ratio < 0.30:
        conf = min(1.0, smile_score * 40)
        return "smile", round(conf, 2), lm

    # ── 😐 Neutral ──────────────────────────────────────────────
    neutral_conf = 1.0
    if mouth_ratio > 0.15:
        neutral_conf -= (mouth_ratio - 0.15) * 0.5
    if abs(smile_score) > 0.005:
        neutral_conf -= (abs(smile_score) - 0.005) * 10
    conf = max(0.65, neutral_conf)
    return "neutral", round(max(0.0, min(1.0, conf)), 2), lm


# ── Pose detection ──────────────────────────────────────
def detect_pose(frame_rgb):
    results = pose_detector.process(frame_rgb)
    if not results.pose_landmarks:
        return None, 0.0

    lm = results.pose_landmarks.landmark

    left_shoulder  = lm[mp_pose.PoseLandmark.LEFT_SHOULDER]
    right_shoulder = lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
    left_wrist     = lm[mp_pose.PoseLandmark.LEFT_WRIST]
    right_wrist    = lm[mp_pose.PoseLandmark.RIGHT_WRIST]
    nose           = lm[mp_pose.PoseLandmark.NOSE]

    # ── 🙌 Hands raised: both wrists above shoulders ─────────────
    if left_wrist.y < left_shoulder.y and right_wrist.y < right_shoulder.y:
        lift = ((left_shoulder.y - left_wrist.y) + (right_shoulder.y - right_wrist.y)) / 2
        return "hands_raised", round(min(1.0, lift * 5), 2)

    # ── 🤔 Thinking: one wrist near face level ──────────────────
    face_top = nose.y - 0.10
    face_bot = nose.y + 0.15
    left_near  = face_top < left_wrist.y < face_bot and 0.1 < left_wrist.x < 0.9
    right_near = face_top < right_wrist.y < face_bot and 0.1 < right_wrist.x < 0.9
    if left_near or right_near:
        return "thinking", 0.85

    return None, 0.0


# ── Master detector ─────────────────────────────────────
def detect_all(frame_rgb):
    """
    Smart priority:
    1. Flirty (face wink) — beats everything
    2. Thinking — hand near face or pose wrist near face
    3. Surprised (face) — mouth open
    4. Hand gestures (only when hand is NOT near face)
    5. Smile / Neutral (face fallback)
    """
    face_res = detect_face_expression(frame_rgb)
    if face_res is None or face_res[0] is None:
        face_label, face_conf, face_landmarks = None, 0.0, None
    else:
        face_label, face_conf, face_landmarks = face_res

    hand_label, hand_conf, hand_near_face = detect_hand_gesture(frame_rgb, face_landmarks)
    pose_label, pose_conf = detect_pose(frame_rgb)

    # 1. Flirty / Wink: if face is winking, it beats thinking/neutral
    if face_label == "flirty":
        return "flirty", face_conf

    # 2. Thinking: Hand is near face, or pose sees wrist near face
    if hand_near_face:
        # But if they are flashing peace sign near face, let's allow it to be smile
        if hand_label == "smile":
            return "smile", hand_conf
        return "thinking", 0.85

    if pose_label == "thinking":
        return "thinking", pose_conf

    # 3. Surprised
    if face_label == "surprised":
        return "surprised", face_conf

    # 4. Hand gestures (pointing, peace) — only when hand is NOT near face
    if hand_label:
        return hand_label, round(min(hand_conf + 0.10, 1.0), 2)

    # 5. Pose (hands_raised)
    if pose_label:
        return pose_label, pose_conf

    # 6. Face (smile, neutral)
    if face_label:
        return face_label, face_conf

    return "neutral", 0.5
