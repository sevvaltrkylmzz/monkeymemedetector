# Monkey Mirror 🐒

Monkey Mirror is a real-time Streamlit web application that mirrors your facial expressions and hand gestures, matching them to iconic monkey memes.

---

## 🚀 Getting Started

### 📋 Prerequisites
- Python 3.9+
- A working webcam

### 🔧 Installation

1. **Clone the repository** (if not already done):
   ```bash
   git clone <repository_url>
   cd memerecognizer
   ```

2. **Set up a virtual environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

### ▶️ Running the App

Start the Streamlit application with:
```bash
streamlit run app.py
```
Open the URL shown in the terminal (usually `http://localhost:8501`) in your browser, press **▶ Start**, and allow webcam access.

---

## 🎭 Supported Gestures & Expressions

The application detects the following 6 states using MediaPipe models and displays a matching monkey meme:

| Gesture / Expression | Description | Meme Target |
|---|---|---|
| **Thinking** 🤔 | Finger placed on or near the chin/face, looking away. | Thinking monkey |
| **Flirty Wink** 😏 | Squinting or winking one eye (either eye). | Winking monkey |
| **Peace Sign / Smile** ✌️ | Flashing a peace sign or smiling. | Smiling peace-sign monkey |
| **Pointing Up** ☝️ | Pointing index finger up (far from face). | Pointing monkey |
| **Surprised** 😲 | Mouth wide open with wide eyes. | Shocked monkey |
| **Neutral** 😐 | Staring blankly at the camera. | Deadpan monkey |

---

## ⚙️ How It Works

1. **Real-time Pipeline**: Streamlit reads frames from the webcam in real-time, mirrors the self-view for a natural experience, and converts frames to RGB.
2. **MediaPipe Tracking**:
   - **Face Mesh**: Extracts eye-openness ratios and mouth dimensions to calculate smile, wink, and shocked expressions.
   - **Hands**: Identifies extended fingers.
   - **Proximity check**: Compares hand coordinates relative to face landmarks (normalized by face width) to accurately determine when a hand is resting on the face (triggering "thinking") vs. pointing up (triggering "thumbs up").
3. **Stability Buffer**: To prevent sudden flickering of images, a gesture/expression must be held stable for a threshold of consecutive frames before the matching meme locks on the screen.
