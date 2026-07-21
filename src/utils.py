"""
utils.py
--------
Shared helpers:
  - FaceDetector: OpenCV DNN face detector (falls back to Haar cascade if
    the DNN model files aren't present)
  - HeuristicEmotionScorer: MediaPipe FaceMesh landmark-based distress proxy,
    used automatically when no trained emotion_cnn.pt weights are available,
    so the pipeline is runnable out of the box
  - TemporalSmoother: sliding-window smoothing + consecutive-frame gating,
    this is what reduces false alarms (a single noisy frame can't trigger
    an alert on its own)
  - AlertLogger: writes timestamped alert events to a CSV log
"""
import os
import time
import csv
from collections import deque

import cv2
import numpy as np
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh

# A few key FaceMesh landmark indices used for the heuristic
LEFT_EYEBROW = [70, 63, 105, 66, 107]
RIGHT_EYEBROW = [336, 296, 334, 293, 300]
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH_OUTER = [61, 291, 78, 308]
MOUTH_TOP_BOTTOM = [13, 14]
LEFT_EYE_TOP_BOTTOM = [159, 145]
RIGHT_EYE_TOP_BOTTOM = [386, 374]


class FaceDetector:
    """OpenCV Haar-cascade face detector (zero extra downloads required)."""

    def __init__(self):
        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.cascade = cv2.CascadeClassifier(cascade_path)

    def detect(self, frame_bgr):
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
        return [(x, y, w, h) for (x, y, w, h) in faces]


class HeuristicEmotionScorer:
    """
    Landmark-geometry based distress proxy, used when no trained CNN weights
    are available. Approximates classic "fear/distress" facial cues:
      - eyebrows raised (surprise/fear)
      - eyes wide open (fear)
      - mouth open (distress vocalization / gasp)
    Not a substitute for a trained classifier, but keeps the pipeline fully
    functional end-to-end without a dataset.
    """

    def __init__(self):
        self.mesh = mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=2,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.baseline = {}  # per-face-slot running baseline for normalization

    def close(self):
        self.mesh.close()

    @staticmethod
    def _dist(p1, p2):
        return np.linalg.norm(np.array(p1) - np.array(p2))

    def score(self, frame_rgb):
        h, w, _ = frame_rgb.shape
        res = self.mesh.process(frame_rgb)
        if not res.multi_face_landmarks:
            return 0.0, {}

        lm = res.multi_face_landmarks[0].landmark
        pts = lambda idxs: [(lm[i].x * w, lm[i].y * h) for i in idxs]

        # eye aspect ratio (EAR) - wide eyes -> higher
        l_top, l_bot = pts(LEFT_EYE_TOP_BOTTOM)
        r_top, r_bot = pts(RIGHT_EYE_TOP_BOTTOM)
        l_eye_w = self._dist(pts(LEFT_EYE)[0], pts(LEFT_EYE)[3])
        r_eye_w = self._dist(pts(RIGHT_EYE)[0], pts(RIGHT_EYE)[3])
        ear = ((self._dist(l_top, l_bot) / (l_eye_w + 1e-6)) +
               (self._dist(r_top, r_bot) / (r_eye_w + 1e-6))) / 2

        # mouth aspect ratio - open mouth -> higher
        m_top, m_bot = pts(MOUTH_TOP_BOTTOM)
        m_left, m_right = pts(MOUTH_OUTER)[:2]
        mar = self._dist(m_top, m_bot) / (self._dist(m_left, m_right) + 1e-6)

        # eyebrow raise: vertical distance eyebrow->eye, normalized by face height
        face_h = self._dist(pts([10])[0], pts([152])[0]) + 1e-6
        l_brow_raise = self._dist(pts(LEFT_EYEBROW)[2], l_top) / face_h
        r_brow_raise = self._dist(pts(RIGHT_EYEBROW)[2], r_top) / face_h
        brow_raise = (l_brow_raise + r_brow_raise) / 2

        # normalize each cue into ~[0,1] via empirically reasonable ranges
        ear_score = float(np.clip((ear - 0.22) / 0.20, 0, 1))       # wide eyes
        mar_score = float(np.clip((mar - 0.25) / 0.45, 0, 1))       # open mouth
        brow_score = float(np.clip((brow_raise - 0.09) / 0.06, 0, 1))  # raised brows

        distress = 0.4 * ear_score + 0.35 * mar_score + 0.25 * brow_score
        details = {"ear": ear, "mar": mar, "brow_raise": brow_raise,
                    "ear_score": ear_score, "mar_score": mar_score, "brow_score": brow_score}
        return float(np.clip(distress, 0, 1)), details


class TemporalSmoother:
    """
    Reduces false alarms by requiring the fused distress score to stay above
    `threshold` for `consecutive_required` out of the last `window` frames
    before an ALERT is raised. Also exposes a smoothed score for display.
    """

    def __init__(self, window: int = 20, threshold: float = 0.55, consecutive_required: int = 12):
        self.window = window
        self.threshold = threshold
        self.consecutive_required = consecutive_required
        self.scores = deque(maxlen=window)

    def update(self, score: float):
        self.scores.append(score)
        smoothed = float(np.mean(self.scores)) if self.scores else 0.0
        above = sum(1 for s in self.scores if s >= self.threshold)
        alert = above >= self.consecutive_required
        return smoothed, alert


class AlertLogger:
    def __init__(self, path="outputs/alerts.csv"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        self.path = path
        if not os.path.exists(path):
            with open(path, "w", newline="") as f:
                csv.writer(f).writerow(["timestamp", "frame_idx", "smoothed_score",
                                         "emotion_score", "gesture_score", "note"])

    def log(self, frame_idx, smoothed_score, emotion_score, gesture_score, note=""):
        with open(self.path, "a", newline="") as f:
            csv.writer(f).writerow([time.strftime("%Y-%m-%d %H:%M:%S"), frame_idx,
                                     f"{smoothed_score:.3f}", f"{emotion_score:.3f}",
                                     f"{gesture_score:.3f}", note])

def draw_overlay(
    frame_bgr,
    faces,
    smoothed_score,
    alert,
    gesture_info,
    emotion=None,
    confidence=0.0,
    emotion_score=0.0,
    gesture_score=0.0,
):
    # Draw face boxes
    for (x, y, w, h) in faces:
        color = (0, 0, 255) if alert else (0, 200, 0)
        cv2.rectangle(frame_bgr, (x, y), (x + w, y + h), color, 2)

    # Progress bar
    bar_w = int(300 * smoothed_score)
    cv2.rectangle(frame_bgr, (10, 10), (310, 35), (60, 60, 60), -1)
    cv2.rectangle(
        frame_bgr,
        (10, 10),
        (10 + bar_w, 35),
        (0, 0, 255) if alert else (0, 200, 0),
        -1,
    )

    cv2.putText(
        frame_bgr,
        f"Distress Score : {smoothed_score:.2f}",
        (15, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
    )

    y = 55

    if emotion:
        cv2.putText(
            frame_bgr,
            f"Emotion : {emotion}",
            (15, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )
        y += 20

        cv2.putText(
            frame_bgr,
            f"Confidence : {confidence*100:.1f}%",
            (15, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
        )
        y += 20

    cv2.putText(
        frame_bgr,
        f"Emotion Score : {emotion_score:.2f}",
        (15, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )
    y += 20

    cv2.putText(
        frame_bgr,
        f"Gesture Score : {gesture_score:.2f}",
        (15, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (255, 255, 255),
        1,
    )
    y += 25

    # Gesture labels
    for k in ("hands_raised", "wrists_crossed", "hand_near_face"):
        if gesture_info.get(k):
            cv2.putText(
                frame_bgr,
                f"! {k.replace('_',' ')}",
                (15, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 165, 255),
                1,
            )
            y += 20

    if alert:
        cv2.putText(
            frame_bgr,
            "ALERT: POSSIBLE DISTRESS",
            (15, frame_bgr.shape[0] - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
        )

    return frame_bgr
