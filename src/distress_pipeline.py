"""
distress_pipeline.py
---------------------
Main fusion pipeline. Combines:
  - Emotion branch: trained PyTorch CNN on face crops (if models/emotion_cnn.pt
    exists) OR a MediaPipe-landmark heuristic fallback (auto-selected)
  - Gesture branch: MediaPipe Pose+Hands (gesture_detector.py)
  - Temporal smoothing across frames to cut false alarms

Fused score = 0.6 * emotion_distress + 0.4 * gesture_distress
(weights are configurable via DistressPipeline(emotion_weight=..., gesture_weight=...))
"""
import os
import cv2
import numpy as np
import torch
from torchvision import transforms
from PIL import Image
from emotion_model import load_emotion_model, EMOTIONS
from gesture_detector import GestureDetector
from utils import FaceDetector, HeuristicEmotionScorer, TemporalSmoother, AlertLogger, draw_overlay

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "emotion_cnn.pt")


class DistressPipeline:
    def __init__(self, emotion_weight=0.6, gesture_weight=0.4,
                 alert_threshold=0.55, alert_log_path="outputs/alerts.csv"):
        self.face_detector = FaceDetector()
        self.gesture_detector = GestureDetector()
        self.smoother = TemporalSmoother(threshold=alert_threshold)
        self.alert_logger = AlertLogger(alert_log_path)
        self.emotion_weight = emotion_weight
        self.gesture_weight = gesture_weight

        self.cnn = load_emotion_model(MODEL_PATH) if os.path.exists(MODEL_PATH) else None
        self.use_cnn = self.cnn is not None
        self.heuristic = HeuristicEmotionScorer()
        self.transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

        mode = "trained CNN" if self.use_cnn else "landmark heuristic (no trained weights found)"
        print(f"[DistressPipeline] Emotion branch using: {mode}")

    def close(self):
        self.gesture_detector.close()
        self.heuristic.close()

    def _emotion_score_cnn(self, frame_bgr, face_box):
         x, y, w, h = face_box

         crop = frame_bgr[max(0, y):y+h, max(0, x):x+w]

         if crop.size == 0:
           return 0.0, None, 0.0

        # Convert BGR → RGB
         crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)

         # PIL image
         img = Image.fromarray(crop)

         # Apply same preprocessing used during training
         tensor = self.transform(img).unsqueeze(0)

         with torch.no_grad():
          logits = self.cnn(tensor)
          probs = torch.softmax(logits, dim=1)[0]

          pred = probs.argmax().item()
          top_emotion = EMOTIONS[pred]
          confidence = probs[pred].item()

          emotion_score = self.cnn.distress_score(tensor).item()

         return emotion_score, top_emotion, confidence
    
    def process_frame(self, frame_bgr, frame_idx=0):
        """Returns (annotated_frame, info_dict)."""
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        faces = self.face_detector.detect(frame_bgr)

        # --- emotion branch ---
        emotion_score = 0.0
        confidence = 0.0
        top_emotion = None
        if faces:
            if self.use_cnn:
                # use the largest detected face
                face_box = max(faces, key=lambda b: b[2] * b[3])
                emotion_score, top_emotion, confidence = self._emotion_score_cnn(
    frame_bgr, face_box
)
            else:
                emotion_score, _ = self.heuristic.score(frame_rgb)

        # --- gesture branch ---
        gesture_info = self.gesture_detector.process(frame_rgb)
        gesture_score = gesture_info["gesture_score"]

        # --- fusion + temporal smoothing ---
        fused = self.emotion_weight * emotion_score + self.gesture_weight * gesture_score
        smoothed, alert = self.smoother.update(fused)

        if alert:
            self.alert_logger.log(frame_idx, smoothed, emotion_score, gesture_score,
                                   note=top_emotion or "")

        annotated = draw_overlay(
    frame_bgr.copy(),
    faces,
    smoothed,
    alert,
    gesture_info,
    emotion=top_emotion,
    confidence=confidence,
    emotion_score=emotion_score,
    gesture_score=gesture_score,
)

        info = {
    "faces": faces,
    "emotion_score": emotion_score,
    "top_emotion": top_emotion,
    "confidence": confidence,
    "gesture_score": gesture_score,
    "gesture_info": gesture_info,
    "fused_score": fused,
    "smoothed_score": smoothed,
    "alert": alert,
}
        return annotated, info
