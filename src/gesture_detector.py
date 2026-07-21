"""
gesture_detector.py
--------------------
Detects distress-related body/hand gestures using MediaPipe Pose + Hands:

  1. Hands raised above shoulders (classic "SOS" / help gesture)
  2. Hand(s) covering the face/mouth (fear/defensive posture)
  3. Rapid erratic hand movement over a short window (struggling / waving for help)
  4. Wrists crossed in front of the body (common self-protective gesture)

Each detector returns a boolean + confidence; GestureDetector.score() fuses
them into a single 0-1 "gesture distress score" per frame, plus keeps a
rolling buffer for the movement-based signal.
"""
from collections import deque
import numpy as np
import mediapipe as mp

mp_pose = mp.solutions.pose
mp_hands = mp.solutions.hands


class GestureDetector:
    def __init__(self, history_len: int = 15):
        self.pose = mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.hands = mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.wrist_history = deque(maxlen=history_len)

    def close(self):
        self.pose.close()
        self.hands.close()

    def _hands_raised(self, landmarks):
        lm = landmarks.landmark
        l_wrist, r_wrist = lm[mp_pose.PoseLandmark.LEFT_WRIST], lm[mp_pose.PoseLandmark.RIGHT_WRIST]
        l_shoulder, r_shoulder = lm[mp_pose.PoseLandmark.LEFT_SHOULDER], lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        # image y-axis grows downward, so "raised" = wrist.y < shoulder.y
        left_up = l_wrist.y < l_shoulder.y - 0.05
        right_up = r_wrist.y < r_shoulder.y - 0.05
        return left_up or right_up, float(left_up) * 0.5 + float(right_up) * 0.5

    def _wrists_crossed(self, landmarks):
        lm = landmarks.landmark
        l_wrist, r_wrist = lm[mp_pose.PoseLandmark.LEFT_WRIST], lm[mp_pose.PoseLandmark.RIGHT_WRIST]
        l_shoulder, r_shoulder = lm[mp_pose.PoseLandmark.LEFT_SHOULDER], lm[mp_pose.PoseLandmark.RIGHT_SHOULDER]
        crossed = (l_wrist.x > r_shoulder.x) or (r_wrist.x < l_shoulder.x)
        return crossed, 0.6 if crossed else 0.0

    def _hand_near_face(self, pose_landmarks, hands_landmarks):
        if not hands_landmarks:
            return False, 0.0
        lm = pose_landmarks.landmark
        nose = np.array([lm[mp_pose.PoseLandmark.NOSE].x, lm[mp_pose.PoseLandmark.NOSE].y])
        min_dist = 1e9
        for hand in hands_landmarks:
            wrist = hand.landmark[mp_hands.HandLandmark.WRIST]
            d = np.linalg.norm(np.array([wrist.x, wrist.y]) - nose)
            min_dist = min(min_dist, d)
        near = min_dist < 0.15
        conf = max(0.0, 1 - min_dist / 0.15) if near else 0.0
        return near, conf

    def _movement_score(self, pose_landmarks):
        lm = pose_landmarks.landmark
        wrists = np.array([
            [lm[mp_pose.PoseLandmark.LEFT_WRIST].x, lm[mp_pose.PoseLandmark.LEFT_WRIST].y],
            [lm[mp_pose.PoseLandmark.RIGHT_WRIST].x, lm[mp_pose.PoseLandmark.RIGHT_WRIST].y],
        ])
        self.wrist_history.append(wrists)
        if len(self.wrist_history) < self.wrist_history.maxlen:
            return 0.0
        arr = np.array(self.wrist_history)  # (T, 2, 2)
        velocity = np.diff(arr, axis=0)
        speed = np.linalg.norm(velocity, axis=-1).mean()
        # empirically, calm movement ~<0.01/frame in normalized coords; erratic >0.04
        score = float(np.clip((speed - 0.01) / 0.05, 0, 1))
        return score

    def process(self, frame_rgb):
        """Returns dict with individual flags/scores and a fused gesture_score in [0,1]."""
        pose_res = self.pose.process(frame_rgb)
        hands_res = self.hands.process(frame_rgb)

        result = {
            "pose_detected": False,
            "hands_raised": False,
            "wrists_crossed": False,
            "hand_near_face": False,
            "movement_score": 0.0,
            "gesture_score": 0.0,
        }
        if not pose_res.pose_landmarks:
            return result

        result["pose_detected"] = True
        raised, raised_conf = self._hands_raised(pose_res.pose_landmarks)
        crossed, crossed_conf = self._wrists_crossed(pose_res.pose_landmarks)
        near_face, near_conf = self._hand_near_face(
            pose_res.pose_landmarks, hands_res.multi_hand_landmarks
        )
        movement = self._movement_score(pose_res.pose_landmarks)

        result.update({
            "hands_raised": raised,
            "wrists_crossed": crossed,
            "hand_near_face": near_face,
            "movement_score": movement,
        })

        # weighted fusion of gesture signals
        fused = (
            0.35 * raised_conf +
            0.20 * crossed_conf +
            0.20 * near_conf +
            0.25 * movement
        )
        result["gesture_score"] = float(np.clip(fused, 0, 1))
        return result
