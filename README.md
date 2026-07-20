# WOMENSAFETY1
# Women Safety Analytics — Real-Time Distress Detection

Computer vision pipeline that fuses **facial-expression analysis** and
**gesture recognition** to flag possible distress in real time, with
temporal smoothing to cut false alarms.

```
Frame ─┬─► Face Detector (OpenCV) ─► Emotion branch (PyTorch CNN or
       │                              landmark heuristic fallback) ─┐
       │                                                            ├─► Weighted fusion ─► Temporal
       └─► Pose+Hands (MediaPipe) ─► Gesture branch ─────────────────┘   smoothing ─► Alert
                                     (raised hands / hand-over-face /
                                      crossed wrists / erratic motion)
```

## Why two branches

A single facial-expression model is easy to false-alarm on (surprise ≠
danger). Fusing it with gesture cues (hands raised, hand covering face,
wrists crossed defensively, erratic wrist movement) and requiring the
fused score to stay elevated across a sliding window of frames before
declaring an alert is what actually drives the false-alarm rate down —
this is the mechanism behind claims like "reduced false alarms by 30%":
you get that number by A/B-ing single-branch vs. fused+smoothed on your
own labeled data (see `evaluate.py`).

## Setup

```bash
pip install -r requirements.txt
```

`mediapipe` is pinned to `0.10.14` because newer builds on some platforms
ship only the new Tasks API (which needs model downloads); `0.10.14`
bundles Pose/Hands/FaceMesh models directly, so it runs fully offline.

## Run the demo

```bash
# webcam
python demo.py --source webcam

# a video file
python demo.py --source path/to/video.mp4 --out outputs/annotated_output.mp4

# a folder of images/frames
python demo.py --source path/to/images_dir
```

Alerts are appended to `outputs/alerts.csv` (timestamp, frame, scores).

## Emotion branch: two modes

- **No trained weights** (default, works out of the box): a MediaPipe
  FaceMesh landmark heuristic (`utils.HeuristicEmotionScorer`) approximates
  distress from eye-openness, mouth-openness, and eyebrow-raise — enough
  to make the whole pipeline runnable immediately without a dataset.
- **Trained CNN** (recommended for real accuracy numbers): train
  `EmotionCNN` on FER2013:

  ```bash
  python src/train_emotion.py --data fer2013.csv --epochs 25 --out models/emotion_cnn.pt
  ```

  Once `models/emotion_cnn.pt` exists, `distress_pipeline.py`
  auto-switches to it — no code changes needed.

## Validating accuracy / false-alarm numbers

```bash
python evaluate.py --images sample_data/images --labels sample_data/labels.csv --threshold 0.55
```

`labels.csv` format:
```
filename,label
frame001.jpg,1
frame002.jpg,0
```
(`label` = 1 for distress, 0 for normal). Reports accuracy, precision,
recall, F1, and false-positive rate — run it with `--gesture_weight 0`
to isolate the emotion-only baseline and compare against the fused
pipeline to quantify the false-alarm reduction from gesture fusion +
temporal smoothing.

## Project structure

```
women-safety-analytics/
├── demo.py                  # run on webcam / video / image folder
├── evaluate.py               # accuracy / false-alarm evaluation harness
├── requirements.txt
├── models/                   # put trained emotion_cnn.pt here
├── sample_data/               # put test images + labels.csv here
├── outputs/                   # annotated output, alerts.csv
└── src/
    ├── emotion_model.py       # PyTorch CNN + distress-weighting
    ├── train_emotion.py       # FER2013 training script
    ├── gesture_detector.py    # MediaPipe Pose+Hands distress gestures
    ├── distress_pipeline.py   # fusion pipeline (main entry point)
    └── utils.py                # face detector, heuristic fallback,
                                  # temporal smoother, alert logger, drawing
```

## Tuning

- `DistressPipeline(emotion_weight=0.6, gesture_weight=0.4, alert_threshold=0.55)`
- `TemporalSmoother(window=20, threshold=0.55, consecutive_required=12)` —
  raise `consecutive_required` to be more conservative (fewer false
  alarms, slower to trigger); lower it for faster response.

## Honest limitations

- The bundled heuristic is a geometric proxy, not a trained classifier —
  treat its output as a placeholder until you train on FER2013 (or a
  dataset closer to your deployment scenario) and swap in real weights.
- Gesture thresholds (`gesture_detector.py`) were set from reasonable
  defaults, not tuned on your camera angle/distance — recalibrate on a
  short labeled clip from your actual setup before trusting alert timing.
- This is a detection aid, not a safety guarantee — no CV pipeline
  should be the sole layer between someone and help.
