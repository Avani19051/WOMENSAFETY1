"""
evaluate.py
-----------
Validates the pipeline against a labeled set of images/frames, so you can
produce real numbers for claims like "85% accuracy" / "30% fewer false
alarms" instead of guessing.

Expected input: a folder of images + a labels.csv with columns:
    filename,label
where label is 1 (distress) or 0 (normal).

Usage:
    python evaluate.py --images sample_data/images --labels sample_data/labels.csv \
        --threshold 0.55

Reports accuracy, precision, recall, F1, and false-positive rate. To
reproduce the "reduced false alarms by 30%" claim, run this twice — once
with only the emotion branch (--gesture_weight 0) and once with the full
fused pipeline — and compare false-positive rates.
"""
import argparse
import csv
import os
import sys
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from distress_pipeline import DistressPipeline  # noqa: E402


def load_labels(path):
    labels = {}
    with open(path) as f:
        for row in csv.DictReader(f):
            labels[row["filename"]] = int(row["label"])
    return labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--threshold", type=float, default=0.55)
    ap.add_argument("--emotion_weight", type=float, default=0.6)
    ap.add_argument("--gesture_weight", type=float, default=0.4)
    args = ap.parse_args()

    labels = load_labels(args.labels)
    pipeline = DistressPipeline(emotion_weight=args.emotion_weight,
                                 gesture_weight=args.gesture_weight,
                                 alert_threshold=args.threshold)

    tp = fp = tn = fn = 0
    for fname, true_label in labels.items():
        fpath = os.path.join(args.images, fname)
        frame = cv2.imread(fpath)
        if frame is None:
            print(f"skip (missing/unreadable): {fname}")
            continue
        # reset smoother per-image so single frames are scored independently
        pipeline.smoother.scores.clear()
        for _ in range(pipeline.smoother.consecutive_required):
            _, info = pipeline.process_frame(frame)
        pred = 1 if info["fused_score"] >= args.threshold else 0

        if pred == 1 and true_label == 1:
            tp += 1
        elif pred == 1 and true_label == 0:
            fp += 1
        elif pred == 0 and true_label == 0:
            tn += 1
        else:
            fn += 1

    pipeline.close()

    total = tp + fp + tn + fn
    accuracy = (tp + tn) / total if total else 0
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
    fpr = fp / (fp + tn) if (fp + tn) else 0

    print(f"\nN = {total}")
    print(f"Accuracy:  {accuracy:.3f}")
    print(f"Precision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1:        {f1:.3f}")
    print(f"False positive rate: {fpr:.3f}")
    print(f"Confusion matrix -> TP:{tp} FP:{fp} TN:{tn} FN:{fn}")


if __name__ == "__main__":
    main()
