"""
demo.py
-------
Run the distress-detection pipeline on:
  - a webcam:            python demo.py --source webcam
  - a video file:         python demo.py --source path/to/video.mp4
  - a folder of images:   python demo.py --source path/to/images_dir

Annotated output is written to outputs/annotated_<name> (video) or
outputs/annotated_images/ (image folder). Alerts are logged to
outputs/alerts.csv.
"""
import argparse
import os
import glob
import sys
import cv2

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))
from distress_pipeline import DistressPipeline  # noqa: E402


def run_on_video(pipeline, source, out_path):
    cap = cv2.VideoCapture(0 if source == "webcam" else source)
    if not cap.isOpened():
        print(f"Could not open video source: {source}")
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 20
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            annotated, info = pipeline.process_frame(frame, frame_idx)
            if info["alert"]:
                print(f"[frame {frame_idx}] ALERT score={info['smoothed_score']:.2f} "
                      f"emotion={info['top_emotion']} gesture_score={info['gesture_score']:.2f}")
            if writer:
                writer.write(annotated)
            if source == "webcam":
                cv2.imshow("Women Safety Analytics", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_idx += 1
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()
    print(f"Processed {frame_idx} frames.")
    if out_path:
        print(f"Annotated video saved to {out_path}")


def run_on_images(pipeline, folder, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    paths = sorted(glob.glob(os.path.join(folder, "*.jpg")) +
                    glob.glob(os.path.join(folder, "*.png")) +
                    glob.glob(os.path.join(folder, "*.jpeg")))
    if not paths:
        print(f"No images found in {folder}")
        return

    for i, p in enumerate(paths):
        frame = cv2.imread(p)
        if frame is None:
            continue
        annotated, info = pipeline.process_frame(frame, i)
        out_path = os.path.join(out_dir, os.path.basename(p))
        cv2.imwrite(out_path, annotated)
        flag = "ALERT" if info["alert"] else "ok"
        print(f"{os.path.basename(p):30s} fused={info['fused_score']:.2f} "
              f"smoothed={info['smoothed_score']:.2f} [{flag}]")
    print(f"\nAnnotated images saved to {out_dir}")


def main():
    print("1")
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    print("2")
    pipeline = DistressPipeline()
    print("3")

    try:
        if os.path.isdir(args.source):
            print("4")
            run_on_images(pipeline, args.source, out_dir="outputs/annotated_images")
        else:
            print("5")
            out_path = args.out or (
                "outputs/annotated_output.mp4"
                if args.source != "webcam"
                else None
            )
            print("6")
            run_on_video(pipeline, args.source, out_path)
            print("7")
    finally:
        pipeline.close()


if __name__ == "__main__":
    main()
