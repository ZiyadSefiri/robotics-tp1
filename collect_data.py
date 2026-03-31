#!/usr/bin/env python3
"""
Data Collection Script for Hand Gesture Recognition
====================================================
Captures webcam frames and saves them into class-specific directories.

Controls:
    u - Start saving frames to data/up/
    d - Start saving frames to data/down/
    l - Start saving frames to data/left/
    r - Start saving frames to data/right/
    s - Stop saving (pause)
    q - Quit

Each frame is saved as a 64x64 grayscale JPEG.
"""

import cv2
import os
import time

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
CLASSES = ["up", "down", "left", "right"]
IMG_SIZE = 64
KEY_MAP = {
    ord("u"): "up",
    ord("d"): "down",
    ord("l"): "left",
    ord("r"): "right",
}

# ---------------------------------------------------------------------------
# Create directories
# ---------------------------------------------------------------------------
for cls in CLASSES:
    os.makedirs(os.path.join(DATA_DIR, cls), exist_ok=True)

# ---------------------------------------------------------------------------
# Main capture loop
# ---------------------------------------------------------------------------
def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Cannot open webcam.")
        return

    current_class = None
    frame_count = {cls: len(os.listdir(os.path.join(DATA_DIR, cls))) for cls in CLASSES}

    print("=== Hand Gesture Data Collector ===")
    print("Press u/d/l/r to select class, s to stop, q to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Failed to grab frame.")
            break

        # Mirror the frame for a natural interaction
        frame = cv2.flip(frame, 1)

        # Region of interest – centre crop hint shown to user
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2
        roi_half = 120
        cv2.rectangle(
            frame,
            (cx - roi_half, cy - roi_half),
            (cx + roi_half, cy + roi_half),
            (0, 255, 0),
            2,
        )

        # Status text
        status = f"Class: {current_class if current_class else 'NONE (paused)'}"
        if current_class:
            status += f"  |  Saved: {frame_count[current_class]}"
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Data Collector", frame)

        # Save ROI if a class is active
        if current_class is not None:
            roi = frame[cy - roi_half : cy + roi_half, cx - roi_half : cx + roi_half]
            gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
            resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))

            filename = f"{current_class}_{frame_count[current_class]:05d}.jpg"
            filepath = os.path.join(DATA_DIR, current_class, filename)
            cv2.imwrite(filepath, resized)
            frame_count[current_class] += 1

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("s"):
            current_class = None
            print("[INFO] Paused saving.")
        elif key in KEY_MAP:
            current_class = KEY_MAP[key]
            print(f"[INFO] Now saving to class: {current_class}")

    cap.release()
    cv2.destroyAllWindows()

    print("\n=== Collection Summary ===")
    for cls in CLASSES:
        count = len(os.listdir(os.path.join(DATA_DIR, cls)))
        print(f"  {cls:>5s}: {count} images")


if __name__ == "__main__":
    main()
