"""Reproducible affine transformation and landmark illustration on synthetic shapes."""
import argparse
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import cv2
import numpy as np
from vision import apply_affine_transform, render_preview


def geometry_panels():
    frame = np.full((300, 360, 3), (43, 35, 29), dtype=np.uint8)
    for x in range(0, 360, 30):
        cv2.line(frame, (x, 0), (x, 299), (68, 61, 55), 1)
    for y in range(0, 300, 30):
        cv2.line(frame, (0, y), (359, y), (68, 61, 55), 1)
    src = [(85, 65), (265, 85), (125, 245)]
    dst = [(115, 35), (310, 120), (70, 260)]
    cv2.fillConvexPoly(frame, np.array(src, dtype=np.int32), (144, 173, 63), cv2.LINE_AA)
    for point in src:
        cv2.circle(frame, point, 7, (255, 236, 177), -1, cv2.LINE_AA)
    warped = apply_affine_transform(frame, src, dst, (360, 300))
    return frame, warped


def make_preview():
    left, right = geometry_panels()
    canvas = np.full((435, 780, 3), (29, 24, 20), dtype=np.uint8)
    canvas[100:400, 20:380] = left
    canvas[100:400, 400:760] = right
    cv2.putText(canvas, "COMPUTER VISION LAB / AFFINE GEOMETRY", (20, 38), cv2.FONT_HERSHEY_SIMPLEX,
                .85, (230, 238, 245), 2, cv2.LINE_AA)
    cv2.putText(canvas, "SOURCE TRIANGLE", (20, 83), cv2.FONT_HERSHEY_SIMPLEX, .55, (167, 193, 214), 1, cv2.LINE_AA)
    cv2.putText(canvas, "TRANSFORMED TRIANGLE", (400, 83), cv2.FONT_HERSHEY_SIMPLEX, .55, (167, 193, 214), 1, cv2.LINE_AA)
    cv2.putText(canvas, "Synthetic geometry only | Actual cv2.warpAffine output", (20, 423),
                cv2.FONT_HERSHEY_SIMPLEX, .47, (167, 193, 214), 1, cv2.LINE_AA)
    return canvas


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/affine-demo.png"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", make_preview())
    if not ok:
        raise RuntimeError("Unable to encode demonstration")
    with args.output.open("xb") as stream:
        stream.write(encoded.tobytes())
    print("Created:", args.output)


if __name__ == "__main__":
    main()
