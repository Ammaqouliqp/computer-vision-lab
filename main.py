"""Local computer-vision region and landmark learning demo."""
import argparse
import sys

import cv2

from vision import FaceRegions, LandmarkPreview, read_image, render_preview

WINDOW = "Computer Vision Lab - Local Preview"


def run(args, capture_factory=cv2.VideoCapture):
    detector = FaceRegions()
    landmarks = LandmarkPreview(args.landmark_model) if args.landmark_model else None
    capture = None

    def render(frame):
        boxes = detector.detect(frame)
        points = landmarks.points(frame, boxes) if landmarks else None
        return render_preview(frame, boxes, landmarks=points)

    try:
        if args.image:
            preview = render(read_image(args.image))
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            cv2.imshow(WINDOW, preview)
            while True:
                if cv2.waitKey(50) & 0xFF in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
            return 0
        capture = capture_factory(args.camera)
        if not capture.isOpened():
            raise RuntimeError(f"Camera {args.camera} unavailable. Check access and permissions.")
        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        print("Local preview running. Q/Esc exits. No recording or upload.")
        while True:
            ok, frame = capture.read()
            if not ok or frame is None or not frame.size:
                raise RuntimeError("Camera stopped providing frames.")
            cv2.imshow(WINDOW, render(frame))
            if cv2.waitKey(1) & 0xFF in (27, ord("q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                break
        return 0
    finally:
        if capture is not None:
            capture.release()
        try:
            cv2.destroyAllWindows()
        except cv2.error:
            pass


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--image", help="Local target image")
    mode.add_argument("--camera", type=int, help="Explicit camera index")
    parser.add_argument("--landmark-model", help="Optional local Dlib shape predictor model")
    args = parser.parse_args(argv)
    if args.camera is not None and args.camera < 0:
        parser.error("camera index must be non-negative")
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        return run(args)
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
