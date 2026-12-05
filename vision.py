"""Local image geometry and landmark visualization."""
from pathlib import Path

import cv2
import numpy as np


def read_image(path):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Image file not found: {path}")
    raw = np.fromfile(path, dtype=np.uint8)
    if not raw.size:
        raise ValueError("Image is empty.")
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Invalid or unsupported image.")
    return image


def validate_image(image):
    if not isinstance(image, np.ndarray) or image.ndim != 3 or image.shape[2] != 3 or not image.size or image.dtype != np.uint8:
        raise ValueError("Expected a non-empty BGR uint8 image.")


def clip_box(box, width, height):
    x, y, w, h = map(int, box)
    left, top = max(x, 0), max(y, 0)
    right, bottom = min(x + w, width), min(y + h, height)
    if left >= right or top >= bottom:
        return None
    return left, top, right, bottom


class FaceRegions:
    def __init__(self):
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
        if self.cascade.empty():
            raise RuntimeError("Unable to load OpenCV frontal-face detector.")

    def detect(self, image):
        validate_image(image)
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        boxes = self.cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))
        return [tuple(map(int, box)) for box in boxes]


def apply_affine_transform(src, src_tri, dst_tri, size):
    """Educational affine warp retained from the original experiment."""
    validate_image(src)
    source = np.asarray(src_tri, dtype=np.float32)
    destination = np.asarray(dst_tri, dtype=np.float32)
    if source.shape != (3, 2) or destination.shape != (3, 2):
        raise ValueError("Expected three source and three destination points.")
    if not np.isfinite(source).all() or not np.isfinite(destination).all():
        raise ValueError("Triangle coordinates must be finite.")
    for triangle in (source, destination):
        a, b = triangle[1] - triangle[0], triangle[2] - triangle[0]
        if abs(float(a[0]*b[1] - a[1]*b[0])) < 1e-6:
            raise ValueError("Triangles must not be degenerate.")
    width, height = map(int, size)
    if not (1 <= width <= 4096 and 1 <= height <= 4096):
        raise ValueError("Output dimensions must be 1–4096 pixels.")
    matrix = cv2.getAffineTransform(source, destination)
    return cv2.warpAffine(src, matrix, (width, height), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)


def render_preview(frame, boxes, landmarks=None):
    """Draw local regions and landmark points on a copy of the input."""
    validate_image(frame)
    result = frame.copy()
    for box in boxes:
        bounds = clip_box(box, frame.shape[1], frame.shape[0])
        if bounds is None:
            continue
        left, top, right, bottom = bounds
        cv2.rectangle(result, (left, top), (right-1, bottom-1), (70, 220, 150), 2)
    if landmarks is not None:
        for x, y in landmarks:
            if 0 <= x < frame.shape[1] and 0 <= y < frame.shape[0]:
                cv2.circle(result, (int(x), int(y)), 2, (0, 220, 255), -1)
    # Reserve a separate, permanently visible label rather than covering image pixels.
    banner = np.zeros((48, max(320, result.shape[1]), 3), dtype=np.uint8)
    label = "LOCAL FACE REGION PREVIEW"
    cv2.putText(banner, label, (8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
    if result.shape[1] < banner.shape[1]:
        result = cv2.copyMakeBorder(result, 0, 0, 0, banner.shape[1]-result.shape[1], cv2.BORDER_CONSTANT)
    return np.vstack((banner, result))


class LandmarkPreview:
    """Optional Dlib landmark visualization with a user-supplied model."""
    def __init__(self, path):
        if not Path(path).is_file():
            raise ValueError("Landmark model file not found.")
        try:
            import dlib
        except ImportError as error:
            raise RuntimeError("Install optional Dlib dependencies for landmarks.") from error
        self.dlib = dlib
        self.predictor = dlib.shape_predictor(str(path))

    def points(self, frame, boxes):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        points = []
        for box in boxes:
            bounds = clip_box(box, frame.shape[1], frame.shape[0])
            if bounds is None:
                continue
            left, top, right, bottom = bounds
            shape = self.predictor(gray, self.dlib.rectangle(left, top, right-1, bottom-1))
            points.extend((shape.part(i).x, shape.part(i).y) for i in range(shape.num_parts))
        return points
