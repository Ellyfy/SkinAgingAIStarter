import cv2
import numpy as np
from typing import Optional, Tuple

class HaarFaceDetector:
    """Lightweight Phase-1 detector; later replaced with landmark alignment."""

    def __init__(self):
        path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        self.detector = cv2.CascadeClassifier(path)

    def detect(self, image_bgr: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.detector.detectMultiScale(
            gray, scaleFactor=1.1, minNeighbors=5, minSize=(120, 120)
        )
        if len(faces) == 0:
            return self._detect_mediapipe(image_bgr)
        return tuple(max(faces, key=lambda b: int(b[2]) * int(b[3])))

    def _detect_mediapipe(self, image_bgr):
        import mediapipe as mp

        height, width = image_bgr.shape[:2]

        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=False,
        ) as mesh:
            result = mesh.process(
                cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            )

        if not result.multi_face_landmarks:
            return None

        points = np.array([
            [p.x * width, p.y * height]
            for p in result.multi_face_landmarks[0].landmark
        ])

        left, top = points.min(axis=0)
        right, bottom = points.max(axis=0)

        center_x = (left + right) / 2
        center_y = (top + bottom) / 2

        # Expand the landmark bounds to include more facial skin.
        side = max(right - left, bottom - top) * 1.6

        x1 = max(0, int(center_x - side / 2))
        y1 = max(0, int(center_y - side / 2))
        x2 = min(width, int(center_x + side / 2))
        y2 = min(height, int(center_y + side / 2))

        if x2 <= x1 or y2 <= y1:
            return None

        return (x1, y1, x2 - x1, y2 - y1)
