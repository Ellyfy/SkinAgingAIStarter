import sys
from pathlib import Path

import numpy as np
from .base import ExpressionAdapter


class SmirkAdapter(ExpressionAdapter):
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.encoder = None
        self.device = None

    def _load_encoder(self):
        if self.encoder is not None:
            return

        import torch

        root = Path(__file__).resolve().parents[2]
        smirk_dir = root / "external" / "smirk"
        checkpoint_path = smirk_dir / "pretrained_models" / "SMIRK_em1.pt"

        if str(smirk_dir) not in sys.path:
            sys.path.insert(0, str(smirk_dir))

        import src.smirk_encoder as smirk_module

        # Use our local checkpoint, not downloaded backbone weights.
        original = smirk_module.create_backbone

        def without_pretrained_download(name, pretrained=True):
            return original(name, pretrained=False)

        try:
            smirk_module.create_backbone = without_pretrained_download
            encoder = smirk_module.SmirkEncoder()
        finally:
            smirk_module.create_backbone = original

        checkpoint = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
        )

        weights = {
            key.removeprefix("smirk_encoder."): value
            for key, value in checkpoint.items()
            if key.startswith("smirk_encoder.")
        }

        encoder.load_state_dict(weights, strict=True)

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.encoder = encoder.to(self.device).eval()

    def analyze(self, face_bgr: np.ndarray) -> dict:
        if not self.enabled:
            return {
                "enabled": False,
                "status": "SMIRK is disabled.",
            }

        import cv2
        import mediapipe as mp
        import torch
        from skimage.transform import estimate_transform, warp

        if face_bgr is None or face_bgr.size == 0:
            return {
                "enabled": True,
                "status": "No image provided to SMIRK.",
            }

        height, width = face_bgr.shape[:2]

        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=True,
        ) as mesh:
            result = mesh.process(
                cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
            )

        if not result.multi_face_landmarks:
            return {
                "enabled": True,
                "status": "MediaPipe could not detect a face.",
            }

        landmarks = np.array([
            [point.x * width, point.y * height]
            for point in result.multi_face_landmarks[0].landmark
        ])

        left, top = landmarks.min(axis=0)
        right, bottom = landmarks.max(axis=0)

        center = np.array([
            (left + right) / 2,
            (top + bottom) / 2,
        ])

        size = int(((right - left) + (bottom - top)) / 2 * 1.4)

        if size <= 0:
            return {
                "enabled": True,
                "status": "Invalid facial landmark dimensions.",
            }

        src = np.array([
            [center[0] - size / 2, center[1] - size / 2],
            [center[0] - size / 2, center[1] + size / 2],
            [center[0] + size / 2, center[1] - size / 2],
        ])

        dst = np.array([
            [0, 0],
            [0, 223],
            [223, 0],
        ])

        transform = estimate_transform("similarity", src, dst)

        aligned = warp(
            face_bgr,
            transform.inverse,
            output_shape=(224, 224),
            preserve_range=True,
        ).astype(np.uint8)

        rgb = cv2.cvtColor(aligned, cv2.COLOR_BGR2RGB)

        self._load_encoder()

        tensor = (
            torch.from_numpy(rgb)
            .permute(2, 0, 1)
            .unsqueeze(0)
            .float()
            .div(255.0)
            .to(self.device)
        )

        with torch.inference_mode():
            outputs = self.encoder(tensor)

        return {
            "enabled": True,
            "status": "SMIRK encoder inference completed.",
            "device": self.device,
            "landmarks_detected": len(landmarks),
            "expression_params": outputs["expression_params"][0].cpu().tolist(),
            "jaw_params": outputs["jaw_params"][0].cpu().tolist(),
            "eyelid_params": outputs["eyelid_params"][0].cpu().tolist(),
            "pose_params": outputs["pose_params"][0].cpu().tolist(),
        }
