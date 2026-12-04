import os
import numpy as np

from .quality import QualityChecker
from .face import HaarFaceDetector
from .regions import approximate_regions
from .scoring import score_regions, whole_face_wrinkle_density

from .adapters.wrinkle_adapter import BaselineWrinkleAdapter
from .adapters.ffhq_wrinkle_adapter import FFHQWrinkleAdapter
from .adapters.smirk_adapter import SmirkAdapter
from .adapters.parsing_adapter import BiSeNetParsingAdapter


class SkinAgingPipeline:
    def __init__(self):
        self.quality = QualityChecker()
        self.face_detector = HaarFaceDetector()

        # Old Gabor model stays available only as a fallback
        self.fallback_wrinkle_model = BaselineWrinkleAdapter()

        # Real FFHQ-Wrinkle model
        self.wrinkle_model = FFHQWrinkleAdapter(enabled=True)

        # SMIRK is still separate for now
        self.smirk = SmirkAdapter(enabled=os.getenv("SMIRK_ENABLED", "0") == "1")

        # BiSeNet provides the face-region mask
        self.face_parser = BiSeNetParsingAdapter(enabled=True)

    def analyze(self, image_bgr: np.ndarray) -> dict:
        # 1. Check image quality
        quality = self.quality.check(image_bgr)

        # 2. Detect face
        face_box = self.face_detector.detect(image_bgr)

        if face_box is None:
            return {
                "quality": quality,
                "face": None,
                "face_parsing": None,
                "whole_face_wrinkle_density": 0.0,
                "regions": {},
                "notes": [
                    "No frontal face was detected.",
                    "Phase 1 currently uses a simple frontal-face detector.",
                ],
            }

        # 3. Crop detected face
        x, y, w, h = face_box
        face = image_bgr[y:y + h, x:x + w]

        # 4. Run BiSeNet
        parsing_result = self.face_parser.parse(face)

        # 5. Run FFHQ-Wrinkle
        try:
            wrinkle_mask = self.wrinkle_model.predict_mask(
                face,
                parsing_result,
            )

            wrinkle_status = (
                "FFHQ-Wrinkle U-Net inference completed."
            )

        except Exception as error:
            # Keep old Gabor method as a safety fallback
            wrinkle_mask = self.fallback_wrinkle_model.predict_mask(face)

            wrinkle_status = (
                "FFHQ-Wrinkle failed; Gabor fallback was used. "
                f"Error: {error}"
            )

        # 6. Calculate regional wrinkle scores
        regions = approximate_regions(face_box)

        # Only valid BiSeNet skin + nose pixels count
        # when calculating wrinkle density.
        valid_skin_mask = np.where(
            (parsing_result["mask"] == 1)
            | (parsing_result["mask"] == 10),
            1,
            0,
        ).astype(np.uint8)

        scores = score_regions(
            wrinkle_mask,
            regions,
            valid_skin_mask,
        )

        whole_face_density = whole_face_wrinkle_density(
            wrinkle_mask,
            valid_skin_mask,
        )

        # Run SMIRK separately so it cannot interrupt wrinkle analysis.
        try:
            smirk_result = self.smirk.analyze(face)
        except Exception as error:
            smirk_result = {
                "enabled": self.smirk.enabled,
                "status": f"SMIRK inference failed: {error}",
            }

        return {
            "quality": quality,

            "face": {
                "x": int(x),
                "y": int(y),
                "width": int(w),
                "height": int(h),
            },

            "face_parsing": {
                "status": parsing_result["status"],
                "mask_shape": parsing_result.get("mask_shape"),
                "class_names_found": parsing_result.get(
                    "class_names_found"
                ),
            },

            "whole_face_wrinkle_density": whole_face_density,

            "regions": scores,
            "smirk": smirk_result,

            "notes": [
                "Research prototype; not a clinical measurement.",
                wrinkle_status,
                smirk_result["status"],
                parsing_result["status"],
            ],
        }





