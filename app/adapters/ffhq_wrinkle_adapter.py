import sys
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import torch


class FFHQWrinkleAdapter:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.model = None

        if not self.enabled:
            return

        project_root = Path(__file__).resolve().parents[2]

        repo_root = (
            project_root
            / "external"
            / "ffhq-wrinkle-dataset"
        )

        checkpoint_path = (
            repo_root
            / "pretrained_ckpt"
            / "stage2_wrinkle_finetune_unet"
            / "stage2_unet.pth"
        )

        if str(repo_root) not in sys.path:
            sys.path.insert(0, str(repo_root))

        from unet.unet_model import UNet

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.model = UNet(
            n_channels=4,
            n_classes=2,
            bilinear=True,
        ).to(self.device)

        checkpoint = torch.load(
            checkpoint_path,
            map_location=self.device,
        )

        state_dict = (
            checkpoint["model"]
            if isinstance(checkpoint, dict) and "model" in checkpoint
            else checkpoint
        )

        clean_state_dict = OrderedDict()

        for key, value in state_dict.items():
            if key.startswith("module."):
                key = key[7:]

            clean_state_dict[key] = value

        self.model.load_state_dict(clean_state_dict)
        self.model.eval()

        print(f"FFHQ-Wrinkle loaded on: {self.device}")

    def _create_texture(self, face_bgr: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(
            face_bgr,
            cv2.COLOR_BGR2GRAY,
        ).astype(np.float32)

        blurred = cv2.GaussianBlur(
            gray,
            (21, 21),
            5,
        )

        texture = (
            1.0 - gray / (1.0 + blurred)
        ) * 255.0

        return np.clip(
            texture,
            0,
            255,
        ).astype(np.uint8)

    def _create_valid_face_mask(
        self,
        parsing_result: dict,
        face_shape,
    ) -> np.ndarray:

        height, width = face_shape[:2]

        if (
            parsing_result is None
            or parsing_result.get("mask") is None
        ):
            return np.ones(
                (height, width),
                dtype=np.uint8,
            ) * 255

        parsing_mask = parsing_result["mask"]

        # FFHQ-Wrinkle preprocessing:
        # class 1 = skin
        # class 10 = nose
        valid_mask = np.where(
            (parsing_mask == 1)
            | (parsing_mask == 10),
            255,
            0,
        ).astype(np.uint8)

        return valid_mask

    @torch.no_grad()
    def predict_mask(
        self,
        face_bgr: np.ndarray,
        parsing_result: dict = None,
    ) -> np.ndarray:

        if not self.enabled:
            return np.zeros(
                face_bgr.shape[:2],
                dtype=np.uint8,
            )

        original_height, original_width = face_bgr.shape[:2]

        valid_mask = self._create_valid_face_mask(
            parsing_result,
            face_bgr.shape,
        )

        texture = self._create_texture(face_bgr)

        face_1024 = cv2.resize(
            face_bgr,
            (1024, 1024),
            interpolation=cv2.INTER_LINEAR,
        )

        texture_1024 = cv2.resize(
            texture,
            (1024, 1024),
            interpolation=cv2.INTER_LINEAR,
        )

        mask_1024 = cv2.resize(
            valid_mask,
            (1024, 1024),
            interpolation=cv2.INTER_NEAREST,
        )

        # Keep only valid face area
        masked_face = cv2.bitwise_and(
            face_1024,
            face_1024,
            mask=mask_1024,
        )

        masked_texture = cv2.bitwise_and(
            texture_1024,
            texture_1024,
            mask=mask_1024,
        )

        # OpenCV BGR -> RGB
        rgb = cv2.cvtColor(
            masked_face,
            cv2.COLOR_BGR2RGB,
        ).astype(np.float32)

        texture_float = masked_texture.astype(np.float32)

        # Match official inference normalization: [0,255] -> [-1,1]
        rgb = rgb / 255.0
        rgb = rgb * 2.0 - 1.0

        texture_float = texture_float / 255.0
        texture_float = texture_float * 2.0 - 1.0

        rgb = rgb.transpose(2, 0, 1)
        texture_float = texture_float[np.newaxis, ...]

        combined = np.concatenate(
            [rgb, texture_float],
            axis=0,
        )

        tensor = torch.tensor(
            combined,
            dtype=torch.float32,
        ).unsqueeze(0).to(self.device)

        prediction = self.model(tensor)

        wrinkle_mask = (
            prediction
            .argmax(dim=1)[0]
            .cpu()
            .numpy()
            .astype(np.uint8)
        )


        wrinkle_mask = cv2.resize(
            wrinkle_mask,
            (original_width, original_height),
            interpolation=cv2.INTER_NEAREST,
        )

        return wrinkle_mask
