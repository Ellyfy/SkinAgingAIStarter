import cv2
import numpy as np


def wrinkle_proxy_mask(face_bgr: np.ndarray) -> np.ndarray:
    """Classical Gabor baseline; not the final learned wrinkle model."""
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    responses = []

    for theta in np.linspace(0, np.pi, 8, endpoint=False):
        kernel = cv2.getGaborKernel(
            (17, 17),
            3.2,
            float(theta),
            8.0,
            0.5,
            0,
            ktype=cv2.CV_32F,
        )

        responses.append(
            np.abs(
                cv2.filter2D(
                    gray.astype(np.float32),
                    cv2.CV_32F,
                    kernel,
                )
            )
        )

    response = np.max(
        np.stack(responses),
        axis=0,
    )

    threshold = float(
        np.percentile(response, 93.0)
    )

    mask = (
        response >= threshold
    ).astype(np.uint8)

    return cv2.morphologyEx(
        mask,
        cv2.MORPH_OPEN,
        np.ones((2, 2), np.uint8),
    )


def score_regions(mask, regions, valid_mask=None):
    h, w = mask.shape[:2]
    full_area = max(1, h * w)

    out = {}

    for name, (x1, y1, x2, y2) in regions.items():
        roi = mask[y1:y2, x1:x2]
        area = int(roi.size)

        if area == 0:
            density = 0.0

        elif valid_mask is not None:
            valid_roi = valid_mask[y1:y2, x1:x2]
            valid_pixels = valid_roi > 0
            valid_count = int(valid_pixels.sum())

            if valid_count == 0:
                density = 0.0
            else:
                density = float(
                    roi[valid_pixels].mean()
                )

        else:
            density = float(roi.mean())

        out[name] = {
            "wrinkle_density": round(
                density,
                4,
            ),

            "relative_area": round(
                area / full_area,
                4,
            ),
        }

    return out


def whole_face_wrinkle_density(mask, valid_mask=None):
    """
    Fraction of valid facial skin pixels predicted as wrinkle.
    Example: 0.035 = 3.5% of valid facial skin pixels.
    """

    if valid_mask is None:
        valid_pixels = np.ones(
            mask.shape[:2],
            dtype=bool,
        )
    else:
        valid_pixels = valid_mask > 0

    valid_count = int(valid_pixels.sum())

    if valid_count == 0:
        return 0.0

    density = float(
        mask[valid_pixels].mean()
    )

    return round(density, 4)


def overall_score(region_scores):
    """
    Legacy regional-average metric.
    Kept temporarily for backward compatibility.
    """
    if not region_scores:
        return 0.0

    return round(
        float(
            np.mean(
                [
                    value["wrinkle_density"]
                    for value in region_scores.values()
                ]
            )
        ),
        4,
    )
