"""Experimental expression-aware comparison for Agel."""

import math
import cv2
import numpy as np

from fastapi import (
    APIRouter,
    File,
    Form,
    HTTPException,
    UploadFile,
)

FFHQ_NOTE = "FFHQ-Wrinkle U-Net inference completed."

EXPRESSIONS = {
    "smile",
    "broad_smile",
    "laughing",
    "frowning",
    "furrowed_brows",
    "raised_eyebrows",
    "squinting",
    "eyes_closed",
    "surprised",
    "mouth_open",
    "pursed_lips",
    "puffed_cheeks",
    "nose_scrunched",
    "winking",
}


def rate(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None

    if not math.isfinite(number):
        return None

    if 0 <= number <= 1:
        return number

    return None


def smirk_vector(result):
    smirk = result.get("smirk") or {}

    possible_names = (
        "expression_params",
        "expression_coefficients",
        "expression_coeffs",
        "expression_parameters",
        "expression_vector",
    )

    for name in possible_names:
        values = smirk.get(name)

        if not isinstance(values, (list, tuple)):
            continue

        if len(values) != 50:
            continue

        try:
            vector = [float(x) for x in values]
        except (TypeError, ValueError):
            continue

        if all(math.isfinite(x) for x in vector):
            return vector

    return None


def compare_pair(neutral, expressive, expression_label):

    if expression_label not in EXPRESSIONS:
        raise ValueError(
            "Select a specific non-neutral expression."
        )

    for label, item in (
        ("Neutral", neutral),
        ("Expressive", expressive),
    ):
        if not item.get("face"):
            raise ValueError(
                f"{label}: face not detected."
            )

        if FFHQ_NOTE not in (item.get("notes") or []):
            raise ValueError(
                f"{label}: trained FFHQ inference not confirmed."
            )

        if (item.get("quality") or {}).get("passed") is not True:
            raise ValueError(
                f"{label}: image quality did not pass."
            )

    # Compare actual SMIRK expression vectors.
    a = smirk_vector(neutral)
    b = smirk_vector(expressive)

    if a is None or b is None:
        neutral_keys = sorted(
            (neutral.get("smirk") or {}).keys()
        )

        expressive_keys = sorted(
            (expressive.get("smirk") or {}).keys()
        )

        raise ValueError(
            "Both results need a numeric 50-value "
            "SMIRK expression vector. "
            f"Available SMIRK fields: "
            f"neutral={neutral_keys}; "
            f"expressive={expressive_keys}"
        )

    expression_distance = math.dist(a, b)

    def change(first, second):
        x = rate(first)
        y = rate(second)

        if x is None or y is None:
            return None

        return {
            "neutral_percent": round(x * 100, 4),
            "expressive_percent": round(y * 100, 4),
            "change_percentage_points": round(
                (y - x) * 100, 4
            ),
        }

    overall = change(
        neutral.get("whole_face_wrinkle_density"),
        expressive.get("whole_face_wrinkle_density"),
    )

    if overall is None:
        raise ValueError(
            "Invalid whole-face wrinkle density."
        )

    # Compare corresponding facial regions.
    neutral_regions = neutral.get("regions") or {}
    expressive_regions = expressive.get("regions") or {}

    regions = []

    matching_regions = (
        neutral_regions.keys() &
        expressive_regions.keys()
    )

    for name in sorted(matching_regions):
        left = neutral_regions[name]
        right = expressive_regions[name]

        if not isinstance(left, dict):
            continue

        if not isinstance(right, dict):
            continue

        result = change(
            left.get("wrinkle_density"),
            right.get("wrinkle_density"),
        )

        if result is not None:
            regions.append({
                "region": name,
                **result,
            })

    return {
        "research_status": "exploratory_not_validated",
        "same_person": "user_confirmed",
        "expression_label": expression_label,

        "smirk": {
            "expression_vector_distance_l2": round(
                expression_distance, 6
            ),
            "note": (
                "Raw parameter distance, not a calibrated "
                "expression intensity score."
            ),
        },

        "whole_face": overall,
        "regions": regions,

        "interpretation": (
            "Expression-associated measurement differences. "
            "This does not establish which wrinkles are "
            "permanent or dynamic."
        ),

        "next_step": (
            "Repeat matched neutral and expressive photos, "
            "then validate spatially aligned wrinkle-mask "
            "persistence."
        ),
    }


async def decode_upload(file):
    raw = await file.read()

    if not raw:
        raise HTTPException(
            status_code=400,
            detail="Empty image file.",
        )

    image = cv2.imdecode(
        np.frombuffer(raw, dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )

    if image is None:
        raise HTTPException(
            status_code=400,
            detail="Could not decode image.",
        )

    return image


def make_expression_router(pipeline):
    router = APIRouter(
        prefix="/research",
        tags=["Research"],
    )

    @router.post("/expression-compare")
    async def expression_compare(
        neutral_file: UploadFile = File(...),
        expressive_file: UploadFile = File(...),
        expression_label: str = Form(...),
        same_person_confirmed: bool = Form(False),
    ):
        if not same_person_confirmed:
            raise HTTPException(
                status_code=422,
                detail=(
                    "Confirm both photos show the same person."
                ),
            )

        label = expression_label.strip().lower()

        if label not in EXPRESSIONS:
            raise HTTPException(
                status_code=422,
                detail="Choose a specific expressive label.",
            )

        neutral_image = await decode_upload(neutral_file)
        expressive_image = await decode_upload(expressive_file)

        # Reuse the existing Agel AI pipeline.
        neutral_result = pipeline.analyze(neutral_image)
        expressive_result = pipeline.analyze(expressive_image)

        try:
            return compare_pair(
                neutral_result,
                expressive_result,
                label,
            )

        except ValueError as error:
            raise HTTPException(
                status_code=422,
                detail=str(error),
            ) from error

    return router