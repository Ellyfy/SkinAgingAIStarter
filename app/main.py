"""Agel FastAPI application with profile-aware history."""

from pathlib import Path

import cv2
import numpy as np

from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Query,
    UploadFile,
)

from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .pipeline import SkinAgingPipeline
from .schemas import AnalysisResponse

from .history_store import (
    assign_analysis_to_profile,
    create_profile,
    delete_analysis,
    list_analyses,
    list_profiles,
    save_analysis,
)


app = FastAPI(
    title="Expression-Aware Skin Aging AI",
    version="0.1.0",
    description="Research prototype; not a medical diagnostic system.",
)

pipeline = SkinAgingPipeline()


class ProfileCreate(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class ProfileAssignment(BaseModel):
    profile_id: int | None = Field(..., ge=1)


def _save_or_422(analysis, expression_label, profile_id):
    try:
        return save_analysis(
            analysis,
            expression_label=expression_label,
            profile_id=profile_id,
        )

    except (ValueError, KeyError, TypeError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error


async def _read_image(file: UploadFile):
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


@app.get("/health")
def health():
    return {
        "status": "ok",
        "phase": 1,
        "models": {
            "face_detector": "OpenCV Haar with MediaPipe fallback",
            "wrinkle": "FFHQ-Wrinkle U-Net with Gabor fallback",
            "smirk": (
                "enabled" if pipeline.smirk.enabled
                else "disabled"
            ),
            "face_parsing": "BiSeNet",
        },
    }


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze(file: UploadFile = File(...)):
    return pipeline.analyze(
        await _read_image(file)
    )


@app.post("/profiles", status_code=201)
def add_profile(profile: ProfileCreate):
    try:
        profile_id = create_profile(profile.name)

    except ValueError as error:
        status_code = (
            409 if "already exists" in str(error)
            else 422
        )

        raise HTTPException(
            status_code=status_code,
            detail=str(error),
        ) from error

    return {
        "id": profile_id,
        "name": profile.name.strip(),
        "status": "created",
    }


@app.get("/profiles")
def get_profiles():
    return {
        "profiles": list_profiles(),
    }


@app.post("/history", status_code=201)
def save_history(
    analysis: AnalysisResponse,
    expression_label: str = "unspecified",
    profile_id: int | None = Query(default=None, ge=1),
):
    record_id = _save_or_422(
        analysis.model_dump(),
        expression_label,
        profile_id,
    )

    return {
        "id": record_id,
        "status": "saved",
        "profile_id": profile_id,
    }


@app.get("/history")
def get_history(
    profile_id: int | None = Query(default=None, ge=1),
    expression_label: str | None = None,
    unassigned_only: bool = False,
    limit: int = Query(default=100, ge=1, le=500),
):
    try:
        analyses = list_analyses(
            profile_id=profile_id,
            expression_label=expression_label,
            unassigned_only=unassigned_only,
            limit=limit,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    return {
        "analyses": analyses,
    }


@app.patch("/history/{analysis_id}/profile")
def update_history_profile(
    analysis_id: int,
    assignment: ProfileAssignment,
):
    try:
        updated = assign_analysis_to_profile(
            analysis_id,
            assignment.profile_id,
        )

    except ValueError as error:
        raise HTTPException(
            status_code=422,
            detail=str(error),
        ) from error

    if not updated:
        raise HTTPException(
            status_code=404,
            detail="History record not found.",
        )

    return {
        "id": analysis_id,
        "profile_id": assignment.profile_id,
        "status": "updated",
    }


@app.delete("/history/{analysis_id}")
def remove_history(analysis_id: int):
    deleted = delete_analysis(analysis_id)

    if not deleted:
        raise HTTPException(
            status_code=404,
            detail="History record not found.",
        )

    return {
        "id": analysis_id,
        "status": "deleted",
    }


@app.post("/analyze-and-save", status_code=201)
async def analyze_and_save(
    file: UploadFile = File(...),
    expression_label: str = "unspecified",
    profile_id: int | None = Query(default=None, ge=1),
):
    analysis = pipeline.analyze(
        await _read_image(file)
    )

    record_id = _save_or_422(
        analysis,
        expression_label,
        profile_id,
    )

    return {
        "id": record_id,
        "status": "saved",
        "profile_id": profile_id,
        "analysis": analysis,
    }


@app.get("/dashboard", include_in_schema=False)
def dashboard():
    return FileResponse(
        Path(__file__).resolve().parent / "dashboard.html"
    )


@app.get("/manifest.webmanifest", include_in_schema=False)
def agel_asset_0():
    return FileResponse(
        Path(__file__).resolve().parent / "manifest.webmanifest",
        media_type="application/manifest+json",
    )


@app.get("/agel-icon-192.png", include_in_schema=False)
def agel_asset_1():
    return FileResponse(
        Path(__file__).resolve().parent / "agel-icon-192.png",
        media_type="image/png",
    )


@app.get("/agel-icon-512.png", include_in_schema=False)
def agel_asset_2():
    return FileResponse(
        Path(__file__).resolve().parent / "agel-icon-512.png",
        media_type="image/png",
    )


@app.get("/agel-apple-touch-icon.png", include_in_schema=False)
def agel_asset_3():
    return FileResponse(
        Path(__file__).resolve().parent / "agel-apple-touch-icon.png",
        media_type="image/png",
    )


@app.get("/service-worker.js", include_in_schema=False)
def agel_service_worker():
    return FileResponse(
        Path(__file__).resolve().parent / "service-worker.js",
        media_type="application/javascript",
        headers={
            "Service-Worker-Allowed": "/",
            "Cache-Control": "no-cache",
        },
    )

# AGEL_EXPRESSION_PAIR_V2
from .expression_interpretation import make_expression_router
app.include_router(make_expression_router(pipeline))
