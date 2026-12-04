from pydantic import BaseModel, Field
from typing import Dict, List, Optional


class ImageQuality(BaseModel):
    width: int
    height: int
    brightness: float
    blur_variance: float
    passed: bool
    warnings: List[str] = Field(default_factory=list)


class FaceBox(BaseModel):
    x: int
    y: int
    width: int
    height: int


class RegionScore(BaseModel):
    wrinkle_density: float
    relative_area: float


class FaceParsingResult(BaseModel):
    status: str
    mask_shape: Optional[List[int]] = None
    class_names_found: Optional[List[str]] = None


class SmirkResult(BaseModel):
    enabled: bool
    status: str
    device: Optional[str] = None
    landmarks_detected: Optional[int] = None
    expression_params: Optional[List[float]] = None
    jaw_params: Optional[List[float]] = None
    eyelid_params: Optional[List[float]] = None
    pose_params: Optional[List[float]] = None


class AnalysisResponse(BaseModel):
    quality: ImageQuality
    face: Optional[FaceBox]
    face_parsing: Optional[FaceParsingResult] = None
    whole_face_wrinkle_density: float
    regions: Dict[str, RegionScore]
    smirk: Optional[SmirkResult] = None
    notes: List[str] = Field(default_factory=list)
