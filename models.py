from __future__ import annotations

from datetime import datetime
from typing import List, Literal, Optional
from pydantic import BaseModel, Field


class CreativeMetrics(BaseModel):
    creative_id: str
    ctr: float = 0
    conversions: int = 0
    impressions: int = 0
    winner: bool = False


class Creative(BaseModel):
    id: str
    file_path: str
    metrics: Optional[CreativeMetrics] = None
    description: Optional[str] = None


class Brief(BaseModel):
    text: str
    language: str = "uk"
    tone: str = "motivational"
    changes: List[str] = Field(default_factory=list)
    count: int = 3


class AnalysisResult(BaseModel):
    creative_id: str
    background_desc: str
    text_elements: List[str]
    colors: List[str]
    cta: str
    layout_style: str
    winner_hypothesis: Optional[str] = None


class CopyVariant(BaseModel):
    headline: str
    subheadline: str
    cta: str
    tone: str


class GenerationRequest(BaseModel):
    mode: Literal["analysis", "variation", "direct"]
    creatives: List[Creative] = Field(default_factory=list)
    brief: Brief
    session_id: Optional[str] = None


class GenerationResult(BaseModel):
    session_id: str
    mode: str
    output_files: List[str] = Field(default_factory=list)
    analyses: List[AnalysisResult] = Field(default_factory=list)
    copies: List[CopyVariant] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=datetime.utcnow)


class SessionLog(BaseModel):
    session_id: str
    request: GenerationRequest
    result: Optional[GenerationResult] = None
    status: str = "pending"
    error: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.utcnow)
    updated_at: datetime = Field(default_factory=datetime.utcnow)
