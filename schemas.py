"""Pydantic models = automatic request validation + auto-generated API docs."""
from typing import Optional
from pydantic import BaseModel, Field


class JobPosting(BaseModel):
    title: str = Field(..., min_length=2, examples=["Work From Home Data Entry"])
    description: str = Field(..., min_length=10, examples=["Earn $500 per day, no experience needed..."])
    company_profile: Optional[str] = ""
    requirements: Optional[str] = ""
    benefits: Optional[str] = ""
    location: Optional[str] = ""
    salary_range: Optional[str] = ""
    employment_type: Optional[str] = ""
    telecommuting: int = Field(0, ge=0, le=1)
    has_company_logo: int = Field(0, ge=0, le=1)
    has_questions: int = Field(0, ge=0, le=1)


class RedFlag(BaseModel):
    severity: str
    flag: str
    detail: str


class Indicator(BaseModel):
    feature: str
    weight: float


class Prediction(BaseModel):
    fake_probability: float
    label: str
    risk_level: str
    red_flags: list[RedFlag]
    top_fake_indicators: list[Indicator] = []
    top_genuine_indicators: list[Indicator] = []


class BatchRequest(BaseModel):
    jobs: list[JobPosting] = Field(..., min_length=1, max_length=500)


class BatchItem(BaseModel):
    index: int
    title: str
    fake_probability: float
    label: str
    risk_level: str
    red_flag_count: int


class BatchResponse(BaseModel):
    count: int
    fake_count: int
    results: list[BatchItem]
