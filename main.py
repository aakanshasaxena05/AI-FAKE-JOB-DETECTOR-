"""
FastAPI backend.   Run:  uvicorn api.main:app --reload --port 8000
Interactive docs:       http://localhost:8000/docs
"""
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from src.config import MODEL_PATH, THRESHOLD
from src.features import find_red_flags
from src.predict import JobFraudDetector, load_metrics, risk_level

from .schemas import BatchItem, BatchRequest, BatchResponse, JobPosting, Prediction

state: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the model once at start-up (not on every request)
    if MODEL_PATH.exists():
        state["detector"] = JobFraudDetector()
    yield
    state.clear()


app = FastAPI(title="Fake Job Detector API", version="1.0.0",
              description="Predicts whether a job posting is fraudulent using TF-IDF + engineered signals + Logistic Regression.",
              lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def detector() -> JobFraudDetector:
    if "detector" not in state:
        raise HTTPException(503, "Model not trained yet. Run:  python -m src.train")
    return state["detector"]


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": "detector" in state, "threshold": THRESHOLD}


@app.get("/metrics")
def metrics():
    m = load_metrics()
    if not m:
        raise HTTPException(404, "No metrics found. Train the model first.")
    return m


@app.post("/predict", response_model=Prediction)
def predict(job: JobPosting):
    return detector().predict_one(job.model_dump())


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(req: BatchRequest):
    det = detector()
    df = pd.DataFrame([j.model_dump() for j in req.jobs])
    probs = det.predict_proba(df)
    items = [
        BatchItem(index=i, title=j.title, fake_probability=round(float(p), 4),
                  label="FAKE" if p >= THRESHOLD else "GENUINE", risk_level=risk_level(float(p)),
                  red_flag_count=len(find_red_flags(j.model_dump())))
        for i, (j, p) in enumerate(zip(req.jobs, probs))
    ]
    return BatchResponse(count=len(items), fake_count=sum(x.label == "FAKE" for x in items), results=items)
