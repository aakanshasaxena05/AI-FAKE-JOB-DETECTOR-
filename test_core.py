"""Run with:  pytest -q      (train the model first: python -m src.train)"""
import pytest
from src.config import MODEL_PATH
from src.features import build_features, find_red_flags, NUMERIC_COLS

FAKE = {"title": "Online Typist", "description": "Earn up to $500 per day! No experience needed. Pay a registration fee. WhatsApp or mail hr@gmail.com. Hurry!"}
REAL = {"title": "Data Analyst", "company_profile": "Finlytics Solutions is an established firm with 500 employees.",
        "description": "You will work with teams to analyse requirements and prepare reports for leadership every month.",
        "requirements": "Bachelor's degree, 3+ years, SQL and Tableau.", "benefits": "Health insurance", "has_company_logo": 1}


def test_features_shape():
    import pandas as pd
    f = build_features(pd.DataFrame([FAKE, REAL]))
    assert list(f.columns) == ["text"] + NUMERIC_COLS and len(f) == 2
    assert f.loc[0, "free_email"] == 1 and f.loc[1, "free_email"] == 0


def test_red_flags():
    assert any("money" in x["flag"].lower() for x in find_red_flags(FAKE))
    assert len(find_red_flags(REAL)) < len(find_red_flags(FAKE))


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained")
def test_model_orders_fake_above_real():
    from src.predict import get_detector
    d = get_detector()
    assert d.predict_one(FAKE)["fake_probability"] > d.predict_one(REAL)["fake_probability"]
    assert d.predict_one(FAKE)["label"] == "FAKE"


@pytest.mark.skipif(not MODEL_PATH.exists(), reason="model not trained")
def test_api():
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:
        assert c.get("/health").json()["model_loaded"] is True
        r = c.post("/predict", json=FAKE)
        assert r.status_code == 200 and r.json()["label"] == "FAKE"
        b = c.post("/predict/batch", json={"jobs": [FAKE, REAL]}).json()
        assert b["count"] == 2
        assert c.post("/predict", json={"title": "x"}).status_code == 422  # validation
