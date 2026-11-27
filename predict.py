"""Loads the trained pipeline and turns a job posting into a verdict + explanation."""
import json
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd

from .config import METRICS_PATH, MODEL_PATH, THRESHOLD
from .features import NUMERIC_COLS, build_features, find_red_flags

NUM_LABELS = {
    "missing_company_profile": "company profile missing", "missing_requirements": "requirements missing",
    "missing_benefits": "benefits missing", "has_salary": "salary listed",
    "telecommuting": "remote/telecommute", "has_company_logo": "has company logo",
    "has_questions": "has screening questions", "n_emails": "e-mail addresses in text",
    "n_urls": "URLs in text", "n_phones": "phone numbers in text", "free_email": "free e-mail (gmail/yahoo...)",
    "messaging_app": "WhatsApp/Telegram mention", "n_money_mentions": "money amounts mentioned",
    "n_exclamations": "exclamation marks", "caps_ratio": "share of CAPITAL letters",
    "scam_phrase_count": "known scam phrases", "log_len_title": "title length",
    "log_len_company_profile": "company profile length", "log_len_description": "description length",
    "log_len_requirements": "requirements length", "log_len_benefits": "benefits length",
}


def risk_level(p: float) -> str:
    return "HIGH" if p >= 0.70 else "MEDIUM" if p >= 0.40 else "LOW"


class JobFraudDetector:
    def __init__(self, model_path=MODEL_PATH):
        self.pipe = joblib.load(model_path)
        self.pre = self.pipe.named_steps["pre"]
        self.clf = self.pipe.named_steps["clf"]
        self.names = self.pre.get_feature_names_out()

    # ---------------------------------------------------------------- scoring
    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.pipe.predict_proba(build_features(df))[:, 1]

    def predict_one(self, post: dict, explain: bool = True) -> dict:
        df = pd.DataFrame([post])
        feats = build_features(df)
        p = float(self.pipe.predict_proba(feats)[0, 1])
        result = {
            "fake_probability": round(p, 4),
            "label": "FAKE" if p >= THRESHOLD else "GENUINE",
            "risk_level": risk_level(p),
            "red_flags": find_red_flags(post),
        }
        if explain:
            result["top_fake_indicators"], result["top_genuine_indicators"] = self._explain(feats)
        return result

    # ------------------------------------------------------------ explanation
    def _explain(self, feats: pd.DataFrame, k: int = 8):
        """Contribution of each feature = coefficient * feature value (Logistic Regression only)."""
        if not hasattr(self.clf, "coef_"):
            return [], []
        x = self.pre.transform(feats)
        contrib = np.asarray(x.multiply(self.clf.coef_[0]).todense()).ravel() if hasattr(x, "multiply") \
            else x[0] * self.clf.coef_[0]
        # Only show numeric signals that are actually PRESENT in this posting
        # (a standardised 0 would otherwise look like evidence, e.g. "no WhatsApp mention").
        row = feats.iloc[0]
        for i, n in enumerate(self.names):
            if n.startswith("num__"):
                col = n.replace("num__", "")
                if col.startswith("log_len_") or row[col] == 0:
                    contrib[i] = 0.0
        order = np.argsort(contrib)
        def label(i):
            n = self.names[i]
            return n.replace("tfidf__", "word: ") if n.startswith("tfidf__") else \
                "signal: " + NUM_LABELS.get(n.replace("num__", ""), n)
        fake = [{"feature": label(i), "weight": round(float(contrib[i]), 3)} for i in order[::-1][:k] if contrib[i] > 0]
        real = [{"feature": label(i), "weight": round(float(contrib[i]), 3)} for i in order[:k] if contrib[i] < 0]
        return fake, real


@lru_cache(maxsize=1)
def get_detector() -> JobFraudDetector:
    return JobFraudDetector()


def load_metrics() -> dict:
    return json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
