"""
Train the fake-job classifier.

    python -m src.train                       # uses data/jobs.csv, Logistic Regression
    python -m src.train --model rf            # Random Forest instead
    python -m src.train --data path/to/fake_job_postings.csv

Pipeline:  raw postings -> build_features -> [TF-IDF(text) | StandardScaler(numeric)] -> classifier
Class imbalance (few fakes, many genuine) is handled with class_weight="balanced".
"""
import argparse
import json
import time

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import DATA_PATH, METRICS_PATH, MODEL_PATH, RANDOM_STATE, TARGET, THRESHOLD
from .features import NUMERIC_COLS, build_features


def make_pipeline(model: str = "lr") -> Pipeline:
    pre = ColumnTransformer([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_df=0.9,
                                  sublinear_tf=True, stop_words="english", max_features=20000), "text"),
        ("num", StandardScaler(), NUMERIC_COLS),
    ])
    if model == "rf":
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced_subsample",
                                     n_jobs=-1, random_state=RANDOM_STATE)
    else:
        clf = LogisticRegression(C=0.3, class_weight="balanced", max_iter=2000, random_state=RANDOM_STATE)
    return Pipeline([("pre", pre), ("clf", clf)])


def evaluate(pipe: Pipeline, X, y) -> dict:
    proba = pipe.predict_proba(X)[:, 1]
    pred = (proba >= THRESHOLD).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {
        "accuracy": float((pred == y).mean()),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred)),
        "f1": float(f1_score(y, pred)),
        "roc_auc": float(roc_auc_score(y, proba)),
        "pr_auc": float(average_precision_score(y, proba)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA_PATH))
    ap.add_argument("--model", choices=["lr", "rf"], default="lr")
    a = ap.parse_args()

    print(f"[1/5] Loading {a.data}")
    df = pd.read_csv(a.data)
    df = df.dropna(subset=[TARGET])
    y = df[TARGET].astype(int).values
    print(f"      {len(df)} rows | fake = {y.sum()} ({y.mean():.1%})")

    print("[2/5] Engineering features")
    X = build_features(df)

    print("[3/5] Train/test split (80/20, stratified)")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

    print(f"[4/5] Training ({a.model})")
    pipe = make_pipeline(a.model)
    t0 = time.time()
    cv = cross_val_score(pipe, X_tr, y_tr, cv=StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE),
                         scoring="f1", n_jobs=1)
    pipe.fit(X_tr, y_tr)
    print(f"      5-fold CV F1 = {cv.mean():.3f} +/- {cv.std():.3f}  ({time.time() - t0:.1f}s)")

    print("[5/5] Evaluating on the held-out test set")
    metrics = evaluate(pipe, X_te, y_te)
    metrics.update({"model": "LogisticRegression" if a.model == "lr" else "RandomForest",
                    "cv_f1_mean": float(cv.mean()), "cv_f1_std": float(cv.std()),
                    "n_train": int(len(X_tr)), "n_test": int(len(X_te)), "threshold": THRESHOLD})
    print(classification_report(y_te, (pipe.predict_proba(X_te)[:, 1] >= THRESHOLD).astype(int),
                                target_names=["genuine", "fake"], digits=3))
    print("ROC-AUC:", round(metrics["roc_auc"], 4), "| PR-AUC:", round(metrics["pr_auc"], 4))

    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    print(f"Saved model -> {MODEL_PATH}\nSaved metrics -> {METRICS_PATH}")


if __name__ == "__main__":
    main()
