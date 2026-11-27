# 🕵️ Fake Job Detector (AI/ML + FastAPI + Streamlit)

Detects fraudulent job postings using NLP + machine learning, exposes the model through a **FastAPI** REST API,
and gives users a **Streamlit** web app with probability, red flags and explanations.

## Project structure
```
fake-job-detector/
├── data/generate_sample_data.py   # makes a synthetic data/jobs.csv (or use the real Kaggle EMSCAD data)
├── src/
│   ├── config.py                  # paths, threshold, constants
│   ├── features.py                # text cleaning, 21 numeric scam signals, rule-based red flags
│   ├── train.py                   # trains + evaluates + saves model
│   └── predict.py                 # loads model, predicts, explains
├── api/
│   ├── main.py                    # FastAPI app (/predict, /predict/batch, /metrics, /health)
│   └── schemas.py                 # Pydantic request/response models
├── app/streamlit_app.py           # Streamlit UI (talks to the API)
├── tests/test_core.py             # pytest tests (features, model, API)
├── models/                        # model.joblib + metrics.json (created by training)
└── requirements.txt
```

## Quick start
```bash
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

python data/generate_sample_data.py --rows 4000        # creates data/jobs.csv (skip if you use Kaggle data)
python -m src.train                                    # trains and saves models/model.joblib

# Terminal 1 - backend
uvicorn api.main:app --reload --port 8000              # docs at http://localhost:8000/docs
# Terminal 2 - frontend
streamlit run app/streamlit_app.py                     # opens http://localhost:8501
```

## Use the REAL dataset (recommended)
Download **"Real / Fake Job Posting Prediction"** (EMSCAD) from Kaggle, save it as `data/jobs.csv` (or pass `--data`),
then run `python -m src.train`. Column names already match (`title, description, company_profile, requirements,
benefits, telecommuting, has_company_logo, has_questions, fraudulent, ...`). The real data is much harder than the
synthetic data, so expect a lower F1 – that is normal.

## How it works
| Step | What happens |
|------|--------------|
| 1. Input | Form/CSV → JSON → `POST /predict` |
| 2. Validation | Pydantic checks fields (422 error if invalid) |
| 3. Cleaning | lower-case, URLs → `urltoken`, e-mails → `emailtoken`, numbers & punctuation removed |
| 4. Numeric signals | missing company profile, free e-mail (gmail/yahoo), WhatsApp/Telegram, scam-phrase count, money mentions, caps ratio, lengths, logo/questions flags … |
| 5. Vectorising | TF-IDF (1–2 grams, 20k features) for text + StandardScaler for numeric signals |
| 6. Model | Logistic Regression, `class_weight="balanced"` (fake jobs are the minority class) |
| 7. Decision | probability ≥ 0.5 → FAKE; risk LOW / MEDIUM (≥0.4) / HIGH (≥0.7) |
| 8. Explanation | contribution = coefficient × value → top words/signals pushing toward fake or genuine; plus rule-based red flags |

`python -m src.train --model rf` trains a Random Forest instead (no word-level explanation, because it has no coefficients).

## API examples
```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{
  "title": "Online Typist",
  "description": "Earn $500 per day, no experience needed. Pay a registration fee. WhatsApp us now!"
}'
curl http://localhost:8000/metrics
```
Response (shortened): `{"fake_probability": 0.99, "label": "FAKE", "risk_level": "HIGH", "red_flags": [...], "top_fake_indicators": [...]}`

## Evaluation (on synthetic data, 800 held-out rows)
Accuracy ≈ 0.98, fake-class precision ≈ 0.99, recall ≈ 0.88, F1 ≈ 0.93, ROC-AUC ≈ 0.93.
These come from template-generated data and are **not** real-world performance; re-train on EMSCAD and report those numbers.

## Why these choices (good for viva / interviews)
- **Imbalanced data** → class weights + F1/recall/PR-AUC instead of plain accuracy.
- **Hybrid features** → TF-IDF captures vocabulary; engineered features capture metadata scammers leave behind.
- **Interpretable model** → Logistic Regression lets us show *why* a posting was flagged.
- **Shared feature code** → `build_features` is used in both training and serving, preventing train/serve skew.
- **Model loaded once** at API start-up through FastAPI's lifespan hook.

## Ideas to extend
1. Replace TF-IDF with sentence embeddings (e.g. `sentence-transformers`) or fine-tune DistilBERT.
2. Tune the threshold on a validation set to hit a target recall; add SMOTE or focal-loss experiments.
3. Check company domain age / WHOIS and verify the company on LinkedIn.
4. Add a user-feedback button, store feedback in a DB and retrain periodically.
5. Dockerise (`api` + `streamlit` services in docker-compose) and deploy to Render / Streamlit Cloud.

## Limitations
Decision-support only. Models trained on one dataset can miss new scam styles; always verify the employer independently.
