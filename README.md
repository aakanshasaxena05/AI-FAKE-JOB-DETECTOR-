
# 🕵️ Fake Job Detector

An end-to-end machine learning project that identifies potentially fraudulent job postings using **NLP, machine learning, and engineered scam indicators**. The trained model is served through a **FastAPI REST API**, with an interactive **Streamlit** web application for single-job and CSV batch analysis.

> **Important:** This is a decision-support tool, not a guarantee that a job is genuine or fraudulent. Always verify employers independently and never pay a fee to get a job.

## Features

- Predict whether a job posting is **FAKE** or **GENUINE**
- Show fake-job probability and risk level
- Highlight rule-based red flags in job postings
- Explain important fake/genuine indicators using model coefficients
- Analyse a single job posting through the Streamlit interface
- Upload a CSV for batch predictions
- Access predictions and model metrics through a REST API
- Train the model using the included sample dataset or your own compatible dataset

## Tech Stack

| Area | Tools |
|---|---|
| Programming | Python |
| Data processing | Pandas, NumPy |
| NLP / text features | Scikit-learn TF-IDF |
| Machine learning | Logistic Regression, Random Forest |
| API | FastAPI, Pydantic, Uvicorn |
| Web interface | Streamlit |
| Model persistence | Joblib |
| Testing | Pytest |

## How It Works

1. **Input:** A job posting's title, description, company profile, requirements, benefits, and additional details are submitted.
2. **Text cleaning:** Text is normalised; URLs, email addresses, numbers, and punctuation are handled by the feature-processing pipeline.
3. **Feature engineering:** The project calculates numeric signals such as missing company information, free-email usage, messaging-app references, scam-related phrases, money mentions, text length, capitalisation, and available company/job indicators.
4. **Text vectorisation:** TF-IDF converts job-posting text into numerical features using unigrams and bigrams.
5. **Model prediction:** TF-IDF features and scaled numeric signals are passed to a classifier.
6. **Risk and explanation:** The prediction includes a fake probability, label, risk level, red flags, and available indicators supporting the result.

### Model

The default model is **Logistic Regression** with balanced class weights to help account for class imbalance.

- TF-IDF: 1–2 grams, up to 20,000 features
- Numeric features: StandardScaler
- Classification threshold: `0.50`
- Alternative: Random Forest (`--model rf`)

Logistic Regression is used by default because its coefficients can help provide interpretable word-level indicators.

## Project Structure

```text
fake-job-detector/
├── api/
│   ├── __init__.py
│   ├── main.py
│   └── schemas.py
├── app/
│   └── streamlit_app.py
├── data/
│   ├── generate_sample_data.py
│   └── jobs.csv
├── models/
│   ├── model.joblib
│   └── metrics.json
├── src/
│   ├── config.py
│   ├── features.py
│   ├── predict.py
│   └── train.py
├── tests/
│   └── test_core.py
├── requirements.txt
└── README.md
```

## Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/YOUR-USERNAME/fake-job-detector.git
cd fake-job-detector
```

Replace `YOUR-USERNAME` with your GitHub username.

### 2. Create and activate a virtual environment

**Windows (PowerShell):**

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Train the model

The repository includes `data/jobs.csv`. Train the default Logistic Regression model:

```bash
python -m src.train
```

To train a Random Forest model:

```bash
python -m src.train --model rf
```

To train using another compatible CSV file:

```bash
python -m src.train --data path/to/your_dataset.csv
```

Training saves the model to `models/model.joblib` and evaluation metrics to `models/metrics.json`.

> If you want to regenerate the sample dataset, run:
>
> ```bash
> python data/generate_sample_data.py --rows 4000
> ```
>
> This replaces the existing sample CSV.

## Run the Application

Start the backend and frontend in **two separate terminals** from the project root.

### Terminal 1: Start the FastAPI backend

```bash
uvicorn api.main:app --reload --port 8000
```

- API base URL: http://localhost:8000
- Interactive API documentation: http://localhost:8000/docs
- Alternative API documentation: http://localhost:8000/redoc

### Terminal 2: Start the Streamlit frontend

```bash
streamlit run app/streamlit_app.py
```

Open the local Streamlit URL shown in your terminal, usually:

http://localhost:8501

The Streamlit app communicates with the FastAPI backend. Make sure the API is running before analysing jobs.

If your API is running at a different address, set the `API_URL` environment variable before launching Streamlit.

**Windows PowerShell:**

```powershell
$env:API_URL="http://localhost:8000"
streamlit run app/streamlit_app.py
```

**macOS / Linux:**

```bash
export API_URL="http://localhost:8000"
streamlit run app/streamlit_app.py
```

## Using the Streamlit App

The application includes these sections:

- **Check a job:** Enter job details and analyse one posting.
- **Batch (CSV):** Upload a CSV file and request predictions for multiple postings.
- **Model performance:** Review the saved model evaluation metrics.
- **How it works:** Learn about the feature engineering and prediction process.

The interface also includes example scam and genuine job postings for demonstration.

## REST API

### `GET /health`

Checks whether the API is running and whether the model is loaded.

```bash
curl http://localhost:8000/health
```

### `GET /metrics`

Returns the saved model evaluation metrics.

```bash
curl http://localhost:8000/metrics
```

### `POST /predict`

Predicts a single job posting.

Example request:

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "title": "Online Typist",
    "description": "Earn money from home. Pay a registration fee and contact us on WhatsApp.",
    "company_profile": "",
    "requirements": "",
    "benefits": "",
    "location": "Remote",
    "salary_range": "",
    "employment_type": "Part-time",
    "telecommuting": 1,
    "has_company_logo": 0,
    "has_questions": 0
  }'
```

The response contains prediction information such as `fake_probability`, `label`, `risk_level`, and red-flag or indicator details.

### `POST /predict/batch`

Accepts multiple job postings in one request and returns predictions for each posting.

See the interactive API documentation at http://localhost:8000/docs for the request schemas and full response formats.

## Model Evaluation

The currently saved evaluation metrics were obtained from a **synthetic/template-generated dataset** with 800 held-out test rows. They demonstrate the project pipeline and should not be interpreted as real-world performance.

| Metric | Result |
|---|---:|
| Accuracy | 97.88% |
| Precision (fake class) | 99.13% |
| Recall (fake class) | 87.69% |
| F1-score (fake class) | 93.06% |
| ROC-AUC | 93.38% |
| PR-AUC | 91.02% |

The saved test confusion matrix is:

| | Predicted genuine | Predicted fake |
|---|---:|---:|
| Actual genuine | 669 | 1 |
| Actual fake | 16 | 114 |

**Please retrain and report metrics on a real, appropriately split dataset before making claims about real-world accuracy.** Synthetic data can contain repeated patterns that make classification easier than it is in actual job postings.

## Dataset

The included `data/jobs.csv` is the sample dataset used with this project. The project also supports the Kaggle **Real / Fake Job Posting Prediction (EMSCAD)** dataset, provided its columns match the expected schema.

For the EMSCAD dataset:

1. Download the dataset from Kaggle.
2. Place the CSV at `data/jobs.csv` or provide its location using `--data`.
3. Confirm the target column `fraudulent` is present (`1` = fraudulent, `0` = genuine).
4. Train the model:

```bash
python -m src.train
```

Dataset source: [Real / Fake Job Posting Prediction — Kaggle](https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction)

## Run Tests

Train the model first, then run:

```bash
pytest -q
```

The tests cover feature construction, red-flag detection, model prediction ordering, and API behaviour.

## Limitations

- Results depend on the quality and representativeness of the training data.
- Scam patterns change, and the model may not recognise new tactics.
- A genuine company can have incomplete information, and a fraudulent posting can look professional.
- Probability is a model estimate, not a verified chance of fraud.
- The model does not independently verify company registration, website ownership, or recruiter identity.

Always research the company, verify the job on its official careers page, and avoid paying recruitment or registration fees.

## Future Improvements

- Train and validate on real job-posting datasets
- Tune the classification threshold using validation data
- Add sentence embeddings or transformer-based text models
- Add domain and company verification checks
- Collect user feedback and monitor model drift
- Containerise and deploy the API and frontend

## Author

**AAKANSHA SAXENA**

- GitHub: https://github.com/aakanshasaxena05/AI-FAKE-JOB-DETECTOR


If you find this project useful, feel free to ⭐ the repository!
