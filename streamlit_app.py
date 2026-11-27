"""
Streamlit frontend (talks to the FastAPI backend over HTTP).
Run:  streamlit run app/streamlit_app.py
Set API_URL if the backend is not on localhost:8000.
"""
import os

import pandas as pd
import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Fake Job Detector", page_icon="🕵️", layout="wide")

SAMPLES = {
    "Scam example": dict(
        title="Work From Home Data Entry - Earn $500/day!!!",
        description="No experience needed! Earn up to $500 per day from home. Pay a small registration fee of Rs 2000 "
                    "to receive your login kit. Contact us on WhatsApp or email quickjobs.hr22@gmail.com. Hurry, limited seats!",
        company_profile="", requirements="", benefits="", location="Remote", salary_range="$3000-$5000",
        employment_type="Part-time", telecommuting=1, has_company_logo=0, has_questions=0),
    "Genuine example": dict(
        title="Data Analyst",
        description="You will collaborate with cross-functional teams to analyse business requirements, build dashboards "
                    "and present insights to leadership. Reports to the Head of Analytics.",
        company_profile="Finlytics Solutions is a well established firm serving clients across industries with more than 800 employees.",
        requirements="Bachelor's degree and 3+ years of experience. Skills: SQL, Python, Tableau.",
        benefits="Health insurance, paid time off, learning budget", location="Bengaluru, IN", salary_range="12-18 LPA",
        employment_type="Full-time", telecommuting=0, has_company_logo=1, has_questions=1),
}
FIELDS = ["title", "description", "company_profile", "requirements", "benefits", "location",
          "salary_range", "employment_type", "telecommuting", "has_company_logo", "has_questions"]

TEXT_KEYS = FIELDS[:8]
for k in TEXT_KEYS:  # initialise widget state once
    st.session_state.setdefault(k, "")
for k in ("telecommuting_cb", "logo_cb", "q_cb"):
    st.session_state.setdefault(k, False)


def load_sample(name):
    d = SAMPLES[name]
    for k in TEXT_KEYS:
        st.session_state[k] = d[k]
    st.session_state["telecommuting_cb"] = bool(d["telecommuting"])
    st.session_state["logo_cb"] = bool(d["has_company_logo"])
    st.session_state["q_cb"] = bool(d["has_questions"])


def api(method, path, **kw):
    try:
        r = requests.request(method, f"{API_URL}{path}", timeout=60, **kw)
        r.raise_for_status()
        return r.json()
    except requests.ConnectionError:
        st.error(f"Cannot reach the API at {API_URL}. Start it with:  uvicorn api.main:app --port 8000")
    except requests.HTTPError as e:
        st.error(f"API error {e.response.status_code}: {e.response.text[:300]}")
    return None


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.title("🕵️ Fake Job Detector")
    st.caption("TF-IDF + engineered scam signals + Logistic Regression, served by FastAPI.")
    health = None
    try:
        health = requests.get(f"{API_URL}/health", timeout=3).json()
    except Exception:
        pass
    if health and health.get("model_loaded"):
        st.success("API online · model loaded")
    elif health:
        st.warning("API online · model NOT trained")
    else:
        st.error("API offline")
    st.markdown("**Tip:** a genuine employer never asks you to pay money, share bank details or move to WhatsApp before an interview.")

tab1, tab2, tab3, tab4 = st.tabs(["🔍 Check a job", "📂 Batch (CSV)", "📊 Model performance", "ℹ️ How it works"])

# --------------------------------------------------------------- single check
with tab1:
    c1, c2 = st.columns([3, 2], gap="large")
    with c1:
        b1, b2, _ = st.columns([1, 1, 3])
        b1.button("Load scam sample", on_click=load_sample, args=("Scam example",))
        b2.button("Load genuine sample", on_click=load_sample, args=("Genuine example",))
        st.text_input("Job title *", key="title")
        st.text_area("Job description *", key="description", height=160)
        st.text_area("Company profile", key="company_profile", height=80)
        st.text_area("Requirements", key="requirements", height=80)
        st.text_area("Benefits", key="benefits", height=60)
        a, b, c = st.columns(3)
        a.text_input("Location", key="location")
        b.text_input("Salary range", key="salary_range")
        c.selectbox("Employment type", ["", "Full-time", "Part-time", "Contract", "Other"], key="employment_type")
        x, y, z = st.columns(3)
        x.checkbox("Remote / telecommuting", key="telecommuting_cb")
        y.checkbox("Has company logo", key="logo_cb")
        z.checkbox("Has screening questions", key="q_cb")
        go = st.button("Analyse posting", type="primary", use_container_width=True)

    with c2:
        if go:
            payload = {k: st.session_state[k] for k in TEXT_KEYS}
            payload.update(telecommuting=int(st.session_state["telecommuting_cb"]),
                           has_company_logo=int(st.session_state["logo_cb"]),
                           has_questions=int(st.session_state["q_cb"]))
            if len(payload["title"].strip()) < 2 or len(payload["description"].strip()) < 10:
                st.warning("Please enter at least a title and a description (10+ characters).")
            elif (res := api("POST", "/predict", json=payload)):
                p = res["fake_probability"]
                (st.error if res["risk_level"] == "HIGH" else st.warning if res["risk_level"] == "MEDIUM" else st.success)(
                    f"**{res['label']}** · {res['risk_level']} risk")
                st.metric("Probability this job is fake", f"{p:.1%}")
                st.progress(min(max(p, 0.0), 1.0))

                st.subheader("🚩 Red flags")
                if res["red_flags"]:
                    icon = {"high": "🔴", "medium": "🟠", "low": "🟡"}
                    for f in sorted(res["red_flags"], key=lambda f: ["high", "medium", "low"].index(f["severity"])):
                        st.markdown(f"{icon[f['severity']]} **{f['flag']}**  \n{f['detail']}")
                else:
                    st.write("No rule-based red flags found.")

                st.subheader("🧠 Why the model decided this")
                i1, i2 = st.columns(2)
                i1.markdown("**Pushes toward FAKE**")
                for it in res["top_fake_indicators"][:6] or [{"feature": "–", "weight": 0}]:
                    i1.write(f"• {it['feature']}  `+{it['weight']}`" if it["weight"] else "• –")
                i2.markdown("**Pushes toward GENUINE**")
                for it in res["top_genuine_indicators"][:6] or [{"feature": "–", "weight": 0}]:
                    i2.write(f"• {it['feature']}  `{it['weight']}`" if it["weight"] else "• –")
                st.caption("This is a decision-support tool, not proof. Always verify the company independently.")
        else:
            st.info("Fill in the form (or load a sample) and click **Analyse posting**.")

# ---------------------------------------------------------------------- batch
with tab2:
    st.write("Upload a CSV with at least **title** and **description** columns "
             "(optional: company_profile, requirements, benefits, location, salary_range, employment_type, "
             "telecommuting, has_company_logo, has_questions).")
    up = st.file_uploader("CSV file", type="csv")
    if up is not None:
        df = pd.read_csv(up).fillna("")
        st.dataframe(df.head(), use_container_width=True)
        if not {"title", "description"} <= set(df.columns):
            st.error("CSV must contain 'title' and 'description' columns.")
        elif st.button("Score all rows"):
            cols = [c for c in FIELDS if c in df.columns]
            jobs = df[cols].head(500).to_dict("records")
            for j in jobs:
                for k in ("telecommuting", "has_company_logo", "has_questions"):
                    if k in j:
                        j[k] = int(j[k] or 0)
            res = api("POST", "/predict/batch", json={"jobs": jobs})
            if res:
                out = pd.DataFrame(res["results"])
                m1, m2 = st.columns(2)
                m1.metric("Postings scored", res["count"])
                m2.metric("Flagged as FAKE", res["fake_count"])
                st.dataframe(out.sort_values("fake_probability", ascending=False), use_container_width=True)
                st.download_button("Download results", out.to_csv(index=False), "fake_job_results.csv", "text/csv")

# -------------------------------------------------------------------- metrics
with tab3:
    m = api("GET", "/metrics")
    if m:
        st.caption(f"Model: **{m['model']}** · trained on {m['n_train']} rows · tested on {m['n_test']} unseen rows · threshold {m['threshold']}")
        cols = st.columns(5)
        for col, key in zip(cols, ["accuracy", "precision", "recall", "f1", "roc_auc"]):
            col.metric(key.replace("_", " ").title(), f"{m[key]:.3f}")
        cm = m["confusion_matrix"]
        st.subheader("Confusion matrix")
        st.table(pd.DataFrame([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]],
                              index=["Actually genuine", "Actually fake"], columns=["Predicted genuine", "Predicted fake"]))
        st.write(f"Cross-validated F1: **{m['cv_f1_mean']:.3f} ± {m['cv_f1_std']:.3f}**")
        st.info("**Precision** = of postings flagged fake, how many really were. **Recall** = of all fake postings, how many were caught. "
                "For this problem recall matters most: a missed scam hurts a job seeker.")

# ----------------------------------------------------------------------- docs
with tab4:
    st.markdown("""
### Pipeline
1. **Input** – the Streamlit form (or CSV) sends JSON to the FastAPI `/predict` endpoint.
2. **Validation** – Pydantic checks required fields and types.
3. **Feature engineering** – all text fields are merged and cleaned (lower-case, URLs/e-mails → tokens, punctuation removed) and
   21 numeric signals are computed: missing company profile, free e-mail used, WhatsApp/Telegram mention,
   scam-phrase count, money mentions, ALL-CAPS ratio, text lengths, etc.
4. **Vectorisation** – TF-IDF with 1–2 word n-grams for the text, standard scaling for the numeric signals.
5. **Classifier** – Logistic Regression with `class_weight="balanced"` because fake postings are rare.
6. **Explanation** – each feature's contribution = coefficient × value, so the user sees *which words and signals* drove the score.
7. **Rule engine** – independent red-flag rules explain the post in plain English.
8. **Output** – probability, label (threshold 0.5), risk level (LOW < 0.4 ≤ MEDIUM < 0.7 ≤ HIGH), red flags and explanations.
""")
