"""
Feature engineering shared by training AND prediction.

Two kinds of features are produced for every job posting:
  1. `text`  - one cleaned string made of title + company profile + description + ...
               (later turned into TF-IDF vectors)
  2. numeric - hand-crafted signals that scammers tend to leave behind
               (free e-mail IDs, WhatsApp/Telegram contacts, missing company info, ...)

It also contains `find_red_flags`, a transparent rule-based checker whose output
is shown to the user next to the ML prediction.
"""
import re
import numpy as np
import pandas as pd

from .config import TEXT_FIELDS

# ------------------------------------------------------------------ patterns
URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.I)
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+", re.I)
FREE_EMAIL_RE = re.compile(
    r"[\w.+-]+@(gmail|yahoo|hotmail|outlook|rediffmail|protonmail|aol|ymail)\.\w+", re.I
)
PHONE_RE = re.compile(r"(\+?\d[\d\s\-()]{8,}\d)")
MESSAGING_RE = re.compile(r"whats\s?app|telegram|signal app|wechat", re.I)
MONEY_RE = re.compile(r"[$₹€£]\s?\d[\d,]*|\b\d[\d,]*\s?(usd|inr|rs\.?|dollars|rupees)\b", re.I)

# phrases that show up again and again in scam postings
SCAM_PHRASES = [
    "no experience", "no interview", "work from home", "earn up to", "per day", "per week",
    "registration fee", "security deposit", "processing fee", "training fee", "pay a fee",
    "kit charges", "send your bank", "bank details", "credit card", "wire transfer",
    "western union", "guaranteed income", "guaranteed job", "100% placement",
    "limited seats", "limited vacancies", "hurry", "apply immediately", "urgent hiring",
    "immediate joining", "no skills required", "easy money", "unlimited earning",
    "be your own boss", "daily payment", "weekly payout", "refundable deposit",
    "ssn", "social security", "copy of passport", "aadhar", "id proof before",
]

NUMERIC_COLS = [
    "log_len_title", "log_len_company_profile", "log_len_description",
    "log_len_requirements", "log_len_benefits",
    "missing_company_profile", "missing_requirements", "missing_benefits",
    "has_salary", "telecommuting", "has_company_logo", "has_questions",
    "n_emails", "n_urls", "n_phones", "free_email", "messaging_app",
    "n_money_mentions", "n_exclamations", "caps_ratio", "scam_phrase_count",
]

# ------------------------------------------------------------------- helpers
def clean_text(text: str) -> str:
    """Lower-case, replace URLs/e-mails/numbers by tokens, strip punctuation."""
    text = str(text).lower()
    text = URL_RE.sub(" urltoken ", text)
    text = EMAIL_RE.sub(" emailtoken ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _s(series: pd.Series) -> pd.Series:
    return series.fillna("").astype(str)


def _flag(series: pd.Series) -> pd.Series:
    """Convert yes/no/1/0/True/False style values into 0/1 integers."""
    mapped = series.fillna(0).astype(str).str.strip().str.lower().map(
        {"1": 1, "1.0": 1, "true": 1, "yes": 1, "y": 1, "0": 0, "0.0": 0, "false": 0, "no": 0, "n": 0, "": 0}
    )
    return mapped.fillna(0).astype(int)


# --------------------------------------------------------------- main builder
def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Turn raw job postings into the model-ready table (text + numeric columns)."""
    df = df.copy()
    for col in TEXT_FIELDS + ["salary_range", "employment_type", "location"]:
        if col not in df.columns:
            df[col] = ""
        df[col] = _s(df[col])
    for col in ["telecommuting", "has_company_logo", "has_questions"]:
        df[col] = _flag(df[col]) if col in df.columns else 0

    raw_all = (df["title"] + " " + df["company_profile"] + " " + df["description"] + " "
               + df["requirements"] + " " + df["benefits"])

    out = pd.DataFrame(index=df.index)
    out["text"] = (raw_all + " " + df["employment_type"] + " " + df["location"]).map(clean_text)

    for col in ["title", "company_profile", "description", "requirements", "benefits"]:
        out[f"log_len_{col}"] = np.log1p(df[col].str.len())

    out["missing_company_profile"] = (df["company_profile"].str.strip() == "").astype(int)
    out["missing_requirements"] = (df["requirements"].str.strip() == "").astype(int)
    out["missing_benefits"] = (df["benefits"].str.strip() == "").astype(int)
    out["has_salary"] = (df["salary_range"].str.strip() != "").astype(int)
    out["telecommuting"] = df["telecommuting"]
    out["has_company_logo"] = df["has_company_logo"]
    out["has_questions"] = df["has_questions"]

    out["n_emails"] = raw_all.map(lambda t: len(EMAIL_RE.findall(t)))
    out["n_urls"] = raw_all.map(lambda t: len(URL_RE.findall(t)))
    out["n_phones"] = raw_all.map(lambda t: len(PHONE_RE.findall(t)))
    out["free_email"] = raw_all.map(lambda t: int(bool(FREE_EMAIL_RE.search(t))))
    out["messaging_app"] = raw_all.map(lambda t: int(bool(MESSAGING_RE.search(t))))
    out["n_money_mentions"] = raw_all.map(lambda t: len(MONEY_RE.findall(t)))
    out["n_exclamations"] = raw_all.map(lambda t: t.count("!"))
    out["caps_ratio"] = raw_all.map(
        lambda t: sum(c.isupper() for c in t) / max(sum(c.isalpha() for c in t), 1)
    )
    out["scam_phrase_count"] = raw_all.map(
        lambda t: sum(p in t.lower() for p in SCAM_PHRASES)
    )
    return out[["text"] + NUMERIC_COLS]


# ------------------------------------------------------- rule-based red flags
def find_red_flags(post: dict) -> list[dict]:
    """Human-readable warning signs. Independent of the ML model (used for explanation)."""
    g = lambda k: str(post.get(k) or "")
    full = " ".join(g(k) for k in ["title", "company_profile", "description", "requirements", "benefits"])
    low = full.lower()
    flags: list[dict] = []

    def add(severity, title, detail):
        flags.append({"severity": severity, "flag": title, "detail": detail})

    m = FREE_EMAIL_RE.search(full)
    if m:
        add("high", "Free e-mail provider used for hiring", f"Contact address '{m.group(0)}' is a personal e-mail, not a company domain.")
    if MESSAGING_RE.search(full):
        add("high", "Asks to continue on WhatsApp/Telegram", "Genuine recruiters rarely run the hiring process over chat apps.")
    fee = [p for p in ["registration fee", "security deposit", "processing fee", "training fee",
                       "pay a fee", "kit charges", "refundable deposit"] if p in low]
    if fee:
        add("high", "Asks for money from the candidate", f"Found phrase(s): {', '.join(fee)}. Real employers never charge applicants.")
    sens = [p for p in ["bank details", "send your bank", "credit card", "ssn", "social security",
                        "copy of passport", "wire transfer", "western union"] if p in low]
    if sens:
        add("high", "Requests sensitive/financial information", f"Found phrase(s): {', '.join(sens)}.")
    if any(p in low for p in ["no experience", "no skills required", "no interview", "no qualification"]):
        add("medium", "'No experience / no interview' promise", "Unusually easy hiring terms for a paid role.")
    if any(p in low for p in ["earn up to", "per day", "daily payment", "easy money", "unlimited earning", "guaranteed income"]):
        add("medium", "Unrealistic or guaranteed earnings", "High pay promised for little work or qualification.")
    if any(p in low for p in ["hurry", "limited seats", "limited vacancies", "apply immediately", "urgent hiring"]):
        add("medium", "Pressure / urgency language", "Scammers rush victims so they don't verify the offer.")
    if not g("company_profile").strip():
        add("medium", "No company profile", "The posting doesn't say who the employer is.")
    if len(g("description").strip()) < 120:
        add("low", "Very short job description", "Little detail about duties, which is typical of low-effort scam posts.")
    if full.count("!") >= 3:
        add("low", "Excessive exclamation marks", f"{full.count('!')} exclamation marks found.")
    letters = [c for c in full if c.isalpha()]
    if letters and sum(c.isupper() for c in letters) / len(letters) > 0.30:
        add("low", "Too much ALL-CAPS text", "Shouting text is common in spam-style postings.")
    return flags
