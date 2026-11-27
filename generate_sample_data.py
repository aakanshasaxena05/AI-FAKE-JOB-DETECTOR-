"""
Generates a SYNTHETIC job-postings dataset (data/jobs.csv) so the project runs out of the box.

For real results, download the Kaggle dataset "Real / Fake Job Posting Prediction"
(EMSCAD, ~18k postings) and save it as data/jobs.csv - it has the same column names.

Usage:  python data/generate_sample_data.py --rows 4000
"""
import argparse
import random
from pathlib import Path

import pandas as pd

random.seed(7)

REAL_TITLES = ["Software Engineer", "Data Analyst", "Accountant", "Sales Manager", "Staff Nurse",
               "Mechanical Engineer", "HR Executive", "Digital Marketing Specialist",
               "Customer Support Associate", "Graphic Designer", "Business Analyst",
               "Backend Developer", "Financial Analyst", "Project Coordinator", "QA Engineer"]
FAKE_TITLES = ["Work From Home Data Entry", "Online Typist", "Earn Money Daily - Part Time",
               "Mystery Shopper", "Package Reshipping Agent", "Urgent Hiring Part Time",
               "Personal Assistant (Remote)", "Payment Processing Agent", "Simple Online Jobs",
               "Home Based Form Filling", "Ad Posting Executive", "Survey Taker Needed"]
COMPANIES = ["Nexora", "BlueArc", "Finlytics", "Orbitek", "Medicore", "Greenleaf", "Skyline", "Quantix",
             "Brightpath", "Veritas", "Cloudnine", "Ironbridge", "Altura", "Kinetic", "Lumina"]
SUFFIX = ["Technologies", "Solutions", "Systems", "Labs", "Healthcare", "Consulting", "Industries"]
CITIES = ["Jaipur, IN", "Bengaluru, IN", "Pune, IN", "Delhi, IN", "Mumbai, IN", "London, GB",
          "New York, US", "Austin, US", "Remote", "Hyderabad, IN"]
SKILLS = ["Python", "SQL", "Excel", "communication", "stakeholder management", "Tableau", "AutoCAD",
          "financial reporting", "React", "Java", "problem solving", "teamwork"]

REAL_DESC = [
    "You will collaborate with cross-functional teams to design, build and maintain core products.",
    "The role involves analysing business requirements and delivering high quality solutions on schedule.",
    "You will take ownership of projects from planning to delivery and report progress to leadership.",
    "Responsibilities include preparing reports, supporting audits and improving internal processes.",
    "You will mentor junior colleagues and contribute to our engineering and quality standards.",
    "We are looking for a motivated professional to join our growing team and help scale operations.",
    "Day to day you will work with customers, document findings and recommend improvements.",
]
REAL_BENEFITS = ["Health insurance and paid time off", "Annual performance bonus and learning budget",
                 "Flexible working hours and provident fund", "Medical cover, gym membership, team outings",
                 "Hybrid work model and career development programme"]
REAL_PROFILE = ["{c} is a well established firm serving clients across several industries with more than {n} employees.",
                "Founded in {y}, {c} builds products used by thousands of customers worldwide.",
                "{c} is an award winning organisation committed to innovation, diversity and growth."]

FAKE_DESC = [
    "Earn up to $500 per day working from home! No experience needed, just a phone or laptop.",
    "Limited seats available, apply immediately and start earning from day one. Guaranteed income!",
    "Simple typing work, daily payment to your account. Pay a small registration fee to get your login kit.",
    "Contact us on WhatsApp for instant joining. Send your bank details to receive the first payment.",
    "No interview required. Work only 2 hours daily and make unlimited earning every week.",
    "Urgent hiring! Refundable security deposit of Rs 2000 needed before we send your training material.",
    "Be your own boss and earn easy money online. Send a copy of your passport and ID proof for verification.",
    "We need agents to receive packages and forward them. Weekly payout, no skills required, hurry!",
]
FAKE_CONTACT = ["Email your CV to {n}.hr{r}@gmail.com", "Message us on Telegram @{n}jobs{r}",
                "Apply via WhatsApp +91 98{r}{r}5432{r}", "Send details to {n}.careers{r}@yahoo.com"]

NOISE_FAKE_DESC = [  # a few fake postings that look professional (harder cases)
    "We are hiring a coordinator to handle client payments and onboarding. Work remotely with flexible hours and competitive pay.",
    "Join our global team as an operations assistant. Training is provided and no prior experience is necessary.",
]
NOISE_REAL_DESC = [  # genuine postings that sound a bit spammy
    "Urgent hiring for our Pune plant. Immediate joining preferred, work from home allowed twice a week.",
]


def real_post():
    comp = f"{random.choice(COMPANIES)} {random.choice(SUFFIX)}"
    title = random.choice(REAL_TITLES)
    skills = random.sample(SKILLS, 3)
    desc = " ".join(random.sample(REAL_DESC, 3))
    if random.random() < 0.15:
        desc = random.choice(NOISE_REAL_DESC) + " " + random.choice(REAL_DESC)
    has_profile = random.random() > 0.08
    return dict(
        title=title,
        location=random.choice(CITIES),
        salary_range=random.choice(["", "8-12 LPA", "50000-70000", "12-18 LPA"]) if random.random() < 0.45 else "",
        company_profile=random.choice(REAL_PROFILE).format(c=comp, n=random.randint(50, 5000), y=random.randint(1985, 2018)) if has_profile else "",
        description=desc,
        requirements=f"Bachelor's degree and {random.randint(1, 8)}+ years of experience. Skills: {', '.join(skills)}.",
        benefits=random.choice(REAL_BENEFITS) if random.random() > 0.15 else "",
        telecommuting=int(random.random() < 0.15),
        has_company_logo=int(random.random() < 0.85),
        has_questions=int(random.random() < 0.55),
        employment_type=random.choice(["Full-time", "Full-time", "Contract", "Part-time"]),
        fraudulent=0,
    )


def fake_post():
    name = random.choice(COMPANIES).lower()
    r = random.randint(10, 99)
    professional = random.random() < 0.40
    comp = f"{random.choice(COMPANIES)} {random.choice(SUFFIX)}"
    if professional:
        desc = random.choice(NOISE_FAKE_DESC) + (" " + random.choice(FAKE_CONTACT).format(n=name, r=r) if random.random() < 0.5 else "")
        if random.random() < 0.5:  # borrow genuine-sounding duties too
            desc += " " + " ".join(random.sample(REAL_DESC, 2))
        title = random.choice(REAL_TITLES)
    else:
        desc = " ".join(random.sample(FAKE_DESC, random.randint(1, 3))) + " " + random.choice(FAKE_CONTACT).format(n=name, r=r)
        title = random.choice(FAKE_TITLES)
        if random.random() < 0.3:
            title = title.upper() + "!!!"
    return dict(
        title=title,
        location=random.choice(["Remote", "Anywhere", "Work From Home"] + CITIES[:3]),
        salary_range=random.choice(["", "$3000-$5000", "50000-100000 per month"]) if random.random() < 0.5 else "",
        company_profile=random.choice(REAL_PROFILE).format(c=comp, n=random.randint(50, 500), y=random.randint(2015, 2023)) if professional or random.random() < 0.15 else "",
        description=desc,
        requirements="" if random.random() < 0.6 else "Basic computer knowledge. Age 18+.",
        benefits="" if random.random() < 0.55 else "Daily payment, flexible hours, bonus",
        telecommuting=int(random.random() < 0.7),
        has_company_logo=int(random.random() < 0.25 or professional and random.random() < 0.5),
        has_questions=int(random.random() < 0.1),
        employment_type=random.choice(["Part-time", "Other", "Contract", ""]),
        fraudulent=1,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", type=int, default=4000)
    ap.add_argument("--fake-ratio", type=float, default=0.15)
    ap.add_argument("--out", default=str(Path(__file__).with_name("jobs.csv")))
    a = ap.parse_args()
    n_fake = int(a.rows * a.fake_ratio)
    rows = [fake_post() for _ in range(n_fake)] + [real_post() for _ in range(a.rows - n_fake)]
    df = pd.DataFrame(rows).sample(frac=1, random_state=1).reset_index(drop=True)
    flip = df.sample(frac=0.02, random_state=3).index
    df.loc[flip, "fraudulent"] = 1 - df.loc[flip, "fraudulent"]   # mislabelled rows
    df.to_csv(a.out, index=False)
    print(f"Saved {len(df)} rows ({n_fake} fake) -> {a.out}")


if __name__ == "__main__":
    main()
