"""Shared settings for EduGuard: paths, feature definitions and small helpers.

This file is the single source of truth. The web form, the CSV validation, the
feature extraction and the demo-data generator all read the feature list below.

Every input is an everyday figure (attendance, study hours, marks...) described in plain
words with its unit, so it works for students of any subject.
"""

import os
from pathlib import Path

import numpy as np
import pandas as pd

APP_VERSION = "2.2"

# ----------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent
INSTANCE_DIR = ROOT / "instance"      # secret key and other local-only files
DATASET_DIR = ROOT / "dataset"        # put your own students.csv here
DEMO_DIR = ROOT / "sample_data"       # synthetic demo students for testing
PROCESSED_DIR = ROOT / "processed"
MODELS_DIR = ROOT / "models"
MODEL_PATH = MODELS_DIR / "best_model.pkl"
METRICS_PATH = MODELS_DIR / "metrics.json"
DB_PATH = Path(os.environ.get("EDUGUARD_DB", ROOT / "database.db"))
TRAIN_LOG_PATH = MODELS_DIR / "train.log"

# ----------------------------------------------------------------------------
# Outcomes
# ----------------------------------------------------------------------------
CLASSES = ["Distinction", "Fail", "Pass", "Withdrawn"]   # alphabetical = label order
SUCCESS_CLASSES = ["Distinction", "Pass"]



def risk_level(success):
    """Risk from the chance (0 to 1) of a successful outcome (Pass or Distinction)."""
    return "Low" if success >= 0.75 else ("Medium" if success >= 0.5 else "High")


SUBJECTS = [
    "Computer Science & IT", "Engineering", "Business & Management", "Natural Sciences",
    "Health & Medicine", "Arts & Humanities", "Social Sciences", "Law", "Education",
]
SUBJECT_CHOICES = [(s, s) for s in SUBJECTS]
EDUCATION_CHOICES = [
    (0, "School (up to age 16)"),
    (1, "Higher secondary or diploma"),
    (2, "Bachelor's degree"),
    (3, "Master's degree or above"),
]
AGE_CHOICES = [(0, "Under 20"), (1, "20 to 25"), (2, "26 to 35"), (3, "Over 35")]
YEAR_CHOICES = [(1, "Year 1"), (2, "Year 2"), (3, "Year 3"), (4, "Year 4 or later")]


# ----------------------------------------------------------------------------
# Features the user (or a CSV file) provides. Plain figures any student or teacher knows.
# ----------------------------------------------------------------------------
def _f(name, label, kind, default, lo, hi, group, help="", choices=None, source="", unit=""):
    return {
        "name": name, "label": label, "kind": kind, "default": default,
        "min": lo, "max": hi, "group": group, "help": help, "choices": choices,
        "source": source, "unit": unit,
    }


G_COURSE = "Subject"
G_HABITS = "Attendance and study habits"
G_ASS = "Assignments and tests"
G_BG = "Background"

GROUP_INFO = {
    G_COURSE: {"icon": "book", "text": "Which subject area the student is studying. Any field works."},
    G_HABITS: {"icon": "activity", "text":
               "How regularly the student turns up and studies. Attendance sheets and your own routine are enough."},
    G_ASS: {"icon": "file", "text":
            "Coursework and tests so far this term. Only count work whose deadline has already passed."},
    G_BG: {"icon": "user", "text": "A few background facts that influence how hard the course feels."},
}

FEATURES = [
    _f("subject_area", "Subject area", "category", "Computer Science & IT", None, None, G_COURSE,
       "Pick the field of study.", SUBJECT_CHOICES),
    _f("study_year", "Year of study", "choice", 2, 1, 4, G_COURSE, "", YEAR_CHOICES),

    _f("attendance_rate", "Class attendance", "float", 80.0, 0, 100, G_HABITS,
       "Out of all classes held so far, the percentage the student attended.", unit="%"),
    _f("study_hours_per_week", "Self-study time", "float", 10.0, 0, 80, G_HABITS,
       "Hours spent studying each week outside class, including homework and revision.", unit="hours/week"),
    _f("online_logins_per_week", "Online learning logins", "int", 6, 0, 100, G_HABITS,
       "How many times a week the student opens the college portal, online course or learning app.",
       unit="times/week"),
    _f("paid_work_hours", "Paid work", "float", 0.0, 0, 60, G_HABITS,
       "Hours of part-time or full-time paid work each week. Enter 0 if none.", unit="hours/week"),

    _f("assignments_due", "Assignments due so far", "int", 6, 0, 40, G_ASS,
       "How many assignments, labs or projects have already reached their deadline.", unit="assignments"),
    _f("assignments_submitted", "Assignments handed in", "int", 5, 0, 40, G_ASS,
       "How many of those were handed in. It cannot be more than the number due.", unit="assignments"),
    _f("assignments_late", "Of those, handed in late", "int", 1, 0, 40, G_ASS,
       "How many were handed in after the deadline. It cannot be more than the number handed in.",
       unit="assignments"),
    _f("avg_assignment_marks", "Average assignment marks", "float", 65.0, 0, 100, G_ASS,
       "Average mark across handed-in assignments, as a percentage of full marks.", unit="%"),
    _f("avg_test_marks", "Average test or quiz marks", "float", 60.0, 0, 100, G_ASS,
       "Average mark across class tests, quizzes and mid-term exams so far, as a percentage.", unit="%"),

    _f("failed_subjects_before", "Failed subjects so far", "int", 0, 0, 15, G_BG,
       "How many subjects the student has failed or still has to clear (backlogs).", unit="subjects"),
    _f("entry_qualification", "Qualification before this course", "choice", 1, 0, 3, G_BG, "",
       EDUCATION_CHOICES),
    _f("age_band", "Age", "choice", 1, 0, 3, G_BG, "", AGE_CHOICES),
]
INPUT_FEATURES = [f["name"] for f in FEATURES]
FEATURE_BY_NAME = {f["name"]: f for f in FEATURES}

# Features computed from the inputs above.
DERIVED_LABELS = {
    "assignment_completion_rate": "Share of due assignments handed in",
    "late_submission_rate": "Share of hand-ins that were late",
    "overall_marks": "Overall average marks (assignments and tests)",
}
SUBJECT_FEATURES = [f"subject_{i}" for i in range(len(SUBJECTS))]
DERIVED = list(DERIVED_LABELS)
MODEL_FEATURES = [n for n in INPUT_FEATURES if n != "subject_area"] + DERIVED + SUBJECT_FEATURES
FEATURE_LABELS = ({f["name"]: f["label"] for f in FEATURES} | DERIVED_LABELS
                  | {f"subject_{i}": f"Subject: {s}" for i, s in enumerate(SUBJECTS)})


def add_derived(df):
    """Add computed features (and subject one-hot columns) to a frame with all INPUT_FEATURES."""
    df = df.copy()
    due, sub = df["assignments_due"], df["assignments_submitted"]
    df["assignment_completion_rate"] = (sub / due.clip(lower=1)).clip(0, 1).where(due > 0, 0.0)
    df["late_submission_rate"] = (df["assignments_late"] / sub.clip(lower=1)).clip(0, 1).where(sub > 0, 0.0)
    df["overall_marks"] = (df["avg_assignment_marks"] + df["avg_test_marks"]) / 2
    subject = df["subject_area"].astype(str)
    for i, s in enumerate(SUBJECTS):
        df[f"subject_{i}"] = (subject == s).astype(int)
    return df


def prepare(df):
    """Inputs -> model matrix (float, in the right column order)."""
    return add_derived(df)[MODEL_FEATURES].astype(float)


# ----------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------
CONSISTENCY = [
    ("assignments_submitted", "assignments_due",
     "Assignments handed in cannot be more than assignments due."),
    ("assignments_late", "assignments_submitted",
     "Late hand-ins cannot be more than the assignments handed in."),
]


def parse_inputs(raw):
    """Validate one submitted form. Returns (values, errors)."""
    values, errors = {}, []
    for f in FEATURES:
        text = str(raw.get(f["name"], "")).strip()
        if text == "":
            errors.append(f"{f['label']}: please enter a value.")
            continue
        if f["kind"] == "category":
            if text not in [c[0] for c in f["choices"]]:
                errors.append(f"{f['label']}: pick one of the listed options.")
                continue
            values[f["name"]] = text
            continue
        try:
            num = float(text)
        except ValueError:
            errors.append(f"{f['label']}: '{text}' is not a number.")
            continue
        if not (f["min"] <= num <= f["max"]):
            errors.append(f"{f['label']}: must be between {f['min']} and {f['max']}.")
            continue
        if f["kind"] in ("int", "choice"):
            num = int(round(num))
        if f["kind"] == "choice" and num not in [c[0] for c in f["choices"]]:
            errors.append(f"{f['label']}: pick one of the listed options.")
            continue
        values[f["name"]] = num
    if not errors:
        for small, big, message in CONSISTENCY:
            if values[small] > values[big]:
                errors.append(message)
    return values, errors


def validate_frame(df):
    """Validate an uploaded CSV. Returns (clean_frame or None, errors)."""
    missing = [n for n in INPUT_FEATURES if n not in df.columns]
    if missing:
        return None, ["Missing column(s): " + ", ".join(missing)]
    out = df.copy()
    errors = []
    numeric = [f for f in FEATURES if f["kind"] != "category"]
    for f in numeric:
        out[f["name"]] = pd.to_numeric(out[f["name"]], errors="coerce")
    out["subject_area"] = out["subject_area"].astype(str).str.strip()
    bad = out[[f["name"] for f in numeric]].isna().any(axis=1)
    if bad.any():
        first = int(np.flatnonzero(bad.to_numpy())[0]) + 2  # +1 header, +1 one-based
        errors.append(f"{int(bad.sum())} row(s) have empty or non-numeric values "
                      f"(first problem at CSV line {first}).")
    else:
        for f in FEATURES:
            col = out[f["name"]]
            if f["kind"] == "category":
                n_bad = int((~col.isin([c[0] for c in f["choices"]])).sum())
                if n_bad:
                    errors.append(f"{f['name']}: {n_bad} value(s) not a listed subject area.")
                continue
            n_bad = int(((col < f["min"]) | (col > f["max"])).sum())
            if n_bad:
                errors.append(f"{f['name']}: {n_bad} value(s) outside {f['min']} to {f['max']}.")
            if f["kind"] == "choice":
                valid = [c[0] for c in f["choices"]]
                n_bad = int((~col.isin(valid)).sum())
                if n_bad:
                    errors.append(f"{f['name']}: {n_bad} value(s) not in {valid}.")
        for small, big, message in CONSISTENCY:
            if (out[small] > out[big]).any():
                errors.append("Some rows: " + message[0].lower() + message[1:])
    if errors:
        return None, errors
    for f in FEATURES:
        if f["kind"] in ("int", "choice"):
            out[f["name"]] = out[f["name"]].round().astype(int)
    return out, []
