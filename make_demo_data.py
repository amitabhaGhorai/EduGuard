"""Create synthetic demo students (no download needed).

The people are invented. A hidden "ability" and "effort" drive attendance, study time,
marks and the final result, with subject-specific difficulty and plenty of noise, so the
model has something real to learn but is not perfect. Accuracy on this data says nothing
about real students.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from config import SUBJECTS

# how hard each subject is on average (higher = harder, pulls marks down)
DIFFICULTY = {"Computer Science & IT": 0.10, "Engineering": 0.20, "Business & Management": -0.05,
              "Natural Sciences": 0.15, "Health & Medicine": 0.25, "Arts & Humanities": -0.10,
              "Social Sciences": -0.05, "Law": 0.15, "Education": -0.15}


def make_demo_students(path, n=4000, seed=7):
    rng = np.random.default_rng(seed)
    subject = rng.choice(SUBJECTS, n)
    diff = np.array([DIFFICULTY[s] for s in subject])
    ability = rng.normal(0, 1, n)
    effort = np.clip(0.5 * ability + rng.normal(0, 1, n), -3, 3)

    attendance = np.clip(78 + 9 * effort + rng.normal(0, 8, n), 10, 100)
    study = np.clip(10 + 3.2 * effort + rng.normal(0, 3, n), 0, 60)
    logins = np.clip(np.round(6 + 2.5 * effort + rng.normal(0, 2, n)), 0, 60).astype(int)
    work = np.clip(np.where(rng.random(n) < 0.35, rng.normal(14, 8, n), 0) - 2 * (effort > 1), 0, 50)
    due = rng.integers(3, 13, n)
    sub_p = np.clip(0.82 + 0.1 * effort - 0.002 * work + rng.normal(0, 0.08, n), 0.05, 1)
    submitted = np.minimum(due, np.round(due * sub_p)).astype(int)
    late_p = np.clip(0.2 - 0.07 * effort + 0.004 * work + rng.normal(0, 0.08, n), 0, 0.95)
    late = np.minimum(submitted, np.round(submitted * late_p)).astype(int)
    a_marks = np.clip(62 + 9 * ability + 4 * effort - 8 * diff + rng.normal(0, 7, n), 0, 100)
    t_marks = np.clip(58 + 10 * ability + 3 * effort - 10 * diff + rng.normal(0, 9, n), 0, 100)
    a_marks = np.where(submitted == 0, 0, a_marks)
    failed = np.clip(np.round(np.maximum(0, -0.8 * ability + rng.normal(0, 0.8, n) - 0.3)), 0, 8).astype(int)
    year = rng.integers(1, 5, n)
    qual = rng.choice([0, 1, 2, 3], n, p=[.1, .55, .27, .08])
    age = rng.choice([0, 1, 2, 3], n, p=[.35, .45, .15, .05])

    score = (0.35 * ability + 0.25 * effort + 0.012 * (attendance - 78) + 0.015 * (a_marks - 62)
             + 0.012 * (t_marks - 58) + 0.5 * (submitted / np.maximum(due, 1) - 0.8)
             - 0.35 * failed - 0.012 * work - 0.5 * diff + rng.normal(0, 0.4, n))
    result = np.where(score > 0.85, "Distinction", np.where(score > -0.55, "Pass", "Fail")).astype(object)
    drop_p = np.clip(0.04 + 0.5 * (attendance < 60) + 0.3 * (study < 4) + 0.05 * (work > 25) - 0.04 * (score > 0.5), 0, 0.9)
    result[rng.random(n) < drop_p] = "Withdrawn"

    df = pd.DataFrame({
        "subject_area": subject, "study_year": year,
        "attendance_rate": attendance.round(1), "study_hours_per_week": study.round(1),
        "online_logins_per_week": logins, "paid_work_hours": work.round(1),
        "assignments_due": due, "assignments_submitted": submitted, "assignments_late": late,
        "avg_assignment_marks": a_marks.round(1), "avg_test_marks": t_marks.round(1),
        "failed_subjects_before": failed, "entry_qualification": qual, "age_band": age,
        "final_result": result,
    })
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    from extract_features import DEMO_CSV
    print("Wrote", make_demo_students(DEMO_CSV))
