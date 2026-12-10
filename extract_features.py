"""Load a student table (your own CSV or the demo one) and build the processed training set.

The CSV needs one row per student with the columns listed in config.INPUT_FEATURES
plus a `final_result` column holding Distinction, Pass, Fail or Withdrawn.
`python train.py --csv-template` style help: see Test_Folder/sample_batch.csv for the column names,
or download the template from the Batch page of the web app.

Usage
-----
    python extract_features.py --demo                 # synthetic demo students
    python extract_features.py --csv dataset/students.csv
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from config import (CLASSES, DATASET_DIR, DEMO_DIR, EDUCATION_CHOICES, INPUT_FEATURES, MODEL_FEATURES,
                    PROCESSED_DIR, add_derived, validate_frame)

DEFAULT_CSV = DATASET_DIR / "students.csv"
DEMO_CSV = DEMO_DIR / "students.csv"
PROCESSED_CSV = PROCESSED_DIR / "processed_student_performance_data.csv"
CHART_JSON = PROCESSED_DIR / "chart_data.json"
META_JSON = PROCESSED_DIR / "meta.json"


def build_features(csv_path, verbose=True):
    """Return (processed DataFrame, chart_data dict)."""
    log = print if verbose else (lambda *a, **k: None)
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Student file not found: {csv_path}\n"
            "Put your students.csv in the 'dataset' folder (or pass --csv path), "
            "or run with --demo to use synthetic demo data.")
    log(f"Reading {csv_path} ...")
    raw = pd.read_csv(csv_path)
    if "final_result" not in raw.columns:
        raise FileNotFoundError("The CSV needs a 'final_result' column (Distinction, Pass, Fail or Withdrawn).")
    raw["final_result"] = raw["final_result"].astype(str).str.strip().str.title()
    raw = raw[raw["final_result"].isin(CLASSES)]
    clean, errors = validate_frame(raw)
    if errors:
        raise FileNotFoundError("Problems in the student file:\n  - " + "\n  - ".join(errors))
    df = add_derived(clean)
    out = df[INPUT_FEATURES + [c for c in MODEL_FEATURES if c not in INPUT_FEATURES] + ["final_result"]]
    out = out.reset_index(drop=True)
    edu = dict(EDUCATION_CHOICES)
    chart_data = {
        "subjects": {k: int(v) for k, v in out["subject_area"].value_counts().items()},
        "education": {edu[int(k)]: int(v) for k, v in out["entry_qualification"].value_counts().items()},
        "outcomes": {k: int(v) for k, v in out["final_result"].value_counts().items()},
    }
    log(f"  built {len(out):,} student records with {len(MODEL_FEATURES)} features")
    return out, chart_data


def save_processed(df, chart_data, source):
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(PROCESSED_CSV, index=False)
    CHART_JSON.write_text(json.dumps(chart_data, indent=2))
    META_JSON.write_text(json.dumps({
        "source": source, "cutoff": None, "rows": len(df),
        "built_at": datetime.now().isoformat(timespec="seconds"),
    }, indent=2))
    return PROCESSED_CSV


def main():
    ap = argparse.ArgumentParser(description="Build the processed student performance dataset")
    ap.add_argument("--csv", default=str(DEFAULT_CSV), help="your students CSV file")
    ap.add_argument("--demo", action="store_true", help="use synthetic demo students")
    args = ap.parse_args()
    if args.demo:
        from make_demo_data import make_demo_students
        if not DEMO_CSV.exists():
            make_demo_students(DEMO_CSV)
        path, source = DEMO_CSV, "demo"
    else:
        path, source = Path(args.csv), "csv"
    try:
        df, chart = build_features(path)
    except FileNotFoundError as exc:
        sys.exit(str(exc))
    print(f"Saved {save_processed(df, chart, source)}")


if __name__ == "__main__":
    main()
