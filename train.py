"""Train and compare the EduGuard models, keep the best one, save metrics.

Usage
-----
    python train.py --demo                       # synthetic demo students (no data needed)
    python train.py                              # your own file: dataset/students.csv
    python train.py --csv "path/to/students.csv"
    python train.py --rebuild                    # force re-reading the CSV

Models: LightGBM, XGBoost, CatBoost (used automatically if installed), plus
Random Forest, scikit-learn Hist Gradient Boosting and an MLP neural network.
The best model on a validation split is evaluated once on a held-out test split.
Everything the web app shows about the model is written to models/metrics.json.
"""

import argparse
import json
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, recall_score)
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight

import extract_features as ef
from config import (CLASSES, DATASET_DIR, DEMO_DIR, FEATURE_LABELS, METRICS_PATH, MODEL_FEATURES,
                    MODEL_PATH, MODELS_DIR, ROOT)

warnings.filterwarnings("ignore")
SEED = 42
LABELS = list(range(len(CLASSES)))


# ----------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------
def get_data(args):
    source = "demo" if args.demo else "csv"
    csv_path = ef.DEMO_CSV if args.demo else Path(args.csv)

    rebuild = args.rebuild or not ef.PROCESSED_CSV.exists() or not ef.META_JSON.exists()
    if not rebuild:
        rebuild = json.loads(ef.META_JSON.read_text()).get("source") != source
    if rebuild:
        if args.demo and not csv_path.exists():
            from make_demo_data import make_demo_students
            make_demo_students(csv_path)
        try:
            df, chart_data = ef.build_features(csv_path)
        except FileNotFoundError as exc:
            sys.exit(str(exc))
        ef.save_processed(df, chart_data, source)
    else:
        print(f"Using existing {ef.PROCESSED_CSV.name} (add --rebuild to recompute)")
        df = pd.read_csv(ef.PROCESSED_CSV)
        chart_data = json.loads(ef.CHART_JSON.read_text())
    return df, chart_data, source


# ----------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------
def build_models():
    models, skipped = {}, []
    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31, class_weight="balanced",
            random_state=SEED, verbose=-1)
    except ImportError:
        skipped.append("LightGBM")
    try:
        from xgboost import XGBClassifier
        models["XGBoost"] = XGBClassifier(
            n_estimators=400, learning_rate=0.08, max_depth=6, tree_method="hist",
            eval_metric="mlogloss", random_state=SEED, n_jobs=-1)
    except ImportError:
        skipped.append("XGBoost")
    try:
        from catboost import CatBoostClassifier
        models["CatBoost"] = CatBoostClassifier(
            iterations=500, learning_rate=0.08, depth=6, auto_class_weights="Balanced",
            random_seed=SEED, verbose=0)
    except ImportError:
        skipped.append("CatBoost")
    models["Random Forest"] = RandomForestClassifier(
        n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample",
        random_state=SEED, n_jobs=-1)
    models["Hist Gradient Boosting"] = HistGradientBoostingClassifier(
        max_iter=300, learning_rate=0.06, class_weight="balanced", random_state=SEED)
    models["MLP"] = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True, max_iter=400,
                      random_state=SEED))
    return models, skipped


def evaluate(model, X, y):
    pred = np.asarray(model.predict(X)).ravel().astype(int)
    rec = recall_score(y, pred, labels=LABELS, average=None, zero_division=0)
    f1c = f1_score(y, pred, labels=LABELS, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "f1_weighted": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(y, pred, average="macro", zero_division=0)),
        "recall_by_class": {c: float(r) for c, r in zip(CLASSES, rec)},
        "f1_by_class": {c: float(v) for c, v in zip(CLASSES, f1c)},
    }, pred


def feature_importance(model, X, y):
    """Permutation importance on (a sample of) the test set. Works for every model type."""
    try:
        if len(X) > 2000:
            idx = np.random.default_rng(SEED).choice(len(X), 2000, replace=False)
            X, y = X.iloc[idx], y.iloc[idx]
        imp = permutation_importance(model, X, y, scoring="f1_weighted", n_repeats=5,
                                     random_state=SEED, n_jobs=1)
        rows = [{"feature": f, "label": FEATURE_LABELS[f], "value": max(float(v), 0.0)}
                for f, v in zip(MODEL_FEATURES, imp.importances_mean)]
        rows.sort(key=lambda r: r["value"], reverse=True)
        return rows
    except Exception as exc:
        print(f"(feature importance skipped: {exc})")
        return []


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description="Train EduGuard models")
    ap.add_argument("--demo", action="store_true", help="use synthetic demo data")
    ap.add_argument("--csv", default=str(DATASET_DIR / "students.csv"), help="your students CSV file")
    ap.add_argument("--rebuild", action="store_true", help="re-run feature extraction")
    args = ap.parse_args()

    df, chart_data, source = get_data(args)
    y = df["final_result"].map({c: i for i, c in enumerate(CLASSES)})
    keep = y.notna()
    X, y = df.loc[keep, MODEL_FEATURES].astype(float), y[keep].astype(int)
    class_counts = {c: int((y == i).sum()) for i, c in enumerate(CLASSES)}
    print(f"\nTraining data: {len(X):,} students | " +
          ", ".join(f"{c} {n}" for c, n in class_counts.items()))

    # 70% train / 15% validation (pick the model) / 15% test (final report)
    X_tr, X_tmp, y_tr, y_tmp = train_test_split(X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_val, X_te, y_val, y_te = train_test_split(X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

    models, skipped = build_models()
    if skipped:
        print(f"Not installed, skipped: {', '.join(skipped)} (pip install -r requirements.txt)")

    results, fitted = {}, {}
    print(f"\n{'Model':<24}{'Accuracy':>10}{'Weighted F1':>13}{'Macro recall':>14}{'Time':>8}")
    for name, model in models.items():
        t0 = time.time()
        try:
            if name == "XGBoost":
                model.fit(X_tr, y_tr, sample_weight=compute_sample_weight("balanced", y_tr))
            else:
                model.fit(X_tr, y_tr)
            val, _ = evaluate(model, X_val, y_val)
        except Exception as exc:  # keep going if one library misbehaves
            print(f"{name:<24}failed: {exc}")
            continue
        results[name] = {"val": val, "seconds": round(time.time() - t0, 1)}
        fitted[name] = model
        print(f"{name:<24}{val['accuracy']:>10.2%}{val['f1_weighted']:>13.3f}"
              f"{val['recall_macro']:>14.2%}{time.time() - t0:>7.1f}s")

    best_name = max(results, key=lambda n: results[n]["val"]["f1_weighted"])
    best = fitted[best_name]
    test_metrics, pred = evaluate(best, X_te, y_te)
    report = classification_report(y_te, pred, labels=LABELS, target_names=CLASSES,
                                   output_dict=True, zero_division=0)
    test_metrics["report"] = {c: {k: float(report[c][k]) for k in ("precision", "recall", "f1-score", "support")}
                              for c in CLASSES}
    print(f"\nBest model (by validation weighted F1): {best_name}")
    print(f"Held-out TEST accuracy: {test_metrics['accuracy']:.2%} | "
          f"weighted F1: {test_metrics['f1_weighted']:.3f} | macro recall: {test_metrics['recall_macro']:.2%}\n")
    print(classification_report(y_te, pred, labels=LABELS, target_names=CLASSES, digits=3, zero_division=0))

    cm = confusion_matrix(y_te, pred, labels=LABELS)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    importance = feature_importance(best, X_te, y_te)

    MODELS_DIR.mkdir(exist_ok=True)
    trained_at = datetime.now().isoformat(timespec="seconds")
    joblib.dump({
        "model": best, "name": best_name, "features": MODEL_FEATURES, "classes": CLASSES,
        "medians": {k: float(v) for k, v in X_tr.median().items()},
        "trained_on": source, "cutoff": None, "trained_at": trained_at,
    }, MODEL_PATH)

    METRICS_PATH.write_text(json.dumps({
        "trained_on": source, "cutoff": None, "n_students": int(len(X)),
        "best_model": best_name, "trained_at": trained_at, "skipped": skipped,
        "classes": CLASSES, "class_counts": class_counts,
        "test": test_metrics, "models": results,
        "confusion": {"labels": CLASSES, "counts": cm.tolist(), "normalized": norm.round(4).tolist()},
        "importance": importance, "insights": chart_data,
    }, indent=2))

    lines = [
        "EduGuard - model accuracy report",
        f"Trained at : {trained_at}",
        f"Data       : {'SYNTHETIC demo data' if source == 'demo' else 'your CSV file'} ({len(X):,} students)",
        f"Best model : {best_name}",
        f"Test accuracy: {test_metrics['accuracy']:.2%}",
        f"Test weighted F1: {test_metrics['f1_weighted']:.3f}",
        "Recall by outcome: " + ", ".join(f"{c} {v:.1%}" for c, v in test_metrics["recall_by_class"].items()),
        "", "Validation results:",
    ] + [f"  {n:<24} accuracy {r['val']['accuracy']:.2%}  weighted F1 {r['val']['f1_weighted']:.3f}"
         for n, r in results.items()]
    (ROOT / "Accuracy.txt").write_text("\n".join(lines) + "\n")
    print(f"Saved model -> {MODEL_PATH.relative_to(ROOT)} | metrics -> {METRICS_PATH.relative_to(ROOT)} | Accuracy.txt")


if __name__ == "__main__":
    main()
