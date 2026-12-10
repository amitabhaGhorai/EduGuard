"""Explain individual predictions.

Every factor is measured against the student's chance of a SUCCESSFUL outcome
(Pass or Distinction):
  * "helps" = this value raises the chance of success compared with a typical student
  * "hurts" = this value lowers it

Method:
  * TreeSHAP when the `shap` package is installed and the model is tree-based
    (LightGBM, XGBoost, CatBoost, Random Forest).
  * Otherwise a SHAP-style "occlusion" explanation that works with any model:
    swap one feature at a time for the typical (median) value and see how the
    chance of success changes.

Results are returned as "share of influence": signed percentages that sum (in
absolute value) to 100.
"""

import numpy as np
import pandas as pd

from config import FEATURE_LABELS, MODEL_FEATURES, SUCCESS_CLASSES

TREE_MODELS = {"LGBMClassifier", "XGBClassifier", "CatBoostClassifier", "RandomForestClassifier"}


def class_names(bundle):
    """Class names in the same order as model.predict_proba columns."""
    return [bundle["classes"][int(i)] for i in bundle["model"].classes_]


def success_probability(bundle, X):
    proba = bundle["model"].predict_proba(X)
    idx = [i for i, n in enumerate(class_names(bundle)) if n in SUCCESS_CLASSES]
    return proba[:, idx].sum(axis=1)


def _occlusion(bundle, row):
    n = len(MODEL_FEATURES)
    frames = pd.concat([row] * (n + 1), ignore_index=True).astype(float)
    for i, f in enumerate(MODEL_FEATURES):
        frames.loc[i + 1, f] = bundle["medians"][f]
    sp = success_probability(bundle, frames)
    return sp[0] - sp[1:]            # > 0: the student's own value helps


def _treeshap(bundle, row):
    import shap  # optional dependency

    model = bundle["model"]
    values = shap.TreeExplainer(model).shap_values(row)
    names = class_names(bundle)
    if isinstance(values, list):                       # older shap: list of (1, features)
        arr = np.stack([np.asarray(v)[0] for v in values], axis=1)
    else:
        arr = np.asarray(values)
        if arr.ndim == 3:                              # (1, features, classes)
            arr = arr[0]
        if arr.shape == (len(names), len(MODEL_FEATURES)):
            arr = arr.T
    sign = np.array([1.0 if n in SUCCESS_CLASSES else -1.0 for n in names])
    return arr @ sign                                  # net push towards success


def explain_prediction(bundle, row, top_k=8):
    """row: 1-row DataFrame with MODEL_FEATURES. Returns {"method", "factors"}."""
    method, contrib = "Occlusion (SHAP-style)", None
    if type(bundle["model"]).__name__ in TREE_MODELS:
        try:
            contrib, method = _treeshap(bundle, row), "TreeSHAP"
        except Exception:
            contrib = None
    if contrib is None:
        contrib = _occlusion(bundle, row)

    total = float(np.abs(contrib).sum()) or 1.0
    factors = []
    for f, c in zip(MODEL_FEATURES, contrib):
        share = 100.0 * float(c) / total
        if abs(share) < 0.5:
            continue
        factors.append({
            "feature": f, "label": FEATURE_LABELS[f],
            "value": float(row.iloc[0][f]), "typical": float(bundle["medians"][f]),
            "share": round(share, 1), "direction": "helps" if c > 0 else "hurts",
        })
    factors.sort(key=lambda d: abs(d["share"]), reverse=True)
    return {"method": method, "factors": factors[:top_k]}
