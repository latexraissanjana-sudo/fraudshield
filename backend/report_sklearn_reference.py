"""Exact scikit-learn Reference Implementation from the Mini Project Report.

Run locally with:
    pip install -r requirements.txt
    python report_sklearn_reference.py

Matches Chapter 5.3 and the Appendix of:
  "Explainable AI (XAI) for Fraud Detection" (VTU, 2026-27)
"""

import itertools
from math import factorial

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = [
    "amount",
    "hour",
    "dist_home_km",
    "txn_last_24h",
    "amt_to_avg",
    "new_device",
    "foreign",
    "account_age_days",
]

# Precompute all 2^8 = 256 feature masks
masks = np.array(list(itertools.product([0, 1], repeat=8)), bool)
idx = {tuple(k): i for i, k in enumerate(masks)}


def make_explainer(model, background: np.ndarray):
    def logit(a: np.ndarray) -> np.ndarray:
        p = np.clip(model.predict_proba(a)[:, 1], 1e-9, 1 - 1e-9)
        return np.log(p / (1 - p))

    def shap(x: np.ndarray):
        if len(x) != 8:
            raise ValueError(f"Expected 8 features, got {len(x)}")
        Z = np.where(masks[:, None, :], x, background[None])
        v = logit(Z.reshape(-1, 8)).reshape(256, -1).mean(axis=1)
        phi = np.zeros(8)
        for i, k in enumerate(masks):
            s = int(k.sum())
            for j in range(8):
                if not k[j]:
                    k2 = k.copy()
                    k2[j] = True
                    w = factorial(s) * factorial(7 - s) / factorial(8)
                    phi[j] += w * (v[idx[tuple(k2)]] - v[i])
        return phi, float(v[0]), float(v[-1])

    return shap


def train_and_evaluate(X: np.ndarray, y: np.ndarray):
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.20, stratify=y_temp, random_state=42
    )

    scaler = StandardScaler().fit(X_train)
    lr = LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42)
    lr.fit(scaler.transform(X_train), y_train)

    rf = RandomForestClassifier(
        n_estimators=200, class_weight="balanced", random_state=42
    ).fit(X_train, y_train)

    gb = HistGradientBoostingClassifier(
        max_depth=3, learning_rate=0.05, max_iter=150, random_state=42
    ).fit(X_train, y_train)

    # Threshold selection on validation set (Chapter 5.3)
    p_val = gb.predict_proba(X_val)[:, 1]
    ts = np.linspace(0.02, 0.95, 187)
    t = ts[np.argmax([f1_score(y_val, p_val >= a) for a in ts])]

    p_test = gb.predict_proba(X_test)[:, 1]
    print(f"Selected threshold: {t:.3f}")
    print(f"Test ROC-AUC: {roc_auc_score(y_test, p_test):.3f}")
    print(f"Test PR-AUC:  {average_precision_score(y_test, p_test):.3f}")
    return gb, X_train[:100], t


if __name__ == "__main__":
    print("Reference scikit-learn script matching Chapter 5.3 and Appendix.")
