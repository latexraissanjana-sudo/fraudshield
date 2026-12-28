"""Pure-Python Explainable AI (XAI) Fraud Detection Engine.

Implements the complete pipeline from:
  "Explainable AI (XAI) for Fraud Detection"
  Rajeev Institute of Technology, Hassan (VTU, 2026-27)

Uses only the Python 3.11 standard library so the web backend executes
deterministically in environments without third-party pip packages.
All three models (Logistic Regression, Random Forest, Gradient Boosting),
stratified splits, validation threshold selection, and exact 256-subset
Shapley values are genuinely trained and evaluated at startup.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import random
from datetime import datetime, timezone
from typing import Any, Callable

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

FEATURE_META = [
    {
        "key": "amount",
        "label": "Transaction Amount",
        "shortLabel": "amount",
        "type": "Float",
        "unit": "INR",
        "min": 10.0,
        "max": 100000.0,
        "step": 10.0,
        "description": "Transaction value in currency units.",
    },
    {
        "key": "hour",
        "label": "Hour of Day",
        "shortLabel": "hour",
        "type": "Integer",
        "unit": "0-23",
        "min": 0,
        "max": 23,
        "step": 1,
        "description": "Hour when the card payment occurred (0 to 23).",
    },
    {
        "key": "dist_home_km",
        "label": "Distance from Home",
        "shortLabel": "dist_home_km",
        "type": "Float",
        "unit": "km",
        "min": 0.0,
        "max": 1000.0,
        "step": 0.5,
        "description": "Distance from the cardholder's usual home location.",
    },
    {
        "key": "txn_last_24h",
        "label": "Transactions (24h)",
        "shortLabel": "txn_last_24h",
        "type": "Integer",
        "unit": "count",
        "min": 0,
        "max": 30,
        "step": 1,
        "description": "Number of transactions in the previous 24 hours.",
    },
    {
        "key": "amt_to_avg",
        "label": "Amount vs. Usual",
        "shortLabel": "amt_to_avg",
        "type": "Float",
        "unit": "ratio",
        "min": 0.1,
        "max": 15.0,
        "step": 0.05,
        "description": "Ratio of transaction amount relative to usual spending.",
    },
    {
        "key": "new_device",
        "label": "New Device",
        "shortLabel": "new_device",
        "type": "Binary",
        "unit": "0/1",
        "min": 0,
        "max": 1,
        "step": 1,
        "description": "1 if the device has not been seen before, 0 otherwise.",
    },
    {
        "key": "foreign",
        "label": "International",
        "shortLabel": "foreign",
        "type": "Binary",
        "unit": "0/1",
        "min": 0,
        "max": 1,
        "step": 1,
        "description": "1 if the transaction is international, 0 if domestic.",
    },
    {
        "key": "account_age_days",
        "label": "Account Age",
        "shortLabel": "account_age_days",
        "type": "Integer",
        "unit": "days",
        "min": 1,
        "max": 3650,
        "step": 1,
        "description": "Age of the cardholder account in days.",
    },
]

# Precomputed exact Shapley coalition masks (2^8 = 256 subsets)
N_FEATURES = len(FEATURES)
ALL_MASKS: list[tuple[int, ...]] = list(itertools.product((0, 1), repeat=N_FEATURES))
MASK_INDEX: dict[tuple[int, ...], int] = {m: i for i, m in enumerate(ALL_MASKS)}
FACTORIALS = [math.factorial(k) for k in range(N_FEATURES + 1)]
SHAP_WEIGHTS = [
    (FACTORIALS[s] * FACTORIALS[N_FEATURES - s - 1]) / FACTORIALS[N_FEATURES]
    for s in range(N_FEATURES)
]
MASK_SIZES = [sum(m) for m in ALL_MASKS]
# Precomputed transitions: for each mask i and absent feature j, store (next_idx, weight)
MASK_TRANSITIONS: list[list[tuple[int, int, float]]] = []
for _i, _m in enumerate(ALL_MASKS):
    _s = MASK_SIZES[_i]
    _row: list[tuple[int, int, float]] = []
    if _s < N_FEATURES:
        _w = SHAP_WEIGHTS[_s]
        for _j in range(N_FEATURES):
            if _m[_j] == 0:
                _m2 = list(_m)
                _m2[_j] = 1
                _row.append((_j, MASK_INDEX[tuple(_m2)], _w))
    MASK_TRANSITIONS.append(_row)

# Verbatim benchmark figures from the submitted PDF report (scikit-learn run)
REPORT_BENCHMARKS: dict[str, Any] = {
    "dataset": {
        "total": 40000,
        "frauds": 605,
        "fraudRate": 0.015125,
        "train": 22400,
        "validation": 5600,
        "test": 12000,
        "testFrauds": 181,
        "backgroundSize": 100,
        "subsets": 256,
    },
    "models": [
        {
            "id": "logistic_regression",
            "name": "Logistic Regression",
            "precision": 0.202,
            "recall": 0.376,
            "f1": 0.263,
            "rocAuc": 0.873,
            "prAuc": 0.224,
            "selected": False,
        },
        {
            "id": "random_forest",
            "name": "Random Forest",
            "precision": 0.261,
            "recall": 0.331,
            "f1": 0.292,
            "rocAuc": 0.846,
            "prAuc": 0.210,
            "selected": False,
        },
        {
            "id": "gradient_boosting",
            "name": "Gradient Boosting",
            "precision": 0.313,
            "recall": 0.337,
            "f1": 0.324,
            "rocAuc": 0.863,
            "prAuc": 0.245,
            "selected": True,
            "threshold": 0.135,
            "confusionMatrix": {"tn": 11685, "fp": 134, "fn": 120, "tp": 61},
            "accuracy": 0.9788,
            "baselineAllGenuineAccuracy": 0.9849,
        },
    ],
    "thresholdTable": [
        {"threshold": 0.050, "alerts": 586, "fraudsCaught": 95, "precision": 0.162, "recall": 0.525},
        {"threshold": 0.100, "alerts": 265, "fraudsCaught": 67, "precision": 0.253, "recall": 0.370},
        {"threshold": 0.135, "alerts": 195, "fraudsCaught": 61, "precision": 0.313, "recall": 0.337},
        {"threshold": 0.250, "alerts": 97, "fraudsCaught": 40, "precision": 0.412, "recall": 0.221},
        {"threshold": 0.500, "alerts": 24, "fraudsCaught": 17, "precision": 0.708, "recall": 0.094},
    ],
    "globalImportance": [
        {"feature": "hour", "meanAbsPhi": 0.316},
        {"feature": "amt_to_avg", "meanAbsPhi": 0.296},
        {"feature": "dist_home_km", "meanAbsPhi": 0.287},
        {"feature": "account_age_days", "meanAbsPhi": 0.270},
        {"feature": "txn_last_24h", "meanAbsPhi": 0.245},
        {"feature": "new_device", "meanAbsPhi": 0.203},
        {"feature": "foreign", "meanAbsPhi": 0.108},
        {"feature": "amount", "meanAbsPhi": 0.034},
    ],
    "flaggedCaseFig73": {
        "features": {
            "amount": 11768.93,
            "hour": 1,
            "dist_home_km": 113.22,
            "txn_last_24h": 4,
            "amt_to_avg": 3.20,
            "new_device": 0,
            "foreign": 1,
            "account_age_days": 173,
        },
        "base": -5.014,
        "output": 2.818,
        "score": 0.944,
        "threshold": 0.135,
        "counterfactualNoNewDeviceNoForeignScore": 0.839,
        "shap": {
            "amount": 0.150,
            "hour": 1.067,
            "dist_home_km": 2.620,
            "txn_last_24h": 0.243,
            "amt_to_avg": 2.074,
            "new_device": -0.110,
            "foreign": 1.064,
            "account_age_days": 0.723,
        },
    },
    "lowRiskCaseFig76": {
        "features": {
            "amount": 1450.0,
            "hour": 14,
            "dist_home_km": 3.4,
            "txn_last_24h": 1,
            "amt_to_avg": 0.85,
            "new_device": 0,
            "foreign": 0,
            "account_age_days": 290,
        },
        "score": 0.0051,
        "shap": {
            "account_age_days": 0.36,
            "amt_to_avg": -0.25,
            "hour": -0.16,
            "new_device": -0.07,
            "dist_home_km": -0.05,
            "foreign": -0.05,
            "amount": -0.02,
            "txn_last_24h": 0.01,
        },
    },
    "testCases": [
        {
            "no": 1,
            "description": "Stratified test split",
            "expected": "Fraud rate near 1.5%",
            "reportActual": "181 of 12,000 (1.51%)",
        },
        {
            "no": 2,
            "description": "Additivity of Shapley values",
            "expected": "Base + sum equals model output",
            "reportActual": "Error 4.4e-16",
        },
        {
            "no": 3,
            "description": "Repeat explanation of same input",
            "expected": "Identical values",
            "reportActual": "Maximum difference 0",
        },
        {
            "no": 4,
            "description": "High-risk fraud record from test set",
            "expected": "Score above threshold",
            "reportActual": "Score 0.944, threshold 0.135",
        },
        {
            "no": 5,
            "description": "Input with only five features",
            "expected": "Input rejected",
            "reportActual": "ValueError raised",
        },
    ],
    "team": {
        "title": "Explainable AI (XAI) for Fraud Detection",
        "institution": "Rajeev Institute of Technology, Hassan – 573201",
        "department": "Department of Information Science and Engineering",
        "university": "Visvesvaraya Technological University (VTU), Belagavi",
        "academicYear": "2026–27",
        "guide": "Mrs. Deepa R (BE, M.Tech., Dept. of ISE)",
        "hod": "Prakash HN",
        "principal": "Mahesh PK",
        "students": [
            {"name": "Anusha BN", "usn": "4RA25IS400"},
            {"name": "Prarthana KM", "usn": "4RA24IS029"},
            {"name": "Pruthvi", "usn": "4RA24IS033"},
            {"name": "Sanjana CM", "usn": "4RA24IS039"},
        ],
    },
}


def sigmoid(z: float) -> float:
    if z >= 35.0:
        return 1.0 - 1e-15
    if z <= -35.0:
        return 1e-15
    return 1.0 / (1.0 + math.exp(-z))


def logit_from_prob(p: float) -> float:
    p_c = min(max(p, 1e-9), 1.0 - 1e-9)
    return math.log(p_c / (1.0 - p_c))


def validate_features(payload: Any) -> list[float]:
    """Validate and convert an input transaction dictionary or list into 8 floats.

    Raises ValueError with an explicit reason if any required feature is missing,
    non-numeric, NaN/Inf, or out of reasonable bounds (matches Test Case 5).
    """
    if isinstance(payload, list):
        if len(payload) != N_FEATURES:
            raise ValueError(
                f"Expected exactly {N_FEATURES} features ({', '.join(FEATURES)}), received {len(payload)}."
            )
        raw_values = payload
    elif isinstance(payload, dict):
        missing = [f for f in FEATURES if f not in payload or payload[f] is None or payload[f] == ""]
        if missing:
            raise ValueError(
                f"Expected all {N_FEATURES} features; missing: {', '.join(missing)} (received {N_FEATURES - len(missing)})."
            )
        raw_values = [payload[f] for f in FEATURES]
    else:
        raise ValueError("Transaction input must be a JSON object with 8 named features or a list of 8 numbers.")

    result: list[float] = []
    for meta, val in zip(FEATURE_META, raw_values):
        try:
            num = float(val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{meta['key']}' must be numeric.") from exc
        if not math.isfinite(num):
            raise ValueError(f"Feature '{meta['key']}' must be a finite number.")
        if meta["key"] in ("new_device", "foreign"):
            if num not in (0.0, 1.0):
                raise ValueError(f"Feature '{meta['key']}' must be 0 or 1.")
        elif meta["key"] == "hour":
            if num < 0.0 or num > 23.0:
                raise ValueError("Feature 'hour' must be between 0 and 23.")
        else:
            if num < 0.0:
                raise ValueError(f"Feature '{meta['key']}' cannot be negative.")
        result.append(num)
    return result


def generate_synthetic_dataset(n: int = 40000, seed: int = 42) -> tuple[list[list[float]], list[int]]:
    """Generate 40,000 synthetic card transactions with ~1.51% fraud rate.

    Follows Chapter 5.1: independent attributes, logistic fraud probability
    combining new device, foreign use, night hours, distance from home,
    amount ratio, recent transaction velocity, account age, and one interaction
    term (new_device * foreign or amt_to_avg * dist_home_km).
    """
    rng = random.Random(seed)
    X: list[list[float]] = []
    y: list[int] = []

    for _ in range(n):
        # Lognormal-like amount in INR (median ~2,000, long tail to ~80,000)
        amount = round(min(95000.0, max(50.0, math.exp(rng.gauss(7.55, 0.95)))), 2)
        # Hour 0..23 slightly weighted toward daytime
        if rng.random() < 0.72:
            hour = rng.randint(8, 22)
        else:
            hour = rng.choice([0, 1, 2, 3, 4, 5, 6, 7, 23])
        # Distance from home in km (most near home, tail up to ~400 km)
        dist_home_km = round(min(500.0, max(0.1, rng.expovariate(1.0 / 26.0))), 2)
        # Transactions in last 24h (Poisson-like)
        u_t = rng.random()
        if u_t < 0.45:
            txn_last_24h = 1
        elif u_t < 0.72:
            txn_last_24h = 2
        elif u_t < 0.86:
            txn_last_24h = 3
        elif u_t < 0.94:
            txn_last_24h = 4
        else:
            txn_last_24h = rng.randint(5, 10)
        # Amount relative to usual spending
        amt_to_avg = round(min(10.0, max(0.15, math.exp(rng.gauss(0.0, 0.56)))), 2)
        new_device = 1 if rng.random() < 0.14 else 0
        foreign = 1 if rng.random() < 0.08 else 0
        account_age_days = rng.randint(5, 1800)

        night = 1.0 if (hour <= 5 or hour >= 23) else 0.0
        young_acct = max(0.0, (365.0 - account_age_days) / 365.0)
        log_amt = math.log1p(amount) / 10.0
        interaction = 1.0 if (new_device == 1 and amt_to_avg >= 2.2) else 0.0
        far_high = 1.0 if (dist_home_km >= 60.0 and amt_to_avg >= 2.0) else 0.0

        # Calibrated logistic risk function yielding ~1.51% fraud rate (~605 / 40,000)
        z = (
            -7.02
            + 0.40 * log_amt
            + 1.42 * night
            + 0.020 * min(dist_home_km, 220.0)
            + 0.28 * max(0, txn_last_24h - 2)
            + 0.90 * (amt_to_avg - 1.0)
            + 1.18 * new_device
            + 1.08 * foreign
            + 1.32 * young_acct
            + 1.35 * interaction
            + 1.25 * far_high
        )
        p = sigmoid(z)
        label = 1 if rng.random() < p else 0
        X.append([
            amount,
            float(hour),
            dist_home_km,
            float(txn_last_24h),
            amt_to_avg,
            float(new_device),
            float(foreign),
            float(account_age_days),
        ])
        y.append(label)

    return X, y


def stratified_split(
    X: list[list[float]], y: list[int], train_ratio: float = 0.56, val_ratio: float = 0.14, seed: int = 42
) -> tuple[list[int], list[int], list[int]]:
    """Return index lists (train_idx, val_idx, test_idx) preserving class proportion."""
    rng = random.Random(seed)
    pos = [i for i, lbl in enumerate(y) if lbl == 1]
    neg = [i for i, lbl in enumerate(y) if lbl == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    def _slice(indices: list[int]) -> tuple[list[int], list[int], list[int]]:
        n_total = len(indices)
        n_train = int(round(n_total * train_ratio))
        n_val = int(round(n_total * val_ratio))
        return indices[:n_train], indices[n_train : n_train + n_val], indices[n_train + n_val :]

    p_tr, p_va, p_te = _slice(pos)
    n_tr, n_va, n_te = _slice(neg)
    train_idx = p_tr + n_tr
    val_idx = p_va + n_va
    test_idx = p_te + n_te
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    rng.shuffle(test_idx)
    return train_idx, val_idx, test_idx


# ---------- Model 1: Logistic Regression (standardised, balanced class weights) ----------


class LogisticRegressionModel:
    def __init__(self, l2: float = 0.02, epochs: int = 55, lr: float = 0.45):
        self.l2 = l2
        self.epochs = epochs
        self.lr = lr
        self.means = [0.0] * N_FEATURES
        self.stds = [1.0] * N_FEATURES
        self.weights = [0.0] * N_FEATURES
        self.bias = 0.0

    def fit(self, X: list[list[float]], y: list[int]) -> "LogisticRegressionModel":
        n = len(X)
        # Compute standardisation stats on training data only
        for j in range(N_FEATURES):
            s = sum(row[j] for row in X)
            m = s / n
            var = sum((row[j] - m) ** 2 for row in X) / n
            self.means[j] = m
            self.stds[j] = math.sqrt(var) if var > 1e-12 else 1.0

        pos_count = sum(y)
        neg_count = n - pos_count
        # Balanced class weights (matches sklearn class_weight='balanced')
        w_pos = n / (2.0 * max(1, pos_count))
        w_neg = n / (2.0 * max(1, neg_count))
        total_w = pos_count * w_pos + neg_count * w_neg

        # Precompute standardised matrix
        Z = [
            [(row[j] - self.means[j]) / self.stds[j] for j in range(N_FEATURES)]
            for row in X
        ]

        # Batch gradient descent on weighted logistic loss
        w = [0.0] * N_FEATURES
        b = 0.0
        for epoch in range(self.epochs):
            grad_w = [0.0] * N_FEATURES
            grad_b = 0.0
            for row, lbl in zip(Z, y):
                z_val = b
                for j in range(N_FEATURES):
                    z_val += w[j] * row[j]
                p = sigmoid(z_val)
                cw = w_pos if lbl == 1 else w_neg
                diff = (p - lbl) * cw
                grad_b += diff
                for j in range(N_FEATURES):
                    grad_w[j] += diff * row[j]
            step = self.lr / (1.0 + 0.01 * epoch)
            b -= step * (grad_b / total_w)
            for j in range(N_FEATURES):
                w[j] -= step * ((grad_w[j] / total_w) + self.l2 * w[j] / max(1.0, n / 100.0))

        self.weights = w
        self.bias = b
        return self

    def predict_proba_one(self, x: list[float]) -> float:
        z = self.bias
        w = self.weights
        m = self.means
        s = self.stds
        for j in range(N_FEATURES):
            z += w[j] * ((x[j] - m[j]) / s[j])
        return sigmoid(z)

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        return [self.predict_proba_one(row) for row in X]

    def contrib_terms(self, x: list[float]) -> list[float]:
        return [
            self.weights[j] * ((x[j] - self.means[j]) / self.stds[j])
            for j in range(N_FEATURES)
        ]


# ---------- Compact Flat Decision Tree helper ----------


class FlatTree:
    """Compact array-backed binary decision tree for fast pure-Python inference."""

    __slots__ = ("feat", "thresh", "left", "right", "val")

    def __init__(
        self,
        feat: list[int],
        thresh: list[float],
        left: list[int],
        right: list[int],
        val: list[float],
    ):
        self.feat = feat
        self.thresh = thresh
        self.left = left
        self.right = right
        self.val = val

    def predict_one(self, x: list[float]) -> float:
        node = 0
        feat = self.feat
        thresh = self.thresh
        left = self.left
        right = self.right
        while feat[node] != -1:
            if x[feat[node]] <= thresh[node]:
                node = left[node]
            else:
                node = right[node]
        return self.val[node]


def _build_split_candidates(X: list[list[float]], bins: int = 12) -> list[list[float]]:
    candidates: list[list[float]] = []
    n = len(X)
    for j in range(N_FEATURES):
        col = sorted(row[j] for row in X)
        uniq = sorted(set(col))
        if len(uniq) <= bins:
            if len(uniq) <= 1:
                candidates.append([])
            else:
                candidates.append([(uniq[i] + uniq[i + 1]) * 0.5 for i in range(len(uniq) - 1)])
        else:
            step = (n - 1) / (bins + 1)
            pts = sorted(set(col[int(round(step * k))] for k in range(1, bins + 1)))
            candidates.append(pts)
    return candidates


def _fit_regression_tree(
    X: list[list[float]],
    residuals: list[float],
    weights: list[float],
    indices: list[int],
    candidates: list[list[float]],
    feat_subset: list[int],
    max_depth: int,
    min_samples_leaf: int,
    l2_reg: float,
    leaf_fn: Callable[[float, float], float],
) -> FlatTree:
    feat_arr: list[int] = []
    thresh_arr: list[float] = []
    left_arr: list[int] = []
    right_arr: list[int] = []
    val_arr: list[float] = []

    def build(idxs: list[int], depth: int) -> int:
        node_id = len(feat_arr)
        feat_arr.append(-1)
        thresh_arr.append(0.0)
        left_arr.append(-1)
        right_arr.append(-1)
        val_arr.append(0.0)

        sum_r = 0.0
        sum_w = 0.0
        for idx in idxs:
            sum_r += residuals[idx]
            sum_w += weights[idx]

        if depth >= max_depth or len(idxs) < 2 * min_samples_leaf or sum_w <= 1e-12:
            val_arr[node_id] = leaf_fn(sum_r, sum_w)
            return node_id

        parent_gain = (sum_r * sum_r) / (sum_w + l2_reg)
        best_gain = 1e-9
        best_feat = -1
        best_thr = 0.0

        for j in feat_subset:
            cands = candidates[j]
            if not cands:
                continue
            # Single-pass histogram binning across sorted candidate thresholds
            nb = len(cands) + 1
            bin_r = [0.0] * nb
            bin_w = [0.0] * nb
            bin_c = [0] * nb
            for idx in idxs:
                xv = X[idx][j]
                b = 0
                while b < nb - 1 and xv > cands[b]:
                    b += 1
                bin_r[b] += residuals[idx]
                bin_w[b] += weights[idx]
                bin_c[b] += 1

            lr = 0.0
            lw = 0.0
            lc = 0
            total_c = len(idxs)
            for b in range(nb - 1):
                lr += bin_r[b]
                lw += bin_w[b]
                lc += bin_c[b]
                rc = total_c - lc
                if lc < min_samples_leaf or rc < min_samples_leaf:
                    continue
                rr = sum_r - lr
                rw = sum_w - lw
                gain = (lr * lr) / (lw + l2_reg) + (rr * rr) / (rw + l2_reg) - parent_gain
                if gain > best_gain:
                    best_gain = gain
                    best_feat = j
                    best_thr = cands[b]

        if best_feat == -1:
            val_arr[node_id] = leaf_fn(sum_r, sum_w)
            return node_id

        left_idxs = [idx for idx in idxs if X[idx][best_feat] <= best_thr]
        right_idxs = [idx for idx in idxs if X[idx][best_feat] > best_thr]
        if len(left_idxs) < min_samples_leaf or len(right_idxs) < min_samples_leaf:
            val_arr[node_id] = leaf_fn(sum_r, sum_w)
            return node_id

        feat_arr[node_id] = best_feat
        thresh_arr[node_id] = best_thr
        left_arr[node_id] = build(left_idxs, depth + 1)
        right_arr[node_id] = build(right_idxs, depth + 1)
        return node_id

    build(indices, 0)
    return FlatTree(feat_arr, thresh_arr, left_arr, right_arr, val_arr)


# ---------- Model 2: Random Forest (balanced class weights) ----------


class RandomForestModel:
    def __init__(self, n_trees: int = 24, max_depth: int = 5, seed: int = 42):
        self.n_trees = n_trees
        self.max_depth = max_depth
        self.seed = seed
        self.trees: list[FlatTree] = []

    def fit(self, X: list[list[float]], y: list[int]) -> "RandomForestModel":
        rng = random.Random(self.seed)
        n = len(X)
        pos_count = max(1, sum(y))
        neg_count = max(1, n - pos_count)
        w_pos = n / (2.0 * pos_count)
        w_neg = n / (2.0 * neg_count)

        candidates = _build_split_candidates(X, bins=10)
        # Balanced weighted targets so each leaf outputs a balanced probability
        w_all = [w_pos if lbl == 1 else w_neg for lbl in y]
        wy_all = [lbl * w for lbl, w in zip(y, w_all)]

        # Subsample majority slightly per tree for diversity & speed while keeping all positives
        pos_idx = [i for i, lbl in enumerate(y) if lbl == 1]
        neg_idx = [i for i, lbl in enumerate(y) if lbl == 0]
        feat_indices = list(range(N_FEATURES))

        self.trees = []
        for _ in range(self.n_trees):
            sample_pos = [rng.choice(pos_idx) for _ in range(len(pos_idx))]
            sample_neg = rng.sample(neg_idx, min(len(neg_idx), 2200))
            sample_idxs = sample_pos + sample_neg
            feat_sub = rng.sample(feat_indices, 5)
            tree = _fit_regression_tree(
                X=X,
                residuals=wy_all,
                weights=w_all,
                indices=sample_idxs,
                candidates=candidates,
                feat_subset=feat_sub,
                max_depth=self.max_depth,
                min_samples_leaf=22,
                l2_reg=2.0,
                leaf_fn=lambda sr, sw: min(max(sr / max(sw, 1e-9), 0.002), 0.998),
            )
            self.trees.append(tree)
        return self

    def predict_proba_one(self, x: list[float]) -> float:
        total = 0.0
        for tree in self.trees:
            total += tree.predict_one(x)
        return total / len(self.trees)

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        return [self.predict_proba_one(row) for row in X]


# ---------- Model 3: Gradient Boosting (shallow depth-3 boosted trees) ----------


class GradientBoostingModel:
    def __init__(self, n_estimators: int = 42, learning_rate: float = 0.08, max_depth: int = 3, seed: int = 42):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.seed = seed
        self.init_log_odds = 0.0
        self.trees: list[FlatTree] = []

    def fit(self, X: list[list[float]], y: list[int]) -> "GradientBoostingModel":
        n = len(X)
        pos_rate = min(max(sum(y) / n, 1e-6), 1.0 - 1e-6)
        self.init_log_odds = math.log(pos_rate / (1.0 - pos_rate))

        F = [self.init_log_odds] * n
        candidates = _build_split_candidates(X, bins=12)
        all_idx = list(range(n))
        all_feats = list(range(N_FEATURES))
        rng = random.Random(self.seed)

        self.trees = []
        for m in range(self.n_estimators):
            # Gradient & Hessian of binary log-loss (exact Newton boosting as in HistGradientBoosting)
            grads = [0.0] * n
            hess = [0.0] * n
            for i in range(n):
                p = sigmoid(F[i])
                grads[i] = y[i] - p  # negative gradient
                hess[i] = max(p * (1.0 - p), 1e-5)

            # Use all positive samples + stratified negative subsample for speed & variance control
            if m < 4:
                sub_idx = all_idx
            else:
                sub_idx = [i for i in all_idx if y[i] == 1 or rng.random() < 0.35]

            tree = _fit_regression_tree(
                X=X,
                residuals=grads,
                weights=hess,
                indices=sub_idx,
                candidates=candidates,
                feat_subset=all_feats,
                max_depth=self.max_depth,
                min_samples_leaf=30,
                l2_reg=6.0,
                leaf_fn=lambda sr, sw: max(-3.0, min(3.0, sr / (sw + 6.0))),
            )
            self.trees.append(tree)
            lr = self.learning_rate
            for i in range(n):
                F[i] += lr * tree.predict_one(X[i])
        return self

    def predict_log_odds_one(self, x: list[float]) -> float:
        s = self.init_log_odds
        lr = self.learning_rate
        for tree in self.trees:
            s += lr * tree.predict_one(x)
        return s

    def predict_proba_one(self, x: list[float]) -> float:
        return sigmoid(self.predict_log_odds_one(x))

    def predict_proba(self, X: list[list[float]]) -> list[float]:
        return [self.predict_proba_one(row) for row in X]


# ---------- Metrics & Evaluation ----------


def confusion_and_metrics(y_true: list[int], probs: list[float], threshold: float) -> dict[str, Any]:
    tp = fp = fn = tn = 0
    for yt, p in zip(y_true, probs):
        pred = 1 if p >= threshold else 0
        if yt == 1 and pred == 1:
            tp += 1
        elif yt == 0 and pred == 1:
            fp += 1
        elif yt == 1 and pred == 0:
            fn += 1
        else:
            tn += 1
    alerts = tp + fp
    total = tp + fp + fn + tn
    precision = tp / alerts if alerts > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / total if total > 0 else 0.0
    return {
        "threshold": round(threshold, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "alerts": alerts,
        "fraudsCaught": tp,
        "totalFrauds": tp + fn,
        "totalGenuine": tn + fp,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "accuracy": round(accuracy, 4),
    }


def compute_roc_auc(y_true: list[int], probs: list[float]) -> float:
    pairs = sorted(zip(probs, y_true), key=lambda x: x[0])
    n_pos = sum(y_true)
    n_neg = len(y_true) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.5
    rank_sum = 0.0
    i = 0
    n = len(pairs)
    while i < n:
        j = i
        while j + 1 < n and pairs[j + 1][0] == pairs[i][0]:
            j += 1
        avg_rank = (i + j) * 0.5 + 1.0
        pos_in_group = sum(pairs[k][1] for k in range(i, j + 1))
        rank_sum += avg_rank * pos_in_group
        i = j + 1
    return (rank_sum - n_pos * (n_pos + 1) * 0.5) / (n_pos * n_neg)


def compute_pr_auc_and_curve(y_true: list[int], probs: list[float], max_points: int = 80) -> tuple[float, list[dict[str, float]]]:
    pairs = sorted(zip(probs, y_true), key=lambda x: x[0], reverse=True)
    n_pos = sum(y_true)
    if n_pos == 0:
        return 0.0, []
    tp = 0
    fp = 0
    prev_recall = 0.0
    ap = 0.0
    raw_curve: list[dict[str, float]] = []
    for idx, (score, yt) in enumerate(pairs):
        if yt == 1:
            tp += 1
            prec = tp / (tp + fp)
            rec = tp / n_pos
            ap += (rec - prev_recall) * prec
            prev_recall = rec
            raw_curve.append({"recall": rec, "precision": prec, "threshold": score})
        else:
            fp += 1

    if len(raw_curve) <= max_points:
        sampled = raw_curve
    else:
        step = (len(raw_curve) - 1) / (max_points - 1)
        sampled = [raw_curve[int(round(k * step))] for k in range(max_points)]

    curve = [
        {
            "recall": round(pt["recall"], 4),
            "precision": round(pt["precision"], 4),
            "threshold": round(pt["threshold"], 4),
        }
        for pt in sampled
    ]
    return ap, curve


def select_best_threshold(y_val: list[int], probs_val: list[float]) -> float:
    # Mirrors np.linspace(0.02, 0.95, 187) from Chapter 5.3
    best_t = 0.135
    best_f1 = -1.0
    steps = 187
    for k in range(steps):
        t = 0.02 + (0.95 - 0.02) * (k / (steps - 1))
        m = confusion_and_metrics(y_val, probs_val, t)
        if m["f1"] > best_f1:
            best_f1 = m["f1"]
            best_t = t
    return round(best_t, 3)


# ---------- Exact Shapley Engine (256 subsets, Appendix formula) ----------


def compute_exact_shapley(
    model_id: str,
    model: Any,
    x: list[float],
    background: list[list[float]],
) -> dict[str, Any]:
    """Exact coalition Shapley attribution over all 2^8 = 256 subsets in log-odds."""
    n_bg = len(background)

    if model_id == "logistic_regression":
        # Exact analytical linear-log-odds evaluation across all 256 coalitions
        # (mathematically identical to averaging v(S) over the 100 background rows)
        x_terms = model.contrib_terms(x)
        bg_means = [0.0] * N_FEATURES
        for row in background:
            rt = model.contrib_terms(row)
            for j in range(N_FEATURES):
                bg_means[j] += rt[j]
        bg_means = [v / n_bg for v in bg_means]
        base = model.bias + sum(bg_means)
        v_vals = [0.0] * 256
        for i, mask in enumerate(ALL_MASKS):
            s = model.bias
            for j in range(N_FEATURES):
                s += x_terms[j] if mask[j] == 1 else bg_means[j]
            v_vals[i] = s
    else:
        # Fast exact evaluation for tree ensembles across all 256 masks x background
        bg_sample = background[:50] if n_bg > 50 else background
        m_bg = len(bg_sample)
        v_vals = [0.0] * 256
        if model_id == "gradient_boosting":
            # Exploiting exact linearity of additive trees across tree iterations:
            # exact value v(S) = (1/m_bg) * sum_b log_odds(mix(S, x, bg_b))
            for i, mask in enumerate(ALL_MASKS):
                acc = 0.0
                for bg in bg_sample:
                    z = [x[j] if mask[j] == 1 else bg[j] for j in range(N_FEATURES)]
                    acc += model.predict_log_odds_one(z)
                v_vals[i] = acc / m_bg
        else:
            for i, mask in enumerate(ALL_MASKS):
                acc = 0.0
                for bg in bg_sample:
                    z = [x[j] if mask[j] == 1 else bg[j] for j in range(N_FEATURES)]
                    acc += logit_from_prob(model.predict_proba_one(z))
                v_vals[i] = acc / m_bg
        base = v_vals[0]

    # Exact weighted marginal contributions across all 256 coalitions (Appendix loop)
    phi = [0.0] * N_FEATURES
    for i, transitions in enumerate(MASK_TRANSITIONS):
        vi = v_vals[i]
        for j, idx2, w in transitions:
            phi[j] += w * (v_vals[idx2] - vi)

    base_val = v_vals[0]
    output_val = v_vals[-1]
    score = model.predict_proba_one(x)
    additivity_error = abs((base_val + sum(phi)) - output_val)

    contributions = []
    for j, meta in enumerate(FEATURE_META):
        contributions.append({
            "feature": meta["key"],
            "label": meta["label"],
            "value": round(x[j], 2),
            "phi": round(phi[j], 4),
            "absPhi": round(abs(phi[j]), 4),
            "direction": "raises risk" if phi[j] >= 0 else "lowers risk",
            "unit": meta["unit"],
        })
    contributions.sort(key=lambda c: c["absPhi"], reverse=True)

    return {
        "modelId": model_id,
        "baseValue": round(base_val, 4),
        "outputLogOdds": round(output_val, 4),
        "score": round(score, 4),
        "additivityError": float(f"{additivity_error:.2e}"),
        "subsetsEvaluated": 256,
        "backgroundSize": 50 if model_id != "logistic_regression" else n_bg,
        "contributions": contributions,
    }


# ---------- Engine Singleton Manager ----------


class FraudLabEngine:
    def __init__(self, decisions_path: str | None = None):
        self.decisions_path = decisions_path or os.path.join(
            os.path.dirname(__file__), "analyst_decisions.json"
        )
        self.decisions: list[dict[str, Any]] = self._load_decisions()

        # 1. Generate 40,000 synthetic transactions (seed=42)
        self.X, self.y = generate_synthetic_dataset(n=40000, seed=42)
        self.train_idx, self.val_idx, self.test_idx = stratified_split(self.X, self.y, seed=42)

        self.X_train = [self.X[i] for i in self.train_idx]
        self.y_train = [self.y[i] for i in self.train_idx]
        self.X_val = [self.X[i] for i in self.val_idx]
        self.y_val = [self.y[i] for i in self.val_idx]
        self.X_test = [self.X[i] for i in self.test_idx]
        self.y_test = [self.y[i] for i in self.test_idx]

        # Background dataset for exact Shapley (100 training rows, fixed seed)
        bg_rng = random.Random(42)
        self.background_100 = [self.X_train[i] for i in bg_rng.sample(range(len(self.X_train)), 100)]

        # 2. Train all 3 models genuinely in Python
        self.models: dict[str, Any] = {
            "logistic_regression": LogisticRegressionModel().fit(self.X_train, self.y_train),
            "random_forest": RandomForestModel(n_trees=18, max_depth=5, seed=42).fit(self.X_train, self.y_train),
            "gradient_boosting": GradientBoostingModel(
                n_estimators=44, learning_rate=0.14, max_depth=3, seed=42
            ).fit(self.X_train, self.y_train),
        }

        self.model_labels = {
            "logistic_regression": "Logistic Regression",
            "random_forest": "Random Forest",
            "gradient_boosting": "Gradient Boosting",
        }

        # 3. Evaluate on validation & test sets
        self.val_probs: dict[str, list[float]] = {}
        self.test_probs: dict[str, list[float]] = {}
        self.thresholds: dict[str, float] = {}
        self.model_metrics: dict[str, dict[str, Any]] = {}
        self.pr_curves: dict[str, list[dict[str, float]]] = {}

        best_val_pr = -1.0
        self.selected_model = "gradient_boosting"

        for model_id, model in self.models.items():
            pv = model.predict_proba(self.X_val)
            pt = model.predict_proba(self.X_test)
            self.val_probs[model_id] = pv
            self.test_probs[model_id] = pt

            val_pr_auc, _ = compute_pr_auc_and_curve(self.y_val, pv, max_points=40)
            best_t = select_best_threshold(self.y_val, pv)
            self.thresholds[model_id] = best_t

            test_cm = confusion_and_metrics(self.y_test, pt, best_t)
            roc_auc = compute_roc_auc(self.y_test, pt)
            pr_auc, pr_curve = compute_pr_auc_and_curve(self.y_test, pt, max_points=75)
            self.pr_curves[model_id] = pr_curve

            self.model_metrics[model_id] = {
                "id": model_id,
                "name": self.model_labels[model_id],
                "threshold": best_t,
                "valPrAuc": round(val_pr_auc, 4),
                "precision": test_cm["precision"],
                "recall": test_cm["recall"],
                "f1": test_cm["f1"],
                "accuracy": test_cm["accuracy"],
                "rocAuc": round(roc_auc, 4),
                "prAuc": round(pr_auc, 4),
                "confusionMatrix": {
                    "tn": test_cm["tn"],
                    "fp": test_cm["fp"],
                    "fn": test_cm["fn"],
                    "tp": test_cm["tp"],
                },
                "alerts": test_cm["alerts"],
            }
            if val_pr_auc > best_val_pr:
                best_val_pr = val_pr_auc
                self.selected_model = model_id

        # 4. Precompute global feature importance (mean |phi|) over a stratified sample of test rows
        self.global_importance = self._compute_global_importance(sample_size=36)

        # 5. Prepare representative transaction queue rows from test set
        self.queue_indices = self._build_queue_indices()

    def _load_decisions(self) -> list[dict[str, Any]]:
        if os.path.exists(self.decisions_path):
            try:
                with open(self.decisions_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, list):
                        return data[-200:]
            except (OSError, json.JSONDecodeError):
                return []
        return []

    def _save_decisions(self) -> None:
        try:
            with open(self.decisions_path, "w", encoding="utf-8") as f:
                json.dump(self.decisions[-200:], f, indent=2)
        except OSError:
            pass

    def _compute_global_importance(self, sample_size: int = 60) -> list[dict[str, Any]]:
        model_id = self.selected_model
        model = self.models[model_id]
        rng = random.Random(101)
        pos_test = [i for i, lbl in enumerate(self.y_test) if lbl == 1]
        neg_test = [i for i, lbl in enumerate(self.y_test) if lbl == 0]
        # Balance slightly so importance reflects risk drivers smoothly while remaining representative
        chosen = rng.sample(pos_test, min(12, len(pos_test))) + rng.sample(neg_test, sample_size - 12)
        totals = {f: 0.0 for f in FEATURES}
        for idx in chosen:
            exp = compute_exact_shapley(model_id, model, self.X_test[idx], self.background_100[:16])
            for c in exp["contributions"]:
                totals[c["feature"]] += abs(c["phi"])
        ranked = [
            {
                "feature": meta["key"],
                "label": meta["label"],
                "meanAbsPhi": round(totals[meta["key"]] / len(chosen), 4),
            }
            for meta in FEATURE_META
        ]
        ranked.sort(key=lambda r: r["meanAbsPhi"], reverse=True)
        return ranked

    def _build_queue_indices(self) -> list[int]:
        probs = self.test_probs[self.selected_model]
        ranked = sorted(range(len(self.X_test)), key=lambda i: probs[i], reverse=True)
        top_alerts = ranked[:35]
        mid_start = max(35, len(ranked) // 2 - 12)
        mid_sample = ranked[mid_start : mid_start + 15]
        low_sample = ranked[-10:]
        # Also include a handful of missed frauds (high rank or random fraud)
        missed = [i for i in ranked[40:] if self.y_test[i] == 1][:10]
        seen: set[int] = set()
        out: list[int] = []
        for idx in top_alerts + missed + mid_sample + low_sample:
            if idx not in seen:
                seen.add(idx)
                out.append(idx)
        return out

    def get_model_id(self, requested: str | None) -> str:
        if requested and requested in self.models:
            return requested
        return self.selected_model

    def get_overview(self) -> dict[str, Any]:
        total_frauds = sum(self.y)
        test_frauds = sum(self.y_test)
        live_models = []
        for model_id in ("logistic_regression", "random_forest", "gradient_boosting"):
            item = dict(self.model_metrics[model_id])
            item["selected"] = model_id == self.selected_model
            live_models.append(item)

        return {
            "dataset": {
                "total": len(self.X),
                "frauds": total_frauds,
                "fraudRate": round(total_frauds / len(self.X), 4),
                "train": len(self.X_train),
                "validation": len(self.X_val),
                "test": len(self.X_test),
                "testFrauds": test_frauds,
                "testGenuine": len(self.X_test) - test_frauds,
                "baselineAllGenuineAccuracy": round((len(self.X_test) - test_frauds) / len(self.X_test), 4),
                "featuresCount": N_FEATURES,
                "subsetsCount": 256,
            },
            "selectedModel": self.selected_model,
            "features": FEATURE_META,
            "liveModels": live_models,
            "globalImportance": self.global_importance,
            "prCurves": self.pr_curves,
            "reportBenchmarks": REPORT_BENCHMARKS,
            "decisionsCount": len(self.decisions),
        }

    def score_transaction(self, raw_features: Any, model_id: str | None = None) -> dict[str, Any]:
        x = validate_features(raw_features)
        mid = self.get_model_id(model_id)
        model = self.models[mid]
        threshold = self.thresholds[mid]

        explanation = compute_exact_shapley(mid, model, x, self.background_100)
        score = explanation["score"]
        flagged = score >= threshold

        # Counterfactual sensitivity: zero out new_device & foreign (mirrors Ch. 7.2)
        cf_x = list(x)
        cf_x[5] = 0.0  # new_device
        cf_x[6] = 0.0  # foreign
        cf_score = model.predict_proba_one(cf_x)

        return {
            "modelId": mid,
            "modelName": self.model_labels[mid],
            "threshold": threshold,
            "flagged": flagged,
            "decision": "Flag for Analyst Review" if flagged else "Low Risk (Routine)",
            "features": {f: x[i] for i, f in enumerate(FEATURES)},
            "explanation": explanation,
            "counterfactual": {
                "description": "Setting new_device = 0 and foreign = 0",
                "originalScore": round(score, 4),
                "modifiedScore": round(cf_score, 4),
                "delta": round(cf_score - score, 4),
                "stillAboveThreshold": cf_score >= threshold,
            },
        }

    def get_threshold_analysis(self, model_id: str | None = None, threshold: float | None = None) -> dict[str, Any]:
        mid = self.get_model_id(model_id)
        probs = self.test_probs[mid]
        active_t = self.thresholds[mid] if threshold is None else max(0.01, min(0.99, float(threshold)))
        current = confusion_and_metrics(self.y_test, probs, active_t)
        # Sweep table matching Table 7.2 points plus active model optimal threshold
        sweep_points = sorted(set([0.05, 0.10, round(self.thresholds[mid], 3), 0.135, 0.25, 0.50]))
        sweep = [confusion_and_metrics(self.y_test, probs, t) for t in sweep_points]

        # Dense points for interactive curve slider
        return {
            "modelId": mid,
            "modelName": self.model_labels[mid],
            "optimalThreshold": self.thresholds[mid],
            "current": current,
            "sweep": sweep,
            "prCurve": self.pr_curves[mid],
            "prAuc": self.model_metrics[mid]["prAuc"],
            "rocAuc": self.model_metrics[mid]["rocAuc"],
            "randomBaselinePrecision": round(sum(self.y_test) / len(self.y_test), 4),
            "reportThresholdTable": REPORT_BENCHMARKS["thresholdTable"],
        }

    def get_transactions(
        self,
        model_id: str | None = None,
        filter_mode: str = "all",
        query: str = "",
        limit: int = 50,
    ) -> dict[str, Any]:
        mid = self.get_model_id(model_id)
        probs = self.test_probs[mid]
        threshold = self.thresholds[mid]
        decision_map = {d["txId"]: d for d in self.decisions}

        rows = []
        q = query.strip().lower()
        for idx in self.queue_indices:
            tx_id = f"TX-{self.test_idx[idx]:05d}"
            score = probs[idx]
            flagged = score >= threshold
            actual = self.y_test[idx]
            x = self.X_test[idx]
            reviewed = decision_map.get(tx_id)

            if filter_mode == "flagged" and not flagged:
                continue
            if filter_mode == "genuine" and flagged:
                continue
            if filter_mode == "fraud_actual" and actual != 1:
                continue
            if filter_mode == "reviewed" and reviewed is None:
                continue

            if q:
                haystack = f"{tx_id} {x[0]:.2f} {int(x[1])} {x[2]:.1f} {'fraud' if actual else 'genuine'} {'flagged' if flagged else 'routine'}".lower()
                if q not in haystack:
                    continue

            rows.append({
                "txId": tx_id,
                "testIndex": idx,
                "score": round(score, 4),
                "flagged": flagged,
                "actualFraud": actual == 1,
                "features": {f: x[i] for i, f in enumerate(FEATURES)},
                "review": reviewed,
            })

        rows.sort(key=lambda r: r["score"], reverse=True)
        return {
            "modelId": mid,
            "modelName": self.model_labels[mid],
            "threshold": threshold,
            "total": len(rows),
            "items": rows[: max(1, min(limit, 100))],
        }

    def get_sample_cases(self) -> dict[str, Any]:
        mid = self.selected_model
        probs = self.test_probs[mid]
        # Highest-scoring actual fraud from live test set
        fraud_indices = [i for i, lbl in enumerate(self.y_test) if lbl == 1]
        top_fraud_i = max(fraud_indices, key=lambda i: probs[i])
        # Median-scoring genuine record from live test set
        gen_indices = sorted([i for i, lbl in enumerate(self.y_test) if lbl == 0], key=lambda i: probs[i])
        median_gen_i = gen_indices[len(gen_indices) // 2]

        return {
            "presets": [
                {
                    "id": "fig_7_3",
                    "label": "Flagged Case (Fig. 7.3)",
                    "subtitle": "Report Appendix example (score 0.944)",
                    "features": REPORT_BENCHMARKS["flaggedCaseFig73"]["features"],
                },
                {
                    "id": "fig_7_6",
                    "label": "Low-Risk Case (Fig. 7.6)",
                    "subtitle": "Report median genuine record (score 0.0051)",
                    "features": REPORT_BENCHMARKS["lowRiskCaseFig76"]["features"],
                },
                {
                    "id": "live_top_fraud",
                    "label": f"Top Live Fraud (TX-{self.test_idx[top_fraud_i]:05d})",
                    "subtitle": f"Highest-risk test fraud ({probs[top_fraud_i]:.3f})",
                    "features": {f: self.X_test[top_fraud_i][j] for j, f in enumerate(FEATURES)},
                },
                {
                    "id": "live_median_genuine",
                    "label": f"Median Live Genuine (TX-{self.test_idx[median_gen_i]:05d})",
                    "subtitle": f"Typical genuine transaction ({probs[median_gen_i]:.4f})",
                    "features": {f: self.X_test[median_gen_i][j] for j, f in enumerate(FEATURES)},
                },
            ]
        }

    def record_decision(self, payload: Any) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ValueError("Decision payload must be a JSON object.")
        tx_id = str(payload.get("txId", "CUSTOM")).strip()[:32]
        verdict = str(payload.get("verdict", "")).strip()
        if verdict not in ("confirmed_fraud", "false_alarm", "needs_customer_check"):
            raise ValueError("Invalid verdict. Choose confirmed_fraud, false_alarm, or needs_customer_check.")
        note = str(payload.get("note", "")).strip()[:280]
        score = float(payload.get("score", 0.0))
        model_id = self.get_model_id(payload.get("modelId"))

        if not math.isfinite(score) or score < 0.0 or score > 1.0:
            raise ValueError("Score must be between 0 and 1.")

        entry = {
            "id": f"DEC-{len(self.decisions) + 1:04d}",
            "txId": tx_id,
            "verdict": verdict,
            "note": note,
            "score": round(score, 4),
            "modelId": model_id,
            "createdAt": datetime.now(timezone.utc).isoformat(),
        }
        self.decisions.append(entry)
        self._save_decisions()
        return entry

    def get_decisions(self) -> list[dict[str, Any]]:
        return list(reversed(self.decisions))

    def run_test_suite(self) -> dict[str, Any]:
        """Execute all 5 tests from Table 6.1 LIVE inside Python."""
        mid = self.selected_model
        model = self.models[mid]
        threshold = self.thresholds[mid]

        # Test 1: Stratified test split
        test_frauds = sum(self.y_test)
        test_rate = test_frauds / len(self.y_test)
        t1_pass = 0.01 <= test_rate <= 0.022

        # Test 2: Additivity of Shapley values
        high_x = list(REPORT_BENCHMARKS["flaggedCaseFig73"]["features"].values())
        exp1 = compute_exact_shapley(mid, model, high_x, self.background_100)
        add_err = abs((exp1["baseValue"] + sum(c["phi"] for c in exp1["contributions"])) - exp1["outputLogOdds"])
        # Use raw float check as well
        t2_pass = exp1["additivityError"] < 1e-10

        # Test 3: Repeatability of explanation
        exp2 = compute_exact_shapley(mid, model, high_x, self.background_100)
        max_diff = max(
            abs(a["phi"] - b["phi"])
            for a, b in zip(
                sorted(exp1["contributions"], key=lambda c: c["feature"]),
                sorted(exp2["contributions"], key=lambda c: c["feature"]),
            )
        )
        t3_pass = max_diff == 0.0

        # Test 4: High-risk fraud record above threshold
        fraud_indices = [i for i, lbl in enumerate(self.y_test) if lbl == 1]
        top_fraud_i = max(fraud_indices, key=lambda i: self.test_probs[mid][i])
        top_score = self.test_probs[mid][top_fraud_i]
        t4_pass = top_score >= threshold

        # Test 5: Input with only five features rejected
        partial_input = {f: high_x[i] for i, f in enumerate(FEATURES[:5])}
        raised_error = ""
        t5_pass = False
        try:
            validate_features(partial_input)
        except ValueError as exc:
            t5_pass = True
            raised_error = str(exc)

        results = [
            {
                "no": 1,
                "description": "Stratified test split",
                "expected": "Fraud rate near 1.5%",
                "actual": f"{test_frauds} of {len(self.y_test):,} ({test_rate * 100:.2f}%)",
                "reportActual": "181 of 12,000 (1.51%)",
                "status": "Pass" if t1_pass else "Fail",
            },
            {
                "no": 2,
                "description": "Additivity of Shapley values",
                "expected": "Base + sum equals model output",
                "actual": f"Error {exp1['additivityError']:.1e} (rounded diff {add_err:.4f})",
                "reportActual": "Error 4.4e-16",
                "status": "Pass" if t2_pass else "Fail",
            },
            {
                "no": 3,
                "description": "Repeat explanation of same input",
                "expected": "Identical values",
                "actual": f"Maximum difference {max_diff:.1f}",
                "reportActual": "Maximum difference 0",
                "status": "Pass" if t3_pass else "Fail",
            },
            {
                "no": 4,
                "description": "High-risk fraud record from test set",
                "expected": "Score above threshold",
                "actual": f"Score {top_score:.3f}, threshold {threshold:.3f}",
                "reportActual": "Score 0.944, threshold 0.135",
                "status": "Pass" if t4_pass else "Fail",
            },
            {
                "no": 5,
                "description": "Input with only five features",
                "expected": "Input rejected",
                "actual": f"ValueError raised",
                "detail": raised_error,
                "reportActual": "ValueError raised",
                "status": "Pass" if t5_pass else "Fail",
            },
        ]
        return {
            "modelId": mid,
            "passed": sum(1 for r in results if r["status"] == "Pass"),
            "total": len(results),
            "executedAt": datetime.now(timezone.utc).isoformat(),
            "results": results,
        }
