"""
Two-stage runtime prediction (classification -> regression) on sacct-like data.

Stage 1 (classification):
  predict label based on ratio = ElapsedRaw / TimelimitRaw
    0: very short (<5%)
    1: normal (default)
    2: overtime risk (>95%)

Stage 2 (regression):
  predict ElapsedRaw (seconds).

Note:
This script is designed to be compatible with your company `sacct` export fields
and can be trained on:
  - company pipe-delimited export (job_history.csv)
  - Eagle dataset (via conversion)
  - HPC2N dataset (via conversion)
"""

from __future__ import annotations

import argparse
import os
from typing import Dict

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import LabelEncoder

from feature_engineering import FeatureEngineer

try:
    import xgboost as xgb
    XGB_OK = True
except Exception:
    XGB_OK = False

from company_sacct_loader import (
    CompanySacctLikeLoader,
    SacctLikeConfig,
    eagle_to_sacct_like,
    hpc2n_to_sacct_like,
)


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    err = np.abs(y_true - y_pred)
    mae = float(np.mean(err))
    rmse = float(np.sqrt(np.mean((y_true - y_pred) ** 2)))
    mape = float(np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100.0)
    return {
        "MAE": mae,
        "RMSE": rmse,
        "MAPE": mape,
        "P50_Error": float(np.percentile(err, 50)),
        "P90_Error": float(np.percentile(err, 90)),
        "P95_Error": float(np.percentile(err, 95)),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["company_csv", "eagle_parquet", "hpc2n_swf"], required=True)
    p.add_argument("--path", required=True)
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--output-dir", type=str, default="./models_two_stage")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--last-n-user-jobs", type=int, default=10)
    args = p.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # 1) Load into sacct-like schema
    if args.source == "company_csv":
        loader = CompanySacctLikeLoader(args.path, SacctLikeConfig(last_n_user_jobs=args.last_n_user_jobs))
        df = loader.load()
    elif args.source == "eagle_parquet":
        df = eagle_to_sacct_like(args.path, max_rows=args.max_rows)
        # use the same loader pipeline by writing into loader.df
        loader = CompanySacctLikeLoader("__in_memory__", SacctLikeConfig(last_n_user_jobs=args.last_n_user_jobs))
        loader.df = df
        # apply similar filtering/typing as company loader
        loader.df = loader.df.dropna(subset=["ElapsedRaw"])
    else:
        df = hpc2n_to_sacct_like(args.path, max_rows=args.max_rows)
        loader = CompanySacctLikeLoader("__in_memory__", SacctLikeConfig(last_n_user_jobs=args.last_n_user_jobs))
        loader.df = df

    # 2) Build features + two targets
    X_df, y_class, y_reg = loader.build_features_and_targets()

    # Split (same indices for both tasks). Prefer stratify for classification if feasible.
    stratify_y = None
    if y_class.nunique() >= 2:
        # stratify requires at least 2 samples per class
        vc = y_class.value_counts()
        if (vc.min() >= 2) and (len(y_class) >= 10):
            stratify_y = y_class

    X_train, X_test, y1_train, y1_test, y2_train, y2_test = train_test_split(
        X_df, y_class, y_reg, test_size=0.2, random_state=args.seed, stratify=stratify_y
    )
    X_train, X_val, y1_train, y1_val, y2_train, y2_val = train_test_split(
        X_train,
        y1_train,
        y2_train,
        test_size=0.1 / 0.8,
        random_state=args.seed,
    )

    # 3) Feature engineering (encode categoricals etc.)
    fe = FeatureEngineer()
    X_train_np = fe.fit_transform(X_train, None)
    X_val_np = fe.transform(X_val)
    X_test_np = fe.transform(X_test)

    # 4) Stage 1: classification
    if not XGB_OK:
        raise ImportError("xgboost is required for train_two_stage.py right now.")

    clf = None
    le = None
    num_class = int(y1_train.nunique())
    if num_class < 2:
        print("\n" + "=" * 80)
        print("Stage 1 (classification) skipped")
        print("=" * 80)
        print("Reason: training split contains only one class. (Common when Timelimit is constant and jobs are all very short.)")
    else:
        # XGBoost's sklearn wrapper switches between binary/multiclass based on y.
        # Our labels might be a subset on small samples, so we remap to 0..K-1.
        le = LabelEncoder()
        y1_train_enc = le.fit_transform(y1_train.values)
        y1_val_enc = le.transform(y1_val.values)
        y1_test_enc = le.transform(y1_test.values)

        k = len(le.classes_)
        clf_params = dict(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=args.seed,
        )
        if k > 2:
            clf = xgb.XGBClassifier(**clf_params, objective="multi:softprob", num_class=k, eval_metric="mlogloss")
        else:
            clf = xgb.XGBClassifier(**clf_params, objective="binary:logistic", eval_metric="logloss")

        try:
            clf.fit(X_train_np, y1_train_enc, eval_set=[(X_val_np, y1_val_enc)], verbose=False)
        except TypeError:
            clf.fit(X_train_np, y1_train_enc)

        y1_pred_enc = clf.predict(X_test_np)
        y1_pred = le.inverse_transform(y1_pred_enc.astype(int))
        print("\n" + "=" * 80)
        print("Stage 1 (classification) - test report")
        print("=" * 80)
        print(classification_report(y1_test.values, y1_pred, digits=4))
        print("confusion_matrix:\n", confusion_matrix(y1_test.values, y1_pred))

    # 5) Stage 2: regression
    # If stage-1 classifier exists, append its predicted probabilities as extra features.
    if clf is None:
        X2_train, X2_val, X2_test = X_train_np, X_val_np, X_test_np
    else:
        proba_train = clf.predict_proba(X_train_np)
        proba_val = clf.predict_proba(X_val_np)
        proba_test = clf.predict_proba(X_test_np)
        X2_train = np.hstack([X_train_np, proba_train])
        X2_val = np.hstack([X_val_np, proba_val])
        X2_test = np.hstack([X_test_np, proba_test])

    reg = xgb.XGBRegressor(
        n_estimators=400,
        max_depth=7,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=args.seed,
    )
    # keep xgboost-version compatibility: try eval_set; else fallback
    try:
        reg.fit(X2_train, y2_train.values, eval_set=[(X2_val, y2_val.values)], verbose=False)
    except TypeError:
        reg.fit(X2_train, y2_train.values)

    y2_pred = reg.predict(X2_test)
    m = _reg_metrics(y2_test.values, y2_pred)
    print("\n" + "=" * 80)
    print("Stage 2 (regression) - test metrics")
    print("=" * 80)
    for k, v in m.items():
        print(f"{k}: {v:.4f}")

    # Save artifacts
    import joblib

    joblib.dump({"feature_engineer": fe, "clf": clf, "reg": reg}, os.path.join(args.output_dir, "two_stage.pkl"))
    print(f"\nSaved: {os.path.join(args.output_dir, 'two_stage.pkl')}")


if __name__ == "__main__":
    main()

