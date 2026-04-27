"""
简易流水线检查脚本：从 job_record.csv 一键走完 “原始表 → 特征 → 特征工程 → 轻量级 LightGBM 训练+预测”。

用法：
    conda activate job_predict
    cd /home/donghang/job_predict
    python inspect_pipeline.py

注意：
    - 只取前 N 条样本做演示（默认 2000），不会影响正式训练。
    - 仅做单阶段 LightGBM 回归的小模型，用于观察数据流转，不替代正式训练脚本 train.py。
"""

from __future__ import annotations

import os
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from company_job_record_loader import CompanyJobRecordLoader
from feature_engineering import FeatureEngineer
from models import JobRuntimePredictor


DATA_PATH = "data/job_record.csv"
MAX_ROWS = 2000  # 为演示只取前 N 条
SEED = 42


def print_section(title: str):
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def main() -> None:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"找不到 {DATA_PATH}，请先确认已通过 prepare_job_data.py 生成 job_record.csv"
        )

    # 1) 原始表：loader.load()
    print_section("1) CompanyJobRecordLoader.load() 之后的原始表")
    loader = CompanyJobRecordLoader(DATA_PATH)
    df = loader.load(max_rows=MAX_ROWS)
    print(f"清洗后的表形状: {df.shape}")
    cols_preview = [
        "JobID",
        "User",
        "Partition",
        "QOS",
        "JobName",
        "State",
        "ReqCPUS",
        "ReqNodes",
        "ReqMem",
        "TimelimitR",
        "Submit",
        "ElapsedRaw",
    ]
    cols_exist = [c for c in cols_preview if c in df.columns]
    print("\n原始表前 3 行（关键字段）：")
    print(df[cols_exist].head(3))

    # 2) 特征与标签：build_features_and_targets()
    print_section("2) build_features_and_targets() 之后的特征 X / 标签 y_class, y_reg")
    X, y_class, y_reg = loader.build_features_and_targets()
    print(f"X shape: {X.shape}")
    print(f"y_class shape: {y_class.shape}   y_reg shape: {y_reg.shape}")

    print("\nX.head(3):")
    print(X.head(3))

    print("\ny_class.head(3):")
    print(y_class.head(3))

    print("\ny_reg.head(3):")
    print(y_reg.head(3))

    # 3) 特征工程：FeatureEngineer
    print_section("3) FeatureEngineer 之后的数值特征矩阵（示例 200 行）")
    fe = FeatureEngineer()
    X_small = X.head(200)
    y_small = y_reg.head(200)
    X_proc = fe.fit_transform(X_small, y_small)
    print(f"X_proc shape: {X_proc.shape}")
    print("feature_names（全部）:")
    print(fe.feature_names)
    print("\n第一行全部特征的数值表示:")
    print(X_proc[0])

    # 4) 轻量级 LightGBM 训练 + 测试 + 真值/预测对比
    print_section("4) 轻量级 LightGBM 回归训练 + 预测（用于流水线检查）")
    # 为了训练稳定一些，用更多行（但不超过 MAX_ROWS）
    N_train_demo = min(len(X), MAX_ROWS)
    X_demo = X.iloc[:N_train_demo].copy()
    y_demo = y_reg.iloc[:N_train_demo].copy()

    X_tr, X_te, y_tr, y_te = train_test_split(
        X_demo, y_demo, test_size=0.2, random_state=SEED
    )

    fe2 = FeatureEngineer()
    X_tr_proc = fe2.fit_transform(X_tr, y_tr)
    X_te_proc = fe2.transform(X_te)

    predictor = JobRuntimePredictor(model_type="lightgbm")
    predictor.train(X_tr_proc, y_tr.values.astype(float))

    y_pred = predictor.predict(X_te_proc)

    # 简单指标
    from sklearn.metrics import mean_absolute_error

    mae = mean_absolute_error(y_te, y_pred)
    print(f"测试集样本数: {len(y_te)}, MAE: {mae:.2f} 秒")

    # 打印几条 “JobID / User / 真实 / 预测 / 误差”
    print("\n测试集前 5 条样例（JobID / User / 真实运行秒 / 预测秒 / 误差秒 / 相对误差%）:")
    # 对齐回 loader.df（按索引）
    df_all = loader.df  # type: ignore[assignment]
    df_te = df_all.loc[X_te.index]

    for idx in list(X_te.index[:5]):
        row = df_te.loc[idx]
        true_v = float(y_te.loc[idx])
        pred_v = float(y_pred[list(X_te.index).index(idx)])
        err = pred_v - true_v
        rel = abs(err) / (true_v + 1.0) * 100.0
        print(
            f"- JobID={row.get('JobID')}, User={row.get('User')}, "
            f"true={true_v:.1f}s, pred={pred_v:.1f}s, "
            f"err={err:.1f}s, rel_err={rel:.1f}%"
        )


if __name__ == "__main__":
    main()


