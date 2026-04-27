"""
对公司 job_record 数据集做特征重要性分析，并绘制 Top-10 特征重要性分布图。

用法（在项目根目录）：

    python feature_importance_job_record.py

会在 ./models_company_feature_importance/ 下生成：
  - feature_importance_job_record_lightgbm.png   （Top-10 水平柱状图）
  - feature_importance_job_record_lightgbm.csv   （全部特征重要性明细）
"""

import os

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from company_job_record_loader import CompanyJobRecordLoader
from feature_engineering import FeatureEngineer
from models import JobRuntimePredictor


def main():
    data_path = "data/job_record.csv"
    max_rows = None  # 如需加速，可改成 200000 之类的采样行数

    print("=" * 80)
    print("job_record 特征重要性分析（用于 Top-K 选择可视化）")
    print("=" * 80)

    # 1. 加载并清洗 job_record 数据（与正式训练保持一致）
    loader = CompanyJobRecordLoader(data_path)
    df = loader.load(filter_completed=True)
    if max_rows is not None:
        df = df.iloc[:max_rows].copy()
    features, target = loader.get_features_and_target()
    if max_rows is not None:
        features = features.iloc[:max_rows].copy()
        target = target.iloc[:max_rows].copy()

    print(f"清洗后有效作业数: {len(features)}")
    print(f"原始特征列数: {features.shape[1]}")

    # 2. 特征工程：与 train.py 一致（LabelEncoder + Imputer + StandardScaler）
    fe = FeatureEngineer()
    X_all = fe.fit_transform(features, target)
    y_all = target.values.astype(float)

    print(f"特征工程后形状: {X_all.shape}")

    # 3. 训练一棵 LightGBM 回归器用于计算 feature_importances_
    selector = JobRuntimePredictor(model_type="lightgbm")
    # 这里不拆 train/val，直接在全量上拟合即可，目标是拿稳定的重要性排序
    print("训练临时 LightGBM 模型以计算特征重要性...")
    selector.train(X_all, y_all)

    importances = selector.model.feature_importances_
    feature_names = fe.feature_names or features.columns.tolist()

    imp_df = pd.DataFrame(
        {"feature": feature_names, "importance": importances}
    ).sort_values("importance", ascending=False)

    print("\nTop-10 特征重要性：")
    print(imp_df.head(10).to_string(index=False))

    # 4. 可视化 Top-10 特征重要性
    top_k = 10
    top_df = imp_df.head(top_k).iloc[::-1]  # 为了水平条从上到下是从低到高

    os.makedirs("./models_company_feature_importance", exist_ok=True)
    png_path = "./models_company_feature_importance/feature_importance_job_record_lightgbm.png"
    csv_path = "./models_company_feature_importance/feature_importance_job_record_lightgbm.csv"

    plt.figure(figsize=(8, 5))
    plt.barh(range(len(top_df)), top_df["importance"].values, color="#4C72B0")
    plt.yticks(range(len(top_df)), top_df["feature"].values)
    plt.xlabel("Feature Importance (LightGBM)")
    plt.title("Top-10 Feature Importance on job_record (LightGBM)")
    plt.tight_layout()
    plt.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close()

    imp_df.to_csv(csv_path, index=False)

    print(f"\n✅ 特征重要性图已保存到: {png_path}")
    print(f"✅ 特征重要性明细已保存到: {csv_path}")


if __name__ == "__main__":
    main()


