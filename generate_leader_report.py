#!/usr/bin/env python3
"""
生成领导汇报表格：分段预测误差和准确率对比

用法：
    python generate_leader_report.py \
      --data data/job_record.csv \
      --data-type company \
      --model-dirs ./models_company_lightgbm_log1p_company \
                   ./models_company_xgboost_log1p_company \
                   ./models_company_two-stage_log1p_company \
      --output-dir ./leader_report
"""

import argparse
import pandas as pd
import numpy as np
import joblib
import os
from typing import Dict, List, Tuple, Optional
from sklearn.model_selection import train_test_split

from company_job_record_loader import CompanyJobRecordLoader
from company_sacct_loader import (
    CompanySacctLikeLoader, SacctLikeConfig,
    eagle_to_sacct_like, hpc2n_to_sacct_like
)
from feature_engineering import FeatureEngineer
from models import JobRuntimePredictor
from eval_practical import (
    DEFAULT_TOLERANCE_SMALL_SEC,
    DEFAULT_TOLERANCE_MEDIUM_SEC,
    DEFAULT_TOLERANCE_LARGE_SEC,
)


# 分段定义（秒）
SEGMENTS = [
    ("<1h", 0, 3600),
    ("1-4h", 3600, 14400),
    ("4-12h", 14400, 43200),
    ("12-24h", 43200, 86400),
    ("1-7d", 86400, 604800),
    (">7d", 604800, float("inf")),
]


def _load_target_transform(model_dir: str) -> str:
    """Load target transform metadata."""
    meta_path = os.path.join(model_dir, "training_meta.pkl")
    if os.path.exists(meta_path):
        try:
            meta = joblib.load(meta_path)
            tt = (meta.get("target_transform") or "none").lower()
            return tt if tt in {"none", "log1p"} else "none"
        except Exception:
            return "none"
    return "none"


def _inverse_target_transform(y_pred: np.ndarray, target_transform: str) -> np.ndarray:
    """还原目标变换（log1p -> expm1）"""
    if target_transform == "log1p":
        return np.expm1(y_pred)
    return y_pred


def load_traditional_model(model_dir: str, model_type: str) -> Tuple[Optional[JobRuntimePredictor], Optional[FeatureEngineer]]:
    """加载传统模型（XGBoost/LightGBM/MLP）"""
    model_path = os.path.join(model_dir, f'{model_type}_model.pkl')
    fe_path = os.path.join(model_dir, 'feature_engineer.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(fe_path):
        return None, None
    
    predictor = JobRuntimePredictor(model_type=model_type)
    predictor.load(model_path)
    
    # 加载 top-K 特征索引（如果有）
    meta_path = os.path.join(model_dir, "training_meta.pkl")
    if os.path.exists(meta_path):
        try:
            meta = joblib.load(meta_path)
            idx = meta.get("feature_indices")
            if idx is not None:
                predictor.feature_indices = np.array(idx)
        except Exception:
            pass
    
    fe = FeatureEngineer()
    fe.load(fe_path)
    
    return predictor, fe


def load_two_stage_model(model_dir: str, model_type: str) -> Tuple[Optional[object], Optional[JobRuntimePredictor], Optional[FeatureEngineer]]:
    """加载两阶段模型"""
    two_stage_path = os.path.join(model_dir, 'two_stage.pkl')
    if not os.path.exists(two_stage_path):
        return None, None, None
    
    data = joblib.load(two_stage_path)
    clf = data.get('clf')
    reg = data.get('reg')
    fe = data.get('feature_engineer')
    target_transform = (data.get("target_transform") or _load_target_transform(model_dir) or "none").lower()
    
    if reg is None:
        reg_predictor, fe_single = load_traditional_model(model_dir, model_type)
        if reg_predictor is None:
            return None, None, None
        reg_predictor.model_params = getattr(reg_predictor, "model_params", {})
        reg_predictor.model_params["_target_transform"] = target_transform
        return clf, reg_predictor, fe_single
    
    predictor = JobRuntimePredictor(model_type=model_type)
    predictor.model = reg
    predictor.model_params = getattr(predictor, "model_params", {})
    predictor.model_params["_target_transform"] = target_transform
    
    meta_path = os.path.join(model_dir, "training_meta.pkl")
    if os.path.exists(meta_path):
        try:
            meta = joblib.load(meta_path)
            idx = meta.get("feature_indices")
            if idx is not None:
                predictor.feature_indices = np.array(idx)
        except Exception:
            pass
    
    return clf, predictor, fe


def predict_with_two_stage(
    X: pd.DataFrame,
    clf: Optional[object],
    reg_predictor: JobRuntimePredictor,
    fe: FeatureEngineer
) -> np.ndarray:
    """使用两阶段模型预测（严格复现训练时的 Top-K 与分类拼接逻辑）"""
    # 1) 先用两阶段模型自带的特征工程做 transform
    X_fe = fe.transform(X)

    # 2) 若训练时做了 Top-K 特征选择，回归器的 feature_indices 里保存了索引；
    #    训练时分类器 clf 也是在同一份 Top-K 特征上训练的，所以这里要先统一切一次。
    feature_indices = getattr(reg_predictor, "feature_indices", None)
    if feature_indices is not None:
        idx = np.asarray(feature_indices, dtype=int)
        X_base = X_fe[:, idx]
    else:
        X_base = X_fe

    X_reg_input = X_base

    # 3) 阶段1：如果有分类器，则在 X_base 上计算类别概率，并与基础特征拼接
    if clf is not None:
        try:
            proba = clf.predict_proba(X_base)
            if proba.ndim == 1:
                proba = proba.reshape(-1, 1)
            X_reg_input = np.hstack([X_base, proba])
        except Exception as e:
            # 分类器如果真的坏掉，只能退化为单阶段回归（直接用 X_base）
            print(f"    ⚠ 分类器预测概率失败，退化为单阶段回归: {e}")
            X_reg_input = X_base

    # 4) 阶段2：直接调用底层回归模型（不要再让 JobRuntimePredictor 额外切 feature_indices）
    reg_model = getattr(reg_predictor, "model", None)
    if reg_model is None:
        raise ValueError("两阶段模型的回归器为空 (reg_predictor.model is None)")

    y_pred = reg_model.predict(X_reg_input)

    target_transform = (reg_predictor.model_params.get("_target_transform") or "none").lower()
    return _inverse_target_transform(y_pred, target_transform)


def load_data_and_features(data_path: str, data_type: Optional[str], use_sacct_mapping: bool, test_size: float, seed: int):
    """加载数据并提取特征"""
    if data_type == "company" or (data_type is None and os.path.basename(data_path).lower().startswith("job_record")):
        loader = CompanyJobRecordLoader(data_path)
        df = loader.load(filter_completed=True)
        features, target = loader.get_features_and_target()
        print(f"[company] 加载了 {len(df)} 条作业记录")
    elif use_sacct_mapping:
        config = SacctLikeConfig()
        if data_path.endswith(".swf"):
            df_sacct = hpc2n_to_sacct_like(data_path)
        elif data_path.endswith((".parquet", ".csv.bz2", ".csv")):
            df_sacct = eagle_to_sacct_like(data_path)
        else:
            raise ValueError(f"不支持的数据格式: {data_path}")
        loader = CompanySacctLikeLoader(data_path, config)
        loader.df = df_sacct
        features, _, target = loader.build_features_and_targets()
        print(f"[sacct] 加载了 {len(df_sacct)} 条作业记录")
    else:
        raise ValueError("请指定 --data-type company 或使用 --use-sacct-mapping")
    
    # 划分测试集（与训练时保持一致）
    idx = np.arange(len(features))
    _, idx_test = train_test_split(idx, test_size=test_size, random_state=seed)
    
    X_test = features.iloc[idx_test].copy()
    y_test = target.iloc[idx_test].copy()
    
    return X_test, y_test.values.astype(float)


def compute_segment_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    accuracy_threshold_pct: float = 20.0
) -> Dict[str, Dict[str, float]]:
    """
    计算分段指标
    
    Returns:
        {
            "<1h": {"mae_min": ..., "accuracy": ..., "count": ...},
            ...
        }
    """
    abs_err = np.abs(y_true - y_pred)
    rel_err = abs_err / (y_true + 1.0) * 100.0
    
    results = {}
    for seg_name, low, high in SEGMENTS:
        mask = (y_true >= low) & (y_true < high)
        count = int(np.sum(mask))
        
        if count == 0:
            results[seg_name] = {"mae_min": np.nan, "accuracy": np.nan, "count": 0}
            continue
        
        # MAE（分钟）
        mae_sec = float(np.mean(abs_err[mask]))
        mae_min = mae_sec / 60.0
        
        # 准确率：相对误差 <= threshold_pct 的占比
        accurate = rel_err[mask] <= accuracy_threshold_pct
        accuracy = float(np.mean(accurate)) * 100.0
        
        results[seg_name] = {
            "mae_min": mae_min,
            "accuracy": accuracy,
            "count": count,
        }
    
    # 平均（全量）
    mae_sec_avg = float(np.mean(abs_err))
    mae_min_avg = mae_sec_avg / 60.0
    accuracy_avg = float(np.mean(rel_err <= accuracy_threshold_pct)) * 100.0
    
    results["平均"] = {
        "mae_min": mae_min_avg,
        "accuracy": accuracy_avg,
        "count": len(y_true),
    }
    
    return results


def _compute_practical_segment_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> Dict[str, Dict[str, float]]:
    """
    按 PPT 时间段 (<1h, 1-4h, ...) 计算 practical 口径的“分段准确率”和样本数。
    
    定义与训练时的 evaluation_practical.txt 一致：
      - 小作业 (<1min):   |误差| <= DEFAULT_TOLERANCE_SMALL_SEC  视为正确
      - 中作业 (1min~1h): |误差| <= DEFAULT_TOLERANCE_MEDIUM_SEC 视为正确
      - 大作业 (>=1h):    |误差| <= DEFAULT_TOLERANCE_LARGE_SEC  视为正确
    然后在每个时间段内统计「正确样本占比」作为该段的准确率。
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    abs_err = np.abs(y_true - y_pred)

    # 小/中/大 作业划分（单位：秒）
    mask_small = y_true < 60
    mask_medium = (y_true >= 60) & (y_true < 3600)
    mask_large = y_true >= 3600

    tol_s = float(DEFAULT_TOLERANCE_SMALL_SEC)
    tol_m = float(DEFAULT_TOLERANCE_MEDIUM_SEC)
    tol_l = float(DEFAULT_TOLERANCE_LARGE_SEC)

    correct_small = mask_small & (abs_err <= tol_s)
    correct_medium = mask_medium & (abs_err <= tol_m)
    correct_large = mask_large & (abs_err <= tol_l)
    correct_any = correct_small | correct_medium | correct_large

    results: Dict[str, Dict[str, float]] = {}

    # 各时间段分段准确率
    for seg_name, low, high in SEGMENTS:
        seg_mask = (y_true >= low) & (y_true < high)
        count = int(np.sum(seg_mask))
        if count == 0:
            results[seg_name] = {"accuracy": np.nan, "count": 0}
            continue
        acc = float(np.mean(correct_any[seg_mask])) * 100.0
        results[seg_name] = {"accuracy": acc, "count": count}

    # 平均（全量，以分段绝对误差阈值为口径）
    acc_all = float(np.mean(correct_any)) * 100.0 if len(y_true) else np.nan
    results["平均"] = {
        "accuracy": acc_all,
        "count": len(y_true),
    }

    return results


def generate_practical_accuracy_table(
    y_true: np.ndarray,
    model_preds: Dict[str, np.ndarray],
    output_dir: str,
) -> None:
    """
    生成按 practical 口径的整体准确率表（与训练阶段 evaluation_practical.txt 口径一致）：
      - 分段绝对误差阈值整体准确率：
          小作业 (<1min):   |误差| <= DEFAULT_TOLERANCE_SMALL_SEC
          中作业 (1min~1h): |误差| <= DEFAULT_TOLERANCE_MEDIUM_SEC
          大作业 (>=1h):    |误差| <= DEFAULT_TOLERANCE_LARGE_SEC
      - 全体作业在统一绝对误差阈值下的占比：10/20/30 分钟、1/2 小时
    """
    os.makedirs(output_dir, exist_ok=True)

    y_true = np.asarray(y_true, dtype=float)

    # 小/中/大 作业划分（单位：秒）
    mask_small = y_true < 60
    mask_medium = (y_true >= 60) & (y_true < 3600)
    mask_large = y_true >= 3600

    # 各规模以及总的样本数（便于在表中展示母数）
    total_count = int(len(y_true))
    small_count = int(np.sum(mask_small))
    medium_count = int(np.sum(mask_medium))
    large_count = int(np.sum(mask_large))

    tol_s = float(DEFAULT_TOLERANCE_SMALL_SEC)
    tol_m = float(DEFAULT_TOLERANCE_MEDIUM_SEC)
    tol_l = float(DEFAULT_TOLERANCE_LARGE_SEC)

    # 统一绝对误差阈值（秒）
    global_thresholds = [
        (600.0, "全体 |误差|<=10分钟"),
        (1200.0, "全体 |误差|<=20分钟"),
        (1800.0, "全体 |误差|<=30分钟"),
        (3600.0, "全体 |误差|<=1小时"),
        (7200.0, "全体 |误差|<=2小时"),
    ]

    rows: List[Dict[str, object]] = []

    # 行1：分段绝对误差阈值下的整体准确率
    base_row = {
        "指标": "分段绝对误差阈值整体准确率",
        "total_count": total_count,
        "small_count": small_count,
        "medium_count": medium_count,
        "large_count": large_count,
    }
    for model_name, y_pred in model_preds.items():
        y_pred = np.asarray(y_pred, dtype=float)
        abs_err = np.abs(y_true - y_pred)

        correct_small = mask_small & (abs_err <= tol_s)
        correct_medium = mask_medium & (abs_err <= tol_m)
        correct_large = mask_large & (abs_err <= tol_l)
        correct_any = correct_small | correct_medium | correct_large

        acc_all = float(np.mean(correct_any)) * 100.0 if np.any(~np.isnan(y_true)) else np.nan
        base_row[model_name] = f"{acc_all:.4f}%" if not np.isnan(acc_all) else "N/A"
        # 同时给出满足 practical 阈值的作业数量（分子），便于和百分比一一对应
        base_row[f"{model_name}_count"] = int(np.sum(correct_any))
    rows.append(base_row)

    # 行2+: 全体作业在统一绝对误差阈值下的占比
    for sec, label in global_thresholds:
        row = {
            "指标": label,
            "total_count": total_count,
            "small_count": small_count,
            "medium_count": medium_count,
            "large_count": large_count,
        }
        for model_name, y_pred in model_preds.items():
            y_pred = np.asarray(y_pred, dtype=float)
            abs_err = np.abs(y_true - y_pred)
            mask_within = abs_err <= sec
            frac = float(np.mean(mask_within)) * 100.0 if len(abs_err) else np.nan
            row[model_name] = f"{frac:.4f}%" if not np.isnan(frac) else "N/A"
            # 这一行对应阈值下“误差<=阈值”的作业数（分子）
            row[f"{model_name}_count"] = int(np.sum(mask_within))
        rows.append(row)

    df_practical = pd.DataFrame(rows)

    practical_path = os.path.join(output_dir, "落地实用准确率_practical口径.csv")
    df_practical.to_csv(practical_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print("表3: 落地实用准确率 (practical 绝对误差口径)")
    print("=" * 80)
    print(df_practical.to_string(index=False))
    print(f"\n表格已保存到:\n  {practical_path}")


def generate_practical_segment_table(
    y_true: np.ndarray,
    model_preds: Dict[str, np.ndarray],
    output_dir: str,
) -> None:
    """
    生成“分段预测准确率 (practical 口径)”表：
      - 列：各模型的分段准确率 (%)，以及每段对应的样本数 *_count
      - 行：PPT 中的时间段 (<1h, 1-4h, ...，以及一行“平均”)
    """
    os.makedirs(output_dir, exist_ok=True)

    # 先为每个模型计算按 practical 口径的分段准确率和样本数
    per_model_seg: Dict[str, Dict[str, Dict[str, float]]] = {}
    for model_name, y_pred in model_preds.items():
        per_model_seg[model_name] = _compute_practical_segment_metrics(y_true, y_pred)

    rows: List[Dict[str, object]] = []
    for seg_name, _, _ in SEGMENTS + [("平均", None, None)]:
        row: Dict[str, object] = {"时间段": seg_name}
        for model_name in per_model_seg.keys():
            metrics = per_model_seg[model_name].get(seg_name, {})
            acc = metrics.get("accuracy", np.nan)
            count = int(metrics.get("count", 0))
            if seg_name == "平均":
                row[model_name] = f"{acc:.4f}%" if not np.isnan(acc) else "N/A"
            else:
                row[model_name] = f"{acc:.4f}%" if not np.isnan(acc) else "N/A"
                row[f"{model_name}_count"] = count
        rows.append(row)

    df_seg_practical = pd.DataFrame(rows)
    seg_path = os.path.join(output_dir, "分段预测准确率_practical口径.csv")
    df_seg_practical.to_csv(seg_path, index=False, encoding="utf-8-sig")

    print("\n" + "=" * 80)
    print("表4: 分段预测准确率 (practical 绝对误差口径)")
    print("=" * 80)
    print(df_seg_practical.to_string(index=False))
    print(f"\n表格已保存到:\n  {seg_path}")


def generate_report_table(
    model_results: Dict[str, Dict[str, Dict[str, float]]],
    output_dir: str
):
    """生成表格并保存"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 表1：分段预测误差（单位：分钟）
    error_rows = []
    for seg_name, _, _ in SEGMENTS + [("平均", None, None)]:
        row = {"时间段": seg_name}
        for model_name in model_results.keys():
            metrics = model_results[model_name].get(seg_name, {})
            mae = metrics.get("mae_min", np.nan)
            count = metrics.get("count", 0)
            if seg_name == "平均":
                row[model_name] = f"{mae:.4f}" if not np.isnan(mae) else "N/A"
            else:
                row[model_name] = f"{mae:.4f}" if not np.isnan(mae) else "N/A"
                row[f"{model_name}_count"] = count
        error_rows.append(row)
    
    df_error = pd.DataFrame(error_rows)
    
    # 表2：分段预测准确率（%）
    accuracy_rows = []
    for seg_name, _, _ in SEGMENTS + [("平均", None, None)]:
        row = {"时间段": seg_name}
        for model_name in model_results.keys():
            metrics = model_results[model_name].get(seg_name, {})
            acc = metrics.get("accuracy", np.nan)
            count = metrics.get("count", 0)
            if seg_name == "平均":
                row[model_name] = f"{acc:.4f}%" if not np.isnan(acc) else "N/A"
            else:
                row[model_name] = f"{acc:.4f}%" if not np.isnan(acc) else "N/A"
                row[f"{model_name}_count"] = count
        accuracy_rows.append(row)
    
    df_accuracy = pd.DataFrame(accuracy_rows)
    
    # 保存为 CSV
    error_path = os.path.join(output_dir, "分段预测误差_分钟.csv")
    accuracy_path = os.path.join(output_dir, "分段预测准确率_百分比.csv")
    
    df_error.to_csv(error_path, index=False, encoding="utf-8-sig")
    df_accuracy.to_csv(accuracy_path, index=False, encoding="utf-8-sig")
    
    # 打印表格
    print("\n" + "=" * 80)
    print("表1: 分段预测误差 (单位:分钟)")
    print("=" * 80)
    print(df_error.to_string(index=False))
    
    print("\n" + "=" * 80)
    print("表2: 分段预测准确率 (%)")
    print("=" * 80)
    print(df_accuracy.to_string(index=False))
    
    print(f"\n表格已保存到:")
    print(f"  {error_path}")
    print(f"  {accuracy_path}")


def main():
    parser = argparse.ArgumentParser(description="生成领导汇报表格：分段预测误差和准确率")
    parser.add_argument("--data", type=str, required=True, help="数据路径")
    parser.add_argument("--data-type", type=str, default=None, choices=["company", "auto"], help="数据类型")
    parser.add_argument("--use-sacct-mapping", action="store_true", help="使用 sacct 映射")
    parser.add_argument("--model-dirs", type=str, nargs="+", required=True, help="模型目录列表")
    parser.add_argument("--model-names", type=str, nargs="+", default=None, help="模型显示名称（可选，默认用目录名）")
    parser.add_argument("--test-size", type=float, default=0.2, help="测试集比例（需与训练时一致）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子（需与训练时一致）")
    parser.add_argument("--accuracy-threshold", type=float, default=20.0, help="准确率阈值：相对误差<=此值视为正确（默认20%%）")
    parser.add_argument("--output-dir", type=str, default="./leader_report", help="输出目录")
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("生成领导汇报表格")
    print("=" * 80)
    
    # 1. 加载数据
    print(f"\n[1/3] 加载数据: {args.data}")
    X_test, y_test = load_data_and_features(
        args.data, args.data_type, args.use_sacct_mapping,
        args.test_size, args.seed
    )
    print(f"测试集样本数: {len(X_test)}")
    
    # 2. 加载模型并预测
    print(f"\n[2/3] 加载模型并预测...")
    model_results: Dict[str, Dict[str, Dict[str, float]]] = {}
    model_preds: Dict[str, np.ndarray] = {}
    model_names = args.model_names if args.model_names else [os.path.basename(d.rstrip('/')) for d in args.model_dirs]
    
    if len(model_names) != len(args.model_dirs):
        model_names = [os.path.basename(d.rstrip('/')) for d in args.model_dirs]
    
    for model_dir, model_name in zip(args.model_dirs, model_names):
        print(f"\n  处理模型: {model_name} ({model_dir})")
        
        # 优先检查是否存在 two_stage.pkl
        two_stage_path = os.path.join(model_dir, 'two_stage.pkl')
        if os.path.exists(two_stage_path):
            clf, reg_predictor, fe = load_two_stage_model(model_dir, "lightgbm")
            if reg_predictor is not None and fe is not None:
                print(f"    ✓ 加载两阶段模型（从 two_stage.pkl）")
                y_pred = predict_with_two_stage(X_test, clf, reg_predictor, fe)
            else:
                print(f"    ✗ 两阶段模型加载失败，跳过")
                continue
        else:
            # 尝试加载传统模型
            predictor = None
            fe = None
            model_type_used = None
            for model_type in ["lightgbm", "xgboost", "mlp"]:
                predictor, fe = load_traditional_model(model_dir, model_type)
                if predictor is not None and fe is not None:
                    model_type_used = model_type
                    print(f"    ✓ 加载 {model_type} 模型")
                    break
            
            if predictor is None or fe is None:
                print(f"    ✗ 未找到可用模型，跳过")
                continue
            
            X_processed = fe.transform(X_test)
            
            # 检查模型期望的特征数：如果期望 17 维，说明是两阶段的回归器（14 + 3个分类概率）
            try:
                expected_features = predictor.model.n_features_in_
                actual_features = X_processed.shape[1]
                if expected_features == 17 and actual_features == 14:
                    print(f"    ⚠ 检测到两阶段回归器（期望 {expected_features} 维，实际 {actual_features} 维），尝试构造扩展特征...")
                    # 尝试加载分类器（如果存在）
                    clf = None
                    try:
                        # 尝试从 two_stage.pkl 加载（虽然可能不存在）
                        two_stage_data = joblib.load(two_stage_path) if os.path.exists(two_stage_path) else None
                        if two_stage_data and 'clf' in two_stage_data:
                            clf = two_stage_data['clf']
                    except:
                        pass
                    
                    if clf is not None:
                        # 有分类器：用真实分类概率
                        proba = clf.predict_proba(X_processed)
                        X_aug = np.hstack([X_processed, proba])
                    else:
                        # 无分类器：用均匀分布作为占位符（3个类别）
                        n_samples = X_processed.shape[0]
                        uniform_proba = np.ones((n_samples, 3)) / 3.0
                        X_aug = np.hstack([X_processed, uniform_proba])
                        print(f"    ⚠ 未找到分类器，使用均匀分布占位符")
                    
                    y_pred = predictor.predict(X_aug)
                else:
                    # 正常预测
                    y_pred = predictor.predict(X_processed)
            except AttributeError:
                # 无法获取特征数，直接预测
                y_pred = predictor.predict(X_processed)
            
            target_transform = _load_target_transform(model_dir)
            y_pred = _inverse_target_transform(y_pred, target_transform)
        
        # 计算分段指标
        metrics = compute_segment_metrics(y_test, y_pred, args.accuracy_threshold)
        model_results[model_name] = metrics
        print(f"    ✓ 预测完成，平均 MAE: {metrics['平均']['mae_min']:.2f} 分钟，平均准确率: {metrics['平均']['accuracy']:.2f}%")
        # 保存原始预测，用于后续按 practical 口径计算整体准确率
        model_preds[model_name] = y_pred
    
    if not model_results:
        print("\n错误: 没有成功加载任何模型")
        return
    
    # 3. 生成表格
    print(f"\n[3/3] 生成汇报表格...")
    generate_report_table(model_results, args.output_dir)
    # 额外：生成按 practical 绝对误差口径的整体准确率表（与 evaluation_practical.txt 口径一致）
    generate_practical_accuracy_table(y_test, model_preds, args.output_dir)
    # 以及与 PPT 格式一致的“分段预测准确率 (practical 口径)”表（含每个时间段的样本数）
    generate_practical_segment_table(y_test, model_preds, args.output_dir)
    
    print("\n" + "=" * 80)
    print("完成！")
    print("=" * 80)


if __name__ == "__main__":
    main()

