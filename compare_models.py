#!/usr/bin/env python3
"""
模型对比脚本：展示不同模型方案在相同测试样本上的预测结果对比

用法：
    python compare_models.py --data data/eagle_data.parquet --num-samples 10
    python compare_models.py --data data/eagle_data.parquet --num-samples 20 --use-sacct-mapping
"""

import argparse
import pandas as pd
import numpy as np
import joblib
import os
from typing import Dict, List, Optional, Tuple
from sklearn.model_selection import train_test_split
from feature_engineering import FeatureEngineer
from models import JobRuntimePredictor
from company_sacct_loader import (
    CompanySacctLikeLoader, SacctLikeConfig,
    eagle_to_sacct_like, hpc2n_to_sacct_like
)
from data_loader import SWFDataLoader
from slurm_data_loader import SLURMDataLoader


def _load_target_transform(model_dir: str) -> str:
    """Load target transform metadata for a model directory."""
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
    if target_transform == "log1p":
        return np.expm1(y_pred)
    return y_pred


def load_traditional_model(model_dir: str, model_type: str) -> Tuple[JobRuntimePredictor, FeatureEngineer]:
    """加载传统模型（XGBoost/LightGBM/MLP）"""
    model_path = os.path.join(model_dir, f'{model_type}_model.pkl')
    fe_path = os.path.join(model_dir, 'feature_engineer.pkl')
    
    if not os.path.exists(model_path):
        return None, None
    if not os.path.exists(fe_path):
        return None, None
    
    predictor = JobRuntimePredictor(model_type=model_type)
    predictor.load(model_path)
    # 若训练时做了 top-K 特征选择，从 training_meta 恢复列索引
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


def load_two_stage_model(model_dir: str, model_type: str) -> Tuple[Optional[object], JobRuntimePredictor, FeatureEngineer]:
    """加载两阶段模型（分类器 + 回归器）"""
    # 尝试加载两阶段模型（如果有保存）
    two_stage_path = os.path.join(model_dir, 'two_stage.pkl')
    if os.path.exists(two_stage_path):
        data = joblib.load(two_stage_path)
        clf = data.get('clf')
        reg = data.get('reg')
        fe = data.get('feature_engineer')
        # two_stage.pkl may contain the target transform used in training
        target_transform = (data.get("target_transform") or _load_target_transform(model_dir) or "none").lower()
        
        if reg is None:
            # 如果没有回归器，尝试加载单阶段模型
            reg_predictor, fe_single = load_traditional_model(model_dir, model_type)
            if reg_predictor is None:
                return None, None, None
            # attach meta for downstream
            reg_predictor.model_params["_target_transform"] = target_transform
            return clf, reg_predictor, fe_single
        
        predictor = JobRuntimePredictor(model_type=model_type)
        predictor.model = reg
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
    
    # 没有两阶段模型：返回空，避免“假两阶段”误导对比
    return None, None, None


def predict_with_two_stage(
    X: pd.DataFrame,
    clf: Optional[object],
    reg_predictor: JobRuntimePredictor,
    fe: FeatureEngineer
) -> np.ndarray:
    """使用两阶段模型预测"""
    X_processed = fe.transform(X)
    
    if clf is not None:
        # 拼接分类概率
        try:
            proba = clf.predict_proba(X_processed)
            X_aug = np.hstack([X_processed, proba])
        except Exception:
            X_aug = X_processed
    else:
        X_aug = X_processed
    
    y_pred = reg_predictor.predict(X_aug)
    target_transform = (reg_predictor.model_params.get("_target_transform") or "none").lower()
    return _inverse_target_transform(y_pred, target_transform)


def format_runtime(seconds: float) -> str:
    """格式化运行时长显示"""
    if seconds < 60:
        return f"{seconds:.1f}秒"
    elif seconds < 3600:
        return f"{seconds/60:.1f}分钟"
    elif seconds < 86400:
        return f"{seconds/3600:.2f}小时"
    else:
        return f"{seconds/86400:.2f}天"


def main():
    parser = argparse.ArgumentParser(description='对比不同模型方案的预测效果')
    parser.add_argument('--data', type=str, required=True,
                       help='数据文件路径')
    parser.add_argument('--data-type', type=str, default='auto',
                       choices=['auto', 'swf', 'slurm'],
                       help='数据类型')
    parser.add_argument('--num-samples', type=int, default=10,
                       help='对比的测试样本数量（默认10）')
    parser.add_argument('--sample-from', type=str, default='test',
                       choices=['test', 'random'],
                       help='从哪里抽样：test=按 train.py 的切分逻辑先取测试集再抽样（推荐）；random=全量随机抽样')
    parser.add_argument('--test-size', type=float, default=0.2,
                       help='测试集比例（sample-from=test 时生效；默认0.2）')
    parser.add_argument('--val-size', type=float, default=0.1,
                       help='验证集比例（sample-from=test 时用于模拟切分；默认0.1）')
    parser.add_argument('--min-true-runtime', type=float, default=1.0,
                       help='只抽取真实运行时长 >= 该阈值的样本（秒）。排除 0 秒可避免相对误差被拉高；建议 60 以上看“典型作业”表现（默认1）')
    parser.add_argument('--use-sacct-mapping', action='store_true',
                       help='使用sacct字段映射（注意：模型必须是用相同模式训练的）')
    parser.add_argument('--max-rows', type=int, default=None,
                       help='最大加载行数（用于加速对比；默认None=全量，可能非常慢）')
    parser.add_argument('--cache-features', type=str, default='',
                       help='缓存特征与标签到文件（.parquet）。下次直接读缓存，显著提升对比速度。例：--cache-features ./cache/eagle_sacct_features.parquet')
    parser.add_argument('--cache-only', action='store_true',
                       help='只生成缓存后退出（配合 --cache-features 使用）')
    parser.add_argument('--model-dirs', type=str, nargs='+',
                       default=['./models'],
                       help='模型目录列表（默认 ./models）')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子（用于选择测试样本）')
    parser.add_argument('--try-both-formats', action='store_true',
                       help='如果特征不匹配，尝试不使用sacct-mapping重新加载数据')
    
    args = parser.parse_args()
    
    print("=" * 80)
    print("模型对比：预测结果详细对比")
    print("=" * 80)
    
    # 1. 加载数据
    print(f"\n[1/4] 加载数据...")
    # 优先走缓存
    if args.cache_features:
        cache_path = args.cache_features
        if os.path.exists(cache_path):
            print(f"检测到缓存文件，直接加载：{cache_path}")
            df_cache = pd.read_parquet(cache_path)
            if "ElapsedRaw" not in df_cache.columns:
                raise ValueError("缓存文件缺少 ElapsedRaw 列（真实运行时长）")
            target = df_cache["ElapsedRaw"].astype(float)
            features = df_cache.drop(columns=["ElapsedRaw"])
            print(f"缓存加载完成：{len(features)} 条记录，特征维度 {features.shape}")
        else:
            print(f"缓存文件不存在，将生成缓存：{cache_path}")
            os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
            features = None
            target = None
    else:
        features = None
        target = None

    if features is None or target is None:
        if args.use_sacct_mapping:
            config = SacctLikeConfig()
            if args.data.endswith('.swf'):
                df_sacct = hpc2n_to_sacct_like(args.data, max_rows=args.max_rows)
            elif args.data.endswith(('.parquet', '.csv.bz2', '.csv')):
                df_sacct = eagle_to_sacct_like(args.data, max_rows=args.max_rows)
            else:
                raise ValueError(f"不支持的数据格式: {args.data}")
            
            loader = CompanySacctLikeLoader(args.data, config)
            loader.df = df_sacct
            features, _, target = loader.build_features_and_targets()
        else:
            data_type = args.data_type
            if data_type == 'auto':
                if args.data.endswith('.swf'):
                    data_type = 'swf'
                elif args.data.endswith(('.csv', '.csv.bz2', '.parquet')):
                    data_type = 'slurm'
                else:
                    data_type = 'swf'
            
            if data_type == 'swf':
                loader = SWFDataLoader(args.data)
            elif data_type == 'slurm':
                loader = SLURMDataLoader(args.data)
            else:
                raise ValueError(f"不支持的数据类型: {data_type}")
            
            df = loader.load(max_rows=args.max_rows)
            features, target = loader.get_features_and_target()
    
    print(f"加载了 {len(features)} 条记录")

    # 写缓存（可选）
    if args.cache_features and (not os.path.exists(args.cache_features)):
        df_out = features.copy()
        df_out["ElapsedRaw"] = target.values
        df_out.to_parquet(args.cache_features, index=False)
        print(f"已写入缓存：{args.cache_features}（{len(df_out)} 条）")
        if args.cache_only:
            print("cache-only 模式：退出。")
            return
    
    # 2. 选择测试样本
    print(f"\n[2/4] 选择 {args.num_samples} 条测试样本...")
    np.random.seed(args.seed)
    # 先过滤掉真实值过小的样本（可选）
    mask = (target.astype(float) >= float(args.min_true_runtime))
    features_f = features.loc[mask].reset_index(drop=True)
    target_f = target.loc[mask].reset_index(drop=True)
    if len(features_f) == 0:
        raise ValueError(f"过滤后无样本：min_true_runtime={args.min_true_runtime}")

    if args.sample_from == 'test':
        # 按 train.py 的切分方式先拿测试集，再从测试集里抽样
        idx = np.arange(len(features_f))
        idx_train, idx_test = train_test_split(idx, test_size=args.test_size, random_state=args.seed)
        # 这里不需要验证集内容，只是保持和 train.py 切分习惯一致
        if args.val_size and args.val_size > 0:
            _idx_train, _idx_val = train_test_split(
                idx_train, test_size=args.val_size / (1 - args.test_size), random_state=args.seed
            )
            idx_train = _idx_train
        pool = idx_test
    else:
        pool = np.arange(len(features_f))

    k = min(args.num_samples, len(pool))
    chosen = np.random.choice(pool, size=k, replace=False)
    X_test = features_f.iloc[chosen].copy()
    y_test = target_f.iloc[chosen].values
    
    print(f"已选择 {len(X_test)} 条样本")
    
    # 3. 加载模型并预测
    print(f"\n[3/4] 加载模型并进行预测...")
    
    # Compare across model dirs: each model_dir can contribute a separate column
    results: Dict[str, Dict[str, object]] = {}
    model_configs = [
        ("XGBoost", "xgboost", None),
        ("LightGBM", "lightgbm", None),
        ("MLP", "mlp", None),
        ("两阶段-LightGBM", "lightgbm", "two_stage"),
    ]

    for model_dir in args.model_dirs:
        for model_name, model_type, model_variant in model_configs:
            try:
                if model_variant == "two_stage":
                    clf, predictor, fe = load_two_stage_model(model_dir, model_type)
                    if predictor is None or fe is None:
                        continue
                    y_pred = predict_with_two_stage(X_test, clf, predictor, fe)
                    display_name = f"{model_name}@{os.path.basename(model_dir.rstrip('/'))}"
                else:
                    predictor, fe = load_traditional_model(model_dir, model_type)
                    if predictor is None or fe is None:
                        continue
                    X_processed = fe.transform(X_test)
                    y_pred = predictor.predict(X_processed)
                    tt = _load_target_transform(model_dir)
                    y_pred = _inverse_target_transform(y_pred, tt)
                    display_name = f"{model_name}@{os.path.basename(model_dir.rstrip('/'))}"

                results[display_name] = {"predictions": y_pred, "model_dir": model_dir}
                print(f"  ✓ {display_name} (来自 {model_dir})")
            except Exception as e:
                print(f"  ✗ {model_name}@{model_dir}: {e}")
                continue
    
    if not results:
        print("\n错误：没有成功加载任何模型！")
        print("\n可能的原因：")
        print("  1. 模型文件不存在（需要先训练模型）")
        print("  2. 特征格式不匹配（模型是用不同格式训练的）")
        print("\n解决方案：")
        print("  1. 如果使用 --use-sacct-mapping，确保模型也是用 --use-sacct-mapping 训练的")
        print("  2. 如果不使用 --use-sacct-mapping，确保模型也不是用 sacct-mapping 训练的")
        print("  3. 检查模型目录是否正确：", args.model_dirs)
        print("\n示例训练命令（sacct-mapping）：")
        print("  python train.py --data data/eagle_data.parquet --data-type slurm \\")
        print("    --model lightgbm --use-sacct-mapping --output-dir ./models_sacct")
        print("\n示例对比命令：")
        print("  python compare_models.py --data data/eagle_data.parquet --data-type slurm \\")
        print("    --use-sacct-mapping --model-dirs ./models_sacct --num-samples 10")
        return
    
    # 4. 展示对比结果
    print(f"\n[4/4] 预测结果对比表")
    print("=" * 140)
    
    # 表头（简化版，避免列太多）
    header = ["样本#", "真实值(秒)", "真实值(格式化)"]
    for model_name in results.keys():
        header.append(f"{model_name[:12]}\n预测(秒)")
        header.append(f"{model_name[:12]}\n误差(秒)")
        header.append(f"{model_name[:12]}\n误差%")
    
    print(" | ".join(f"{h:>18}" for h in header))
    print("-" * 140)
    
    # 逐行展示
    all_errors = {name: [] for name in results.keys()}
    all_rel_errors = {name: [] for name in results.keys()}
    
    for i in range(len(X_test)):
        row = [
            f"{i+1}",
            f"{y_test[i]:.1f}",
            format_runtime(y_test[i])
        ]
        
        for model_name in results.keys():
            pred = float(results[model_name]['predictions'][i])
            # 兜底：运行时长不应为负，避免 MLP 这类模型输出负值导致表格难读
            if pred < 0:
                pred = 0.0
            error = abs(pred - y_test[i])
            rel_error = (error / (y_test[i] + 1)) * 100
            
            all_errors[model_name].append(error)
            all_rel_errors[model_name].append(rel_error)
            
            row.extend([
                f"{pred:.1f}",
                f"{error:.1f}",
                f"{rel_error:.1f}%"
            ])
        
        print(" | ".join(f"{r:>18}" for r in row))
    
    # 统计汇总
    print("\n" + "=" * 160)
    print("统计汇总（所有样本）")
    print("=" * 160)
    
    summary_header = ["模型", "MAE(秒)", "平均相对误差(%)", "中位数相对误差(%)", "最大误差", "最小误差", "RMSE"]
    print(" | ".join(f"{h:>20}" for h in summary_header))
    print("-" * 160)
    
    for model_name in results.keys():
        mae = np.mean(all_errors[model_name])
        mape = np.mean(all_rel_errors[model_name])
        median_ape = np.median(all_rel_errors[model_name])
        max_err = np.max(all_errors[model_name])
        min_err = np.min(all_errors[model_name])
        rmse = np.sqrt(np.mean([e**2 for e in all_errors[model_name]]))
        
        print(" | ".join([
            f"{model_name:>20}",
            f"{mae:>20.2f}",
            f"{mape:>20.2f}",
            f"{median_ape:>20.2f}",
            f"{max_err:>20.2f}",
            f"{min_err:>20.2f}",
            f"{rmse:>20.2f}"
        ]))
    
    # 最佳模型（MAE）
    best_model = min(results.keys(), key=lambda k: np.mean(all_errors[k]))
    print(f"\n最佳模型（MAE最小）: {best_model}")
    print(f"  MAE: {np.mean(all_errors[best_model]):.2f} 秒 | 平均相对误差: {np.mean(all_rel_errors[best_model]):.2f}% | 中位数相对误差: {np.median(all_rel_errors[best_model]):.2f}%")
    
    # 按时长分桶统计（看模型在短/中/长作业上的表现）
    buckets = [
        ("短(真实<1分钟)", (y_test < 60)),
        ("中(1分钟~1小时)", (y_test >= 60) & (y_test < 3600)),
        ("长(>=1小时)", (y_test >= 3600)),
    ]
    n_buckets = sum(np.sum(mask) for _, mask in buckets)
    if n_buckets > 0:
        print("\n按真实运行时长分桶的 MAE（秒）:")
        bucket_header = ["模型"] + [name for name, _ in buckets]
        print(" | ".join(f"{h:>22}" for h in bucket_header))
        print("-" * 100)
        for model_name in results.keys():
            errs = np.array(all_errors[model_name])
            row_vals = [model_name[:22]]
            for _, mask in buckets:
                if np.sum(mask) > 0:
                    row_vals.append(f"{np.mean(errs[mask]):.2f}")
                else:
                    row_vals.append("-")
            print(" | ".join(f"{v:>22}" for v in row_vals))

        # 落地实用：按桶准确率（相对误差<=20% 视为正确）、高估率
        rel_err_tol = 20.0
        print("\n按真实运行时长分桶的准确率（相对误差<=%.0f%% 为正确）:" % rel_err_tol)
        print(" | ".join(f"{h:>22}" for h in ["模型"] + [name for name, _ in buckets]))
        print("-" * 100)
        for model_name in results.keys():
            preds = np.array(results[model_name]["predictions"])
            preds = np.maximum(preds, 0.0)
            rel_err = np.abs(y_test - preds) / (y_test + 1.0) * 100.0
            acc_row = [model_name[:22]]
            for _, mask in buckets:
                if np.sum(mask) > 0:
                    acc = np.mean(rel_err[mask] <= rel_err_tol) * 100.0
                    acc_row.append(f"{acc:.1f}%")
                else:
                    acc_row.append("-")
            print(" | ".join(f"{v:>22}" for v in acc_row))
        print("\n高估率（预测>=真实）:")
        for model_name in results.keys():
            preds = np.array(results[model_name]["predictions"])
            over_rate = np.mean(preds >= y_test) * 100.0
            print("  %s: %.1f%%" % (model_name[:50], over_rate))
    
    # 说明
    n_zero = np.sum(y_test < 1)
    if n_zero > 0:
        print(f"\n说明: 当前样本中含 {n_zero} 条真实时长<1秒，会拉高平均相对误差。排除极短作业可重跑: --min-true-runtime 60")
    print("说明: 中位数相对误差更能反映“典型样本”上的表现；平均相对误差易受极短/极长作业影响。")
    
    # 保存到CSV（可选）
    output_file = "model_comparison_results.csv"
    df_results = pd.DataFrame({
        'sample_id': range(1, len(X_test) + 1),
        'true_runtime': y_test,
    })
    for model_name in results.keys():
        df_results[f'{model_name}_pred'] = results[model_name]['predictions']
        df_results[f'{model_name}_error'] = all_errors[model_name]
        df_results[f'{model_name}_rel_error'] = all_rel_errors[model_name]
    
    df_results.to_csv(output_file, index=False)
    print(f"\n详细结果已保存到: {output_file}")


if __name__ == '__main__':
    main()
            
# #!/usr/bin/env python3
# """
# 模型对比脚本：展示不同模型方案在相同测试样本上的预测结果对比

# 用法：
#     python compare_models.py --data data/eagle_data.parquet --num-samples 10
#     python compare_models.py --data data/eagle_data.parquet --num-samples 20 --use-sacct-mapping
# """

# import argparse
# import pandas as pd
# import numpy as np
# import joblib
# import os
# from typing import Dict, List, Optional, Tuple
# from sklearn.model_selection import train_test_split
# from feature_engineering import FeatureEngineer
# from models import JobRuntimePredictor
# from company_sacct_loader import (
#     CompanySacctLikeLoader, SacctLikeConfig,
#     eagle_to_sacct_like, hpc2n_to_sacct_like
# )
# from data_loader import SWFDataLoader
# from slurm_data_loader import SLURMDataLoader


# def _load_target_transform(model_dir: str) -> str:
#     """Load target transform metadata for a model directory."""
#     meta_path = os.path.join(model_dir, "training_meta.pkl")
#     if os.path.exists(meta_path):
#         try:
#             meta = joblib.load(meta_path)
#             tt = (meta.get("target_transform") or "none").lower()
#             return tt if tt in {"none", "log1p"} else "none"
#         except Exception:
#             return "none"
#     return "none"


# def _inverse_target_transform(y_pred: np.ndarray, target_transform: str) -> np.ndarray:
#     if target_transform == "log1p":
#         return np.expm1(y_pred)
#     return y_pred


# def load_traditional_model(model_dir: str, model_type: str) -> Tuple[JobRuntimePredictor, FeatureEngineer]:
#     """加载传统模型（XGBoost/LightGBM/MLP）"""
#     model_path = os.path.join(model_dir, f'{model_type}_model.pkl')
#     fe_path = os.path.join(model_dir, 'feature_engineer.pkl')
    
#     if not os.path.exists(model_path):
#         return None, None
#     if not os.path.exists(fe_path):
#         return None, None
    
#     predictor = JobRuntimePredictor(model_type=model_type)
#     predictor.load(model_path)
#     # 若训练时做了 top-K 特征选择，从 training_meta 恢复列索引
#     meta_path = os.path.join(model_dir, "training_meta.pkl")
#     if os.path.exists(meta_path):
#         try:
#             meta = joblib.load(meta_path)
#             idx = meta.get("feature_indices")
#             if idx is not None:
#                 predictor.feature_indices = np.array(idx)
#         except Exception:
#             pass
    
#     fe = FeatureEngineer()
#     fe.load(fe_path)
    
#     return predictor, fe


# def load_two_stage_model(model_dir: str, model_type: str) -> Tuple[Optional[object], JobRuntimePredictor, FeatureEngineer]:
#     """加载两阶段模型（分类器 + 回归器）"""
#     # 尝试加载两阶段模型（如果有保存）
#     two_stage_path = os.path.join(model_dir, 'two_stage.pkl')
#     if os.path.exists(two_stage_path):
#         data = joblib.load(two_stage_path)
#         clf = data.get('clf')
#         reg = data.get('reg')
#         fe = data.get('feature_engineer')
#         # two_stage.pkl may contain the target transform used in training
#         target_transform = (data.get("target_transform") or _load_target_transform(model_dir) or "none").lower()
        
#         if reg is None:
#             # 如果没有回归器，尝试加载单阶段模型
#             reg_predictor, fe_single = load_traditional_model(model_dir, model_type)
#             if reg_predictor is None:
#                 return None, None, None
#             # attach meta for downstream
#             reg_predictor.model_params["_target_transform"] = target_transform
#             return clf, reg_predictor, fe_single
        
#         predictor = JobRuntimePredictor(model_type=model_type)
#         predictor.model = reg
#         predictor.model_params["_target_transform"] = target_transform
#         meta_path = os.path.join(model_dir, "training_meta.pkl")
#         if os.path.exists(meta_path):
#             try:
#                 meta = joblib.load(meta_path)
#                 idx = meta.get("feature_indices")
#                 if idx is not None:
#                     predictor.feature_indices = np.array(idx)
#             except Exception:
#                 pass
#         return clf, predictor, fe
    
#     # 没有两阶段模型：返回空，避免“假两阶段”误导对比
#     return None, None, None


# def predict_with_two_stage(
#     X: pd.DataFrame,
#     clf: Optional[object],
#     reg_predictor: JobRuntimePredictor,
#     fe: FeatureEngineer
# ) -> np.ndarray:
#     """使用两阶段模型预测"""
#     X_processed = fe.transform(X)
    
#     if clf is not None:
#         # 拼接分类概率
#         try:
#             proba = clf.predict_proba(X_processed)
#             X_aug = np.hstack([X_processed, proba])
#         except Exception:
#             X_aug = X_processed
#     else:
#         X_aug = X_processed
    
#     y_pred = reg_predictor.predict(X_aug)
#     target_transform = (reg_predictor.model_params.get("_target_transform") or "none").lower()
#     return _inverse_target_transform(y_pred, target_transform)


# def format_runtime(seconds: float) -> str:
#     """格式化运行时长显示"""
#     if seconds < 60:
#         return f"{seconds:.1f}秒"
#     elif seconds < 3600:
#         return f"{seconds/60:.1f}分钟"
#     elif seconds < 86400:
#         return f"{seconds/3600:.2f}小时"
#     else:
#         return f"{seconds/86400:.2f}天"


# def main():
#     parser = argparse.ArgumentParser(description='对比不同模型方案的预测效果')
#     parser.add_argument('--data', type=str, required=True,
#                        help='数据文件路径')
#     parser.add_argument('--data-type', type=str, default='auto',
#                        choices=['auto', 'swf', 'slurm'],
#                        help='数据类型')
#     parser.add_argument('--num-samples', type=int, default=10,
#                        help='对比的测试样本数量（默认10）')
#     parser.add_argument('--sample-from', type=str, default='test',
#                        choices=['test', 'random'],
#                        help='从哪里抽样：test=按 train.py 的切分逻辑先取测试集再抽样（推荐）；random=全量随机抽样')
#     parser.add_argument('--test-size', type=float, default=0.2,
#                        help='测试集比例（sample-from=test 时生效；默认0.2）')
#     parser.add_argument('--val-size', type=float, default=0.1,
#                        help='验证集比例（sample-from=test 时用于模拟切分；默认0.1）')
#     parser.add_argument('--min-true-runtime', type=float, default=1.0,
#                        help='只抽取真实运行时长 >= 该阈值的样本（秒）。排除 0 秒可避免相对误差被拉高；建议 60 以上看“典型作业”表现（默认1）')
#     parser.add_argument('--use-sacct-mapping', action='store_true',
#                        help='使用sacct字段映射（注意：模型必须是用相同模式训练的）')
#     parser.add_argument('--max-rows', type=int, default=None,
#                        help='最大加载行数（用于加速对比；默认None=全量，可能非常慢）')
#     parser.add_argument('--cache-features', type=str, default='',
#                        help='缓存特征与标签到文件（.parquet）。下次直接读缓存，显著提升对比速度。例：--cache-features ./cache/eagle_sacct_features.parquet')
#     parser.add_argument('--cache-only', action='store_true',
#                        help='只生成缓存后退出（配合 --cache-features 使用）')
#     parser.add_argument('--model-dirs', type=str, nargs='+',
#                        default=['./models'],
#                        help='模型目录列表（默认 ./models）')
#     parser.add_argument('--seed', type=int, default=42,
#                        help='随机种子（用于选择测试样本）')
#     parser.add_argument('--try-both-formats', action='store_true',
#                        help='如果特征不匹配，尝试不使用sacct-mapping重新加载数据')
    
#     args = parser.parse_args()
    
#     print("=" * 80)
#     print("模型对比：预测结果详细对比")
#     print("=" * 80)
    
#     # 1. 加载数据
#     print(f"\n[1/4] 加载数据...")
#     # 优先走缓存
#     if args.cache_features:
#         cache_path = args.cache_features
#         if os.path.exists(cache_path):
#             print(f"检测到缓存文件，直接加载：{cache_path}")
#             df_cache = pd.read_parquet(cache_path)
#             if "ElapsedRaw" not in df_cache.columns:
#                 raise ValueError("缓存文件缺少 ElapsedRaw 列（真实运行时长）")
#             target = df_cache["ElapsedRaw"].astype(float)
#             features = df_cache.drop(columns=["ElapsedRaw"])
#             print(f"缓存加载完成：{len(features)} 条记录，特征维度 {features.shape}")
#         else:
#             print(f"缓存文件不存在，将生成缓存：{cache_path}")
#             os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
#             features = None
#             target = None
#     else:
#         features = None
#         target = None

#     if features is None or target is None:
#         if args.use_sacct_mapping:
#             config = SacctLikeConfig()
#             if args.data.endswith('.swf'):
#                 df_sacct = hpc2n_to_sacct_like(args.data, max_rows=args.max_rows)
#             elif args.data.endswith(('.parquet', '.csv.bz2', '.csv')):
#                 df_sacct = eagle_to_sacct_like(args.data, max_rows=args.max_rows)
#             else:
#                 raise ValueError(f"不支持的数据格式: {args.data}")
            
#             loader = CompanySacctLikeLoader(args.data, config)
#             loader.df = df_sacct
#             features, _, target = loader.build_features_and_targets()
#         else:
#             data_type = args.data_type
#             if data_type == 'auto':
#                 if args.data.endswith('.swf'):
#                     data_type = 'swf'
#                 elif args.data.endswith(('.csv', '.csv.bz2', '.parquet')):
#                     data_type = 'slurm'
#                 else:
#                     data_type = 'swf'
            
#             if data_type == 'swf':
#                 loader = SWFDataLoader(args.data)
#             elif data_type == 'slurm':
#                 loader = SLURMDataLoader(args.data)
#             else:
#                 raise ValueError(f"不支持的数据类型: {data_type}")
            
#             df = loader.load(max_rows=args.max_rows)
#             features, target = loader.get_features_and_target()
    
#     print(f"加载了 {len(features)} 条记录")

#     # 写缓存（可选）
#     if args.cache_features and (not os.path.exists(args.cache_features)):
#         df_out = features.copy()
#         df_out["ElapsedRaw"] = target.values
#         df_out.to_parquet(args.cache_features, index=False)
#         print(f"已写入缓存：{args.cache_features}（{len(df_out)} 条）")
#         if args.cache_only:
#             print("cache-only 模式：退出。")
#             return
    
#     # 2. 选择测试样本
#     print(f"\n[2/4] 选择 {args.num_samples} 条测试样本...")
#     np.random.seed(args.seed)
#     # 先过滤掉真实值过小的样本（可选）
#     mask = (target.astype(float) >= float(args.min_true_runtime))
#     features_f = features.loc[mask].reset_index(drop=True)
#     target_f = target.loc[mask].reset_index(drop=True)
#     if len(features_f) == 0:
#         raise ValueError(f"过滤后无样本：min_true_runtime={args.min_true_runtime}")

#     if args.sample_from == 'test':
#         # 按 train.py 的切分方式先拿测试集，再从测试集里抽样
#         idx = np.arange(len(features_f))
#         idx_train, idx_test = train_test_split(idx, test_size=args.test_size, random_state=args.seed)
#         # 这里不需要验证集内容，只是保持和 train.py 切分习惯一致
#         if args.val_size and args.val_size > 0:
#             _idx_train, _idx_val = train_test_split(
#                 idx_train, test_size=args.val_size / (1 - args.test_size), random_state=args.seed
#             )
#             idx_train = _idx_train
#         pool = idx_test
#     else:
#         pool = np.arange(len(features_f))

#     k = min(args.num_samples, len(pool))
#     chosen = np.random.choice(pool, size=k, replace=False)
#     X_test = features_f.iloc[chosen].copy()
#     y_test = target_f.iloc[chosen].values
    
#     print(f"已选择 {len(X_test)} 条样本")
    
#     # 3. 加载模型并预测
#     print(f"\n[3/4] 加载模型并进行预测...")
    
#     # Compare across model dirs: each model_dir can contribute a separate column
#     results: Dict[str, Dict[str, object]] = {}
#     model_configs = [
#         ("XGBoost", "xgboost", None),
#         ("LightGBM", "lightgbm", None),
#         ("MLP", "mlp", None),
#         ("两阶段-LightGBM", "lightgbm", "two_stage"),
#     ]

#     for model_dir in args.model_dirs:
#         for model_name, model_type, model_variant in model_configs:
#             try:
#                 if model_variant == "two_stage":
#                     clf, predictor, fe = load_two_stage_model(model_dir, model_type)
#                     if predictor is None or fe is None:
#                         continue
#                     y_pred = predict_with_two_stage(X_test, clf, predictor, fe)
#                     display_name = f"{model_name}@{os.path.basename(model_dir.rstrip('/'))}"
#                 else:
#                     predictor, fe = load_traditional_model(model_dir, model_type)
#                     if predictor is None or fe is None:
#                         continue
#                     X_processed = fe.transform(X_test)
#                     y_pred = predictor.predict(X_processed)
#                     tt = _load_target_transform(model_dir)
#                     y_pred = _inverse_target_transform(y_pred, tt)
#                     display_name = f"{model_name}@{os.path.basename(model_dir.rstrip('/'))}"

#                 results[display_name] = {"predictions": y_pred, "model_dir": model_dir}
#                 print(f"  ✓ {display_name} (来自 {model_dir})")
#             except Exception as e:
#                 print(f"  ✗ {model_name}@{model_dir}: {e}")
#                 continue
    
#     if not results:
#         print("\n错误：没有成功加载任何模型！")
#         print("\n可能的原因：")
#         print("  1. 模型文件不存在（需要先训练模型）")
#         print("  2. 特征格式不匹配（模型是用不同格式训练的）")
#         print("\n解决方案：")
#         print("  1. 如果使用 --use-sacct-mapping，确保模型也是用 --use-sacct-mapping 训练的")
#         print("  2. 如果不使用 --use-sacct-mapping，确保模型也不是用 sacct-mapping 训练的")
#         print("  3. 检查模型目录是否正确：", args.model_dirs)
#         print("\n示例训练命令（sacct-mapping）：")
#         print("  python train.py --data data/eagle_data.parquet --data-type slurm \\")
#         print("    --model lightgbm --use-sacct-mapping --output-dir ./models_sacct")
#         print("\n示例对比命令：")
#         print("  python compare_models.py --data data/eagle_data.parquet --data-type slurm \\")
#         print("    --use-sacct-mapping --model-dirs ./models_sacct --num-samples 10")
#         return
    
#     # 4. 展示对比结果
#     print(f"\n[4/4] 预测结果对比表")
#     print("=" * 140)
    
#     # 表头（简化版，避免列太多）
#     header = ["样本#", "真实值(秒)", "真实值(格式化)"]
#     for model_name in results.keys():
#         header.append(f"{model_name[:12]}\n预测(秒)")
#         header.append(f"{model_name[:12]}\n误差(秒)")
#         header.append(f"{model_name[:12]}\n误差%")
    
#     print(" | ".join(f"{h:>18}" for h in header))
#     print("-" * 140)
    
#     # 逐行展示
#     all_errors = {name: [] for name in results.keys()}
#     all_rel_errors = {name: [] for name in results.keys()}
    
#     for i in range(len(X_test)):
#         row = [
#             f"{i+1}",
#             f"{y_test[i]:.1f}",
#             format_runtime(y_test[i])
#         ]
        
#         for model_name in results.keys():
#             pred = float(results[model_name]['predictions'][i])
#             # 兜底：运行时长不应为负，避免 MLP 这类模型输出负值导致表格难读
#             if pred < 0:
#                 pred = 0.0
#             error = abs(pred - y_test[i])
#             rel_error = (error / (y_test[i] + 1)) * 100
            
#             all_errors[model_name].append(error)
#             all_rel_errors[model_name].append(rel_error)
            
#             row.extend([
#                 f"{pred:.1f}",
#                 f"{error:.1f}",
#                 f"{rel_error:.1f}%"
#             ])
        
#         print(" | ".join(f"{r:>18}" for r in row))
    
#     # 统计汇总
#     print("\n" + "=" * 160)
#     print("统计汇总（所有样本）")
#     print("=" * 160)
    
#     summary_header = ["模型", "MAE(秒)", "平均相对误差(%)", "中位数相对误差(%)", "最大误差", "最小误差", "RMSE"]
#     print(" | ".join(f"{h:>20}" for h in summary_header))
#     print("-" * 160)
    
#     for model_name in results.keys():
#         mae = np.mean(all_errors[model_name])
#         mape = np.mean(all_rel_errors[model_name])
#         median_ape = np.median(all_rel_errors[model_name])
#         max_err = np.max(all_errors[model_name])
#         min_err = np.min(all_errors[model_name])
#         rmse = np.sqrt(np.mean([e**2 for e in all_errors[model_name]]))
        
#         print(" | ".join([
#             f"{model_name:>20}",
#             f"{mae:>20.2f}",
#             f"{mape:>20.2f}",
#             f"{median_ape:>20.2f}",
#             f"{max_err:>20.2f}",
#             f"{min_err:>20.2f}",
#             f"{rmse:>20.2f}"
#         ]))
    
#     # 最佳模型（MAE）
#     best_model = min(results.keys(), key=lambda k: np.mean(all_errors[k]))
#     print(f"\n最佳模型（MAE最小）: {best_model}")
#     print(f"  MAE: {np.mean(all_errors[best_model]):.2f} 秒 | 平均相对误差: {np.mean(all_rel_errors[best_model]):.2f}% | 中位数相对误差: {np.median(all_rel_errors[best_model]):.2f}%")
    
#     # 按时长分桶统计（看模型在短/中/长作业上的表现）
#     buckets = [
#         ("短(真实<1分钟)", (y_test < 60)),
#         ("中(1分钟~1小时)", (y_test >= 60) & (y_test < 3600)),
#         ("长(>=1小时)", (y_test >= 3600)),
#     ]
#     n_buckets = sum(np.sum(mask) for _, mask in buckets)
#     if n_buckets > 0:
#         print("\n按真实运行时长分桶的 MAE（秒）:")
#         bucket_header = ["模型"] + [name for name, _ in buckets]
#         print(" | ".join(f"{h:>22}" for h in bucket_header))
#         print("-" * 100)
#         for model_name in results.keys():
#             errs = np.array(all_errors[model_name])
#             row_vals = [model_name[:22]]
#             for _, mask in buckets:
#                 if np.sum(mask) > 0:
#                     row_vals.append(f"{np.mean(errs[mask]):.2f}")
#                 else:
#                     row_vals.append("-")
#             print(" | ".join(f"{v:>22}" for v in row_vals))
    
#     # 说明
#     n_zero = np.sum(y_test < 1)
#     if n_zero > 0:
#         print(f"\n说明: 当前样本中含 {n_zero} 条真实时长<1秒，会拉高平均相对误差。排除极短作业可重跑: --min-true-runtime 60")
#     print("说明: 中位数相对误差更能反映“典型样本”上的表现；平均相对误差易受极短/极长作业影响。")
    
#     # 保存到CSV（可选）
#     output_file = "model_comparison_results.csv"
#     df_results = pd.DataFrame({
#         'sample_id': range(1, len(X_test) + 1),
#         'true_runtime': y_test,
#     })
#     for model_name in results.keys():
#         df_results[f'{model_name}_pred'] = results[model_name]['predictions']
#         df_results[f'{model_name}_error'] = all_errors[model_name]
#         df_results[f'{model_name}_rel_error'] = all_rel_errors[model_name]
    
#     df_results.to_csv(output_file, index=False)
#     print(f"\n详细结果已保存到: {output_file}")


# if __name__ == '__main__':
#     main()
            
# #!/usr/bin/env python3
# """
# 工业落地增强版：模型对比与精准度评估脚本
# 1. 支持分桶统计：Small(<5m), Medium(5m-1h), Large(>1h)
# 2. 支持安全覆盖率：计算预测值大于真实值的比例
# 3. 业务补丁：统一增加安全余量，防止作业被强杀
# """

# import argparse
# import pandas as pd
# import numpy as np
# import joblib
# import os
# import matplotlib.pyplot as plt
# from typing import Dict, List, Optional, Tuple
# from sklearn.model_selection import train_test_split

# # 导入原有组件
# from feature_engineering import FeatureEngineer
# from models import JobRuntimePredictor
# from company_sacct_loader import (
#     CompanySacctLikeLoader, SacctLikeConfig,
#     eagle_to_sacct_like, hpc2n_to_sacct_like
# )
# from data_loader import SWFDataLoader
# from slurm_data_loader import SLURMDataLoader

# # --- 1. 辅助函数 ---

# def _load_target_transform(model_dir: str) -> str:
#     meta_path = os.path.join(model_dir, "training_meta.pkl")
#     if os.path.exists(meta_path):
#         try:
#             meta = joblib.load(meta_path)
#             tt = (meta.get("target_transform") or "none").lower()
#             return tt if tt in {"none", "log1p"} else "none"
#         except Exception: return "none"
#     return "none"

# def _inverse_target_transform(y_pred: np.ndarray, target_transform: str) -> np.ndarray:
#     if target_transform == "log1p":
#         # 限制最大值防止exp溢出
#         return np.expm1(np.clip(y_pred, 0, 15))
#     return y_pred

# def load_model_any(model_dir: str, model_type: str):
#     """兼容加载传统和两阶段模型"""
#     two_stage_path = os.path.join(model_dir, 'two_stage.pkl')
#     if os.path.exists(two_stage_path):
#         data = joblib.load(two_stage_path)
#         return data.get('clf'), data.get('reg'), data.get('feature_engineer'), data.get("target_transform", "none")
    
#     model_path = os.path.join(model_dir, f'{model_type}_model.pkl')
#     fe_path = os.path.join(model_dir, 'feature_engineer.pkl')
#     if os.path.exists(model_path):
#         predictor = JobRuntimePredictor(model_type=model_type)
#         predictor.load(model_path)
#         fe = FeatureEngineer()
#         fe.load(fe_path)
#         return None, predictor.model, fe, _load_target_transform(model_dir)
#     return None, None, None, "none"

# # --- 2. 核心评估与报告逻辑 ---

# def print_industry_report(y_true, y_pred, model_name):
#     """打印面向落地的详细评估报告"""
#     df = pd.DataFrame({'Actual': y_true, 'Pred': y_pred})
#     df['Error'] = df['Pred'] - df['Actual']
    
#     # 核心指标：覆盖率 (预测 >= 真实的比例)
#     coverage = (df['Pred'] >= df['Actual']).mean() * 100
    
#     # 分桶逻辑
#     bins = [0, 300, 3600, float('inf')]
#     labels = ['Small(<5m)', 'Medium(5m-1h)', 'Large(>1h)']
#     df['Bucket'] = pd.cut(df['Actual'], bins=bins, labels=labels)

#     print(f"\n" + "█"*15 + f" 评估报告: {model_name} " + "█"*15)
#     print(f" 整体安全覆盖率 (预测时长充足): {coverage:.2f}%  {'[✅ 安全]' if coverage > 85 else '[⚠️ 风险]'}")
#     print("-" * 65)
#     print(f"{'作业桶':<15} | {'样本数':<6} | {'平均偏离':<10} | {'预测/真实比':<10} | {'安全率':<8}")
    
#     for label in labels:
#         sub = df[df['Bucket'] == label]
#         if len(sub) > 0:
#             avg_err = sub['Error'].mean()
#             ratio = (sub['Pred'] / (sub['Actual'] + 1)).mean()
#             safe_rate = (sub['Pred'] >= sub['Actual']).mean() * 100
#             print(f"{label:<15} | {len(sub):<6} | {avg_err:>9.1f}s | {ratio:>9.2f}x | {safe_rate:>7.1f}%")
    
#     # 中等作业详细采样对比 (直接回应您“一个小时预测成一小时十分钟”的需求)
#     medium_sample = df[df['Bucket'] == 'Medium(5m-1h)'].head(100)
#     if not medium_sample.empty:
#         print(f"\n>>> 中等作业 (5m-1h) 随机15条记录对比:")
#         sample_display = medium_sample[['Actual', 'Pred', 'Error']].head(15).copy()
#         # 加上状态显示
#         sample_display['Status'] = sample_display['Error'].apply(lambda x: "Safe ✅" if x >= 0 else "Short ❌")
#         print(sample_display.to_string(index=False))
#     print("=" * 65)

# def plot_visual(y_true, results_dict):
#     """生成精度对比图"""
#     plt.figure(figsize=(12, 5))
    
#     # 子图：安全率对比
#     names = list(results_dict.keys())
#     rates = [( (d['preds'] >= y_true).mean() * 100 ) for d in results_dict.values()]
    
#     plt.bar(names, rates, color=['#2ecc71' if r > 80 else '#e67e22' for r in rates])
#     plt.axhline(y=100, color='r', linestyle='--', alpha=0.3)
#     plt.ylabel("Safety Coverage Rate (%)")
#     plt.title("Model Reliability (Higher is Better)")
#     plt.xticks(rotation=15)
#     plt.grid(axis='y', alpha=0.3)
    
#     plt.tight_layout()
#     plt.savefig("industry_accuracy_report.png")
#     print(f"\n[图表] 对比图已保存至: industry_accuracy_report.png")

# # --- 3. 主程序 ---

# def main():
#     parser = argparse.ArgumentParser()
#     parser.add_argument('--data', type=str, required=True, help='数据路径')
#     parser.add_argument('--num-samples', type=int, default=1000, help='采样数')
#     parser.add_argument('--model-dirs', type=str, nargs='+', default=['./models'], help='模型目录')
#     parser.add_argument('--use-sacct-mapping', action='store_true', help='开启字段映射')
#     # 业务补丁参数
#     parser.add_argument('--alpha', type=float, default=1.1, help='安全余量系数 (默认1.1)')
#     parser.add_argument('--beta', type=float, default=60, help='安全余量固定秒数 (默认60)')
#     args = parser.parse_args()

#     # 1. 数据加载
#     print(f"正在读取数据用于评估...")
#     if args.use_sacct_mapping:
#         df_raw = eagle_to_sacct_like(args.data, max_rows=50000)
#         loader = CompanySacctLikeLoader(args.data, SacctLikeConfig())
#         loader.df = df_raw
#         features, _, target = loader.build_features_and_targets()
#     else:
#         loader = SLURMDataLoader(args.data) if args.data.endswith('.parquet') else SWFDataLoader(args.data)
#         loader.load(max_rows=50000)
#         features, target = loader.get_features_and_target()

#     # 2. 准备测试样本
#     _, X_test, _, y_test = train_test_split(features, target, test_size=0.2, random_state=42)
#     chosen = np.random.choice(len(X_test), size=min(args.num_samples, len(X_test)), replace=False)
#     X_eval = X_test.iloc[chosen]
#     y_eval = y_test.iloc[chosen].values.astype(float)

#     all_results = {}
    
#     # 3. 运行模型预测
#     for m_dir in args.model_dirs:
#         for m_type in ['xgboost', 'lightgbm']:
#             clf, reg, fe, tt = load_model_any(m_dir, m_type)
#             if reg:
#                 X_proc = fe.transform(X_eval)
#                 if clf: # 两阶段逻辑
#                     try:
#                         proba = clf.predict_proba(X_proc)
#                         X_proc = np.hstack([X_proc, proba])
#                     except: pass
                
#                 # 原始模型预测
#                 raw_pred = reg.predict(X_proc)
#                 final_pred = np.maximum(_inverse_target_transform(raw_pred, tt), 0)
                
#                 # --- 业务补丁应用 ---
#                 # 策略：预测时长 = 模型结果 * 系数 + 固定偏移
#                 final_pred = (final_pred * args.alpha) + args.beta
                
#                 label = f"{m_type}@{os.path.basename(m_dir.strip('/'))}"
#                 all_results[label] = {'preds': final_pred}
                
#                 # 打印落地报告
#                 print_industry_report(y_eval, final_pred, label)

#     # 4. 可视化
#     if all_results:
#         plot_visual(y_eval, all_results)

# if __name__ == '__main__':
#     main()