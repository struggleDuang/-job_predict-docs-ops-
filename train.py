"""
模型训练脚本
"""

import argparse
import pandas as pd
import numpy as np
import time
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager
from data_loader import SWFDataLoader
from slurm_data_loader import SLURMDataLoader
from company_job_record_loader import CompanyJobRecordLoader
from company_sacct_loader import (
    CompanySacctLikeLoader, SacctLikeConfig,
    eagle_to_sacct_like, hpc2n_to_sacct_like,
    job_record_to_sacct_like,
)
from feature_engineering import FeatureEngineer
from models import JobRuntimePredictor
import joblib
import os
from typing import Dict

from ora_like import OraLikeConfig, OraLikeIndex
from ora_rag_chroma import OraRagChroma, OraRagConfig
from eval_practical import compute_practical_metrics


def _configure_matplotlib_fonts(plot_lang: str) -> str:
    """
    Configure Matplotlib fonts for plot labels.

    - plot_lang='en': use English labels (no special font requirements).
    - plot_lang='zh': try to enable Chinese fonts; if none found, fall back to English.
    """
    plot_lang = (plot_lang or "en").lower()
    if plot_lang != "zh":
        return "en"

    # Common Chinese font family names across Linux/Windows/macOS.
    preferred = [
        "Noto Sans CJK SC",
        "Noto Sans CJK",
        "Noto Serif CJK SC",
        "Noto Serif CJK",
        # Matplotlib often exposes TTC collections as JP family names even when they include CJK glyphs.
        "Noto Sans CJK JP",
        "Noto Serif CJK JP",
        "Source Han Sans SC",
        "Source Han Sans CN",
        "WenQuanYi Zen Hei",
        "SimHei",
        "Microsoft YaHei",
        "PingFang SC",
        "Arial Unicode MS",
    ]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((name for name in preferred if name in available), None)

    if not chosen:
        # Some Python/Matplotlib builds (or isolated envs) don't automatically pick up
        # system fonts. Try to register common CJK font files directly.
        try:
            candidates = []
            candidates.extend(font_manager.findSystemFonts(fontpaths=["/usr/share/fonts", "/usr/local/share/fonts"]))
            cjk_files = [
                p for p in candidates
                if any(k in os.path.basename(p).lower() for k in ["cjk", "noto", "sourcehan", "wqy", "wenquanyi", "simhei"])
                and (p.lower().endswith((".ttf", ".otf", ".ttc")))
            ]
            for fp in cjk_files[:50]:
                try:
                    font_manager.fontManager.addfont(fp)
                except Exception:
                    continue
            available = {f.name for f in font_manager.fontManager.ttflist}
            chosen = next((name for name in preferred if name in available), None)
        except Exception:
            chosen = None

    if not chosen:
        print(
            "[plot] Warning: plot_lang=zh but no Chinese font was found/loaded by Matplotlib. "
            "Falling back to English labels. "
            "Tip (Ubuntu/Debian): sudo apt-get install -y fonts-noto-cjk"
        )
        return "en"

    plt.rcParams["font.sans-serif"] = [chosen] + preferred
    plt.rcParams["axes.unicode_minus"] = False
    return "zh"


def _plot_labels(lang: str) -> Dict[str, str]:
    """Return plot label strings for the given language."""
    if lang == "zh":
        return {
            "true_runtime": "真实运行时长 (秒)",
            "pred_runtime": "预测运行时长 (秒)",
            "true_vs_pred": "真实值 vs 预测值",
            "pred_error": "预测误差 (秒)",
            "count": "频数",
            "error_dist": "预测误差分布",
            "rel_error": "相对误差 (%)",
            "rel_error_dist": "相对误差分布",
            "runtime_bucket": "运行时长区间 (秒)",
            "mae": "平均绝对误差 (秒)",
            "error_by_bucket": "不同运行时长区间的预测误差",
        }
    return {
        "true_runtime": "True runtime (sec)",
        "pred_runtime": "Predicted runtime (sec)",
        "true_vs_pred": "True vs Predicted",
        "pred_error": "Prediction error (sec)",
        "count": "Count",
        "error_dist": "Error distribution",
        "rel_error": "Relative error (%)",
        "rel_error_dist": "Relative error distribution",
        "runtime_bucket": "Runtime bucket (sec)",
        "mae": "Mean absolute error (sec)",
        "error_by_bucket": "Error by runtime bucket",
    }


def _compute_metrics_from_pred(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute the same metrics as JobRuntimePredictor.evaluate(), but from precomputed predictions."""
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100.0)

    errors = np.abs(y_true - y_pred)
    p50_error = float(np.percentile(errors, 50))
    p90_error = float(np.percentile(errors, 90))
    p95_error = float(np.percentile(errors, 95))

    return {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2,
        "MAPE": mape,
        "P50_Error": p50_error,
        "P90_Error": p90_error,
        "P95_Error": p95_error,
    }


def _compute_practical_metrics(y_true, y_pred, output_dir, rel_error_tolerance_pct=20.0, top_n_medium=100):
    """落地实用指标：按容忍度准确率、小/中/大作业准确率、高估率、前N条中等作业表。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    rel_err = np.abs(y_true - y_pred) / (y_true + 1.0) * 100.0
    buckets = [
        ("small", "小作业(真实<1分钟)", y_true < 60),
        ("medium", "中作业(1分钟~1小时)", (y_true >= 60) & (y_true < 3600)),
        ("large", "大作业(>=1小时)", y_true >= 3600),
    ]
    lines = ["========== 落地实用评估 ==========", "相对误差容忍度: %.1f%% 内视为正确" % rel_error_tolerance_pct, ""]
    acc_all = np.mean(rel_err <= rel_error_tolerance_pct) * 100.0
    lines.append("整体准确率(相对误差<=%.1f%%): %.2f%%" % (rel_error_tolerance_pct, acc_all))
    over = y_pred >= y_true
    over_rate = np.mean(over) * 100.0
    valid = y_true > 1.0
    ratio = float(np.mean(y_pred[valid] / y_true[valid])) if np.any(valid) else float("nan")
    lines.append("高估率(预测>=真实): %.2f%%" % over_rate)
    lines.append("平均比值(预测/真实, 真实>1秒): %.4f  (>1 表示整体略高估)" % ratio)
    lines.append("")
    for key, label, mask in buckets:
        n = int(np.sum(mask))
        if n == 0:
            lines.append("%s: 样本数=0" % label)
            continue
        acc = np.mean(rel_err[mask] <= rel_error_tolerance_pct) * 100.0
        mae_b = float(np.mean(np.abs(y_true[mask] - y_pred[mask])))
        lines.append("%s: 样本数=%d, 准确率=%.2f%%, MAE(秒)=%.2f" % (label, n, acc, mae_b))
    medium_mask = (y_true >= 60) & (y_true < 3600)
    medium_idx = np.where(medium_mask)[0]
    if len(medium_idx) > 0:
        order = np.argsort(y_true[medium_idx])
        take = min(top_n_medium, len(order))
        idx_take = medium_idx[order[:take]]
        rows = []
        for i in idx_take:
            rows.append({"true_runtime_sec": float(y_true[i]), "pred_runtime_sec": float(max(0, y_pred[i])), "error_sec": float(y_pred[i] - y_true[i]), "rel_error_pct": float(rel_err[i])})
        top100_path = os.path.join(output_dir, "evaluation_top100_medium_jobs.csv")
        pd.DataFrame(rows).to_csv(top100_path, index=False)
        lines.append("")
        lines.append("前 %d 条中等作业已写入: %s" % (take, top100_path))
    practical_path = os.path.join(output_dir, "evaluation_practical.txt")
    with open(practical_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n" + "\n".join(lines))
    print("\n落地实用指标已保存到: %s" % practical_path)


def main():
    parser = argparse.ArgumentParser(description='训练作业运行时长预测模型')
    parser.add_argument('--data', type=str, default='HPC2N-2002-2.2-cln.swf',
                       help='数据文件路径')
    parser.add_argument('--data-type', type=str, default='auto',
                       choices=['auto', 'swf', 'slurm', 'company'],
                       help='数据类型: auto(自动检测), swf(SWF格式), slurm(SLURM CSV/Parquet格式), company(公司 job_record.csv)')
    parser.add_argument('--model', type=str, default='xgboost',
                       choices=['xgboost', 'lightgbm', 'mlp'],
                       help='模型类型')
    parser.add_argument('--max-rows', type=int, default=None,
                       help='最大加载行数（用于快速测试）')
    parser.add_argument('--test-size', type=float, default=0.1,
                       help='测试集比例（默认0.1，即10%%）')
    parser.add_argument('--val-size', type=float, default=0.2,
                       help='验证集比例（默认0.2，即20%%，训练集70%%）')
    parser.add_argument('--two-stage', action='store_true',
                       help='使用两阶段训练（分类+回归）')
    parser.add_argument('--use-sacct-mapping', action='store_true',
                       help='使用sacct字段映射（统一eagle/hpc2n到公司数据格式）')
    parser.add_argument('--last-n-user-jobs', type=int, default=10,
                       help='用户历史作业数量（用于动态特征，默认10）')
    parser.add_argument('--output-dir', type=str, default='./models',
                       help='模型输出目录')
    parser.add_argument('--seed', type=int, default=42,
                       help='随机种子')
    parser.add_argument('--plot-lang', type=str, default='en',
                       choices=['en', 'zh'],
                       help='可视化图表语言：en(默认，避免服务器中文字体问题) / zh(需要中文字体)')

    # Target transform (improves long-tail regression stability)
    parser.add_argument('--target-transform', type=str, default='none',
                        choices=['none', 'log1p'],
                        help='回归目标变换：none(默认) / log1p（对长尾分布通常显著提升；预测会自动还原到秒）')
    parser.add_argument('--overestimation-factor', type=float, default=1.0,
                        help='预测值乘数 alpha，>1 使预测略高于真实（如 1.1）')
    parser.add_argument('--overestimation-offset', type=float, default=0.0,
                        help='预测值偏移 beta（秒），处理极短作业波动，如 60；最终预测 = pred*alpha + beta')
    parser.add_argument('--asymmetric-loss', action='store_true',
                        help='使用非对称损失：低估（预测<真实）重罚，避免作业被强杀（仅 LightGBM）')
    parser.add_argument('--under-penalty', type=float, default=20.0,
                        help='非对称损失中低估的惩罚权重（默认 20）')
    # Feature selection: keep only top-K by importance (all models use the same K features)
    parser.add_argument('--top-k-features', type=int, default=None,
                        help='仅保留重要性 Top-K 的特征再训练（所有模型统一使用，含 MLP/两阶段/ORA-like；用树模型算重要性后统一切片；不设则使用全部特征）')

    # ORA-like retrieval + fallback (optional; default off)
    parser.add_argument('--ora-like', action='store_true',
                        help='启用 ORA-like 思路：按 user_id 检索历史作业（文本化+向量相似度）；命中则用检索推断，否则回退到传统回归模型。默认关闭。')
    parser.add_argument('--ora-top-k', type=int, default=5,
                        help='ORA-like：每个用户检索 Top-K 个最相似历史作业（默认5）')
    parser.add_argument('--ora-sim-threshold', type=float, default=0.85,
                        help='ORA-like：相似度阈值（cosine），低于阈值则认为未命中并回退（默认0.85）')
    parser.add_argument('--ora-user-col', type=str, default='user_id',
                        help='ORA-like：用户字段名（默认 user_id；sacct-like 模式下即该列）')
    parser.add_argument('--ora-text-fields', type=str, default='',
                        help='ORA-like：用于文本化的字段（逗号分隔）。为空则使用除 user_col 外的所有特征列。')
    parser.add_argument('--ora-reasoner', type=str, default='heuristic',
                        choices=['heuristic', 'openai'],
                        help='ORA-like：命中后如何“推断”运行时长：heuristic(相似度加权均值，默认) / openai(调用LLM推理；无key则自动回退)')
    parser.add_argument('--ora-openai-model', type=str, default='gpt-4o-mini',
                        help='ORA-like：当 ora-reasoner=openai 时使用的模型名（默认 gpt-4o-mini）')

    parser.add_argument('--ora-backend', type=str, default='tfidf',
                        choices=['tfidf', 'chroma'],
                        help='ORA-like/RAG：检索后端：tfidf(默认，无额外依赖) / chroma(向量库+在线更新，用于论文主实验)')
    parser.add_argument('--ora-ollama-url', type=str, default='http://localhost:11434',
                        help='RAG(Ollama)：Ollama 服务地址（默认 http://localhost:11434）')
    parser.add_argument('--ora-ollama-llm', type=str, default='qwen2.5:14b',
                        help='RAG(Ollama)：推理模型（默认 qwen2.5:14b）')
    parser.add_argument('--ora-ollama-embed', type=str, default='bge-m3',
                        help='RAG(Ollama)：Embedding 模型（默认 bge-m3；需在 Ollama 中可用）')
    parser.add_argument('--ora-chroma-dir', type=str, default='./chroma_ora',
                        help='RAG(Chroma)：持久化目录（默认 ./chroma_ora）')
    parser.add_argument('--ora-chroma-collection', type=str, default='jobs',
                        help='RAG(Chroma)：集合名（默认 jobs）')
    parser.add_argument('--ora-main-exp', action='store_true',
                        help='RAG 主实验设置：强制 train:test=9:1，TopK=7，仅用静态字段文本化（无脚本时用 name:value）。默认关闭。')
    parser.add_argument('--ora-index-max-rows', type=int, default=None,
                        help='RAG(Chroma)：建库时最多使用多少条训练数据（默认 None=全部；用于快速验证，不影响回归训练）')
    parser.add_argument('--ora-rag-max-test', type=int, default=None,
                        help='RAG(Chroma)：预测阶段最多对多少条测试样本做检索+LLM（其余用回归预测）。默认 None=全量；测试集极大时建议设 5000~20000 以免跑数天')
    
    args = parser.parse_args()

    # y_class: 可选的阶段1 标签（仅当两阶段训练使用时）
    y_class = None

    # -------- auto-detect sacct-like datasets --------
    # 如果用户 *没有* 指定 --use-sacct-mapping 且数据类型也不是显式指定的 company，
    # 则尝试根据文件名/列名自动判断是否应该走 sacct-like 路径。
    data_basename = os.path.basename(args.data).lower()
    if not args.use_sacct_mapping and args.data_type != "company":
        # filename-based heuristic first (fast, no I/O)
        if data_basename.startswith(("job_history", "jobs")) and data_basename.endswith(".csv"):
            print(f"[auto] 检测到疑似公司 sacct 导出: {args.data}，自动启用 --use-sacct-mapping")
            args.use_sacct_mapping = True
        else:
            # header-based heuristic (tiny I/O): check for sacct-like columns
            try:
                head = pd.read_csv(args.data, nrows=5)
                cols = set([c.strip() for c in head.columns.astype(str)])
                sacct_like_markers = {"ElapsedRaw", "ReqCPUS", "ReqMem", "Partition", "JobName", "State"}
                if len(cols & sacct_like_markers) >= 3:
                    print(f"[auto] 检测到 sacct-like 列 {sorted(cols & sacct_like_markers)}，自动启用 --use-sacct-mapping")
                    args.use_sacct_mapping = True
            except Exception:
                pass
    
    # 创建输出目录
    os.makedirs(args.output_dir, exist_ok=True)
    
    print("=" * 60)
    print("作业运行时长预测模型训练")
    print("=" * 60)
    
    # 1. 加载数据
    print(f"\n[1/5] 加载数据...")
    
    if args.use_sacct_mapping:
        # 使用sacct字段映射（统一格式，便于迁移到公司数据）
        print("使用sacct字段映射模式（统一eagle/hpc2n/公司sacct到统一格式）")
        config = SacctLikeConfig(last_n_user_jobs=args.last_n_user_jobs)
        df_sacct = None
        data_basename = os.path.basename(args.data).lower()
        
        if args.data.endswith(".swf"):
            # HPC2N SWF格式
            print("检测到SWF格式，转换为sacct-like格式...")
            df_sacct = hpc2n_to_sacct_like(args.data, max_rows=args.max_rows)
        elif data_basename.startswith("job_record") or data_basename.startswith("job_history"):
            # 公司真实数据：job_record.csv / job_history.csv 等
            # - job_record: 由 prepare_job_data.py 从 sacct 导出 txt 解析而来（逗号分隔）
            # - job_history: 直接从 sacct --parsable2 导出的管道分隔表
            if data_basename.startswith("job_record"):
                print("检测到公司 job_record 数据集，转换为sacct-like格式...")
                df_sacct = job_record_to_sacct_like(args.data, max_rows=args.max_rows)
            else:
                print("检测到公司 job_history 数据集（pipe-delimited sacct 导出），直接按 sacct-like 方式加载...")
                loader_raw = CompanySacctLikeLoader(args.data, config)
                df_sacct = loader_raw.load()
        elif args.data.endswith((".parquet", ".csv.bz2", ".csv")):
            # 公开数据：Eagle SLURM 格式
            print("检测到SLURM研究数据格式（Eagle/HPC2N 映射），转换为sacct-like格式...")
            df_sacct = eagle_to_sacct_like(args.data, max_rows=args.max_rows)
        else:
            raise ValueError(f"不支持的数据格式: {args.data}")
        
        loader = CompanySacctLikeLoader(args.data, config)
        loader.df = df_sacct
        df = df_sacct
        print(f"加载了 {len(df)} 条作业记录（sacct-like格式）")
        
        # 提取特征和目标（sacct格式）
        print("\n[2/5] 提取特征和目标变量（sacct格式）...")
        if args.two_stage:
            # 两阶段：获取分类和回归标签
            features, y_class, target = loader.build_features_and_targets()
        else:
            # 单阶段：只获取回归标签
            features, _, target = loader.build_features_and_targets()
    else:
        # 原有方式（向后兼容）
        data_type = args.data_type
        if data_type == 'auto':
            if args.data.endswith('.swf'):
                data_type = 'swf'
            elif args.data.endswith(('.csv', '.csv.bz2', '.parquet')):
                # 对 .csv 做一个简单启发式：如果第一列名是 JobID，就当作公司 job_record.csv
                try:
                    first_cols = pd.read_csv(args.data, nrows=0).columns.tolist()
                    if first_cols and first_cols[0] == "JobID":
                        data_type = 'company'
                    else:
                        data_type = 'slurm'
                except Exception:
                      data_type = 'slurm'
            else:
                data_type = 'swf'
        
        print(f"数据类型: {data_type}")
        if data_type == 'swf':
            loader = SWFDataLoader(args.data)
            df = loader.load(max_rows=args.max_rows)
            print(f"加载了 {len(df)} 条作业记录")
            print("\n[2/5] 提取特征和目标变量...")
            features, target = loader.get_features_and_target()
        elif data_type == 'slurm':
            loader = SLURMDataLoader(args.data)
            df = loader.load(max_rows=args.max_rows)
            print(f"加载了 {len(df)} 条作业记录")
            print("\n[2/5] 提取特征和目标变量...")
            features, target = loader.get_features_and_target()
        elif data_type == 'company':
            loader = CompanyJobRecordLoader(args.data)
            df = loader.load(max_rows=args.max_rows)
            print(f"加载了 {len(df)} 条公司 job_record 作业记录")
            if args.two_stage:
                print("\n[2/5] 提取特征和目标变量（company job_record，两阶段）...")
                features, y_class, target = loader.build_features_and_targets()
            else:
                print("\n[2/5] 提取特征和目标变量（company job_record）...")
                features, target = loader.get_features_and_target()
        else:
            raise ValueError(f"不支持的数据类型: {data_type}")
    print(f"特征维度: {features.shape}")
    print(f"目标变量统计:")
    print(target.describe())
    
    # 3. 数据分割（默认70/20/10，可由 --val-size/--test-size 调整）
    # RAG 主实验：train:test = 9:1（不改其他模型默认切分）
    if args.ora_like and args.ora_backend == "chroma" and args.ora_main_exp:
        args.val_size = 0.0
        args.test_size = 0.1

    print(f"\n[3/5] 分割数据集 (训练/验证/测试 = {1-args.val_size-args.test_size:.0%}/{args.val_size:.0%}/{args.test_size:.0%})...")
    # 用索引切分，保证（features / target / y_class）严格对齐
    idx = np.arange(len(features))
    idx_train, idx_test = train_test_split(idx, test_size=args.test_size, random_state=args.seed)
    if args.val_size > 0:
        idx_train, idx_val = train_test_split(
            idx_train,
            test_size=args.val_size / (1 - args.test_size),
            random_state=args.seed,
        )
    else:
        idx_val = np.array([], dtype=int)

    X_train = features.iloc[idx_train].copy()
    X_val = features.iloc[idx_val].copy() if idx_val.size else features.iloc[idx_train[:0]].copy()
    X_test = features.iloc[idx_test].copy()

    y_train = target.iloc[idx_train].copy()
    y_val = target.iloc[idx_val].copy() if idx_val.size else target.iloc[idx_train[:0]].copy()
    y_test = target.iloc[idx_test].copy()

    if args.two_stage and (y_class is not None):
        y1_train = y_class.iloc[idx_train].copy()
        y1_val = y_class.iloc[idx_val].copy()
        y1_test = y_class.iloc[idx_test].copy()

    print(
        f"训练集: {len(X_train)} ({len(X_train)/len(features)*100:.1f}%), "
        f"验证集: {len(X_val)} ({len(X_val)/len(features)*100:.1f}%), "
        f"测试集: {len(X_test)} ({len(X_test)/len(features)*100:.1f}%)"
    )
    
    # 4. 特征工程
    print("\n[4/5] 特征工程...")
    feature_engineer = FeatureEngineer()
    X_train_processed = feature_engineer.fit_transform(X_train, y_train)
    X_val_processed = feature_engineer.transform(X_val) if len(X_val) else None
    X_test_processed = feature_engineer.transform(X_test)
    
    # 转换目标变量为numpy数组（并可选做目标变换）
    y_train = y_train.values.astype(float)
    y_val = y_val.values.astype(float) if len(y_val) else None
    y_test = y_test.values.astype(float)

    target_transform = args.target_transform
    if target_transform == "log1p":
        # log1p requires y >= 0; for safety clip negatives (shouldn't exist in sacct-like path)
        y_train_t = np.log1p(np.clip(y_train, 0.0, None))
        y_val_t = np.log1p(np.clip(y_val, 0.0, None)) if y_val is not None else None
        y_test_t = np.log1p(np.clip(y_test, 0.0, None))
        print("[target] 使用 log1p 目标变换训练；评估/输出会还原到秒。")
    else:
        y_train_t, y_val_t, y_test_t = y_train, y_val, y_test

    # 可选：按重要性只保留 Top-K 特征（所有模型统一使用同一套特征：用树模型算重要性后对 train/val/test 统一切片）
    top_k_indices = None
    if args.top_k_features is not None:
        K = max(1, min(args.top_k_features, X_train_processed.shape[1]))
        print(f"\n[特征选择] 按重要性保留 Top-{K} 特征（共 {X_train_processed.shape[1]} 维），用于所有模型（含 MLP/两阶段/ORA-like）...")
        # 用树模型计算特征重要性（与主模型无关，保证所有算法用同一 K 个特征）
        selector_type = None
        for candidate in ("lightgbm", "xgboost"):
            try:
                if candidate == "lightgbm":
                    import lightgbm as _lgb  # noqa: F401
                else:
                    import xgboost as _xgb  # noqa: F401
                selector_type = candidate
                break
            except ImportError:
                continue
        if selector_type is None:
            raise RuntimeError("Top-K 特征选择需要安装 lightgbm 或 xgboost 之一")
        selector = JobRuntimePredictor(model_type=selector_type)
        if X_val_processed is not None and y_val_t is not None and len(y_val_t):
            selector.train(X_train_processed, y_train_t, X_val_processed, y_val_t)
        else:
            selector.train(X_train_processed, y_train_t)
        imp = selector.model.feature_importances_
        top_k_indices = np.argsort(imp)[-K:].tolist()
        # 物理兜底：强制保留 timelimit_raw（用户硬上限），否则预测可能违背物理规律
        fnames = getattr(feature_engineer, "feature_names", None) or []
        tl_idx = next((i for i, n in enumerate(fnames) if (n or "").strip().lower() == "timelimit_raw"), None)
        if tl_idx is not None and tl_idx not in top_k_indices:
            top_k_indices[0] = tl_idx  # 替换重要性最低的一个
            print(f"  已强制保留特征 timelimit_raw（索引 {tl_idx}）")
        top_k_indices = np.array(top_k_indices)
        X_train_processed = X_train_processed[:, top_k_indices]
        if X_val_processed is not None:
            X_val_processed = X_val_processed[:, top_k_indices]
        X_test_processed = X_test_processed[:, top_k_indices]
        print(f"  保留特征索引: {top_k_indices.tolist()}")

    # 5. 训练模型
    if args.two_stage and (y_class is not None) and len(X_val):
        print(f"\n[5/6] 两阶段训练（分类+回归）...")
        # 阶段1：分类（预测运行时长类别）
        print("  阶段1: 分类模型（预测时长类别）...")
        clf = None
        try:
            import xgboost as xgb
            from sklearn.preprocessing import LabelEncoder

            le = LabelEncoder()
            y1_train_enc = le.fit_transform(y1_train.values)
            y1_val_enc = le.transform(y1_val.values)
            y1_test_enc = le.transform(y1_test.values)

            k = len(le.classes_)
            if k < 2:
                print("    分类标签只有一个类别，跳过阶段1。")
            else:
                if k > 2:
                    clf = xgb.XGBClassifier(
                        n_estimators=200,
                        max_depth=6,
                        learning_rate=0.1,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=args.seed,
                        objective="multi:softprob",
                        num_class=k,
                        eval_metric="mlogloss",
                    )
                else:
                    clf = xgb.XGBClassifier(
                        n_estimators=200,
                        max_depth=6,
                        learning_rate=0.1,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        random_state=args.seed,
                        objective="binary:logistic",
                        eval_metric="logloss",
                    )

                # xgboost 版本兼容：优先 eval_set，不行就退化普通 fit
                try:
                    clf.fit(X_train_processed, y1_train_enc, eval_set=[(X_val_processed, y1_val_enc)], verbose=False)
                except TypeError:
                    clf.fit(X_train_processed, y1_train_enc)

                acc_val = float(np.mean(clf.predict(X_val_processed) == y1_val_enc))
                acc_test = float(np.mean(clf.predict(X_test_processed) == y1_test_enc))
                print(f"    验证集分类准确率: {acc_val:.4f}")
                print(f"    测试集分类准确率: {acc_test:.4f}")
        except Exception as e:
            print(f"    分类训练失败，跳过阶段1：{e}")
            clf = None

        # 阶段2：回归（预测运行时长）
        print("  阶段2: 回归模型（预测运行时长）...")
        if clf is not None:
            X_train_aug = np.hstack([X_train_processed, clf.predict_proba(X_train_processed)])
            X_val_aug = np.hstack([X_val_processed, clf.predict_proba(X_val_processed)])
            X_test_aug = np.hstack([X_test_processed, clf.predict_proba(X_test_processed)])
        else:
            X_train_aug, X_val_aug, X_test_aug = X_train_processed, X_val_processed, X_test_processed

        predictor = JobRuntimePredictor(
            model_type=args.model,
            use_asymmetric_loss=getattr(args, "asymmetric_loss", False) and args.model == "lightgbm",
            under_penalty=getattr(args, "under_penalty", 20.0),
        )
        predictor.train(X_train_aug, y_train_t, X_val_aug, y_val_t)

        # 更新后续评估使用的特征
        X_train_processed, X_val_processed, X_test_processed = X_train_aug, X_val_aug, X_test_aug
        
        # 保存两阶段模型（在这个分支内，clf 在作用域中）
        try:
            two_stage_path = os.path.join(args.output_dir, "two_stage.pkl")
            joblib.dump(
                {
                    "feature_engineer": feature_engineer,
                    "clf": clf,  # 可能为 None（如果分类器训练失败）
                    "reg": predictor.model,
                    "target_transform": target_transform,
                },
                two_stage_path,
            )
            print(f"两阶段模型已保存到: {two_stage_path}")
            if clf is None:
                print(f"  [注意] 分类器为 None（训练时可能失败），预测时将使用占位符")
        except Exception as e:
            print(f"[warn] 两阶段模型保存失败（不影响主模型）：{e}")
    else:
        if args.ora_like:
            print(f"\n[5/6] 训练{args.model}模型（回退模型，用于 RAG/ORA-like 未命中时的预测）...")
        else:
            print(f"\n[5/5] 训练{args.model}模型（单阶段回归）...")
        predictor = JobRuntimePredictor(
            model_type=args.model,
            use_asymmetric_loss=getattr(args, "asymmetric_loss", False) and args.model == "lightgbm",
            under_penalty=getattr(args, "under_penalty", 20.0),
        )
        if X_val_processed is not None and y_val is not None and len(y_val):
            predictor.train(X_train_processed, y_train_t, X_val_processed, y_val_t)
        else:
            predictor.train(X_train_processed, y_train_t)
    
    # 6. 评估模型
    print("\n评估模型性能...")
    # 默认：直接用回归模型评估
    y_pred_train = predictor.predict(X_train_processed)
    y_pred_val = predictor.predict(X_val_processed) if X_val_processed is not None and y_val is not None and len(y_val) else None
    y_pred_test = predictor.predict(X_test_processed)

    # 如果训练时做了目标变换，这里把预测还原到“秒”尺度，保证指标可比
    if target_transform == "log1p":
        y_pred_train = np.expm1(y_pred_train)
        y_pred_test = np.expm1(y_pred_test)
        if y_pred_val is not None:
            y_pred_val = np.expm1(y_pred_val)
    # 业务安全补丁：Final_Pred = (Model_Pred * alpha) + beta
    over_factor = getattr(args, "overestimation_factor", 1.0) or 1.0
    over_offset = getattr(args, "overestimation_offset", 0.0) or 0.0
    if over_factor != 1.0 or over_offset != 0.0:
        y_pred_train = y_pred_train * over_factor + over_offset
        y_pred_test = y_pred_test * over_factor + over_offset
        if y_pred_val is not None:
            y_pred_val = y_pred_val * over_factor + over_offset
        print("[overestimation] 预测已应用: pred*%.2f + %.0f 秒" % (over_factor, over_offset))

    # 可选：ORA-like / RAG 检索推断 + 回退机制（只影响预测/评估/作图，不影响训练）
    if args.ora_like and args.ora_backend == "tfidf":
        print("\n[ORA-like] 构建向量索引并进行检索推断（未命中回退到回归模型）...")
        text_fields = [s.strip() for s in (args.ora_text_fields or "").split(",") if s.strip()] or None
        ora_cfg = OraLikeConfig(
            top_k=args.ora_top_k,
            sim_threshold=args.ora_sim_threshold,
            user_col=args.ora_user_col,
            text_fields=text_fields,
        )
        try:
            ora_index = OraLikeIndex(ora_cfg).fit(X_train, y_train)
            llm_fn = None
            if args.ora_reasoner == "openai":
                # Optional dependency: openai (only used when explicitly enabled)
                try:
                    from openai import OpenAI  # type: ignore

                    client = OpenAI()

                    def llm_fn(prompt: str) -> float:
                        resp = client.chat.completions.create(
                            model=args.ora_openai_model,
                            messages=[
                                {"role": "system", "content": "You are a precise runtime prediction assistant."},
                                {"role": "user", "content": prompt},
                            ],
                            temperature=0.0,
                        )
                        text = resp.choices[0].message.content or ""
                        # extract first float-like number
                        import re

                        m = re.search(r"(-?\d+(?:\.\d+)?)", text)
                        if not m:
                            raise ValueError(f"LLM output has no number: {text!r}")
                        return float(m.group(1))

                except Exception as e:
                    print(f"[ORA-like] openai 推理不可用，将回退到 heuristic：{e}")
                    llm_fn = None

            used = 0
            max_sims = []
            y_pred_test_ora = []
            for i in range(len(X_test)):
                pred_i, hit = ora_index.predict_with_fallback(
                    X_test.iloc[i],
                    fallback_pred=float(y_pred_test[i]),
                    llm_fn=llm_fn,
                )
                y_pred_test_ora.append(pred_i)
                if hit.used_ora:
                    used += 1
                max_sims.append(hit.max_sim)
            y_pred_test = np.asarray(y_pred_test_ora, dtype=float)
            hit_rate = used / max(1, len(X_test))
            print(f"[ORA-like] 命中率: {hit_rate:.2%} ({used}/{len(X_test)})")
            if max_sims:
                print(f"[ORA-like] max_sim 统计: mean={float(np.mean(max_sims)):.4f}, p90={float(np.percentile(max_sims, 90)):.4f}")
        except Exception as e:
            print(f"[ORA-like] 构建/检索失败，将回退到纯回归预测：{e}")

    if args.ora_like and args.ora_backend == "chroma":
        print("\n[RAG-Chroma] 构建向量库并进行在线检索预测（未命中回退到回归模型）...")
        # Main-experiment defaults: top_k=7 and static-only fields (no dynamic history feature).
        text_fields = [s.strip() for s in (args.ora_text_fields or "").split(",") if s.strip()] or None
        if args.ora_main_exp and text_fields is None:
            # static-ish fields at submit time; exclude dynamic history feature
            # 根据特征列名自动选择适配的字段（sacct-like: *_id，company: 无 _id）
            if "partition_id" in X_train.columns:
                text_fields = [
                    "req_cpus",
                    "req_nodes",
                    "req_mem_mb",
                    "timelimit_raw",
                    "partition_id",
                    "qos_id",
                    "job_name",
                ]
            elif "partition" in X_train.columns:
                text_fields = [
                    "req_cpus",
                    "req_nodes",
                    "req_mem_mb",
                    "timelimit_raw",
                    "partition",
                    "qos",
                    "job_name",
                ]
        # 若做了 Top-K 特征选择：建库/检索只用这 K 个特征名，与回归模型一致
        if top_k_indices is not None and getattr(feature_engineer, "feature_names", None):
            top_k_names = [feature_engineer.feature_names[i] for i in top_k_indices]
            # 只保留在 X_train 中存在的列名（RAG 用原始 DataFrame 建库）
            text_fields_from_top_k = [n for n in top_k_names if n in X_train.columns]
            if text_fields_from_top_k:
                text_fields = text_fields_from_top_k
                print(f"[RAG-Chroma] 使用 Top-K 特征名作为建库/检索字段（共 {len(text_fields)} 个）: {text_fields}")

        rag_cfg = OraRagConfig(
            top_k=7 if args.ora_main_exp else args.ora_top_k,
            sim_threshold=args.ora_sim_threshold,
            user_col=args.ora_user_col,
            text_fields=text_fields,
            persist_dir=args.ora_chroma_dir,
            collection_name=args.ora_chroma_collection,
            ollama_base_url=args.ora_ollama_url,
            ollama_llm_model=args.ora_ollama_llm,
            ollama_embed_model=args.ora_ollama_embed,
        )
        try:
            rag = OraRagChroma(rag_cfg)
            # fresh collection per run for reproducibility (avoids Chroma "Error finding id")
            try:
                rag.reset()
            except Exception as e_reset:
                import shutil
                persist_dir = getattr(rag_cfg, "persist_dir", "./chroma_ora")
                if os.path.isdir(persist_dir):
                    try:
                        shutil.rmtree(persist_dir)
                        print(f"[RAG-Chroma] reset 失败，已清空 {persist_dir} 并重新建库")
                        rag._collection = None  # force re-create client
                        rag.reset()  # no-op on empty; re-get collection
                    except Exception as e2:
                        print(f"[RAG-Chroma] 清空目录失败: {e2}；请手动删除 {persist_dir} 后重试")
                        raise e_reset
                else:
                    raise e_reset
            # 如果指定了 --ora-index-max-rows，只取前 N 条建库（不影响回归训练）
            X_train_rag = X_train
            y_train_rag = y_train
            if args.ora_index_max_rows and args.ora_index_max_rows > 0:
                max_idx = min(args.ora_index_max_rows, len(X_train))
                X_train_rag = X_train.iloc[:max_idx].copy()
                y_train_rag = y_train[:max_idx].copy()
                print(f"[RAG-Chroma] 建库限制：仅使用前 {max_idx}/{len(X_train)} 条训练数据（不影响回归训练）")
            rag.build_from_training(X_train_rag, y_train_rag)

            used = 0
            used_llm = 0
            used_fallback = 0
            llm_failed = 0
            max_sims = []
            y_pred_test_rag = []
            full_test_size = len(X_test)
            n_rag = min(full_test_size, args.ora_rag_max_test) if getattr(args, 'ora_rag_max_test', None) and args.ora_rag_max_test else full_test_size
            progress_interval = max(1, min(n_rag // 20, 5000))  # 每 5% 或每 5000 条打印一次，避免百万级时首条等太久
            
            if n_rag < full_test_size:
                print(f"[RAG-Chroma] 预测阶段仅对前 {n_rag}/{full_test_size} 条测试样本做检索+LLM，其余 {full_test_size - n_rag} 条用回归预测（可设 --ora-rag-max-test 调整）")
            print(f"[RAG-Chroma] 开始在线检索预测（本阶段 {n_rag} 条）...")
            t0 = time.time()
            t_last_progress = t0
            
            for i in range(n_rag):
                pred_i, info = rag.predict_one(
                    X_test.iloc[i],
                    fallback_pred=float(y_pred_test[i]),
                )
                y_pred_test_rag.append(pred_i)
                
                if info.get("used_rag"):
                    used += 1
                    used_llm += 1
                else:
                    used_fallback += 1
                    if info.get("bad_llm"):
                        llm_failed += 1
                
                max_sims.append(float(info.get("max_sim", 0.0)))
                
                # online update: add the finished job (ground-truth runtime)
                rag.online_update(
                    X_test.iloc[i],
                    runtime=float(y_test[i]),
                    doc_id=f"test_{i}",
                    split="test",
                )
                
                # 进度打印
                if (i + 1) % progress_interval == 0 or i == n_rag - 1:
                    elapsed = time.time() - t0
                    elapsed_since_last = time.time() - t_last_progress
                    rate = progress_interval / elapsed_since_last if elapsed_since_last > 0 else 0
                    pct = (i + 1) / n_rag * 100
                    hit_rate_so_far = used / max(1, i + 1)
                    print(f"[RAG-Chroma] 预测进度: {i+1}/{n_rag} ({pct:.1f}%) | "
                          f"耗时: {elapsed:.1f}s | 速度: {rate:.1f} 条/s | "
                          f"当前命中率: {hit_rate_so_far:.2%} ({used}/{i+1})")
                    t_last_progress = time.time()
            
            # 前 n_rag 条用 RAG 预测，其余保持回归预测，保证全量测试集指标一致
            y_pred_test_rag_arr = np.asarray(y_pred_test_rag, dtype=float)
            if n_rag < full_test_size:
                y_pred_test = np.concatenate([y_pred_test_rag_arr, y_pred_test[n_rag:]])
            else:
                y_pred_test = y_pred_test_rag_arr
            elapsed_total = time.time() - t0
            hit_rate = used / max(1, n_rag)
            
            print(f"\n[RAG-Chroma] 预测完成统计（本阶段 {n_rag} 条，全测试集 {full_test_size} 条）：")
            print(f"  RAG 阶段样本数: {n_rag}")
            print(f"  RAG 命中（LLM 推理）: {used_llm} ({used_llm/max(1,n_rag):.2%})")
            print(f"  回退到 LightGBM: {used_fallback} ({used_fallback/max(1,n_rag):.2%})")
            if llm_failed > 0:
                print(f"    └─ 其中 LLM 解析失败: {llm_failed} 条")
            print(f"  总耗时: {elapsed_total:.1f}s ({elapsed_total/60:.1f} 分钟)")
            print(f"  平均速度: {n_rag/elapsed_total:.1f} 条/s")
            if max_sims:
                print(f"  相似度统计: mean={float(np.mean(max_sims)):.4f}, "
                      f"p50={float(np.percentile(max_sims, 50)):.4f}, "
                      f"p90={float(np.percentile(max_sims, 90)):.4f}, "
                      f"max={float(np.max(max_sims)):.4f}")
        except Exception as e:
            print(f"[RAG-Chroma] 失败，将回退到纯回归预测：{e}")
    
    train_metrics = _compute_metrics_from_pred(y_train, y_pred_train)
    val_metrics = _compute_metrics_from_pred(y_val, y_pred_val) if (y_pred_val is not None and y_val is not None and len(y_val)) else {}
    test_metrics = _compute_metrics_from_pred(y_test, y_pred_test)
    print("\n训练集指标:")
    for metric, value in train_metrics.items():
        print(f"  {metric}: {value:.4f}")
    
    if val_metrics:
        print("\n验证集指标:")
        for metric, value in val_metrics.items():
            print(f"  {metric}: {value:.4f}")
    
    print("\n测试集指标:")
    for metric, value in test_metrics.items():
        print(f"  {metric}: {value:.4f}")

    # 6b. 落地实用指标：准确率、小/中/大作业准确率、高估率、前100条中等作业
    compute_practical_metrics(
        y_test, y_pred_test, args.output_dir,
        rel_error_tolerance_pct=20.0, top_n_medium=100,
    )

    # 7. 保存模型和特征工程器
    print("\n保存模型...")
    model_path = os.path.join(args.output_dir, f'{args.model}_model.pkl')
    feature_engineer_path = os.path.join(args.output_dir, 'feature_engineer.pkl')
    
    predictor.save(model_path)
    feature_engineer.save(feature_engineer_path)
    print(f"模型已保存到: {model_path}")
    print(f"特征工程器已保存到: {feature_engineer_path}")

    # 注意：两阶段模型的保存已经在训练分支内完成（第 588-600 行）
    # 这里不再重复保存，避免作用域问题

    # 保存轻量元信息（目标变换、特征选择索引），便于后续对比/推理
    try:
        meta = {"target_transform": target_transform}
        if top_k_indices is not None:
            meta["feature_indices"] = top_k_indices.tolist()
        over_factor = getattr(args, "overestimation_factor", 1.0) or 1.0
        over_offset = getattr(args, "overestimation_offset", 0.0) or 0.0
        if over_factor != 1.0:
            meta["overestimation_factor"] = over_factor
        if over_offset != 0.0:
            meta["overestimation_offset"] = over_offset
        joblib.dump(meta, os.path.join(args.output_dir, "training_meta.pkl"))
    except Exception:
        pass
    
    # 8. 绘制预测结果可视化
    print("\n生成可视化图表...")
    # y_pred_test 已在上面计算；若启用 ORA-like 则为融合后的预测
    plot_lang = _configure_matplotlib_fonts(args.plot_lang)
    labels = _plot_labels(plot_lang)
    
    # 创建可视化
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # True vs Predicted scatter
    axes[0, 0].scatter(y_test, y_pred_test, alpha=0.5, s=1)
    axes[0, 0].plot([y_test.min(), y_test.max()], 
                    [y_test.min(), y_test.max()], 'r--', lw=2)
    axes[0, 0].set_xlabel(labels["true_runtime"])
    axes[0, 0].set_ylabel(labels["pred_runtime"])
    axes[0, 0].set_title(labels["true_vs_pred"])
    axes[0, 0].grid(True)
    
    # Error distribution
    errors = y_test - y_pred_test
    axes[0, 1].hist(errors, bins=50, edgecolor='black')
    axes[0, 1].set_xlabel(labels["pred_error"])
    axes[0, 1].set_ylabel(labels["count"])
    axes[0, 1].set_title(labels["error_dist"])
    axes[0, 1].grid(True)
    
    # Relative error distribution
    relative_errors = np.abs(errors) / (y_test + 1) * 100
    axes[1, 0].hist(relative_errors, bins=50, edgecolor='black')
    axes[1, 0].set_xlabel(labels["rel_error"])
    axes[1, 0].set_ylabel(labels["count"])
    axes[1, 0].set_title(labels["rel_error_dist"])
    axes[1, 0].grid(True)
    
    # Error by runtime bucket (avoid empty-bucket mean warnings)
    bins = np.logspace(0, 6, 20)  # 1秒到1000000秒
    bin_indices = np.digitize(y_test, bins)
    bin_errors = []
    for i in range(1, len(bins)):
        bucket = np.abs(errors[bin_indices == i])
        if bucket.size == 0:
            bin_errors.append(np.nan)
        else:
            bin_errors.append(float(np.mean(bucket)))
    axes[1, 1].semilogx(bins[:-1], bin_errors, marker='o')
    axes[1, 1].set_xlabel(labels["runtime_bucket"])
    axes[1, 1].set_ylabel(labels["mae"])
    axes[1, 1].set_title(labels["error_by_bucket"])
    axes[1, 1].grid(True)
    
    plt.tight_layout()
    plot_path = os.path.join(args.output_dir, 'evaluation_plots.png')
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    print(f"可视化图表已保存到: {plot_path}")
    
    print("\n" + "=" * 60)
    print("训练完成！")
    print("=" * 60)


if __name__ == '__main__':
    main()


# #!/usr/bin/env python3
# """
# 模型训练脚本 (落地增强版 - 最终适配 LightGBM 4.6.0)
# 修正：为 Early Stopping 指定了监控指标 'rmse'
# """

# import argparse
# import pandas as pd
# import numpy as np
# import time
# from sklearn.model_selection import train_test_split
# import matplotlib.pyplot as plt
# import seaborn as sns
# from matplotlib import font_manager
# from data_loader import SWFDataLoader
# from slurm_data_loader import SLURMDataLoader
# from company_sacct_loader import (
#     CompanySacctLikeLoader, SacctLikeConfig,
#     eagle_to_sacct_like, hpc2n_to_sacct_like
# )
# from feature_engineering import FeatureEngineer
# from models import JobRuntimePredictor
# import joblib
# import os
# from typing import Dict

# # --- 核心逻辑：适配 LightGBM 4.6.0 的非对称损失函数 ---
# def asymmetric_mse_loss(preds, train_data):
#     """
#     非对称均方误差损失函数
#     用于强迫模型倾向于高估运行时长
#     """
#     # 1. 获取真实标签 (y_true)
#     y_true = train_data.get_label()
    
#     # 2. 计算残差 (预测值 - 真实值)
#     # residual < 0 表示预测短了，惩罚权重加大
#     residual = (preds - y_true)
    
#     # 落地策略系数：低估惩罚权重
#     # 建议设为 15.0 ~ 30.0。值越大，Safety_Rate 越高，但 MAE 会相应增大
#     UNDER_PENALTY = 20.0 
    
#     # 3. 计算一阶导 (grad) 和 二阶导 (hess)
#     # 对于预测不足的情况，将梯度和海森矩阵乘以 UNDER_PENALTY
#     grad = np.where(residual < 0, UNDER_PENALTY * 2.0 * residual, 2.0 * residual)
#     hess = np.where(residual < 0, UNDER_PENALTY * 2.0, 2.0)
    
#     return grad, hess

# def _compute_metrics_from_pred(y_true, y_pred):
#     """计算评估指标，增加安全覆盖率"""
#     from sklearn.metrics import mean_absolute_error, mean_squared_error
#     y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
#     mae = float(mean_absolute_error(y_true, y_pred))
#     rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
#     # 落地核心指标：预测时长 >= 真实时长的作业比例
#     safety_rate = float(np.mean(y_pred >= y_true) * 100.0)
    
#     return {
#         "MAE": mae, "RMSE": rmse, 
#         "Safety_Rate": safety_rate,
#         "P50_Error": float(np.percentile(np.abs(y_true - y_pred), 50))
#     }

# def main():
#     parser = argparse.ArgumentParser(description='训练作业运行时长预测模型 (落地增强版)')
#     parser.add_argument('--data', type=str, default='data/eagle_data.parquet')
#     parser.add_argument('--model', type=str, default='lightgbm', choices=['xgboost', 'lightgbm'])
#     parser.add_argument('--max-rows', type=int, default=None)
#     parser.add_argument('--test-size', type=float, default=0.2)
#     parser.add_argument('--val-size', type=float, default=0.1)
#     parser.add_argument('--output-dir', type=str, default='./models')
#     parser.add_argument('--seed', type=int, default=42)
#     parser.add_argument('--target-transform', type=str, default='none', choices=['none', 'log1p'])
#     parser.add_argument('--top-k-features', type=int, default=10)
#     parser.add_argument('--asymmetric', action='store_true', help='开启非对称惩罚（报高不报低）')

#     args = parser.parse_args()
#     os.makedirs(args.output_dir, exist_ok=True)
    
#     print("=" * 60)
#     print("作业运行时长预测模型训练 (落地增强版)")
#     print(f"模式：{'[非对称损失] 倾向于高估' if args.asymmetric else '[标准回归]'}")
#     print("=" * 60)
    
#     # 1. 加载数据
#     print(f"\n[1/5] 加载数据: {args.data}")
#     config = SacctLikeConfig(last_n_user_jobs=10)
#     df_sacct = eagle_to_sacct_like(args.data, max_rows=args.max_rows)
    
#     loader = CompanySacctLikeLoader(args.data, config)
#     loader.df = df_sacct
#     features, _, target = loader.build_features_and_targets()
    
#     # 2. 分割数据集
#     idx = np.arange(len(features))
#     idx_train, idx_test = train_test_split(idx, test_size=args.test_size, random_state=args.seed)
#     idx_train, idx_val = train_test_split(idx_train, test_size=args.val_size/(1-args.test_size), random_state=args.seed)

#     X_train, X_val, X_test = features.iloc[idx_train], features.iloc[idx_val], features.iloc[idx_test]
#     y_train, y_val, y_test = target.iloc[idx_train], target.iloc[idx_val], target.iloc[idx_test]

#     # 3. 特征工程
#     print("\n[3/5] 特征工程...")
#     feature_engineer = FeatureEngineer()
#     X_train_processed = feature_engineer.fit_transform(X_train, y_train)
#     X_val_processed = feature_engineer.transform(X_val)
#     X_test_processed = feature_engineer.transform(X_test)
    
#     y_train_arr = y_train.values.astype(float)
#     y_val_arr = y_val.values.astype(float)
    
#     # 4. 特征选择 (强制包含 timelimit_raw)
#     top_k_indices = None
#     if args.top_k_features is not None:
#         print(f"\n[特征选择] 筛选 Top-{args.top_k_features} 特征...")
#         import lightgbm as lgb
#         selector_model = lgb.LGBMRegressor(n_estimators=100, random_state=args.seed, verbose=-1)
#         selector_model.fit(X_train_processed, y_train_arr)
#         imp = selector_model.feature_importances_
        
#         top_k_indices = np.argsort(imp)[-args.top_k_features:].tolist()
        
#         # 强制加入时限列，因为这是高估预测的“物理基准”
#         try:
#             f_names = feature_engineer.feature_names
#             tl_col = next((c for c in f_names if 'timelimit' in c.lower()), None)
#             if tl_col:
#                 tl_idx = f_names.index(tl_col)
#                 if tl_idx not in top_k_indices:
#                     print(f"  [落地优化] 强制加入特征: {tl_col}")
#                     top_k_indices[0] = tl_idx 
#         except: pass
        
#         print("  选定特征列表:")
#         for idx in top_k_indices:
#             print(f"    - {feature_engineer.feature_names[idx]}")

#         top_k_indices = np.array(top_k_indices)
#         X_train_processed = X_train_processed[:, top_k_indices]
#         X_val_processed = X_val_processed[:, top_k_indices]
#         X_test_processed = X_test_processed[:, top_k_indices]

#     # 5. 模型训练
#     print(f"\n[5/5] 开始训练 {args.model} 模型...")
#     predictor = JobRuntimePredictor(model_type=args.model)
    
#     if args.asymmetric:
#         if args.model == 'lightgbm':
#             import lightgbm as lgb
#             train_data = lgb.Dataset(X_train_processed, label=y_train_arr)
#             val_data = lgb.Dataset(X_val_processed, label=y_val_arr, reference=train_data)
            
#             # 针对 4.6.0 的关键参数配置
#             params = {
#                 'objective': asymmetric_mse_loss, # 自定义损失
#                 'metric': 'rmse',                # 显式指定评估指标，修复 ValueError
#                 'learning_rate': 0.05, 
#                 'num_leaves': 31, 
#                 'seed': args.seed,
#                 'verbose': -1, 
#                 'force_row_wise': True
#             }
            
#             print(f"  [LightGBM] 启动训练，监控指标: {params['metric']}")
#             predictor.model = lgb.train(
#                 params, 
#                 train_data, 
#                 num_boost_round=1000,
#                 valid_sets=[val_data], 
#                 callbacks=[lgb.early_stopping(stopping_rounds=50)]
#             )
#         elif args.model == 'xgboost':
#             import xgboost as xgb
#             predictor.model = xgb.XGBRegressor(
#                 n_estimators=1000, learning_rate=0.05, max_depth=6,
#                 objective=asymmetric_mse_loss, random_state=args.seed
#             )
#             predictor.model.fit(X_train_processed, y_train_arr, 
#                                 eval_set=[(X_val_processed, y_val_arr)], verbose=False)
#     else:
#         predictor.train(X_train_processed, y_train_arr, X_val_processed, y_val_arr)

#     # 6. 评估与保存
#     y_pred_test = predictor.predict(X_test_processed)
#     metrics = _compute_metrics_from_pred(y_test, y_pred_test)
    
#     print("\n测试集落地评估指标:")
#     print(f"  安全率 (Safety_Rate): {metrics['Safety_Rate']:.2f}% (目标是接近 100%)")
#     print(f"  平均误差 (MAE): {metrics['MAE']:.2f} 秒")
#     print(f"  P50 误差: {metrics['P50_Error']:.2f} 秒")

#     # 保存模型文件
#     model_name = f"{args.model}_asym_model.pkl" if args.asymmetric else f"{args.model}_model.pkl"
#     predictor.save(os.path.join(args.output_dir, model_name))
#     feature_engineer.save(os.path.join(args.output_dir, 'feature_engineer.pkl'))
    
#     # 存入元数据
#     meta_info = {
#         "top_k_indices": top_k_indices.tolist() if top_k_indices is not None else None,
#         "asymmetric": args.asymmetric,
#         "target_transform": args.target_transform
#     }
#     joblib.dump(meta_info, os.path.join(args.output_dir, "training_meta.pkl"))
#     print(f"\n训练完成！所有文件已存至: {args.output_dir}")

# if __name__ == '__main__':
#     main()