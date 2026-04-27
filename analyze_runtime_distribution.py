#!/usr/bin/env python3
"""
分析数据集中真实 runtime（ElapsedRaw）的分布：统计表 + 图像。
用于根据“百分之多少在什么时间段”进一步优化算法参数。
"""

import argparse
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Optional

from company_sacct_loader import (
    CompanySacctLikeLoader,
    SacctLikeConfig,
    eagle_to_sacct_like,
    hpc2n_to_sacct_like,
)
from company_job_record_loader import CompanyJobRecordLoader


# 时间段边界（秒）与标签，便于调参时对齐
TIME_BUCKETS = [
    (0, 60, "0~1分钟"),
    (60, 300, "1~5分钟"),
    (300, 600, "5~10分钟"),
    (600, 1800, "10~30分钟"),
    (1800, 3600, "30分钟~1小时"),
    (3600, 21600, "1~6小时"),
    (21600, 43200, "6~12小时"),
    (43200, 64800, "12~18小时"),
    (64800, 86400, "18~24小时"),
    (86400, 604800, "1~7天"),
    (604800, float("inf"), ">7天"),
]


def setup_matplotlib_font(plot_lang: str = "zh") -> None:
    """
    尽量保证中文在 matplotlib 中可显示。

    Linux 上常见问题是缺少 CJK 字体，导致中文显示为方块。
    这里会尝试注册/优先使用常见中文字体；若仍无可用字体，会打印安装提示。
    """
    import matplotlib
    from matplotlib import font_manager

    matplotlib.rcParams["axes.unicode_minus"] = False

    if plot_lang == "en":
        matplotlib.rcParams["font.sans-serif"] = ["DejaVu Sans", "Arial", "Helvetica"]
        matplotlib.rcParams["font.family"] = "sans-serif"
        return

    # 尝试注册常见字体文件（即使不在缓存里也能用）
    common_font_files = [
        # Noto CJK (Ubuntu/Debian: fonts-noto-cjk / fonts-noto-cjk-extra)
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Bold.otf",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        # Source Han Sans (有些系统会装在 adobe / source-han)
        "/usr/share/fonts/opentype/adobe/SourceHanSansCN-Regular.otf",
        "/usr/share/fonts/opentype/adobe/SourceHanSansCN-Bold.otf",
        # WenQuanYi (Ubuntu/Debian: fonts-wqy-zenhei / fonts-wqy-microhei)
        "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
        "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    ]
    for fp in common_font_files:
        if os.path.exists(fp):
            try:
                font_manager.fontManager.addfont(fp)
            except Exception:
                pass

    # 按“字体名称”设置优先级
    available_font_names = {f.name for f in font_manager.fontManager.ttflist}
    candidates = [
        "Noto Sans CJK SC",
        "Noto Sans CJK JP",
        "Source Han Sans SC",
        "Source Han Sans CN",
        "WenQuanYi Zen Hei",
        "WenQuanYi Micro Hei",
        "Microsoft YaHei",
        "SimHei",
        "PingFang SC",
        "Heiti SC",
        "DejaVu Sans",
    ]
    chosen = [name for name in candidates if name in available_font_names]
    if not chosen:
        chosen = ["DejaVu Sans"]
        print(
            "警告: 未检测到可用中文字体，图中的中文可能无法显示。\n"
            "  建议安装（Ubuntu/Debian）：sudo apt-get update && sudo apt-get install -y fonts-noto-cjk fonts-wqy-zenhei\n"
        )

    matplotlib.rcParams["font.sans-serif"] = chosen
    matplotlib.rcParams["font.family"] = "sans-serif"


def load_runtime_series(
    data_path: str,
    use_sacct_mapping: bool = True,
    data_type: Optional[str] = None,
    max_rows: Optional[int] = None,
) -> pd.Series:
    """加载数据并返回 ElapsedRaw（秒）序列，与训练管线一致。"""
    # 自动检测公司数据（如果未指定 data_type）
    if data_type is None:
        data_basename = os.path.basename(data_path).lower()
        if data_basename.startswith(("job_record", "job_history")) and data_basename.endswith(".csv"):
            data_type = "company"
        elif data_path.endswith(".csv"):
            # 检查第一列是否为 JobID（公司数据特征）
            try:
                first_cols = pd.read_csv(data_path, nrows=0).columns.tolist()
                if first_cols and first_cols[0] == "JobID":
                    data_type = "company"
            except Exception:
                pass
    
    # 公司数据专用路径（不走 sacct 映射）
    if data_type == "company":
        print(f"[检测到公司数据] 使用 CompanyJobRecordLoader 加载: {data_path}")
        loader = CompanyJobRecordLoader(data_path)
        df = loader.load(max_rows=max_rows, filter_completed=True)
        # 直接从 df 取 ElapsedRaw，不需要 build_features_and_targets
        runtime = df["ElapsedRaw"].astype(float)
        runtime = runtime[runtime > 0]  # 确保 > 0
        return runtime
    
    # 原有逻辑（sacct 映射或非 sacct）
    if use_sacct_mapping:
        config = SacctLikeConfig()
        if data_path.endswith(".swf"):
            df_sacct = hpc2n_to_sacct_like(data_path, max_rows=max_rows)
        elif data_path.endswith((".parquet", ".csv.bz2", ".csv")):
            df_sacct = eagle_to_sacct_like(data_path, max_rows=max_rows)
        else:
            raise ValueError(f"不支持的数据格式: {data_path}")
        loader = CompanySacctLikeLoader(data_path, config)
        loader.df = df_sacct
        _, _, y_reg = loader.build_features_and_targets()
        return y_reg.astype(float)
    else:
        if data_path.endswith(".parquet"):
            df = pd.read_parquet(data_path)
            if max_rows:
                df = df.head(max_rows)
            if "run_time" in df.columns:
                return pd.Series(df["run_time"].astype(float).values)
            if "ElapsedRaw" in df.columns:
                return pd.Series(df["ElapsedRaw"].astype(float).values)
            raise ValueError("未找到 run_time 或 ElapsedRaw 列")
        # 非 sacct 模式也支持 CSV（如果直接有 ElapsedRaw 列）
        if data_path.endswith(".csv"):
            df = pd.read_csv(data_path, nrows=max_rows if max_rows else None)
            if "ElapsedRaw" in df.columns:
                runtime = df["ElapsedRaw"].astype(float)
                runtime = runtime[runtime > 0]
                return runtime
            if "run_time" in df.columns:
                runtime = df["run_time"].astype(float)
                runtime = runtime[runtime > 0]
                return runtime
        raise ValueError("非 sacct 模式请指定 parquet/CSV 且含 run_time/ElapsedRaw")


def bucket_stats(runtime: pd.Series) -> pd.DataFrame:
    """按 TIME_BUCKETS 统计每段数量、占比、累计占比。"""
    r = runtime.replace([np.inf, -np.inf], np.nan).dropna()
    r = r[r >= 0]
    total = len(r)
    rows = []
    cum = 0
    for low, high, label in TIME_BUCKETS:
        cnt = ((r >= low) & (r < high)).sum()
        pct = 100.0 * cnt / total if total else 0
        cum += cnt
        cum_pct = 100.0 * cum / total if total else 0
        rows.append({
            "时间段": label,
            "区间(秒)": f"[{low}, {high})" if high != float("inf") else f"[{low}, +inf)",
            "数量": int(cnt),
            "占比(%)": round(pct, 2),
            "累计占比(%)": round(cum_pct, 2),
        })
    return pd.DataFrame(rows), r.values, total


def main():
    parser = argparse.ArgumentParser(description="分析数据集中真实 runtime 分布（统计+图像）")
    parser.add_argument("--data", type=str, default="data/eagle_data.parquet", help="数据路径")
    parser.add_argument("--data-type", type=str, default=None, choices=["company", "auto"], help="数据类型：company(公司job_record.csv) / auto(自动检测)")
    parser.add_argument("--use-sacct-mapping", action="store_true", help="使用 sacct 映射（与训练一致，默认开启）")
    parser.add_argument("--no-sacct-mapping", action="store_false", dest="use_sacct_mapping", help="不使用 sacct 映射")
    parser.set_defaults(use_sacct_mapping=True)
    parser.add_argument("--max-rows", type=int, default=None, help="最多加载行数（默认全量）")
    parser.add_argument("--output-dir", type=str, default="./runtime_distribution", help="输出目录（表格+图）")
    parser.add_argument("--plot-lang", type=str, default="zh", choices=["zh", "en"], help="图例语言")
    args = parser.parse_args()

    setup_matplotlib_font(args.plot_lang)
    os.makedirs(args.output_dir, exist_ok=True)

    print("加载数据...")
    runtime = load_runtime_series(
        args.data,
        use_sacct_mapping=args.use_sacct_mapping,
        data_type=args.data_type,
        max_rows=args.max_rows,
    )
    print(f"有效 runtime 样本数: {len(runtime)}")

    df_buckets, values, total = bucket_stats(runtime)
    if total == 0:
        print("无有效 runtime 数据，退出。")
        return
    # 数值统计
    percentiles = [50, 75, 90, 95, 99]
    pct_values = np.percentile(values, percentiles)
    print("\n========== 总体统计 ==========")
    print(f"  样本数: {total}")
    print(f"  均值(秒): {np.mean(values):.2f}")
    print(f"  中位数(秒): {np.median(values):.2f}")
    print(f"  标准差: {np.std(values):.2f}")
    print("  分位数(秒):")
    for p, v in zip(percentiles, pct_values):
        print(f"    P{p}: {v:.2f}")

    print("\n========== 按时间段分布（占比 / 累计占比）==========")
    print(df_buckets.to_string(index=False))

    csv_path = os.path.join(args.output_dir, "runtime_bucket_stats.csv")
    df_buckets.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"\n已保存: {csv_path}")

    # 图像
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1) 直方图（x 用 log10 更清晰）
    ax1 = axes[0, 0]
    log_vals = np.log10(values + 1)
    ax1.hist(log_vals, bins=80, edgecolor="black", alpha=0.7)
    ax1.set_xlabel("log10(runtime+1) (秒)")
    ax1.set_ylabel("频数")
    ax1.set_title("Runtime 分布（对数尺度）")
    ax1.grid(True, alpha=0.3)

    # 2) 按时间段占比条形图
    ax2 = axes[0, 1]
    labels = df_buckets["时间段"].tolist()
    pcts = df_buckets["占比(%)"].tolist()
    colors = plt.cm.viridis(np.linspace(0.2, 0.8, len(labels)))
    bars = ax2.barh(labels, pcts, color=colors)
    ax2.set_xlabel("占比 (%)")
    ax2.set_title("各时间段占比")
    ax2.grid(True, axis="x", alpha=0.3)
    for b, p in zip(bars, pcts):
        ax2.text(p + 0.3, b.get_y() + b.get_height() / 2, f"{p:.1f}%", va="center", fontsize=9)

    # 3) 累计占比曲线（按区间右端点）
    ax3 = axes[1, 0]
    right_edges = []
    for low, high, _ in TIME_BUCKETS:
        right_edges.append(high if high != float("inf") else max(values) * 1.01)
    right_edges = right_edges[: len(df_buckets)]
    cum_pcts = df_buckets["累计占比(%)"].tolist()
    ax3.plot([0] + right_edges, [0] + cum_pcts, marker="o", markersize=4)
    ax3.set_xscale("log")
    ax3.set_xlabel("runtime 上界 (秒, 对数)")
    ax3.set_ylabel("累计占比 (%)")
    ax3.set_title("Runtime 累计分布（CDF）")
    ax3.grid(True, alpha=0.3)

    # 4) 箱线图（按区间，只画前几段避免太密）
    ax4 = axes[1, 1]
    box_data = []
    box_labels = []
    # 包含到 18~24 小时，便于观察 1~24h 细分
    for low, high, label in TIME_BUCKETS[:9]:
        mask = (values >= low) & (values < high) if high != float("inf") else (values >= low)
        if mask.sum() > 0:
            box_data.append(values[mask])
            box_labels.append(label)
    if box_data:
        # Matplotlib 3.9+ 将 labels 重命名为 tick_labels；这里做兼容处理
        try:
            ax4.boxplot(box_data, tick_labels=box_labels, vert=False, patch_artist=True)
        except TypeError:
            ax4.boxplot(box_data, labels=box_labels, vert=False, patch_artist=True)
        ax4.set_xscale("log")
    ax4.set_xlabel("runtime (秒, 对数)")
    ax4.set_title("各时间段 Runtime 箱线图")
    ax4.grid(True, axis="x", alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(args.output_dir, "runtime_distribution.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"已保存: {plot_path}")

    # 额外：纯 CDF 图（横轴为 runtime 秒）
    fig2, ax = plt.subplots(1, 1, figsize=(8, 5))
    sorted_vals = np.sort(values)
    cdf = np.arange(1, len(sorted_vals) + 1) / len(sorted_vals) * 100
    ax.plot(sorted_vals, cdf, linewidth=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("Runtime (秒)")
    ax.set_ylabel("累计占比 (%)")
    ax.set_title("Runtime 累计分布（CDF）")
    ax.grid(True, alpha=0.3)
    cdf_path = os.path.join(args.output_dir, "runtime_cdf.png")
    plt.savefig(cdf_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"已保存: {cdf_path}")

    print("\n完成。可根据 runtime_bucket_stats.csv 和图像调整算法/分桶参数。")


if __name__ == "__main__":
    main()
# #!/usr/bin/env python3
# """
# 专门生成 runtime distribution 分布图
# 包含多种分布可视化：直方图、密度图、箱线图、小提琴图
# """

# import argparse
# import os
# import numpy as np
# import pandas as pd
# import matplotlib.pyplot as plt
# import seaborn as sns
# from scipy import stats
# from typing import Optional

# from company_sacct_loader import (
#     CompanySacctLikeLoader,
#     SacctLikeConfig,
#     eagle_to_sacct_like,
#     hpc2n_to_sacct_like,
# )

# # 强制使用matplotlib的默认英文字体
# def setup_plot_style():
#     """设置绘图样式，确保字体兼容性"""
#     import matplotlib
#     matplotlib.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
#     matplotlib.rcParams['font.family'] = 'sans-serif'
#     matplotlib.rcParams['axes.unicode_minus'] = False
#     matplotlib.rcParams['figure.titlesize'] = 16
#     matplotlib.rcParams['axes.titlesize'] = 14
#     matplotlib.rcParams['axes.labelsize'] = 12
#     matplotlib.rcParams['xtick.labelsize'] = 10
#     matplotlib.rcParams['ytick.labelsize'] = 10
#     matplotlib.rcParams['legend.fontsize'] = 10

# def load_runtime_series(
#     data_path: str,
#     use_sacct_mapping: bool = True,
#     max_rows: Optional[int] = None,
# ) -> pd.Series:
#     """加载数据并返回 ElapsedRaw（秒）序列"""
#     if use_sacct_mapping:
#         config = SacctLikeConfig()
#         if data_path.endswith(".swf"):
#             df_sacct = hpc2n_to_sacct_like(data_path, max_rows=max_rows)
#         elif data_path.endswith((".parquet", ".csv.bz2", ".csv")):
#             df_sacct = eagle_to_sacct_like(data_path, max_rows=max_rows)
#         else:
#             raise ValueError(f"Unsupported data format: {data_path}")
#         loader = CompanySacctLikeLoader(data_path, config)
#         loader.df = df_sacct
#         _, _, y_reg = loader.build_features_and_targets()
#         return y_reg.astype(float)
#     else:
#         if data_path.endswith(".parquet"):
#             df = pd.read_parquet(data_path)
#             if max_rows:
#                 df = df.head(max_rows)
#             if "run_time" in df.columns:
#                 return pd.Series(df["run_time"].astype(float).values)
#             if "ElapsedRaw" in df.columns:
#                 return pd.Series(df["ElapsedRaw"].astype(float).values)
#             raise ValueError("run_time or ElapsedRaw column not found")
#         raise ValueError("Non-sacct mode requires parquet with run_time/ElapsedRaw")

# def create_distribution_plots(values, output_dir, max_points=50000):
#     """创建多种分布可视化图"""
    
#     # 1. 基本的直方图（线性尺度）
#     print("Creating basic histogram...")
#     fig1, ax1 = plt.subplots(figsize=(12, 8))
    
#     # 过滤掉极端值以获得更好的可视化效果
#     q99 = np.percentile(values, 99)
#     values_filtered = values[values <= q99]
    
#     ax1.hist(values_filtered, bins=100, edgecolor='black', alpha=0.7, 
#              color='skyblue', density=True)
#     ax1.set_xlabel('Runtime (seconds)', fontsize=12)
#     ax1.set_ylabel('Density', fontsize=12)
#     ax1.set_title(f'Runtime Distribution (Filtered to P99: {q99:.1f}s)', fontsize=14, fontweight='bold')
#     ax1.grid(True, alpha=0.3, linestyle='--')
    
#     # 添加统计信息
#     stats_text = (
#         f'N = {len(values):,}\n'
#         f'Mean = {np.mean(values):.1f}s\n'
#         f'Median = {np.median(values):.1f}s\n'
#         f'Std = {np.std(values):.1f}s\n'
#         f'Min = {np.min(values):.1f}s\n'
#         f'Max = {np.max(values):.1f}s'
#     )
#     ax1.text(0.02, 0.98, stats_text, transform=ax1.transAxes,
#              verticalalignment='top', fontsize=10,
#              bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
#     plt.tight_layout()
#     hist_path = os.path.join(output_dir, "runtime_distribution_histogram.png")
#     plt.savefig(hist_path, dpi=150, bbox_inches='tight')
#     plt.close()
#     print(f"Saved: {hist_path}")
    
#     # 2. 对数尺度的直方图
#     print("Creating log-scale histogram...")
#     fig2, ax2 = plt.subplots(figsize=(12, 8))
    
#     # 对runtime取对数（加1避免log(0)）
#     log_values = np.log10(values + 1)
#     ax2.hist(log_values, bins=100, edgecolor='black', alpha=0.7, 
#              color='lightcoral', density=True)
#     ax2.set_xlabel('log10(Runtime + 1) (seconds)', fontsize=12)
#     ax2.set_ylabel('Density', fontsize=12)
#     ax2.set_title('Runtime Distribution (Log Scale)', fontsize=14, fontweight='bold')
#     ax2.grid(True, alpha=0.3, linestyle='--')
    
#     # 在log尺度上标注关键点
#     time_points = [1, 60, 300, 3600, 86400, 604800]  # 1秒, 1分钟, 5分钟, 1小时, 1天, 1周
#     for t in time_points:
#         log_t = np.log10(t + 1)
#         ax2.axvline(log_t, color='blue', linestyle='--', alpha=0.5)
#         ax2.text(log_t, ax2.get_ylim()[1]*0.9, f'{t}s', 
#                 rotation=90, va='top', ha='center', fontsize=9)
    
#     plt.tight_layout()
#     log_hist_path = os.path.join(output_dir, "runtime_distribution_log_histogram.png")
#     plt.savefig(log_hist_path, dpi=150, bbox_inches='tight')
#     plt.close()
#     print(f"Saved: {log_hist_path}")
    
#     # 3. 核密度估计图 (KDE)
#     print("Creating KDE plot...")
#     fig3, ax3 = plt.subplots(figsize=(12, 8))
    
#     # 对大量数据采样以提高绘图速度
#     if len(values) > max_points:
#         sample_indices = np.random.choice(len(values), size=max_points, replace=False)
#         values_sample = values[sample_indices]
#     else:
#         values_sample = values
    
#     # 创建KDE图
#     kde = stats.gaussian_kde(values_sample)
#     x_range = np.linspace(0, np.percentile(values_sample, 99.9), 1000)
#     ax3.plot(x_range, kde(x_range), linewidth=2, color='darkgreen', label='KDE')
    
#     ax3.set_xlabel('Runtime (seconds)', fontsize=12)
#     ax3.set_ylabel('Density', fontsize=12)
#     ax3.set_title('Runtime Probability Density (KDE)', fontsize=14, fontweight='bold')
#     ax3.grid(True, alpha=0.3, linestyle='--')
#     ax3.legend()
    
#     plt.tight_layout()
#     kde_path = os.path.join(output_dir, "runtime_distribution_kde.png")
#     plt.savefig(kde_path, dpi=150, bbox_inches='tight')
#     plt.close()
#     print(f"Saved: {kde_path}")
    
#     # 4. 组合图：直方图 + KDE
#     print("Creating combined histogram + KDE plot...")
#     fig4, ax4 = plt.subplots(figsize=(12, 8))
    
#     # 直方图
#     ax4.hist(values_filtered, bins=100, edgecolor='black', alpha=0.5, 
#              color='lightblue', density=True, label='Histogram')
    
#     # KDE曲线
#     kde = stats.gaussian_kde(values_filtered)
#     x_range = np.linspace(0, np.max(values_filtered), 1000)
#     ax4.plot(x_range, kde(x_range), linewidth=2.5, color='darkred', label='KDE')
    
#     ax4.set_xlabel('Runtime (seconds)', fontsize=12)
#     ax4.set_ylabel('Density', fontsize=12)
#     ax4.set_title('Runtime Distribution: Histogram + KDE', fontsize=14, fontweight='bold')
#     ax4.grid(True, alpha=0.3, linestyle='--')
#     ax4.legend()
    
#     plt.tight_layout()
#     combined_path = os.path.join(output_dir, "runtime_distribution_combined.png")
#     plt.savefig(combined_path, dpi=150, bbox_inches='tight')
#     plt.close()
#     print(f"Saved: {combined_path}")
    
#     # 5. 箱线图和小提琴图
#     print("Creating boxplot and violin plot...")
#     fig5, axes = plt.subplots(1, 2, figsize=(16, 8))
    
#     # 箱线图
#     axes[0].boxplot(values, vert=False, showfliers=False)
#     axes[0].set_xlabel('Runtime (seconds)', fontsize=12)
#     axes[0].set_title('Runtime Boxplot (No Outliers)', fontsize=14, fontweight='bold')
#     axes[0].grid(True, alpha=0.3, linestyle='--')
    
#     # 小提琴图（对数据取log以改善可视化）
#     log_vals = np.log10(values + 1)
#     violin_parts = axes[1].violinplot(log_vals, vert=False, showmeans=True, showmedians=True)
    
#     # 设置小提琴图颜色
#     for pc in violin_parts['bodies']:
#         pc.set_facecolor('lightgreen')
#         pc.set_alpha(0.7)
    
#     axes[1].set_xlabel('log10(Runtime + 1) (seconds)', fontsize=12)
#     axes[1].set_title('Runtime Violin Plot (Log Scale)', fontsize=14, fontweight='bold')
#     axes[1].grid(True, alpha=0.3, linestyle='--')
    
#     plt.tight_layout()
#     box_violin_path = os.path.join(output_dir, "runtime_distribution_box_violin.png")
#     plt.savefig(box_violin_path, dpi=150, bbox_inches='tight')
#     plt.close()
#     print(f"Saved: {box_violin_path}")
    
#     # 6. 分位数-分位数图 (Q-Q Plot)
#     print("Creating Q-Q plot...")
#     fig6, ax6 = plt.subplots(figsize=(10, 8))
    
#     # 对数据取log以改善Q-Q图
#     log_values = np.log10(values + 1)
#     stats.probplot(log_values, dist="norm", plot=ax6)
    
#     ax6.set_xlabel('Theoretical Quantiles', fontsize=12)
#     ax6.set_ylabel('Sample Quantiles (log10(Runtime+1))', fontsize=12)
#     ax6.set_title('Q-Q Plot of Runtime (Log Transform)', fontsize=14, fontweight='bold')
#     ax6.grid(True, alpha=0.3, linestyle='--')
    
#     plt.tight_layout()
#     qq_path = os.path.join(output_dir, "runtime_distribution_qqplot.png")
#     plt.savefig(qq_path, dpi=150, bbox_inches='tight')
#     plt.close()
#     print(f"Saved: {qq_path}")
    
#     # 7. 多子图综合分布图
#     print("Creating comprehensive multi-plot...")
#     fig7, axes = plt.subplots(2, 2, figsize=(16, 12))
#     fig7.suptitle('Comprehensive Runtime Distribution Analysis', fontsize=16, fontweight='bold')
    
#     # 子图1: 直方图（线性）
#     axes[0, 0].hist(values_filtered, bins=80, edgecolor='black', alpha=0.7, color='skyblue', density=True)
#     axes[0, 0].set_xlabel('Runtime (seconds)', fontsize=10)
#     axes[0, 0].set_ylabel('Density', fontsize=10)
#     axes[0, 0].set_title('Linear Histogram', fontsize=12)
#     axes[0, 0].grid(True, alpha=0.3)
    
#     # 子图2: 直方图（对数）
#     axes[0, 1].hist(log_values, bins=80, edgecolor='black', alpha=0.7, color='lightcoral', density=True)
#     axes[0, 1].set_xlabel('log10(Runtime+1)', fontsize=10)
#     axes[0, 1].set_ylabel('Density', fontsize=10)
#     axes[0, 1].set_title('Log Histogram', fontsize=12)
#     axes[0, 1].grid(True, alpha=0.3)
    
#     # 子图3: 箱线图
#     axes[1, 0].boxplot(values, vert=False, showfliers=False)
#     axes[1, 0].set_xlabel('Runtime (seconds)', fontsize=10)
#     axes[1, 0].set_title('Boxplot', fontsize=12)
#     axes[1, 0].grid(True, alpha=0.3)
    
#     # 子图4: 小提琴图
#     violin_parts = axes[1, 1].violinplot(log_values, vert=False, showmeans=True, showmedians=True)
#     for pc in violin_parts['bodies']:
#         pc.set_facecolor('lightgreen')
#         pc.set_alpha(0.7)
#     axes[1, 1].set_xlabel('log10(Runtime+1)', fontsize=10)
#     axes[1, 1].set_title('Violin Plot', fontsize=12)
#     axes[1, 1].grid(True, alpha=0.3)
    
#     plt.tight_layout(rect=[0, 0, 1, 0.96])  # 为总标题留空间
#     comprehensive_path = os.path.join(output_dir, "runtime_distribution_comprehensive.png")
#     plt.savefig(comprehensive_path, dpi=150, bbox_inches='tight')
#     plt.close()
#     print(f"Saved: {comprehensive_path}")
    
#     return [
#         hist_path, log_hist_path, kde_path, combined_path,
#         box_violin_path, qq_path, comprehensive_path
#     ]

# def analyze_distribution(values):
#     """分析数据分布特征"""
#     print("\n" + "="*60)
#     print("DISTRIBUTION ANALYSIS")
#     print("="*60)
    
#     # 基本统计
#     print(f"Sample size: {len(values):,}")
#     print(f"Mean: {np.mean(values):.2f} seconds")
#     print(f"Median: {np.median(values):.2f} seconds")
#     print(f"Std deviation: {np.std(values):.2f} seconds")
#     print(f"Min: {np.min(values):.2f} seconds")
#     print(f"Max: {np.max(values):.2f} seconds")
    
#     # 分位数
#     percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99, 99.9]
#     pct_values = np.percentile(values, percentiles)
    
#     print("\nPercentiles:")
#     for p, v in zip(percentiles, pct_values):
#         if p < 50:
#             time_str = f"{v:.1f}s ({v/60:.1f}min)"
#         elif p < 90:
#             time_str = f"{v:.1f}s ({v/60:.1f}min, {v/3600:.1f}hrs)"
#         else:
#             time_str = f"{v:.1f}s ({v/3600:.1f}hrs, {v/86400:.1f}days)"
#         print(f"  P{p:4.1f}: {time_str}")
    
#     # 分布特征
#     print("\nDistribution Characteristics:")
#     skewness = stats.skew(values)
#     kurtosis = stats.kurtosis(values)
#     print(f"  Skewness: {skewness:.3f}")
#     print(f"  Kurtosis: {kurtosis:.3f}")
    
#     if skewness > 1:
#         print("  → Highly right-skewed (long right tail)")
#     elif skewness > 0.5:
#         print("  → Moderately right-skewed")
#     elif abs(skewness) <= 0.5:
#         print("  → Approximately symmetric")
    
#     if kurtosis > 3:
#         print("  → Leptokurtic (heavy-tailed)")
#     elif kurtosis < 3:
#         print("  → Platykurtic (light-tailed)")
#     else:
#         print("  → Mesokurtic (normal-like tails)")
    
#     # 常见时间段占比
#     time_ranges = [
#         (0, 60, "0-1 minute"),
#         (60, 300, "1-5 minutes"),
#         (300, 3600, "5-60 minutes"),
#         (3600, 86400, "1-24 hours"),
#         (86400, 604800, "1-7 days"),
#         (604800, float('inf'), ">7 days")
#     ]
    
#     print("\nTime Range Distribution:")
#     total = len(values)
#     for low, high, label in time_ranges:
#         if high == float('inf'):
#             count = np.sum(values >= low)
#         else:
#             count = np.sum((values >= low) & (values < high))
#         percentage = 100 * count / total
#         print(f"  {label:15s}: {count:9,d} ({percentage:6.2f}%)")
    
#     return {
#         'n_samples': len(values),
#         'mean': np.mean(values),
#         'median': np.median(values),
#         'std': np.std(values),
#         'skewness': skewness,
#         'kurtosis': kurtosis,
#         'percentiles': dict(zip(percentiles, pct_values))
#     }

# def main():
#     parser = argparse.ArgumentParser(description="Generate runtime distribution plots")
#     parser.add_argument("--data", type=str, default="data/eagle_data.parquet", 
#                        help="Data path")
#     parser.add_argument("--use-sacct-mapping", action="store_true", 
#                        help="Use sacct mapping (default)")
#     parser.add_argument("--no-sacct-mapping", action="store_false", 
#                        dest="use_sacct_mapping", help="Don't use sacct mapping")
#     parser.set_defaults(use_sacct_mapping=True)
#     parser.add_argument("--max-rows", type=int, default=None, 
#                        help="Maximum rows to load")
#     parser.add_argument("--output-dir", type=str, default="./distribution_plots", 
#                        help="Output directory")
#     parser.add_argument("--max-points", type=int, default=50000,
#                        help="Maximum points for KDE plot (for performance)")
#     args = parser.parse_args()

#     os.makedirs(args.output_dir, exist_ok=True)
    
#     # 设置绘图样式
#     setup_plot_style()
    
#     print("Loading data...")
#     runtime = load_runtime_series(
#         args.data,
#         use_sacct_mapping=args.use_sacct_mapping,
#         max_rows=args.max_rows,
#     )
#     print(f"Raw runtime samples: {len(runtime):,}")
    
#     # 过滤无效值
#     runtime = runtime.replace([np.inf, -np.inf], np.nan).dropna()
#     runtime = runtime[runtime >= 0]
    
#     if len(runtime) == 0:
#         print("No valid runtime data, exiting.")
#         return
    
#     print(f"Valid runtime samples: {len(runtime):,}")
    
#     # 分析分布
#     stats_info = analyze_distribution(runtime.values)
    
#     # 生成分布图
#     print("\n" + "="*60)
#     print("GENERATING DISTRIBUTION PLOTS")
#     print("="*60)
    
#     try:
#         plot_paths = create_distribution_plots(runtime.values, args.output_dir, args.max_points)
        
#         print("\n" + "="*60)
#         print("PLOT SUMMARY")
#         print("="*60)
#         for i, path in enumerate(plot_paths, 1):
#             print(f"{i:2d}. {os.path.basename(path)}")
        
#         print("\nAll distribution plots saved to:", args.output_dir)
        
#     except Exception as e:
#         print(f"Error generating plots: {e}")
#         import traceback
#         traceback.print_exc()
    
#     # 保存统计信息
#     stats_path = os.path.join(args.output_dir, "distribution_statistics.txt")
#     with open(stats_path, 'w') as f:
#         f.write("="*60 + "\n")
#         f.write("RUNTIME DISTRIBUTION STATISTICS\n")
#         f.write("="*60 + "\n\n")
        
#         f.write(f"Data Source: {args.data}\n")
#         f.write(f"Sample Size: {stats_info['n_samples']:,}\n\n")
        
#         f.write("Basic Statistics:\n")
#         f.write(f"  Mean: {stats_info['mean']:.2f} seconds\n")
#         f.write(f"  Median: {stats_info['median']:.2f} seconds\n")
#         f.write(f"  Std Deviation: {stats_info['std']:.2f} seconds\n")
#         f.write(f"  Skewness: {stats_info['skewness']:.3f}\n")
#         f.write(f"  Kurtosis: {stats_info['kurtosis']:.3f}\n\n")
        
#         f.write("Percentiles:\n")
#         for p, v in stats_info['percentiles'].items():
#             if p < 50:
#                 time_str = f"{v:.1f}s"
#             elif p < 90:
#                 time_str = f"{v:.1f}s ({v/60:.1f}min)"
#             else:
#                 time_str = f"{v:.1f}s ({v/3600:.1f}hrs)"
#             f.write(f"  P{p:4.1f}: {time_str}\n")
    
#     print(f"\nStatistics saved to: {stats_path}")
#     print("\nAnalysis complete!")

# if __name__ == "__main__":
#     main()