# 落地实用评估：按作业规模的绝对误差容忍度、小/中/大作业准确率、高估率、前N条中等作业
import os
import numpy as np
import pandas as pd

# 落地意义的分段绝对误差阈值（秒）：小作业 10s、中作业 10 分钟、大作业 2 小时
DEFAULT_TOLERANCE_SMALL_SEC = 10.0
DEFAULT_TOLERANCE_MEDIUM_SEC = 600.0   # 10 分钟，对应「1 小时真实误差 10 分钟」
DEFAULT_TOLERANCE_LARGE_SEC = 7200.0   # 2 小时，对应「24 小时真实误差 1～2 小时」


def compute_practical_metrics(
    y_true,
    y_pred,
    output_dir,
    rel_error_tolerance_pct=20.0,
    top_n_medium=100,
    tolerance_small_sec=None,
    tolerance_medium_sec=None,
    tolerance_large_sec=None,
):
    """
    小作业: 真实 < 1 分钟；中作业: 1 分钟 ~ 1 小时；大作业: >= 1 小时
    准确率（落地）: 各段用绝对误差阈值 —— 小作业 10s、中作业 10 分钟、大作业 2 小时
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    abs_err = np.abs(y_true - y_pred)
    rel_err = abs_err / (y_true + 1.0) * 100.0

    tol_s = tolerance_small_sec if tolerance_small_sec is not None else DEFAULT_TOLERANCE_SMALL_SEC
    tol_m = tolerance_medium_sec if tolerance_medium_sec is not None else DEFAULT_TOLERANCE_MEDIUM_SEC
    tol_l = tolerance_large_sec if tolerance_large_sec is not None else DEFAULT_TOLERANCE_LARGE_SEC

    mask_small = y_true < 60
    mask_medium = (y_true >= 60) & (y_true < 3600)
    mask_large = y_true >= 3600

    # 各段「正确」：绝对误差在阈值内
    correct_small = mask_small & (abs_err <= tol_s)
    correct_medium = mask_medium & (abs_err <= tol_m)
    correct_large = mask_large & (abs_err <= tol_l)
    correct_any = correct_small | correct_medium | correct_large
    acc_all = np.mean(correct_any) * 100.0

    def _tol_desc(sec):
        if sec < 60:
            return "%.0fs" % sec
        if sec < 3600:
            return "%.0f分钟" % (sec / 60)
        return "%.1f小时" % (sec / 3600)

    buckets = [
        ("small", "小作业(真实<1分钟)", mask_small, tol_s, _tol_desc(tol_s)),
        ("medium", "中作业(1分钟~1小时)", mask_medium, tol_m, _tol_desc(tol_m)),
        ("large", "大作业(>=1小时)", mask_large, tol_l, _tol_desc(tol_l)),
    ]

    lines = [
        "========== 落地实用评估（分段绝对误差） ==========",
        "阈值: 小作业 |误差|<=%s, 中作业 |误差|<=%s, 大作业 |误差|<=%s" % (_tol_desc(tol_s), _tol_desc(tol_m), _tol_desc(tol_l)),
        "",
    ]
    lines.append("整体准确率(上述分段阈值内): %.2f%%" % acc_all)

    over = y_pred >= y_true
    over_rate = np.mean(over) * 100.0
    valid = y_true > 1.0
    ratio = float(np.mean(y_pred[valid] / y_true[valid])) if np.any(valid) else float("nan")
    lines.append("高估率(预测>=真实): %.2f%%" % over_rate)
    lines.append("平均比值(预测/真实, 真实>1秒): %.4f  (>1 表示整体略高估)" % ratio)
    lines.append("")

    # 额外：全局绝对误差阈值统计（不分小/中/大），方便向领导汇报：
    #  - |误差| <= 10分钟 (600s)
    #  - |误差| <= 20分钟 (1200s)
    #  - |误差| <= 30分钟 (1800s)
    global_thresholds = [
        (600.0, "10分钟"),
        (1200.0, "20分钟"),
        (1800.0, "30分钟"),
        (3600.0, "1小时"),
        (7200.0, "2小时"),
    ]
    lines.append("全体作业在统一绝对误差阈值下的占比：")
    for sec, label in global_thresholds:
        frac = float(np.mean(abs_err <= sec) * 100.0)
        lines.append("  |误差| <= %-6s: 占全部作业的 %.2f%%" % (label, frac))
    lines.append("")

    for _key, label, mask, tol_sec, tol_desc in buckets:
        n = int(np.sum(mask))
        if n == 0:
            lines.append("%s: 样本数=0" % label)
            continue
        correct_b = mask & (abs_err <= tol_sec)
        acc = float(np.sum(correct_b)) / n * 100.0
        mae_b = float(np.mean(np.abs(y_true[mask] - y_pred[mask])))
        lines.append("%s: 样本数=%d, 准确率(|误差|<=%s)=%.2f%%, MAE(秒)=%.2f" % (label, n, tol_desc, acc, mae_b))

    medium_mask = (y_true >= 60) & (y_true < 3600)
    medium_idx = np.where(medium_mask)[0]
    if len(medium_idx) > 0:
        order = np.argsort(y_true[medium_idx])
        take = min(top_n_medium, len(order))
        idx_take = medium_idx[order[:take]]
        rows = []
        for i in idx_take:
            rows.append({
                "true_runtime_sec": float(y_true[i]),
                "pred_runtime_sec": float(max(0, y_pred[i])),
                "error_sec": float(y_pred[i] - y_true[i]),
                "rel_error_pct": float(rel_err[i]),
            })
        top100_path = os.path.join(output_dir, "evaluation_top100_medium_jobs.csv")
        pd.DataFrame(rows).to_csv(top100_path, index=False)
        lines.append("")
        lines.append("前 %d 条中等作业已写入: %s" % (take, top100_path))

    practical_path = os.path.join(output_dir, "evaluation_practical.txt")
    with open(practical_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n" + "\n".join(lines))
    print("\n落地实用指标已保存到: %s" % practical_path)
