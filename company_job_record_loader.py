"""
Loader for company `job_record.csv` parsed from job_record.txt.

This is a *direct* loader for the company's own sacct-like export, without going
through the generic Eagle/HPC2N → sacct 映射逻辑。字段含义基于你当前的 job_record.csv：

  JobID, User, Group, Account,
  Partition, QOS, JobName, State,
  ReqCPUS, ReqNodes, ReqMem, TimelimitR,
  Submit, ElapsedRaw, Timelimit, Elapsed

目标：在不改变你已有算法设计（log1p / 两阶段 / ORA / RAG 等）的前提下，
为公司真实数据提供一个更直观的 `--data-type company` 入口。
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import pandas as pd

from company_sacct_loader import _parse_mem_to_mb


class CompanyJobRecordLoader:
    """专门针对公司 job_record.csv 的数据加载与特征构造。"""

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        self.df: Optional[pd.DataFrame] = None

    def load(
        self,
        max_rows: Optional[int] = None,
        filter_completed: bool = True,
    ) -> pd.DataFrame:
        """
        加载 job_record.csv 并做基础清洗：
          - 只保留 State == COMPLETED（默认，可关闭）
          - 丢弃 ElapsedRaw <= 0 或缺失的记录
          - 解析数值字段：ReqCPUS / ReqNodes / TimelimitR / ElapsedRaw / ReqMemMB
        """
        df = pd.read_csv(self.csv_path, nrows=max_rows)

        # 仅保留完成的作业（训练回归模型）
        if filter_completed and "State" in df.columns:
            before = len(df)
            df = df[df["State"] == "COMPLETED"].copy()
            removed = before - len(df)
            print(f"[company] 仅保留 COMPLETED 作业: 移除 {removed}, 剩余 {len(df)}")

        # 解析数值字段
        df["ReqCPUS"] = pd.to_numeric(df.get("ReqCPUS"), errors="coerce")
        df["ReqNodes"] = pd.to_numeric(df.get("ReqNodes"), errors="coerce")
        df["TimelimitR"] = pd.to_numeric(df.get("TimelimitR"), errors="coerce")
        df["ElapsedRaw"] = pd.to_numeric(df.get("ElapsedRaw"), errors="coerce")

        # 解析内存到 MB
        df["ReqMemMB"] = df.get("ReqMem").apply(_parse_mem_to_mb)

        # 仅保留有有效运行时长的记录
        before = len(df)
        df = df[df["ElapsedRaw"].fillna(0) > 0].copy()
        removed = before - len(df)
        if removed:
            print(f"[company] 过滤 ElapsedRaw<=0 或缺失: 移除 {removed}, 剩余 {len(df)}")

        self.df = df
        return df

    def get_features_and_target(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        构造用于单阶段回归模型的特征和目标。

        内部复用两阶段版本的特征构造逻辑，只是丢弃分类标签。
        """
        X, _, y_reg = self.build_features_and_targets()
        return X, y_reg

    def build_features_and_targets(
        self,
    ) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        """
        为两阶段模型构造：
          - X: 特征
          - y_class: 阶段1 标签（基于 ElapsedRaw / TimelimitR 比例）
          - y_reg: 阶段2 回归目标 = ElapsedRaw

        分类规则与 CompanySacctLikeLoader 保持一致：
          - ratio = ElapsedRaw / TimelimitR
          - 0: very short (< 5%)
          - 1: normal (默认 + 50%~90%)
          - 2: overtime risk (> 95%)
        """
        if self.df is None:
            raise ValueError("请先调用 load() 再获取特征。")

        df = self.df.copy()

        # 按提交时间排序，避免历史特征泄漏，并保证 X / y 对齐
        submit_ts = pd.to_datetime(df.get("Submit"), errors="coerce")
        df["_submit_sort"] = submit_ts.fillna(pd.Timestamp(0))
        df = df.sort_values("_submit_sort")

        # 回归目标
        y_reg = df["ElapsedRaw"].astype(float)

        # 静态特征
        X = pd.DataFrame()
        X["req_cpus"] = df["ReqCPUS"].astype(float)
        X["req_nodes"] = df["ReqNodes"].astype(float)
        X["req_mem_mb"] = df["ReqMemMB"].astype(float)
        X["timelimit_raw"] = df["TimelimitR"].astype(float)

        # 类别特征（保持字符串形式，交给 FeatureEngineer 编码）
        X["user"] = df.get("User").fillna("unknown").astype(str)
        X["group"] = df.get("Group").fillna("unknown").astype(str)
        X["account"] = df.get("Account").fillna("unknown").astype(str)
        X["partition"] = df.get("Partition").fillna("unknown").astype(str)
        X["qos"] = df.get("QOS").fillna("unknown").astype(str)
        X["job_name"] = df.get("JobName").fillna("unknown").astype(str)

        # 提交时间特征（基于排序后的 df）
        submit_ts_sorted = pd.to_datetime(df.get("Submit"), errors="coerce")
        X["submit_hour"] = submit_ts_sorted.dt.hour.fillna(0).astype(int)
        X["submit_dow"] = submit_ts_sorted.dt.dayofweek.fillna(0).astype(int)
        X["is_weekend"] = (X["submit_dow"] >= 5).astype(int)

        # 简单用户历史特征：过去 N 个作业的平均 ElapsedRaw
        grp = df.groupby(df.get("User").fillna("unknown").astype(str))["ElapsedRaw"]
        rolling_mean = grp.apply(
            lambda s: s.shift(1).rolling(10, min_periods=1).mean()
        )
        X["user_last10_mean_elapsed"] = rolling_mean.values

        # 分类标签：基于 ratio = elapsed / timelimit
        tl = df["TimelimitR"].astype(float)
        ratio = y_reg / tl.replace({0: np.nan})
        ratio = ratio.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        y_class = pd.Series(
            np.ones(len(df), dtype=int),
            index=df.index,
        )
        y_class[ratio < 0.05] = 0
        y_class[(ratio >= 0.50) & (ratio <= 0.90)] = 1
        y_class[ratio > 0.95] = 2

        return X, y_class, y_reg


