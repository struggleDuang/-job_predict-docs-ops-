"""
Company sacct-like dataset loader and feature builder.

Goal:
- Use a single "sacct-like" schema for training/feature selection that matches
  the fields you can get from `sacct` in production.
- Support:
  1) Company export (pipe-delimited) like `job_history.csv`
  2) Eagle SLURM research dataset (eagle_data.parquet / .csv.bz2)
  3) HPC2N SWF dataset (HPC2N-2002-2.2-cln.swf)
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Optional, Tuple

import numpy as np
import pandas as pd

from data_loader import SWFDataLoader


def _parse_mem_to_mb(x) -> float:
    """Parse ReqMem like '30M', '2G', '1024K' to MB. Return NaN if unknown."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return np.nan
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none"}:
        return np.nan
    # strip Slurm suffixes like 'Mc' / 'Gn' if ever appears
    s = s.replace("c", "").replace("n", "")
    s_up = s.upper()
    try:
        if s_up.endswith("G"):
            return float(s_up[:-1]) * 1024.0
        if s_up.endswith("M"):
            return float(s_up[:-1])
        if s_up.endswith("K"):
            return float(s_up[:-1]) / 1024.0
        # assume MB if plain number
        return float(s_up)
    except Exception:
        return np.nan


def _to_unix_seconds(ts) -> float:
    """Parse timestamp string/datetime to unix seconds. Return 0 on failure."""
    if ts is None or (isinstance(ts, float) and np.isnan(ts)):
        return 0.0
    if isinstance(ts, (np.datetime64, pd.Timestamp)):
        return float(pd.Timestamp(ts).timestamp())
    if isinstance(ts, datetime):
        return float(ts.timestamp())
    s = str(ts).strip()
    if s == "" or s.lower() in {"nan", "none"}:
        return 0.0
    try:
        # ISO 8601 works with fromisoformat, but pandas is more forgiving
        return float(pd.to_datetime(s).timestamp())
    except Exception:
        return 0.0


@dataclass
class SacctLikeConfig:
    last_n_user_jobs: int = 10
    filter_state: bool = True
    keep_states: Tuple[str, ...] = ("COMPLETED",)


class CompanySacctLikeLoader:
    """
    Loader for company-style `sacct` exports (pipe-delimited) and utilities to
    build static + dynamic features.
    """

    def __init__(self, csv_path: str, config: Optional[SacctLikeConfig] = None):
        self.csv_path = csv_path
        self.config = config or SacctLikeConfig()
        self.df: Optional[pd.DataFrame] = None

    def load(self) -> pd.DataFrame:
        df = pd.read_csv(self.csv_path, sep="|", engine="python")
        # drop trailing empty column from the ending '|'
        df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")], errors="ignore")

        if self.config.filter_state and "State" in df.columns:
            df = df[df["State"].isin(self.config.keep_states)].copy()

        # Basic cleanup / types
        df["ReqCPUS"] = pd.to_numeric(df.get("ReqCPUS"), errors="coerce").fillna(1).astype(int)
        df["ReqNodes"] = pd.to_numeric(df.get("ReqNodes"), errors="coerce").fillna(1).astype(int)
        df["TimelimitRaw"] = pd.to_numeric(df.get("TimelimitRaw"), errors="coerce")
        df["ElapsedRaw"] = pd.to_numeric(df.get("ElapsedRaw"), errors="coerce")
        df["ReqMemMB"] = df.get("ReqMem").apply(_parse_mem_to_mb) if "ReqMem" in df.columns else np.nan
        df["SubmitUnix"] = df.get("Submit").apply(_to_unix_seconds) if "Submit" in df.columns else 0.0

        # keep only valid runtime labels
        df = df[df["ElapsedRaw"].fillna(0) > 0].copy()

        self.df = df
        return df

    def build_features_and_targets(self) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
        """
        Returns:
          X: features for both stages
          y_class: stage-1 label (0/1/2) based on elapsed/timelimit ratio
          y_reg: stage-2 target (ElapsedRaw seconds)
        """
        if self.df is None:
            raise ValueError("call load() first")
        df = self.df.copy()

        # ----- static features (submit-time available) -----
        X = pd.DataFrame()
        X["req_cpus"] = df["ReqCPUS"].astype(float)
        X["req_nodes"] = df["ReqNodes"].astype(float)
        X["req_mem_mb"] = df["ReqMemMB"].astype(float)
        X["timelimit_raw"] = df["TimelimitRaw"].astype(float)

        # categorical ids as strings (FeatureEngineer will label-encode)
        X["user_id"] = df.get("User").fillna("unknown").astype(str)
        X["group_id"] = df.get("Group").fillna("unknown").astype(str)
        X["account_id"] = df.get("Account").fillna("unknown").astype(str)
        X["partition_id"] = df.get("Partition").fillna("unknown").astype(str)
        X["qos_id"] = df.get("QOS").fillna("unknown").astype(str) if "QOS" in df.columns else "unknown"
        X["job_name"] = df.get("JobName").fillna("unknown").astype(str)

        # submit time features
        submit_ts = pd.to_datetime(df.get("Submit"), errors="coerce")
        X["submit_hour"] = submit_ts.dt.hour.fillna(0).astype(int)
        X["submit_dow"] = submit_ts.dt.dayofweek.fillna(0).astype(int)
        X["is_weekend"] = (X["submit_dow"] >= 5).astype(int)

        # ----- dynamic features (history-based, available only if you have past jobs) -----
        # user_last10_mean_elapsed: mean ElapsedRaw of previous N jobs for the same user
        # IMPORTANT: sort by submit time to avoid leakage.
        df["_submit_sort"] = submit_ts.fillna(pd.Timestamp(0))
        df = df.sort_values("_submit_sort")
        grp = df.groupby(df.get("User").fillna("unknown").astype(str))["ElapsedRaw"]
        rolling_mean = grp.apply(lambda s: s.shift(1).rolling(self.config.last_n_user_jobs, min_periods=1).mean())
        X = X.loc[df.index]  # align after sorting
        X["user_last10_mean_elapsed"] = rolling_mean.values

        # ----- targets -----
        y_reg = df["ElapsedRaw"].astype(float)
        # stage-1 label based on ratio elapsed/timelimit
        tl = df["TimelimitRaw"].astype(float)
        ratio = y_reg / tl.replace({0: np.nan})
        ratio = ratio.replace([np.inf, -np.inf], np.nan).fillna(0.0)

        # Your suggested bins (slightly adjusted to be consistent & monotonic):
        # 0: very short (<5%)
        # 1: normal (50%~90%)
        # 2: overtime risk (>95%)
        # everything else -> 1 (normal) by default
        y_class = pd.Series(np.ones(len(df), dtype=int), index=df.index)
        y_class[ratio < 0.05] = 0
        y_class[(ratio >= 0.50) & (ratio <= 0.90)] = 1
        y_class[ratio > 0.95] = 2

        return X, y_class, y_reg


def eagle_to_sacct_like(parquet_path: str, max_rows: Optional[int] = None) -> pd.DataFrame:
    """
    Convert Eagle SLURM dataset to sacct-like columns.
    Output columns align with company export where possible.
    支持 .parquet / .csv.bz2 / .csv；数据处理阶段会过滤掉 runtime<=0 及缺失。
    """
    if parquet_path.endswith(".parquet"):
        df = pd.read_parquet(parquet_path)
    elif parquet_path.endswith(".csv.bz2"):
        df = pd.read_csv(parquet_path, compression="bz2")
    elif parquet_path.endswith(".csv"):
        df = pd.read_csv(parquet_path)
    else:
        raise ValueError(f"Eagle 数据格式不支持，请使用 .parquet / .csv.bz2 / .csv: {parquet_path}")
    if max_rows is not None:
        df = df.head(max_rows)

    # 打印列映射关系
    print("\n[Eagle → sacct-like] 列映射关系：")
    mappings = [
        ("user", "User"),
        ("account", "Account"),
        ("processors_req", "ReqCPUS"),
        ("mem_req", "ReqMem"),
        ("nodes_req", "ReqNodes"),
        ("partition", "Partition"),
        ("qos", "QOS"),
        ("wallclock_req", "TimelimitRaw"),
        ("submit_time", "Submit"),
        ("run_time", "ElapsedRaw"),
        ("name", "JobName"),
        ("state", "State"),
    ]
    for src, dst in mappings:
        exists = src in df.columns
        print(f"  {src:20s} → {dst:15s} {'✓' if exists else '✗ (缺失，填充 NaN/unknown)'}")
    print(f"  {'(derived)':20s} → {'ReqMemMB':15s} ✓ (从 mem_req 派生)")
    print(f"  {'(missing)':20s} → {'Group':15s} ✗ (Eagle 无此字段，填充 NaN)")

    out = pd.DataFrame()
    out["User"] = df.get("user")
    out["Group"] = np.nan
    out["Account"] = df.get("account")
    out["ReqCPUS"] = df.get("processors_req")
    out["ReqMem"] = df.get("mem_req")  # numeric; treated as MB later if needed
    out["ReqNodes"] = df.get("nodes_req")
    out["Partition"] = df.get("partition")
    out["QOS"] = df.get("qos")
    out["TimelimitRaw"] = df.get("wallclock_req")
    out["Submit"] = df.get("submit_time")
    out["ElapsedRaw"] = pd.to_numeric(df.get("run_time"), errors="coerce")
    out["JobName"] = df.get("name")
    out["State"] = df.get("state")
    # 创建ReqMemMB列（如果mem_req已经是MB，直接使用；否则假设是GB）
    mem_req = df.get("mem_req")
    if mem_req is not None:
        # 如果值很小（<1000），假设是MB；否则假设是GB
        out["ReqMemMB"] = np.where(mem_req < 1000, mem_req, mem_req / 1024.0)
    else:
        out["ReqMemMB"] = np.nan
    # 数据处理阶段：过滤 runtime<=0 及缺失，再参与训练/测试
    before = len(out)
    out["ElapsedRaw"] = pd.to_numeric(out["ElapsedRaw"], errors="coerce")
    out = out[(out["ElapsedRaw"].notna()) & (out["ElapsedRaw"] > 0)].copy()
    n_removed = before - len(out)
    if n_removed:
        print(f"[数据处理] 已过滤 runtime<=0 或缺失: 移除 {n_removed} 条，保留 {len(out)} 条")
    return out


def hpc2n_to_sacct_like(swf_path: str, max_rows: Optional[int] = None) -> pd.DataFrame:
    """
    Convert HPC2N SWF dataset to sacct-like columns (best-effort).
    Note: SWF doesn't have Account/QOS/ReqNodes; we fill unknown/NaN.
    """
    loader = SWFDataLoader(swf_path)
    df = loader.load(max_rows=max_rows)
    
    # 打印列映射关系
    print("\n[HPC2N SWF → sacct-like] 列映射关系：")
    mappings = [
        ("user_id", "User"),
        ("group_id", "Group"),
        ("requested_processors", "ReqCPUS"),
        ("requested_memory", "ReqMem"),
        ("partition_id", "Partition"),
        ("queue_id", "QOS"),
        ("requested_time", "TimelimitRaw"),
        ("submit_time", "Submit"),
        ("run_time", "ElapsedRaw"),
        ("executable_id", "JobName"),
    ]
    for src, dst in mappings:
        exists = src in df.columns
        print(f"  {src:20s} → {dst:15s} {'✓' if exists else '✗ (缺失)'}")
    print(f"  {'(derived)':20s} → {'ReqMemMB':15s} ✓ (从 requested_memory KB → MB)")
    print(f"  {'(missing)':20s} → {'Account':15s} ✗ (SWF 无此字段，填充 'unknown')")
    print(f"  {'(missing)':20s} → {'ReqNodes':15s} ✗ (SWF 无此字段，填充 NaN)")
    print(f"  {'(fixed)':20s} → {'State':15s} ✓ (固定为 'COMPLETED')")
    
    out = pd.DataFrame()
    out["User"] = df.get("user_id").astype("Int64").astype(str)
    out["Group"] = df.get("group_id").astype("Int64").astype(str)
    out["Account"] = "unknown"
    out["ReqCPUS"] = df.get("requested_processors")
    out["ReqMem"] = df.get("requested_memory")
    out["ReqNodes"] = np.nan
    out["Partition"] = df.get("partition_id").astype("Int64").astype(str)
    out["QOS"] = df.get("queue_id").astype("Int64").astype(str)
    out["TimelimitRaw"] = df.get("requested_time")
    out["Submit"] = df.get("submit_time")
    out["ElapsedRaw"] = pd.to_numeric(df.get("run_time"), errors="coerce")
    out["JobName"] = df.get("executable_id").astype("Int64").astype(str)
    out["State"] = "COMPLETED"
    # 创建ReqMemMB列（SWF中requested_memory通常是KB，转换为MB）
    mem_kb = df.get("requested_memory")
    if mem_kb is not None:
        out["ReqMemMB"] = mem_kb / 1024.0
    else:
        out["ReqMemMB"] = np.nan
    # 与训练管线一致：只保留有效运行时长
    out = out[out["ElapsedRaw"].fillna(0) > 0].copy()
    return out


def job_record_to_sacct_like(csv_path: str, max_rows: Optional[int] = None) -> pd.DataFrame:
    """
    Convert company `job_record.csv` (parsed from job_record.txt) to sacct-like columns.

    Expected input columns (all as strings from prepare_job_data.py):
      JobID, User, Group, Account,
      Partition, QOS, JobName, State,
      ReqCPUS, ReqNodes, ReqMem, TimelimitR,
      Submit, ElapsedRaw, Timelimit, Elapsed

    We standardize to the same schema used elsewhere:
      User, Group, Account,
      ReqCPUS, ReqMem, ReqNodes,
      Partition, QOS,
      TimelimitRaw, Submit, ElapsedRaw,
      JobName, State,
      ReqMemMB (derived from ReqMem)
    """
    df = pd.read_csv(csv_path)
    if max_rows is not None:
        df = df.head(max_rows)

    # 基本字段：直接对齐到 sacct-like 列名；数值类用 to_numeric 处理字符串
    out = pd.DataFrame()
    out["User"] = df.get("User")
    out["Group"] = df.get("Group")
    out["Account"] = df.get("Account")

    out["ReqCPUS"] = pd.to_numeric(df.get("ReqCPUS"), errors="coerce")
    out["ReqNodes"] = pd.to_numeric(df.get("ReqNodes"), errors="coerce")
    out["ReqMem"] = df.get("ReqMem")

    out["Partition"] = df.get("Partition")
    out["QOS"] = df.get("QOS")

    # TimelimitR: numeric seconds; rename为 TimelimitRaw 与训练管线统一
    out["TimelimitRaw"] = pd.to_numeric(df.get("TimelimitR"), errors="coerce")
    out["Submit"] = df.get("Submit")
    out["ElapsedRaw"] = pd.to_numeric(df.get("ElapsedRaw"), errors="coerce")

    out["JobName"] = df.get("JobName")
    out["State"] = df.get("State")

    # 统一解析内存到 MB：字符串如 "37000M" / "7G" 等
    out["ReqMemMB"] = out["ReqMem"].apply(_parse_mem_to_mb)

    # 与其他数据源一致：只保留有有效运行时间的记录
    before = len(out)
    out = out[out["ElapsedRaw"].fillna(0) > 0].copy()
    n_removed = before - len(out)
    if n_removed:
        print(f"[job_record_to_sacct_like] 已过滤 ElapsedRaw<=0 或缺失: 移除 {n_removed} 条，保留 {len(out)} 条")

    return out

