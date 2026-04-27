"""
预测接口模块
支持从sacct数据格式进行预测
"""

import pandas as pd
import numpy as np
from typing import Dict, Optional, Union
import joblib
import os
from feature_engineering import FeatureEngineer
from models import JobRuntimePredictor
from company_sacct_loader import _parse_mem_to_mb


class JobRuntimePredictionService:
    """作业运行时长预测服务"""
    
    def __init__(self, model_dir: str = './models'):
        """
        初始化预测服务
        
        Args:
            model_dir: 模型文件目录
        """
        self.model_dir = model_dir
        self.predictor = None
        self.feature_engineer = None
        self.target_transform = "none"
        self._load_models()
    
    def _load_models(self):
        """加载模型和特征工程器"""
        # 尝试加载模型（支持多种模型类型）
        model_types = ['xgboost', 'lightgbm', 'mlp']
        for model_type in model_types:
            model_path = os.path.join(self.model_dir, f'{model_type}_model.pkl')
            if os.path.exists(model_path):
                self.predictor = JobRuntimePredictor(model_type=model_type)
                self.predictor.load(model_path)
                print(f"已加载模型: {model_type}")
                break
        
        if self.predictor is None:
            raise FileNotFoundError(f"在 {self.model_dir} 中未找到模型文件")
        
        # 加载特征工程器
        feature_engineer_path = os.path.join(self.model_dir, 'feature_engineer.pkl')
        if not os.path.exists(feature_engineer_path):
            raise FileNotFoundError(f"特征工程器文件不存在: {feature_engineer_path}")
        
        self.feature_engineer = FeatureEngineer()
        self.feature_engineer.load(feature_engineer_path)
        print("已加载特征工程器")

        # Load target transform and optional feature selection (e.g. log1p, top_k_features)
        meta_path = os.path.join(self.model_dir, "training_meta.pkl")
        if os.path.exists(meta_path):
            try:
                meta = joblib.load(meta_path)
                tt = (meta.get("target_transform") or "none").lower()
                self.target_transform = tt if tt in {"none", "log1p"} else "none"
                idx = meta.get("feature_indices")
                if idx is not None:
                    self.predictor.feature_indices = np.array(idx)
                self.overestimation_factor = float(meta.get("overestimation_factor", 1.0))
                self.overestimation_offset = float(meta.get("overestimation_offset", 0.0))
            except Exception:
                self.target_transform = "none"
                self.overestimation_factor = 1.0
                self.overestimation_offset = 0.0
        else:
            self.target_transform = "none"
            self.overestimation_factor = getattr(self, "overestimation_factor", 1.0)
            self.overestimation_offset = getattr(self, "overestimation_offset", 0.0)

    def _sacct_like_features(self, sacct_data: Union[Dict, pd.DataFrame]) -> pd.DataFrame:
        """
        将 sacct / sacct-like 数据转换为模型输入特征（对齐 CompanySacctLikeLoader.build_features_and_targets）
        
        期望的特征列（训练时）：
        - 数值：req_cpus, req_nodes, req_mem_mb, timelimit_raw, submit_hour, submit_dow, is_weekend, user_last10_mean_elapsed
        - 类别：user_id, group_id, account_id, partition_id, qos_id, job_name
        
        Args:
            sacct_data: sacct数据（字典或DataFrame）
            
        Returns:
            特征DataFrame
        """
        if isinstance(sacct_data, dict):
            df = pd.DataFrame([sacct_data])
        else:
            df = sacct_data.copy()

        # If caller already provides sacct-like feature columns, keep them.
        sacct_like_cols = {"req_cpus", "req_nodes", "req_mem_mb", "timelimit_raw"}
        if sacct_like_cols.issubset(set(df.columns)):
            X = df.copy()
        else:
            X = pd.DataFrame(index=df.index)
            # numeric
            X["req_cpus"] = pd.to_numeric(df.get("ReqCPUS"), errors="coerce")
            X["req_nodes"] = pd.to_numeric(df.get("ReqNodes"), errors="coerce")
            # ReqMem can be '30M'/'2G' etc -> MB
            if "ReqMemMB" in df.columns:
                X["req_mem_mb"] = pd.to_numeric(df.get("ReqMemMB"), errors="coerce")
            else:
                X["req_mem_mb"] = df.get("ReqMem").apply(_parse_mem_to_mb) if "ReqMem" in df.columns else np.nan
            X["timelimit_raw"] = pd.to_numeric(df.get("TimelimitRaw"), errors="coerce")

            # categoricals (keep as string; FeatureEngineer will encode)
            X["user_id"] = df.get("User").fillna("unknown").astype(str) if "User" in df.columns else df.get("user_id", "unknown").fillna("unknown").astype(str)
            X["group_id"] = df.get("Group").fillna("unknown").astype(str) if "Group" in df.columns else df.get("group_id", "unknown").fillna("unknown").astype(str)
            X["account_id"] = df.get("Account").fillna("unknown").astype(str) if "Account" in df.columns else df.get("account_id", "unknown").fillna("unknown").astype(str)
            X["partition_id"] = df.get("Partition").fillna("unknown").astype(str) if "Partition" in df.columns else df.get("partition_id", "unknown").fillna("unknown").astype(str)
            X["qos_id"] = df.get("QOS").fillna("unknown").astype(str) if "QOS" in df.columns else df.get("qos_id", "unknown").fillna("unknown").astype(str)
            X["job_name"] = df.get("JobName").fillna("unknown").astype(str) if "JobName" in df.columns else df.get("job_name", "unknown").fillna("unknown").astype(str)

            # submit time features
            submit_ts = pd.to_datetime(df.get("Submit"), errors="coerce") if "Submit" in df.columns else pd.to_datetime(df.get("submit_time"), errors="coerce")
            X["submit_hour"] = submit_ts.dt.hour.fillna(0).astype(int)
            X["submit_dow"] = submit_ts.dt.dayofweek.fillna(0).astype(int)
            X["is_weekend"] = (X["submit_dow"] >= 5).astype(int)

            # dynamic feature: if not provided, default to 0 (production should wire user history here)
            X["user_last10_mean_elapsed"] = pd.to_numeric(df.get("user_last10_mean_elapsed"), errors="coerce") if "user_last10_mean_elapsed" in df.columns else 0.0

        # Align to the exact column order used during training to avoid silent feature mis-ordering.
        expected = getattr(self.feature_engineer, "feature_names", None) or list(X.columns)
        X = X.reindex(columns=expected, fill_value=np.nan)
        # Ensure categorical columns are present as string and filled with 'unknown' if the model expects them.
        for col in getattr(self.feature_engineer, "label_encoders", {}).keys():
            if col in X.columns:
                X[col] = X[col].where(~pd.isna(X[col]), "unknown").astype(str)
        return X
    
    def predict(self, sacct_data: Union[Dict, pd.DataFrame]) -> Union[float, np.ndarray]:
        """
        预测作业运行时长
        
        Args:
            sacct_data: sacct格式的数据（字典或DataFrame）
            
        Returns:
            预测的运行时长（秒），如果是DataFrame则返回数组
        """
        # 转换为特征
        features = self._sacct_like_features(sacct_data)
        
        # 特征工程
        X_processed = self.feature_engineer.transform(features)
        
        # 预测
        predictions = self.predictor.predict(X_processed)

        # Inverse target transform if needed
        if (self.target_transform or "none").lower() == "log1p":
            predictions = np.expm1(predictions)
        # 业务安全补丁：Final = (Pred * alpha) + beta
        factor = getattr(self, "overestimation_factor", 1.0)
        offset = getattr(self, "overestimation_offset", 0.0)
        predictions = predictions * factor + offset
        # 确保预测值为正数
        predictions = np.maximum(predictions, 1.0)
        
        if isinstance(sacct_data, dict) or len(predictions) == 1:
            return float(predictions[0])
        return predictions
    
    def predict_batch(self, sacct_data: pd.DataFrame) -> pd.DataFrame:
        """
        批量预测
        
        Args:
            sacct_data: sacct格式的DataFrame
            
        Returns:
            包含预测结果的DataFrame
        """
        predictions = self.predict(sacct_data)
        result = sacct_data.copy()
        result['PredictedRuntime'] = predictions
        result['PredictedRuntimeMinutes'] = predictions / 60
        result['PredictedRuntimeHours'] = predictions / 3600
        return result


def predict_from_sacct_output(sacct_file: str, model_dir: str = './models') -> pd.DataFrame:
    """
    从sacct输出文件预测运行时长
    
    Args:
        sacct_file: sacct输出文件路径（CSV格式）
        model_dir: 模型目录
        
    Returns:
        包含预测结果的DataFrame
    """
    # 读取sacct输出
    df = pd.read_csv(sacct_file)
    
    # 创建预测服务
    service = JobRuntimePredictionService(model_dir)
    
    # 批量预测
    return service.predict_batch(df)


if __name__ == '__main__':
    # 示例用法
    import sys
    
    if len(sys.argv) < 2:
        print("用法: python predictor.py <sacct_csv_file> [model_dir]")
        sys.exit(1)
    
    sacct_file = sys.argv[1]
    model_dir = sys.argv[2] if len(sys.argv) > 2 else './models'
    
    results = predict_from_sacct_output(sacct_file, model_dir)
    print(results[['JobID', 'JobName', 'PredictedRuntime', 'PredictedRuntimeMinutes']].head(10))
