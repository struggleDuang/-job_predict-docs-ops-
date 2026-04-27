"""
特征工程模块
将原始特征转换为模型可用的格式，并处理缺失值
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
import joblib
from typing import Tuple, Optional


class FeatureEngineer:
    """特征工程类"""
    
    def __init__(self):
        self.scaler = StandardScaler()
        self.imputer = SimpleImputer(strategy='median')
        self.label_encoders = {}
        self.feature_names = None
        self.is_fitted = False

    @staticmethod
    def _normalize_categorical(series: pd.Series) -> pd.Series:
        """
        将分类特征统一转成字符串，并把缺失/异常值归一为 'unknown'。
        说明：直接 astype(str) 会把 NaN 变成字符串 'nan'，因此需要显式处理。
        """
        s = series.copy()
        s = s.where(~s.isna(), 'unknown')
        s = s.astype(str)
        # 进一步把常见的缺失字符串归一
        s = s.replace({'nan': 'unknown', 'None': 'unknown', 'NaN': 'unknown', '<NA>': 'unknown'})
        return s
    
    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> np.ndarray:
        """
        拟合并转换特征
        
        Args:
            X: 输入特征DataFrame
            y: 目标变量（可选，用于某些特征工程）
            
        Returns:
            转换后的特征数组
        """
        X_processed = X.copy()
        
        # 处理分类特征：
        # - 既支持历史固定列名，也支持 company sacct-like 的字符串列（如 account_id/job_name/qos_id）
        categorical_features = list(X_processed.select_dtypes(include=["object", "string"]).columns)
        # 兼容：如果某些分类列是数值型但语义上是ID，也可以在上层先转成字符串
        
        for col in categorical_features:
            if col in X_processed.columns:
                # 对分类特征进行标签编码
                if col not in self.label_encoders:
                    self.label_encoders[col] = LabelEncoder()
                    s = self._normalize_categorical(X_processed[col])
                    # 确保 'unknown' 一定在训练类别里，便于 transform 时回退
                    if 'unknown' not in set(s.unique()):
                        s = pd.concat([s, pd.Series(['unknown'])], ignore_index=True)
                    self.label_encoders[col].fit(s)
                    X_processed[col] = self.label_encoders[col].transform(self._normalize_categorical(X_processed[col]))
                else:
                    # 处理未见过的类别
                    known_classes = set(self.label_encoders[col].classes_)
                    s = self._normalize_categorical(X_processed[col])
                    s = s.apply(lambda x: x if x in known_classes else 'unknown')
                    X_processed[col] = self.label_encoders[col].transform(s)
        
        # 处理数值特征中的缺失值
        numeric_features = X_processed.select_dtypes(include=[np.number]).columns
        X_numeric = X_processed[numeric_features].copy()
        
        # 对全为空的列填充默认值，避免SimpleImputer跳过列导致维度不匹配
        all_nan_cols = [col for col in numeric_features if X_numeric[col].isna().all()]
        if all_nan_cols:
            X_numeric[all_nan_cols] = 0.0
        
        # 填充缺失值
        X_numeric_imputed = self.imputer.fit_transform(X_numeric)
        X_processed[numeric_features] = X_numeric_imputed
        
        # 标准化数值特征
        X_scaled = self.scaler.fit_transform(X_processed[numeric_features])
        X_processed[numeric_features] = X_scaled
        
        # 保存特征名称
        self.feature_names = list(X_processed.columns)
        self.is_fitted = True
        
        return X_processed.values
    
    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """
        转换特征（使用已拟合的参数）
        
        Args:
            X: 输入特征DataFrame
            
        Returns:
            转换后的特征数组
        """
        if not self.is_fitted:
            raise ValueError("请先调用fit_transform()方法")
        
        X_processed = X.copy()
        
        # 处理分类特征：对所有 object/string 列编码
        categorical_features = list(X_processed.select_dtypes(include=["object", "string"]).columns)
        
        for col in categorical_features:
            if col in X_processed.columns:
                if col in self.label_encoders:
                    # 处理未见过的类别
                    known_classes = set(self.label_encoders[col].classes_)
                    s = self._normalize_categorical(X_processed[col])
                    s = s.apply(lambda x: x if x in known_classes else 'unknown')
                    # 兜底：如果历史模型是旧版本训练的，classes_ 里没有 'unknown'
                    if 'unknown' not in known_classes:
                        # 回退到第一个类别，避免直接报错
                        fallback = self.label_encoders[col].classes_[0]
                        s = s.replace({'unknown': fallback})
                    X_processed[col] = self.label_encoders[col].transform(s)
                else:
                    # 如果没有拟合过，使用默认值
                    X_processed[col] = 0
        
        # 处理数值特征
        numeric_features = X_processed.select_dtypes(include=[np.number]).columns
        
        # 填充缺失值
        X_numeric = X_processed[numeric_features].copy()
        all_nan_cols = [col for col in numeric_features if X_numeric[col].isna().all()]
        if all_nan_cols:
            X_numeric[all_nan_cols] = 0.0
        X_numeric_imputed = self.imputer.transform(X_numeric)
        X_processed[numeric_features] = X_numeric_imputed
        
        # 标准化
        X_scaled = self.scaler.transform(X_processed[numeric_features])
        X_processed[numeric_features] = X_scaled
        
        return X_processed.values
    
    def save(self, filepath: str):
        """保存特征工程器"""
        joblib.dump({
            'scaler': self.scaler,
            'imputer': self.imputer,
            'label_encoders': self.label_encoders,
            'feature_names': self.feature_names,
            'is_fitted': self.is_fitted
        }, filepath)
    
    def load(self, filepath: str):
        """加载特征工程器"""
        data = joblib.load(filepath)
        self.scaler = data['scaler']
        self.imputer = data['imputer']
        self.label_encoders = data['label_encoders']
        self.feature_names = data['feature_names']
        self.is_fitted = data['is_fitted']
