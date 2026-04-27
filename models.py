"""
作业运行时长预测模型
支持多种模型：XGBoost, LightGBM, 神经网络等
"""

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
from typing import Dict, Optional, Tuple
import os

try:
    import xgboost as xgb
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    import lightgbm as lgb
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    from sklearn.neural_network import MLPRegressor
    MLP_AVAILABLE = True
except ImportError:
    MLP_AVAILABLE = False


def _asymmetric_mse_objective(under_penalty: float = 20.0):
    """非对称 MSE：低估（pred < true）惩罚权重 under_penalty，高估惩罚 1。用于 HPC 避免作业被强杀。"""
    def _obj(pred, train_data):
        y = train_data.get_label()
        residual = pred - y
        # 低估：pred < y -> 大惩罚；高估：pred >= y -> 正常
        w = np.where(pred < y, under_penalty, 1.0)
        grad = 2.0 * w * residual
        hess = 2.0 * w
        return grad, hess
    return _obj


class JobRuntimePredictor:
    """作业运行时长预测器基类"""
    
    def __init__(self, model_type: str = 'xgboost', **kwargs):
        """
        初始化预测器
        
        Args:
            model_type: 模型类型 ('xgboost', 'lightgbm', 'mlp')
            **kwargs: 模型特定参数（含 use_asymmetric_loss, under_penalty 用于 LightGBM 非对称损失）
        """
        self.model_type = model_type
        self.model = None
        self.model_params = kwargs
        self.feature_indices = None  # 若设置，预测时只使用 X[:, feature_indices]
        self._create_model()
    
    def _create_model(self):
        """创建模型实例"""
        if self.model_type == 'xgboost':
            if not XGBOOST_AVAILABLE:
                raise ImportError("XGBoost未安装，请运行: pip install xgboost")
            self.model = xgb.XGBRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                **self.model_params
            )
        elif self.model_type == 'lightgbm':
            if not LIGHTGBM_AVAILABLE:
                raise ImportError("LightGBM未安装，请运行: pip install lightgbm")
            lgb_params = {k: v for k, v in self.model_params.items()
                          if k not in ('use_asymmetric_loss', 'under_penalty')}
            self.model = lgb.LGBMRegressor(
                n_estimators=200,
                max_depth=6,
                learning_rate=0.1,
                subsample=0.8,
                colsample_bytree=0.8,
                random_state=42,
                **lgb_params
            )
        elif self.model_type == 'mlp':
            if not MLP_AVAILABLE:
                raise ImportError("scikit-learn未安装")
            mlp_params = {k: v for k, v in self.model_params.items()
                          if k not in ('use_asymmetric_loss', 'under_penalty')}
            self.model = MLPRegressor(
                hidden_layer_sizes=(100, 50),
                max_iter=500,
                random_state=42,
                **mlp_params
            )
        else:
            raise ValueError(f"不支持的模型类型: {self.model_type}")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None):
        """
        训练模型
        
        Args:
            X_train: 训练特征
            y_train: 训练目标
            X_val: 验证特征（可选）
            y_val: 验证目标（可选）
        """
        if self.model_type == 'xgboost' and X_val is not None:
            # xgboost 的 sklearn API 在不同版本中对 early stopping 参数支持不一致。
            # 这里做兼容：优先传 eval_set（用于监控），若不支持则退化为普通 fit。
            try:
                self.model.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_val, y_val)],
                    verbose=False,
                )
            except TypeError:
                self.model.fit(X_train, y_train)
            return

        if self.model_type == 'lightgbm':
            use_asym = self.model_params.get('use_asymmetric_loss', False)
            under_penalty = float(self.model_params.get('under_penalty', 20.0))
            if use_asym:
                # 非对称损失：用原生 API 传入自定义 objective，强制模型倾向高估
                train_set = lgb.Dataset(X_train, label=y_train)
                valid_sets = [train_set]
                valid_names = ['train']
                if X_val is not None and y_val is not None and len(y_val):
                    valid_sets.append(lgb.Dataset(X_val, label=y_val, reference=train_set))
                    valid_names.append('valid')
                params = {
                    'objective': _asymmetric_mse_objective(under_penalty),
                    'metric': 'mae',  # 早停监控用 MAE（训练仍用非对称损失）
                    'num_leaves': 31,
                    'max_depth': 6,
                    'learning_rate': 0.1,
                    'subsample': 0.8,
                    'colsample_bytree': 0.8,
                    'random_state': 42,
                    'verbosity': -1,
                    'n_estimators': 200,
                }
                callbacks = [lgb.early_stopping(stopping_rounds=20, verbose=False)] if len(valid_sets) > 1 else []
                self.model = lgb.train(
                    params,
                    train_set,
                    num_boost_round=200,
                    valid_sets=valid_sets,
                    valid_names=valid_names,
                    callbacks=callbacks,
                )
                return
            if X_val is not None:
                self.model.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)],
                )
                return
        self.model.fit(X_train, y_train)
    
    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        预测运行时长
        
        Args:
            X: 输入特征（若训练时做了 top-K 特征选择，此处仍传全量特征，内部会按 feature_indices 切片）
            
        Returns:
            预测的运行时长（秒）
        """
        if self.model is None:
            raise ValueError("模型尚未训练")
        if self.feature_indices is not None:
            X = X[:, self.feature_indices]
        return self.model.predict(X)
    
    def evaluate(self, X: np.ndarray, y: np.ndarray) -> Dict[str, float]:
        """
        评估模型性能
        
        Args:
            X: 测试特征
            y: 真实目标
            
        Returns:
            评估指标字典
        """
        y_pred = self.predict(X)
        
        # 计算各种指标
        mae = mean_absolute_error(y, y_pred)
        rmse = np.sqrt(mean_squared_error(y, y_pred))
        r2 = r2_score(y, y_pred)
        
        # MAPE (Mean Absolute Percentage Error)
        mape = np.mean(np.abs((y - y_pred) / (y + 1))) * 100
        
        # 计算分位数误差（对于作业调度很重要）
        errors = np.abs(y - y_pred)
        p50_error = np.percentile(errors, 50)
        p90_error = np.percentile(errors, 90)
        p95_error = np.percentile(errors, 95)
        
        return {
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'MAPE': mape,
            'P50_Error': p50_error,
            'P90_Error': p90_error,
            'P95_Error': p95_error
        }
    
    def save(self, filepath: str):
        """保存模型"""
        joblib.dump(self.model, filepath)
    
    def load(self, filepath: str):
        """加载模型（feature_indices 需由调用方从 training_meta.pkl 读入并设置）"""
        self.model = joblib.load(filepath)
