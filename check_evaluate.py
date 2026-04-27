import joblib
import os
import numpy as np
import pandas as pd
from feature_engineering import FeatureEngineer
from company_sacct_loader import eagle_to_sacct_like, CompanySacctLikeLoader, SacctLikeConfig

def evaluate():
    model_dir = './models_final_asym'
    data_path = 'data/eagle_data.parquet'
    
    print(f"--- 开始落地评估 (底层绕过版) ---")
    
    # 1. 加载所有组件
    print("[1/4] 加载模型与元数据...")
    meta = joblib.load(os.path.join(model_dir, 'training_meta.pkl'))
    top_k = meta.get('top_k_indices')
    
    from models import JobRuntimePredictor
    predictor = JobRuntimePredictor(model_type='lightgbm')
    predictor.load(os.path.join(model_dir, 'lightgbm_asym_model.pkl'))
    model = predictor.model
    
    # 加载特征工程对象/字典
    fe_obj = joblib.load(os.path.join(model_dir, 'feature_engineer.pkl'))
    fe = FeatureEngineer()
    if isinstance(fe_obj, dict):
        fe.scaler = fe_obj.get('scaler')
        fe.imputer = fe_obj.get('imputer')
        fe.label_encoders = fe_obj.get('label_encoders')
        fe.feature_names = fe_obj.get('feature_names')
    else:
        # 如果是对象，强制同步属性
        fe.__dict__.update(fe_obj.__dict__)

    # 2. 读取数据
    print("[2/4] 读取测试数据 (仅取 10000 行)...")
    df_raw = eagle_to_sacct_like(data_path, max_rows=10000)
    
    loader = CompanySacctLikeLoader(data_path, SacctLikeConfig())
    loader.df = df_raw
    features, _, target = loader.build_features_and_targets()
    y_true = target.values.astype(float)

    # 3. 特征转换 - 直接调用底层组件，绕开 fe.transform() 的 fit 检查
    print("[3/4] 特征转换中 (绕过状态检查)...")
    try:
        # A. 提取训练时用的原始列名顺序
        cols = fe.feature_names
        X_input = features[cols].copy()

        # B. 类别编码处理 (针对 pandas 对象的手动映射)
        if hasattr(fe, 'label_encoders') and fe.label_encoders:
            for col, le in fe.label_encoders.items():
                if col in X_input.columns:
                    # 模拟 transform 逻辑：处理未见过的值为 -1
                    X_input[col] = X_input[col].astype(str).map(
                        lambda s: le.transform([s])[0] if s in le.classes_ else -1
                    )

        # C. 填充缺失值 (直接调用 Imputer 对象)
        X_proc = fe.imputer.transform(X_input)

        # D. 标准化 (直接调用 Scaler 对象)
        if hasattr(fe, 'scaler') and fe.scaler is not None:
            X_proc = fe.scaler.transform(X_proc)

        # E. Top-K 索引过滤 (与训练保持一致)
        if top_k is not None:
            X_proc = X_proc[:, top_k]
            
    except Exception as e:
        print(f"❌ 特征转换失败: {e}")
        return

    # 4. 预测与评估
    print("[4/4] 正在执行非对称预测...")
    y_pred = model.predict(X_proc)
    
    # 还原目标值 (如果是 log1p 训练的)
    if meta.get('target_transform') == 'log1p':
        y_pred = np.expm1(y_pred)

    # 结果封装
    results = pd.DataFrame({'Actual': y_true, 'Pred': y_pred})
    results['Error'] = results['Pred'] - results['Actual']
    
    safety_rate = (results['Pred'] >= results['Actual']).mean() * 100
    
    print("\n" + "█"*15 + " 落地精度评估报告 " + "█"*15)
    print(f" 整体安全覆盖率: {safety_rate:.2f}%  {'[✅ 达成]' if safety_rate > 75 else '[⚠️ 需优化]'}")
    print("-" * 50)
    
    # 分桶详细指标
    results['Bucket'] = pd.cut(results['Actual'], bins=[0, 300, 3600, 1e9], labels=['Small(<5m)', 'Medium(5m-1h)', 'Large(>1h)'])
    summary = results.groupby('Bucket', observed=True).apply(
        lambda x: pd.Series({
            '样本数': len(x),
            '安全率(%)': (x['Pred'] >= x['Actual']).mean() * 100,
            '平均偏离(s)': x['Error'].mean()
        })
    )
    print(summary)
    print("=" * 50)

if __name__ == "__main__":
    evaluate()