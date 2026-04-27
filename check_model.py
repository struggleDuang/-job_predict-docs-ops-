import joblib
import os
import numpy as np
import pandas as pd

model_dir = './models_final_asym'
print(f"--- 诊断开始: {model_dir} ---")

try:
    # 1. 检查文件
    files = os.listdir(model_dir)
    print(f"目录下的文件: {files}")

    # 2. 加载元数据
    meta = joblib.load(os.path.join(model_dir, 'training_meta.pkl'))
    top_k = meta.get('top_k_indices')
    print(f"Top-K 索引: {top_k}")

    # 3. 加载特征工程
    fe_obj = joblib.load(os.path.join(model_dir, 'feature_engineer.pkl'))
    print("特征工程加载成功")

    # 4. 加载模型
    # 注意：根据你之前的训练，文件名可能是 lightgbm_asym_model.pkl
    m_path = os.path.join(model_dir, 'lightgbm_asym_model.pkl')
    model = joblib.load(m_path)
    print("模型加载成功")

    # 5. 模拟预测 (10个特征)
    test_input = np.random.rand(1, 10) 
    pred = model.predict(test_input)
    print(f"模拟预测成功！结果: {pred}")

except Exception as e:
    print(f"❌ 诊断出错: {e}")
    import traceback
    traceback.print_exc()