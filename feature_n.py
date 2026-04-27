import joblib
import os

# 路径
fe_path = './models_baseline_lightgbm_log1p/feature_engineer.pkl'
meta_path = './models_baseline_lightgbm_log1p/training_meta.pkl'

print("--- 1. 检查特征工程字典 ---")
if os.path.exists(fe_path):
    fe = joblib.load(fe_path)
    if isinstance(fe, dict):
        f_names = fe.get('feature_names', [])
        print(f"找到特征名总数: {len(f_names)}")
        # 打印前 20 个特征，看看名字对不对
        for i, name in enumerate(f_names[:20]):
            print(f"索引 {i}: {name}")
    else:
        print(f"警告：fe 加载出来不是字典，是 {type(fe)}")
else:
    print("错误：找不到 feature_engineer.pkl")

print("\n--- 2. 检查训练元数据 ---")
if os.path.exists(meta_path):
    meta = joblib.load(meta_path)
    print("Meta 字典中的所有键:", meta.keys())
    top_indices = meta.get('top_k_indices')
    if top_indices is not None:
        print(f"找到的 Top-K 索引: {top_indices}")
        # 尝试手动对齐
        if 'f_names' in locals():
            print("\n--- 3. 最终选中的特征名对齐 ---")
            for idx in top_indices:
                if idx < len(f_names):
                    print(f"索引 {idx} -> 特征名: {f_names[idx]}")
                else:
                    print(f"索引 {idx} -> [越界，无法对齐]")
    else:
        print("警告：meta 字典里没有 'top_k_indices' 这个键")
else:
    print("错误：找不到 training_meta.pkl")