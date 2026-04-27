"""
快速测试脚本
用于验证数据加载和基本功能是否正常
"""

import sys
from data_loader import SWFDataLoader

def test_data_loading():
    """测试数据加载"""
    print("=" * 60)
    print("测试1: 数据加载")
    print("=" * 60)
    
    try:
        loader = SWFDataLoader('HPC2N-2002-2.2-cln.swf')
        df = loader.load(max_rows=1000)  # 只加载1000行用于快速测试
        print(f"✓ 成功加载 {len(df)} 条记录")
        print(f"\n数据预览:")
        print(df.head())
        print(f"\n数据统计:")
        print(df.describe())
        return loader, df
    except Exception as e:
        print(f"✗ 数据加载失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def test_feature_extraction(loader):
    """测试特征提取"""
    print("\n" + "=" * 60)
    print("测试2: 特征提取")
    print("=" * 60)
    
    try:
        features, target = loader.get_features_and_target()
        print(f"✓ 成功提取特征")
        print(f"  特征维度: {features.shape}")
        print(f"  目标变量维度: {target.shape}")
        print(f"\n特征列表:")
        print(features.columns.tolist())
        print(f"\n特征预览:")
        print(features.head())
        print(f"\n目标变量统计:")
        print(target.describe())
        return features, target
    except Exception as e:
        print(f"✗ 特征提取失败: {e}")
        import traceback
        traceback.print_exc()
        return None, None


def test_feature_engineering(features, target):
    """测试特征工程"""
    print("\n" + "=" * 60)
    print("测试3: 特征工程")
    print("=" * 60)
    
    try:
        from feature_engineering import FeatureEngineer
        
        feature_engineer = FeatureEngineer()
        X_processed = feature_engineer.fit_transform(features.head(100), target.head(100))
        print(f"✓ 特征工程成功")
        print(f"  处理后特征维度: {X_processed.shape}")
        print(f"  特征统计:")
        import numpy as np
        print(f"    均值: {np.mean(X_processed, axis=0)[:5]}...")
        print(f"    标准差: {np.std(X_processed, axis=0)[:5]}...")
        return True
    except Exception as e:
        print(f"✗ 特征工程失败: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """主测试函数"""
    print("\n" + "=" * 60)
    print("作业运行时长预测系统 - 快速测试")
    print("=" * 60)
    
    # 测试数据加载
    loader, df = test_data_loading()
    if loader is None:
        print("\n测试终止：数据加载失败")
        sys.exit(1)
    
    # 测试特征提取
    features, target = test_feature_extraction(loader)
    if features is None:
        print("\n测试终止：特征提取失败")
        sys.exit(1)
    
    # 测试特征工程
    success = test_feature_engineering(features, target)
    if not success:
        print("\n测试终止：特征工程失败")
        sys.exit(1)
    
    print("\n" + "=" * 60)
    print("✓ 所有测试通过！系统基本功能正常")
    print("=" * 60)
    print("\n下一步:")
    print("  1. 运行完整训练: python train.py --data HPC2N-2002-2.2-cln.swf --model xgboost")
    print("  2. 查看使用示例: python example_usage.py")


if __name__ == '__main__':
    main()
