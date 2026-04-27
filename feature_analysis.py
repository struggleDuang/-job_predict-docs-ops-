"""
特征分析和选择工具
分析sacct字段与训练数据集的映射关系，进行特征重要性分析
"""

import pandas as pd
import numpy as np
from data_loader import SWFDataLoader
from slurm_data_loader import SLURMDataLoader
from feature_engineering import FeatureEngineer
from company_sacct_loader import eagle_to_sacct_like, SacctLikeConfig, CompanySacctLikeLoader
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import os


# sacct可用字段映射表
SACCT_FIELD_MAPPING = {
    # 核心资源请求字段（必需）
    'ReqCPUS': {
        'eagle': 'processors_req',
        'hpc2n': 'requested_processors',
        'description': '请求的CPU核心数',
        'priority': 'high'
    },
    'ReqMem': {
        'eagle': 'mem_req',
        'hpc2n': 'requested_memory',
        'description': '请求的内存大小',
        'priority': 'high'
    },
    'Timelimit': {
        'eagle': 'wallclock_req',
        'hpc2n': 'requested_time',
        'description': '请求的时间限制',
        'priority': 'high'
    },
    'ReqNodes': {
        'eagle': 'nodes_req',
        'hpc2n': None,  # HPC2N没有节点信息
        'description': '请求的节点数',
        'priority': 'medium'
    },
    
    # 用户和组织字段
    'User': {
        'eagle': 'user',
        'hpc2n': 'user_id',
        'description': '用户名',
        'priority': 'high'
    },
    'Account': {
        'eagle': 'account',
        'hpc2n': None,
        'description': '账户名',
        'priority': 'medium'
    },
    'Group': {
        'eagle': None,
        'hpc2n': 'group_id',
        'description': '用户组',
        'priority': 'low'
    },
    
    # 分区和QOS
    'Partition': {
        'eagle': 'partition',
        'hpc2n': 'partition_id',
        'description': '分区',
        'priority': 'high'
    },
    'QOS': {
        'eagle': 'qos',
        'hpc2n': 'queue_id',
        'description': '服务质量等级',
        'priority': 'medium'
    },
    
    # 作业信息
    'JobName': {
        'eagle': 'name',
        'hpc2n': 'executable_id',
        'description': '作业名称',
        'priority': 'medium'
    },
    
    # 时间字段
    'Submit': {
        'eagle': 'submit_time',
        'hpc2n': 'submit_time',
        'description': '提交时间',
        'priority': 'medium'
    },
    'Start': {
        'eagle': 'start_time',
        'hpc2n': None,  # 需要从submit_time和wait_time计算
        'description': '开始时间',
        'priority': 'low'
    },
    'Eligible': {
        'eagle': None,
        'hpc2n': None,
        'description': '符合条件时间',
        'priority': 'low'
    },
    
    # 已分配资源（如果有）
    'AllocCPUS': {
        'eagle': None,  # 可能需要从processors_req推断
        'hpc2n': 'allocated_processors',
        'description': '已分配的CPU数',
        'priority': 'low'
    },
}


def analyze_sacct_mapping():
    """分析sacct字段与数据集的映射关系"""
    print("=" * 80)
    print("sacct字段与数据集映射分析")
    print("=" * 80)
    
    print("\n【高优先级字段（核心资源请求）】")
    for sacct_field, mapping in SACCT_FIELD_MAPPING.items():
        if mapping.get('priority') == 'high':
            print(f"\n{sacct_field}: {mapping['description']}")
            print(f"  Eagle数据集: {mapping.get('eagle', '❌ 无')}")
            print(f"  HPC2N数据集: {mapping.get('hpc2n', '❌ 无')}")
    
    print("\n【中优先级字段（辅助信息）】")
    for sacct_field, mapping in SACCT_FIELD_MAPPING.items():
        if mapping.get('priority') == 'medium':
            print(f"\n{sacct_field}: {mapping['description']}")
            print(f"  Eagle数据集: {mapping.get('eagle', '❌ 无')}")
            print(f"  HPC2N数据集: {mapping.get('hpc2n', '❌ 无')}")
    
    print("\n【低优先级字段（可选）】")
    for sacct_field, mapping in SACCT_FIELD_MAPPING.items():
        if mapping.get('priority') == 'low':
            print(f"\n{sacct_field}: {mapping['description']}")
            print(f"  Eagle数据集: {mapping.get('eagle', '❌ 无')}")
            print(f"  HPC2N数据集: {mapping.get('hpc2n', '❌ 无')}")
    
    # 统计可用性
    print("\n" + "=" * 80)
    print("字段可用性统计")
    print("=" * 80)
    
    eagle_available = sum(1 for m in SACCT_FIELD_MAPPING.values() if m.get('eagle'))
    hpc2n_available = sum(1 for m in SACCT_FIELD_MAPPING.values() if m.get('hpc2n'))
    total_fields = len(SACCT_FIELD_MAPPING)
    
    print(f"\nEagle数据集: {eagle_available}/{total_fields} 字段可用 ({eagle_available/total_fields*100:.1f}%)")
    print(f"HPC2N数据集: {hpc2n_available}/{total_fields} 字段可用 ({hpc2n_available/total_fields*100:.1f}%)")
    
    # 推荐使用的数据集
    print("\n" + "=" * 80)
    print("推荐")
    print("=" * 80)
    print("\n✅ Eagle数据集更接近公司SLURM系统格式，建议优先使用")
    print("   - 字段名更接近sacct输出")
    print("   - 包含account、qos等字段")
    print("   - 数据量更大（1100万条）")
    print("\n✅ HPC2N数据集可作为补充训练数据")
    print("   - 数据质量较高")
    print("   - 可用于验证模型泛化能力")


def analyze_feature_importance(
    dataset_type: str = 'eagle',
    model_type: str = 'xgboost',
    max_rows: int = 50000,
    data_path: Optional[str] = None,
    use_sacct_mapping: bool = False,
):
    """
    分析特征重要性；可与 train.py 一致使用 sacct 映射 + 特征工程，便于定 Top-K。
    """
    print("=" * 80)
    print(f"特征重要性分析 - {dataset_type.upper()}数据集" + (" (sacct 映射)" if use_sacct_mapping else ""))
    print("=" * 80)

    if use_sacct_mapping:
        data_path = data_path or (
            'data/eagle_data.csv.bz2' if dataset_type == 'eagle' else 'HPC2N-2002-2.2-cln.swf'
        )
        # 与 train.py 一致：数据处理阶段会过滤 runtime<=0
        if data_path.endswith(".swf"):
            from company_sacct_loader import hpc2n_to_sacct_like
            df_sacct = hpc2n_to_sacct_like(data_path, max_rows=max_rows)
        elif data_path.endswith((".parquet", ".csv.bz2", ".csv")):
            df_sacct = eagle_to_sacct_like(data_path, max_rows=max_rows)
        else:
            raise ValueError(f"不支持的数据路径: {data_path}")
        config = SacctLikeConfig()
        loader = CompanySacctLikeLoader(data_path, config)
        loader.df = df_sacct
        features, _, target = loader.build_features_and_targets()
        print(f"加载了 {len(features)} 条（sacct-like，已过滤 runtime<=0）")
    else:
        # 原有逻辑
        if dataset_type == 'eagle':
            data_file = data_path or 'data/eagle_data.parquet'
            loader = SLURMDataLoader(data_file)
            df = loader.load(max_rows=max_rows, filter_completed=True)
        else:
            loader = SWFDataLoader(data_path or 'HPC2N-2002-2.2-cln.swf')
            df = loader.load(max_rows=max_rows)
        features, target = loader.get_features_and_target()

    print(f"\n特征数量: {len(features.columns)}")
    print(f"样本数量: {len(features)}")

    feature_engineer = FeatureEngineer()
    X = feature_engineer.fit_transform(features, target)
    y = target.values

    if model_type == 'xgboost':
        try:
            import xgboost as xgb
            model = xgb.XGBRegressor(n_estimators=100, max_depth=5, random_state=42)
        except ImportError:
            print("XGBoost未安装，使用LightGBM")
            model_type = 'lightgbm'

    if model_type == 'lightgbm':
        import lightgbm as lgb
        model = lgb.LGBMRegressor(n_estimators=100, max_depth=5, random_state=42, verbose=-1)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    print("\n训练模型中...")
    model.fit(X_train, y_train)

    importance = model.feature_importances_
    feature_names = features.columns.tolist()
    importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importance
    }).sort_values('importance', ascending=False)

    print("\n" + "=" * 80)
    print("特征重要性排序（Top 15）")
    print("=" * 80)
    print(importance_df.head(15).to_string(index=False))

    # 累计重要性：便于定 K（例如 8～12）
    total_imp = importance_df['importance'].sum()
    cum = importance_df['importance'].cumsum()
    print("\n" + "=" * 80)
    print("Top-K 累计重要性（用于定 --top-k-features）")
    print("=" * 80)
    for k in [5, 8, 10, 12, 15]:
        if k <= len(importance_df):
            pct = 100.0 * cum.iloc[k - 1] / total_imp
            print(f"  Top-{k:2d}: 累计 {cum.iloc[k - 1]:.4f}  ({pct:.1f}%)")
    print("  建议: 覆盖 ~80%～90% 的 K 即可（如 8～12），再配合训练验证。")

    # 可视化
    plt.figure(figsize=(12, 8))
    top_features = importance_df.head(15)
    plt.barh(range(len(top_features)), top_features['importance'].values)
    plt.yticks(range(len(top_features)), top_features['feature'].values)
    plt.xlabel('Feature Importance')
    plt.title(f'Top 15 Feature Importance - {dataset_type.upper()} Dataset')
    plt.gca().invert_yaxis()
    plt.tight_layout()

    os.makedirs('./models', exist_ok=True)
    output_path = f'./models/feature_importance_{dataset_type}_{model_type}.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"\n特征重要性图已保存到: {output_path}")

    csv_path = f'./models/feature_importance_{dataset_type}_{model_type}.csv'
    importance_df.to_csv(csv_path, index=False)
    print(f"特征重要性表已保存到: {csv_path}")

    return importance_df


def recommend_features_for_production():
    """推荐用于生产环境的特征列表"""
    print("=" * 80)
    print("生产环境特征推荐")
    print("=" * 80)
    
    print("\n【必需特征（sacct中都有）】")
    essential = [
        'requested_processors',  # ReqCPUS
        'requested_memory',      # ReqMem
        'requested_time',        # Timelimit
        'partition_id',          # Partition
        'user_id',               # User
    ]
    for feat in essential:
        print(f"  ✓ {feat}")
    
    print("\n【推荐特征（提升精度）】")
    recommended = [
        'nodes_req',             # ReqNodes (如果有)
        'queue_id',              # QOS
        'executable_id',         # JobName
        'account_id',            # Account (如果有)
        'submit_time',           # Submit (用于时间特征)
        'wait_time',             # 从Submit和Start计算
    ]
    for feat in recommended:
        print(f"  + {feat}")
    
    print("\n【派生特征（自动计算）】")
    derived = [
        'cpu_memory_ratio',
        'time_per_cpu',
        'processors_per_node',   # 如果有nodes_req
        'submit_hour',
        'submit_day_of_week',
        'submit_hour_sin',
        'submit_hour_cos',
    ]
    for feat in derived:
        print(f"  * {feat}")
    
    print("\n【注意事项】")
    print("1. 确保predictor.py中的_sacct_to_features()方法正确映射所有字段")
    print("2. 如果公司数据缺少某些字段，模型会自动使用默认值")
    print("3. 建议先用Eagle数据集训练，因为字段更接近生产环境")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='特征分析和选择工具')
    parser.add_argument('--action', type=str, default='all',
                       choices=['mapping', 'importance', 'recommend', 'all'],
                       help='分析类型')
    parser.add_argument('--dataset', type=str, default='eagle',
                       choices=['eagle', 'hpc2n'],
                       help='数据集类型')
    parser.add_argument('--model', type=str, default='xgboost',
                       choices=['xgboost', 'lightgbm'],
                       help='模型类型')
    parser.add_argument('--max-rows', type=int, default=50000,
                       help='最大训练数据量')
    parser.add_argument('--data', type=str, default=None,
                       help='数据路径（与 train.py 一致，如 data/eagle_data.csv.bz2）')
    parser.add_argument('--use-sacct-mapping', action='store_true',
                       help='使用 sacct 映射加载（与 train.py 一致，便于定 Top-K）')
    
    args = parser.parse_args()
    
    if args.action in ['mapping', 'all']:
        analyze_sacct_mapping()
    
    if args.action in ['importance', 'all']:
        analyze_feature_importance(
            args.dataset,
            args.model,
            args.max_rows,
            data_path=args.data,
            use_sacct_mapping=args.use_sacct_mapping,
        )
    
    if args.action in ['recommend', 'all']:
        recommend_features_for_production()
