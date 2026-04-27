"""
对比两个数据集的结构和特征
"""

import pandas as pd
from data_loader import SWFDataLoader


def compare_datasets():
    """对比SLURM和HPC2N数据集"""
    
    print("=" * 80)
    print("数据集对比分析")
    print("=" * 80)
    
    # 1. SLURM数据集 (eagle_data)
    print("\n" + "=" * 80)
    print("1. SLURM数据集 (eagle_data.parquet)")
    print("=" * 80)
    
    df_slurm_full = pd.read_parquet('data/eagle_data.parquet')
    df_slurm = df_slurm_full.head(1000)
    print(f"\n原始列数: {len(df_slurm.columns)}")
    print(f"原始列名:")
    for i, col in enumerate(df_slurm.columns, 1):
        print(f"  {i:2d}. {col:20s} ({df_slurm[col].dtype})")
    
    print(f"\n数据统计:")
    print(f"  总记录数: {len(df_slurm_full):,}")
    print(f"  样本记录数: {len(df_slurm):,}")
    
    print(f"\n关键字段示例:")
    key_cols = ['job_id', 'user', 'partition', 'processors_req', 'mem_req', 
                'wallclock_req', 'run_time', 'state']
    for col in key_cols:
        if col in df_slurm.columns:
            print(f"  {col}:")
            print(f"    类型: {df_slurm[col].dtype}")
            print(f"    示例值: {df_slurm[col].head(3).tolist()}")
            if df_slurm[col].dtype in ['int64', 'float64']:
                print(f"    范围: [{df_slurm[col].min()}, {df_slurm[col].max()}]")
    
    # 2. HPC2N数据集 (SWF)
    print("\n" + "=" * 80)
    print("2. HPC2N数据集 (HPC2N-2002-2.2-cln.swf)")
    print("=" * 80)
    
    loader = SWFDataLoader('HPC2N-2002-2.2-cln.swf')
    df_swf = loader.load(max_rows=1000)
    print(f"\n原始列数: {len(df_swf.columns)}")
    print(f"原始列名:")
    for i, col in enumerate(df_swf.columns, 1):
        print(f"  {i:2d}. {col:20s} ({df_swf[col].dtype})")
    
    print(f"\n数据统计:")
    total_swf = len(loader.load())
    print(f"  总记录数: {total_swf:,}")
    print(f"  样本记录数: {len(df_swf):,}")
    
    print(f"\n关键字段示例:")
    key_cols_swf = ['job_id', 'submit_time', 'run_time', 'requested_processors', 
                    'requested_time', 'requested_memory', 'user_id', 'partition_id']
    for col in key_cols_swf:
        if col in df_swf.columns:
            print(f"  {col}:")
            print(f"    类型: {df_swf[col].dtype}")
            print(f"    示例值: {df_swf[col].head(3).tolist()}")
            if df_swf[col].dtype in ['int64', 'float64']:
                print(f"    范围: [{df_swf[col].min()}, {df_swf[col].max()}]")
    
    # 3. 特征提取后的对比
    print("\n" + "=" * 80)
    print("3. 特征提取后的对比")
    print("=" * 80)
    
    from slurm_data_loader import SLURMDataLoader
    
    # SLURM特征
    slurm_loader = SLURMDataLoader('data/eagle_data.parquet')
    slurm_loader.load(max_rows=1000, filter_completed=False)
    features_slurm, target_slurm = slurm_loader.get_features_and_target()
    
    # SWF特征
    features_swf, target_swf = loader.get_features_and_target()
    
    print(f"\nSLURM数据集提取的特征数: {len(features_slurm.columns)}")
    print("SLURM特征列表:")
    for i, col in enumerate(features_slurm.columns, 1):
        print(f"  {i:2d}. {col}")
    
    print(f"\nHPC2N数据集提取的特征数: {len(features_swf.columns)}")
    print("HPC2N特征列表:")
    for i, col in enumerate(features_swf.columns, 1):
        print(f"  {i:2d}. {col}")
    
    # 4. 共同特征和差异
    print("\n" + "=" * 80)
    print("4. 特征对比分析")
    print("=" * 80)
    
    common_features = set(features_slurm.columns) & set(features_swf.columns)
    slurm_only = set(features_slurm.columns) - set(features_swf.columns)
    swf_only = set(features_swf.columns) - set(features_slurm.columns)
    
    print(f"\n共同特征 ({len(common_features)}个):")
    for col in sorted(common_features):
        print(f"  - {col}")
    
    print(f"\nSLURM独有特征 ({len(slurm_only)}个):")
    for col in sorted(slurm_only):
        print(f"  - {col}")
    
    print(f"\nHPC2N独有特征 ({len(swf_only)}个):")
    for col in sorted(swf_only):
        print(f"  - {col}")
    
    # 5. 目标变量对比
    print("\n" + "=" * 80)
    print("5. 目标变量 (run_time) 对比")
    print("=" * 80)
    
    print(f"\nSLURM数据集 run_time 统计:")
    print(target_slurm.describe())
    
    print(f"\nHPC2N数据集 run_time 统计:")
    print(target_swf.describe())
    
    print("\n" + "=" * 80)
    print("对比完成！")
    print("=" * 80)


if __name__ == '__main__':
    compare_datasets()
