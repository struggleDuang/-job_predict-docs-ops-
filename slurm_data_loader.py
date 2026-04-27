"""
SLURM数据集加载器
支持从CSV/Parquet格式的SLURM作业数据加载
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
from datetime import datetime


class SLURMDataLoader:
    """SLURM格式数据加载器（CSV/Parquet）"""
    
    def __init__(self, data_file: str):
        """
        初始化数据加载器
        
        Args:
            data_file: 数据文件路径（支持.csv, .csv.bz2, .parquet）
        """
        self.data_file = data_file
        self.df = None
    
    def load(self, max_rows: Optional[int] = None, 
             filter_completed: bool = True) -> pd.DataFrame:
        """
        加载SLURM数据文件
        
        Args:
            max_rows: 最大加载行数，None表示加载全部
            filter_completed: 是否只保留COMPLETED状态的作业
            
        Returns:
            包含作业数据的DataFrame
        """
        # 根据文件扩展名选择读取方式
        if self.data_file.endswith('.parquet'):
            self.df = pd.read_parquet(self.data_file)
        elif self.data_file.endswith('.csv.bz2'):
            self.df = pd.read_csv(self.data_file, compression='bz2', nrows=max_rows)
        elif self.data_file.endswith('.csv'):
            self.df = pd.read_csv(self.data_file, nrows=max_rows)
        else:
            raise ValueError(f"不支持的文件格式: {self.data_file}")
        
        if max_rows and not self.data_file.endswith('.parquet'):
            # parquet已经在read时限制了
            self.df = self.df.head(max_rows)
        
        print(f"原始数据: {len(self.df)} 条记录")
        
        # 过滤状态
        if filter_completed and 'state' in self.df.columns:
            before = len(self.df)
            self.df = self.df[self.df['state'] == 'COMPLETED'].copy()
            print(f"过滤后（仅COMPLETED）: {len(self.df)} 条记录 (移除了 {before - len(self.df)} 条)")
        
        # 过滤掉无效数据（运行时间为0或缺失的作业）
        before = len(self.df)
        self.df = self.df[self.df['run_time'] > 0]
        self.df = self.df.dropna(subset=['run_time'])
        print(f"过滤无效运行时间后: {len(self.df)} 条记录 (移除了 {before - len(self.df)} 条)")
        
        return self.df
    
    def get_features_and_target(self) -> Tuple[pd.DataFrame, pd.Series]:
        """
        提取特征和目标变量
        
        Returns:
            (features, target): 特征DataFrame和目标Series
        """
        if self.df is None:
            raise ValueError("请先调用load()方法加载数据")
        
        # 目标变量：运行时长（秒）
        target = self.df['run_time'].copy()
        
        # 特征选择（映射到与SWF格式兼容的特征名）
        features = pd.DataFrame()
        
        # 1. 请求的资源特征
        if 'processors_req' in self.df.columns:
            features['requested_processors'] = pd.to_numeric(
                self.df['processors_req'], errors='coerce'
            ).fillna(1)
        else:
            features['requested_processors'] = 1
        
        if 'wallclock_req' in self.df.columns:
            # wallclock_req可能是秒数，直接使用
            features['requested_time'] = pd.to_numeric(
                self.df['wallclock_req'], errors='coerce'
            ).fillna(43200)  # 默认12小时
        else:
            features['requested_time'] = 43200
        
        if 'mem_req' in self.df.columns:
            # mem_req可能是GB或MB，假设是GB，转换为KB
            mem = pd.to_numeric(self.df['mem_req'], errors='coerce')
            # 如果值很小（<1000），假设是GB，否则假设是MB
            features['requested_memory'] = np.where(
                mem < 1000, mem * 1024 * 1024, mem * 1024
            ).astype(float)
            features['requested_memory'] = features['requested_memory'].fillna(1024 * 1024)  # 默认1GB
        else:
            features['requested_memory'] = 1024 * 1024
        
        # 2. 节点和GPU特征
        if 'nodes_req' in self.df.columns:
            features['nodes_req'] = pd.to_numeric(
                self.df['nodes_req'], errors='coerce'
            ).fillna(1)
        else:
            features['nodes_req'] = 1
        
        if 'gpus_req' in self.df.columns:
            features['gpus_req'] = pd.to_numeric(
                self.df['gpus_req'], errors='coerce'
            ).fillna(0)
        else:
            features['gpus_req'] = 0
        
        # 3. 已分配的资源（如果有）
        if 'processors_alloc' in self.df.columns:
            features['allocated_processors'] = pd.to_numeric(
                self.df['processors_alloc'], errors='coerce'
            )
        else:
            features['allocated_processors'] = features['requested_processors']
        
        # 4. 用户和账户特征
        if 'user' in self.df.columns:
            features['user_id'] = self.df['user'].astype(str).apply(hash) % 10000
        else:
            features['user_id'] = 0
        
        if 'account' in self.df.columns:
            features['account_id'] = self.df['account'].astype(str).apply(hash) % 1000
        else:
            features['account_id'] = 0
        
        # 5. 分区和QOS
        if 'partition' in self.df.columns:
            features['partition_id'] = self.df['partition'].astype(str).apply(hash) % 100
        else:
            features['partition_id'] = 1
        
        if 'qos' in self.df.columns:
            features['queue_id'] = self.df['qos'].astype(str).apply(hash) % 100
        else:
            features['queue_id'] = 1
        
        # 6. 作业名/可执行文件
        if 'name' in self.df.columns:
            features['executable_id'] = self.df['name'].astype(str).apply(hash) % 1000
        else:
            features['executable_id'] = 1
        
        # 7. 时间特征
        if 'submit_time' in self.df.columns:
            def parse_time(t):
                if pd.isna(t):
                    return 0
                try:
                    # 尝试解析常见的时间格式
                    if isinstance(t, str):
                        # ISO格式: 2023-01-01T12:00:00
                        if 'T' in t:
                            dt = datetime.fromisoformat(t.replace('Z', '+00:00'))
                        else:
                            # 其他格式
                            dt = pd.to_datetime(t)
                        return int(dt.timestamp())
                    return float(t)
                except:
                    return 0
            
            features['submit_time'] = self.df['submit_time'].apply(parse_time)
        else:
            features['submit_time'] = 0
        
        # 计算等待时间（如果有start_time和submit_time）
        if 'start_time' in self.df.columns and 'submit_time' in self.df.columns:
            def calc_wait_time(submit, start):
                if pd.isna(submit) or pd.isna(start):
                    return 0
                try:
                    submit_dt = pd.to_datetime(submit)
                    start_dt = pd.to_datetime(start)
                    return (start_dt - submit_dt).total_seconds()
                except:
                    return 0
            
            features['wait_time'] = self.df.apply(
                lambda row: calc_wait_time(row['submit_time'], row['start_time']), axis=1
            )
        else:
            features['wait_time'] = 0
        
        # 8. 其他特征（占位，实际数据中可能没有）
        features['avg_cpu_time'] = 0
        features['used_memory'] = features['requested_memory'] * 0.5  # 假设使用50%
        features['group_id'] = 0  # SLURM数据可能没有group_id
        
        # 添加派生特征
        features['cpu_memory_ratio'] = features['requested_processors'] / (features['requested_memory'] + 1)
        features['time_per_cpu'] = features['requested_time'] / (features['requested_processors'] + 1)
        features['processors_per_node'] = features['requested_processors'] / (features['nodes_req'] + 1)
        
        # 时间特征
        features['submit_hour'] = (features['submit_time'] % 86400) // 3600
        features['submit_day_of_week'] = (features['submit_time'] // 86400) % 7
        features['submit_hour_sin'] = np.sin(2 * np.pi * features['submit_hour'] / 24)
        features['submit_hour_cos'] = np.cos(2 * np.pi * features['submit_hour'] / 24)
        
        return features, target
