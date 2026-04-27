"""
SWF格式数据加载器
SWF (Standard Workload Format) 字段说明：
1. Job Number
2. Submit Time
3. Wait Time
4. Run Time (目标变量)
5. Number of Allocated Processors
6. Average CPU Time Used
7. Used Memory
8. Requested Number of Processors
9. Requested Time
10. Requested Memory
11. Status
12. User ID
13. Group ID
14. Executable (Application) Number
15. Queue Number
16. Partition Number
17. Preceding Job Number
18. Think Time from Preceding Job
"""

import pandas as pd
import numpy as np
from typing import Tuple, Optional
import re


class SWFDataLoader:
    """SWF格式数据加载器"""
    
    COLUMN_NAMES = [
        'job_id', 'submit_time', 'wait_time', 'run_time',
        'allocated_processors', 'avg_cpu_time', 'used_memory',
        'requested_processors', 'requested_time', 'requested_memory',
        'status', 'user_id', 'group_id', 'executable_id',
        'queue_id', 'partition_id', 'preceding_job_id', 'think_time'
    ]
    
    def __init__(self, swf_file: str):
        """
        初始化数据加载器
        
        Args:
            swf_file: SWF格式文件路径
        """
        self.swf_file = swf_file
        self.df = None
    
    def load(self, max_rows: Optional[int] = None) -> pd.DataFrame:
        """
        加载SWF文件
        
        Args:
            max_rows: 最大加载行数，None表示加载全部
            
        Returns:
            包含作业数据的DataFrame
        """
        data_lines = []
        
        with open(self.swf_file, 'r') as f:
            for line in f:
                line = line.strip()
                # 跳过注释行和空行
                if not line or line.startswith(';'):
                    continue
                
                # 解析数据行
                parts = line.split()
                if len(parts) >= 18:
                    try:
                        # 转换为数值类型，-1表示缺失值
                        row = [int(parts[i]) if parts[i] != '-1' else -1 
                              for i in range(18)]
                        data_lines.append(row)
                        
                        if max_rows and len(data_lines) >= max_rows:
                            break
                    except ValueError:
                        continue
        
        self.df = pd.DataFrame(data_lines, columns=self.COLUMN_NAMES)
        
        # 处理缺失值：-1替换为NaN
        self.df = self.df.replace(-1, np.nan)
        
        # 过滤掉无效数据（运行时间为0或缺失的作业）
        self.df = self.df[self.df['run_time'] > 0]
        self.df = self.df.dropna(subset=['run_time'])
        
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
        
        # 特征选择（基于SWF数据和sacct可用字段的映射）
        # 这些特征在sacct中也有对应字段
        features = self.df[[
            'requested_processors',      # 对应 ReqCPUS
            'requested_time',            # 对应 Timelimit
            'requested_memory',          # 对应 ReqMem
            'allocated_processors',      # 对应 AllocCPUS
            'user_id',                   # 对应 User
            'group_id',                  # 对应 Group
            'partition_id',              # 对应 Partition
            'queue_id',                  # 对应 QOS相关
            'executable_id',             # 对应 Command/JobName相关
            'submit_time',               # 提交时间（可用于提取时间特征）
            'wait_time',                 # 等待时间
            'avg_cpu_time',              # 平均CPU时间
            'used_memory',               # 使用的内存
        ]].copy()
        
        # 添加派生特征
        features['cpu_memory_ratio'] = features['requested_processors'] / (features['requested_memory'] + 1)
        features['time_per_cpu'] = features['requested_time'] / (features['requested_processors'] + 1)
        
        # 时间特征（从submit_time提取）
        # SWF格式中submit_time是相对时间（从UnixStartTime开始的秒数）
        # 需要从文件头读取UnixStartTime，这里先使用相对时间特征
        if 'submit_time' in features.columns:
            # 提取小时特征（基于相对时间的模运算）
            features['submit_hour'] = (features['submit_time'] % 86400) // 3600
            features['submit_day_of_week'] = (features['submit_time'] // 86400) % 7
            # 添加周期性特征（有助于捕捉时间模式）
            features['submit_hour_sin'] = np.sin(2 * np.pi * features['submit_hour'] / 24)
            features['submit_hour_cos'] = np.cos(2 * np.pi * features['submit_hour'] / 24)
        
        return features, target
