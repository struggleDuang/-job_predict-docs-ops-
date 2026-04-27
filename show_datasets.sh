#!/bin/bash
# 快速查看两个数据集的基本信息

echo "=========================================="
echo "快速数据集对比"
echo "=========================================="
echo ""

echo "【SLURM数据集 (eagle_data)】"
echo "运行: python -c \"import pandas as pd; df=pd.read_parquet('data/eagle_data.parquet'); print(f'总记录数: {len(df):,}'); print(f'列数: {len(df.columns)}'); print('列名:', df.columns.tolist())\""
echo ""

echo "【HPC2N数据集 (SWF)】"
echo "运行: python -c \"from data_loader import SWFDataLoader; loader=SWFDataLoader('HPC2N-2002-2.2-cln.swf'); df=loader.load(); print(f'总记录数: {len(df):,}'); print(f'列数: {len(df.columns)}'); print('列名:', df.columns.tolist())\""
echo ""

echo "【完整对比分析】"
echo "运行: python compare_datasets.py"
echo ""
