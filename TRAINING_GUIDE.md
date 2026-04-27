# 训练指南 - 统一sacct字段映射训练

## 概述

现在 `train.py` 支持**统一sacct字段映射**，可以将 Eagle 和 HPC2N 数据集都映射到公司 `sacct` 字段格式，训练好的模型可以直接迁移到公司生产环境。

## 核心特性

✅ **统一字段映射**：Eagle/HPC2N → sacct字段格式  
✅ **70/20/10数据分割**：训练集70%，验证集20%，测试集10%  
✅ **可选两阶段训练**：分类（时长类别）+ 回归（运行时长）  
✅ **动态特征**：用户历史作业均值（可配置）  
✅ **完整评估**：训练/验证/测试三套指标 + 可视化

## 快速开始

### 1. 基础训练（单阶段回归，sacct映射）

```bash
# Eagle数据集（推荐，字段更接近公司数据）
python train.py --data data/eagle_data.parquet --data-type slurm --model lightgbm --use-sacct-mapping

# HPC2N数据集（补充验证）
python train.py --data HPC2N-2002-2.2-cln.swf --model lightgbm --use-sacct-mapping

# 快速测试（限制数据量）
python train.py --data data/eagle_data.parquet --data-type slurm --model lightgbm --use-sacct-mapping --max-rows 50000
```

### 2. 两阶段训练（分类+回归）

```bash
# 使用两阶段训练（先分类时长类别，再回归具体时长）
python train.py --data data/eagle_data.parquet --data-type slurm --model lightgbm --use-sacct-mapping --two-stage
```

### 3. 自定义数据分割比例

```bash
# 默认70/20/10，可以自定义
python train.py --data data/eagle_data.parquet --data-type slurm --model lightgbm --use-sacct-mapping --val-size 0.15 --test-size 0.15
```

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--data` | 数据文件路径 | - |
| `--data-type` | 数据类型（auto/swf/slurm） | auto |
| `--model` | 模型类型（xgboost/lightgbm/mlp） | xgboost |
| `--use-sacct-mapping` | **启用sacct字段映射**（关键！） | False |
| `--two-stage` | 两阶段训练（分类+回归） | False |
| `--val-size` | 验证集比例 | 0.2 (20%) |
| `--test-size` | 测试集比例 | 0.1 (10%) |
| `--max-rows` | 最大加载行数（快速测试） | None |
| `--last-n-user-jobs` | 用户历史作业数量（动态特征） | 10 |
| `--output-dir` | 模型输出目录 | ./models |
| `--plot-lang` | 图表语言（en/zh） | en |

## 数据分割说明

**默认分割比例：70% 训练 / 20% 验证 / 10% 测试**

- **训练集**：用于模型拟合
- **验证集**：用于超参数调优和早停
- **测试集**：用于最终性能评估（不参与训练）

所有分割使用相同的 `random_state=42` 确保可复现。

## sacct字段映射

使用 `--use-sacct-mapping` 后，所有数据集都会被转换为统一的sacct字段格式：

### 核心字段（提交时已知）
- `ReqCPUS` - 请求CPU数
- `ReqMem` / `ReqMemMB` - 请求内存
- `ReqNodes` - 请求节点数
- `TimelimitRaw` - 用户预估时长（秒）
- `Partition` - 分区
- `QOS` - 服务质量
- `User` / `Group` / `Account` - 用户信息
- `JobName` - 作业名
- `Submit` - 提交时间

### 动态特征（历史计算）
- `user_last10_mean_elapsed` - 用户最近10个作业的平均运行时长

### 目标变量
- `ElapsedRaw` - 实际运行时长（秒）
- `y_class` - 分类标签（两阶段训练时）：0=极短(<5%), 1=正常, 2=超时风险(>95%)

## 输出文件

训练完成后会在 `--output-dir` 目录下生成：

```
models/
├── {model}_model.pkl          # 回归模型
├── {model}_classifier.pkl     # 分类模型（仅两阶段训练）
├── feature_engineer.pkl       # 特征工程器
└── evaluation_plots.png       # 评估可视化图表
```

## 模型迁移到公司环境

训练好的模型可以直接用于公司生产环境，因为：

1. **字段统一**：所有特征都来自 `sacct` 可获取的字段
2. **特征工程可复现**：`feature_engineer.pkl` 保存了所有编码和标准化参数
3. **预测接口兼容**：`predictor.py` 已经支持从sacct数据预测

### 使用训练好的模型预测

```python
from predictor import JobRuntimePredictionService

# 加载模型（使用sacct映射训练的模型）
service = JobRuntimePredictionService(model_dir='./models')

# 从sacct数据预测
job_data = {
    'ReqCPUS': 8,
    'ReqMem': '16G',
    'Timelimit': '2:00:00',
    'Partition': 'low',
    'User': 'donghang',
    'Account': 'root'
}
runtime = service.predict(job_data)
print(f"预测运行时长: {runtime/60:.2f} 分钟")
```

## 性能对比

### Eagle数据集（sacct映射）
- **R²**: ~0.91 (测试集)
- **MAE**: ~417秒
- **P90误差**: ~854秒

### HPC2N数据集（sacct映射）
- 字段映射后性能可能略有下降（因为部分字段缺失）
- 但仍可用于验证模型泛化能力

## 注意事项

1. **必须使用 `--use-sacct-mapping`** 才能确保字段统一，模型可迁移
2. **两阶段训练** 需要数据中有足够的类别分布，如果只有一个类别会自动跳过阶段1
3. **动态特征**（用户历史均值）在预测时需要提供历史数据，否则使用默认值
4. **数据量建议**：至少10万条记录才能训练出稳定模型

## 下一步

1. 在公司数据上验证模型性能
2. 根据实际数据调整特征工程
3. 集成到调度系统进行在线预测
