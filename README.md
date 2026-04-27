# 作业运行时长预测模型

基于机器学习的SLURM作业运行时长预测系统，用于优化作业调度。

## 功能特性

- 支持多种模型：XGBoost、LightGBM、神经网络
- 支持多种数据格式：SWF格式、SLURM CSV/Parquet格式
- 支持从SLURM sacct命令输出进行预测
- 完整的特征工程和模型评估
- 生产环境就绪的预测接口

## 项目结构

```
job_predict/
├── data_loader.py          # SWF数据加载器
├── feature_engineering.py  # 特征工程模块
├── models.py               # 模型定义
├── train.py                # 训练脚本
├── predictor.py            # 预测接口
├── config.yaml             # 配置文件
├── requirements.txt        # 依赖包
├── README.md              # 本文档
└── models/                # 模型保存目录（训练后生成）
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 快速开始

### 1. 训练模型

#### 使用SWF数据集训练模型：

```bash
# 使用默认配置训练XGBoost模型
python train.py --data HPC2N-2002-2.2-cln.swf --model xgboost

# 使用LightGBM模型
python train.py --data HPC2N-2002-2.2-cln.swf --model lightgbm

# 快速测试（只加载前10000行）
python train.py --data HPC2N-2002-2.2-cln.swf --max-rows 10000
```

#### 使用SLURM数据集训练模型：

支持CSV、CSV.BZ2和Parquet格式的SLURM作业数据：

```bash
# 使用Parquet格式（推荐，速度快）
python train.py --data data/eagle_data.parquet --data-type slurm --model xgboost

# 使用CSV.BZ2格式
python train.py --data data/eagle_data.csv.bz2 --data-type slurm --model xgboost

# 快速测试（只加载前20000行）
python train.py --data data/eagle_data.parquet --data-type slurm --model xgboost --max-rows 20000

# 自动检测数据类型（根据文件扩展名）
python train.py --data data/eagle_data.parquet --model xgboost
```

训练完成后，模型会保存在 `./models/` 目录下。

### 1.1 （可选）启用 ORA-like：按 user_id 检索历史作业 + 未命中回退

该模式用于快速复现 ORA 类论文思路的“检索增强预测”框架（当前数据只有元数据时也可跑通）：
- **文本化（Textualization）**：将元数据字段拼成一句话
- **向量检索**：使用 TF-IDF 向量（无需额外依赖），按 `user_id` 过滤后做 Top-K 相似检索
- **逻辑判断与回退**：
  - 命中（max cosine similarity ≥ 阈值）→ 用检索到的历史作业“推断”运行时长（默认启发式：相似度加权均值）
  - 未命中 → 回退到你训练好的回归模型（xgboost/lightgbm/mlp）

示例（默认是启发式推断，不需要 LLM key）：

```bash
python train.py \
  --data data/eagle_data.parquet \
  --data-type slurm \
  --model lightgbm \
  --use-sacct-mapping \
  --ora-like \
  --ora-top-k 5 \
  --ora-sim-threshold 0.85
```

如果你想在“命中”时尝试调用 OpenAI 作为 LLM 推理器（可选，需安装 `openai` 并配置 `OPENAI_API_KEY`），可以：

```bash
python train.py \
  --data data/eagle_data.parquet \
  --data-type slurm \
  --model lightgbm \
  --use-sacct-mapping \
  --ora-like \
  --ora-reasoner openai \
  --ora-openai-model gpt-4o-mini
```

说明：
- 默认 **不启用** ORA-like（不影响原有训练/评估/保存流程）
- ORA-like 只会影响“预测/评估/作图”阶段：命中则用 ORA-like 输出，否则用回归输出
- 目前向量化实现为 TF-IDF；后续可替换为 BGE-m3 / OpenAI embedding 并接入 FAISS/Chroma

### 1.2 （主实验）RAG：Qwen2.5:14b（Ollama） + Chroma + 在线更新 + 9:1 切分（无脚本时只用静态元数据）

该模式对应你描述的“主实验组合”：**Qwen2.5:14b + Chroma（向量库） + 在线更新**。当前数据集没有脚本时，我们用论文里常见的 **`name: value`** 格式把静态元数据拼成文本后做 embedding。

前置要求：

```bash
# 1) 安装依赖（需要 chromadb）
pip install -r requirements.txt

# 2) 启动 Ollama，并拉取模型（示例）
ollama pull qwen2.5:14b
ollama pull bge-m3

# 3) 启动 Ollama 服务（若未自动启动）
ollama serve
```

运行主实验（只影响 RAG 分支；不影响你原有模型默认切分与训练）：

```bash
python train.py \
  --data data/eagle_data.parquet \
  --data-type slurm \
  --model lightgbm \
  --use-sacct-mapping \
  --ora-like \
  --ora-backend chroma \
  --ora-main-exp \
  --ora-top-k 7 \
  --ora-sim-threshold 0.85 \
  --ora-ollama-llm qwen2.5:14b \
  --ora-ollama-embed bge-m3 \
  --ora-chroma-dir ./chroma_ora \
  --ora-chroma-collection jobs
```

说明：
- `--ora-main-exp`：强制 **train:test=9:1**（无验证集），并将默认 Top‑K 设为 7（与论文参数一致）
- **命中**：同 `user_id` 历史中检索 Top‑K，若 `max_sim >= --ora-sim-threshold` → 用 Qwen 输出一个运行秒数
- **未命中**：直接回退到你训练好的回归模型预测
- **在线更新**：每条测试样本预测后，会把“已完成作业（含真实运行时长）”写回 Chroma，供后续检索

### 2. 使用模型进行预测

#### 方法1：从sacct CSV文件预测

首先导出sacct数据为CSV格式：

```bash
# 导出当前作业信息
sacct --format=JobID,JobName,ReqCPUS,ReqMem,Timelimit,Partition,User,Group,QOS,Submit,Start,Eligible --parsable2 > jobs.csv
```

然后使用Python脚本预测：

```python
from predictor import predict_from_sacct_output

# 预测
results = predict_from_sacct_output('jobs.csv', model_dir='./models')
print(results[['JobID', 'JobName', 'PredictedRuntime', 'PredictedRuntimeMinutes']])
```

#### 方法2：使用预测服务API

```python
from predictor import JobRuntimePredictionService

# 初始化服务
service = JobRuntimePredictionService(model_dir='./models')

# 单个作业预测
job_data = {
    'ReqCPUS': 8,
    'ReqMem': '16G',
    'Timelimit': '2:00:00',
    'Partition': 'low',
    'User': 'donghang',
    'JobName': 'my_job'
}

predicted_runtime = service.predict(job_data)
print(f"预测运行时长: {predicted_runtime} 秒 ({predicted_runtime/60:.2f} 分钟)")

# 批量预测
import pandas as pd
jobs_df = pd.DataFrame([
    {'ReqCPUS': 8, 'ReqMem': '16G', 'Timelimit': '2:00:00', 'Partition': 'low', 'User': 'user1'},
    {'ReqCPUS': 16, 'ReqMem': '32G', 'Timelimit': '4:00:00', 'Partition': 'middle', 'User': 'user2'},
])

results = service.predict_batch(jobs_df)
print(results)
```

## 特征说明

模型使用以下特征进行预测（基于sacct可用字段）：

### 核心特征
- **ReqCPUS**: 请求的CPU核心数
- **ReqMem**: 请求的内存大小
- **Timelimit**: 请求的时间限制
- **Partition**: 作业分区
- **User**: 用户ID
- **Group**: 用户组ID

### 派生特征
- CPU/内存比例
- 每CPU时间限制
- 提交时间特征（小时、星期几）

### 可选特征（提升精度）
- **AllocCPUS**: 已分配的CPU数
- **QOS**: 服务质量等级
- **JobName**: 作业名称（用于识别作业类型）
- **Submit/Start/Eligible**: 时间戳（用于计算等待时间）

## 模型评估指标

训练完成后会输出以下评估指标：

- **MAE**: 平均绝对误差
- **RMSE**: 均方根误差
- **R2**: 决定系数
- **MAPE**: 平均绝对百分比误差
- **P50/P90/P95 Error**: 分位数误差（对调度系统很重要）

## 与SLURM集成

### 方案1：在作业提交时预测

创建一个包装脚本 `sbatch_with_prediction.sh`:

```bash
#!/bin/bash
# 在提交作业前预测运行时长

# 解析sbatch参数
REQ_CPUS=${SLURM_CPUS_PER_TASK:-1}
REQ_MEM=${SLURM_MEM_PER_NODE:-1G}
TIMELIMIT=${SLURM_TIME_LIMIT:-1:00:00}
PARTITION=${SLURM_PARTITION:-low}

# 调用预测服务
python3 -c "
from predictor import JobRuntimePredictionService
import sys

service = JobRuntimePredictionService()
job_data = {
    'ReqCPUS': $REQ_CPUS,
    'ReqMem': '$REQ_MEM',
    'Timelimit': '$TIMELIMIT',
    'Partition': '$PARTITION',
    'User': '$(whoami)'
}
runtime = service.predict(job_data)
print(f'预测运行时长: {runtime/60:.2f} 分钟')
sys.exit(0)
"

# 继续正常的sbatch流程
sbatch "$@"
```

### 方案2：集成到调度器插件

可以将预测服务集成到SLURM的调度器插件中，在作业调度决策时使用预测的运行时长。

## 性能优化建议

1. **特征工程**: 根据实际数据特点调整特征
2. **模型调参**: 使用网格搜索或贝叶斯优化调优超参数
3. **集成学习**: 组合多个模型的预测结果
4. **在线学习**: 使用历史运行数据持续更新模型

## 注意事项

1. 模型训练需要足够的历史数据（建议至少10万条记录）
2. 不同集群的特征分布可能不同，建议在目标集群上重新训练
3. 预测精度会随着数据量增加而提升
4. 对于新用户或新作业类型，预测可能不够准确

## 故障排查

### 模型文件不存在
```
FileNotFoundError: 在 ./models 中未找到模型文件
```
解决：先运行 `python train.py` 训练模型

### 特征不匹配
如果sacct输出的字段与预期不符，需要修改 `predictor.py` 中的 `_sacct_to_features` 方法。

## 许可证

内部使用

## 联系方式

如有问题，请联系开发团队。



<!-- xgboost模型训练 英文显示图表
python train.py --data HPC2N-2002-2.2-cln.swf --model xgboost -->


<!-- xgboost模型训练 中文显示图表
python train.py --data HPC2N-2002-2.2-cln.swf --model xgboost --plot-lang zh -->



<!-- 2026-01-23 工作笔记：
1. python train.py --data HPC2N-2002-2.2-cln.swf --model xgboost 完整流程做了什么？
从日志可以看出，它不是“只训练”，而是完整的 训练 + 验证 + 测试 + 可视化 流程：

加载数据
读入 SWF 文件，过滤掉 run_time <= 0 的作业。
得到约 15 万条作业记录（不加 --max-rows 就是全量）。

提取特征和目标
目标：run_time（作业真实运行时长，秒）。
特征：requested_processors / requested_time / requested_memory / allocated_processors / user_id / group_id / partition_id / queue_id / executable_id / submit_time / wait_time / avg_cpu_time / used_memory + 派生特征（CPU/内存比、time_per_cpu、时间周期特征等）。

划分数据集（关键）
按你设定的 test_size=0.2, val_size=0.1：
训练集：约 70%
验证集：约 10%
测试集：约 20%
所以：同一个 XGBoost 模型，先在训练集上拟合，再用验证集调早停/监控，再在测试集上算最终指标。
特征工程
LabelEncoder 编码用户/分区/作业名等离散特征。
SimpleImputer 填充缺失值，StandardScaler 标准化数值特征。
训练时 fit_transform 用在训练集，transform 用在验证/测试集（共享同一套编码&缩放参数）。

训练模型（XGBoost）
用训练集拟合；传入验证集做 early-stopping 风格的监控（现在做了版本兼容）。
因为是树模型+特征数不多、数据量几十万级，在你这台机器上几分钟内训练完是正常的（特别是只用 CPU）。

评估模型
对 训练集 / 验证集 / 测试集 分别预测，然后算：
MAE、RMSE、R²、MAPE
P50 / P90 / P95 误差
你在终端看到的三段 “训练集指标 / 验证集指标 / 测试集指标” 就是这个。

保存结果
保存训练好的模型：models/xgboost_model.pkl
保存特征工程器：models/feature_engineer.pkl
以后 predictor.py / example_usage.py 都是基于这两个文件直接做预测，无需重新训练。

生成可视化图


图里的数据都是基于 测试集 的：
左上：真实 vs 预测（测试集）。
右上：预测误差分布（y_test - y_pred_test）。
左下：相对误差分布。
右下：不同运行时长区间的 平均绝对误差。
所以你看到的那张中文图，就是 在测试集上的泛化表现，不是训练集的“自嗨分数”。
简短说：
是的，我们对 HPC2N 数据集用 XGBoost 完成了“训练 + 验证 + 测试”，并拿到了测试集上的指标和可视化。 训练快，是因为模型和数据规模在你当前机器上都属于比较“轻量级”的范围（树模型 + 几十万样本）。 -->