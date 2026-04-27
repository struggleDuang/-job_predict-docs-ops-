# RAG + Ollama/Qwen 推理完整工作流程详解

## 一、文档数量变化机制（在线更新）

**是的，文档数量会动态增长！** 这是 RAG 的"在线更新"机制：

### 初始状态（建库阶段）
- 训练集数据（例如 10,000 条）→ 全部写入 Chroma
- 此时向量库有 **10,000 条文档**

### 在线更新阶段（测试集预测时）
- 对每条测试样本：
  1. 先做预测（检索 + LLM 推理 或 回退到回归）
  2. **预测完成后**，把这条测试样本的**真实运行时长**也写入向量库
  3. 后续测试样本就能检索到这条"刚完成"的作业

### 最终状态
- 初始：10,000 条（训练集）
- 最终：10,000 + 测试集条数（例如 10,000 + 1,000 = 11,000 条）

**这就是"在线更新"的含义**：向量库会随着作业完成而动态增长，模拟真实生产环境。

---

## 二、完整执行流程（以你的命令为例）

```bash
python train.py \
  --data data/eagle_data.parquet \
  --data-type slurm \
  --model lightgbm \
  --use-sacct-mapping \
  --ora-like \
  --ora-backend chroma \
  --ora-main-exp \
  --ora-index-max-rows 10000 \
  --ora-top-k 7 \
  --ora-sim-threshold 0.85 \
  --ora-ollama-llm qwen2.5:14b \
  --ora-ollama-embed bge-m3 \
  --ora-chroma-dir ./chroma_ora \
  --ora-chroma-collection jobs_rag
```

### 阶段 1：数据加载与预处理（[1/5] - [4/5]）

**1.1 加载数据**
```
加载了 11030377 条作业记录（sacct-like格式）
```
- 读取 `eagle_data.parquet`
- 转换为 sacct-like 格式（统一字段名）

**1.2 提取特征和目标**
- 静态特征：`req_cpus, req_nodes, req_mem_mb, timelimit_raw, partition_id, qos_id, job_name, user_id, ...`
- 动态特征：`user_last10_mean_elapsed`（用户历史均值）
- 目标：`ElapsedRaw`（真实运行时长，秒）

**1.3 数据划分（9:1，因为 `--ora-main-exp`）**
```
训练集: 9927339 (90.0%), 验证集: 0 (0.0%), 测试集: 1103038 (10.0%)
```
- **关键**：`--ora-main-exp` 强制 `train:test = 9:1`，无验证集
- 训练集：用于训练回退模型 + 构建向量库
- 测试集：用于在线预测 + 在线更新

**1.4 特征工程**
- LabelEncoder 编码分类特征
- StandardScaler 标准化数值特征

---

### 阶段 2：训练回退模型（[5/6]）

```
[5/6] 训练lightgbm模型（回退模型，用于 RAG/ORA-like 未命中时的预测）...
```

**为什么必须训练回退模型？**
- RAG 只在"命中"时用（相似度 ≥ 0.85）
- 未命中时，必须用传统模型预测
- 所以 LightGBM 是"兜底"方案

**训练过程：**
- 用全部训练集（9,927,339 条）训练 LightGBM
- 无验证集，所以不用 early-stopping
- 训练完成后，对测试集做一次"纯回归预测"（作为 fallback）

---

### 阶段 3：构建向量库（RAG-Chroma）

```
[RAG-Chroma] 构建向量库并进行在线检索预测（未命中回退到回归模型）...
[RAG-Chroma] 建库限制：仅使用前 10000/9927339 条训练数据（不影响回归训练）
```

**3.1 限制建库数据量（`--ora-index-max-rows 10000`）**
- 只取训练集前 10,000 条用于建库（快速验证）
- **不影响回归训练**（LightGBM 仍用全部训练集）

**3.2 文本化（Textualization）**
对每条训练数据，将元数据转换为 `name: value` 格式：

```
req_cpus: 4.0
req_nodes: 1.0
req_mem_mb: 16.0
timelimit_raw: 172800.0
partition_id: partition001
qos_id: qos_normal
job_name: my_job_123
```

**3.3 向量化（Embedding）**
- 调用 Ollama `/api/embeddings`，模型：`bge-m3`
- 输入：上述文本
- 输出：768 维向量（bge-m3 的维度）

**3.4 写入 Chroma**
- 存储内容：
  - `id`: `train_0`, `train_1`, ...
  - `document`: 文本化的元数据
  - `embedding`: 768 维向量
  - `metadata`: `{"user_id": "user0722", "runtime": 70.0, "split": "train"}`

**3.5 进度打印**
```
[RAG-Chroma] 建库进度: 5000/10000 (50.0%) | 耗时: 120.5s | 速度: 41.5 条/s
[RAG-Chroma] 向量库构建完成（共 10000 条，总耗时 240.8s，平均 41.5 条/s）
```

---

### 阶段 4：在线检索预测（对每条测试样本）

```
for i in range(len(X_test)):  # 遍历 1,103,038 条测试样本
```

#### 步骤 4.1：检索相似历史作业

**4.1.1 文本化查询样本**
```python
query_text = """
req_cpus: 8.0
req_nodes: 1.0
req_mem_mb: 32.0
timelimit_raw: 3600.0
partition_id: partition007
qos_id: qos_high
job_name: new_job_456
"""
```

**4.1.2 生成查询向量**
- 调用 Ollama `/api/embeddings`（bge-m3）
- 得到查询向量 `q_emb`（768 维）

**4.1.3 Chroma 检索（按 user_id 过滤 + Top-K）**
```python
col.query(
    query_embeddings=[q_emb],
    n_results=7,  # Top-K = 7
    where={"user_id": "user0722"},  # 只检索同一用户的历史
    include=["documents", "metadatas", "distances"],
)
```

**返回结果：**
- 7 条最相似的历史作业（同一用户）
- 每条包含：文档文本、metadata（含 runtime）、cosine distance

**4.1.4 计算相似度**
```python
similarity = 1.0 - cosine_distance
max_similarity = max([所有7条的相似度])
```

---

#### 步骤 4.2：判断是否命中

```python
if max_similarity >= 0.85:  # 阈值
    # 命中 → 用 LLM 推理
else:
    # 未命中 → 回退到 LightGBM 预测
```

---

#### 步骤 4.3A：命中 → LLM 推理（Qwen2.5:14b）

**4.3A.1 构建 Prompt**

```python
prompt = """
You predict SLURM job runtime in seconds.
Return ONLY one number (seconds). No other text.

Query job (name: value):
req_cpus: 8.0
req_nodes: 1.0
req_mem_mb: 32.0
timelimit_raw: 3600.0
partition_id: partition007
qos_id: qos_high
job_name: new_job_456

Similar historical jobs (name: value + true_runtime_seconds):
---
req_cpus: 8.0
req_nodes: 1.0
req_mem_mb: 32.0
timelimit_raw: 3600.0
partition_id: partition007
qos_id: qos_high
job_name: old_job_123
true_runtime_seconds: 2850.5
---
req_cpus: 8.0
req_nodes: 1.0
req_mem_mb: 16.0
timelimit_raw: 7200.0
partition_id: partition007
qos_id: qos_high
job_name: old_job_456
true_runtime_seconds: 3200.0
...
（共 7 条历史作业）

Output predicted runtime seconds as a single number.
"""
```

**4.3A.2 调用 Ollama LLM**
```python
POST http://localhost:11434/api/generate
{
    "model": "qwen2.5:14b",
    "prompt": "...",
    "stream": false,
    "options": {"temperature": 0.0}  # 确定性输出
}
```

**4.3A.3 解析 LLM 输出**
- LLM 可能返回：`"2850"` 或 `"The predicted runtime is 2850 seconds."`
- 用正则表达式提取第一个数字：`re.search(r"(-?\d+(?:\.\d+)?)", text)`
- 如果解析失败或数字异常（≤0 或非有限），回退到 LightGBM

**4.3A.4 返回预测值**
```python
predicted_runtime = 2850.5  # LLM 输出的秒数
```

---

#### 步骤 4.3B：未命中 → 回退到 LightGBM

```python
predicted_runtime = y_pred_test[i]  # LightGBM 的预测值
```

---

#### 步骤 4.4：在线更新（关键！）

**4.4.1 获取真实运行时长**
```python
true_runtime = y_test[i]  # 测试集的真实值（模拟"作业完成"）
```

**4.4.2 文本化 + 向量化**
- 将测试样本文本化（同步骤 4.1.1）
- 调用 Ollama embedding（bge-m3）生成向量

**4.4.3 写入 Chroma**
```python
col.add(
    ids=[f"test_{i}"],
    documents=[文本化的元数据],
    metadatas=[{
        "user_id": "user0722",
        "runtime": 2850.5,  # 真实运行时长
        "split": "test"
    }],
    embeddings=[768维向量]
)
```

**4.4.4 文档数量增长**
- 初始：10,000 条（训练集）
- 处理第 1 条测试样本后：10,001 条
- 处理第 2 条后：10,002 条
- ...
- 最终：10,000 + 1,103,038 = 1,113,038 条

**这就是"在线更新"**：后续测试样本可以检索到前面"刚完成"的作业！

---

### 阶段 5：评估与输出

**5.1 统计命中率**
```
[RAG-Chroma] 命中率: 65.23% (719234/1103038)
[RAG-Chroma] max_sim 统计: mean=0.9123, p90=0.9856
[RAG-Chroma] 预测+在线更新耗时: 12345.6s
```

**5.2 计算指标**
- 对测试集计算 MAE、RMSE、R²、P90/P95 等
- 这些指标是"混合预测"的结果：
  - 65.23% 来自 LLM 推理
  - 34.77% 来自 LightGBM 回退

**5.3 保存模型和可视化**
- 保存 LightGBM 模型（用于生产环境回退）
- 保存特征工程器
- 生成评估图表

---

## 三、关键设计点总结

### 1. 为什么必须训练回退模型？
- **命中率不是 100%**：相似度阈值 0.85，很多样本会未命中
- **LLM 可能失败**：解析错误、超时、输出异常
- **必须有兜底**：未命中/失败时用传统模型

### 2. 为什么用 9:1 划分？
- **论文主实验设置**：训练集用于建库，测试集模拟"在线预测"
- **无验证集**：RAG 不需要调参，直接评估

### 3. 为什么限制建库数据量（`--ora-index-max-rows`）？
- **全量建库太慢**：1,100 万条 × 每条 embedding 耗时 → 可能需要数天
- **快速验证**：先用 1 万条验证 pipeline 是否正常
- **不影响回归**：LightGBM 仍用全部训练集

### 4. 在线更新的意义
- **模拟生产环境**：真实场景中，作业完成后才知运行时长
- **动态学习**：后续预测可以利用"刚完成"的作业
- **论文复现**：符合 ORA 论文的"在线更新"机制

### 5. LLM 推理的具体实现
- **Prompt 设计**：明确指令 + 查询作业 + 历史作业（含真实运行时长）
- **温度=0**：确保输出确定性
- **数字解析**：正则提取第一个数字，失败则回退
- **异常处理**：非正数、无穷大 → 回退到 LightGBM

---

## 四、性能瓶颈与优化建议

### 当前瓶颈
1. **建库阶段**：每条 embedding 调用 Ollama（串行，慢）
2. **预测阶段**：每条测试样本都要：
   - 1 次 embedding（查询向量）
   - 1 次检索（Chroma）
   - 如果命中：1 次 LLM 生成
   - 1 次 embedding（在线更新）
   - 1 次写入（Chroma）

### 优化方向
1. **批量 embedding**：Ollama 支持批量，可以一次处理多条
2. **并行预测**：多线程/多进程处理测试集
3. **缓存**：相同 user_id 的查询可以复用 embedding
4. **异步更新**：在线更新可以异步进行，不阻塞预测

---

## 五、查看向量库内容

```bash
# 查看集合统计和预览
python view_chroma_db.py \
  --chroma-dir ./chroma_ora \
  --collection jobs_rag \
  --limit 10

# 列出所有集合
python view_chroma_db.py \
  --chroma-dir ./chroma_ora \
  --list
```

向量库位置：`./chroma_ora/chroma.sqlite3`（SQLite 数据库）
