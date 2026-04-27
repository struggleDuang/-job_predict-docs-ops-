# 快速模型对比指南

## 目标

对比不同模型方案在相同测试样本上的**具体预测值**，而不仅仅是指标（MAE、RMSE等）。

## 使用步骤

### 步骤 1：训练模型（确保使用相同的数据格式）

**训练传统模型（sacct-mapping）：**
```bash
# XGBoost
python train.py \
  --data data/eagle_data.parquet \
  --data-type slurm \
  --model xgboost \
  --use-sacct-mapping \
  --output-dir ./models_xgb_sacct

# LightGBM
python train.py \
  --data data/eagle_data.parquet \
  --data-type slurm \
  --model lightgbm \
  --use-sacct-mapping \
  --output-dir ./models_lgb_sacct

# MLP
python train.py \
  --data data/eagle_data.parquet \
  --data-type slurm \
  --model mlp \
  --use-sacct-mapping \
  --output-dir ./models_mlp_sacct

# 两阶段 LightGBM
python train.py \
  --data data/eagle_data.parquet \
  --data-type slurm \
  --model lightgbm \
  --use-sacct-mapping \
  --two-stage \
  --output-dir ./models_twostage_sacct
```

### 步骤 2：运行对比脚本

```bash
python compare_models.py \
  --data data/eagle_data.parquet \
  --data-type slurm \
  --use-sacct-mapping \
  --num-samples 10 \
  --model-dirs ./models_xgb_sacct ./models_lgb_sacct ./models_mlp_sacct ./models_twostage_sacct
```

### 步骤 3：查看结果

**终端输出：**
- 预测结果对比表（每条样本的真实值 vs 各模型预测值）
- 统计汇总（MAE、MAPE、RMSE等）
- 最佳模型标识

**CSV 文件：**
- `model_comparison_results.csv`：详细的预测值和误差

## 输出示例

```
预测结果对比表
================================================================================
样本# | 真实值(秒) | 真实值(格式化) | XGBoost预测(秒) | XGBoost误差(秒) | ...
------|-----------|---------------|----------------|----------------|----
1     | 3600.0    | 1.00小时      | 3450.2         | 149.8          | ...
2     | 7200.0    | 2.00小时      | 7100.5         | 99.5           | ...
...

统计汇总
================================================================================
模型              | 平均绝对误差(MAE) | 平均相对误差(%) | 最大误差 | 最小误差 | RMSE
------------------|------------------|----------------|----------|----------|-----
XGBoost           | 125.50           | 3.45           | 450.20   | 5.30     | 180.25
LightGBM          | 118.30           | 3.12           | 420.10   | 4.80     | 175.60
MLP               | 135.20           | 3.78           | 480.50   | 6.20     | 195.30
两阶段-LightGBM   | 110.80           | 2.95           | 400.00   | 4.50     | 170.15

最佳模型（MAE最小）: 两阶段-LightGBM
  平均绝对误差: 110.80 秒
  平均相对误差: 2.95%
```

## RAG/ORA-like 模型对比

RAG 和 ORA-like 模型需要特殊处理（向量库、Ollama服务），当前对比脚本暂不支持。

**手动对比方法：**

1. **运行 RAG 预测**：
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
     --max-rows 50000
   ```

2. **从日志中提取预测值**：
   - RAG 预测结果会在训练日志中显示
   - 或者修改代码保存预测结果到文件

3. **手动添加到对比表**：
   - 打开 `model_comparison_results.csv`
   - 添加 RAG 预测列
   - 计算误差并对比

## 常见问题

### Q: 提示"特征格式不匹配"
**A:** 确保：
- 训练时使用了 `--use-sacct-mapping`，对比时也要用 `--use-sacct-mapping`
- 训练时没用 `--use-sacct-mapping`，对比时也不要加这个参数

### Q: 如何对比更多样本？
**A:** 增加 `--num-samples` 参数：
```bash
--num-samples 50  # 对比50条样本
```

### Q: 如何对比不同训练结果？
**A:** 使用 `--model-dirs` 指定多个目录：
```bash
--model-dirs ./models_v1 ./models_v2 ./models_v3
```

### Q: 如何固定测试样本？
**A:** 使用 `--seed` 参数（默认42）：
```bash
--seed 42  # 固定随机种子，确保每次选择相同的样本
```
