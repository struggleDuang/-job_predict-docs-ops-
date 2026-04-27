# 运行说明：数据处理过滤 runtime≤0 + 定 Top-K 再训练

## 已做的改动

1. **数据处理阶段统一过滤 runtime≤0**
   - EAGLE：`company_sacct_loader.eagle_to_sacct_like()` 在转成 sacct 格式后，会过滤掉 `ElapsedRaw<=0` 或缺失的记录，并打印「已过滤 runtime<=0 或缺失: 移除 N 条，保留 M 条」。
   - 支持 EAGLE 的 `data/eagle_data.csv.bz2` / `.csv` / `.parquet`，训练与特征分析都用同一套数据路径即可。

2. **特征重要性 + 累计重要性**
   - `feature_analysis.py` 支持 `--use-sacct-mapping` 和 `--data`，与 `train.py` 使用同一套 sacct 特征，便于根据「Top-K 累计重要性」定 K（例如 8～12）。
   - 会输出 Top-5/8/10/12/15 的累计重要性百分比，并保存重要性表 CSV 和 PNG 图。

---

## 你需要执行的步骤

### 1. 跑特征重要性（定 K 用）

在项目根目录执行（与训练同数据、同 sacct 映射）：

```bash
# 使用 EAGLE 数据 + sacct 映射（与 train.py 一致），建议先跑这个
python feature_analysis.py --action importance \
  --dataset eagle \
  --model xgboost \
  --use-sacct-mapping \
  --data data/eagle_data.csv.bz2 \
  --max-rows 50000
```

若数据是 parquet：

```bash
python feature_analysis.py --action importance \
  --dataset eagle --model xgboost \
  --use-sacct-mapping \
  --data data/eagle_data.parquet \
  --max-rows 50000
```

**需要存下来的结果：**

- `./models/feature_importance_eagle_xgboost.png` — 特征重要性图  
- `./models/feature_importance_eagle_xgboost.csv` — 特征名 + importance，便于自己算累计  
- 终端里「Top-K 累计重要性」那一块：抄下来或截图，例如：
  - Top-5 / Top-8 / Top-10 / Top-12 / Top-15 各对应多少累计重要性（比例）
  - 根据「覆盖大部分重要性」选一个 K（常见 8～12），后面训练用

---

### 2. 根据累计重要性定 K

- 看终端输出或 CSV：例如 Top-8 累计 ~80%、Top-12 ~90%，则 K 可先取 8 或 10，再根据验证集/测试集表现微调。
- 定好 K 后记下来，下一步 `--top-k-features` 用这个值。

---

### 3. 训练（数据处理已过滤 runtime≤0，并启用 Top-K）

用**同一条数据**和 **K** 训练（示例 K=10）：

```bash
python train.py \
  --data data/eagle_data.csv.bz2 \
  --use-sacct-mapping \
  --model lightgbm \
  --target-transform log1p \
  --top-k-features 10 \
  --val-size 0.1 \
  --test-size 0.2 \
  --seed 42 \
  --output-dir ./models_lgb_log1p_top10
```

若用 parquet，把 `--data` 换成 `data/eagle_data.parquet` 即可；`--top-k-features` 换成你在上一步定的 K。

**需要存下来的结果：**

- `./models_lgb_log1p_top10/` 整个目录（或你起的输出目录名），尤其是：
  - 模型文件（如 `model.joblib`、`feature_engineer.joblib`、`training_meta.json` 等）
  - `evaluation_plots.png`（若有）
- 终端里最终指标（MAE、RMSE、R2、MAPE 等）可复制保存或截图

---

### 4. 对比测试（可选）

若要和其它模型目录一起对比：

```bash
python compare_models.py \
  --data data/eagle_data.csv.bz2 \
  --use-sacct-mapping \
  --sample-from test \
  --test-size 0.2 \
  --val-size 0.1 \
  --min-true-runtime 60 \
  --num-samples 2000 \
  --model-dirs ./models_lgb_log1p_top10
```

**需要存下来的结果：**

- 对比输出的表格或截图（各模型在同一测试集上的指标）

---

## 跑完后可以一起看的内容

1. **特征重要性**
   - `feature_importance_eagle_xgboost.png` + CSV  
   - Top-K 累计重要性那一小段输出（或你记下的 K 与对应比例）

2. **训练结果**
   - 输出目录里的模型和 `evaluation_plots.png`  
   - 终端里的 MAE/RMSE/R2/MAPE 等

3. **对比结果**（若跑了 compare_models）
   - 对比表或截图

把这些路径和关键数字/截图发给我，我们可以一起决定：
- K 是否合适（要不要试 8、10、12 各跑一次），以及  
- 是否要再调 `--min-true-runtime`、`--max-rows` 等。
