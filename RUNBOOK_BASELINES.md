# run_baselines.sh 流程说明（从数据到评估）

## 命令示例

```bash
./run_baselines.sh 10   # 使用「重要性 Top-10」特征训练并对比所有基线
./run_baselines.sh 0    # 不使用 Top-K，使用全部特征
```

## 一、整体流程概览

1. **数据加载**：读 data/eagle_data.parquet，用 --use-sacct-mapping 转成 sacct-like 统一格式
2. **特征与目标**：CompanySacctLikeLoader.build_features_and_targets()，静态特征 + 动态特征（如用户历史作业数）
3. **划分**：验证 10%、测试 20%、其余训练；seed=42
4. **特征工程**：FeatureEngineer.fit_transform，编码、缺失值、标准化
5. **特征选择（Top-K）**：传 10 时用树模型算重要性，保留重要性最高的 K 个特征，所有模型都用这 K 个特征训练
6. **训练**：多种配置（无 log1p / log1p、单阶段 / 两阶段、ORA-like 等）
7. **评估**：测试集 MAE/RMSE/R2/MAPE 等，生成 evaluation_plots.png
8. **对比**：compare_models.py 在测试集抽样 2000 条（min-true-runtime 60），多模型对比并写 model_comparison_results.csv

## 二、Top-K 特征选择（./run_baselines.sh 10 时）

- 是的：会用「重要性前 10」的特征进行训练。
- 做法：先用一棵树（LightGBM 或 XGBoost）在全部特征上训练，用 feature_importances_ 取重要性最高的 K 个特征索引，对 train/val/test 统一切片；后续所有算法（XGBoost、LightGBM、MLP、两阶段、ORA-like）都只在这 K 个特征上训练。

## 三、训练完成后产出

- 各模型目录：*_model.pkl、feature_engineer.pkl、training_meta.pkl、evaluation_plots.png
- 每次训练会额外生成落地实用评估：evaluation_practical.txt（整体/小/中/大作业准确率、高估率）、evaluation_top100_medium_jobs.csv（前 100 条中等作业的真实/预测时长表）

## 四、落地目标与可选优化（预测略高于真实）

目标：例如 1 小时作业预测约 1 小时 10 分，5 分钟作业预测约 6 分钟，宁可略高估、不要严重低估。

可选做法：
1. **后处理系数（已实现）**：训练时加 `--overestimation-factor 1.1`，预测值会乘以 1.1；会写入 training_meta.pkl，predictor 加载后自动应用。
2. 非对称损失：训练时对低估加大惩罚（代码中曾有 asymmetric_mse_loss 思路，可按需启用）。
3. 评估指标：evaluation_practical.txt 中已有高估率、平均 pred/true 比值、按桶准确率（相对误差≤20% 为正确）。
