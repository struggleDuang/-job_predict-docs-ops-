#!/usr/bin/env bash

##
## 批量训练 & 对比「非 RAG」算法（显式命令版，不含 RAG）
##
## 涵盖算法：
##   - XGBoost / LightGBM / MLP（单阶段回归，含/不含 log1p）
##   - 两阶段 LightGBM（分类 + 回归）
##   - ORA-like（TF-IDF + per-user 检索 + 加权均值 + 回归回退）
##   - ORA-like + OpenAI 推理
##
## RAG 实验单独跑：  ./run_rag_only.sh  （避免与上述基线混在一起对比）
##
## 使用前：
##   - 先激活环境：  conda activate job_predict
##   - 默认数据：     data/eagle_data.parquet
##
## 用法：
##   ./run_baselines.sh              # 默认 Top-K=10
##   ./run_baselines.sh 10           # 指定 Top-K=10
##   ./run_baselines.sh 8            # 指定 Top-K=8（不用 Top-K 可传 0）
##

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

########################
## 1. 公共参数（所有实验共享）
########################

# 第一个参数：Top-K 特征数（默认 10）；传 0 表示不使用 Top-K 筛选
TOP_K="${1:-10}"

# 数据文件（默认：Eagle 数据集，支持 .parquet / .csv.bz2 / .csv）
DATA="data/eagle_data.parquet"

# 所有实验共享参数：数据 + sacct 映射 + 划分比例 + 随机种子
# 所有实验共享参数：传 0 则不加 Top-K
if [[ "$TOP_K" != "0" ]]; then
  COMMON="--top-k-features $TOP_K --data $DATA --use-sacct-mapping --val-size 0.1 --test-size 0.2 --seed 42"
else
  COMMON="--data $DATA --use-sacct-mapping --val-size 0.1 --test-size 0.2 --seed 42"
fi

echo "============================================="
echo "批量训练基线 & 增强模型 (数据: $DATA, Top-K: ${TOP_K})"
echo "============================================="

########################
## 2. 单阶段基线回归（无 log1p）
########################

echo
echo ">>> [BASE] XGBoost / LightGBM / MLP（target-transform=none）"
echo "-----------------------------------------------------"

# XGBoost baseline（无 log1p）
python train.py \
  $COMMON \
  --model xgboost \
  --target-transform none \
  --output-dir ./models_baseline_xgboost_none

# LightGBM baseline（无 log1p）
python train.py \
  $COMMON \
  --model lightgbm \
  --target-transform none \
  --output-dir ./models_baseline_lightgbm_none

# MLP baseline（无 log1p）
python train.py \
  $COMMON \
  --model mlp \
  --target-transform none \
  --output-dir ./models_baseline_mlp_none

########################
## 3. 单阶段回归 + log1p 目标变换
########################

echo
echo ">>> [LOG1P] XGBoost / LightGBM（target-transform=log1p）"
echo "-----------------------------------------------------"

# XGBoost + log1p
python train.py \
  $COMMON \
  --model xgboost \
  --target-transform log1p \
  --output-dir ./models_baseline_xgboost_log1p

# LightGBM + log1p（推荐）
python train.py \
  $COMMON \
  --model lightgbm \
  --target-transform log1p \
  --output-dir ./models_baseline_lightgbm_log1p

# 备注：MLP + log1p 在当前配置下数值不稳定，先不作为主推 baseline，如需可自行加：
# python train.py \
#   $COMMON \
#   --model mlp \
#   --target-transform log1p \
#   --output-dir ./models_baseline_mlp_log1p

########################
## 4. 两阶段 LightGBM（分类 + 回归）
########################

echo
echo ">>> [TWO-STAGE] LightGBM + log1p + 两阶段分类+回归"
echo "-----------------------------------------------------"

python train.py \
  $COMMON \
  --model lightgbm \
  --target-transform log1p \
  --two-stage \
  --output-dir ./models_lgb_log1p_two_stage

########################
## 5. ORA-like（TF-IDF + per-user 检索 + 加权均值 + 回归回退）
########################

echo
echo ">>> [ORA-like] LightGBM + log1p + ORA-like（启发式，无 OpenAI）"
echo "-----------------------------------------------------"

python train.py \
  $COMMON \
  --model lightgbm \
  --target-transform log1p \
  --ora-like \
  --ora-top-k 5 \
  --ora-sim-threshold 0.85 \
  --output-dir ./models_lgb_log1p_ora_heuristic

echo
echo ">>> [ORA-like + OpenAI] LightGBM + log1p + ORA-like（命中时调用 OpenAI 推理）"
echo "-----------------------------------------------------"
echo "注意：需安装 openai 包（pip install openai）并导出 OPENAI_API_KEY；否则会自动回退到 heuristic。"

python train.py \
  $COMMON \
  --model lightgbm \
  --target-transform log1p \
  --ora-like \
  --ora-top-k 5 \
  --ora-sim-threshold 0.85 \
  --ora-reasoner openai \
  --ora-openai-model gpt-4o-mini \
  --output-dir ./models_lgb_log1p_ora_openai

echo
echo "============================================="
echo "全部训练完成，开始统一对比测试集表现（仅非 RAG 算法）"
echo "============================================="

########################
## 6. 测试集对比（统一 compare_models，不含 RAG）
########################

python compare_models.py \
  --data "$DATA" \
  --use-sacct-mapping \
  --sample-from test \
  --test-size 0.2 \
  --val-size 0.1 \
  --min-true-runtime 60 \
  --num-samples 2000 \
  --model-dirs \
    ./models_baseline_xgboost_none \
    ./models_baseline_lightgbm_none \
    ./models_baseline_mlp_none \
    ./models_baseline_xgboost_log1p \
    ./models_baseline_lightgbm_log1p \
    ./models_lgb_log1p_two_stage \
    ./models_lgb_log1p_ora_heuristic \
    ./models_lgb_log1p_ora_openai

echo
echo "全部完成。RAG 单独跑： ./run_rag_only.sh ；再对比时可把 RAG 目录加入 compare_models 的 --model-dirs。"

