#!/usr/bin/env bash

##
## 仅运行 RAG 主实验（与基线/ORA-like 等分离，便于单独对比）
##
## 依赖：
##   - conda activate job_predict
##   - 本地 ollama serve，并已 pull bge-m3、qwen2.5:14b
##
## 概念（建库 ≠ 训练）：
##   - 建库：把训练集做成向量索引供检索，不参与回归训练；建库数据越多，检索越准，RAG 效果越好
##   - 预测条数：只影响「对多少条测试样本算 RAG 指标」；少量预测（如 1000/2000）即可完整看 RAG 结果
##
## 建库条数（RAG_INDEX_MAX_ROWS）：
##   - 默认 50000：折中速度与效果，要突出 RAG 效果建议尽量大（如 100000 或 0=全量）
##   - 0 = 不限制，用全部训练集建库（耗时会很长，适合追求最好效果）
##   - 示例：RAG_INDEX_MAX_ROWS=100000 ./run_rag_only.sh
##
## 预测阶段条数（RAG_MAX_TEST）：
##   - 默认 1000：少量预测即可看完整 RAG 指标（命中率、MAE 等），跑完快
##   - 示例：RAG_MAX_TEST=2000 ./run_rag_only.sh
##
## 用法（与 run_baselines.sh 一致）：
##   ./run_rag_only.sh        # 默认 Top-K=10，回归+建库/检索都用重要性前 10 特征
##   ./run_rag_only.sh 10     # 指定 Top-K=10
##   ./run_rag_only.sh 0      # 不使用 Top-K，用全部特征
##

# set -euo pipefail

# ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# cd "$ROOT_DIR"

# # DATA="data/eagle_data.parquet"
# DATA="data/job_record.csv"
# # 与 run_baselines.sh 一致：使用重要性 Top-K 特征（默认 10），传 0 表示不限制
# TOP_K="${1:-10}"
# if [[ "$TOP_K" != "0" ]]; then
#   COMMON="--top-k-features $TOP_K --data $DATA --use-sacct-mapping --val-size 0.1 --test-size 0.2 --seed 42"
# else
#   COMMON="--data $DATA --use-sacct-mapping --val-size 0.1 --test-size 0.2 --seed 42"
# fi

# # 建库条数：越大 RAG 效果越好；0 = 全量（耗时长）
# RAG_INDEX_MAX_ROWS="${RAG_INDEX_MAX_ROWS:-50000}"
# # 预测阶段条数：少量即可看完整 RAG 指标，默认 1000 跑完快
# RAG_MAX_TEST="${RAG_MAX_TEST:-1000}"

# # 每次从干净 Chroma 目录开始，避免 Chroma 旧索引导致 "Error finding id"
# CHROMA_DIR="./chroma_ora"
# if [ -d "$CHROMA_DIR" ]; then
#   echo "[RAG] 清空旧向量库目录: $CHROMA_DIR"
#   rm -rf "$CHROMA_DIR"
# fi

# echo "============================================="
# echo "仅运行 RAG 主实验 (数据: $DATA, Top-K: ${TOP_K})"
# echo "  建库: ${RAG_INDEX_MAX_ROWS} 条 (0=全量) | 预测阶段: $RAG_MAX_TEST 条"
# echo "============================================="

# # train.py 中 --ora-index-max-rows 0 或未传 = 全量建库
# python train.py \
#   $COMMON \
#   --model lightgbm \
#   --target-transform log1p \
#   --ora-like \
#   --ora-backend chroma \
#   --ora-main-exp \
#   --ora-top-k 7 \
#   --ora-sim-threshold 0.85 \
#   --ora-ollama-llm qwen2.5:14b \
#   --ora-ollama-embed bge-m3 \
#   --ora-chroma-dir ./chroma_ora \
#   --ora-chroma-collection jobs_rag \
#   --ora-index-max-rows "$RAG_INDEX_MAX_ROWS" \
#   --ora-rag-max-test "$RAG_MAX_TEST" \
#   --output-dir ./models_lgb_log1p_rag_chroma

# echo
# echo "RAG 实验完成。可与基线对比："
# echo "  python compare_models.py --data $DATA --data-type slurm --use-sacct-mapping \\"
# echo "    --sample-from test --test-size 0.2 --val-size 0.1 --num-samples 2000 \\"
# echo "    --model-dirs ./models_baseline_lightgbm_log1p ./models_lgb_log1p_rag_chroma"


set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

# 默认数据集：你可以在这里在 Eagle / 公司数据之间切换
# DATA="data/eagle_data.parquet"
DATA="${DATA:-data/job_record.csv}"

# 与 run_baselines.sh 一致：使用重要性 Top-K 特征（默认 10），传 0 表示不限制
TOP_K="${1:-10}"

# 根据 DATA 决定使用哪种 loader：
# - 若是 job_record.csv → 走 CompanyJobRecordLoader（--data-type company），不再使用 sacct-mapping
# - 否则保持原有行为（Eagle/HPC2N + --use-sacct-mapping）
if [[ "$TOP_K" != "0" ]]; then
  if [[ "$DATA" == *"job_record.csv" ]]; then
    COMMON="--top-k-features $TOP_K --data $DATA --data-type company --val-size 0.1 --test-size 0.2 --seed 42"
  else
    COMMON="--top-k-features $TOP_K --data $DATA --use-sacct-mapping --val-size 0.1 --test-size 0.2 --seed 42"
  fi
else
  if [[ "$DATA" == *"job_record.csv" ]]; then
    COMMON="--data $DATA --data-type company --val-size 0.1 --test-size 0.2 --seed 42"
  else
    COMMON="--data $DATA --use-sacct-mapping --val-size 0.1 --test-size 0.2 --seed 42"
  fi
fi

# 建库条数：越大 RAG 效果越好；0 = 全量（耗时长）
RAG_INDEX_MAX_ROWS="${RAG_INDEX_MAX_ROWS:-50000}"
# 预测阶段条数：少量即可看完整 RAG 指标，默认 1000 跑完快
RAG_MAX_TEST="${RAG_MAX_TEST:-1000}"

# 每次从干净 Chroma 目录开始，避免 Chroma 旧索引导致 "Error finding id"
CHROMA_DIR="./chroma_ora"
if [ -d "$CHROMA_DIR" ]; then
  echo "[RAG] 清空旧向量库目录: $CHROMA_DIR"
  rm -rf "$CHROMA_DIR"
fi

echo "============================================="
echo "仅运行 RAG 主实验 (数据: $DATA, Top-K: ${TOP_K})"
echo "  建库: ${RAG_INDEX_MAX_ROWS} 条 (0=全量) | 预测阶段: $RAG_MAX_TEST 条"
echo "============================================="

# train.py 中 --ora-index-max-rows 0 或未传 = 全量建库
python train.py \
  $COMMON \
  --model lightgbm \
  --target-transform log1p \
  --ora-like \
  --ora-backend chroma \
  --ora-main-exp \
  --ora-top-k 7 \
  --ora-sim-threshold 0.85 \
  --ora-ollama-llm qwen2.5:14b \
  --ora-ollama-embed bge-m3 \
  --ora-chroma-dir ./chroma_ora \
  --ora-chroma-collection jobs_rag \
  --ora-index-max-rows "$RAG_INDEX_MAX_ROWS" \
  --ora-rag-max-test "$RAG_MAX_TEST" \
  --output-dir ./models_company_lgb_log1p_rag_chroma

echo
echo "RAG 实验完成。可与基线对比："
if [[ "$DATA" == *"job_record.csv" ]]; then
  echo "  python compare_models.py --data $DATA --data-type company \\"
  echo "    --sample-from test --test-size 0.2 --val-size 0.1 --num-samples 2000 \\"
  echo "    --model-dirs ./models_company_lightgbm_log1p_company ./models_company_lgb_log1p_rag_chroma"
else
  echo "  python compare_models.py --data $DATA --data-type slurm --use-sacct-mapping \\"
  echo "    --sample-from test --test-size 0.2 --val-size 0.1 --num-samples 2000 \\"
  echo "    --model-dirs ./models_baseline_lightgbm_log1p ./models_lgb_log1p_rag_chroma"
fi



