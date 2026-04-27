#!/bin/bash

# =================================================================
# 脚本名称: run_leader_report.sh
# 描述: 自动运行领导汇报版评估脚本，对比多个模型的性能。
# =================================================================

# 1. 配置路径 (如果是在刚才拷贝的 /home/donghang/sg 目录下，请确保路径正确)
PROJECT_DIR="$(pwd)"
DATA_PATH="data/job_record.csv"
OUTPUT_DIR="./leader_report"

echo "开始执行领导汇报生成脚本..."
echo "当前目录: $PROJECT_DIR"

# 2. 检查数据文件是否存在
if [ ! -f "$DATA_PATH" ]; then
    echo "❌ 错误: 找不到数据文件 $DATA_PATH"
    echo "请检查路径是否正确。"
    exit 1
fi

# 3. 执行评估指令
python generate_leader_report.py \
  --data "$DATA_PATH" \
  --data-type company \
  --model-dirs \
    ./models_company_lightgbm_log1p_company \
    ./models_company_lightgbm_log1p_company_top10 \
    ./models_company_xgboost_log1p_company \
    ./models_company_xgboost_log1p_company_top10 \
    ./models_company_two-stage_log1p_company \
    ./models_company_two-stage_log1p_company_top10 \
    ./models_company_lightgbm_log1p_company_asym \
    ./models_company_mlp_none_company \
    ./models_company_mlp_none_company_top10 \
    ./models_company_lgb_log1p_rag_chroma \
  --model-names \
    "LightGBM" \
    "LightGBM_top10" \
    "XGBoost" \
    "XGBoost_top10" \
    "Two-stage" \
    "Two-stage_top10" \
    "LightGBM-Asym" \
    "Mlp" \
    "Mlp_top10" \
    "RAG" \
  --test-size 0.2 \
  --seed 42 \
  --accuracy-threshold 20.0 \
  --output-dir "$OUTPUT_DIR"

# 4. 检查执行结果
if [ $? -eq 0 ]; then
    echo "================================================="
    echo "✅ 报告生成成功！"
    echo "结果已保存至: $OUTPUT_DIR"
    echo "================================================="
else
    echo "❌ 脚本执行失败，请检查上方报错信息。"
fi
