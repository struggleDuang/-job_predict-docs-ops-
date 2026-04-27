# job_predict 代码与系统接入交接文档

## 1. 交接范围

本次交接分两部分，缺一不可：

1. **代码仓库部分**：`job_predict/` 全目录（训练、评估、推理、报表、RAG、文档）。
2. **公司系统接入部分（MetaStack/Slurm）**：线上配置文件、提交流程脚本、压测记录与方法。

---

## 2. 需要交接的文件与目录（完整清单）

## 2.1 代码目录（必须）

- `train.py`：统一训练入口（单阶段/两阶段/Top-K/RAG）。
- `predictor.py`：线上推理入口（单条/批量预测）。
- `models.py`：模型封装（XGBoost/LightGBM/MLP）。
- `feature_engineering.py`：特征工程（编码、缺失值、标准化）。
- `eval_practical.py`：落地口径指标计算（Practical）。
- `compare_models.py`：多模型同样本对比。
- `generate_leader_report.py`：领导汇报 CSV 生成。
- `company_sacct_loader.py`：公司/公开数据到 sacct-like 统一映射。
- `company_job_record_loader.py`：公司 `job_record.csv` 直连加载路径。
- `prepare_job_data.py`：固定宽度文本转 CSV。
- `ora_like.py`：ORA-like 检索增强（TF-IDF）。
- `ora_rag_chroma.py`：RAG（Chroma + Ollama + online update）。

文档与运行脚本：
- `README.md`
- `TRAINING_GUIDE.md`
- `ARCHITECTURE.md`
- `required_sacct_fields.md`
- `RUNBOOK_BASELINES.md`
- `RUNBOOK_TOP_K.md`
- `RAG_WORKFLOW.md`
- `run_baselines.sh`
- `run_rag_only.sh`
- `run_leader_report.sh`

结果与报表目录（建议一起打包给同事复核）：
- `leader_report/`
- 关键模型目录：`models_*`（至少保留主力模型与对比模型）
- `model_comparison_results.csv`（如存在）

## 2.2 系统接入文件（必须，代码仓外）

以下文件通常不在 `job_predict` 仓库内，但必须纳入交接清单：

- Slurm 预测配置：
  - `/opt/slurm18/etc/luaconfig/predictor_v/configuration`
- 提交压测脚本：
  - `/opt/slurm18/etc/submit.sh`（或你实际使用路径）
- 相关运行日志/命令记录：
  - 建议导出到 `job_predict/docs/ops/` 目录归档（见第7节）

---

## 3. 关键文件作用与用法（给接手同事）

## 3.1 训练主流程：`train.py`

作用：
- 自动识别数据类型（SWF/SLURM/company）。
- 支持 `--use-sacct-mapping` 统一字段口径。
- 支持单阶段回归、两阶段、Top-K、RAG 分支。
- 输出模型文件与评估结果。

常用命令（公司数据）：

```bash
python train.py \
  --data data/job_record.csv \
  --data-type company \
  --model lightgbm \
  --target-transform log1p \
  --val-size 0.1 --test-size 0.2 \
  --output-dir ./models_company_lightgbm_log1p_company
```

## 3.2 线上推理：`predictor.py`

作用：
- 加载 `model.pkl + feature_engineer.pkl + training_meta.pkl`。
- 接受 sacct-like 字段，输出预测运行时长（秒/分钟）。

最小示例：

```python
from predictor import JobRuntimePredictionService
svc = JobRuntimePredictionService(model_dir="./models_company_lightgbm_log1p_company")
pred = svc.predict({
    "ReqCPUS": 64,
    "ReqMem": "118400M",
    "Timelimit": "133:08:00",
    "Partition": "hfacnormal01",
    "User": "user_xxx"
})
print(pred)
```

## 3.3 落地评估：`eval_practical.py`

作用：
- 计算 practical 指标（分段阈值准确率、高估率、统一阈值覆盖率）。

输出：
- `evaluation_practical.txt`
- `evaluation_top100_medium_jobs.csv`

## 3.4 领导报表：`generate_leader_report.py`

作用：
- 生成可直接汇报的 CSV（分段准确率、误差、practical 汇总）。

命令：

```bash
python generate_leader_report.py \
  --data data/job_record.csv \
  --data-type company \
  --model-dir ./models_company_two-stage_log1p_company_top10 \
  --output-dir ./leader_report
```

---

## 4. 指标口径（交接必须讲清）

避免误解，交接时明确“两套指标并行”：

1. **Traditional**：MAE/RMSE/R2/MAPE/P50/P90/P95。
2. **Practical（业务口径）**：
   - 小作业（`<1分钟`）：误差 `<=10秒`
   - 中作业（`1分钟~1小时`）：误差 `<=10分钟`
   - 大作业（`>=1小时`）：误差 `<=2小时`

`leader_report/` 已有结果文件：
- `分段预测准确率_practical口径.csv`
- `落地实用准确率_practical口径.csv`
- `分段预测误差_分钟.csv`
- `分段预测准确率_百分比.csv`

---

## 5. MetaStack/Slurm 接入与压测交接

## 5.1 更改预测方法（线上配置）

配置文件：

```bash
sudo vi /opt/slurm18/etc/luaconfig/predictor_v/configuration
```

通过 `prediction == N` 切换策略（示例）：
- `2`：two-stage
- `3`：two-stage_top10
- `4`：lightgbm_top10
- `5`：xgboost_top10

## 5.2 提交压测方法（100个for循环作业）

```bash
sbatch submit.sh
time bash submit.sh > /dev/null
```

说明：
- `> /dev/null` 会丢弃 `submit.sh` 及其子进程（如 `sbatch`）标准输出，减少 I/O 干扰。
- 保留 `time` 的 `real` 时间用于比较不同预测方法接入后的端到端提交开销。

## 5.3 已验证结果（需写入交接记录）

- `prediction == 2`（two-stage）：`real 0m13.118s`
- `prediction == 3`（two-stage_top10）：`real 0m13.013s`
- `prediction == 4`（lightgbm_top10）：`real 0m5.673s`
- `prediction == 5`（xgboost_top10）：`real 0m12.637s`

结论：
- 在该批次测试中，`lightgbm_top10` 在线提交耗时最低。

---

## 6. 新同事最快上手流程（建议照做）

1. 安装依赖：

```bash
pip install -r requirements.txt
```

2. 先跑一个基线模型（确认训练链路正常）：

```bash
python train.py --data data/job_record.csv --data-type company --model lightgbm --target-transform log1p --output-dir ./models_quick_check
```

3. 生成领导报表（确认评估链路正常）：

```bash
python generate_leader_report.py --data data/job_record.csv --data-type company --model-dir ./models_quick_check --output-dir ./leader_report_quick_check
```

4. 再接入线上配置做 100 作业压测（确认系统链路正常）。

---

## 7. 交接打包建议（GitHub + 运维附件）

## 7.1 GitHub 仓库建议包含

- 源码 + 文档 + 运行脚本 + `leader_report/`（CSV结果）
- 不建议直接提交超大模型文件（按团队规范决定）

建议新增目录并放入运维记录：

- `docs/ops/slurm_metastack_handover.md`
- `docs/ops/submit_sh_example.sh`
- `docs/ops/configuration_example.txt`（脱敏后）

## 7.2 线下附件（若不能入库）

- 线上真实 `configuration`（含权限信息）
- 当前生产 `submit.sh`
- 多轮压测记录（时间、作业数、节点负载）
- 回滚说明（prediction 值如何切回）

---

## 8. 风险与注意事项

- 训练与线上字段必须一致（sacct-like 口径）。
- 两阶段与 RAG 路径在线耗时更高，建议按场景启用。
- 长尾作业样本少，评估时必须同时看样本量（count）和准确率。
- 报告必须同时展示 Traditional + Practical 两套指标，避免口径误解。

---

## 9. 交接确认清单（打勾用）

- [ ] 代码目录已完整交接（含文档、脚本、报表）
- [ ] 关键模型目录与版本说明已交接
- [ ] Slurm 配置文件路径与修改方法已交接
- [ ] `submit.sh` 与压测流程已交接
- [ ] 线上压测结果（prediction=2/3/4/5）已归档
- [ ] 回滚策略已交接
- [ ] 接手同事完成一次复现（训练+报表+线上压测）

