# Slurm / MetaStack 接入说明（模板）

## 1. 目的

本文件用于说明 `job_predict` 在公司 Slurm / MetaStack 环境中的接入步骤、配置项、压测方法与回滚流程。  
请勿在此文件写入真实密钥、真实内网地址或账号密码。

## 2. 关键路径

- 线上预测配置目录（示例）：`/opt/slurm18/etc/luaconfig/predictor_v/`
- 线上配置文件（示例）：`/opt/slurm18/etc/luaconfig/predictor_v/configuration`
- 批量提交脚本（示例）：`/opt/slurm18/etc/submit.sh`

## 3. 预测方法切换

在配置中通过 `prediction == N` 选择模型策略（示例）：

- `2`: two-stage
- `3`: two-stage_top10
- `4`: lightgbm_top10
- `5`: xgboost_top10

> 实际编号以线上配置为准，若变更请同步更新本文。

## 4. 压测复现步骤

```bash
# 提交批量作业（例如100个for循环作业）
sbatch submit.sh

# 测提交总耗时，屏蔽标准输出干扰
time bash submit.sh > /dev/null
```

建议记录：

- 测试时间
- prediction 编号
- `real` 耗时
- 测试批次作业数量
- 测试节点负载状态（低/中/高）

## 5. 本项目已记录样例

- `prediction == 2`（two-stage）：`real 0m13.118s`
- `prediction == 3`（two-stage_top10）：`real 0m13.013s`
- `prediction == 4`（lightgbm_top10）：`real 0m5.673s`
- `prediction == 5`（xgboost_top10）：`real 0m12.637s`

## 6. 回滚流程（模板）

1. 记录当前生效 prediction 值。  
2. 修改为回滚目标值（例如 `4`）。  
3. reload/restart 对应服务（按现场规范执行）。  
4. 用 `time bash submit.sh > /dev/null` 做最小验证。  
5. 在值班群同步“已回滚 + 验证结果”。

## 7. 交接注意事项

- 生产配置原文件可线下传输，不建议直接进 Git 仓库。
- 仓库仅存放模板文件：`configuration.template`、`submit.sh.example`。
- 如需共享真实配置，先做脱敏版本并二次校验。
