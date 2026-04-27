# 模型训练所需的 sacct 字段清单

根据 `company_sacct_loader.py` 和 `predictor.py` 的代码分析，以下是模型训练和预测所需的 sacct 字段。

## 必需字段（核心字段，必须提供）

| sacct 字段名 | 说明 | 用途 | 示例值 |
|------------|------|------|--------|
| **ReqCPUS** | 请求的CPU核心数 | 数值特征 | `8`, `16`, `32` |
| **ReqMem** | 请求的内存 | 数值特征（会被转换为MB） | `30M`, `2G`, `1024M` |
| **TimelimitRaw** | 时间限制（秒） | 数值特征 | `3600`, `7200` |
| **User** | 用户名 | 类别特征 | `user001`, `john` |
| **Partition** | 分区名称 | 类别特征 | `gpu`, `cpu`, `highmem` |
| **Submit** | 提交时间 | 提取时间特征（小时、星期几等） | `2024-01-15T10:30:00` |
| **ElapsedRaw** | 实际运行时长（秒） | **目标变量**（用于训练） | `1800`, `3600` |

## 可选字段（推荐提供，缺失会填充默认值）

| sacct 字段名 | 说明 | 默认值 | 用途 |
|------------|------|--------|------|
| **ReqNodes** | 请求的节点数 | `NaN` | 数值特征 |
| **Group** | 用户组 | `"unknown"` | 类别特征 |
| **Account** | 账户名 | `"unknown"` | 类别特征 |
| **QOS** | 服务质量 | `"unknown"` | 类别特征 |
| **JobName** | 作业名称 | `"unknown"` | 类别特征 |
| **State** | 作业状态 | - | 用于过滤（通常只保留 `COMPLETED`） |

## 从 sacct 导出数据的命令示例

```bash
# 导出所有必需字段（推荐）
sacct -S 2024-01-01 -E 2024-12-31 \
  --format=JobID,User,Group,Account,Partition,QOS,JobName,State,ReqCPUS,ReqNodes,ReqMem,TimelimitRaw,Submit,ElapsedRaw \
  --parsable2 \
  > job_history.csv

# 或者使用管道分隔符（与代码中的格式一致）
sacct -S 2024-01-01 -E 2024-12-31 \
  --format=JobID,User,Group,Account,Partition,QOS,JobName,State,ReqCPUS,ReqNodes,ReqMem,TimelimitRaw,Submit,ElapsedRaw \
  --parsable2 --delimiter='|' \
  > job_history.csv
```

## 字段说明

### 1. 数值特征（直接使用）
- `ReqCPUS`: 整数，表示请求的CPU核心数
- `ReqNodes`: 整数，表示请求的节点数（可选）
- `ReqMem`: 字符串格式，如 `"30M"`, `"2G"`, `"1024K"`，代码会自动转换为MB
- `TimelimitRaw`: 整数，表示时间限制（秒）

### 2. 类别特征（会被编码）
- `User`, `Group`, `Account`, `Partition`, `QOS`, `JobName`: 字符串，会被 label-encode

### 3. 时间特征（从 Submit 提取）
- `submit_hour`: 提交时间的小时（0-23）
- `submit_dow`: 星期几（0=周一，6=周日）
- `is_weekend`: 是否周末（0或1）

### 4. 动态特征（需要历史数据）
- `user_last10_mean_elapsed`: 同一用户过去10个作业的平均运行时长
  - **注意**: 这个特征需要按 `Submit` 时间排序后计算，避免数据泄漏
  - 如果公司数据是按时间顺序的，代码会自动计算
  - 如果用于预测新作业，需要从历史表中查询该用户的历史作业

### 5. 目标变量
- `ElapsedRaw`: 实际运行时长（秒），用于训练模型

## 数据格式要求

1. **文件格式**: CSV，使用管道符 `|` 分隔（`--delimiter='|'`）
2. **编码**: UTF-8
3. **必需过滤**: 
   - 只保留 `State == "COMPLETED"` 的作业（代码会自动过滤）
   - 只保留 `ElapsedRaw > 0` 的作业（代码会自动过滤）

## 最小字段集（如果某些字段不可用）

如果某些可选字段不可用，可以使用以下最小字段集：

```bash
sacct -S 2024-01-01 -E 2024-12-31 \
  --format=JobID,User,Partition,ReqCPUS,ReqMem,TimelimitRaw,Submit,ElapsedRaw,State \
  --parsable2 --delimiter='|' \
  > job_history.csv
```

代码会自动将缺失的字段填充为默认值（`NaN` 或 `"unknown"`）。

## 验证数据格式

导出后，可以用以下 Python 代码验证：

```python
import pandas as pd

df = pd.read_csv('job_history.csv', sep='|')
print("字段列表:", df.columns.tolist())
print("数据行数:", len(df))
print("必需字段检查:")
required = ['ReqCPUS', 'ReqMem', 'TimelimitRaw', 'User', 'Partition', 'Submit', 'ElapsedRaw']
for col in required:
    print(f"  {col}: {'✓' if col in df.columns else '✗'}")
```

