# SQLite数据训练指南

本指南详细介绍如何使用SQLite数据库中的股票数据进行Kronos模型的训练，包括数据预处理、tokenizer训练和predictor训练的完整流程。

## 目录

1. [概述](#概述)
2. [环境准备](#环境准备)
3. [数据预处理](#数据预处理)
4. [Tokenizer训练](#tokenizer训练)
5. [Predictor训练](#predictor训练)
6. [完整训练流程](#完整训练流程)
7. [故障排除](#故障排除)

## 概述

本项目提供了三个核心脚本来支持从SQLite数据库训练Kronos模型：

- **`qlib_data_preprocess_form_sqlite.py`**: 从SQLite数据库加载和预处理股票数据
- **`train_tokenizer_sqlite.py`**: 使用预处理后的数据训练tokenizer模型
- **`train_predictor_sqlite.py`**: 使用预处理后的数据训练predictor模型

## 环境准备

### 1. 依赖安装

确保安装了以下Python包：

```bash
pip install torch pandas numpy sqlite3 tqdm scikit-learn
```

### 2. 数据库准备

确保您的SQLite数据库位于正确位置：
```
/Users/dengmingfei/AI/Kronos/data/sqlite/stock_2023.db
```

数据库应包含名为`stock`的表，包含以下字段：
- `ts_code`: 股票代码
- `trade_date`: 交易日期
- `open`: 开盘价
- `high`: 最高价
- `low`: 最低价
- `close`: 收盘价
- `vol`: 成交量
- `amount`: 成交额

### 3. 配置文件

确保`config_sqlite.py`配置文件存在并正确配置了以下参数：
- 时间范围设置（训练、验证、测试）
- 特征列表
- 模型超参数

## 数据预处理

### 脚本：`qlib_data_preprocess_form_sqlite.py`

#### 功能
- 从SQLite数据库加载原始股票数据
- 计算技术指标（如VWAP）
- 按时间范围分割数据（训练/验证/测试）
- 保存预处理后的数据为pickle文件

#### 使用方法

```bash
cd /Users/dengmingfei/AI/Kronos/finetune
python qlib_data_preprocess_form_sqlite.py
```

#### 输出文件
预处理完成后，将在`./data/processed_datasets/`目录下生成：
- `train_data.pkl`: 训练数据
- `val_data.pkl`: 验证数据
- `test_data.pkl`: 测试数据

#### 关键参数
- **数据库路径**: 默认为`/Users/dengmingfei/AI/Kronos/data/sqlite/stock_2023.db`
- **特征字段**: `['open', 'close', 'high', 'low', 'volume', 'vwap']`
- **时间范围**: 在`config_sqlite.py`中配置

#### 示例输出
```
Loading and processing data from SQLite database...
Found 4692 symbols in the database
Processing Symbols: 100%|████████████| 4692/4692 [00:45<00:00, 103.21it/s]
Successfully processed 4692 symbols with sufficient data

=== Data Summary ===
Total symbols: 4692
Date range: 2023-01-03 to 2023-12-29
```

## Tokenizer训练

### 脚本：`train_tokenizer_sqlite.py`

#### 功能
- 使用预处理后的SQLite数据训练简化版tokenizer
- 实现自编码器架构进行特征学习
- 支持分布式训练和模型保存

#### 使用方法

```bash
cd /Users/dengmingfei/AI/Kronos/finetune
python train_tokenizer_sqlite.py
```

#### 模型架构
- **编码器**: Linear(input_dim → 128) → ReLU → Linear(128 → 64) → ReLU → Linear(64 → 32)
- **解码器**: Linear(32 → 64) → ReLU → Linear(64 → 128) → ReLU → Linear(128 → input_dim)
- **损失函数**: MSE重构损失

#### 训练配置
- **批次大小**: 8（可在config中调整）
- **学习率**: 1e-4
- **优化器**: AdamW
- **调度器**: CosineAnnealingLR
- **训练轮数**: 5

#### 输出文件
- **模型文件**: `./outputs/models/tokenizer.pth`
- **训练日志**: `training.log`

#### 示例输出
```
[TRAIN] Pre-computing sample indices...
[TRAIN] Found 3754400 possible samples from 4692 valid symbols. Using 800 per epoch.
Creating model...
Starting training...
Epoch 0: 100%|████████████████| 100/100 [00:01<00:00, 79.32it/s, loss=0.2448]
Epoch 0: Train Loss: 70.7444, Val Loss: 3621.3486
Saved best model with val loss: 3621.3486
```

## Predictor训练

### 脚本：`train_predictor_sqlite.py`

#### 功能
- 使用预处理后的SQLite数据训练预测模型
- 实现LSTM架构进行时序预测
- 预测下一期股票收益率

#### 使用方法

```bash
cd /Users/dengmingfei/AI/Kronos/finetune
python train_predictor_sqlite.py
```

#### 模型架构
- **特征编码器**: Linear(input_dim → 128) → ReLU → Dropout → Linear(128 → 64)
- **时间编码器**: Linear(time_dim → 32) → ReLU → Linear(32 → 16)
- **LSTM层**: 2层LSTM，隐藏维度128
- **预测头**: Linear(128 → 64) → ReLU → Dropout → Linear(64 → 1)

#### 预测目标
模型预测下一期的收益率：`(price_t - price_t-1) / price_t-1`

#### 训练配置
- **批次大小**: 8
- **学习率**: 1e-4
- **优化器**: AdamW
- **损失函数**: MSE
- **梯度裁剪**: 最大范数1.0

#### 输出文件
- **模型文件**: `./outputs/models/predictor_sqlite/best_model.pth`
- **训练摘要**: `./outputs/models/predictor_sqlite/training_summary.json`
- **训练日志**: `predictor_training.log`

#### 示例输出
```
Train dataset size: 800
Validation dataset size: 400
Creating model...
Total parameters: 89,729
Trainable parameters: 89,729
Starting training...
Epoch 4: Train Loss: 35.6594, Val Loss: 6.8846, Time: 1.49s
Saved best model with val loss: 6.8846
Training completed!
```

## 完整训练流程

### 步骤1: 数据预处理
```bash
cd /Users/dengmingfei/AI/Kronos/finetune
python qlib_data_preprocess_form_sqlite.py
```

### 步骤2: 创建输出目录
```bash
mkdir -p ./outputs/models
```

### 步骤3: 训练Tokenizer
```bash
python train_tokenizer_sqlite.py
```

### 步骤4: 训练Predictor
```bash
python train_predictor_sqlite.py
```

### 验证训练结果
```bash
# 检查生成的文件
ls -la ./outputs/models/
ls -la ./outputs/models/predictor_sqlite/

# 查看训练日志
tail -n 20 training.log
tail -n 20 predictor_training.log
```

## 故障排除

### 常见问题

#### 1. 数据库连接错误
**错误**: `sqlite3.OperationalError: no such table: stock`
**解决**: 确认数据库路径正确，且包含`stock`表

#### 2. 内存不足
**错误**: `RuntimeError: CUDA out of memory`
**解决**: 
- 减小批次大小（在config中修改`batch_size`）
- 设置`num_workers=0`

#### 3. 配置属性缺失
**错误**: `AttributeError: 'Config' object has no attribute 'learning_rate'`
**解决**: 检查`config_sqlite.py`是否包含所有必需属性：
```python
self.learning_rate = 1e-4
self.weight_decay = 1e-5
self.tokenizer_path = f"{self.save_path}/tokenizer.pth"
```

#### 4. 数据集为空
**错误**: `Training dataset is empty!`
**解决**: 
- 确认数据预处理步骤已完成
- 检查时间范围配置是否与数据库中的日期匹配
- 验证数据库中是否有足够的数据

### 性能优化建议

1. **GPU加速**: 确保CUDA可用以加速训练
2. **批次大小**: 根据GPU内存调整批次大小
3. **数据加载**: 设置`pin_memory=True`（GPU训练时）
4. **多进程**: 谨慎使用`num_workers`，建议设为0避免问题

### 日志分析

#### Tokenizer训练日志
- 关注重构损失的下降趋势
- 验证损失应该稳定下降
- 检查是否保存了最佳模型

#### Predictor训练日志
- 监控训练损失和验证损失
- 注意梯度裁剪是否生效
- 确认模型参数数量合理

## 配置参数说明

### 关键配置项

```python
# 数据配置
feature_list = ['open', 'high', 'low', 'close', 'volume', 'vwap']
time_feature_list = ['minute', 'hour', 'weekday', 'day', 'month']

# 训练配置
batch_size = 8
learning_rate = 1e-4
weight_decay = 1e-5
epochs = 5

# 数据分割
train_time_range = ['2023-01-01', '2023-10-31']
val_time_range = ['2023-11-01', '2023-11-30']
test_time_range = ['2023-12-01', '2023-12-29']
```

## 总结

通过以上三个脚本，您可以完整地从SQLite数据库训练Kronos模型：

1. **数据预处理**：将原始数据转换为模型可用格式
2. **Tokenizer训练**：学习数据的特征表示
3. **Predictor训练**：训练最终的预测模型

每个步骤都有详细的日志输出和错误处理，确保训练过程的可观测性和稳定性。