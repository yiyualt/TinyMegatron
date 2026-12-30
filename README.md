# TinyMegatron

从零实现一个分布式大模型训练框架。参考 [Megatron Core](https://github.com/NVIDIA/Megatron-LM) 和 [DeepSpeed ZeRO](https://deepspeed.readthedocs.io/en/latest/zero3.html)，从单卡 `train_step()` 开始，每次增加一个特性，通过对照实验验证训练结果和性能变化。

## 单卡基础训练

[train_step()](basic_training/train.py) 接收形状为 `[B, S + 1]` 的等长、无填充 token 序列（`torch.long`）。每条样本用前 S 个位置预测后 S 个位置。一次调用更新一次参数，返回更新前的平均交叉熵和 `B × S` 个预测位置的计数。

可选参数 `micro_batch_size` 限制每次前向处理的样本数。默认整批训练。开启梯度累积后，每个小批次的交叉熵总和都除以整步的预测 token 数，再反向传播。所有小批次完成后只更新一次参数。即使最后一批样本较少，每个 token 的权重也相同。

默认使用 `precision="fp32"`。设置 `precision="bf16"` 后，PyTorch 在前向传播中为线性层等适用运算选择 BF16。模型参数、参数梯度、AdamW 状态和交叉熵仍使用 FP32。调用前保持模型为 FP32，无需手动转换权重。

通过 `Transformer(recompute="selective")` 选择激活重计算范围。重计算只在训练且启用梯度时生效，可与梯度累积和 BF16 一起使用。

| 模式 | 前向时保留的内容 | 反向时额外执行的计算 |
| --- | --- | --- |
| `none`（默认） | 各算子求梯度所需的中间结果 | 无额外的分块重算 |
| `full` | 每个 Transformer 块的输入 | 按需重算整个块内的操作 |
| `selective` | 注意力的 Q、K、V 和其余算子求梯度所需的中间结果 | 仅重算因果注意力核心（SDPA），跳过 QKV 投影、输出投影和前馈网络 |

选择性重算比完整重算少执行一些操作。实际节省的显存取决于注意力实现，使用高效融合算子时收益可能很小。

在仓库根目录使用 Python 3.9+ 和 PyTorch 2.0+。单卡入口需要 CUDA，C、D、E 组还需要设备支持 BF16。

```bash
# A 组：8 条样本整批计算，更新一次
python -m basic_training.train

# B 组：每次处理 2 条，累积 4 次梯度，更新一次
python -m basic_training.train --micro-batch-size 2

# C 组：保持 B 组的批量和累积次数，开启 BF16 混合精度
python -m basic_training.train --micro-batch-size 2 --precision bf16

# D 组：保持 C 组配置，对每个 Transformer 块启用完整激活重计算
python -m basic_training.train --micro-batch-size 2 --precision bf16 --recompute full

# E 组：保持 C 组配置，只重算注意力核心
python -m basic_training.train --micro-batch-size 2 --precision bf16 --recompute selective

# 在 CPU 上验证正确性，有支持 BF16 的 CUDA 设备时额外运行 GPU 用例
python -m unittest basic_training.test_train
```

默认的 [Transformer](basic_training/model.py) 有 8 层、8 个注意力头，模型宽度为 512，前馈层宽度为 2048，词表大小为 32768。入口使用 AdamW，一次处理 8 条样本，每条预测 2048 个 token。合成数据仅用于检查训练流程。

[混合精度测试](basic_training/test_train.py) 使用相同初始权重和输入，对比 B、C 两组的首步损失和梯度。验收要求为损失相对误差不超过 1%，全模型梯度余弦相似度不低于 0.99，两组在固定批次上重复更新后的损失均低于首步。

重计算测试在 FP32 和 BF16 下分别对比三种模式的损失、梯度和更新后的参数，并统计注意力、投影层和前馈网络的调用次数，检查重算范围。

## 实验计划

| 大特性 | 按实现顺序学习的子特性 | 重点观察 |
| --- | --- | --- |
| 基础训练 | 单卡训练、梯度累积、混合精度、激活重计算 | 单步耗时、显存峰值 |
| 数据并行（DP） | 梯度同步、梯度分桶、通信与计算重叠 | 总吞吐量、多卡扩展效率 |
| 显存优化 | ZeRO 分片、分布式优化器、参数预取、CPU 卸载 | 每卡显存峰值、通信等待时间 |
| 张量并行（TP） | 列并行、行并行、注意力头切分、序列并行（SP） | 最大模型宽度、激活显存 |
| 流水线并行（PP） | 模型分层、GPipe、1F1B、交错调度 | 设备空闲时间、激活显存 |
| 上下文并行（CP） | 序列切分、Ring Attention、负载均衡 | 最大序列长度、长序列吞吐量 |
| 混合专家训练（MoE） | 专家并行（EP）、All-to-All、GroupedGEMM | 专家负载分布、通信耗时 |
| 混合并行与故障恢复 | 并行策略组合、分布式检查点、断点续训 | 每卡吞吐量、有效训练时间占比 |

每次实验先对比损失、梯度和更新后的参数，再记录训练吞吐量、单步耗时、显存峰值和模型 FLOPs 利用率（MFU）。
