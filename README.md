# TinyMegatron

从零实现一个分布式大模型训练框架。参考 [Megatron Core](https://github.com/NVIDIA/Megatron-LM) 和 [DeepSpeed ZeRO](https://deepspeed.readthedocs.io/en/latest/zero3.html)，从单卡 `train_step()` 开始，每次增加一个特性，通过对照实验验证训练结果和性能变化。

## 单卡基础训练

[train_step()](basic_training/train.py) 接收形状为 `[B, S + 1]` 的等长、无填充 token 序列（`torch.long`）。每条样本用前 S 个位置预测后 S 个位置。一次调用更新一次参数，返回更新前的平均交叉熵和 `B × S` 个预测位置的计数。

可选参数 `micro_batch_size` 限制每次前向处理的样本数。默认整批训练。开启梯度累积后，每个小批次的交叉熵总和都除以整步的预测 token 数，再反向传播。所有小批次完成后只更新一次参数。即使最后一批样本较少，每个 token 的权重也相同。

在仓库根目录使用 Python 3.9+ 和 PyTorch 2.0+。单卡入口需要 CUDA，正确性测试可在 CPU 上运行。

```bash
# A 组：8 条样本整批计算，更新一次
python -m basic_training.train

# B 组：每次处理 2 条，累积 4 次梯度，更新一次
python -m basic_training.train --micro-batch-size 2

# 检查标签偏移、因果注意力、梯度累积和参数更新
python -m unittest basic_training.test_train
```

默认的 [Transformer](basic_training/model.py) 有 8 层、8 个注意力头，模型宽度为 512，前馈层宽度为 2048，词表大小为 32768。入口使用 AdamW，一次处理 8 条样本，每条预测 2048 个 token。合成数据仅用于检查训练流程。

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
