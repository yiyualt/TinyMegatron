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

## 数据并行

[TinyDDP](data_parallel/ddp.py) 在每个进程保留一份完整模型，初始化时从进程 0 广播参数。以两张卡、全局 8 条样本、每卡每次前向 2 条为例，每张卡处理 4 条不同的样本，执行两次反向传播，最后更新一次参数。

1. [训练入口](data_parallel/train.py) 按样本分配数据，每个进程只将自己的样本放到对应 GPU。
2. [train_step()](basic_training/train.py) 在前几个小批次使用 `no_sync()`，只累积本地梯度。
3. 最后一次反向传播中，TinyDDP 按预定顺序将就绪的梯度合并成桶，异步提交 AllReduce，同时继续计算其他梯度。
4. `finish_grad_sync()` 等待各桶通信完成，将梯度除以进程数并写回。每个进程独立更新参数，进程 0 打印全局平均损失和预测 token 总数。

需要 PyTorch 2.1+。以下命令使用两张 CUDA GPU 和 NCCL，默认使用 TinyDDP，官方 DDP 仅用于对照。

```bash
torchrun --standalone --nproc-per-node=2 -m data_parallel.train --micro-batch-size 2
torchrun --standalone --nproc-per-node=2 -m data_parallel.train --micro-batch-size 2 --backend torch
```

| 对照方式 | TinyDDP 附加参数 |
| --- | --- |
| 逐参数同步 | `--bucket-mb 0 --no-overlap` |
| 合并成一个桶 | `--bucket-mb 1024 --no-overlap`（默认模型） |
| 分桶，反向结束后同步 | `--bucket-mb 25 --no-overlap` |
| 分桶，反向过程中异步同步 | `--bucket-mb 25`（默认） |

使用 `--global-batch-size` 设置全局样本数，`--steps` 设置更新次数，也可沿用 `--precision bf16` 和 `--recompute selective`。当前版本要求各进程的有效 token 数相同，所有可训练参数在最后一个小批次都产生稠密梯度。单个参数大于桶容量时独占一个桶。

运行 `python -m unittest data_parallel.test_ddp` 可在本机启动两个 CPU 进程，用 Gloo 对照单进程整批训练和官方 DDP，验证损失、梯度、参数更新及通信时机。

## 分片数据并行

[训练入口](sharded_training/train.py) 默认使用 541M 模型、BF16、序列长度 2048、全局批量 8、每卡每次前向 2 条样本。以下是双卡训练时每张卡常驻的模型状态比例，忽略补齐空间和临时张量。

| `--mode` | 模型参数 | 参数梯度 | AdamW 一阶、二阶动量 |
| --- | ---: | ---: | ---: |
| `ddp`（TinyDDP） | 全部 | 全部 | 全部 |
| `zero1` | 全部 | 全部 | 1/2 |
| `zero2` | 全部 | 1/2 | 1/2 |
| `zero3` | 1/2 | 1/2 | 1/2 |
| `fsdp`（PyTorch FSDP2 对照） | 1/2 | 1/2 | 1/2 |

- [ZeRO-1 和 ZeRO-2](sharded_training/zero.py) 每卡只更新自己的参数分片，更新后用 AllGather 拼回完整权重。前者对整步梯度执行 AllReduce，后者每个小批次反向时用 ReduceScatter 归约梯度，只累积本地分片。
- 手写 ZeRO-3 计算每个块前收集该块权重，反向时重算并归约梯度。它包含完整激活重计算的开销，初始建模仍需容纳完整参数。当前实现用于本项目的稠密 Transformer，各进程处理相同数量的有效 token。
- 官方 FSDP2 模式可加 `--prefetch` 显式预取相邻块，或加 `--offload` 将分片卸载到 CPU。用 PyTorch 2.8+ 和 CUDA 运行。

```bash
# 切换 --mode 对比不同阶段，各进程共享相同的初始权重和全局样本
torchrun --standalone --nproc-per-node=2 -m sharded_training.train --mode zero3 --steps 2
torchrun --standalone --nproc-per-node=2 -m sharded_training.train --mode fsdp --prefetch --steps 2

# 两个 CPU 进程验证损失、梯度、参数和 AdamW 动量
python -m unittest sharded_training.test_zero
```

每步输出全局平均损失、有效 token 数和各卡中最高的 PyTorch 已分配显存峰值（GiB）。首步会初始化优化器状态。显存峰值还包含激活值和通信缓冲区，无法直接按分片比例推算。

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
