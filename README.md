# TinyMegatron

从零实现一个分布式大模型训练框架。参考 [Megatron Core](https://github.com/NVIDIA/Megatron-LM) 和 [DeepSpeed ZeRO](https://deepspeed.readthedocs.io/en/latest/zero3.html)，从单卡 `train_step()` 开始，每次增加一个特性，通过对照实验验证训练结果和性能变化。

## 总体抽象

| 特性 | 训练方法 | 主要实现 |
| --- | --- | --- |
| 特性 1 | [普通模型训练](basic_training/) | 单卡 `train_step()`、梯度累积、混合精度、激活重计算 |
| 特性 2 | [数据并行（DDP）](data_parallel/) | 朴素 DDP、梯度合并通信、梯度分桶、梯度延迟同步 |
| 特性 3 | [分片数据并行](sharded_training/) | ZeRO-1、ZeRO-2、ZeRO-3 |
| 特性 4 | [张量并行（TP）](tensor_parallel/) | 列并行、行并行、MLP 并行、Attention 并行、序列并行（SP） |
| 特性 5 | [流水线并行（PP）](pipeline_parallel/) | GPipe、1F1B、交错 1F1B |
| 特性 6 | [长上下文训练（Context Parallel，CP）](context_parallel/) | 连续切分、ZigZag、Ring Attention |
| 特性 7 | [MoE 训练](expert_parallel/) | 专家并行（EP）、All-to-All、GroupedGEMM |

## 实验结果

[查看 4.71B 模型的完整对比表](#6-长上下文并行)。在本次双卡测试中，GPipe 吞吐量最高，达到 **13,581 Tokens/s**。1F1B 仅低 31 Tokens/s，每卡少用 **15.55 GiB** 显存。ZeRO-3 的单卡峰值显存最低，为 **43.86 GiB**。

- **训练设置**　使用 1 或 2 张 NVIDIA RTX PRO 6000 Blackwell 96 GB，BF16 混合精度、AdamW、序列长度 2,048、全局批量 8、微批量 2。仅 ZeRO-3 启用完整激活重计算。
- **计量方式**　预热 5 步后计时 30 步。Tokens/s 统计所有 GPU 合计处理的有效 token，MFU 按 `6 × 模型参数量 × Tokens/s ÷ 所用 GPU 的总峰值算力（FLOP/s）` 估算。单卡峰值显存取各卡 PyTorch 已分配张量峰值的最大值。
- **对比范围**　第 2 节单独测试 541M 模型。第 3–6 节的性能表使用同一个 4.71B 模型，每节保留前面的结果供对照。每行代表一种独立配置。

### 2. 数据并行

541M 模型，双卡 DDP 使用本仓库的 TinyDDP。

| 方法 | 训练吞吐量（Tokens/s）↑ | MFU（%）↑ |
| --- | ---: | ---: |
| 单卡 | 70,970 | **45.75%** |
| 双卡 DDP | **97,310** | 31.36% |

### 3. 分片数据并行

**4.71B 模型（22 层）性能对比**

| 方法 | 单卡峰值显存（GiB）↓ | 训练吞吐量（Tokens/s）↑ | MFU（%）↑ |
| --- | ---: | ---: | ---: |
| 单卡 | 92.90 | 8,558 | **47.98%** |
| 双卡 DDP | 92.90 | **11,170** | 31.31% |
| 双卡 ZeRO-1 | 75.37 | 9,306 | 26.08% |
| 双卡 ZeRO-2 | 66.60 | 9,262 | 25.96% |
| 双卡 ZeRO-3 | **43.86** | 4,347 | 12.19% |

**4.91B 模型（23 层）容量验证**

在相同批量和序列长度下增加一层，检查能否连续完成 3 步训练。OOM 表示显存不足。

| 方法 | 单卡峰值显存（GiB）↓ | 能否训练 |
| --- | ---: | :---: |
| 单卡 | OOM | ❌ |
| 双卡 DDP | OOM | ❌ |
| 双卡 ZeRO-1 | 78.55 | ✅ |
| 双卡 ZeRO-2 | 69.41 | ✅ |
| 双卡 ZeRO-3 | **45.73** | ✅ |

### 4. 张量并行

| 方法 | 单卡峰值显存（GiB）↓ | 训练吞吐量（Tokens/s）↑ | MFU（%）↑ |
| --- | ---: | ---: | ---: |
| 单卡 | 92.90 | 8,558 | **47.98%** |
| 双卡 DDP | 92.90 | **11,170** | 31.31% |
| 双卡 ZeRO-1 | 75.37 | 9,306 | 26.08% |
| 双卡 ZeRO-2 | 66.60 | 9,262 | 25.96% |
| 双卡 ZeRO-3 | 43.86 | 4,347 | 12.19% |
| **双卡 TP** | **51.64** | **10,804** | **30.28%** |
| **双卡 TP + SP** | **48.83** | **9,114** | **25.55%** |

### 5. 流水线并行

| 方法 | 单卡峰值显存（GiB）↓ | 训练吞吐量（Tokens/s）↑ | MFU（%）↑ |
| --- | ---: | ---: | ---: |
| 单卡 | 92.90 | 8,558 | **47.98%** |
| 双卡 DDP | 92.90 | 11,170 | 31.31% |
| 双卡 ZeRO-1 | 75.37 | 9,306 | 26.08% |
| 双卡 ZeRO-2 | 66.60 | 9,262 | 25.96% |
| 双卡 ZeRO-3 | **43.86** | 4,347 | 12.19% |
| 双卡 TP | 51.64 | 10,804 | 30.28% |
| 双卡 TP + SP | 48.83 | 9,114 | 25.55% |
| **双卡 PP（GPipe）** | 71.95 | **13,581** | 38.07% |
| **双卡 PP（1F1B）** | 56.40 | **13,550** | 37.98% |
| **双卡 PP（交错 1F1B）** | 62.21 | 13,385 | 37.52% |

### 6. 长上下文并行

以下各行的序列长度均为 2,048。两种 CP 配置都启用了 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。

| 方法 | 单卡峰值显存（GiB）↓ | 训练吞吐量（Tokens/s）↑ | MFU（%）↑ |
| --- | ---: | ---: | ---: |
| 单卡 | 92.90 | 8,558 | **47.98%** |
| 双卡 DDP | 92.90 | 11,170 | 31.31% |
| 双卡 ZeRO-1 | 75.37 | 9,306 | 26.08% |
| 双卡 ZeRO-2 | 66.60 | 9,262 | 25.96% |
| 双卡 ZeRO-3 | **43.86** | 4,347 | 12.19% |
| 双卡 TP | 51.64 | 10,804 | 30.28% |
| 双卡 TP + SP | 48.83 | 9,114 | 25.55% |
| 双卡 PP（GPipe） | 71.95 | **13,581** | 38.07% |
| 双卡 PP（1F1B） | 56.40 | 13,550 | 37.98% |
| 双卡 PP（交错 1F1B） | 62.21 | 13,385 | 37.52% |
| **双卡 CP（连续切分）** | 87.86 | 7,237 | 20.28% |
| **双卡 CP（ZigZag）** | 87.86 | 7,333 | 20.55% |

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

- [ZeRO-1 和 ZeRO-2](sharded_training/zero.py) 每卡只更新自己的参数分片，更新后用 AllGather 拼回完整权重。前者对整步梯度执行 AllReduce，后者每个小批次反向时用 ReduceScatter 归约梯度，只累积本地分片。
- 手写 ZeRO-3 计算每个块前收集该块权重，反向时重算并归约梯度。它包含完整激活重计算的开销，初始建模仍需容纳完整参数。当前实现用于本项目的稠密 Transformer，各进程处理相同数量的有效 token。

```bash
# 切换 --mode 对比不同阶段，各进程共享相同的初始权重和全局样本
torchrun --standalone --nproc-per-node=2 -m sharded_training.train --mode zero3 --steps 2

# 两个 CPU 进程验证损失、梯度、参数和 AdamW 动量
python -m unittest sharded_training.test_zero
```

每步输出全局平均损失、有效 token 数和各卡中最高的 PyTorch 已分配显存峰值（GiB）。首步会初始化优化器状态。显存峰值还包含激活值和通信缓冲区，无法直接按分片比例推算。

## 张量并行（TP）

[TensorParallelTransformer](tensor_parallel/model.py) 把默认进程组中的所有 GPU 用作一个 TP 组。每个进程用相同的种子在 CPU 上逐块初始化，只将当前进程负责的参数搬到 GPU。各卡同时处理相同的样本，单步有效 token 数为全局批量乘以序列长度，只计一次。

| Transformer 中的位置 | 每卡的计算 | 基础 TP 的通信 |
| --- | --- | --- |
| QKV 投影、FFN 第一层 | 列并行，计算部分输出特征 | 反向时用 AllReduce 相加输入梯度 |
| 注意力、GELU | 计算本卡的注意力头或隐藏特征 | 无 |
| 注意力输出投影、FFN 第二层 | 行并行，计算部分输入对输出的贡献 | 前向时用 AllReduce 求和，再加一次偏置 |

[并行线性层](tensor_parallel/layers.py) 按 PyTorch 的权重形状 `[输出维度, 输入维度]` 切分。Q、K、V 各自按相同的头编号切分。Embedding、LayerNorm 的参数、行并行层的偏置和 LM Head 在每张卡上完整保留。

开启 `--sequence-parallel` 后，每个块的残差和 LayerNorm 只处理本卡的序列片段。[通信实现](tensor_parallel/communication.py) 在列并行前用 AllGather 收集完整序列，在行并行后用 ReduceScatter 求和并切回本地片段。反向时重新收集列并行的输入以减少激活存储，同时对块内 LayerNorm 和行并行偏置的梯度求和。注意力仍能访问完整的因果上下文。

[训练入口](tensor_parallel/train.py) 默认使用 541M 模型、BF16、全局批量 8、微批量 2、序列长度 2048。注意力头数和 FFN 隐藏维度必须能被 TP 进程数整除，SP 还要求序列长度能整除。全局批量可以是奇数。当前入口使用纯 TP，支持梯度累积以及 `--recompute full` 和 `--recompute selective`。

```bash
# 基础 TP 与 TP + SP
torchrun --standalone --nproc-per-node=2 -m tensor_parallel.train
torchrun --standalone --nproc-per-node=2 -m tensor_parallel.train --sequence-parallel

# 本地双进程正确性测试
python -m unittest tensor_parallel.test_tp
```

用 `--layers`、`--width`、`--heads`、`--hidden` 和 `--seq-length` 调整模型。预热 `--warmup-steps` 步后统计 `--steps` 步，默认分别为 0 和 1。输出最后一步损失、计时区间总 token 数、每卡已分配显存峰值中的最大值（GB）和训练吞吐量。提供 `--peak-tflops`（单卡对应精度的稠密峰值算力）时，按 `6 × 完整模型参数量 × Tokens/s ÷ 全组峰值算力（FLOP/s）` 估算 MFU。

## 流水线并行（PP）

[模型切分](pipeline_parallel/model.py) 按层号把模型分成连续的段。默认 4.71B 模型共有 22 层。双卡各一段时，GPU0 持有 Embedding 和第 1–11 层，GPU1 持有第 12–22 层、最终 LayerNorm 和输出头。每个参数只在一张卡上更新。

[训练步骤](pipeline_parallel/engine.py) 把同一个全局批次拆成微批。GPU0 将微批 A 的激活发给 GPU1 后，可以在 GPU1 计算 A 的同时计算微批 B。反向时 GPU1 发回对应的激活梯度，GPU0 继续反向传播。所有微批处理完后各卡分别更新一次 AdamW。每个 token 在全局只计一次。

| [调度](pipeline_parallel/schedule.py) | 每卡执行顺序 | 重点观察 |
| --- | --- | --- |
| `gpipe` | 全部微批前向完成后再反向 | 同时保存多个微批的激活，作为基准 |
| `1f1b`（默认） | 先做若干次前向，再交替做一次前向和一次反向 | 提前释放激活，比较峰值显存 |
| `interleaved` | 每卡分配多个不连续的段，交错执行不同段的前向和反向 | 减少空闲时间的同时增加段间通信，比较吞吐量 |

双卡交错调度默认每卡两段，22 层依次分成 6、6、5、5 层，由 GPU0、GPU1、GPU0、GPU1 执行。可以用 `--chunks` 调整每卡段数。总层数至少等于总段数。微批数可以不整除卡数，末尾的微批可以更小。

```bash
# 双进程 CPU 测试，对照单卡损失、梯度、参数和 AdamW 状态
python -m unittest pipeline_parallel.test_pp

# 双卡 4.71B，BF16，全局批量 8，微批量 2，序列长度 2048
torchrun --standalone --nproc-per-node=2 -m pipeline_parallel.train --schedule gpipe
torchrun --standalone --nproc-per-node=2 -m pipeline_parallel.train --schedule 1f1b
torchrun --standalone --nproc-per-node=2 -m pipeline_parallel.train --schedule interleaved --chunks 2
```

[训练入口](pipeline_parallel/train.py) 默认运行一步。性能对比时可追加 `--warmup-steps 5 --steps 30`，再用 `--peak-tflops` 指定单卡稠密峰值算力以估算 MFU。训练吞吐量使用全局有效 token 总数和最慢进程耗时，每卡峰值显存取各卡 PyTorch 已分配峰值中的最大值（GiB）。支持 `--recompute full` 和 `--recompute selective`，默认关闭重计算。

## 上下文并行（CP）

[序列切分](context_parallel/partition.py) 把同一条样本的预测位置分给多张卡。每卡保留完整模型、梯度和 AdamW 状态，减少的是每卡要保存的序列激活。位置编码和下一 token 标签都沿用原序列的位置。

以两张卡、8 个预测位置为例，位置从 0 开始。第 i 个位置能看到 0 到 i 的全部键。

| 切分方式 | GPU0 负责的位置 | GPU1 负责的位置 | 两卡各自可见的查询、键对数 |
| --- | --- | --- | --- |
| `contiguous` 连续切分 | 0、1、2、3 | 4、5、6、7 | 10、26 |
| `zigzag` 首尾配对（默认） | 0、1、6、7 | 2、3、4、5 | 18、18 |

[Ring Attention](context_parallel/ring.py) 让 Q 留在本卡，K、V 逐次传给下一张卡。每卡跳过未来段，对本段使用因果掩码，再按各段 softmax 的分母合并结果。反向传播时，K、V 的梯度沿环累加并返回原卡。最后由 TinyDDP 平均各卡的模型参数梯度。所有卡处理的有效 token 数必须相同。

[训练入口](context_parallel/train.py) 默认 4.71B、BF16、序列长度 2048、全局批量 8、微批量 2。连续切分要求序列长度能被卡数整除，首尾配对要求能被两倍卡数整除。各卡都参与同一批样本的计算，吞吐量按全局有效 token 数统计。

```bash
python -m unittest context_parallel.test_cp
torchrun --standalone --nproc-per-node=2 -m context_parallel.train --layout contiguous
torchrun --standalone --nproc-per-node=2 -m context_parallel.train --layout zigzag
```

用 `--seq-length` 调整上下文长度。性能对比时固定模型和批量，可追加 `--warmup-steps 5 --steps 30` 和 `--peak-tflops` 对应的单卡峰值算力。记录可训练的最大序列长度、单卡峰值显存（GiB）、Tokens/s 和按 6N 估算的 MFU。6N 未单独计入随序列长度增长的注意力计算。

[分块注意力](context_parallel/attention.py) 在支持的 CUDA BF16 环境下使用 PyTorch 内部 FlashAttention 算子取得归一化信息，已在 PyTorch 2.8.0 上验证。升级 PyTorch 后应重新运行双卡测试。CPU 和不满足快速路径条件的输入使用分块 FP32 计算。

## 混合专家训练（MoE）与专家并行（EP）

[专家模型](expert_parallel/model.py) 把每层的前馈网络换成多个专家。默认 22 层、模型宽度 4096，每层 4 个专家，每个专家的中间层宽度为 4096。总参数约 4.71B，每个 token 选择两个专家，按共享参数加选中专家的口径计算，每个 token 启用约 3.23B 参数。

双卡时 GPU0 保存专家 0、1，GPU1 保存专家 2、3。两卡各读取一半样本，都保存完整的注意力、路由器、词嵌入和输出头。

1. 路由器用 FP32 计算选择概率。如果 GPU0 上的一个 token 选择专家 1 和 3，它的隐藏向量会分别送到 GPU0 和 GPU1。
2. [All-to-All](expert_parallel/dispatch.py) 先交换各专家的接收数量，再按实际行数分发向量。计算后沿相反方向传回结果，恢复原始顺序并按路由权重求和。没有容量截断，空专家也支持反向传播。
3. [GroupedGEMM](expert_parallel/grouped.py) 使用 Triton 在同一次矩阵乘法内核调用中处理本卡上多个专家的不同输入行数。前向、输入梯度和权重梯度均有逐专家循环对照。
4. 每步结束时，共享参数的梯度跨卡求和再除以卡数。专家通过反向 All-to-All 收到了来自所有卡的梯度，只需除以卡数。可选的 `--balance-rate 0.001` 会在下一步提高低负载专家的选择偏置，降低高负载专家的选择偏置。默认关闭。

```bash
# 路由、梯度、参数更新和空专家测试
python -m unittest expert_parallel.test_ep

# 同一个 MoE 模型，分别测试单卡、双卡逐专家计算、双卡分组计算
torchrun --standalone --nproc-per-node=1 -m expert_parallel.train --backend loop
torchrun --standalone --nproc-per-node=2 -m expert_parallel.train --backend loop
torchrun --standalone --nproc-per-node=2 -m expert_parallel.train --backend grouped
```

[训练入口](expert_parallel/train.py) 默认使用 BF16、全局批量 8、微批量 2、序列长度 2048。专家数和全局批量都必须能被卡数整除。用 `--experts`、`--top-k` 和 `--hidden` 调整专家数、每个 token 选中的专家数和每个专家的中间层宽度。Top-1 保留所选概率，Top-K（K 大于 1）对所选概率重新归一化。支持选择性注意力重计算。

`--backend grouped` 需要 CUDA、BF16 和 Triton。默认 `auto` 在这些条件满足时使用分组计算，其他情况使用 `loop`。性能对比可追加 `--warmup-steps 5 --steps 30`，并用 `--peak-tflops` 提供单卡稠密峰值。MFU 用每个 token 启用的参数量估算。比较 EP 收益时请固定 MoE 结构和 Top-K。

| 指标 | 含义 |
| --- | --- |
| `assignments_per_layer` | 计时期间各层每个专家接收的分配次数，每层总数等于有效 token 数乘以 Top-K |
| `max_to_mean_load` | 所有层中最繁忙专家的分配次数除以每层每专家的平均值，越接近 1 越均衡 |
| `all_to_all_ms_per_step` | 每步计数交换、前向和反向 All-to-All 的 CUDA 事件耗时之和，取各卡平均每步耗时的最大值，不含共享参数梯度同步 |

## 实验计划

| 大特性 | 按实现顺序学习的子特性 | 重点观察 |
| --- | --- | --- |
| 基础训练 | 单卡训练、梯度累积、混合精度、激活重计算 | 单步耗时、显存峰值 |
| 数据并行（DP） | 梯度同步、梯度分桶、通信与计算重叠 | 总吞吐量、多卡扩展效率 |
| 显存优化 | ZeRO-1、ZeRO-2、ZeRO-3 | 每卡显存峰值、通信等待时间 |
| 张量并行（TP） | 列并行、行并行、注意力头切分、序列并行（SP） | 最大模型宽度、激活显存 |
| 流水线并行（PP） | 模型分层、GPipe、1F1B、交错调度 | 设备空闲时间、激活显存 |
| 上下文并行（CP） | 序列切分、Ring Attention、负载均衡 | 最大序列长度、长序列吞吐量 |
| 混合专家训练（MoE） | 专家并行（EP）、All-to-All、GroupedGEMM | 专家负载分布、通信耗时 |
| 混合并行与故障恢复 | 并行策略组合、分布式检查点、断点续训 | 每卡吞吐量、有效训练时间占比 |

每次实验先对比损失、梯度和更新后的参数，再记录训练吞吐量、单步耗时、显存峰值和模型 FLOPs 利用率（MFU）。
