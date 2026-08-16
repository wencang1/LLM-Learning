# 第十二课：ZeRO 与 FSDP —— 显存问题的终极解法

> 学习目标：理解 ZeRO 三阶段的分片原理与通信代价，掌握 FSDP 在 8×3090 上的实战配置。
> 前置：完成 L11（DDP）。本课是阶段 5 预训练（0.5B 模型）的直接前置。
> 预计时间：2 小时阅读 + 2-3 小时实验。

---

## 1. DDP 的显存天花板

DDP 每卡存：参数 2B + 梯度 2B + 主权重 4B + Adam 8B = 16B/参数（BF16+AdamW）。
1B 模型就要 16GB，24GB 卡剩不下多少给激活。

**洞察**：这么多状态，**每卡都存一份完全相同的副本，是极大的浪费**。能不能分片存？

## 2. ZeRO 三阶段（DeepSpeed 提出）

| 阶段 | 分片内容 | 显存 | 通信量（每步） |
|---|---|---|---|
| ZeRO-1 | 优化器状态（Adam 12B/参数） | 省最多一项 | ≈ DDP |
| ZeRO-2 | + 梯度（2B） | 再省 | ≈ DDP（约 2ψ） |
| ZeRO-3 | + 参数（2B） | **最省** | ≈ 1.5× ZeRO-2（约 3ψ） |

（ψ = 参数量，通信量以「每卡每步传输的字节」计）

- **ZeRO-3**：任何时刻每卡只持有自己那份参数分片；前向/反向需要别的卡的参数时，**动态 AllGather 取回**，用完即弃
- **代价是通信变多**：所以 ZeRO-3 适合「显存是瓶颈、带宽尚可」的场景——**正是 8×3090 单机 PCIe 的场景**
- ZeRO-2 往往更划算（通信少、显存省够用）——训练中实际对比决定

## 3. FSDP：PyTorch 官方的 ZeRO-3

FSDP（Fully Sharded Data Parallel）= PyTorch 内置的 ZeRO-3 实现，与 DDP 的用法几乎一样：

```python
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP, ShardingStrategy, MixedPrecision

model = FSDP(model,
             sharding_strategy=ShardingStrategy.FULL_SHARD,   # ZeRO-3 风格
             mixed_precision=MixedPrecision(param_dtype=torch.bfloat16,
                                            reduce_dtype=torch.bfloat16,
                                            buffer_dtype=torch.bfloat16),
             device_id=local_rank)
# 之后训练循环与单卡一致
```

策略对照：`FULL_SHARD`=ZeRO-3；`SHARD_GRAD_OP`=ZeRO-2；`NO_SHARD`=DDP。
（DeepSpeed 是独立库，FSDP 是 PyTorch 原生——两者原理相同，本课程用 FSDP，生态兼容好）

**auto_wrap_policy**：FSDP 还支持按层包裹（每层一个 FSDP 单元），通信与显存更均衡——预训练时用。

## 4. 激活显存与梯度检查点

分片解决了参数/梯度/优化器，但**激活（前向中间结果）还在每卡全量存**——大 batch 长序列时激活才是大头。

**激活重计算（gradient checkpointing）**：前向时不存中间激活，反向时**重新算一遍**。
- 用「算力」换「显存」：显存从 O(层数) 降到 O(1)，代价是约 30-50% 训练变慢
- 分布式训练标配：显存不够 → 先开 activation checkpointing

**序列打包（sequence packing）**：把多个短样本拼成一个长序列训练，减少 padding 浪费、提高吞吐（阶段 5 用）。

## 5. 8×3090 预训练实战配方（阶段 5 的标准配置）

```
FSDP FULL_SHARD (或 SHARD_GRAD_OP) + BF16 混合精度
+ activation checkpointing + gradient accumulation（梯度累积凑大 batch）
+ sequence packing + FlashAttention（如可用）
```

**梯度累积**：显存不够大 batch 时，分多次小 batch 算梯度、累加后再更新——等效大 batch，不额外占显存。
（L11 的吞吐结论：PCIe 下通信占比高，用梯度累积把「计算/通信比」提上去）

## 6. 本课练习（code/lesson12/）

`fsdp_train.py`：在集群 8 卡上对比三种 sharding 策略的吞吐与显存：
```bash
torchrun --nproc_per_node=8 fsdp_train.py --shard full --bf16
torchrun --nproc_per_node=8 fsdp_train.py --shard no --bf16
torchrun --nproc_per_node=4 fsdp_train.py --shard shard_grad --bf16
```
> 注意：小模型显存差异不明显（要看到 FSDP 的显存收益，需要 0.5B+ 的模型——阶段 5 见真章）；本课重点是跑通机制、看懂吞吐。

## 7. 自测题

1. ZeRO-1/2/3 分别分片什么？显存省到什么程度？
2. 为什么 ZeRO-3 通信比 ZeRO-2 多？什么时候 ZeRO-3 依然值得？
3. FSDP 和 DeepSpeed ZeRO 是什么关系？
4. 激活重计算用什么换什么？代价约多少？
5. 在 8×3090（无 NVLink）上训练 1B 模型，写出你的完整配置清单并说明每条的理由。
