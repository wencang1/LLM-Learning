# 第十二课练习说明（code/lesson12/）

## 0. 前置
- 完成 L11；集群环境（torchrun 需要 2+ 卡；本地单卡可跑通机制）

## 1. 练习任务

### 任务 1（必做）：本地单卡跑通机制
```powershell
cd code\lesson12
python fsdp_train.py --shard no
```
确认脚本能跑通（单卡无 FSDP）。

### 任务 2（必做，集群 8 卡）：sharding 策略对比
```bash
torchrun --nproc_per_node=8 fsdp_train.py --shard full --bf16
torchrun --nproc_per_node=8 fsdp_train.py --shard no --bf16
torchrun --nproc_per_node=8 fsdp_train.py --shard shard_grad --bf16
```
填表：

| 策略 | GPUs | 整体吞吐 | 每卡吞吐 | 峰值显存/卡 |
|---|---|---|---|---|
| no (≈DDP) | 8 | | | |
| shard_grad (≈ZeRO-2) | 8 | | | |
| full (≈ZeRO-3) | 8 | | | |

回答：
- 三种策略的吞吐排序符合预期吗？（full 通信多通常最慢）
- 显存差异为什么不明显？（模型太小，~25M 参数）
- 如果不加 --bf16 会怎样？（FP32 显存翻倍、可能 OOM——试试）

### 任务 3（思考）
1. 用 `nvidia-smi topo -m` 的输出说明：为什么 ZeRO-3 在本集群「通信多但值得」？
2. 如果换 `--batch 4`，每卡吞吐会怎样？梯度累积为什么能缓解？（阶段 5 会用到）
3. 激活重计算：查 PyTorch 文档，写出给本脚本加 activation checkpointing 的代码片段（贴在笔记里）。

## 2. 提交格式
```
1. 任务 1 输出
2. 任务 2 表格 + 回答
3. 任务 3 回答（含 activation checkpointing 代码片段）
4. 自测题 5 题答案
5. 疑问
```

## 3. 自测题（答案见 自测题答案.md）
1. ZeRO-1/2/3 分别分片什么？显存省到什么程度？
2. 为什么 ZeRO-3 通信比 ZeRO-2 多？什么时候 ZeRO-3 依然值得？
3. FSDP 和 DeepSpeed ZeRO 是什么关系？
4. 激活重计算用什么换什么？代价约多少？
5. 在 8×3090（无 NVLink）上训练 1B 模型，写出完整配置清单并说明每条理由。
