# 第十五课练习说明（code/lesson15/）

## 0. 前置
- 完成 L11-L14（FSDP 概念、tokenizer、数据管线）
- 集群环境就绪（正式训练需要 8 卡；冒烟测试本机 1 卡即可）

## 1. 练习任务（三档递进）

### 档 1（必做，本地）：冒烟测试 —— 验证链路
```powershell
cd code\lesson15
python pretrain.py --smoke --steps 300 --batch 16 --save_every 150
```
预期：
- 打印 config（params ~1M、block=64）
- loss 从 ~4.5 持续下降（到 2 以下）
- 每 150 步存一个 checkpoint 到 `ckpt/`

**这一步通过 = 训练链路（数据→模型→FSDP/单卡→优化→存档）全通。**

### 档 2（集群，8 卡）：50M tokens 冒烟
用 L14 的 tokenizer 生成真实数据（README 顶部有生成 `data_tokens.bin` 的代码），跑：
```bash
torchrun --nproc_per_node=8 pretrain.py --size 0.1B \
    --data data_tokens.bin --vocab_size 16000 \
    --steps 3000 --batch 8 --block 2048 --accum 8 --warmup 100 \
    --save_every 1000 --eval_every 500
```
目标：8 卡 FSDP + BF16 + checkpointing 全跑通，记录**吞吐（tok/s）与每卡显存**。
> 0.1B 模型配 block 2048 是为了验证「长序列 + 显存账本」符合 L11/L12 的估算。

### 档 3（集群，正式）：0.3B 模型 1-2B tokens
按 `experiments/阶段5-预训练计划.md` 的配置跑完整训练：
```bash
torchrun --nproc_per_node=8 pretrain.py --size 0.3B \
    --data data_tokens.bin --vocab_size 16000 \
    --steps 100000 --batch 8 --block 2048 --accum 8 \
    --lr 3e-4 --warmup 2000 --save_every 5000 --eval_every 1000
```
观察与记录：
- loss 曲线形态（快速下降→平台）、lr 曲线（warmup→cosine）
- 吞吐 vs 步数（预热后是否稳定）、每卡显存
- PPL 每 1000 步的下降趋势
- 训练中途断电怎么办？（resume 续训）

## 2. 实验记录要求
每个实验按 `experiments/实验记录模板.md` 记录：config、吞吐、显存、曲线、结论。
**一次只改一个变量**（如 batch、block、accum）。

## 3. 提交格式
```
1. 档 1 输出（loss 下降 + checkpoint 文件）
2. 档 2 吞吐/显存数据 + 与估算的对比
3. 档 3（进行中/完成后）loss 曲线 + PPL 趋势 + 结论
4. 自测题 5 题答案
5. 疑问 / 卡点
```

## 4. 自测题（答案见 自测题答案.md）
1. 本脚本里 activation checkpointing 加在什么位置？省的是什么？
2. `loss / args.accum` 再 backward 的目的是什么？梯度累积的等效 batch 是多少？
3. lr schedule 的 warmup 和 cosine 分别在图里长什么样？为什么这样设计？
4. 为什么 checkpoint 保存时 `model.state_dict()` 需要所有 rank 一起调用？
5. 如果训练中 loss 突然变成 NaN，按 L3 的排查顺序你会先查什么？（本脚本最可能的三个原因）
