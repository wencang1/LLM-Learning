# 第八课练习说明（code/lesson08/）

## 0. 前置
- 完成 L6、L7

## 1. 练习任务

### 任务 1（必做）：RoPE 数值验证
```powershell
cd code\lesson08
python rope_demo.py
```
记录：4 组 (m,n) 的左右是否相等；「旋转角随位置变化」的输出，并解释高频/低频分量的含义。

### 任务 2（必做）：位置编码对比实验
```powershell
python gpt_experiments.py
```
记录：
- 两种位置编码的最终 loss 与曲线形状差异
- 生成文本对比
- attention 热力图（4 个头）——描述每个头看起来在关注什么（最近邻？某个固定字？分散？）

### 任务 3（必做）：论文精读
读《Attention Is All You Need》（https://arxiv.org/abs/1706.03762），用 `papers/论文一页纸模板.md` 写一页纸笔记，重点回答：
- 论文的 Transformer 与我们的 mini-GPT 差异（至少 3 点：encoder-decoder vs decoder-only、post-norm vs pre-norm、有无 KV cache 等）
- 公式 (1)(2) 与我们 L6 实现的一致性

## 2. 提交格式
```
1. 任务 1 输出 + 解释
2. 任务 2 结果（loss、生成、热力图观察）
3. 任务 3 一页纸笔记
4. 自测题 5 题答案
5. 疑问
```

## 3. 自测题（答案见 自测题答案.md）
1. RoPE 相比可学习位置编码的核心优势？
2. 为什么说 RoPE 是相对位置编码？（公式说明）
3. warmup 是干什么的？为什么需要？
4. GQA 解决什么问题？代价是什么？
5. 《Attention Is All You Need》的 Transformer 和我们的 GPT 实现至少差在哪 3 点？
