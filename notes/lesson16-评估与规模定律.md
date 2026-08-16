# 第十六课：评估与规模定律 —— 怎么知道模型好不好、该不该更大

> 学习目标：掌握 LLM 评估方法论（PPL → benchmark → 人工），理解 scaling laws 及其对 8×3090 资源规划的含义。
> 前置：完成 L15（有预训练产物）。
> 预计时间：2 小时阅读 + 2 小时评估练习。

---

## 1. 评估的三个层次

```
层次 1  训练内监控: loss / PPL / 梯度范数（每步都有，最敏感）
层次 2  通用 benchmark: MMLU / GSM8K / HumanEval / C-Eval（能力画像）
层次 3  任务/人工评估: 领域任务、生成质量、A/B 对比（最终标准）
```

**PPL 是「体检指标」**：反映模型对文本分布的整体拟合，训练中持续可算、极其敏感。
**benchmark 是「能力指标」**：回答「数学行不行、代码行不行」，但评测集可能污染（训练数据撞题）。

**PPL 什么时候会误导**：
- 跨词表不可比（L10 讲过）
- 领域偏差：PPL 好 ≠ 任务能力强（拟合 ≠ 遵循指令）
- 所以：**预训练看 PPL，能力评估看 benchmark，最终看人工**

## 2. lm-evaluation-harness 快速上手

```bash
pip install lm-evaluation-harness
lm_eval --model hf --model_args pretrained=./ckpt,trust_remote_code=True \
        --tasks gsm8k --num_fewshot 5 --batch_size 8
```

- `--tasks`：可指定多个（MMLU、GSM8K、C-Eval…）
- `--num_fewshot`：few-shot 示例数（给模型几个例子再提问）
- 零样本（0-shot）测「理解指令」，多样本（5-shot）测「推理能力」

## 3. 生成质量评估（人工主导）

- 生成样例 + 人工打分（连贯性/事实性/指令遵循）
- 系统化做法：固定 prompt 集、盲评（不告诉评测者哪个模型）、A/B 对比
- 自动化辅助：BLEU/Rouge（有参考文本的生成任务）、GPT-4 做裁判（有争议但常用）

## 4. 规模定律（Scaling Laws）—— 决定「该训练多大」

**Kaplan 2020（OpenAI）**：loss ≈ a·N^(-α)（幂律），参数越多 loss 越低；结论倾向「**加参数**优先」。

**Chinchilla 2022（DeepMind）**：在**固定算力**下，参数和数据应**同速增长**，最优 ≈ **20 tokens/参数**；
指出 Kaplan 的模型「欠训练」（数据太少），计算最优不是最大模型。

**对我们的含义（8×3090）**：
- 我们的算力是固定的 → Chinchilla 告诉我们：0.3B 模型配 6B tokens 是计算最优；
  但 6B tokens ≈ 1-2 周，学习阶段先跑 1-2B tokens（能力验证级），曲线形状最重要
- **理解曲线的形状**比追最优更有价值：不同数据量的 loss 曲线能外推「再训 2 倍数据会怎样」

## 5. 实验管理纪律

- 一次只改一个变量（对照实验才有意义）
- 固定 seed、记录完整 config（experiments/ 模板）
- 三档数据量（500M/1B/2B）的曲线对比 = 你自己的 scaling 实验

## 6. 本课练习（code/lesson16/）

1. `eval_model.py`：加载 L15 的 checkpoint，算 PPL + 生成样例
2. 对照实验：评估「训练 500 步 vs 1000 步」的两个 checkpoint，看 PPL 与生成质量变化
3. （可选）集群上装 lm-evaluation-harness 跑一个轻量任务

## 7. 自测题

1. PPL 和 benchmark 准确率各衡量什么？什么时候 PPL 会误导？
2. Chinchilla 法则说了什么？对 8×3090 的含义？
3. Kaplan 和 Chinchilla 的结论差异在哪？为什么？
4. few-shot 是什么？0-shot 和 5-shot 各测什么能力？
5. 训练曲线里「loss 平台但 PPL 持续下降」可能说明什么？
