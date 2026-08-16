# 集群级 GRPO 指南 —— TRL 生产版（GSM8K 数学强化）

> 把 L22 手写 GRPO（`grpo_math.py`）升级为 TRL 生产实现，
> 在 8×3090 上对 1.5B 模型做 R1 式数学强化。
> 前置：完成 L22（理解 GRPO 原理）+ 集群环境就绪（`集群环境搭建.sh`）。

---

## 1. 为什么用 TRL

手写版是「教学最小实现」（看清机制）；生产用 TRL 的 `GRPOTrainer`：
- 多卡 rollout、KL 估计、advantage、clip 全部封装且经过大量验证
- 可接 vLLM 做 rollout 加速（采样更快）
- 与 HF 生态无缝（模型/数据/评估）

## 2. 安装（版本钉住，避免 API 漂移）

```bash
pip install "trl>=0.14" "transformers>=4.46" "vllm>=0.8"
```

## 3. 数据：GSM8K（openai/gsm8k，HuggingFace 可下载）

```python
from datasets import load_dataset
ds = load_dataset("openai/gsm8k", "main")["train"]
# 只保留「纯数字答案」的子集（RLVR 要求答案可自动校验）
# prompt 构造示例:
#   "Solve the problem step by step. Question: {question}\nAnswer:"
```

> 训练集 1000-5000 条即可看到明显提升；数据规模不在多，在于答案可自动比对。

## 4. 奖励函数（规则奖励 = RLVR 的核心）

```python
def reward_correct(completions, **kwargs):
    """比对最终答案与标准答案（数字提取 + 精确匹配）"""
    rewards = []
    for comp, answer in zip(completions, kwargs["answer"]):
        # 从 completion 里提取数字（简单版：取最后一个数字）
        nums = re.findall(r"\d+", comp)
        rewards.append(1.0 if nums and nums[-1] == answer.strip() else 0.0)
    return rewards
```

> 进阶可加**格式奖励**（要求输出包含 `<answer>` 标签）——R1 的做法。

## 5. 训练脚本骨架

```python
from trl import GRPOTrainer, GRPOConfig

config = GRPOConfig(
    output_dir="gsm8k-grpo",
    per_device_train_batch_size=2,      # 8 卡 × 2 = 16
    num_generations=8,                  # G=8（组内采样数）
    max_completion_length=256,
    learning_rate=1e-6,
    beta=0.04,                          # KL 系数
    gradient_accumulation_steps=4,
    logging_steps=10,
    save_steps=200,
)
trainer = GRPOTrainer(
    model="Qwen/Qwen2.5-1.5B-Instruct",
    args=config,
    train_dataset=ds,
    reward_funcs=[reward_correct],
)
trainer.train()
```

## 6. 启动与监控

```bash
torchrun --nproc_per_node=8 train_gsm8k_grpo.py
# 监控: wandb 看 reward 均值、KL、完成长度
```

## 7. 预期效果与判断

| 模型 | GSM8K 8-shot（训练前 → 后） |
|---|---|
| Qwen2.5-0.5B | ~10-15% → 20-30% |
| Qwen2.5-1.5B | ~50% → 60-75% |

- **先降后升是正常的**（RL 探索期）——别看到先降就停
- reward 均值持续上升 + 完成长度增加 = 模型在「学会思考」
- 若 reward 不升：查数据（答案可比对？）、G 太小、lr 太大

## 8. 常见坑

1. reward 函数里**必须用 trainer 传入的答案字段**，字段名要和数据集列一致
2. `num_generations` 越大探索越足但越慢（显存：1.5B + G=8 建议 8 卡）
3. 显存不够：减 batch / 开 `--use_peft`（LoRA 版 GRPO，TRL 支持）
4. 提取数字要处理「无数字输出」的情况（给 0 分而不是报错）
5. 训练/评估的 prompt 格式保持一致

## 9. 与手写版的对应（复习）

| 手写版（L22） | TRL 版 |
|---|---|
| sample_once × G | num_generations |
| (r-mean)/std | 内置 advantage 计算 |
| kl 估计项 | beta 参数 |
| 组内循环 | GRPOTrainer 自动处理 |
| 规则奖励函数 | reward_funcs 列表 |
