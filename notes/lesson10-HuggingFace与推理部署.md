# 第十课：HuggingFace 生态与 LLM 推理部署

> 学习目标：熟练使用 transformers 加载/推理/评估开源 LLM；理解 vLLM 为什么是工业级推理引擎；完成集群部署前的全部准备。
> 前置：完成 L9（tokenizer）。本课开始接触真实开源模型。
> 预计时间：2 小时阅读 + 2-3 小时练习（本地推理 + 集群接入）。

---

## 1. HuggingFace 生态地图

| 库 | 干什么 | 我们何时用 |
|---|---|---|
| `transformers` | 加载/训练/推理所有主流模型 | 本课起全程 |
| `tokenizers` | 快速 tokenizer（BPE 训练） | 阶段 5 |
| `datasets` | 数据集加载/处理/流式 | 阶段 5 |
| `accelerate` | 多卡/大模型加载（device_map） | 阶段 4/5 |
| `peft` | LoRA 等参数高效微调 | 阶段 6 |
| `trl` | SFT/DPO/PPO 训练 | 阶段 6/7 |

**加载模型的固定套路**：
```python
tokenizer = AutoTokenizer.from_pretrained("模型名")
model = AutoModelForCausalLM.from_pretrained("模型名", torch_dtype=torch.bfloat16, device_map="auto")
```

## 2. 采样参数实战（本课练习亲手调）

| 参数 | 作用 | 经验值 |
|---|---|---|
| `temperature` | 分布锐度（L7 学过） | 0.7-0.9 对话；0.2-0.3 代码/数学 |
| `top_p` | 累积概率截断（核采样） | 0.9 |
| `top_k` | 只留概率最高 k 个 | 40-50 |
| `repetition_penalty` | 惩罚重复 token | 1.0-1.15 |
| `max_new_tokens` | 生成上限 | 按任务 |

## 3. Perplexity（困惑度）：语言模型的「体检指标」

```
PPL = exp( (1/N) Σ -log P(w_t | w_<t) )
```

- 直觉：模型对每个 token 的平均「惊讶度」；PPL 越低 = 越会预测 = 越好
- 计算：把文本过一遍模型，取交叉熵再取 exp
- 用途：阶段 5 预训练时监控 PPL 评估；对比不同模型/数据的拟合程度
- 注意：PPL 是**相对**指标，跨 tokenizer 不可直接比

## 4. vLLM：工业级推理引擎

**为什么 transformers 的 generate 慢**：每生成一个 token 重新跑整段序列（虽有 KV cache 但显存管理差）、batch 利用率低。

**vLLM 的三个杀招**：
1. **Paged Attention**：KV cache 按页分配（像操作系统的虚拟内存）→ 显存碎片趋近 0 → 可以塞进更多请求
2. **Continuous Batching**：请求动态进出，GPU 永远满载（传统静态 batch 要等最慢的完成才换批）
3. 前缀缓存、投机解码等（阶段 8 深入）

**部署形态**：vLLM 起一个 OpenAI 兼容 API 服务（/v1/chat/completions），任何 OpenAI SDK 代码改个 base_url 就能用——这是 LLM 应用开发的标准姿势。

## 5. 8×3090 集群的推理规划（预演显存账本）

| 模型 | 参数 | BF16 权重 | 部署方式 |
|---|---|---|---|
| Qwen2.5-0.5B | 0.5B | ~1 GB | 单卡即可 |
| Qwen2.5-7B | 7B | ~14 GB | 单卡 24GB 可跑（量化后更宽裕） |
| Qwen2.5-14B | 14B | ~28 GB | 2 卡 TP 或量化 |
| 70B 级 | 70B | ~140 GB | 8 卡 TP + 量化（本集群的极限场景） |

> 推理的 TP（张量并行）：把每层矩阵按列切到多卡，每张卡算一部分。3090 无 NVLink，TP 通信走 PCIe，能跑但效率打折扣——所以小模型优先单卡，大模型才上 TP。

## 6. 本课练习（code/lesson10/）

1. **本地**（RTX 3060 可跑）：`hf_inference.py`——加载 Qwen2.5-0.5B-Instruct，对话生成 + 采样参数对比 + PPL 实验
2. **集群**：先读 `集群接入指南.md`，把 SSH 信息和环境检查输出给我 → 下一轮我们部署 vLLM 并压测
3. `vllm_serve.sh`、`bench_client.py`：部署与压测脚本已备好

## 7. 自测题

1. vLLM 比 transformers generate 快在哪（至少 3 点）？
2. temperature / top_p / repetition_penalty 分别控制什么？
3. PPL 是什么、怎么算？PPL=20 和 PPL=5 哪个好？
4. 张量并行（TP）是什么？8×3090 无 NVLink 对 TP 有什么影响？
5. 为什么推理用 BF16 而训练常需要混合精度（部分参数 FP32）？
