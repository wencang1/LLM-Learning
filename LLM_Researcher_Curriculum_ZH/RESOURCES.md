# 官方资源与论文索引（核对日期：2026-08-17）

## 课程与可读训练栈

- [Stanford CS336](https://stanford-cs336.github.io/)：从 tokenizer、Transformer、系统到对齐的高阶主线。
- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/chapter1/1)：生态工具的渐进式实践。
- [nanochat](https://github.com/karpathy/nanochat)：tokenization、pretraining、SFT、RL、evaluation、inference 的小型完整栈。
- [nanoGPT](https://github.com/karpathy/nanoGPT)：中小型 GPT 训练循环。
- [LitGPT](https://github.com/Lightning-AI/litgpt)：透明的预训练/微调/部署配方。
- [OLMo Model Flow](https://allenai.org/olmo)：数据、代码、日志和中间 checkpoint 完整开放。

## 预训练与系统

- [PyTorch distributed tutorials](https://docs.pytorch.org/tutorials/distributed.html)
- [TorchTitan](https://github.com/pytorch/torchtitan)
- [Nanotron](https://github.com/huggingface/nanotron)
- [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook)
- [Megatron-LM](https://github.com/NVIDIA/Megatron-LM)
- [DeepSpeed ZeRO](https://www.deepspeed.ai/tutorials/zero/)
- [NCCL User Guide](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/)
- [Slurm documentation](https://slurm.schedmd.com/documentation.html)

## 数据

- [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb)
- [FineWeb 2](https://github.com/huggingface/fineweb-2)
- [DataComp-LM](https://github.com/mlfoundations/dclm)
- [Dolma](https://allenai.org/blog/dolma-3-trillion-tokens-open-llm-corpus-9a0ff4b8da64)

## 后训练

- [TRL](https://huggingface.co/docs/trl/en/index)
- [PEFT](https://huggingface.co/docs/peft/index)
- [LoRA](https://arxiv.org/abs/2106.09685)
- [QLoRA](https://arxiv.org/abs/2305.14314)
- [DPO](https://arxiv.org/abs/2305.18290)
- [PPO](https://arxiv.org/abs/1707.06347)
- [InstructGPT](https://arxiv.org/abs/2203.02155)
- [DeepSeekMath / GRPO](https://arxiv.org/abs/2402.03300)

## 评测、解释与服务

- [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness)
- [HELM](https://crfm.stanford.edu/helm/latest/)
- [Transformer Circuits](https://transformer-circuits.pub/)
- [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/index.html)
- [vLLM](https://docs.vllm.ai/en/latest/)
- [TorchAO](https://github.com/pytorch/ao)

## 必读基础论文

1. [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
2. [Scaling Laws for Neural Language Models](https://arxiv.org/abs/2001.08361)
3. [Training Compute-Optimal Large Language Models](https://arxiv.org/abs/2203.15556)
4. [AdamW](https://arxiv.org/abs/1711.05101)
5. [LoRA](https://arxiv.org/abs/2106.09685)
6. [InstructGPT](https://arxiv.org/abs/2203.02155)
7. [DPO](https://arxiv.org/abs/2305.18290)
8. [DeepSeekMath](https://arxiv.org/abs/2402.03300)

建议阅读顺序：先回答“论文解决什么可测问题”，再读图表和实验，最后才读方法细节；复现一张关键图比泛读十篇更有价值。
