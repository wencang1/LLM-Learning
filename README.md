# AI Study — LLM 深度学习仓库

> 目标：在 8×3090 集群上从基础到熟练开发 LLM（预训练 / 后训练 / 强化训练）。

## 进度看板

- [ ] 阶段 0：深度学习基础（2-3 周）—— 当前
- [ ] 阶段 1：词向量与序列模型（1-2 周）
- [ ] 阶段 2：Transformer 架构（3-4 周）
- [ ] 阶段 3：现代 LLM 基础设施（2 周）
- [ ] 阶段 4：分布式训练基础（2-3 周）
- [ ] 阶段 5：预训练实战（5-6 周）
- [ ] 阶段 6：后训练 SFT（3 周）
- [ ] 阶段 7：对齐与强化训练（5-6 周）
- [ ] 阶段 8：系统优化与前沿（持续）

## 课程索引（阶段 0：深度学习基础）

| 课 | 主题 | 讲义 | 练习 | 状态 |
|---|---|---|---|---|
| L1 | 机器学习最小闭环（线性回归 + 梯度下降） | `notes/lesson01-深度学习基础.md` | `code/lesson01/` | 📦 已交付（等你完成练习） |
| L2 | PyTorch 训练循环 + MNIST | `notes/lesson02-PyTorch训练循环.md` | `code/lesson02/` | 📦 已交付 |
| L3 | 过拟合、正则化与调试方法论 | `notes/lesson03-过拟合与调试方法论.md` | `code/lesson03/` | 📦 已交付 |

## 课程索引（阶段 1：词向量与序列模型）

| 课 | 主题 | 讲义 | 练习 | 状态 |
|---|---|---|---|---|
| L4 | 词向量与 Embedding（手写 word2vec） | `notes/lesson04-词向量与Embedding.md` | `code/lesson04/` | 📦 已交付 |
| L5 | 序列模型与 Attention 动机（字符 RNN） | `notes/lesson05-序列模型与Attention动机.md` | `code/lesson05/` | 📦 已交付 |

## 课程索引（阶段 2：Transformer 架构 ★）

| 课 | 主题 | 讲义 | 练习 | 状态 |
|---|---|---|---|---|
| L6 | Attention 机制（数学 + numpy 手写） | `notes/lesson06-Attention机制.md` | `code/lesson06/` | 📦 已交付 |
| L7 | 从零实现 mini-GPT + 训练生成 | `notes/lesson07-miniGPT从零实现.md` | `code/lesson07/` | 📦 已交付 |
| L8 | Transformer 深化：RoPE/训练实验/论文阅读 | `notes/lesson08-Transformer深化.md` | `code/lesson08/` | 📦 已交付 |

## 课程索引（阶段 3：现代 LLM 基础设施）

| 课 | 主题 | 讲义 | 练习 | 状态 |
|---|---|---|---|---|
| L9 | Tokenizer 与 BPE（手写实现） | `notes/lesson09-Tokenizer与BPE.md` | `code/lesson09/` | 📦 已交付 |
| L10 | HuggingFace 生态 + vLLM 部署（含集群接入） | `notes/lesson10-HuggingFace与推理部署.md` | `code/lesson10/` | 📦 已交付 |

## 课程索引（阶段 4：分布式训练）

| 课 | 主题 | 讲义 | 练习 | 状态 |
|---|---|---|---|---|
| L11 | 分布式训练入门：DDP + 混合精度 | `notes/lesson11-分布式训练入门.md` | `code/lesson11/` | 📦 已交付 |
| L12 | ZeRO / FSDP：显存问题终极解法 | `notes/lesson12-ZeRO与FSDP.md` | `code/lesson12/` | 📦 已交付 |

## 课程索引（阶段 5：预训练实战）

| 课 | 主题 | 讲义 | 练习 | 状态 |
|---|---|---|---|---|
| L13 | 预训练数据工程（清洗/去重/配比） | `notes/lesson13-预训练数据工程.md` | `code/lesson13/` | 📦 已交付 |
| L14 | 自训 Tokenizer + 数据打包 | `notes/lesson14-Tokenizer训练与打包.md` | `code/lesson14/` | 📦 已交付 |
| L15 | 预训练实战：0.3B 模型 FSDP 8 卡 | `code/lesson15/pretrain.py`（+ `experiments/阶段5-预训练计划.md`） | `code/lesson15/` | 📦 已交付 |
| L16 | 评估与规模定律 | `notes/lesson16-评估与规模定律.md` | `code/lesson16/` | 📦 已交付 |

## 课程索引（阶段 6：后训练 SFT）

| 课 | 主题 | 讲义 | 练习 | 状态 |
|---|---|---|---|---|
| L17 | LoRA 与 PEFT 微调 | `notes/lesson17-LoRA与PEFT.md` | `code/lesson17/` | 📦 已交付 |
| L18 | SFT 指令微调实战 | `notes/lesson18-SFT指令微调.md` | `code/lesson18/` | 📦 已交付 |

## 课程索引（阶段 7：对齐与强化训练）

| 课 | 主题 | 讲义 | 练习 | 状态 |
|---|---|---|---|---|
| L19 | RL 基础：策略梯度与 PPO | `notes/lesson19-RL基础与PPO.md` | `code/lesson19/` | 📦 已交付 |
| L20 | RLHF 管线：RM + PPO | `notes/lesson20-RLHF管线.md` | `code/lesson20/` | 📦 已交付 |
| L21 | DPO 免 RL 对齐 | `notes/lesson21-DPO免RL对齐.md` | `code/lesson21/` | 📦 已交付 |
| L22 | GRPO 与 RLVR（R1 风格） | `notes/lesson22-GRPO与RLVR.md` | `code/lesson22/` | 📦 已交付 |

## 课程索引（阶段 8：系统优化与前沿）

| 课 | 主题 | 讲义 | 练习 | 状态 |
|---|---|---|---|---|
| L23 | 推理优化：量化/投机解码 | `notes/lesson23-推理优化.md` | `code/lesson23/` | 📦 已交付 |
| L24 | 前沿主题：MoE/长上下文/多模态 | `notes/lesson24-前沿主题.md` | `code/lesson24/` | 📦 已交付 |

> 🎓 **全部 24 课已交付**。毕业设计见 `毕业总验收.md`——从 0 到 1 打造你的第一个 LLM 助手。

## 目录

- `快速开始.md` — **先读这个**：第一周逐日计划、每周节奏、作业格式
- `快速开始-第一次运行.md` — 从装好环境到跑通第一课的逐命令指南（新手必看）
- `自检.py` — 环境装好后一键验证全部课程代码（语法 + numpy 冒烟）
- `CHECKLIST.md` — 学习进度跟踪表（每课勾选 + 作业状态）
- `00-学习路线图.md` — 完整学习路线（8 阶段 24 课）
- `FAQ-排障手册.md` — 常见报错与解法（卡住先查这里）
- `预期输出参考.md` — 每课跑完应该看到什么（自检对照表）
- `面试题库.md` — 60 题复习题单（全部自测题整合）
- `毕业总验收.md` — 毕业设计与验收清单
- `notes/` — 每课讲义 + 费曼笔记模板（学习铁律）
- `code/` — 练习代码（lesson01-24）
- `experiments/` — 集群实验记录
- `papers/` — 论文笔记
- `setup_env.ps1` — 一键环境搭建

## 使用说明

按路线图推进：读讲义 → 写代码 → 自测 → 复盘。每完成一课，把进度反馈给我，我们一起评审并进入下一课。
