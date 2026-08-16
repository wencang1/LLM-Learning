# FAQ 排障手册 —— 学习路上最常见的坑与解法

> 原则：**先看报错全文** → 对照下表 → 解决不了带完整报错来找我。
> 通用排查顺序（L3）：数据 → 学习率 → 模型 → 链路 → 硬件。

---

## 1. 环境安装

| 现象 | 原因 | 解法 |
|---|---|---|
| `conda` 不是内部或外部命令 | conda 没进 PATH | 用 Anaconda Prompt；或 `%USERPROFILE%\miniconda3\Scripts\activate` |
| `python` 打开微软商店 | WindowsApps 占位符，没有真 Python | 用 conda 环境里的 python：先 `conda activate llm` |
| pip 安装慢/超时 | 网络 | 用清华镜像：`pip install xxx -i https://pypi.tuna.tsinghua.edu.cn/simple` |
| `torch.cuda.is_available()` 为 False | 装成了 CPU 版 / 驱动旧 | 卸载重装 CUDA 版：`pip install torch --index-url https://download.pytorch.org/whl/cu121`；检查 `nvidia-smi` 驱动 ≥525 |
| 装 bitsandbytes/vllm 失败 | Windows 支持有限 | 这些库主要在 Linux 用——**阶段 3 起的集群实验都放集群上跑** |

## 2. 代码运行

| 现象 | 原因 | 解法 |
|---|---|---|
| `view() size is not compatible` | 张量元素数不能整除目标形状 | 先 `x = x[:n//S*S]` 对齐（L5 修过这个 bug） |
| `Expected all tensors to be on the same device` | 忘了 `.to(device)` | 模型和数据都搬（L2） |
| CUDA out of memory | 显存超了 | 减 batch → 开 activation checkpointing → 换 BF16 → 减序列长度（L12 账本） |
| loss 变成 NaN | lr 太大 / 数据越界 / 精度 | 降 lr；检查 token id < vocab_size；BF16 下看梯度范数（L15 答案） |
| 下载模型失败 | 网络访问 HuggingFace 不通 | `$env:HF_ENDPOINT="https://hf-mirror.com"` 或 ModelScope |
| matplotlib 不显示图 | 无图形界面 | `matplotlib.use("Agg")` + savefig（课程代码已内置） |
| `do_sample` 警告、temperature 无效 | generate 里没开采样 | 传 `do_sample=True`（L10 修过这个 bug） |

## 3. 分布式训练（阶段 4+，集群）

| 现象 | 原因 | 解法 |
|---|---|---|
| `torchrun` 找不到 | 没装/不在 PATH | `python -m torch.distributed.run --nproc_per_node=8 xxx.py` |
| NCCL 初始化失败/超时 | 多机网络/端口 | 单机多卡用 `nccl` 默认即可；检查防火墙、`NCCL_DEBUG=INFO` 看细节 |
| 程序卡死不动 | **FSDP/DDP 集体操作没被全体 rank 调用** | eval/保存/加载必须所有 rank 一起执行，只 rank0 打印（L15 的教训） |
| 多卡吞吐不涨 | 通信占比高（小模型/PCIe） | 梯度累积增大 batch、用更大模型、对比 sharding 策略（L12） |
| 每卡显存爆 | 模型太大 | FSDP FULL_SHARD + BF16 + activation checkpointing（L12 配方） |

## 4. 集群环境

| 现象 | 原因 | 解法 |
|---|---|---|
| `nvidia-smi` 只显示 1 张卡 | 驱动/模式 | 检查 `nvidia-smi topo -m` 是否 8 卡；可能是 MIG/虚拟化 |
| CUDA 版本不匹配 | torch 与驱动 | 3090 用 cu121/cu124 的 torch 均可；驱动决定上限 |
| vLLM 起服务报错 | 版本/CUDA | `pip install -U vllm`；看日志第一行错误 |
| 磁盘不够 | 模型/数据大 | `df -h`；清理；数据放数据盘 |

## 5. 模型与数据

| 现象 | 原因 | 解法 |
|---|---|---|
| PPL 跨模型不可比 | 词表不同 | 只在同词表下比较（L10/L16） |
| SFT 后不会回答 | 模板不一致 / label masking 没做 | 训练推理用同一 chat 模板；只对回答算 loss（L18） |
| DPO 训练没效果 | β 太小 / 偏好信号弱 | 调大 β；检查偏好对质量（L21） |
| GRPO 准确率不涨 | 奖励太稀疏 / 无冷启动 | 加部分奖励/格式奖励、先 SFT 冷启动、加大 G（L22） |
| 生成全是重复 | temperature 太低 / 无 top_p | temp 0.7-0.9 + top_p 0.9 + repetition_penalty（L10） |

## 6. 中文控制台乱码与编码（真实运行踩坑记录）

| 现象 | 原因 | 解法 |
|---|---|---|
| 输出中文变乱码 | Windows 控制台默认 GBK，脚本输出 UTF-8 | 运行前 `setx PYTHONUTF8 1`（新开终端生效）或 `$env:PYTHONUTF8='1'` |
| `UnicodeEncodeError: 'gbk' codec can't encode` | print 了 ✓/✗/emoji 等非 GBK 字符 | 脚本内用 ASCII（OK/FAIL）——课程代码已全部修复 |
| sentencepiece `Vocabulary size too high` | 小语料撑不起大词表（唯一片段有限） | 词表 ≤ 语料唯一片段数；真实语料（百万级）才能训 16k+ |
| `Expected all tensors to be on the same device`（自定义层） | 在 `.to(device)` 之后创建的参数默认在 CPU | 新参数用 `device=linear.weight.device` 初始化（L17 踩过） |
| `Expected input batch_size (12) to match target (11)` | 短文本切块时 x/y 长度不齐 | 按可用长度对齐（L16 已修） |
| eval PPL 虚高 | 评估文本含词表外字符（如 smoke 词表无标点） | 评估文本必须都在词表内 |

## 6. 找我的正确姿势

```
❌ "跑不通了"（信息不足）
✅ 贴三样：① 完整报错（最后 20 行）② 你在跑什么命令 ③ 期望结果 vs 实际结果
```

> 排错本身就是核心技能——L3 的调试方法论 + 这里的表格，能覆盖 90% 的问题。
