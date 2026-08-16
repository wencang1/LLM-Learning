# 第十课练习说明（code/lesson10/）

## 0. 前置
- 完成 L9；本地 PyTorch 环境可用（本课模型需要 ~2GB 显存，3060 够）

## 1. 练习任务

### 任务 1（必做）：本地推理实战
```powershell
cd code\lesson10
python hf_inference.py
```
记录：
- 模型参数量、词表大小
- 三种 temperature 的生成对比
- PPL 三组数值（正常中文 vs 乱码）

> 下载慢/失败：先运行 `$env:HF_ENDPOINT = "https://hf-mirror.com"` 再跑。

### 任务 2（必做）：采样参数实验
修改 `chat()` 的调用，至少对比：
- `top_p=0.5` vs `top_p=0.95`
- `repetition_penalty=1.15`（长生成时）
描述每个参数把输出往哪个方向推。

### 任务 3（必做）：集群接入
读 `集群接入指南.md`，按第 1 节提供 SSH 信息 + 环境检查输出给我。

### 任务 4（选做，等集群就绪后）
`vllm_serve.sh` 部署 + `bench_client.py` 压测（8 并发 / 32 请求），记录吞吐与延迟。

## 2. 提交格式
```
1. 任务 1 输出
2. 任务 2 参数对比观察
3. 任务 3 集群信息（SSH + 检查输出）
4. 自测题 5 题答案
5. 疑问
```

## 3. 自测题（答案见 自测题答案.md）
1. vLLM 比 transformers generate 快在哪（至少 3 点）？
2. temperature / top_p / repetition_penalty 分别控制什么？
3. PPL 是什么、怎么算？PPL=20 和 PPL=5 哪个好？
4. 张量并行（TP）是什么？8×3090 无 NVLink 对 TP 有什么影响？
5. 为什么推理用 BF16 而训练常需要混合精度（部分参数 FP32）？
