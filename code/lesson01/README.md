# 第一课练习说明（code/lesson01/）

## 0. 环境搭建（10 分钟，一次性）

> 本机（Windows）目前没有可用的 Python。请三选一：
> **方式 A（推荐）**：一键脚本 —— 在仓库根目录打开 PowerShell 运行：
> ```powershell
> powershell -ExecutionPolicy Bypass -File .\setup_env.ps1
> ```
> 自动完成：下载安装 Miniconda → 创建 llm 环境 → 装 numpy/matplotlib/torch(CUDA) → 验证 GPU。
> **方式 B**：自己按下面手动步骤装（装环境是必备技能，建议至少看懂每步在做什么）
> **方式 C**：回复我「帮我装」，我用 winget 帮你装 Miniconda

1. 下载 Miniconda（Windows x86_64 安装包）：
   https://docs.conda.io/en/latest/miniconda.html
2. 安装：默认选项即可（可选勾选 "Add to PATH"；不勾也能用 Anaconda Prompt）
3. 打开 Anaconda Prompt（或普通终端），执行：

```powershell
conda create -n llm python=3.11 -y
conda activate llm
pip install numpy matplotlib
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

> cu121 版本适配 RTX 3060（本机有 12GB 显存，可跑 GPU 实验）。
> 装完验证：

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

应输出类似 `2.x.x+cu121 True`。

## 1. 练习任务

### Part A（必做）：手写线性回归
```powershell
python linear_regression_numpy.py
```
跑通后完成 3 个改动实验，记录结果：
1. 把全量梯度改成 minibatch（batch_size=16，每 epoch 内分多个 batch 循环）
2. 学习率改为 0.001 → 0.01 → 0.5，各跑一遍，描述现象
3. （可选）把损失函数换成 MAE：`L = mean(|y-ŷ|)`，推导新梯度并实现

### Part B（挑战，强烈建议）：手写 MLP 反向传播拟合 XOR
```powershell
python mlp_xor_numpy.py
```
跑通后思考：
1. 为什么 loss 能降到接近 0？（提示：非线性的作用）
2. 把 `relu(z1)` 换成 `z1`（去掉激活）再跑，会发生什么？为什么？

## 2. 提交格式（完成后回复我）

```
1. Part A 三个实验的观察结果（每个 1-2 句话）
2. Part B 跑通了吗？去激活实验的结果？
3. 自测题 5 题的答案（用自己的话）
4. 卡住的地方 / 疑问
```

## 3. 自测题（答案见 自测题答案.md，先自己做再看）

1. 梯度是什么？为什么参数更新要「减去」梯度而不是加上？
2. 学习率 η 太大 / 太小分别会怎样？训练时如何判断当前学习率不合适？
3. 为什么用 minibatch 而不用全量数据算梯度？（至少 2 个理由）
4. 反向传播相比数值微分快多少？为什么？（用参数个数 N 表达）
5. 如果训练 loss 一直不降，你的排查顺序是什么？（至少 3 步）
