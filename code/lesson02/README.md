# 第二课练习说明（code/lesson02/）

## 0. 前置

- 已完成第一课练习（环境、numpy 手写线性回归、MLP-XOR）
- `torch.cuda.is_available()` 为 True（RTX 3060）

## 1. 练习任务

### 任务 1（必做）：跑通 MNIST MLP
```powershell
python mnist_mlp.py
```
目标 test acc ≥ 95%。记录：每个 epoch 的 loss / train_acc / test_acc / 时间。

### 任务 2（必做）：5 个改动实验，填表对比

| 实验 | 改动 | test_acc | 每 epoch 时间 |
|---|---|---|---|
| 基线 | 784-128-10, ReLU, Adam lr=1e-3 | | |
| 加宽 | 隐藏层 128 → 512 | | |
| 加深 | 再加一层 128-128 | | |
| Dropout | 隐藏层后加 nn.Dropout(0.5) | | |
| 换激活 | ReLU → tanh | | |
| 学习率 | lr 1e-3 → 1e-2 / 1e-4 | | |

观察点：哪个改动涨 acc 最明显？哪个改动让时间翻倍？dropout 对训练/测试 acc 的影响方向？

### 任务 3（必做）：CPU vs GPU
把 `device = "cuda" if torch.cuda.is_available() else "cpu"` 改成 `device = "cpu"`，跑 1 个 epoch 计时，对比 GPU 差距（倍率）。

### 任务 4：自测题（自己的话，写进笔记）

## 2. 提交格式（完成后回复我）

```
1. 基线结果 + 改动实验表格
2. CPU vs GPU 时间对比
3. 自测题 5 题答案
4. 疑问 / 卡住的地方
```

## 3. 自测题（答案见 自测题答案.md，先自己做再看）

1. 为什么每步都要 `optimizer.zero_grad()`？不清零会发生什么？
2. `loss.backward()` 到底计算了什么、结果存在哪里？
3. `.to(device)` 是做什么的？漏搬模型或数据会怎样？
4. Adam 和 SGD 的核心区别（一句话）？
5. 训练 acc 100% 但测试 acc 只有 80%，说明什么？第一步该做什么？
