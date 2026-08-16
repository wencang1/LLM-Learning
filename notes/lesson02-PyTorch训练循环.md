# 第二课：PyTorch 训练循环 —— 从零到 MNIST 分类器

> 学习目标：熟练 PyTorch 的四个核心对象；掌握**标准训练循环模板**（后面预训练/SFT/RL 全是它的变体）；在本机 RTX 3060 上完成第一个 GPU 实验。
> 前置：已完成第一课练习 + 装好 PyTorch（`torch.cuda.is_available()` 为 True）。
> 预计时间：2 小时阅读 + 3-4 小时写代码。

---

## 1. PyTorch 的四个核心对象

| 对象 | 作用 | 你只需要记住 |
|---|---|---|
| `Tensor` | 数据容器（可放 GPU） | 形状 (batch, 特征)；`requires_grad=True` 表示要算梯度 |
| `autograd` | 自动反向传播 | 对 loss 调 `backward()`，梯度自动存到 `tensor.grad` |
| `nn.Module` | 模型组件 | 继承它写 `__init__`（定义层）+ `forward`（前向） |
| `optim` | 优化器 | `SGD` / `Adam` / `AdamW`，调 `step()` 更新参数 |

配套的 `DataLoader`：帮你把数据集切成 batch、打乱、多进程加载。

## 2. 自动微分：PyTorch 的灵魂

```python
x = torch.tensor([3.0], requires_grad=True)
y = x ** 2              # y = 9
y.backward()            # 自动算 dy/dx = 2x
print(x.grad)           # tensor([6.])
```

- 调用 `loss.backward()` 后，计算图上所有 `requires_grad=True` 的张量都会得到 `.grad`
- **梯度是累积的**：连续两次 backward 会把梯度加起来。所以每步更新前必须 `optimizer.zero_grad()`
- 这与你第一课手写的反向传播是同一件事，只是 PyTorch 自动做

## 3. 标准训练循环（万能模板）

```python
for epoch in range(EPOCHS):
    for xb, yb in train_loader:        # 一个 batch
        optimizer.zero_grad()          # 1. 清空上一步的梯度
        pred = model(xb)               # 2. 前向
        loss = criterion(pred, yb)     # 3. 计算损失
        loss.backward()                # 4. 反向传播（自动求梯度）
        optimizer.step()               # 5. 用梯度更新参数
```

**这五步就是所有神经网络训练的骨架。** 记住它。

- 分类问题损失：`CrossEntropyLoss`（内部 = LogSoftmax + NLLLoss，所以**模型输出层不加 softmax**，它帮你加）
- 优化器：入门用 `Adam(lr=1e-3)`，大模型用 `AdamW`（第 5 阶段详解）

## 4. 训练 / 评估模式与验证

- `model.train()`：启用 dropout 等
- `model.eval()`：关闭 dropout / batch norm 统计更新
- 评估时用 `with torch.no_grad():` 包住，不建计算图、省显存
- **永远用测试/验证集评估**，训练集 acc 高说明不了问题（第一课的过拟合）

## 5. 第一个 GPU 实验

```python
device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)     # 模型搬到 GPU
xb, yb = xb.to(device), yb.to(device)   # 数据也要搬！
```

- 忘记 `.to(device)` 是最常见的报错：`Expected all tensors to be on the same device`
- RTX 3060 上跑 MNIST：每个 epoch 比 CPU 快几倍到几十倍，自己测一下

## 6. 本课练习（code/lesson02/）

1. 跑通 `mnist_mlp.py`，目标 **test acc ≥ 95%**（5 个 epoch 内通常能到 97%+）
2. 做 5 个改动实验，填表对比（每行一个实验，跑完记录 test_acc 和每 epoch 时间）
3. CPU vs GPU 对比：把代码里的 device 强制改成 `"cpu"`，对比 1 个 epoch 的时间
4. 自测题用自己的话回答

### 改动实验表（复制到你的笔记里填写）

| 实验 | 改动 | test_acc | 每 epoch 时间 |
|---|---|---|---|
| 基线 | 784-128-10, ReLU, Adam lr=1e-3 | | |
| 加宽 | 隐藏层 128 → 512 | | |
| 加深 | 再加一层 128-128 | | |
| Dropout | 隐藏层后加 nn.Dropout(0.5) | | |
| 换激活 | ReLU → tanh | | |
| 学习率 | lr 1e-3 → 1e-2（或 1e-4） | | |

做完你会有第一手的「什么改动影响什么」直觉，这比背任何经验都有用。

## 7. 自测题

1. 为什么每步都要 `optimizer.zero_grad()`？不清零会发生什么？
2. `loss.backward()` 到底计算了什么、结果存在哪里？
3. `.to(device)` 是做什么的？模型和数据都搬了但漏了一个会怎样？
4. Adam 和 SGD 的核心区别（一句话）？
5. 训练 acc 100% 但测试 acc 只有 80%，说明什么？第一步该做什么？
