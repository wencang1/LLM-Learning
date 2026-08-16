"""
第一课练习 Part B（挑战，强烈建议）：numpy 手写 2 层 MLP + 手动反向传播，拟合 XOR
================================================================================
为什么做这个：XOR 是「线性模型学不会、加一层非线性就学会」的经典证明。
你会在本脚本里亲手写：
  前向：z1 = W1x + b1, h = relu(z1), z2 = W2h + b2, ŷ = sigmoid(z2)
  反向：∂L/∂W2, ∂L/∂b2, ∂L/∂W1, ∂L/∂b1   （链式法则，逐层往回推）
  更新：梯度下降

运行：python mlp_xor_numpy.py
"""
import numpy as np

def relu(z):
    return np.maximum(0.0, z)

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

np.random.seed(0)
N = 4
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)   # 4 个输入
Y = np.array([[0], [1], [1], [0]], dtype=float)                # XOR 真值

# 网络：2 输入 → 8 隐藏 → 1 输出（sigmoid）
D_in, H, D_out = 2, 8, 1
W1 = np.random.randn(D_in, H) * 0.5   # (2,H)
b1 = np.zeros(H)                       # (H,)
W2 = np.random.randn(H, D_out) * 0.5   # (H,1)
b2 = np.zeros(D_out)                   # (1,)

lr, epochs = 1.0, 30000
losses = []                            # 记录 loss 用于画图

for epoch in range(epochs):
    # ---------- 前向 ----------
    z1 = X @ W1 + b1                   # (N,H)
    h = relu(z1)                       # (N,H)
    z2 = h @ W2 + b2                   # (N,1)
    y_hat = sigmoid(z2)                # (N,1)
    loss = np.mean((Y - y_hat) ** 2)   # MSE
    losses.append(loss)

    # ---------- 反向（链式法则，从后往前）----------
    # ∂L/∂y_hat = -(2/N)(Y - y_hat)
    dy_hat = -(2.0 / N) * (Y - y_hat)              # (N,1)
    # ∂y_hat/∂z2 = sigmoid(z2)(1 - sigmoid(z2))
    dz2 = dy_hat * y_hat * (1 - y_hat)             # (N,1)
    # 对第二层参数：∂L/∂W2 = h^T · dz2
    dW2 = h.T @ dz2                                # (H,1)
    db2 = np.sum(dz2, axis=0)                      # (1,)
    # 往第一层传：∂L/∂h = dz2 · W2^T
    dh = dz2 @ W2.T                                # (N,H)
    # 经过 ReLU 的梯度：∂h/∂z1 = 1(z1>0)
    dz1 = dh * (z1 > 0)                            # (N,H)
    dW1 = X.T @ dz1                                # (2,H)
    db1 = np.sum(dz1, axis=0)                      # (H,)

    # ---------- 更新（减去梯度）----------
    W1 -= lr * dW1
    b1 -= lr * db1
    W2 -= lr * dW2
    b2 -= lr * db2

    if epoch % 3000 == 0:
        print(f"epoch {epoch:5d}  loss={loss:.6f}")

print("\n最终预测（应接近 [0, 1, 1, 0]）：")
print(np.round(y_hat, 3).flatten())

# ---------- 验证：去掉激活函数会怎样？ ----------
print("\n★ 实验：把上面 relu 换成恒等（z1 直接作为 h）再学一遍，看 loss 能否下降 ——")
print("  答案：不能。两层线性=一层线性，XOR 线性不可分，永远学不会。")

# ---------- 可选画图：loss 曲线（用主循环收集的 losses）----------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.plot(losses)
    plt.yscale("log")
    plt.title("XOR training loss (log scale)")
    plt.xlabel("epoch")
    plt.ylabel("MSE")
    plt.savefig("mlp_xor_loss.png", dpi=120)
    print("loss 曲线已保存: mlp_xor_loss.png")
except Exception as e:
    print("(matplotlib 不可用，跳过:", e, ")")
