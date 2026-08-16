"""
第一课练习 Part A：numpy 手写线性回归（手动梯度下降）
=====================================================
任务：
1. 阅读并运行本脚本，理解每一步在做什么
2. 把 batch 梯度下降改成 minibatch（batch_size=16）再跑，对比 loss 曲线
3. 试 3 个不同的学习率 (0.001 / 0.01 / 0.5)，观察收敛 / 震荡 / 发散

运行：python linear_regression_numpy.py
"""
import numpy as np

# ---------- 1. 造数据：真实的直线是 y = 2x + 3，加一点噪声 ----------
np.random.seed(42)
N = 1000
x = np.random.rand(N, 1) * 10          # x ∈ [0, 10)
true_w, true_b = 2.0, 3.0
y = true_w * x + true_b + np.random.randn(N, 1) * 2.0   # 噪声 std=2

# ---------- 2. 初始化参数 ----------
w, b = 0.0, 0.0
lr = 0.01
epochs = 500

# ---------- 3. 梯度下降循环 ----------
# 推导（讲义 3 节）：
#   ŷ = w·x + b
#   L  = (1/N)Σ(y - ŷ)²
#   ∂L/∂w = -(2/N) Σ (y - ŷ)·x
#   ∂L/∂b = -(2/N) Σ (y - ŷ)
for epoch in range(epochs):
    y_pred = w * x + b                      # 前向
    loss = np.mean((y - y_pred) ** 2)       # MSE
    grad_w = -(2.0 / N) * np.sum((y - y_pred) * x)   # 手动梯度（反向传播的特例）
    grad_b = -(2.0 / N) * np.sum(y - y_pred)
    w -= lr * grad_w                        # 更新：往梯度反方向走
    b -= lr * grad_b
    if epoch % 20 == 0:
        print(f"epoch {epoch:3d}  loss={loss:.4f}  w={w:.4f}  b={b:.4f}")

print("\n学习到的参数:  w=%.4f  b=%.4f" % (w, b))
print("真实参数:      w=%.4f  b=%.4f" % (true_w, true_b))
print("差值:          dw=%.4f  db=%.4f" % (w - true_w, b - true_b))

# ---------- 4. 验证：用学到参数在新数据上预测 ----------
x_test = np.random.rand(200, 1) * 10
y_test = true_w * x_test + true_b + np.random.randn(200, 1) * 2.0   # 噪声 std 与训练一致
y_hat = w * x_test + b
test_mse = np.mean((y_test - y_hat) ** 2)
print("测试集 MSE=%.4f  (噪声本身方差≈4.0，MSE 接近 4 即接近理论最优)" % test_mse)

# ---------- 5. 可选：画图（没装 matplotlib 就跳过） ----------
try:
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    plt.scatter(x, y, s=2, alpha=0.4, label="data")
    xs = np.linspace(0, 10, 100)
    plt.plot(xs, w * xs + b, "r-", label="learned")
    plt.plot(xs, true_w * xs + true_b, "g--", label="truth")
    plt.legend()
    plt.title(f"Linear Regression  w={w:.2f} b={b:.2f}")
    plt.savefig("linear_regression.png", dpi=120)
    print("\n图片已保存: linear_regression.png")
except Exception as e:
    print("\n(matplotlib 不可用，跳过画图:", e, ")")
