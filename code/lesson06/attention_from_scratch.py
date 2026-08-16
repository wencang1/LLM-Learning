"""
第六课练习：numpy 手写 Scaled Dot-Product Attention
=====================================================
运行：python attention_from_scratch.py   （只需要 numpy）
"""
import numpy as np

np.random.seed(0)

# ---------- 1. 数值稳定的 softmax ----------
def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))   # 减去最大值防止溢出
    return e / e.sum(axis=axis, keepdims=True)

# ---------- 2. 缩放点积注意力 ----------
def attention(Q, K, V, mask=None):
    d_k = Q.shape[-1]
    scores = Q @ K.T / np.sqrt(d_k)          # (L,L) 相关性得分，除以 √d_k
    if mask is not None:
        scores = np.where(mask, scores, -1e9)   # 上三角填 -inf 的效果
    w = softmax(scores)                      # 每行归一化成权重
    return w @ V, w                          # 加权求和 + 返回权重（用于可视化）

# ---------- 3. 小例子：3 个 token 的序列 ----------
L, d = 3, 4
X = np.random.randn(L, d)
Wq = np.random.randn(d, d); Wk = np.random.randn(d, d); Wv = np.random.randn(d, d)
Q, K, V = X @ Wq, X @ Wk, X @ Wv

out, w = attention(Q, K, V)
print("注意力权重矩阵 (3x3，每行和为 1)：")
print(np.round(w, 3))
print("行和:", w.sum(axis=1))

# ---------- 4. ★缩放因子实验：验证「为什么除以 √d_k」----------
# 随机 logits 的方差 ≈ d_k；不缩放时 softmax 饱和成 one-hot，梯度消失
print("\n缩放因子实验（max_p = softmax 后最大概率，越接近 1 说明越饱和）：")
for dk in [4, 64, 256]:
    logits = np.random.randn(L, dk) @ np.random.randn(dk, L)   # 方差 ≈ dk
    p_raw = softmax(logits)
    p_scaled = softmax(logits / np.sqrt(dk))
    print(f"d_k={dk:3d}   不缩放 max_p={p_raw.max():.4f}    缩放后 max_p={p_scaled.max():.4f}")

# ---------- 5. 因果掩码（GPT 用：只能看过去）----------
mask = np.tril(np.ones((L, L), dtype=bool))
out_c, w_c = attention(Q, K, V, mask)
print("\n因果掩码后的权重矩阵（下三角，未来位置=0）：")
print(np.round(w_c, 3))

# ---------- 6. 多头（2 头）：各自算完再拼接 ----------
def mh_attention(Q, K, V, h=2):
    dk = Q.shape[-1] // h
    return np.concatenate(
        [attention(Q[:, i*dk:(i+1)*dk], K[:, i*dk:(i+1)*dk], V[:, i*dk:(i+1)*dk])[0]
         for i in range(h)], axis=1)

print("\n多头(2头)输出形状:", mh_attention(Q, K, V).shape, "  (应为 (3,4))")

# ---------- 7. 可选：热力图 ----------
try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].imshow(w, cmap="Blues");  axes[0].set_title("full attention")
    axes[1].imshow(w_c, cmap="Blues"); axes[1].set_title("causal (masked)")
    for ax in axes:
        ax.set_xticks(range(L)); ax.set_yticks(range(L))
        ax.set_xlabel("key position"); ax.set_ylabel("query position")
    plt.tight_layout()
    plt.savefig("attention_weights.png", dpi=120)
    print("\n热力图已保存: attention_weights.png")
except Exception as e:
    print("(可视化跳过:", e, ")")
