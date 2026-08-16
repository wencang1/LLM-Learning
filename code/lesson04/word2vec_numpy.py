"""
第四课练习：numpy 手写 word2vec（Skip-gram + 负采样）
=====================================================
数据：本地公共领域文本 corpus_alice.txt（《爱丽丝梦游仙境》，已随课程下载；
      文件缺失时自动回退到内置小语料）。
运行：python word2vec_numpy.py   （只需要 numpy，约 10-60 秒）
"""
import os
import re
import numpy as np
from collections import Counter

np.random.seed(42)

# ---------- 1. 数据 ----------
def load_corpus():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "corpus_alice.txt")
    if os.path.exists(path):
        text = open(path, encoding="utf-8", errors="ignore").read()
        m = re.search(r"\*\*\* START OF THE PROJECT GUTENBERG EBOOK.*?\*\*\*", text)
        text = text[m.end():] if m else text
        m = re.search(r"\*\*\* END OF THE PROJECT GUTENBERG EBOOK", text)
        text = text[:m.start()] if m else text
        print(f"语料: Alice in Wonderland ({len(text)} 字符)")
        return text
    # 回退：内置小语料（仅供离线演示，聚类效果远不如真实文本）
    print("语料: 内置小语料（离线回退）")
    return ("the cat and the dog are pets " * 10 + "fish live in water " * 10
            + "birds fly in the sky " * 10 + "milk and cheese come from cows " * 10)

text = load_corpus().lower()
text = re.sub(r"[^a-z'\s]", " ", text)          # 只留字母与空格
tokens = text.split()

cnt = Counter(tokens)
vocab = sorted(w for w in cnt if cnt[w] >= 8)   # 过滤低频词（<8 次）
w2i = {w: i for i, w in enumerate(vocab)}
V = len(vocab)
data = [w2i[w] for w in tokens if w in w2i]
print(f"词表大小: {V}   训练 token 数: {len(data)}")

# ---------- 2. 训练对：(中心词, 上下文词)，窗口 ±2 ----------
WINDOW = 2
pairs = []
for t, c in enumerate(data):
    for j in range(max(0, t - WINDOW), min(len(data), t + WINDOW + 1)):
        if j != t:
            pairs.append((c, data[j]))
print(f"训练对数量: {len(pairs)}")

# 负采样分布：unigram^0.75
probs = np.array([cnt[w] ** 0.75 for w in vocab], dtype=float)
probs /= probs.sum()

# ---------- 4. 训练（SGD，逐样本更新；学习率线性衰减稳定训练）----------
D, K, LR0, EPOCHS = 50, 5, 0.02, 3
Wc = np.random.randn(V, D) * 0.1
Wu = np.random.randn(V, D) * 0.1

def sigmoid(x):
    # 数值稳定版：x 很大时 1/(1+exp(-x)) 会溢出，分段计算
    return np.where(x >= 0, 1.0 / (1.0 + np.exp(-x)), np.exp(x) / (1.0 + np.exp(x)))

total_steps = len(pairs) * EPOCHS
global_step = 0
for epoch in range(EPOCHS):
    total_loss = 0.0
    np.random.shuffle(pairs)
    for c, o in pairs:
        lr = max(LR0 * (1 - global_step / total_steps), 1e-5)   # 线性衰减到 ~0
        global_step += 1
        vc = Wc[c]
        s = vc @ Wu[o]                                  # 正样本得分
        negs = np.random.choice(V, size=K, p=probs)     # K 个负样本
        s_neg = vc @ Wu[negs].T
        total_loss += -np.log(sigmoid(s) + 1e-9) - np.sum(np.log(sigmoid(-s_neg) + 1e-9))
        g_s = sigmoid(s) - 1.0                           # ∂L/∂s
        g_sn = sigmoid(s_neg)                            # (K,)
        Wc[c] -= lr * (g_s * Wu[o] + g_sn @ Wu[negs])    # ∂L/∂v_c
        Wu[o] -= lr * g_s * vc                           # ∂L/∂u_o
        Wu[negs] -= lr * (g_sn[:, None] * vc[None, :])   # ∂L/∂u_k
    print(f"epoch {epoch+1}/{EPOCHS}  avg_loss={total_loss/len(pairs):.4f}")

# ---------- 5. 评估：余弦相似度近邻 ----------
def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))

def nearest(w, top=6):
    if w not in w2i:
        return ["(不在词表)"]
    v = Wc[w2i[w]]
    sims = sorted(((vocab[j], cos(v, Wc[j])) for j in range(V)), key=lambda t: -t[1])
    return [(w_, round(s, 3)) for w_, s in sims[1:top + 1]]

for w in ["alice", "rabbit", "cat", "king", "queen", "said", "hatter", "turtle"]:
    print(f"与 '{w}' 最相似的词: {nearest(w)}")

# ---------- 6. 可选：PCA 可视化 ----------
def pca2(M):
    M = M - M.mean(axis=0)
    cov = M.T @ M / M.shape[0]
    w, v = np.linalg.eigh(cov)
    return M @ v[:, -2:]

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [w for w in ["alice", "rabbit", "cat", "king", "queen", "said", "white", "cheshire",
                        "water", "tea", "hatter", "turtle", "mouse", "dormouse"] if w in w2i]
    P = pca2(Wc[[w2i[w] for w in show]])
    plt.figure(figsize=(10, 8))
    for i, w in enumerate(show):
        plt.scatter(P[i, 0], P[i, 1], s=80)
        plt.annotate(w, (P[i, 0], P[i, 1]), fontsize=12)
    plt.title("word2vec embeddings (PCA 2D, Alice in Wonderland)")
    plt.savefig("word2vec_pca.png", dpi=120)
    print("\nPCA 可视化已保存: word2vec_pca.png（看语义相近的词是否靠近）")
except Exception as e:
    print("(可视化跳过:", e, ")")
