"""
第八课练习 B：RoPE（旋转位置编码）numpy 手写
=============================================
验证 RoPE 的核心性质：旋转后的 q、k 点积只依赖于相对位置 (m-n)。
运行：python rope_demo.py
"""
import numpy as np

np.random.seed(0)

def rope_rotate(x, pos, base=10000.0):
    """把向量 x 的每一对相邻分量 (x[2i], x[2i+1]) 旋转角度 pos / base^(2i/d)"""
    d = x.shape[0]
    theta = pos / (base ** (np.arange(0, d, 2) / d))    # 每对分量的旋转角
    cos, sin = np.cos(theta), np.sin(theta)
    x_rot = np.empty_like(x)
    x_rot[0::2] = x[0::2] * cos - x[1::2] * sin
    x_rot[1::2] = x[0::2] * sin + x[1::2] * cos
    return x_rot

d = 8
q = np.random.randn(d)
k = np.random.randn(d)

print("验证: (R_m q)·(R_n k) == (R_{m-n} q)·k   （点积只依赖相对位置）")
print(f"{'m':>3}{'n':>3}{'(R_m q)·(R_n k)':>18}{'(R_{m-n} q)·k':>18}{'相等?':>6}")
for m, n in [(5, 2), (7, 4), (10, 7), (20, 3)]:
    lhs = rope_rotate(q, m) @ rope_rotate(k, n)
    rhs = rope_rotate(q, m - n) @ k
    ok = abs(lhs - rhs) < 1e-6
    print(f"{m:>3}{n:>3}{lhs:>18.6f}{rhs:>18.6f}{'OK' if ok else 'FAIL':>6}")

print("\n不同维度的旋转角随位置的变化（base=10000）：")
idx = np.arange(0, d, 2)
for pos in [1, 10, 100]:
    ang = pos / (10000.0 ** (idx / d))
    print(f"pos={pos:>3}:  每对分量的旋转角(弧度) = {np.round(ang, 4)}")

print("""
解读：
  1) 第一组实验证明 RoPE 点积只依赖相对位置 → 它是「相对位置编码」。
  2) 第二组实验看旋转角：低维分量(前面几对)转得快(高频)，高维分量转得慢(低频)，
     与正弦位置编码的「多尺度频率」设计一脉相承。
  3) 位置差越大 → 角度差越大 → 点积衰减越明显 → 远距离相关性自然变弱（合理先验）。
""")
