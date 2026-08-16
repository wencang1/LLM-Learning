"""
第二十课练习：手写奖励模型（RM）训练 —— Bradley-Terry
=======================================================
合成偏好数据：每句用 8 维特征表示（真实中来自 LLM 隐藏状态），
「好句」特征偏向真实方向 W_true，「坏句」反向。
RM 只用「好 > 坏」的相对偏好学习打分，验证 Bradley-Terry loss。
运行：python rm_demo.py   （CPU 几秒）
"""
import torch
import torch.nn as nn
import torch.optim as optim

torch.manual_seed(0)

# ---------- 合成偏好数据 ----------
W_true = torch.randn(8) * 0.8      # 隐藏的「真实质量方向」

def make_pair():
    x_good = torch.randn(8) * 0.5 + W_true * 0.6    # 好句：偏向真实方向
    x_bad = torch.randn(8) * 0.5 - W_true * 0.6     # 坏句：反向
    return x_good, x_bad

# ---------- 奖励模型：打分头 ----------
class RewardModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)     # 输出标量分数 r

rm = RewardModel()
opt = optim.Adam(rm.parameters(), lr=1e-3)

# ---------- 训练：Bradley-Terry loss = -log σ(r_good - r_bad) ----------
for step in range(2000):
    xg, xb = make_pair()
    rg, rb = rm(xg), rm(xb)
    loss = -torch.log(torch.sigmoid(rg - rb) + 1e-8)
    opt.zero_grad()
    loss.backward()
    opt.step()
    if step % 200 == 0:
        print(f"step {step:4d}  loss={loss.item():.4f}")

# ---------- 验证：对新偏好对判断正确率 ----------
correct, total = 0, 500
for _ in range(total):
    xg, xb = make_pair()
    correct += (rm(xg) > rm(xb)).item()
print(f"\nRM 对新偏好对的判断正确率: {correct/total:.2%}")

print("""
理解：
  1) RM 从没看过「绝对分数」，只从「谁更好」的相对信号里学出了打分能力——
     这就是 RLHF 里 RM 的训练方式（真实中特征换成 LLM 隐藏状态，偏好来自人类）。
  2) 真实 RM 的坑：过拟合（死记偏好对）、捷径（长度/语气刷分）——L20 讲义 4 节。
""")
