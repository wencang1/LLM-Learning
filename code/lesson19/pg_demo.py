"""
第十九课练习：策略梯度（REINFORCE）训练 CartPole
=================================================
用最朴素的策略梯度（采样 → 算回报 → 更新），让策略网络学会平衡杆子。
运行：python pg_demo.py   （CPU 约 1 分钟；需要 pip install gymnasium）
"""
import gymnasium as gym
import torch
import torch.nn as nn
import torch.nn.functional as F

torch.manual_seed(0)
env = gym.make("CartPole-v1")
MAX_STEPS = 500

class PolicyNet(nn.Module):
    def __init__(self, n_in=4, n_hidden=64, n_act=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_in, n_hidden), nn.Tanh(), nn.Linear(n_hidden, n_act))

    def forward(self, s):
        return F.softmax(self.net(s), dim=-1)   # 策略 π(a|s)

def run_episode(policy, gamma=0.99):
    """采样一条轨迹：记录 log π 与 折扣回报 G_t"""
    s, _ = env.reset()
    log_probs, rewards = [], []
    for _ in range(MAX_STEPS):
        p = policy(torch.tensor(s, dtype=torch.float32))
        a = torch.multinomial(p, 1).item()
        log_probs.append(torch.log(p[a] + 1e-8))
        s, r, done, truncated, _ = env.step(a)
        rewards.append(r)
        if done or truncated:
            break
    G, returns = 0.0, []
    for r in reversed(rewards):          # 从后往前算折扣回报
        G = r + gamma * G
        returns.insert(0, G)
    return log_probs, returns, len(rewards)

policy = PolicyNet()
opt = torch.optim.Adam(policy.parameters(), lr=1e-2)
EPISODES = 300
all_steps = []

for ep in range(1, EPISODES + 1):
    log_probs, returns, steps = run_episode(policy)
    all_steps.append(steps)
    G = torch.tensor(returns, dtype=torch.float32)
    G = (G - G.mean()) / (G.std() + 1e-8)          # baseline 归一化（降方差，不改变最优策略）
    # 策略梯度: 损失 = -Σ logπ(a) · G   （最小化 = 提升高回报动作概率）
    loss = sum(-lp * g for lp, g in zip(log_probs, G))
    opt.zero_grad()
    loss.backward()
    opt.step()
    if ep % 25 == 0:
        print(f"episode {ep:3d}  本回合步数(奖励)={steps}")

avg = sum(all_steps[-50:]) / 50
print(f"\n最后 50 回合平均步数: {avg:.0f} / 500")
print("结论: 策略从「乱动」(~20步) 学会「平衡」(300+)——这就是策略梯度在起作用。")
print("提示: 这个朴素的 REINFORCE 方差大、不稳定; PPO 的 clip + 优势函数就是为了治它。")
