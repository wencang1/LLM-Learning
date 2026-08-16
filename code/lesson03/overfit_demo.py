"""
第三课练习 A：过拟合演示 + 正则化对比（MNIST）
=================================================
运行：python overfit_demo.py   （首次运行自动下载 MNIST，约 10MB）

预期观察：
  小数据 + 大模型 → 训练 acc≈1.0 但测试 acc 明显更低（过拟合）
  加 dropout / weight decay → 测试 acc 回升、差距缩小
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"设备: {device}\n")

transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
train_full = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_set = datasets.MNIST(root="./data", train=False, download=True, transform=transform)
test_loader = DataLoader(test_set, batch_size=512, shuffle=False)

def make_loader(n):
    return DataLoader(Subset(train_full, list(range(n))), batch_size=64, shuffle=True)

def make_model(dropout=0.0):
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 512), nn.ReLU(),
        nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        nn.Linear(512, 512), nn.ReLU(),
        nn.Linear(512, 10),
    ).to(device)

def train(model, loader, epochs=10, weight_decay=0.0):
    opt = optim.Adam(model.parameters(), lr=1e-3, weight_decay=weight_decay)
    lossf = nn.CrossEntropyLoss()
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = lossf(model(xb), yb)
            loss.backward()
            opt.step()

@torch.no_grad()
def acc(model, loader):
    model.eval()
    c = t = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        c += (model(xb).argmax(1) == yb).sum().item()
        t += yb.size(0)
    return c / t

configs = [
    ("基线(全量6万)",          60000, 0.0, 0.0),
    ("小数据2000+大模型",      2000,  0.0, 0.0),
    ("小数据+Dropout(0.5)",   2000,  0.5, 0.0),
    ("小数据+WeightDecay",    2000,  0.0, 1e-2),
]

print(f"{'配置':<26}{'训练acc':>10}{'测试acc':>10}{'差距':>8}")
for name, n, dp, wd in configs:
    m = make_model(dp)
    train(m, make_loader(n), weight_decay=wd)
    ta, ea = acc(m, make_loader(n)), acc(m, test_loader)
    print(f"{name:<26}{ta:>10.3f}{ea:>10.3f}{ta - ea:>8.3f}")

print("""
解读：
  第 1 行 vs 第 2 行：同样的大模型，数据从 6 万减到 2000 → 训练几乎 100%、
                    测试大跌 → 过拟合。
  第 3/4 行 vs 第 2 行：正则化让测试 acc 回升、差距缩小 → 泛化变好。
""")
