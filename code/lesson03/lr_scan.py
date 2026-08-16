"""
第三课练习 B：学习率扫描（log 空间）
=====================================
运行：python lr_scan.py

原理：同一模型、同一数据子集，在多个学习率上各训 100 步，
      比较 loss 下降速度，选「降得最快且不发散」的学习率。
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

device = "cuda" if torch.cuda.is_available() else "cpu"
transform = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))])
train_full = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
loader = DataLoader(Subset(train_full, list(range(4000))), batch_size=64, shuffle=True)

def make_model():
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Linear(128, 10)).to(device)

lossf = nn.CrossEntropyLoss()
lrs = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
STEPS = 100

print(f"设备: {device}   每个 lr 训 {STEPS} 步（4000 样本子集）\n")
print(f"{'lr':>8}{'step50 loss':>12}{'step100 loss':>13}{'判断':>14}")

for lr in lrs:
    model = make_model()
    opt = optim.Adam(model.parameters(), lr=lr)
    loss_at_50 = None
    for i, (xb, yb) in enumerate(loader):
        if i >= STEPS:
            break
        xb, yb = xb.to(device), yb.to(device)
        opt.zero_grad()
        loss = lossf(model(xb), yb)
        loss.backward()
        opt.step()
        if i == 49:
            loss_at_50 = loss.item()
    loss_end = loss.item()
    if torch.isnan(torch.tensor(loss_end)) or loss_end > 5:
        verdict = "发散，换更小的"
    elif loss_end < 0.3:
        verdict = "最优区间"
    else:
        verdict = "偏小，可加大"
    print(f"{lr:>8}{loss_at_50:>12.3f}{loss_end:>13.3f}{verdict:>14}")

print("""
解读：选「step100 的 loss 最低且不发散」的 lr，正式训练时再除以 2~3。
      太小（如 1e-4）降得慢，太大（如 1e-2）直接发散。
""")
