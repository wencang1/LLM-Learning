"""
第二课练习：PyTorch 训练循环 + MNIST MLP
=========================================
运行：python mnist_mlp.py
首次运行会自动下载 MNIST（约 10MB，需要网络）。
目标：test acc >= 95%（通常 5 个 epoch 就能到 97%+）。
"""
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ---------- 1. 设备：自动选择 GPU/CPU ----------
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"使用设备: {device}")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name(0)}")

# ---------- 2. 数据：MNIST，归一化到 [-1, 1] ----------
transform = transforms.Compose([
    transforms.ToTensor(),                    # (28,28) 0-255 → (1,28,28) 0-1
    transforms.Normalize((0.5,), (0.5,)),     # 归一化到 [-1, 1]
])
train_set = datasets.MNIST(root="./data", train=True, download=True, transform=transform)
test_set = datasets.MNIST(root="./data", train=False, download=True, transform=transform)

train_loader = DataLoader(train_set, batch_size=64, shuffle=True, num_workers=0)
test_loader = DataLoader(test_set, batch_size=512, shuffle=False, num_workers=0)

# ---------- 3. 模型：MLP 784-128-10 ----------
class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(28 * 28, 128)
        self.fc2 = nn.Linear(128, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = x.view(x.size(0), -1)     # (B,1,28,28) → (B,784)
        x = self.relu(self.fc1(x))
        return self.fc2(x)            # 输出 10 类 logits（CrossEntropyLoss 内部加 softmax）

model = MLP().to(device)

# ---------- 4. 损失 + 优化器 ----------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-3)

# ---------- 5. 训练循环（万能五步：清零→前向→损失→反向→更新）----------
def train_one_epoch():
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for xb, yb in train_loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()        # 1. 清空梯度
        pred = model(xb)             # 2. 前向
        loss = criterion(pred, yb)   # 3. 损失
        loss.backward()              # 4. 反向
        optimizer.step()             # 5. 更新
        total_loss += loss.item() * xb.size(0)
        correct += (pred.argmax(1) == yb).sum().item()
        total += xb.size(0)
    return total_loss / total, correct / total

@torch.no_grad()
def evaluate():
    model.eval()
    correct, total = 0, 0
    for xb, yb in test_loader:
        xb, yb = xb.to(device), yb.to(device)
        pred = model(xb)
        correct += (pred.argmax(1) == yb).sum().item()
        total += yb.size(0)
    return correct / total

# ---------- 6. 训练并记录 ----------
EPOCHS = 5
for epoch in range(1, EPOCHS + 1):
    t0 = time.time()
    tr_loss, tr_acc = train_one_epoch()
    te_acc = evaluate()
    print(f"epoch {epoch}/{EPOCHS}  loss={tr_loss:.4f}  train_acc={tr_acc:.4f}  "
          f"test_acc={te_acc:.4f}  ({time.time() - t0:.1f}s)")

print(f"\n最终 test_acc = {evaluate():.4f}  (目标 >= 0.95)")

# ---------- 7. 练习提示 ----------
print("""
接下来做改动实验（笔记里填表）：
  加宽:    nn.Linear(784, 512)
  加深:    再加一层 nn.Linear(128, 128) + ReLU
  Dropout: self.fc1 后加 nn.Dropout(0.5)
  换激活:  nn.Tanh()
  学习率:  lr=1e-2 或 1e-4
  CPU 对比: device 强制 "cpu" 跑 1 个 epoch 计时
""")
