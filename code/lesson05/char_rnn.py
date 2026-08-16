"""
第五课练习：字符级 RNN 语言模型（PyTorch）
===========================================
目标：亲手训练一个「会生成文字」的 RNN，直观感受序列模型的威力与局限。
运行：python char_rnn.py   （约 30 秒 - 1 分钟）
"""
import torch
import torch.nn as nn

torch.manual_seed(0)
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"设备: {device}")

# ---------- 1. 文本（公共领域：莎士比亚《哈姆雷特》独白，重复 3 份）----------
text = """To be, or not to be, that is the question:
Whether 'tis nobler in the mind to suffer
The slings and arrows of outrageous fortune,
Or to take arms against a sea of troubles
And by opposing end them. To die, to sleep;
No more; and by a sleep to say we end
The heart-ache and the thousand natural shocks
That flesh is heir to: 'tis a consummation
Devoutly to be wish'd. To die, to sleep;
To sleep, perchance to dream: ay, there's the rub;"""
text = text * 3

chars = sorted(set(text))
stoi = {c: i for i, c in enumerate(chars)}
itos = {i: c for c, i in stoi.items()}
V = len(chars)
data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
print(f"字符表大小: {V}, 训练字符数: {len(data)}")

# ---------- 2. 模型：embedding + RNN + 输出层 ----------
class CharRNN(nn.Module):
    def __init__(self, vocab, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.rnn = nn.RNN(hidden, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, vocab)

    def forward(self, x, h=None):
        e = self.emb(x)              # (B,L,H)
        out, h = self.rnn(e, h)      # out: (B,L,H)
        return self.fc(out), h       # (B,L,V)

    def init_h(self, batch):
        return torch.zeros(1, batch, self.rnn.hidden_size, device=device)

model = CharRNN(V).to(device)
lossf = nn.CrossEntropyLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

# ---------- 3. 训练：切成长度 64 的序列，预测下一个字符 ----------
SEQ, BATCH, EPOCHS = 64, 32, 15

def make_batches():
    n = ((len(data) - SEQ - 1) // SEQ) * SEQ    # 保证能被 SEQ 整除
    xs = data[:n].view(-1, SEQ)
    ys = data[1:n + 1].view(-1, SEQ)
    idx = torch.randperm(xs.size(0))
    for i in range(0, xs.size(0), BATCH):
        sel = idx[i:i + BATCH]
        yield xs[sel].to(device), ys[sel].to(device)

for epoch in range(EPOCHS):
    model.train()
    tot, nb = 0.0, 0
    for xb, yb in make_batches():
        opt.zero_grad()
        logits, _ = model(xb)
        loss = lossf(logits.reshape(-1, V), yb.reshape(-1))
        loss.backward()
        opt.step()
        tot += loss.item(); nb += 1
    print(f"epoch {epoch+1}/{EPOCHS}  loss={tot/nb:.4f}")

# ---------- 4. 采样生成（temperature 控制随机性）----------
@torch.no_grad()
def sample(seed="To be", length=200, temp=0.8):
    model.eval()
    out = list(seed)
    h = model.init_h(1)
    for _ in range(length):
        x = torch.tensor([[stoi[out[-1]]]], device=device)
        logits, h = model(x, h)
        probs = torch.softmax(logits[0, 0] / temp, dim=0)
        nxt = torch.multinomial(probs, 1).item()
        out.append(itos[nxt])
    return "".join(out)

for temp in [0.2, 0.8, 1.5]:
    print(f"\n--- temperature={temp} ---")
    print(sample("To be", length=150))

print("""
实验观察：
  temp 小 → 输出保守、重复多；temp 大 → 乱码多。
  模型能拼出"像英语"的词，但不像人写的——因为训练数据只有几 KB、
  模型是 RNN(128 隐藏单元)、没有 attention。下一阶段用 Transformer + 更多数据会质变。
""")
